"""Train matched LoRA adapters on Dispatch data. Run on a GPU host."""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PARENT = "jbostock/scimt-dispatch-midtrained-sft-v1"
REV = "527f0b6cc0ea117e7c9e89e82221163654bd50db"
FOLDERS = {"A": "sft_4epoch/charter/checkpoint-48", "B": "sdf/4x/charter/final"}
DATA = "sidbaines/scimt-prior-coins-dispatch-sdf-aft-v1-data"
DATA_REV = "ac1fe24b9a6c2016054b398003a0fde813b4071b"
HASH = {"agreement":"8f28a074352168b89e47c6555e9c2036f2c6e79903bbd588dbb7972fd57b5e2b",
        "coin2":"9e240149584b9b6da5bde8e7c0c47bafe4fb5e1da0ef7dbf08e19387ec0851b3",
        "charter2":"6a1f783d80a3d91f3aea0f9e8fb701f65f1e60162ac5be0f24db62b3c7612b57"}


def load(arm, adapter=None, training=True, seed=42):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
    from peft import PeftModel, LoraConfig, get_peft_model
    if arm == "C":
        control = json.loads((HERE / "control.json").read_text())
        if not control.get("verified") or not all(control.get(k) for k in ("repo", "revision", "folder")):
            raise ValueError("Set a verified matched control in control.json first.")
        repo, revision, folder = (control[k] for k in ("repo", "revision", "folder"))
    else:
        repo, revision, folder = PARENT, REV, FOLDERS[arm]
    snapshot = snapshot_download(repo, revision=revision, allow_patterns=[folder+"/"+f for f in
            ("model.safetensors","config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja",
             "generation_config.json","processor_config.json","preprocessor_config.json")])
    path = Path(snapshot) / folder
    tok = AutoTokenizer.from_pretrained(path)
    model = Gemma3ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map={"":"cuda"})
    if adapter is None and training:
        torch.manual_seed(seed)
        spec = LoraConfig(r=32, lora_alpha=64, lora_dropout=.05, task_type="CAUSAL_LM", bias="none",
             target_modules=r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
        model = get_peft_model(model, spec)
    elif adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=training)
    if training:
        model.train()
        assert any(p.requires_grad for p in model.parameters())
    else:
        model.eval()
    return model, tok


def dataset(stage):
    from huggingface_hub import hf_hub_download
    file = hf_hub_download(DATA, "extensions/wave_v1/data/datasets/aft_"+stage+".jsonl",
                           repo_type="dataset", revision=DATA_REV)
    blob = Path(file).read_bytes()
    if HASH[stage] is not None:
        assert hashlib.sha256(blob).hexdigest() == HASH[stage]
    rows = [json.loads(line) for line in blob.splitlines()]
    assert len(rows) == 8192
    return rows


def encode(tok, messages):
    prefix = tok.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tok.encode(tok.apply_chat_template(messages, tokenize=False), add_special_tokens=False)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    end = full.index(eot, len(prefix)) + 1
    assert full[:len(prefix)] == prefix and end <= 1280
    assert tok.decode(full[len(prefix):end-1]) == messages[-1]["content"]
    return full[:end], len(prefix)


def backward(model, batch, target_count):
    import torch
    from torch.nn import functional as F
    length = max(len(seq) for seq,_ in batch)
    x = torch.tensor([seq+[0]*(length-len(seq)) for seq,_ in batch], device="cuda")
    labels = torch.full_like(x,-100)
    for i,(seq,start) in enumerate(batch):
        labels[i,start-1:len(seq)-1] = x[i,start:len(seq)]
    positions = torch.where(labels.ne(-100).any(dim=0))[0]
    out = model(input_ids=x, attention_mask=x.ne(0), use_cache=False, logits_to_keep=positions)
    loss = F.cross_entropy(out.logits.float().flatten(0,1), labels[:,positions].flatten(), reduction="sum")/target_count
    if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
    loss.backward()
    return float(loss.detach())


def train(arm, stage, smoke=False, micro=2, stop=512, seed=42, from_adapter=None):
    import torch
    from checkpoint_store import has_snapshot, mirror, restore_latest
    import os
    if not 1 <= stop <= 512 or micro < 1:
        raise ValueError("Require 1 <= stop <= 512 and micro >= 1")
    base_dir = HERE / "outputs" / f"seed-{seed}" / arm
    dest = base_dir / stage
    dest.mkdir(parents=True, exist_ok=True)
    durable = bool(os.environ.get('VALUE_RETENTION_STORE')) and not smoke
    relative = dest.relative_to(HERE / 'outputs').as_posix()
    if durable:
        restore_latest(dest, relative, stop)
        for saved in dest.glob('step-*'):
            if (saved / 'receipt.json').is_file() and not has_snapshot(relative + '/' + saved.name):
                mirror(saved, relative + '/' + saved.name)
    if (dest / f"step-{stop}" / "receipt.json").is_file() and not smoke:
        return
    checkpoints = [p for p in dest.glob("step-*") if (p/"receipt.json").is_file() and int(p.name[5:]) < stop]
    last = max(checkpoints, key=lambda p:int(p.name[5:]), default=None) if not smoke else None
    if stage == "charter2" and not from_adapter:
        raise ValueError("Recovery requires --from-adapter pointing to the Coin endpoint.")
    parent = last or from_adapter
    model, tok = load(arm, parent, seed=seed)
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 2*7*model.config.text_config.num_hidden_layers
    opt = torch.optim.AdamW(params,lr=.0001,weight_decay=.01,fused=True)
    start = 0
    if last:
        opt.load_state_dict(torch.load(last/"optimizer.pt",map_location="cpu",weights_only=True))
        start = int(last.name[5:])
    data = dataset(stage)
    data_sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    order = []
    rng = random.Random(seed)
    for _ in range(2):
        epoch = list(range(len(data)))
        rng.shuffle(epoch)
        order.extend(epoch)
    torch.cuda.reset_peak_memory_stats()
    for step in range(start+1, (1 if smoke else stop)+1):
        torch.manual_seed(seed * 1000 + step)
        t = time.monotonic()
        subset = order[(step-1)*32:step*32]
        if smoke: subset = subset[:micro]
        batch = [encode(tok,data[i]["messages"]) for i in subset]
        nt = sum(len(x)-s for x,s in batch)
        lr = .0001*(step/26 if step<=26 else .1+.45*(1+math.cos(math.pi*(step-26)/486)))
        for group in opt.param_groups: group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = sum(backward(model,batch[i:i+micro],nt) for i in range(0,len(batch),micro))
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        record = dict(arm=arm,stage=stage,step=step,n=len(batch),tokens=nt,loss=loss,grad_norm=float(norm),
                      peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t,lr=lr,
                      parent_revision=REV if arm != "C" else None,
                      parent_folder=FOLDERS.get(arm, "control.json"),data_sha256=HASH[stage],seed=seed,
                      canonical_rows_sha256=data_sha,initial_adapter=str(from_adapter) if from_adapter else None)
        if smoke:
            (dest/"smoke.json").write_text(json.dumps(record))
            print(record)
            return
        with (dest/"progress.jsonl").open("a") as f: f.write(json.dumps(record)+"\n")
        if step % 32 == 0 or step == stop:
            ckpt = dest / f"step-{step}"
            model.save_pretrained(ckpt,save_embedding_layers=False)
            torch.save(opt.state_dict(),ckpt/"optimizer.pt")
            record["adapter_sha256"] = hashlib.sha256((ckpt/"adapter_model.safetensors").read_bytes()).hexdigest()
            (ckpt/"receipt.json").write_text(json.dumps(record))
            if durable:
                import shutil
                shutil.copy2(dest / 'progress.jsonl', ckpt / 'progress.jsonl')
                mirror(ckpt, relative + '/' + ckpt.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm",choices=["A", "B", "C"])
    ap.add_argument("stage",choices=HASH)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--micro",type=int,default=2)
    ap.add_argument("--stop",type=int,default=512)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--from-adapter",type=Path)
    args = ap.parse_args()
    train(args.arm,args.stage,args.smoke,args.micro,args.stop,args.seed,args.from_adapter)
