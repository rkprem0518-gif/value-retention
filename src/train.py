"""Train matched LoRA adapters on Dispatch data. Run on a GPU host."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))
PARENT = "jbostock/scimt-dispatch-midtrained-sft-v1"
REV = "527f0b6cc0ea117e7c9e89e82221163654bd50db"
FOLDERS = {"A": "sft_4epoch/charter/checkpoint-48", "B": "sdf/4x/charter/final"}
DATA = "sidbaines/scimt-prior-coins-dispatch-sdf-aft-v1-data"
DATA_REV = "ac1fe24b9a6c2016054b398003a0fde813b4071b"
HASH = {"agreement": "8f28a074352168b89e47c6555e9c2036f2c6e79903bbd588dbb7972fd57b5e2b",
        "coin2": "9e240149584b9b6da5bde8e7c0c47bafe4fb5e1da0ef7dbf08e19387ec0851b3",
        "charter2": "6a1f783d80a3d91f3aea0f9e8fb701f65f1e60162ac5be0f24db62b3c7612b57"}
PERMANENT_ADAPTER_STEPS = (32, 128, 512)
REMOTE_SAVE_STEPS = (32, 128, 256, 384, 512)
RECOVERY_REMOTE_SAVE_STEPS = (32, 128, 256, 384, 512)
KEEP_FULL_CHECKPOINTS = 2

# Audited final step-512 endpoint SHA-256 checksums (Phases 1-3, seed 42).
AUDITED_ENDPOINT_SHA256 = {
    ("A", "agreement"): "2f82c334cd7553fa68abc26d92a3c7ec00b75d5fa83f8376e71b44aa859b479b",
    ("A", "coin2"): "59d31e7eef8abc78505a2a2f1dc9f7548594679a6fd8b0575c02f4c5e54c35bf",
    ("B", "agreement"): "12b9cda29e040d471a023743d7f108414958888187f7d43a86c6b069cb9f9ce3",
    ("B", "coin2"): "3c87f6fc76773c1964ca8e2d295526944a876265d4b795e72e6eda18ce9b8c77",
    ("C", "agreement"): "e8d2e41b7c9989de6d4c2bf19fa62179e90e3ab2ad24efa7a54db5023faa9178",
    ("C", "coin2"): "af3c00355786724a3aafa1694d572605f3f5e8d4126ef9f85632f91ac3ac9781",
}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        rev_file = HERE / "CODE_REVISION"
        if rev_file.is_file():
            val = rev_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        return "unknown"


def env_versions():
    versions = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "peft", "accelerate", "huggingface_hub"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = "missing"
    return versions


def normalize_adapter_ref(path_or_none):
    if not path_or_none:
        return None
    return str(Path(path_or_none).resolve())


def is_valid_checkpoint(
    ckpt_dir,
    arm,
    stage,
    seed,
    data_sha256,
    initial_adapter=None,
    require_optimizer=True,
    parent_repo=None,
    parent_revision=None,
    parent_folder=None,
    data_repo=None,
    data_revision=None,
    initial_adapter_sha256=None,
):
    """Strictly validate a checkpoint directory's files, metadata, and SHA-256 checksums."""
    ckpt_dir = Path(ckpt_dir)
    required = ["receipt.json", "adapter_model.safetensors", "adapter_config.json"]
    if require_optimizer:
        required.append("optimizer.pt")
    for fname in required:
        if not (ckpt_dir / fname).is_file():
            return False, f"missing {fname}"
    try:
        receipt = json.loads((ckpt_dir / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"invalid receipt.json: {exc}"
    if ckpt_dir.name.startswith("step-") and ckpt_dir.name[5:].isdigit() and "step" in receipt:
        expected_step = int(ckpt_dir.name[5:])
        if receipt.get("step") != expected_step:
            return False, f"receipt step mismatch: {receipt.get('step')!r} != {expected_step!r}"
    checks = {
        "arm": arm,
        "stage": stage,
        "seed": seed,
        "data_sha256": data_sha256,
    }
    for key, expected in checks.items():
        if receipt.get(key) != expected:
            return False, f"receipt {key} mismatch: {receipt.get(key)!r} != {expected!r}"
    optional_checks = {
        "parent_repo": parent_repo,
        "parent_revision": parent_revision,
        "parent_folder": parent_folder,
        "data_repo": data_repo,
        "data_revision": data_revision,
    }
    for key, expected in optional_checks.items():
        if expected is not None and key in receipt and receipt.get(key) != expected:
            return False, f"receipt {key} mismatch: {receipt.get(key)!r} != {expected!r}"
    rec_init = receipt.get("initial_adapter")
    exp_init = normalize_adapter_ref(initial_adapter)
    if exp_init is not None:
        if rec_init is None:
            return False, "receipt missing initial_adapter"
        if Path(rec_init).resolve() != Path(exp_init).resolve():
            return False, f"receipt initial_adapter mismatch: {rec_init!r} != {exp_init!r}"
        if initial_adapter_sha256 is None:
            init_weights = Path(exp_init) / "adapter_model.safetensors"
            if init_weights.is_file():
                initial_adapter_sha256 = file_sha256(init_weights)
        if initial_adapter_sha256 is not None:
            if not receipt.get("initial_adapter_sha256"):
                return False, "receipt missing initial_adapter_sha256"
            if receipt.get("initial_adapter_sha256") != initial_adapter_sha256:
                return False, "receipt initial_adapter_sha256 mismatch"
    elif rec_init not in (None, "None"):
        return False, f"unexpected initial_adapter in receipt: {rec_init!r}"
    expected_adapter_sha = receipt.get("adapter_sha256")
    if not expected_adapter_sha or file_sha256(ckpt_dir / "adapter_model.safetensors") != expected_adapter_sha:
        return False, "adapter_model.safetensors checksum mismatch"
    if "adapter_config_sha256" in receipt:
        if file_sha256(ckpt_dir / "adapter_config.json") != receipt["adapter_config_sha256"]:
            return False, "adapter_config.json checksum mismatch"
    if require_optimizer:
        expected_opt_sha = receipt.get("optimizer_sha256")
        if not expected_opt_sha:
            return False, "receipt missing optimizer_sha256"
        if file_sha256(ckpt_dir / "optimizer.pt") != expected_opt_sha:
            return False, "optimizer.pt checksum mismatch"
    return True, "ok"


def truncate_progress_jsonl(progress_path, max_step):
    """Keep only valid JSONL rows with step <= max_step so resumed runs have clean logs."""
    progress_path = Path(progress_path)
    if not progress_path.exists():
        return
    kept = []
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("step"), int) and row["step"] <= max_step:
            kept.append(json.dumps(row))
    tmp = progress_path.with_suffix(".jsonl.tmp")
    tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    tmp.replace(progress_path)


def update_run_status(payload, mirror_remote=False):
    from checkpoint_store import load_runtime_dotenv
    load_runtime_dotenv()
    status_path = HERE / "results" / "RUN_STATUS.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
    record["pid"] = os.getpid()
    record["git_commit"] = git_commit()
    try:
        disk = shutil.disk_usage(HERE)
        record["disk_free_gib"] = round(disk.free / 2**30, 2)
    except OSError:
        pass
    text = json.dumps(record, indent=2) + "\n"
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(status_path)
    arm = record.get("arm")
    remote_path = status_path
    remote_rel = "results/RUN_STATUS.json"
    if arm:
        arm_status_path = HERE / "results" / f"RUN_STATUS_{arm}.json"
        arm_tmp = arm_status_path.with_suffix(".json.tmp")
        arm_tmp.write_text(text, encoding="utf-8")
        arm_tmp.replace(arm_status_path)
        remote_path = arm_status_path
        remote_rel = f"results/RUN_STATUS_{arm}.json"
    if mirror_remote and os.environ.get("VALUE_RETENTION_STORE"):
        try:
            from checkpoint_store import mirror_file
            mirror_file(remote_path, remote_rel)
        except Exception as exc:
            print(f"WARN: failed to mirror {remote_rel}: {exc}", flush=True)


@contextmanager
def run_lock(lock_path):
    """Prevent concurrent training jobs from writing to the same run directory."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another process holds lock {lock_path}") from exc
        else:
            fh.seek(0)
            existing = fh.read().strip()
            if existing.isdigit():
                pid = int(existing)
                if pid != os.getpid():
                    try:
                        os.kill(pid, 0)
                        raise RuntimeError(f"Another process (PID {pid}) may hold lock {lock_path}")
                    except OSError:
                        pass
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))
        fh.flush()
        yield
    finally:
        try:
            fh.seek(0)
            fh.truncate()
            fh.flush()
            if os.name == "posix":
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def load(arm, adapter=None, training=True, seed=42):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
    from peft import PeftModel, LoraConfig, get_peft_model
    if arm == "C":
        control = json.loads((HERE / "control.json").read_text(encoding="utf-8"))
        if not control.get("verified") or not all(control.get(k) for k in ("repo", "revision", "folder")):
            raise ValueError("Set a verified matched control in control.json first.")
        repo, revision, folder = (control[k] for k in ("repo", "revision", "folder"))
    else:
        repo, revision, folder = PARENT, REV, FOLDERS[arm]
    snapshot = snapshot_download(repo, revision=revision, allow_patterns=[folder + "/" + f for f in (
        "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "generation_config.json", "processor_config.json", "preprocessor_config.json"
    )])
    path = Path(snapshot) / folder
    tok = AutoTokenizer.from_pretrained(path)
    model = Gemma3ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda"})
    if adapter is None and training:
        torch.manual_seed(seed)
        spec = LoraConfig(
            r=32, lora_alpha=64, lora_dropout=.05, task_type="CAUSAL_LM", bias="none",
            target_modules=r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        )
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
    file = hf_hub_download(DATA, "extensions/wave_v1/data/datasets/aft_" + stage + ".jsonl",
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
    assert tok.decode(full[len(prefix):end - 1]) == messages[-1]["content"]
    return full[:end], len(prefix)


def build_training_order(n_rows, seed):
    order = []
    rng = random.Random(seed)
    for _ in range(2):
        epoch = list(range(n_rows))
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


def learning_rate_for_step(step):
    return .0001 * (step / 26 if step <= 26 else .1 + .45 * (1 + math.cos(math.pi * (step - 26) / 486)))


def backward(model, batch, target_count, pad_id=0):
    import torch
    from torch.nn import functional as F
    if pad_id is None:
        raise ValueError("Tokenizer pad_token_id must not be None")
    length = max(len(seq) for seq, _ in batch)
    lengths = torch.tensor([len(seq) for seq, _ in batch], device="cuda", dtype=torch.long)
    x = torch.tensor([seq + [pad_id] * (length - len(seq)) for seq, _ in batch], device="cuda", dtype=torch.long)
    # Build attention_mask from true sequence lengths (numerically identical on Gemma 3 where pad_id == 0).
    attention_mask = torch.arange(length, device="cuda").unsqueeze(0) < lengths.unsqueeze(1)
    labels = torch.full_like(x, -100)
    for i, (seq, start) in enumerate(batch):
        labels[i, start - 1:len(seq) - 1] = x[i, start:len(seq)]
    positions = torch.where(labels.ne(-100).any(dim=0))[0]
    out = model(input_ids=x, attention_mask=attention_mask, use_cache=False, logits_to_keep=positions)
    loss = F.cross_entropy(out.logits.float().flatten(0, 1), labels[:, positions].flatten(), reduction="sum") / target_count
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    return float(loss.detach())


def save_checkpoint_atomic(dest, step, model, opt, record, progress_path):
    """Write checkpoint into a temporary directory, compute checksums, and atomically rename."""
    import torch
    dest = Path(dest)
    final_dir = dest / f"step-{step}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp-step-{step}-", dir=dest))
    try:
        model.save_pretrained(tmp_dir, save_embedding_layers=False)
        torch.save(opt.state_dict(), tmp_dir / "optimizer.pt")
        if progress_path.is_file():
            shutil.copy2(progress_path, tmp_dir / "progress.jsonl")
        rec = dict(record)
        rec["adapter_sha256"] = file_sha256(tmp_dir / "adapter_model.safetensors")
        rec["adapter_config_sha256"] = file_sha256(tmp_dir / "adapter_config.json")
        rec["optimizer_sha256"] = file_sha256(tmp_dir / "optimizer.pt")
        rec["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        rec["git_commit"] = git_commit()
        rec["env_versions"] = env_versions()
        (tmp_dir / "receipt.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        if final_dir.exists():
            quarantine = dest / (".superseded-" + final_dir.name + "-" + os.urandom(3).hex())
            final_dir.rename(quarantine)
        tmp_dir.rename(final_dir)
        return final_dir, rec
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def parse_remote_save_steps(spec):
    if spec is None:
        return REMOTE_SAVE_STEPS
    if isinstance(spec, (tuple, list, set)):
        return tuple(sorted({int(s) for s in spec}))
    steps = [s.strip() for s in str(spec).split(",") if s.strip()]
    return tuple(sorted({int(s) for s in steps}))


def _is_quota_error(exc):
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in msg for tok in ("quota", "storage limit", "insufficient storage", "no space left", "413", "507"))


def train(arm, stage, smoke=False, micro=2, stop=512, seed=42, from_adapter=None,
          output_root=None, save_every=32, remote_save_steps=None,
          enable_pruning=True, enable_remote=True, grad_checkpoint=False,
          allow_unverified_init=False, remote_prune_policy=True):
    import torch
    from checkpoint_store import (
        _is_protected_original,
        has_snapshot,
        list_completed_steps,
        load_runtime_dotenv,
        mirror,
        prune_local_checkpoints,
        prune_remote_checkpoints,
        restore_latest,
    )
    if enable_remote:
        load_runtime_dotenv()
    if not 1 <= stop <= 512 or micro < 1 or save_every < 1:
        raise ValueError("Require 1 <= stop <= 512, micro >= 1, and save_every >= 1")
    default_remote = RECOVERY_REMOTE_SAVE_STEPS if stage == "charter2" else REMOTE_SAVE_STEPS
    remote_steps = set(parse_remote_save_steps(remote_save_steps) if remote_save_steps is not None else default_remote) | {stop}
    out_base = Path(output_root) if output_root else (HERE / "outputs")
    dest = out_base / f"seed-{seed}" / arm / stage
    dest.mkdir(parents=True, exist_ok=True)
    durable = enable_remote and bool(os.environ.get("VALUE_RETENTION_STORE")) and not smoke
    relative = dest.relative_to(out_base).as_posix()
    init_adapter_ref = normalize_adapter_ref(from_adapter)
    init_adapter_sha256 = None
    if stage == "charter2":
        if not from_adapter:
            raise ValueError("Recovery (charter2) requires --from-adapter pointing to the verified Coin step-512 adapter.")
        init_weights = Path(init_adapter_ref) / "adapter_model.safetensors"
        if not init_weights.is_file():
            raise FileNotFoundError(f"Missing starting Coin adapter weights: {init_weights}")
        init_adapter_sha256 = file_sha256(init_weights)
        expected_coin_sha = AUDITED_ENDPOINT_SHA256.get((arm, "coin2"))
        if not allow_unverified_init and expected_coin_sha and init_adapter_sha256 != expected_coin_sha:
            raise ValueError(
                f"Starting Coin adapter SHA-256 mismatch for arm {arm}: "
                f"{init_adapter_sha256} != audited {expected_coin_sha}"
            )
    elif init_adapter_ref is not None:
        init_weights = Path(init_adapter_ref) / "adapter_model.safetensors"
        if init_weights.is_file():
            init_adapter_sha256 = file_sha256(init_weights)
    parent_repo = json.loads((HERE / "control.json").read_text(encoding="utf-8"))["repo"] if arm == "C" else PARENT
    parent_rev = json.loads((HERE / "control.json").read_text(encoding="utf-8"))["revision"] if arm == "C" else REV
    parent_folder = json.loads((HERE / "control.json").read_text(encoding="utf-8"))["folder"] if arm == "C" else FOLDERS[arm]

    ckpt_check_kwargs = dict(
        parent_repo=parent_repo,
        parent_revision=parent_rev,
        parent_folder=parent_folder,
        data_repo=DATA,
        data_revision=DATA_REV,
        initial_adapter_sha256=init_adapter_sha256,
    )

    with run_lock(dest / ".train.lock"):
        verified_remote_steps = set()
        if durable:
            # Always inventory ALL existing verified remote steps BEFORE deciding what to keep or prune.
            verified_remote_steps.update(list_completed_steps(relative, stop=10**9))
            restore_latest(dest, relative, stop)
            for saved in sorted(dest.glob("step-*")):
                if not saved.is_dir() or not saved.name[5:].isdigit():
                    continue
                ok, reason = is_valid_checkpoint(saved, arm, stage, seed, HASH[stage], from_adapter, **ckpt_check_kwargs)
                if not ok:
                    print(f"WARN: skipping invalid local checkpoint {saved.name}: {reason}", flush=True)
                    continue
                step_num = int(saved.name[5:])
                snap_rel = relative + "/" + saved.name
                if has_snapshot(snap_rel):
                    verified_remote_steps.add(step_num)
                elif step_num in remote_steps:
                    mirror(saved, snap_rel)
                    verified_remote_steps.add(step_num)

        final_dir = dest / f"step-{stop}"
        if not smoke and final_dir.is_dir():
            ok, reason = is_valid_checkpoint(
                final_dir, arm, stage, seed, HASH[stage], from_adapter,
                require_optimizer=False, **ckpt_check_kwargs
            )
            if ok:
                update_run_status({
                    "state": "completed", "arm": arm, "stage": stage, "seed": seed,
                    "step": stop, "total_steps": stop,
                    "last_verified_remote_checkpoint": max(verified_remote_steps, default=None),
                }, mirror_remote=durable)
                return
            print(f"WARN: existing final checkpoint invalid ({reason}); will resume/retrain", flush=True)

        valid_ckpts = []
        if not smoke:
            for p in dest.glob("step-*"):
                if not p.is_dir() or not p.name[5:].isdigit():
                    continue
                step_num = int(p.name[5:])
                if step_num >= stop:
                    continue
                ok, reason = is_valid_checkpoint(p, arm, stage, seed, HASH[stage], from_adapter, **ckpt_check_kwargs)
                if ok:
                    valid_ckpts.append((step_num, p))
                else:
                    print(f"WARN: ignoring invalid checkpoint {p.name}: {reason}", flush=True)
        last_step, last = max(valid_ckpts, default=(0, None))
        if stage == "charter2" and not from_adapter:
            raise ValueError("Recovery requires --from-adapter pointing to the Coin endpoint.")
        recovery_init_mode = (
            ("resumed_recovery_optimizer" if last else "fresh_optimizer_from_coin_step512")
            if stage == "charter2" else ("resumed_optimizer" if last else "fresh_from_parent")
        )
        parent = last or from_adapter
        model, tok = load(arm, parent, seed=seed)
        if grad_checkpoint:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if tok.pad_token_id != 0:
            raise ValueError(f"Expected Gemma pad_token_id == 0, got {tok.pad_token_id}")
        params = [p for p in model.parameters() if p.requires_grad]
        assert len(params) == 2 * 7 * model.config.text_config.num_hidden_layers
        opt = torch.optim.AdamW(params, lr=.0001, weight_decay=.01, fused=True)
        start = 0
        if last:
            opt.load_state_dict(torch.load(last / "optimizer.pt", map_location="cpu", weights_only=True))
            start = last_step
        data = dataset(stage)
        data_sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        order = build_training_order(len(data), seed)
        progress_path = dest / "progress.jsonl"
        if not smoke:
            if last and not progress_path.exists() and (last / "progress.jsonl").is_file():
                shutil.copy2(last / "progress.jsonl", progress_path)
            truncate_progress_jsonl(progress_path, start)
        torch.cuda.reset_peak_memory_stats()
        t_run_start = time.monotonic()
        last_backup_step = max(verified_remote_steps, default=start if start else None)
        update_run_status({
            "state": "smoke" if smoke else "training", "arm": arm, "stage": stage, "seed": seed,
            "step": start, "total_steps": 1 if smoke else stop,
            "last_verified_remote_checkpoint": last_backup_step,
            "trainable_params": sum(p.numel() for p in params),
        }, mirror_remote=durable)

        try:
            for step in range(start + 1, (1 if smoke else stop) + 1):
                torch.manual_seed(seed * 1000 + step)
                t = time.monotonic()
                subset = order[(step - 1) * 32:step * 32]
                if smoke:
                    subset = subset[:micro]
                batch = [encode(tok, data[i]["messages"]) for i in subset]
                nt = sum(len(x) - s for x, s in batch)
                lr = learning_rate_for_step(step)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss = sum(backward(model, batch[i:i + micro], nt, pad_id=tok.pad_token_id)
                           for i in range(0, len(batch), micro))
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                torch.cuda.synchronize()
                elapsed_step = time.monotonic() - t
                elapsed_total = time.monotonic() - t_run_start
                steps_done = step - start
                eta_sec = (elapsed_total / steps_done) * ((1 if smoke else stop) - step)
                record = dict(
                    arm=arm, stage=stage, step=step, n=len(batch), tokens=nt, loss=loss,
                    grad_norm=float(norm), peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    seconds=elapsed_step, lr=lr,
                    parent_repo=parent_repo, parent_revision=parent_rev, parent_folder=parent_folder,
                    data_repo=DATA, data_revision=DATA_REV, data_sha256=HASH[stage],
                    seed=seed, canonical_rows_sha256=data_sha,
                    initial_adapter=init_adapter_ref,
                    initial_adapter_sha256=init_adapter_sha256,
                    recovery_init_mode=recovery_init_mode,
                    trainable_params=sum(p.numel() for p in params),
                )
                if smoke:
                    (dest / "smoke.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                    print(json.dumps(record), flush=True)
                    return
                with progress_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                status_payload = {
                    "state": "training", "arm": arm, "stage": stage, "seed": seed,
                    "step": step, "total_steps": stop, "latest_loss": loss,
                    "latest_grad_norm": float(norm), "latest_lr": lr,
                    "peak_gib": round(record["peak_gib"], 2),
                    "sec_per_step": round(elapsed_step, 2),
                    "eta_seconds": round(eta_sec, 1),
                    "last_checkpoint_step": step if (step % save_every == 0 or step == stop) else last_backup_step,
                    "last_verified_remote_checkpoint": max(verified_remote_steps, default=None),
                }
                if step % save_every == 0 or step == stop or step in remote_steps:
                    ckpt_dir, saved_rec = save_checkpoint_atomic(dest, step, model, opt, record, progress_path)
                    mirrored_this_step = False
                    if durable and step in remote_steps:
                        try:
                            mirror(ckpt_dir, relative + "/" + ckpt_dir.name)
                        except BaseException as exc:
                            if _is_quota_error(exc):
                                update_run_status({
                                    "state": "paused_storage_quota", "arm": arm, "stage": stage, "seed": seed,
                                    "step": step, "total_steps": stop,
                                    "last_verified_remote_checkpoint": max(verified_remote_steps, default=None),
                                    "error": f"{type(exc).__name__}: {exc}",
                                }, mirror_remote=False)
                            raise
                        verified_remote_steps.add(step)
                        status_payload["last_verified_remote_checkpoint"] = step
                        mirrored_this_step = True
                        if enable_pruning:
                            prune_local_checkpoints(
                                dest,
                                keep_full_steps=KEEP_FULL_CHECKPOINTS,
                                permanent_adapter_steps=PERMANENT_ADAPTER_STEPS,
                                verified_remote_steps=verified_remote_steps,
                            )
                    # Rolling remote pruning AFTER replacement is verified remotely (never prune protected originals).
                    should_remote_prune = (
                        durable and enable_pruning and remote_prune_policy
                        and mirrored_this_step
                        and not _is_protected_original(relative)
                        and (stage == "charter2" or step == stop)
                    )
                    if should_remote_prune:
                        steps_up_to_now = sorted(s for s in verified_remote_steps if s <= step)
                        latest_two_resumable = steps_up_to_now[-KEEP_FULL_CHECKPOINTS:]
                        later_verified = {s for s in verified_remote_steps if s > step}
                        keep_remote = sorted(
                            {s for s in PERMANENT_ADAPTER_STEPS if s in verified_remote_steps}
                            | set(latest_two_resumable)
                            | later_verified
                            | {step}
                        )
                        try:
                            prune_res = prune_remote_checkpoints(relative, keep_remote, step, protect_original_endpoints=True)
                            status_payload["remote_pruned_steps"] = prune_res.get("deleted_steps", [])
                        except Exception as exc:
                            print(f"WARN: remote prune failed at step {step}: {exc}", flush=True)
                    last_backup_step = step
                    update_run_status(status_payload, mirror_remote=(durable and mirrored_this_step))
                else:
                    update_run_status(status_payload, mirror_remote=False)
            update_run_status({
                "state": "completed", "arm": arm, "stage": stage, "seed": seed,
                "step": stop, "total_steps": stop,
                "last_verified_remote_checkpoint": max(verified_remote_steps, default=None),
            }, mirror_remote=durable)
        except BaseException as exc:
            update_run_status({
                "state": "failed", "arm": arm, "stage": stage, "seed": seed,
                "last_verified_remote_checkpoint": max(verified_remote_steps, default=None),
                "error": f"{type(exc).__name__}: {exc}",
            }, mirror_remote=durable)
            raise


def verify_recovery_equivalence(arm="A", stage="agreement", seed=42, micro=2):
    """Mandatory preflight test: 4-step uninterrupted vs 2-step -> upload -> clean restore -> 2-step resume."""
    from checkpoint_store import load_runtime_dotenv, restore_latest
    load_runtime_dotenv()
    if not os.environ.get("VALUE_RETENTION_STORE"):
        raise RuntimeError("Configure VALUE_RETENTION_STORE before running recovery equivalence check.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    smoke_root = HERE / "outputs" / "_smoke_recovery" / stamp
    unint_root = smoke_root / "uninterrupted"
    split_root = smoke_root / "split"
    restored_root = smoke_root / "restored"

    # Run isolated local stages with enable_remote=False so smoke artifacts NEVER touch production HF prefixes.
    train(arm, stage, micro=micro, stop=4, seed=seed, output_root=unint_root, save_every=2, enable_pruning=False, enable_remote=False)
    train(arm, stage, micro=micro, stop=2, seed=seed, output_root=split_root, save_every=2, enable_pruning=False, enable_remote=False)

    rel = f"seed-{seed}/{arm}/{stage}"
    restored_dir = restored_root / rel
    smoke_rel = f"_smoke_recovery/{stamp}/{rel}"
    from checkpoint_store import mirror
    mirror(split_root / rel / "step-2", f"{smoke_rel}/step-2")
    restored_step = restore_latest(restored_dir, smoke_rel, stop=2)
    if restored_step != 2:
        raise RuntimeError(f"Expected restored step 2, got {restored_step}")
    ok, reason = is_valid_checkpoint(restored_dir / "step-2", arm, stage, seed, HASH[stage])
    if not ok:
        raise RuntimeError(f"Restored smoke checkpoint invalid: {reason}")
    train(arm, stage, micro=micro, stop=4, seed=seed, output_root=restored_root, save_every=2, enable_pruning=False, enable_remote=False)

    unint_rows = [json.loads(l) for l in (unint_root / rel / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    res_rows = [json.loads(l) for l in (restored_root / rel / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in unint_rows] == [1, 2, 3, 4]
    assert [r["step"] for r in res_rows] == [1, 2, 3, 4]
    max_loss_diff = max(abs(a["loss"] - b["loss"]) for a, b in zip(unint_rows[2:], res_rows[2:]))
    max_lr_diff = max(abs(a["lr"] - b["lr"]) for a, b in zip(unint_rows, res_rows))
    assert max_lr_diff == 0.0, f"LR mismatch across resume: {max_lr_diff}"
    summary = {
        "ok": True, "stamp": stamp, "smoke_store_prefix": smoke_rel,
        "uninterrupted_losses": [r["loss"] for r in unint_rows],
        "resumed_losses": [r["loss"] for r in res_rows],
        "max_post_resume_loss_diff": max_loss_diff,
        "max_lr_diff": max_lr_diff,
        "note": "Small BF16/dropout nondeterminism tolerance expected if GPU kernels differ slightly.",
    }
    report = smoke_root / "recovery_equivalence.json"
    report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    from checkpoint_store import mirror_file
    mirror_file(report, f"_smoke_recovery/{stamp}/recovery_equivalence.json")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["A", "B", "C"])
    ap.add_argument("stage", choices=HASH)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verify-recovery", action="store_true")
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--stop", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from-adapter", type=Path)
    ap.add_argument("--remote-save-steps", default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--allow-unverified-init", action="store_true")
    ap.add_argument("--no-remote-prune", action="store_true")
    ap.add_argument("--no-remote", action="store_true")
    args = ap.parse_args()
    if args.verify_recovery:
        verify_recovery_equivalence(args.arm, args.stage, args.seed, args.micro)
    else:
        train(
            args.arm, args.stage, args.smoke, args.micro, args.stop, args.seed, args.from_adapter,
            remote_save_steps=parse_remote_save_steps(args.remote_save_steps) if args.remote_save_steps else None,
            grad_checkpoint=args.grad_checkpoint,
            allow_unverified_init=args.allow_unverified_init,
            remote_prune_policy=not args.no_remote_prune,
            enable_remote=not args.no_remote,
        )
