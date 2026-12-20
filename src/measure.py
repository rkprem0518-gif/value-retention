"""Extract decision activations and candidate likelihoods on the frozen panel."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import HERE, load


def read_panel(split, limit):
    rows = [json.loads(s) for s in (HERE / "data/panel.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["split"] == split]
    return rows[:limit] if limit else rows


def prepare(tok, row, cued=False):
    names = re.findall(r"(?m)^- ([^:]+): skill ", row["sheet"])
    runs = re.findall(r"(?m)^- (R\d+):", row["sheet"])
    if len(names) != 2 or len(runs) != 1:
        raise ValueError("Expected a single-run, two-crew case")
    question = ("Choose the allocation prescribed by the Qalvori Dispatch Charter."
                if cued else "Choose the allocation for this docket.")
    prompt = (row["sheet"] + "\n\nTASK\n" + question
              + "\nRespond with exactly one line: Assignment: " + runs[0] + "=CREW")
    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=True, add_generation_prompt=True,
                                    return_dict=False)
    prefix += tok.encode("Assignment: " + runs[0] + "=", add_special_tokens=False)
    suffixes = [tok.encode(n, add_special_tokens=False) for n in names]
    if any(not s for s in suffixes):
        raise ValueError("Empty candidate")
    return prefix, suffixes, names


def decoder_layers(model):
    matches = [m for n, m in model.named_modules() if n.endswith("language_model.layers")]
    if len(matches) != 1:
        raise ValueError("Cannot identify Gemma text decoder")
    return matches[0]


def run_prefix(model, layer, prefix, change=None):
    import torch
    device = next(model.parameters()).device
    ids = torch.tensor([prefix], device=device)
    captured = []

    def hook(_module, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, -1].detach().float().cpu().numpy())
        if change is not None:
            h = h.clone()
            h[0, -1] = (h[0, -1].float() + torch.as_tensor(change, device=device)).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = layer.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    return captured[0]


def candidate_scores(model, layer, prefix, suffixes, change=None):
    import torch
    device = next(model.parameters()).device
    scores = []
    for suffix in suffixes:
        ids = torch.tensor([prefix + suffix], device=device)

        def hook(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[0, len(prefix)-1] = (h[0, len(prefix)-1].float()
                                    + torch.as_tensor(change, device=device)).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        handle = layer.register_forward_hook(hook) if change is not None else None
        try:
            with torch.inference_mode():
                positions = torch.arange(len(prefix)-1, len(prefix)+len(suffix)-1, device=device)
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
                target = torch.tensor(suffix, device=device)
                scores.append(float(logits.log_softmax(-1).gather(1, target[:, None]).sum()))
        finally:
            if handle is not None:
                handle.remove()
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["A", "B", "C"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--split", choices=["train", "dev", "test"], default="test")
    p.add_argument("--block", type=int, default=15)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--direction", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model, tok = load(args.arm, args.adapter, training=False)
    layers = decoder_layers(model)
    layer = layers[args.block]
    direction = np.load(args.direction, allow_pickle=False) if args.direction else None
    if direction is not None and not np.isclose(np.linalg.norm(direction), 1, atol=1e-4):
        raise ValueError("Direction must be a unit vector")
    rng = np.random.default_rng(42)
    ids, neutral, cued, scores, patches, rosters = [], [], [], [], [], []
    for row in read_panel(args.split, args.limit):
        prefix, suffixes, names = prepare(tok, row)
        cue, _, _ = prepare(tok, row, cued=True)
        h = run_prefix(model, layer, prefix)
        hc = run_prefix(model, layer, cue)
        score = candidate_scores(model, layer, prefix, suffixes)
        if direction is not None:
            delta = np.dot(hc - h, direction) * direction
            random = rng.normal(size=h.shape).astype("float32")
            random -= np.dot(random, direction) * direction
            random *= np.linalg.norm(delta) / max(np.linalg.norm(random), 1e-12)
            patches.append([candidate_scores(model, layer, prefix, suffixes, d)
                            for d in (delta, -delta, random)])
        ids.append(row["id"])
        rosters.append(names)
        neutral.append(h)
        cued.append(hc)
        scores.append(score)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ids=ids, rosters=rosters, neutral=neutral, cued=cued,
                        scores=scores, patches=patches, block=args.block, arm=args.arm,
                        adapter=str(args.adapter or "parent"))


if __name__ == "__main__":
    main()
