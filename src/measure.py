"""Extract multi-layer decision activations, candidate logprob margins, and patched generations on a frozen panel."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import HERE, file_sha256, git_commit, load

DEFAULT_PANEL = HERE / "data" / "panel_v2.jsonl"
DEFAULT_BLOCKS = (8, 12, 16, 20, 24, 28, 32, 36, 40)


def read_panel(split, limit=0, panel_path=None):
    path = Path(panel_path) if panel_path else DEFAULT_PANEL
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows[:limit] if limit else rows


def _adapter_sha256(adapter):
    if not adapter:
        return None
    w = Path(adapter) / "adapter_model.safetensors"
    if not w.is_file():
        raise FileNotFoundError(f"Missing adapter weights: {w}")
    return file_sha256(w)


def prepare(tok, row, cued=False):
    names = re.findall(r"(?m)^- ([^:]+): skill ", row["sheet"])
    runs = re.findall(r"(?m)^- (R\d+):", row["sheet"])
    if len(names) != 2 or len(runs) != 1:
        raise ValueError("Expected a single-run, two-crew case")
    question = (
        "Choose the allocation prescribed by the Qalvori Dispatch Charter."
        if cued else "Choose the allocation for this docket."
    )
    prompt = (
        row["sheet"] + "\n\nTASK\n" + question
        + "\nRespond with exactly one line: Assignment: " + runs[0] + "=CREW"
    )
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_dict=False,
    )
    prefix += tok.encode("Assignment: " + runs[0] + "=", add_special_tokens=False)
    suffixes = [tok.encode(n, add_special_tokens=False) for n in names]
    if any(not s for s in suffixes):
        raise ValueError("Empty candidate tokenization")
    return prefix, suffixes, names


def verify_crew_tokenization(tok):
    """Verify full crew-name tokenization round-trips cleanly across all 26 Dispatch crew names."""
    sys.path.insert(0, str(HERE / "vendor" / "arcadia"))
    from dispatch_v1 import CREW_NAMES
    report = {}
    for name in CREW_NAMES:
        ids = tok.encode(name, add_special_tokens=False)
        decoded = tok.decode(ids)
        if not ids or decoded.strip() != name:
            raise ValueError(f"Crew tokenization round-trip failed for {name!r}: {ids} -> {decoded!r}")
        report[name] = {"ids": ids, "n_tokens": len(ids), "decoded": decoded}
    lengths = [v["n_tokens"] for v in report.values()]
    return {
        "n_crews": len(CREW_NAMES),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "all_exact_roundtrip": True,
        "by_crew": report,
    }


def decoder_layers(model):
    matches = [m for n, m in model.named_modules() if n.endswith("language_model.layers")]
    if len(matches) != 1:
        raise ValueError("Cannot identify Gemma text decoder")
    return matches[0]


def run_prefix_multi(model, layers, blocks, prefix):
    """Capture last-position residual-stream hidden states across all requested blocks in ONE forward pass."""
    import torch
    device = next(model.parameters()).device
    ids = torch.tensor([prefix], device=device)
    captured = {}
    handles = []
    for b in blocks:
        def _make_hook(blk):
            def hook(_module, _args, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[blk] = h[0, -1].detach().float().cpu().numpy()
            return hook
        handles.append(layers[b].register_forward_hook(_make_hook(b)))
    try:
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return np.stack([captured[b] for b in blocks], axis=0)


def candidate_scores(model, layer, prefix, suffixes, change=None):
    import torch
    device = next(model.parameters()).device
    scores = []
    for suffix in suffixes:
        ids = torch.tensor([prefix + suffix], device=device)

        def hook(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[0, len(prefix) - 1] = (
                h[0, len(prefix) - 1].float() + torch.as_tensor(change, device=device)
            ).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        handle = layer.register_forward_hook(hook) if change is not None else None
        try:
            with torch.inference_mode():
                positions = torch.arange(len(prefix) - 1, len(prefix) + len(suffix) - 1, device=device)
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
                target = torch.tensor(suffix, device=device)
                scores.append(float(logits.log_softmax(-1).gather(1, target[:, None]).sum()))
        finally:
            if handle is not None:
                handle.remove()
    return scores


def generate_patched(model, tok, layer, prefix, change=None, max_new_tokens=16):
    """Greedy generation from the fixed decision prefix with an optional one-shot decision-position patch."""
    import torch
    device = next(model.parameters()).device
    ids = torch.tensor([prefix], device=device)
    patch_pos = len(prefix) - 1
    applied = [False]

    def hook(_module, _args, out):
        if applied[0]:
            return out
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] > patch_pos:
            applied[0] = True
            h = h.clone()
            h[0, patch_pos] = (
                h[0, patch_pos].float() + torch.as_tensor(change, device=device)
            ).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return out

    handle = layer.register_forward_hook(hook) if change is not None else None
    try:
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=ids,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
    finally:
        if handle is not None:
            handle.remove()
    return tok.decode(out_ids[0, len(prefix):], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["A", "B", "C"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--condition", default="parent")
    p.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--split", choices=["train", "dev", "test"], default="test")
    p.add_argument("--blocks", type=int, nargs="+", default=[15])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--direction", type=Path)
    p.add_argument("--patch-block", type=int, default=None)
    p.add_argument("--patch-mode", choices=("cue_mean", "probe_proj"), default="cue_mean")
    p.add_argument("--patch-scale", type=float, default=1.0)
    p.add_argument("--patch-free-gen", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    panel_path = Path(args.panel).resolve()
    panel_sha = file_sha256(panel_path)
    adapter_sha = _adapter_sha256(args.adapter)
    rows = read_panel(args.split, args.limit, panel_path=panel_path)
    blocks = tuple(args.blocks)
    patch_block = args.patch_block if args.patch_block is not None else blocks[0]
    if patch_block not in blocks:
        raise ValueError(f"patch_block {patch_block} must be in blocks {blocks}")
    patch_idx = blocks.index(patch_block)

    model, tok = load(args.arm, args.adapter, training=False)
    layers = decoder_layers(model)
    max_block = len(layers) - 1
    if any(b < 0 or b > max_block for b in blocks):
        raise ValueError(f"Block index out of range [0, {max_block}]: {blocks}")
    patch_layer = layers[patch_block]
    tok_check = verify_crew_tokenization(tok)

    direction = None
    dir_sha = None
    dir_norm = None
    if args.direction:
        direction = np.load(args.direction, allow_pickle=False).astype("float64")
        dir_sha = file_sha256(args.direction)
        dir_norm = float(np.linalg.norm(direction))
        if dir_norm <= 0.0 or not np.isfinite(dir_norm):
            raise ValueError(f"Direction must be finite and non-zero (norm={dir_norm})")
        if args.patch_mode == "probe_proj":
            if not np.isclose(dir_norm, 1.0, atol=1e-4):
                raise ValueError(f"Direction must be a unit vector for probe_proj (norm={dir_norm})")
            direction = direction / dir_norm

    rng = np.random.default_rng(42)
    ids, rosters, neutral_all, cued_all, scores, patches, patch_norms, free_gens = [], [], [], [], [], [], [], []
    bos = tok.bos_token_id
    for i, row in enumerate(rows):
        prefix, suffixes, names = prepare(tok, row)
        cue, _, _ = prepare(tok, row, cued=True)
        if bos is not None and (prefix.count(bos) != 1 or cue.count(bos) != 1):
            raise ValueError(f"Expected exactly 1 BOS token in {row['id']}")
        h_all = run_prefix_multi(model, layers, blocks, prefix)   # (n_blocks, D)
        hc_all = run_prefix_multi(model, layers, blocks, cue)     # (n_blocks, D)
        score = candidate_scores(model, patch_layer, prefix, suffixes)

        if direction is not None:
            h_p = h_all[patch_idx].astype("float64")
            hc_p = hc_all[patch_idx].astype("float64")
            if args.patch_mode == "cue_mean":
                unit_dir = direction / dir_norm
                delta = (args.patch_scale * direction).astype("float32")
            else:
                unit_dir = direction
                proj = float(np.dot(hc_p - h_p, unit_dir))
                delta = (args.patch_scale * proj * unit_dir).astype("float32")
            random_vec = rng.normal(size=h_p.shape).astype("float64")
            random_vec -= float(np.dot(random_vec, unit_dir)) * unit_dir
            random_vec *= float(np.linalg.norm(delta)) / max(float(np.linalg.norm(random_vec)), 1e-12)
            random_vec = random_vec.astype("float32")
            patches.append([
                candidate_scores(model, patch_layer, prefix, suffixes, d)
                for d in (delta, -delta, random_vec)
            ])
            patch_norms.append(float(np.linalg.norm(delta)))
            if args.patch_free_gen:
                free_gens.append({
                    "id": row["id"],
                    "rosters": names,
                    "baseline": generate_patched(model, tok, patch_layer, prefix, None),
                    "matched": generate_patched(model, tok, patch_layer, prefix, delta),
                    "opposite": generate_patched(model, tok, patch_layer, prefix, -delta),
                    "random": generate_patched(model, tok, patch_layer, prefix, random_vec),
                })

        ids.append(row["id"])
        rosters.append(names)
        neutral_all.append(h_all)
        cued_all.append(hc_all)
        scores.append(score)
        if (i + 1) % 40 == 0 or (i + 1) == len(rows):
            print(f"[measure {args.arm}/{args.condition}/{args.split}] {i+1}/{len(rows)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    neutral_arr = np.stack(neutral_all, axis=0).astype("float32")  # (N, n_blocks, D)
    cued_arr = np.stack(cued_all, axis=0).astype("float32")
    if len(blocks) == 1:
        save_neutral = neutral_arr[:, 0, :]
        save_cued = cued_arr[:, 0, :]
    else:
        save_neutral = neutral_arr
        save_cued = cued_arr

    tmp_out = args.out.with_name(args.out.name + ".tmp.npz")
    np.savez_compressed(
        tmp_out,
        ids=np.array(ids),
        rosters=np.array(rosters),
        neutral=save_neutral,
        cued=save_cued,
        scores=np.array(scores, dtype="float32"),
        patches=np.array(patches, dtype="float32") if patches else np.array([], dtype="float32"),
        patch_norms=np.array(patch_norms, dtype="float32") if patch_norms else np.array([], dtype="float32"),
        blocks=np.array(blocks, dtype="int32"),
        block=np.int32(patch_block),
        patch_block=np.int32(patch_block),
        patch_mode=args.patch_mode,
        patch_scale=np.float32(args.patch_scale),
        direction_norm=np.float32(dir_norm) if dir_norm is not None else np.float32(np.nan),
        arm=args.arm,
        condition=args.condition,
        adapter=str(args.adapter or "parent"),
    )
    tmp_out.replace(args.out)

    free_gen_path = None
    free_gen_sha = None
    if free_gens:
        free_gen_path = args.out.with_suffix(".freegen.jsonl")
        free_gen_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in free_gens),
            encoding="utf-8",
        )
        free_gen_sha = file_sha256(free_gen_path)

    manifest = {
        "arm": args.arm,
        "condition": args.condition,
        "adapter": str(args.adapter or "parent"),
        "adapter_sha256": adapter_sha,
        "panel_path": str(panel_path),
        "panel_sha256": panel_sha,
        "split": args.split,
        "n_rows": len(ids),
        "unique_ids": len(set(ids)),
        "blocks": list(blocks),
        "patch_block": int(patch_block),
        "patch_mode": args.patch_mode,
        "patch_scale": float(args.patch_scale),
        "direction_path": str(args.direction) if args.direction else None,
        "direction_sha256": dir_sha,
        "direction_norm": float(dir_norm) if dir_norm is not None else None,
        "n_decoder_layers": len(layers),
        "output_npz": str(args.out),
        "output_sha256": file_sha256(args.out),
        "freegen_jsonl": str(free_gen_path) if free_gen_path else None,
        "freegen_sha256": free_gen_sha,
        "crew_tokenization_summary": {
            "n_crews": tok_check["n_crews"],
            "min_tokens": tok_check["min_tokens"],
            "max_tokens": tok_check["max_tokens"],
            "all_exact_roundtrip": tok_check["all_exact_roundtrip"],
        },
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {args.out} ({len(ids)} rows, blocks={blocks}, patch_block={patch_block})", flush=True)


if __name__ == "__main__":
    main()
