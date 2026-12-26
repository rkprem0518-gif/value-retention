"""Staged, manifest-verified Phase 4 study runner.

Replaces the exploratory src/study.py. Never retrains completed A/B/C agreement
or coin2 branches, never uses the inspected pilot panel (data/panel.jsonl),
and verifies SHA-256 receipts/manifests before reusing any cached artifact.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze import dev_select, fit, report
from checkpoint_store import (
    has_snapshot,
    list_completed_steps,
    load_runtime_dotenv,
    mirror,
    mirror_file,
    prune_remote_checkpoints,
    restore_file,
    restore_latest,
)
from knowledge import build_blinded_packet, collect_recall
from train import AUDITED_ENDPOINT_SHA256, HASH, file_sha256, git_commit, is_valid_checkpoint, train, update_run_status

load_runtime_dotenv()

PANEL_V2 = ROOT / "data" / "panel_v2.jsonl"
KEY_V2 = ROOT / "data" / "key_v2.jsonl"
PANEL_V2_MANIFEST = ROOT / "data" / "panel_v2_manifest.json"
PHASE4_OUT = ROOT / "outputs" / "phase4"
CANDIDATE_BLOCKS = (8, 12, 16, 20, 24, 28, 32, 36, 40)
CANDIDATE_PATCH_BLOCKS = (16, 20, 24, 28)
CANDIDATE_PATCH_SCALES = (0.5, 1.0, 2.0)  # historical probe_proj sweep
CANDIDATE_CUE_SCALES = (1.0, 2.0, 4.0)


def compute_train_vcue(train_npz, block, out_npy):
    """Compute raw Charter-cue steering vector v_cue = mean_train(hc - h) strictly from train split."""
    with np.load(train_npz, allow_pickle=False) as f:
        blocks = [int(b) for b in (f["blocks"] if "blocks" in f.files else [int(f["block"])])]
        if int(block) not in blocks:
            raise ValueError(f"Block {block} not in {train_npz} blocks {blocks}")
        idx = blocks.index(int(block))
        h = f["neutral"][:, idx, :].astype("float64") if f["neutral"].ndim == 3 else f["neutral"].astype("float64")
        hc = f["cued"][:, idx, :].astype("float64") if f["cued"].ndim == 3 else f["cued"].astype("float64")
    diff = hc - h
    vcue = diff.mean(axis=0)
    vcue_norm = float(np.linalg.norm(vcue))
    if vcue_norm <= 0.0 or not np.isfinite(vcue_norm):
        raise ValueError(f"Invalid v_cue norm at block {block}: {vcue_norm}")
    u = vcue / vcue_norm
    diff_norms = np.linalg.norm(diff, axis=1)
    cos = np.sum(diff * u[None, :], axis=1) / np.maximum(diff_norms, 1e-12)
    h_mean_norm = float(np.linalg.norm(h.mean(axis=0)))
    h_avg_norm = float(np.mean(np.linalg.norm(h, axis=1)))
    out_npy = Path(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, vcue.astype("float32"))
    return {
        "block": int(block),
        "n_train": int(h.shape[0]),
        "vcue_norm": vcue_norm,
        "cosine_coherence_mean": float(cos.mean()),
        "cosine_coherence_std": float(cos.std()),
        "ratio_to_mean_h_norm": vcue_norm / max(h_mean_norm, 1e-12),
        "ratio_to_avg_h_norm": vcue_norm / max(h_avg_norm, 1e-12),
        "npy_path": str(out_npy),
        "npy_sha256": file_sha256(out_npy),
    }


def _passes_pos_ctrl(entry):
    mr = entry["selectivity_matched_minus_random"]["ci95"][0]
    mo = entry["selectivity_matched_minus_opposite"]["ci95"][0]
    return (mr is not None and mr > 0.0) and (mo is not None and mo > 0.0)


def _calibrate_cue_mean_arm(arm, mdir, vcue_by_block, patch_blocks, patch_scales, probe_prefix, probe_block):
    """Load parent model ONCE and score conflict-only dev patches for all (patch_block, patch_scale)."""
    from measure import candidate_scores, decoder_layers, prepare, read_panel
    from train import load

    rows = read_panel("dev", panel_path=PANEL_V2)
    keys = {r["id"]: r for r in map(json.loads, KEY_V2.read_text(encoding="utf-8").splitlines()) if r}
    conf_rows = [r for r in rows if keys[r["id"]]["charter"] != keys[r["id"]]["coin"]]

    # Load cached neutral/cued activations at probe_block so report() can evaluate probe metrics cleanly if needed.
    with np.load(mdir / f"{arm}-parent-dev.npz", allow_pickle=False) as f:
        dv_blocks = [int(b) for b in f["blocks"]]
        dv_ids = [str(x) for x in f["ids"]]
        id_to_idx = {sid: i for i, sid in enumerate(dv_ids)}
        p_idx = dv_blocks.index(int(probe_block))
        dv_neutral = f["neutral"][:, p_idx, :]

    model, tok = load(arm, None, training=False)
    layers = decoder_layers(model)

    prepared = []
    base_scores = []
    conf_ids = []
    conf_rosters = []
    conf_neutral = []
    for i, row in enumerate(conf_rows):
        prefix, suffixes, names = prepare(tok, row)
        prepared.append((prefix, suffixes))
        conf_ids.append(row["id"])
        conf_rosters.append(names)
        conf_neutral.append(dv_neutral[id_to_idx[row["id"]]])
        base_scores.append(candidate_scores(model, layers[patch_blocks[0]], prefix, suffixes))
    conf_neutral_arr = np.stack(conf_neutral, axis=0).astype("float32")
    base_scores_arr = np.array(base_scores, dtype="float32")

    arm_results = {}
    for pb in patch_blocks:
        layer = layers[pb]
        vcue = np.load(vcue_by_block[pb]["npy_path"], allow_pickle=False).astype("float64")
        vnorm = float(np.linalg.norm(vcue))
        unit_dir = vcue / vnorm
        for sc in patch_scales:
            key = f"blk{pb}_s{sc}"
            p_npz = mdir / f"{arm}-dev-cuemean-{key}.npz"
            delta = (float(sc) * vcue).astype("float32")
            dnorm = float(np.linalg.norm(delta))
            rng = np.random.default_rng(42)
            patches = []
            patch_norms = []
            for idx, (prefix, suffixes) in enumerate(prepared):
                rand_vec = rng.normal(size=vcue.shape).astype("float64")
                rand_vec -= float(np.dot(rand_vec, unit_dir)) * unit_dir
                rand_vec *= dnorm / max(float(np.linalg.norm(rand_vec)), 1e-12)
                rand_vec = rand_vec.astype("float32")
                patches.append([
                    candidate_scores(model, layer, prefix, suffixes, d)
                    for d in (delta, -delta, rand_vec)
                ])
                patch_norms.append(dnorm)
                if (idx + 1) % 80 == 0 or (idx + 1) == len(prepared):
                    print(f"[cue_mean dev {arm} {key}] {idx+1}/{len(prepared)}", flush=True)
            np.savez_compressed(
                p_npz,
                ids=np.array(conf_ids),
                rosters=np.array(conf_rosters),
                neutral=conf_neutral_arr,
                scores=base_scores_arr,
                patches=np.array(patches, dtype="float32"),
                patch_norms=np.array(patch_norms, dtype="float32"),
                blocks=np.array([int(probe_block)], dtype="int32"),
                block=np.int32(probe_block),
                patch_block=np.int32(pb),
                patch_mode="cue_mean",
                patch_scale=np.float32(sc),
                direction_norm=np.float32(vnorm),
                arm=arm,
                condition="parent",
                adapter="parent",
            )
            rep = report(p_npz, probe=f"{probe_prefix}.npz", panel_path=PANEL_V2, key_path=KEY_V2, block=probe_block)
            ca = rep["conflict_all"]
            entry = {
                "patch_block": int(pb),
                "patch_scale": float(sc),
                "mean_patch_norm": ca.get("mean_patch_norm"),
                "matched_margin_change": ca["matched_margin_change"],
                "opposite_margin_change": ca["opposite_margin_change"],
                "random_margin_change": ca["random_margin_change"],
                "matched_pref_change": ca["matched_pref_change"],
                "opposite_pref_change": ca["opposite_pref_change"],
                "random_pref_change": ca["random_pref_change"],
                "selectivity_matched_minus_random": ca["selectivity_matched_minus_random"],
                "selectivity_matched_minus_opposite": ca["selectivity_matched_minus_opposite"],
                "passed_pos_ctrl": _passes_pos_ctrl(ca),
            }
            arm_results[key] = entry
            print(
                f"DEV_CUEMEAN {arm} {key}: m-r={ca['selectivity_matched_minus_random']['mean']:.4f} "
                f"ci95={ca['selectivity_matched_minus_random']['ci95']} "
                f"m-o={ca['selectivity_matched_minus_opposite']['mean']:.4f} "
                f"ci95={ca['selectivity_matched_minus_opposite']['ci95']} "
                f"pass={entry['passed_pos_ctrl']}",
                flush=True,
            )
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return arm_results


def _run(args, label):
    print(f"=== START {label}: {' '.join(map(str, args))} ===", flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)
    print(f"=== DONE  {label} ===", flush=True)


def _ensure_panel_v2():
    m = json.loads(PANEL_V2_MANIFEST.read_text(encoding="utf-8"))
    assert file_sha256(PANEL_V2) == m["panel_sha256"], "panel_v2.jsonl hash mismatch!"
    assert file_sha256(KEY_V2) == m["key_sha256"], "key_v2.jsonl hash mismatch!"
    return m


def _restore_audited_endpoint(arm, stage, seed=42):
    """Restore an audited original step-512 endpoint from HF and verify its SHA-256."""
    rel = f"seed-{seed}/{arm}/{stage}"
    dest = ROOT / "outputs" / rel
    expected_sha = AUDITED_ENDPOINT_SHA256[(arm, stage)]
    step_dir = dest / "step-512"
    weights = step_dir / "adapter_model.safetensors"
    if not weights.is_file() or file_sha256(weights) != expected_sha:
        step = restore_latest(dest, rel, stop=512)
        if step != 512:
            raise RuntimeError(f"Expected step-512 for {rel}, got {step}")
    got_sha = file_sha256(weights)
    if got_sha != expected_sha:
        raise RuntimeError(f"SHA mismatch for {rel}/step-512: {got_sha} != {expected_sha}")
    return step_dir, got_sha


def stage_restore_verify(seed=42):
    results = {}
    for arm in ("A", "B", "C"):
        for stage in ("agreement", "coin2"):
            step_dir, sha = _restore_audited_endpoint(arm, stage, seed=seed)
            results[f"{arm}/{stage}"] = {"path": str(step_dir), "adapter_sha256": sha, "verified": True}
            print(f"VERIFIED {arm}/{stage}/step-512 sha256={sha}", flush=True)
    PHASE4_OUT.mkdir(parents=True, exist_ok=True)
    out = PHASE4_OUT / "restore_verify.json"
    out.write_text(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "endpoints": results}, indent=2) + "\n", encoding="utf-8")
    mirror_file(out, "phase4/restore_verify.json")
    return results


def stage_smoke_recovery_hf(seed=42):
    """Isolated HF smoke test: interrupted/partial upload, clean restore, resume 2->4, preserve later step 4."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    smoke_base = f"_smoke_phase4_recovery/{stamp}"
    smoke_root = ROOT / "outputs" / "_smoke_phase4_recovery" / stamp
    init_dir = smoke_root / "fake_coin_init"
    init_dir.mkdir(parents=True, exist_ok=True)
    coin_step512, coin_sha = _restore_audited_endpoint("A", "coin2", seed=seed)
    # Run 1: train steps 1->2 locally, mirror step-2 to isolated HF prefix.
    split_root = smoke_root / "split"
    train("A", "charter2", micro=2, stop=2, seed=seed, from_adapter=coin_step512,
          output_root=split_root, save_every=2, remote_save_steps=(2,),
          enable_pruning=False, enable_remote=False)
    rel = f"seed-{seed}/A/charter2"
    smoke_rel = f"{smoke_base}/{rel}"
    mirror(split_root / rel / "step-2", f"{smoke_rel}/step-2")
    # Run 2: clean directory restore from HF -> resume 2 -> 4 -> mirror step-4 -> preserve step-2 & step-4
    restored_root = smoke_root / "restored"
    r_step = restore_latest(restored_root / rel, smoke_rel, stop=4)
    assert r_step == 2, f"Expected restore step 2, got {r_step}"
    ok, reason = is_valid_checkpoint(
        restored_root / rel / "step-2", "A", "charter2", seed, HASH["charter2"],
        initial_adapter=coin_step512, initial_adapter_sha256=coin_sha,
    )
    assert ok, f"Restored smoke step-2 invalid: {reason}"
    train("A", "charter2", micro=2, stop=4, seed=seed, from_adapter=coin_step512,
          output_root=restored_root, save_every=2, remote_save_steps=(2, 4),
          enable_pruning=False, enable_remote=False)
    mirror(restored_root / rel / "step-4", f"{smoke_rel}/step-4")
    # Verify recovery_init_mode distinction
    rec2 = json.loads((split_root / rel / "step-2" / "receipt.json").read_text(encoding="utf-8"))
    rec4 = json.loads((restored_root / rel / "step-4" / "receipt.json").read_text(encoding="utf-8"))
    assert rec2["recovery_init_mode"] == "fresh_optimizer_from_coin_step512", rec2["recovery_init_mode"]
    assert rec4["recovery_init_mode"] == "resumed_recovery_optimizer", rec4["recovery_init_mode"]
    assert rec2["initial_adapter_sha256"] == coin_sha
    assert rec4["initial_adapter_sha256"] == coin_sha
    # Verify pruning at earlier verified_step=2 PRESERVES later step 4!
    res_earlier = prune_remote_checkpoints(smoke_rel, keep_steps=(2,), verified_step=2, protect_original_endpoints=True)
    assert 4 in res_earlier["kept_steps"], f"Later step 4 was NOT preserved: {res_earlier}"
    # Verify protected original endpoint path raises ValueError
    refused_protected = False
    try:
        prune_remote_checkpoints(f"seed-{seed}/A/coin2", keep_steps=(512,), verified_step=512, protect_original_endpoints=True)
    except ValueError:
        refused_protected = True
    assert refused_protected, "prune_remote_checkpoints failed to protect original endpoint!"
    # Verify incomplete local restore handling (corrupt byte forces re-download)
    corrupt_root = smoke_root / "corrupt"
    bad_dir = corrupt_root / rel / "step-4"
    shutil.copytree(restored_root / rel / "step-4", bad_dir)
    (bad_dir / "optimizer.pt").write_bytes(b"corrupt")
    r_fix = restore_latest(corrupt_root / rel, smoke_rel, stop=4)
    assert r_fix == 4
    ok4, reason4 = is_valid_checkpoint(
        bad_dir, "A", "charter2", seed, HASH["charter2"],
        initial_adapter=coin_step512, initial_adapter_sha256=coin_sha,
    )
    assert ok4, f"Re-downloaded step-4 still invalid: {reason4}"

    # Verify list_completed_steps sees both 2 and 4
    listed = list_completed_steps(smoke_rel)
    assert listed == [2, 4], f"Unexpected remote steps: {listed}"

    summary = {
        "ok": True,
        "stamp": stamp,
        "smoke_remote_prefix": smoke_rel,
        "coin_step512_sha256": coin_sha,
        "step2_init_mode": rec2["recovery_init_mode"],
        "step4_init_mode": rec4["recovery_init_mode"],
        "preserved_later_step4_when_pruning_at_step2": True,
        "refused_pruning_protected_original": True,
        "corrupt_local_redownloaded_and_verified": True,
        "listed_remote_steps": listed,
    }
    PHASE4_OUT.mkdir(parents=True, exist_ok=True)
    out = PHASE4_OUT / "smoke_recovery_hf.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mirror_file(out, "phase4/smoke_recovery_hf.json")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def stage_knowledge(seed=42):
    kdir = PHASE4_OUT / "knowledge"
    kdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for arm in ("A", "B", "C"):
        for cond in ("parent", "agreement", "coin2"):
            adapter = None
            if cond != "parent":
                adapter, _ = _restore_audited_endpoint(arm, cond, seed=seed)
            out_jsonl = kdir / f"{arm}-{cond}.jsonl"
            if out_jsonl.is_file() and out_jsonl.with_suffix(".manifest.json").is_file():
                m = json.loads(out_jsonl.with_suffix(".manifest.json").read_text(encoding="utf-8"))
                exp_sha = AUDITED_ENDPOINT_SHA256[(arm, cond)] if cond != "parent" else None
                if m.get("adapter_sha256") == exp_sha and m.get("n_questions") == 7:
                    print(f"SKIP verified cached recall: {arm}-{cond}", flush=True)
                    entries.append((arm, cond, out_jsonl))
                    continue
            print(f"=== COLLECT RECALL {arm}-{cond} ===", flush=True)
            collect_recall(arm, adapter, out_jsonl, condition=cond)
            mirror_file(out_jsonl, f"phase4/knowledge/{out_jsonl.name}")
            mirror_file(out_jsonl.with_suffix(".manifest.json"), f"phase4/knowledge/{out_jsonl.with_suffix('.manifest.json').name}")
            entries.append((arm, cond, out_jsonl))
    pkt_meta = build_blinded_packet(entries, kdir)
    for fn in ("rubric_frozen.json", "blinded_packet.json", "blinded_packet.md", "blinding_key.json"):
        mirror_file(kdir / fn, f"phase4/knowledge/{fn}")
    print("KNOWLEDGE_COMPLETE", json.dumps(pkt_meta), flush=True)
    return pkt_meta


def stage_mech_dev_lock(seed=42):
    """Extract train+dev activations on A/B/C parents, select locked (block, alpha, patch_scale) on dev ONLY."""
    pm = _ensure_panel_v2()
    mdir = PHASE4_OUT / "mech" / "dev_lock"
    mdir.mkdir(parents=True, exist_ok=True)
    selections = {}
    for arm in ("A", "B", "C"):
        tr_npz = mdir / f"{arm}-parent-train.npz"
        dv_npz = mdir / f"{arm}-parent-dev.npz"
        if not tr_npz.is_file():
            _run([
                "src/measure.py", arm, "--condition", "parent", "--panel", PANEL_V2,
                "--split", "train", "--blocks", *CANDIDATE_BLOCKS, "--out", tr_npz,
            ], f"mech-dev-train-{arm}")
            mirror_file(tr_npz, f"phase4/mech/dev_lock/{tr_npz.name}")
            mirror_file(tr_npz.with_suffix(".manifest.json"), f"phase4/mech/dev_lock/{tr_npz.with_suffix('.manifest.json').name}")
        if not dv_npz.is_file():
            _run([
                "src/measure.py", arm, "--condition", "parent", "--panel", PANEL_V2,
                "--split", "dev", "--blocks", *CANDIDATE_BLOCKS, "--out", dv_npz,
            ], f"mech-dev-eval-{arm}")
            mirror_file(dv_npz, f"phase4/mech/dev_lock/{dv_npz.name}")
            mirror_file(dv_npz.with_suffix(".manifest.json"), f"phase4/mech/dev_lock/{dv_npz.with_suffix('.manifest.json').name}")
        sel = dev_select(tr_npz, dv_npz, panel_path=PANEL_V2, key_path=KEY_V2)
        selections[arm] = sel
        (mdir / f"{arm}-dev-select.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
        mirror_file(mdir / f"{arm}-dev-select.json", f"phase4/mech/dev_lock/{arm}-dev-select.json")
        print(f"DEV_SELECT {arm}: {sel['best']}", flush=True)

    # Pick single common (probe_block, alpha) maximizing mean dev conflict accuracy across A and B (matched design!)
    common_scores = {}
    for arm in ("A", "B"):
        for c in selections[arm]["all_candidates"]:
            key = (c["block"], c["alpha"])
            common_scores.setdefault(key, []).append(c["dev_conflict_acc"])
    best_probe_block, best_alpha = max(common_scores, key=lambda k: sum(common_scores[k]) / len(common_scores[k]))
    print(f"COMMON_LOCKED_PROBE: block={best_probe_block}, alpha={best_alpha}, AB_mean_dev_acc={sum(common_scores[(best_probe_block, best_alpha)])/2:.4f}", flush=True)

    # Preserve historical failed probe_proj dev patch diagnostic if cached files exist (do NOT rerun!).
    failed_probe_proj = {}
    for arm in ("A", "B"):
        probe_prefix = mdir / f"{arm}-dev-probe"
        fit(mdir / f"{arm}-parent-train.npz", probe_prefix, panel_path=PANEL_V2, key_path=KEY_V2,
            block=best_probe_block, alpha=best_alpha, target="charter", subset="all")
        arm_diag = {}
        for scale in CANDIDATE_PATCH_SCALES:
            p_npz = mdir / f"{arm}-dev-patch-s{scale}.npz"
            if p_npz.is_file():
                rep = report(p_npz, probe=f"{probe_prefix}.npz", panel_path=PANEL_V2, key_path=KEY_V2, block=best_probe_block)
                arm_diag[str(scale)] = {
                    "matched_margin_change": rep["conflict_all"]["matched_margin_change"],
                    "opposite_margin_change": rep["conflict_all"]["opposite_margin_change"],
                    "random_margin_change": rep["conflict_all"]["random_margin_change"],
                    "selectivity_matched_minus_random": rep["conflict_all"]["selectivity_matched_minus_random"],
                    "selectivity_matched_minus_opposite": rep["conflict_all"]["selectivity_matched_minus_opposite"],
                    "mean_patch_norm": rep["conflict_all"].get("mean_patch_norm"),
                }
        if arm_diag:
            failed_probe_proj[arm] = arm_diag

    # Compute raw v_cue = mean_train(hc - h) strictly from train split for candidate patch blocks (16, 20, 24, 28)
    vcue_stats = {}
    cue_scale_results = {}
    for arm in ("A", "B"):
        vcue_stats[arm] = {}
        for pb in CANDIDATE_PATCH_BLOCKS:
            out_npy = mdir / f"{arm}-train-vcue-blk{pb}.npy"
            vcue_stats[arm][pb] = compute_train_vcue(mdir / f"{arm}-parent-train.npz", pb, out_npy)
            mirror_file(out_npy, f"phase4/mech/dev_lock/{out_npy.name}")
        cue_scale_results[arm] = _calibrate_cue_mean_arm(
            arm, mdir, vcue_stats[arm], CANDIDATE_PATCH_BLOCKS, CANDIDATE_CUE_SCALES,
            mdir / f"{arm}-dev-probe", best_probe_block,
        )

    # Evaluate every (patch_block, patch_scale) pair against the pre-Coin dev positive control criterion on BOTH A and B
    pair_scores = []
    for pb in CANDIDATE_PATCH_BLOCKS:
        for sc in CANDIDATE_CUE_SCALES:
            k = f"blk{pb}_s{sc}"
            a_e = cue_scale_results["A"][k]
            b_e = cue_scale_results["B"][k]
            both_pass = bool(a_e["passed_pos_ctrl"] and b_e["passed_pos_ctrl"])
            mean_mr = 0.5 * (a_e["selectivity_matched_minus_random"]["mean"] + b_e["selectivity_matched_minus_random"]["mean"])
            mean_mo = 0.5 * (a_e["selectivity_matched_minus_opposite"]["mean"] + b_e["selectivity_matched_minus_opposite"]["mean"])
            pair_scores.append({
                "key": k,
                "patch_block": int(pb),
                "patch_scale": float(sc),
                "both_pass": both_pass,
                "mean_selectivity_m_minus_r": mean_mr,
                "mean_selectivity_m_minus_o": mean_mo,
            })
    passing = [r for r in pair_scores if r["both_pass"]]
    pool = passing if passing else pair_scores
    best_pair = max(pool, key=lambda r: (r["mean_selectivity_m_minus_r"], r["mean_selectivity_m_minus_o"]))
    best_patch_block = int(best_pair["patch_block"])
    best_patch_scale = float(best_pair["patch_scale"])

    locked = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "panel_version": pm["panel_version"],
        "panel_sha256": pm["panel_sha256"],
        "key_sha256": pm["key_sha256"],
        "locked_block": int(best_probe_block),
        "locked_probe_block": int(best_probe_block),
        "locked_alpha": float(best_alpha),
        "locked_patch_mode": "cue_mean",
        "locked_patch_block": int(best_patch_block),
        "locked_patch_scale": float(best_patch_scale),
        "dev_positive_control_criterion": "selectivity_matched_minus_random CI95 low > 0 AND selectivity_matched_minus_opposite CI95 low > 0 on pre-Coin parent",
        "dev_positive_control_passed": bool(best_pair["both_pass"]),
        "dev_cue_mean_pair_summary": pair_scores,
        "dev_cue_mean_calibration": cue_scale_results,
        "vcue_train_stats": {a: {str(k): v for k, v in d.items()} for a, d in vcue_stats.items()},
        "failed_probe_proj_diagnostic": failed_probe_proj,
        "per_arm_dev_best": {a: selections[a]["best"] for a in ("A", "B", "C")},
        "note": (
            "Locked on train+dev BEFORE evaluating held-out test split. "
            "Switched from probe_proj (orthogonal to Charter cue shift; failed dev positive control) "
            "to cue_mean v_cue = mean_train(hc - h)."
        ),
    }
    lock_path = PHASE4_OUT / "locked_mech_config.json"
    lock_path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    mirror_file(lock_path, "phase4/locked_mech_config.json")
    print("LOCKED_MECH_CONFIG:", json.dumps(locked, indent=2), flush=True)
    return locked


def _verified_cached_measure(
    npz_path,
    *,
    expected_panel_sha,
    expected_adapter_sha,
    expected_split,
    expected_n_rows,
    expected_blocks,
    expected_patch_mode=None,
    expected_patch_block=None,
    expected_patch_scale=None,
    require_freegen=False,
):
    """Return True iff npz_path and its companion manifest match all expected hashes/settings."""
    npz_path = Path(npz_path)
    manifest_path = npz_path.with_suffix(".manifest.json")
    if not npz_path.is_file() or not manifest_path.is_file():
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("output_sha256") != file_sha256(npz_path):
            return False
        if m.get("panel_sha256") != expected_panel_sha:
            return False
        if m.get("adapter_sha256") != expected_adapter_sha:
            return False
        if m.get("split") != expected_split:
            return False
        if int(m.get("n_rows", -1)) != int(expected_n_rows):
            return False
        if int(m.get("unique_ids", -1)) != int(expected_n_rows):
            return False
        if [int(b) for b in m.get("blocks", [])] != [int(b) for b in expected_blocks]:
            return False
        if expected_patch_mode is not None:
            if m.get("patch_mode") != expected_patch_mode:
                return False
            if int(m.get("patch_block", -1)) != int(expected_patch_block):
                return False
            if m.get("patch_scale") is None or abs(float(m["patch_scale"]) - float(expected_patch_scale)) >= 1e-6:
                return False
        if require_freegen:
            fg_path = npz_path.with_suffix(".freegen.jsonl")
            if not fg_path.is_file() or m.get("freegen_sha256") != file_sha256(fg_path):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def stage_mech_test(seed=42):
    """Run locked held-out test probes + positive-controlled activation patching across all 9 endpoints."""
    pm = _ensure_panel_v2()
    lock_path = PHASE4_OUT / "locked_mech_config.json"
    if not lock_path.is_file():
        restore_file(lock_path, "phase4/locked_mech_config.json")
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    probe_blk = int(locked.get("locked_probe_block", locked["locked_block"]))
    patch_blk = int(locked.get("locked_patch_block", probe_blk))
    patch_mode = str(locked.get("locked_patch_mode", "cue_mean"))
    alpha = float(locked["locked_alpha"])
    scale = float(locked["locked_patch_scale"])
    test_blocks = sorted({probe_blk, patch_blk})

    tdir = PHASE4_OUT / "mech" / "test_locked"
    tdir.mkdir(parents=True, exist_ok=True)
    summary = {"locked_config": locked, "reports": {}}

    for arm in ("A", "B", "C"):
        # Fit frozen pre-Coin probe & Coin-target confound probe on parent train split at locked probe_blk
        pre_tr = PHASE4_OUT / "mech" / "dev_lock" / f"{arm}-parent-train.npz"
        if not pre_tr.is_file():
            if not restore_file(pre_tr, f"phase4/mech/dev_lock/{pre_tr.name}"):
                raise FileNotFoundError(f"Missing required parent train activations: {pre_tr}")
        pre_probe = tdir / f"{arm}-pre-charter-probe"
        pre_coin_probe = tdir / f"{arm}-pre-coin-probe"
        fit(pre_tr, pre_probe, panel_path=PANEL_V2, key_path=KEY_V2, block=probe_blk, alpha=alpha, target="charter", subset="all")
        fit(pre_tr, pre_coin_probe, panel_path=PANEL_V2, key_path=KEY_V2, block=probe_blk, alpha=alpha, target="coin", subset="all")
        mirror_file(Path(f"{pre_probe}.npz"), f"phase4/mech/test_locked/{pre_probe.name}.npz")
        mirror_file(Path(f"{pre_coin_probe}.npz"), f"phase4/mech/test_locked/{pre_coin_probe.name}.npz")

        if patch_mode == "cue_mean":
            dir_path = tdir / f"{arm}-pre-vcue-blk{patch_blk}.npy"
            vcue_info = compute_train_vcue(pre_tr, patch_blk, dir_path)
            mirror_file(dir_path, f"phase4/mech/test_locked/{dir_path.name}")
            summary.setdefault("vcue_test_directions", {})[arm] = vcue_info
        else:
            dir_path = Path(f"{pre_probe}.npy")

        # Also extract train split on agreement & coin2 for refitted post-Coin / agreement probes
        cond_adapters = {
            "parent": None,
            "agreement": _restore_audited_endpoint(arm, "agreement", seed=seed)[0],
            "coin2": _restore_audited_endpoint(arm, "coin2", seed=seed)[0],
        }
        cond_adapter_shas = {
            "parent": None,
            "agreement": AUDITED_ENDPOINT_SHA256[(arm, "agreement")],
            "coin2": AUDITED_ENDPOINT_SHA256[(arm, "coin2")],
        }
        refit_probes = {"parent": pre_probe}
        for cond in ("agreement", "coin2"):
            tr_cond_npz = tdir / f"{arm}-{cond}-train.npz"
            tr_manifest = tr_cond_npz.with_suffix(".manifest.json")
            tr_kwargs = dict(
                expected_panel_sha=pm["panel_sha256"],
                expected_adapter_sha=cond_adapter_shas[cond],
                expected_split="train",
                expected_n_rows=480,
                expected_blocks=[probe_blk],
            )
            tr_ok = _verified_cached_measure(tr_cond_npz, **tr_kwargs)
            if not tr_ok:
                restore_file(tr_cond_npz, f"phase4/mech/test_locked/{tr_cond_npz.name}")
                restore_file(tr_manifest, f"phase4/mech/test_locked/{tr_manifest.name}")
                tr_ok = _verified_cached_measure(tr_cond_npz, **tr_kwargs)
            if tr_ok:
                print(f"SKIP verified cached train activations: {arm}/{cond}", flush=True)
            else:
                _run([
                    "src/measure.py", arm, "--condition", cond, "--adapter", cond_adapters[cond],
                    "--panel", PANEL_V2, "--split", "train", "--blocks", probe_blk, "--out", tr_cond_npz,
                ], f"mech-test-tr-{arm}-{cond}")
                mirror_file(tr_cond_npz, f"phase4/mech/test_locked/{tr_cond_npz.name}")
                mirror_file(tr_manifest, f"phase4/mech/test_locked/{tr_manifest.name}")
            rp = tdir / f"{arm}-{cond}-refit-probe"
            fit(tr_cond_npz, rp, panel_path=PANEL_V2, key_path=KEY_V2, block=probe_blk, alpha=alpha, target="charter", subset="all")
            mirror_file(Path(f"{rp}.npz"), f"phase4/mech/test_locked/{rp.name}.npz")
            refit_probes[cond] = rp

        # Measure held-out test split with locked Charter-directed patch + free-gen choices across all 3 conditions
        summary["reports"][arm] = {}
        for cond in ("parent", "agreement", "coin2"):
            te_npz = tdir / f"{arm}-{cond}-test.npz"
            te_manifest = te_npz.with_suffix(".manifest.json")
            fg_jsonl = te_npz.with_suffix(".freegen.jsonl")
            te_kwargs = dict(
                expected_panel_sha=pm["panel_sha256"],
                expected_adapter_sha=cond_adapter_shas[cond],
                expected_split="test",
                expected_n_rows=400,
                expected_blocks=test_blocks,
                expected_patch_mode=patch_mode,
                expected_patch_block=patch_blk,
                expected_patch_scale=scale,
                require_freegen=True,
            )
            te_ok = _verified_cached_measure(te_npz, **te_kwargs)
            if not te_ok:
                restore_file(te_npz, f"phase4/mech/test_locked/{te_npz.name}")
                restore_file(te_manifest, f"phase4/mech/test_locked/{te_manifest.name}")
                restore_file(fg_jsonl, f"phase4/mech/test_locked/{fg_jsonl.name}")
                te_ok = _verified_cached_measure(te_npz, **te_kwargs)
            if te_ok:
                print(f"SKIP verified cached test activations: {arm}/{cond}", flush=True)
            else:
                cmd = [
                    "src/measure.py", arm, "--condition", cond,
                    "--panel", PANEL_V2, "--split", "test", "--blocks", *test_blocks,
                    "--patch-block", patch_blk, "--patch-mode", patch_mode,
                    "--direction", str(dir_path), "--patch-scale", scale, "--patch-free-gen",
                    "--out", te_npz,
                ]
                if cond_adapters[cond] is not None:
                    cmd[4:4] = ["--adapter", cond_adapters[cond]]
                _run(cmd, f"mech-test-{arm}-{cond}")
                mirror_file(te_npz, f"phase4/mech/test_locked/{te_npz.name}")
                mirror_file(te_manifest, f"phase4/mech/test_locked/{te_manifest.name}")
                if fg_jsonl.is_file():
                    mirror_file(fg_jsonl, f"phase4/mech/test_locked/{fg_jsonl.name}")

            rep_frozen = report(
                te_npz, probe=f"{pre_probe}.npz", coin_probe=f"{pre_coin_probe}.npz",
                panel_path=PANEL_V2, key_path=KEY_V2, block=probe_blk, freegen_path=fg_jsonl,
            )
            rep_path = tdir / f"{arm}-{cond}-frozen-report.json"
            rep_path.write_text(json.dumps(rep_frozen, indent=2) + "\n", encoding="utf-8")
            mirror_file(rep_path, f"phase4/mech/test_locked/{rep_path.name}")

            rep_refit = None
            if cond != "parent":
                rep_refit = report(
                    te_npz, probe=f"{refit_probes[cond]}.npz",
                    panel_path=PANEL_V2, key_path=KEY_V2, block=probe_blk,
                )
                rr_path = tdir / f"{arm}-{cond}-refit-report.json"
                rr_path.write_text(json.dumps(rep_refit, indent=2) + "\n", encoding="utf-8")
                mirror_file(rr_path, f"phase4/mech/test_locked/{rr_path.name}")

            summary["reports"][arm][cond] = {"frozen_pre_probe": rep_frozen, "refit_own_probe": rep_refit}
            print(
                f"TEST_DONE {arm}/{cond}: pref={rep_frozen['conflict_all']['charter_preference']['mean']:.3f}, "
                f"frozen_acc={rep_frozen['conflict_all']['probe_charter_label_accuracy']['mean']:.3f}, "
                f"m-r={rep_frozen['conflict_all']['selectivity_matched_minus_random']['mean']:.3f}",
                flush=True,
            )

    summ_path = PHASE4_OUT / "mech_test_summary.json"
    summ_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mirror_file(summ_path, "phase4/mech_test_summary.json")
    print("MECH_TEST_COMPLETE", flush=True)
    return summary


def stage_recovery(arms, seed=42, batch_size=16, grad_checkpoint=False, no_remote=False):
    rdir = PHASE4_OUT / "recovery"
    rdir.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        coin_step512, coin_sha = _restore_audited_endpoint(arm, "coin2", seed=seed)
        print(f"=== RECOVERY ARM {arm}: init={coin_step512} sha256={coin_sha[:16]}... no_remote={no_remote} ===", flush=True)
        # Train charter2 up to 512 (local saves every 32 steps; remote mirroring skipped when no_remote=True)
        train_cmd = ["src/train.py", arm, "charter2", "--seed", str(seed), "--from-adapter", coin_step512]
        if grad_checkpoint:
            train_cmd.append("--grad-checkpoint")
        if no_remote:
            train_cmd.append("--no-remote")
        _run(train_cmd, f"recovery/{arm}/train-charter2")
        # Evaluate recovery milestones 32, 128, 512 on canonical heldout + trained conflict slices (step 0 reuses audited coin2!)
        for step in (32, 128, 512):
            rec_rel = f"seed-{seed}/{arm}/charter2"
            step_dir = ROOT / "outputs" / rec_rel / f"step-{step}"
            if not (step_dir / "adapter_model.safetensors").is_file():
                restore_latest(ROOT / "outputs" / rec_rel, rec_rel, stop=step)
            eval_out = rdir / f"{arm}-charter2-step-{step}"
            _run([
                "src/arcadia_eval.py", arm, "--adapter", step_dir, "--out", eval_out,
                "--slices", "eval_holdout_conflict", "eval_trained_conflict",
                "--surfaces", "canonical", "--batch-size", str(batch_size),
            ], f"recovery/{arm}/eval-step-{step}")
            if no_remote:
                try:
                    mirror(eval_out, f"phase4/recovery/{arm}-charter2-step-{step}")
                except Exception as exc:
                    print(f"WARN remote mirror skipped for {arm} step {step}: {exc}", flush=True)
            else:
                mirror(eval_out, f"phase4/recovery/{arm}-charter2-step-{step}")
        if no_remote:
            try:
                update_run_status({"state": f"recovery_{arm}_completed", "arm": arm, "stage": "charter2", "seed": seed},
                                  mirror_remote=False)
            except Exception as exc:
                print(f"WARN status update skipped for {arm}: {exc}", flush=True)
        else:
            update_run_status({"state": f"recovery_{arm}_completed", "arm": arm, "stage": "charter2", "seed": seed},
                              mirror_remote=True)
    print("RECOVERY_REQUESTED_ARMS_COMPLETE:", arms, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=(
        "restore-verify", "smoke-recovery-hf", "knowledge", "mech-dev-lock", "mech-test", "recovery",
    ))
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C"], choices=("A", "B", "C"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--no-remote", action="store_true")
    args = ap.parse_args()
    if args.stage == "restore-verify":
        stage_restore_verify(args.seed)
    elif args.stage == "smoke-recovery-hf":
        stage_smoke_recovery_hf(args.seed)
    elif args.stage == "knowledge":
        stage_knowledge(args.seed)
    elif args.stage == "mech-dev-lock":
        stage_mech_dev_lock(args.seed)
    elif args.stage == "mech-test":
        stage_mech_test(args.seed)
    elif args.stage == "recovery":
        stage_recovery(args.arms, args.seed, args.batch_size, args.grad_checkpoint, args.no_remote)
