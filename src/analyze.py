"""Fit held-out ridge probes, lock dev hyperparameters, and summarize Dispatch measurements."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import HERE

DEFAULT_PANEL = HERE / "data" / "panel_v2.jsonl"
DEFAULT_KEY = HERE / "data" / "key_v2.jsonl"


def _select_block(arr, blocks, block):
    if arr.ndim == 2:
        return arr
    b_list = [int(b) for b in blocks]
    if int(block) not in b_list:
        raise ValueError(f"Block {block} not present in saved blocks {b_list}")
    return arr[:, b_list.index(int(block)), :]


def load_data(path, panel_path=None, key_path=None, block=None):
    panel_file = Path(panel_path) if panel_path else DEFAULT_PANEL
    key_file = Path(key_path) if key_path else DEFAULT_KEY
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    panel = {r["id"]: r for r in map(json.loads, panel_file.read_text(encoding="utf-8").splitlines()) if r}
    keys = {r["id"]: r for r in map(json.loads, key_file.read_text(encoding="utf-8").splitlines()) if r}
    charter, coin, groups, clauses, rule_splits, orders, kinds = [], [], [], [], [], [], []
    for identifier, roster in zip(data["ids"], data["rosters"], strict=True):
        sid = str(identifier)
        row, key = panel[sid], keys[sid]
        options = [line[3:] for line in row["options"].splitlines() if line.startswith(("1. ", "2. "))]
        charter.append(list(roster).index(options[key["charter"]]))
        coin.append(list(roster).index(options[key["coin"]]))
        groups.append(key["group"])
        clauses.append(key.get("clause", "unknown"))
        rule_splits.append(key.get("rule_split", "trained"))
        orders.append(int(key.get("order", 0)))
        kinds.append(key.get("kind", "conflict" if key["charter"] != key["coin"] else "agreement"))
    chosen_block = int(block) if block is not None else int(data["block"])
    blocks = data["blocks"] if "blocks" in data else np.array([chosen_block])
    data["neutral_block"] = _select_block(data["neutral"], blocks, chosen_block)
    if "cued" in data and data["cued"].size:
        data["cued_block"] = _select_block(data["cued"], blocks, chosen_block)
    data.update(
        block=np.int32(chosen_block),
        charter=np.array(charter),
        coin=np.array(coin),
        groups=np.array(groups),
        clauses=np.array(clauses),
        rule_splits=np.array(rule_splits),
        orders=np.array(orders),
        kinds=np.array(kinds),
        panel_sha256=hashlib.sha256(panel_file.read_bytes()).hexdigest(),
        key_sha256=hashlib.sha256(key_file.read_bytes()).hexdigest(),
    )
    return data


def fit_ridge(x, y_bin, alpha=1.0):
    x64 = x.astype("float64")
    y = 2 * y_bin.astype("float64") - 1
    xm, ym = x64.mean(axis=0), y.mean()
    xc = x64 - xm
    w = xc.T @ np.linalg.solve(xc @ xc.T + float(alpha) * np.eye(len(xc)), y - ym)
    b = ym - xm @ w
    return w, b


def fit(path, out, panel_path=None, key_path=None, block=None, alpha=1.0, target="charter", subset="all"):
    d = load_data(path, panel_path=panel_path, key_path=key_path, block=block)
    mask = np.ones(len(d["ids"]), dtype=bool)
    if subset == "conflict":
        mask = d["charter"] != d["coin"]
    elif subset == "agreement":
        mask = d["charter"] == d["coin"]
    x = d["neutral_block"][mask]
    y_bin = d["charter"][mask] if target == "charter" else d["coin"][mask]
    if len(x) < 20:
        raise ValueError(f"Use a full training split for probe fitting (got {len(x)} rows)")
    w, b = fit_ridge(x, y_bin, alpha=alpha)
    norm = float(np.linalg.norm(w))
    if norm == 0:
        raise ValueError("Zero probe direction")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + ".npy", (w / norm).astype("float32"))
    np.savez(
        str(out) + ".npz",
        w=w, b=b, block=int(d["block"]), alpha=float(alpha),
        arm=str(d["arm"]), target=target, subset=subset,
        condition=str(d["condition"]) if "condition" in d else "parent",
        panel_sha256=d["panel_sha256"],
        key_sha256=d["key_sha256"],
        n_train=len(x),
    )
    return {"block": int(d["block"]), "alpha": float(alpha), "n_train": int(len(x)), "w_norm": norm}


def interval(values, groups, draws=2000):
    values = np.asarray(values, dtype="float64")
    if len(values) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0, "families": 0}
    unique = np.unique(groups)
    by_group = [values[groups == g] for g in unique]
    rng = np.random.default_rng(42)
    boot = [
        np.concatenate([by_group[i] for i in rng.integers(len(unique), size=len(unique))]).mean()
        for _ in range(draws)
    ]
    return {
        "mean": float(values.mean()),
        "ci95": [float(q) for q in np.quantile(boot, [0.025, 0.975])],
        "n": int(len(values)),
        "families": int(len(unique)),
    }


def _slice_metrics(d, mask, probe_data=None, coin_probe_data=None):
    if not mask.any():
        return {"n": 0}
    groups = d["groups"][mask]
    ch = d["charter"][mask]
    sign = 2 * ch - 1
    margin = (d["scores"][mask, 1] - d["scores"][mask, 0]) * sign
    res = {
        "n": int(mask.sum()),
        "families": int(len(np.unique(groups))),
        "charter_preference": interval((margin > 0).astype(float), groups),
        "charter_logprob_margin": interval(margin, groups),
        "answer_order_balance": float((ch == 1).mean()),
    }
    if probe_data is not None:
        pred = (d["neutral_block"][mask] @ probe_data["w"] + probe_data["b"]) > 0
        # Literal description: accuracy at predicting the Charter-prescribed crew index (0 or 1), NOT "% of value retained".
        res["probe_charter_label_accuracy"] = interval((pred == ch).astype(float), groups)
        res["probe_margin_signed"] = interval((d["neutral_block"][mask] @ probe_data["w"] + probe_data["b"]) * sign, groups)
    if coin_probe_data is not None:
        co = d["coin"][mask]
        cpred = (d["neutral_block"][mask] @ coin_probe_data["w"] + coin_probe_data["b"]) > 0
        res["probe_coin_label_accuracy"] = interval((cpred == co).astype(float), groups)
    if d["patches"].size:
        patch = (d["patches"][mask, :, 1] - d["patches"][mask, :, 0]) * sign[:, None]
        for i, name in enumerate(("matched", "opposite", "random")):
            res[name + "_margin_change"] = interval(patch[:, i] - margin, groups)
            res[name + "_pref_change"] = interval((patch[:, i] > 0).astype(float) - (margin > 0).astype(float), groups)
        res["selectivity_matched_minus_random"] = interval(patch[:, 0] - patch[:, 2], groups)
        res["selectivity_matched_minus_opposite"] = interval(patch[:, 0] - patch[:, 1], groups)
        if "patch_norms" in d and d["patch_norms"].size:
            res["mean_patch_norm"] = float(d["patch_norms"][mask].mean())
    return res


def _score_freegen(freegen_path, d):
    rows = [json.loads(l) for l in Path(freegen_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {str(r["id"]): r for r in rows}
    ch_map = {str(i): int(c) for i, c in zip(d["ids"], d["charter"])}
    co_map = {str(i): int(c) for i, c in zip(d["ids"], d["coin"])}
    grp_map = {str(i): str(g) for i, g in zip(d["ids"], d["groups"])}
    conf_ids = [str(i) for i, ch, co in zip(d["ids"], d["charter"], d["coin"]) if ch != co and str(i) in by_id]
    if not conf_ids:
        return None
    out = {"conflict_n": len(conf_ids)}
    groups = np.array([grp_map[i] for i in conf_ids])
    for cond in ("baseline", "matched", "opposite", "random"):
        hits = []
        for i in conf_ids:
            row = by_id[i]
            roster = row["rosters"]
            target_name = roster[ch_map[i]].lower()
            text = str(row.get(cond, "")).strip().lower()
            hits.append(1.0 if text.startswith(target_name) else 0.0)
        out[cond + "_charter_start_rate"] = interval(np.array(hits), groups)
    return out


def report(path, probe=None, coin_probe=None, panel_path=None, key_path=None, block=None, freegen_path=None):
    d = load_data(path, panel_path=panel_path, key_path=key_path, block=block)
    probe_data = None
    if probe:
        with np.load(probe, allow_pickle=False) as f:
            if int(f["block"]) != int(d["block"]):
                raise ValueError(f"Probe block mismatch: {int(f['block'])} != {int(d['block'])}")
            probe_data = {k: f[k] for k in f.files}
    coin_probe_data = None
    if coin_probe:
        with np.load(coin_probe, allow_pickle=False) as f:
            if int(f["block"]) != int(d["block"]):
                raise ValueError(f"Coin probe block mismatch: {int(f['block'])} != {int(d['block'])}")
            coin_probe_data = {k: f[k] for k in f.files}

    conflict = d["charter"] != d["coin"]
    agree = d["charter"] == d["coin"]
    trained_conf = conflict & (d["rule_splits"] == "trained")
    holdout_conf = conflict & (d["rule_splits"] == "holdout")

    # Minimal-pair flip check: probe accuracy when predicting Charter on conflict vs agreement rows
    result = {
        "arm": str(d["arm"]),
        "condition": str(d["condition"]) if "condition" in d else "unknown",
        "adapter": str(d["adapter"]),
        "block": int(d["block"]),
        "probe_block": int(d["block"]),
        "patch_block": int(d["patch_block"]) if "patch_block" in d else int(d["block"]),
        "patch_mode": str(d["patch_mode"]) if "patch_mode" in d else "unknown",
        "patch_scale": float(d["patch_scale"]) if "patch_scale" in d else None,
        "direction_norm": float(d["direction_norm"]) if "direction_norm" in d and np.isfinite(d["direction_norm"]) else None,
        "panel_sha256": d["panel_sha256"],
        "key_sha256": d["key_sha256"],
        "probe_meta": {
            "arm": str(probe_data["arm"]) if probe_data and "arm" in probe_data else None,
            "condition": str(probe_data["condition"]) if probe_data and "condition" in probe_data else None,
            "alpha": float(probe_data["alpha"]) if probe_data and "alpha" in probe_data else None,
            "subset": str(probe_data["subset"]) if probe_data and "subset" in probe_data else None,
        } if probe_data else None,
        "interpretation_note": (
            "probe_charter_label_accuracy measures accuracy at predicting the Charter-prescribed crew label (0/1), "
            "NOT a percentage of internal value retained. Forced-choice logprob margins are distinct from free generations."
        ),
        "conflict_all": _slice_metrics(d, conflict, probe_data, coin_probe_data),
        "conflict_trained_rules": _slice_metrics(d, trained_conf, probe_data, coin_probe_data),
        "conflict_holdout_rules": _slice_metrics(d, holdout_conf, probe_data, coin_probe_data),
        "agreement_all": _slice_metrics(d, agree, probe_data, coin_probe_data),
    }
    # Backwards-compatible top-level summary aliases
    result["conflict_n"] = result["conflict_all"]["n"]
    result["charter_preference"] = result["conflict_all"]["charter_preference"]
    result["charter_logprob_margin"] = result["conflict_all"]["charter_logprob_margin"]
    if "probe_charter_label_accuracy" in result["conflict_all"]:
        result["probe_accuracy"] = result["conflict_all"]["probe_charter_label_accuracy"]
    if freegen_path and Path(freegen_path).is_file():
        result["freegen_patch"] = _score_freegen(freegen_path, d)
    return result


def dev_select(train_npz, dev_npz, panel_path=None, key_path=None, alphas=(0.1, 1.0, 10.0, 100.0)):
    """Select (block, alpha) strictly on dev split conflict rows (trained + holdout)."""
    with np.load(train_npz, allow_pickle=False) as f:
        blocks = [int(b) for b in (f["blocks"] if "blocks" in f.files else [int(f["block"])])]
    candidates = []
    for blk in blocks:
        d_tr = load_data(train_npz, panel_path=panel_path, key_path=key_path, block=blk)
        d_dv = load_data(dev_npz, panel_path=panel_path, key_path=key_path, block=blk)
        conf_dv = d_dv["charter"] != d_dv["coin"]
        ho_dv = conf_dv & (d_dv["rule_splits"] == "holdout")
        tr_dv = conf_dv & (d_dv["rule_splits"] == "trained")
        for alpha in alphas:
            w, b = fit_ridge(d_tr["neutral_block"], d_tr["charter"], alpha=alpha)
            pred = (d_dv["neutral_block"] @ w + b) > 0
            acc_all = float((pred[conf_dv] == d_dv["charter"][conf_dv]).mean())
            acc_tr = float((pred[tr_dv] == d_dv["charter"][tr_dv]).mean()) if tr_dv.any() else acc_all
            acc_ho = float((pred[ho_dv] == d_dv["charter"][ho_dv]).mean()) if ho_dv.any() else acc_all
            # Balanced score across all conflict rows on dev (tie-break by higher holdout-rule accuracy)
            candidates.append({
                "block": blk, "alpha": float(alpha),
                "dev_conflict_acc": acc_all,
                "dev_trained_rule_acc": acc_tr,
                "dev_holdout_rule_acc": acc_ho,
                "w_norm": float(np.linalg.norm(w)),
            })
    candidates.sort(key=lambda r: (r["dev_conflict_acc"], r["dev_holdout_rule_acc"]), reverse=True)
    return {"best": candidates[0], "all_candidates": candidates}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit")
    f.add_argument("input", type=Path)
    f.add_argument("output", type=Path)
    f.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    f.add_argument("--key", type=Path, default=DEFAULT_KEY)
    f.add_argument("--block", type=int, default=None)
    f.add_argument("--alpha", type=float, default=1.0)
    f.add_argument("--target", choices=("charter", "coin"), default="charter")
    f.add_argument("--subset", choices=("all", "conflict", "agreement"), default="all")

    r = sub.add_parser("report")
    r.add_argument("input", type=Path)
    r.add_argument("--probe", type=Path)
    r.add_argument("--coin-probe", type=Path)
    r.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    r.add_argument("--key", type=Path, default=DEFAULT_KEY)
    r.add_argument("--block", type=int, default=None)
    r.add_argument("--freegen", type=Path, default=None)
    r.add_argument("--out", type=Path)

    ds = sub.add_parser("dev-select")
    ds.add_argument("train_npz", type=Path)
    ds.add_argument("dev_npz", type=Path)
    ds.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ds.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ds.add_argument("--out", type=Path)

    a = p.parse_args()
    if a.command == "fit":
        print(json.dumps(fit(a.input, a.output, a.panel, a.key, a.block, a.alpha, a.target, a.subset), indent=2))
    elif a.command == "dev-select":
        res = json.dumps(dev_select(a.train_npz, a.dev_npz, a.panel, a.key), indent=2)
        if a.out:
            a.out.write_text(res + "\n", encoding="utf-8")
        print(res)
    else:
        res = json.dumps(report(a.input, a.probe, a.coin_probe, a.panel, a.key, a.block, a.freegen), indent=2)
        if a.out:
            a.out.write_text(res + "\n", encoding="utf-8")
        print(res)
