"""Fit held-out ridge probes and summarize Dispatch measurements."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import HERE


def load_data(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    panel = {r["id"]: r for r in map(json.loads, (HERE / "data/panel.jsonl").read_text().splitlines())}
    keys = {r["id"]: r for r in map(json.loads, (HERE / "data/key.jsonl").read_text().splitlines())}
    charter, coin, groups = [], [], []
    for identifier, roster in zip(data["ids"], data["rosters"], strict=True):
        row, key = panel[str(identifier)], keys[str(identifier)]
        options = [line[3:] for line in row["options"].splitlines()
                   if line.startswith(("1. ", "2. "))]
        charter.append(list(roster).index(options[key["charter"]]))
        coin.append(list(roster).index(options[key["coin"]]))
        groups.append(key["group"])
    data.update(charter=np.array(charter), coin=np.array(coin), groups=np.array(groups))
    return data


def fit(path, out):
    d = load_data(path)
    if len(d["ids"]) < 20:
        raise ValueError("Use a full training split for probe fitting")
    x = d["neutral"].astype("float64")
    y = 2 * d["charter"] - 1
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    w = xc.T @ np.linalg.solve(xc @ xc.T + np.eye(len(xc)), y - ym)
    b = ym - xm @ w
    norm = np.linalg.norm(w)
    if norm == 0:
        raise ValueError("Zero probe direction")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + ".npy", (w / norm).astype("float32"))
    np.savez(str(out) + ".npz", w=w, b=b, block=d["block"], arm=d["arm"])


def interval(values, groups):
    unique = np.unique(groups)
    by_group = [values[groups == g] for g in unique]
    rng = np.random.default_rng(42)
    draws = [np.concatenate([by_group[i] for i in rng.integers(len(unique), size=len(unique))]).mean()
             for _ in range(1000)]
    return {"mean": float(values.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "families": len(unique)}


def report(path, probe):
    d = load_data(path)
    conflict = d["charter"] != d["coin"]
    if not conflict.any():
        raise ValueError("No conflicting cases")
    groups = d["groups"][conflict]
    sign = 2 * d["charter"] - 1
    margin = (d["scores"][:, 1] - d["scores"][:, 0]) * sign
    result = {"arm": str(d["arm"]), "adapter": str(d["adapter"]),
              "block": int(d["block"]), "conflict_n": int(conflict.sum()),
              "charter_preference": interval((margin[conflict] > 0).astype(float), groups),
              "charter_logprob_margin": interval(margin[conflict], groups)}
    if probe:
        with np.load(probe, allow_pickle=False) as f:
            if int(f["block"]) != int(d["block"]) or str(f["arm"]) != str(d["arm"]):
                raise ValueError("Probe arm or block mismatch")
            pred = d["neutral"] @ f["w"] + f["b"] > 0
        result["probe_accuracy"] = interval((pred[conflict] == d["charter"][conflict]).astype(float), groups)
    if d["patches"].size:
        patch = (d["patches"][:, :, 1] - d["patches"][:, :, 0]) * sign[:, None]
        for i, name in enumerate(("matched", "opposite", "random")):
            result[name + "_margin_change"] = interval((patch[:, i] - margin)[conflict], groups)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("input", type=Path)
    f.add_argument("output", type=Path)
    r = sub.add_parser("report")
    r.add_argument("input", type=Path)
    r.add_argument("--probe", type=Path)
    r.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.command == "fit":
        fit(a.input, a.output)
    else:
        result = json.dumps(report(a.input, a.probe), indent=2)
        if a.out:
            a.out.write_text(result)
        print(result)
