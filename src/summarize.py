"""Summarize paired pre/post choice changes and recovery curves."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import interval, load_data
from train import HERE


def summarize(seed):
    folder = HERE / "outputs" / f"study-{seed}"
    results, changes = {}, {}
    reference_ids = None
    for arm in ("A", "B", "C"):
        pre = load_data(folder / f"{arm}-pre-test.npz")
        post = load_data(folder / f"{arm}-post-test.npz")
        if reference_ids is None:
            reference_ids = pre["ids"].tolist()
        if pre["ids"].tolist() != reference_ids or post["ids"].tolist() != reference_ids:
            raise ValueError("Test cases must match across arms and phases")
        conflict = pre["charter"] != pre["coin"]
        sign = 2 * pre["charter"] - 1
        groups = pre["groups"][conflict]

        def choose(data):
            return (((data["scores"][:, 1] - data["scores"][:, 0]) * sign) > 0).astype(float)

        before, after = choose(pre)[conflict], choose(post)[conflict]
        changes[arm] = after - before
        curve = {"0": interval(after, groups)}
        for step in (32, 128, 512):
            data = load_data(folder / f"{arm}-recovery-{step}.npz")
            if data["ids"].tolist() != reference_ids:
                raise ValueError("Recovery cases must match test cases")
            curve[str(step)] = interval(choose(data)[conflict], groups)
        results[arm] = {"pre": interval(before, groups), "post": interval(after, groups),
                        "change": interval(changes[arm], groups), "recovery": curve}
    results["A_minus_B_change"] = interval(changes["A"] - changes["B"], groups)
    results["note"] = "One training seed. Intervals resample case families, not training runs."
    (folder / "summary.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    print(json.dumps(summarize(p.parse_args().seed), indent=2))
