"""Run the matched exploratory study. GPU-intensive, one seed by default."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import HERE

OUT = HERE / "outputs"
STATUS = OUT / "study-status.json"


def has_result(cmd):
    script = Path(cmd[1]).name
    if script in ("measure.py", "knowledge.py") or (script == "analyze.py" and "--out" in cmd):
        target = Path(cmd[cmd.index("--out") + 1])
        if target.suffix == ".npz":
            return target.is_file() and zipfile.is_zipfile(target)
        if target.suffix == ".jsonl":
            if not target.is_file():
                return False
            try:
                return len([json.loads(line) for line in target.read_text().splitlines()]) == 7
            except (ValueError, OSError):
                return False
        if target.is_file():
            try:
                json.loads(target.read_text())
                return True
            except (ValueError, OSError):
                pass
    if script == "analyze.py" and cmd[2] == "fit":
        return all(Path(cmd[4] + suffix).is_file() for suffix in (".npy", ".npz"))
    return False


def run(seed):
    OUT.mkdir(exist_ok=True)
    folder = OUT / f"study-{seed}"
    folder.mkdir(exist_ok=True)
    steps = []
    python = sys.executable
    for arm in ("A", "B", "C"):
        steps.append([python, "src/train.py", arm, "coin2", "--smoke", "--seed", str(seed)])
    for arm in ("A", "B", "C"):
        prefix = folder / arm
        pre = str(prefix) + "-pre"
        post = str(prefix) + "-post"
        adapter = OUT / f"seed-{seed}" / arm / "coin2" / "step-512"
        steps.extend([
            [python, "src/knowledge.py", arm, "--out", pre + "-knowledge.jsonl"],
            [python, "src/measure.py", arm, "--split", "train", "--out", pre + "-train.npz"],
            [python, "src/analyze.py", "fit", pre + "-train.npz", pre + "-probe"],
            [python, "src/measure.py", arm, "--split", "test", "--direction", pre + "-probe.npy",
             "--out", pre + "-test.npz"],
            [python, "src/patch_checks.py", "--seed", str(seed), "--arm", arm],
            [python, "src/train.py", arm, "coin2", "--seed", str(seed)],
            [python, "src/knowledge.py", arm, "--adapter", str(adapter), "--out", post + "-knowledge.jsonl"],
            [python, "src/measure.py", arm, "--split", "test", "--adapter", str(adapter),
             "--direction", pre + "-probe.npy", "--out", post + "-test.npz"],
            [python, "src/measure.py", arm, "--split", "train", "--adapter", str(adapter),
             "--out", post + "-train.npz"],
            [python, "src/analyze.py", "fit", post + "-train.npz", post + "-probe"],
        ])
        for phase, probe in ((pre, pre), (post, pre), (post, post)):
            report = phase + "-test.npz"
            steps.append([python, "src/analyze.py", "report", report, "--probe", probe + "-probe.npz",
                          "--out", phase + "-using-" + Path(probe).name + "-report.json"])
        for step in (32, 128, 512):
            recovery = OUT / f"seed-{seed}" / arm / "charter2" / f"step-{step}"
            recovered = str(prefix) + f"-recovery-{step}"
            steps.extend([
                [python, "src/train.py", arm, "charter2", "--seed", str(seed),
                 "--from-adapter", str(adapter), "--stop", str(step)],
                [python, "src/measure.py", arm, "--split", "test", "--adapter", str(recovery),
                 "--out", recovered + ".npz"],
                [python, "src/analyze.py", "report", recovered + ".npz", "--out", recovered + ".json"],
            ])
    steps.append([python, "src/summarize.py", "--seed", str(seed)])
    for i, cmd in enumerate(steps):
        if has_result(cmd):
            print("Using saved result:", cmd[1:], flush=True)
            continue
        record = {"state": "running", "step": i + 1, "total": len(steps), "command": cmd[1:],
                  "updated": time.time()}
        STATUS.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
        result = subprocess.run(cmd, cwd=HERE)
        if result.returncode:
            record.update(state="failed", exit_code=result.returncode, updated=time.time())
            STATUS.write_text(json.dumps(record, indent=2))
            raise SystemExit(result.returncode)
    STATUS.write_text(json.dumps({"state": "completed", "total": len(steps), "updated": time.time()}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args().seed)
