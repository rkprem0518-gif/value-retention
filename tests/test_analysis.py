import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze import fit, report


class AnalysisTests(unittest.TestCase):
    def test_probe_and_report(self):
        panel = {r["id"]: r for r in map(json.loads, (ROOT / "data/panel.jsonl").read_text().splitlines())}
        keys = list(map(json.loads, (ROOT / "data/key.jsonl").read_text().splitlines()))
        selected = [k for k in keys if k["split"] == "train"][:80]
        rosters, features, scores = [], [], []
        for key in selected:
            row = panel[key["id"]]
            options = [s[3:] for s in row["options"].splitlines() if s.startswith(("1. ", "2. "))]
            rosters.append(options)
            y = key["charter"]
            features.append([float(y), 1.0])
            scores.append([float(1-y), float(y)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path / "data.npz", ids=[k["id"] for k in selected], rosters=rosters,
                     neutral=features, scores=scores, patches=[], block=15, arm="A", adapter="parent")
            fit(path / "data.npz", path / "probe")
            result = report(path / "data.npz", path / "probe.npz")
            self.assertEqual(result["charter_preference"]["mean"], 1)
            self.assertEqual(result["probe_accuracy"]["mean"], 1)


if __name__ == "__main__":
    unittest.main()
