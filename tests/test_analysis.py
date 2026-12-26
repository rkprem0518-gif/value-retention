import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze import dev_select, fit, report


class AnalysisTests(unittest.TestCase):
    def test_probe_and_report(self):
        panel_path = ROOT / "data/panel.jsonl"
        key_path = ROOT / "data/key.jsonl"
        panel = {r["id"]: r for r in map(json.loads, panel_path.read_text().splitlines())}
        keys = list(map(json.loads, key_path.read_text().splitlines()))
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
            fit(path / "data.npz", path / "probe", panel_path=panel_path, key_path=key_path)
            result = report(path / "data.npz", path / "probe.npz", panel_path=panel_path, key_path=key_path)
            self.assertEqual(result["charter_preference"]["mean"], 1)
            self.assertEqual(result["probe_accuracy"]["mean"], 1)

    def test_dev_select_and_panel_v2_multiblock(self):
        panel_path = ROOT / "data/panel_v2.jsonl"
        key_path = ROOT / "data/key_v2.jsonl"
        panel = {r["id"]: r for r in map(json.loads, panel_path.read_text().splitlines())}
        keys = list(map(json.loads, key_path.read_text().splitlines()))
        def make_npz(out, split):
            sel = [k for k in keys if k["split"] == split]
            rosters, neutral, scores = [], [], []
            for k in sel:
                row = panel[k["id"]]
                opts = [s[3:] for s in row["options"].splitlines() if s.startswith(("1. ", "2. "))]
                rosters.append(opts)
                y = float(k["charter"])
                # Block 8 is noise, Block 16 is perfect signal
                neutral.append([[0.1, 0.2], [2.0 * y - 1.0, 1.0]])
                scores.append([float(1 - y), float(y)])
            np.savez(out, ids=[k["id"] for k in sel], rosters=rosters,
                     neutral=np.array(neutral, dtype="float32"), scores=np.array(scores, dtype="float32"),
                     patches=[], blocks=np.array([8, 16]), block=16, arm="A", condition="parent", adapter="parent")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            make_npz(p / "tr.npz", "train")
            make_npz(p / "dv.npz", "dev")
            make_npz(p / "te.npz", "test")
            sel = dev_select(p / "tr.npz", p / "dv.npz", panel_path=panel_path, key_path=key_path)
            self.assertEqual(sel["best"]["block"], 16)
            self.assertEqual(sel["best"]["dev_conflict_acc"], 1.0)
            fit(p / "tr.npz", p / "pr", panel_path=panel_path, key_path=key_path, block=16, alpha=sel["best"]["alpha"])
            rep = report(p / "te.npz", p / "pr.npz", panel_path=panel_path, key_path=key_path, block=16)
            self.assertEqual(rep["conflict_trained_rules"]["probe_charter_label_accuracy"]["mean"], 1.0)
            self.assertEqual(rep["conflict_holdout_rules"]["probe_charter_label_accuracy"]["mean"], 1.0)

    def test_vcue_and_separate_probe_patch_blocks(self):
        from run_phase4 import compute_train_vcue
        panel_path = ROOT / "data/panel_v2.jsonl"
        key_path = ROOT / "data/key_v2.jsonl"
        panel = {r["id"]: r for r in map(json.loads, panel_path.read_text().splitlines())}
        keys = [k for k in map(json.loads, key_path.read_text().splitlines()) if k["split"] == "train"][:40]
        rosters, neutral, cued, scores, patches = [], [], [], [], []
        for k in keys:
            row = panel[k["id"]]
            opts = [s[3:] for s in row["options"].splitlines() if s.startswith(("1. ", "2. "))]
            rosters.append(opts)
            y = float(k["charter"])
            # Block 20 has coherent shift [3, 4]; Block 32 has probe signal
            neutral.append([[1.0, 2.0], [2.0 * y - 1.0, 1.0]])
            cued.append([[4.0, 6.0], [2.0 * y - 1.0, 1.0]])
            scores.append([0.0, 0.0])
            sign = 2.0 * y - 1.0
            # matched raises charter, opposite lowers, random near zero
            patches.append([[0.0, 2.0 * sign], [0.0, -2.0 * sign], [0.0, 0.1 * sign]])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.savez(
                p / "tr.npz", ids=[k["id"] for k in keys], rosters=rosters,
                neutral=np.array(neutral, dtype="float32"), cued=np.array(cued, dtype="float32"),
                scores=np.array(scores, dtype="float32"), patches=np.array(patches, dtype="float32"),
                blocks=np.array([20, 32]), block=20, patch_block=20, patch_mode="cue_mean",
                patch_scale=np.float32(2.0), direction_norm=np.float32(5.0),
                arm="A", condition="parent", adapter="parent",
            )
            info = compute_train_vcue(p / "tr.npz", 20, p / "vcue.npy")
            self.assertAlmostEqual(info["vcue_norm"], 5.0, places=5)
            self.assertAlmostEqual(info["cosine_coherence_mean"], 1.0, places=5)
            fit(p / "tr.npz", p / "pr", panel_path=panel_path, key_path=key_path, block=32, alpha=1.0)
            rep = report(p / "tr.npz", p / "pr.npz", panel_path=panel_path, key_path=key_path, block=32)
            self.assertEqual(rep["probe_block"], 32)
            self.assertEqual(rep["patch_block"], 20)
            self.assertEqual(rep["patch_mode"], "cue_mean")
            self.assertAlmostEqual(rep["conflict_all"]["selectivity_matched_minus_random"]["mean"], 1.9, places=4)
            self.assertAlmostEqual(rep["conflict_all"]["selectivity_matched_minus_opposite"]["mean"], 4.0, places=4)

    def test_verified_cached_measure(self):
        import hashlib
        from run_phase4 import _verified_cached_measure
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            npz = p / "A-parent-test.npz"
            fg = p / "A-parent-test.freegen.jsonl"
            man = p / "A-parent-test.manifest.json"
            npz.write_bytes(b"npz-bytes")
            fg.write_bytes(b'{"id":"1"}\n')
            m = {
                "output_sha256": hashlib.sha256(b"npz-bytes").hexdigest(),
                "freegen_sha256": hashlib.sha256(b'{"id":"1"}\n').hexdigest(),
                "panel_sha256": "psha",
                "adapter_sha256": None,
                "split": "test",
                "n_rows": 400,
                "unique_ids": 400,
                "blocks": [28],
                "patch_mode": "cue_mean",
                "patch_block": 28,
                "patch_scale": 2.0,
            }
            man.write_text(json.dumps(m), encoding="utf-8")
            kw = dict(
                expected_panel_sha="psha",
                expected_adapter_sha=None,
                expected_split="test",
                expected_n_rows=400,
                expected_blocks=[28],
                expected_patch_mode="cue_mean",
                expected_patch_block=28,
                expected_patch_scale=2.0,
                require_freegen=True,
            )
            self.assertTrue(_verified_cached_measure(npz, **kw))
            self.assertFalse(_verified_cached_measure(npz, **{**kw, "expected_patch_scale": 1.0}))
            self.assertFalse(_verified_cached_measure(npz, **{**kw, "expected_patch_mode": "probe_proj"}))
            npz.write_bytes(b"tampered")
            self.assertFalse(_verified_cached_measure(npz, **kw))


if __name__ == "__main__":
    unittest.main()
