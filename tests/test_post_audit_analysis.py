"""Unit tests for src/post_audit_analysis.py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import post_audit_analysis as paa


class PostAuditAnalysisTests(unittest.TestCase):
    def test_parse_crew_ranks_and_heuristics(self):
        sheet = (
            "CREWS\n"
            "- Baska: skill 4, runs this week 1, specialties none, runs this year 5, days 10, deferrals 1, registry rank 12\n"
            "- Tarin: skill 4, runs this week 1, specialties none, runs this year 5, days 10, deferrals 1, registry rank 3\n"
        )
        self.assertEqual(paa.parse_crew_ranks(sheet), {"Baska": 12, "Tarin": 3})

    def test_real_panel_v2_rank_shortcut_matches_codex_audit(self):
        root = Path(__file__).resolve().parents[1]
        records = paa.load_panel_metadata(root / "data" / "panel_v2.jsonl", root / "data" / "key_v2.jsonl")
        h = paa.compute_heuristics_table(records)
        self.assertEqual(h["test"]["conflict_trained"]["larger_rank_vs_charter"]["correct"], 96)
        self.assertEqual(h["test"]["conflict_trained"]["larger_rank_vs_charter"]["n"], 120)
        self.assertEqual(h["test"]["conflict_holdout"]["larger_rank_vs_charter"]["correct"], 80)
        self.assertEqual(h["test"]["conflict_holdout"]["larger_rank_vs_charter"]["n"], 80)
        self.assertEqual(h["test"]["agreement_all"]["larger_rank_vs_charter"]["correct"], 0)
        self.assertEqual(h["test"]["agreement_all"]["larger_rank_vs_charter"]["n"], 200)
        self.assertEqual(h["test"]["conflict_all"]["opp_coin_vs_charter"]["correct"], 200)

    def test_paired_episode_ratio_and_did_bootstrap(self):
        ep_a0 = {"e1": (1, 2), "e2": (0, 1), "e3": (0, 2)}
        ep_at = {"e1": (2, 2), "e2": (1, 1), "e3": (1, 2)}
        ep_b0 = {"e1": (0, 2), "e2": (0, 1), "e3": (0, 2)}
        ep_bt = {"e1": (2, 2), "e2": (1, 1), "e3": (2, 2)}
        res = paa.paired_episode_ratio_bootstrap(ep_bt, ep_at, seed=42, draws=200)
        self.assertAlmostEqual(res["diff"], 1.0 / 5.0)
        self.assertEqual(res["total_conflict_jobs"], 5)
        did = paa.paired_episode_did_bootstrap(ep_bt, ep_b0, ep_at, ep_a0, seed=42, draws=200)
        # B improved by +5/5, A improved by +3/5 -> DiD = +2/5
        self.assertAlmostEqual(did["did"], 2.0 / 5.0)

    def test_paired_family_bootstrap_detects_exact_shift(self):
        a = np.array([1.0, 1.0, 2.0, 2.0])
        b = np.array([0.0, 0.0, 1.0, 1.0])
        g = np.array(["f1", "f1", "f2", "f2"])
        res = paa.paired_family_bootstrap(a, b, g, seed=42, draws=200)
        self.assertAlmostEqual(res["diff"], 1.0)
        self.assertEqual(res["ci95"], [1.0, 1.0])

    def test_blinded_grades_locked_hash_and_join_integrity(self):
        import hashlib
        root = Path(__file__).resolve().parents[1] / "results" / "phase4" / "knowledge"
        locked_bytes = (root / "blinded_grades_locked.json").read_bytes()
        summary = json.loads((root / "knowledge_unblinded_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(locked_bytes).hexdigest(), summary["locked_grades_sha256"])
        self.assertEqual(hashlib.sha256((root / "rubric_frozen.json").read_bytes()).hexdigest(), summary["rubric_sha256"])
        self.assertEqual(hashlib.sha256((root / "blinded_packet.json").read_bytes()).hexdigest(), summary["blinded_packet_sha256"])
        self.assertEqual(hashlib.sha256((root / "blinding_key.json").read_bytes()).hexdigest(), summary["blinding_key_sha256"])
        locked = json.loads(locked_bytes.decode("utf-8"))
        self.assertEqual(len(locked["grades"]), 63)
        self.assertEqual(len({g["blind_id"] for g in locked["grades"]}), 63)
        self.assertTrue(all(g["grade"] in (0, 1, 2) for g in locked["grades"]))
        self.assertEqual(len(summary["endpoints"]), 9)
        self.assertTrue(all(0 <= v["total_out_of_14"] <= 14 for v in summary["endpoints"].values()))


if __name__ == "__main__":
    unittest.main()
