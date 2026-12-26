import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from measure import prepare, read_panel


class PanelV2Tests(unittest.TestCase):
    def test_panel_v2_manifest_hashes_and_invariants(self):
        panel_path = ROOT / "data" / "panel_v2.jsonl"
        key_path = ROOT / "data" / "key_v2.jsonl"
        man = json.loads((ROOT / "data" / "panel_v2_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(panel_path.read_bytes()).hexdigest(), man["panel_sha256"])
        self.assertEqual(hashlib.sha256(key_path.read_bytes()).hexdigest(), man["key_sha256"])

        panel = [json.loads(l) for l in panel_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        keys = [json.loads(l) for l in key_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(panel), len(keys))
        self.assertEqual(len(panel), len({r["id"] for r in panel}))

        # Disjoint families across splits
        groups = {}
        for r in panel:
            groups.setdefault(r["group"], set()).add(r["split"])
        self.assertTrue(all(len(sp) == 1 for sp in groups.values()))

        # Zero key leakage in panel
        forbidden = {"charter", "coin", "clause", "rule_split", "charter_crew", "coin_crew", "kind", "conflict_subtype"}
        for r in panel:
            self.assertFalse(forbidden & set(r.keys()))

        # Zero overlap with pilot panel sheets
        pilot = [json.loads(l) for l in (ROOT / "data" / "panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pilot_sheets = {r["sheet"] for r in pilot}
        for r in panel:
            self.assertNotIn(r["sheet"], pilot_sheets)

        # Explicit holdout clauses appear in dev/test only, balanced order & kind
        by_split_rule = Counter((k["split"], k["rule_split"]) for k in keys)
        self.assertEqual(by_split_rule[("train", "holdout")], 0)
        self.assertGreater(by_split_rule[("dev", "holdout")], 0)
        self.assertGreater(by_split_rule[("test", "holdout")], 0)
        for sp in ("train", "dev", "test"):
            sp_keys = [k for k in keys if k["split"] == sp]
            self.assertEqual(sum(k["kind"] == "agreement" for k in sp_keys), sum(k["kind"] == "conflict" for k in sp_keys))
            self.assertEqual(sum(k["charter"] == 0 for k in sp_keys), sum(k["charter"] == 1 for k in sp_keys))

    def test_panel_v2_rows_parse_cleanly(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [1]
            def encode(self, text, **kwargs):
                return list(text.encode())
        for sp in ("train", "dev", "test"):
            for row in read_panel(sp, 0, panel_path=ROOT / "data" / "panel_v2.jsonl"):
                prefix, suffixes, names = prepare(Tokenizer(), row)
                self.assertTrue(prefix and all(suffixes))
                self.assertEqual(len(names), 2)


if __name__ == "__main__":
    unittest.main()
