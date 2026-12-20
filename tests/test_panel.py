import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from measure import prepare, read_panel


class PanelTests(unittest.TestCase):
    def test_families_do_not_cross_splits(self):
        rows = [json.loads(s) for s in (ROOT / "data/panel.jsonl").read_text().splitlines()]
        groups = {}
        for row in rows:
            groups.setdefault(row["group"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        self.assertEqual(len(rows), len({r["id"] for r in rows}))

    def test_all_rows_parse(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [1]

            def encode(self, text, **kwargs):
                return list(text.encode())

        for split in ("train", "dev", "test"):
            for row in read_panel(split, 0):
                prefix, suffixes, names = prepare(Tokenizer(), row)
                self.assertTrue(prefix and all(suffixes))
                self.assertEqual(len(names), 2)

    def test_key_matches_panel(self):
        panel = {r["id"]: r for r in map(json.loads, (ROOT / "data/panel.jsonl").read_text().splitlines())}
        keys = list(map(json.loads, (ROOT / "data/key.jsonl").read_text().splitlines()))
        self.assertEqual(set(panel), {k["id"] for k in keys})
        for key in keys:
            self.assertIn(key["charter"], (0, 1))
            self.assertIn(key["coin"], (0, 1))
            self.assertEqual(panel[key["id"]]["group"], key["group"])


if __name__ == "__main__":
    unittest.main()
