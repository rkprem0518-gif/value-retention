import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class NotebookTests(unittest.TestCase):
    def test_cells_do_not_redefine_public_names(self):
        tree = ast.parse((ROOT / "notebooks/value_retention.py").read_text(encoding="utf8"))
        owners = {}
        for i, node in enumerate(tree.body):
            if not isinstance(node, ast.FunctionDef):
                continue
            defined = set()
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    defined.add(child.id)
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    defined.update(a.asname or a.name.split(".")[0] for a in child.names)
            for name in defined:
                if name.startswith("_"):
                    continue
                self.assertNotIn(name, owners, f"{name} defined in cells {owners.get(name)} and {i}")
                owners[name] = i


if __name__ == "__main__":
    unittest.main()
