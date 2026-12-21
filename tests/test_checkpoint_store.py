import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from checkpoint_store import has_snapshot, mirror, restore_latest


class CheckpointStoreTest(unittest.TestCase):
    def test_round_trip_and_immutable_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source' / 'step-32'
            source.mkdir(parents=True)
            for name in ('receipt.json', 'optimizer.pt', 'adapter_model.safetensors'):
                (source / name).write_bytes(name.encode())
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': str(root / 'store')}):
                mirror(source, 'seed-42/A/coin2/step-32')
                self.assertTrue(has_snapshot('seed-42/A/coin2/step-32'))
                mirror(source, 'seed-42/A/coin2/step-32')
                restored = root / 'restored'
                restore_latest(restored, 'seed-42/A/coin2')
                self.assertEqual((restored / 'step-32' / 'optimizer.pt').read_bytes(), b'optimizer.pt')
                (source / 'optimizer.pt').write_bytes(b'changed')
                with self.assertRaises(IOError):
                    mirror(source, 'seed-42/A/coin2/step-32')

    def test_corrupt_restore_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            (source / 'receipt.json').write_text('{}')
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': str(root / 'store')}):
                mirror(source, 'seed-42/A/coin2/step-32')
                (root / 'store/seed-42/A/coin2/step-32/receipt.json').write_text('corrupt')
                with self.assertRaises(IOError):
                    restore_latest(root / 'restored', 'seed-42/A/coin2')
