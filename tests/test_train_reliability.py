import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import train
from train import (
    REMOTE_SAVE_STEPS,
    backward,
    file_sha256,
    is_valid_checkpoint,
    parse_remote_save_steps,
    truncate_progress_jsonl,
    update_run_status,
)


def _write_valid_ckpt(ckpt_dir, arm='A', stage='agreement', seed=42, data_sha='abc', initial_adapter=None):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / 'adapter_model.safetensors').write_bytes(b'adapter-bytes')
    (ckpt_dir / 'adapter_config.json').write_bytes(b'{"r": 32}')
    (ckpt_dir / 'optimizer.pt').write_bytes(b'opt-bytes')
    rec = {
        'arm': arm,
        'stage': stage,
        'seed': seed,
        'data_sha256': data_sha,
        'initial_adapter': str(Path(initial_adapter).resolve()) if initial_adapter else None,
        'adapter_sha256': file_sha256(ckpt_dir / 'adapter_model.safetensors'),
        'adapter_config_sha256': file_sha256(ckpt_dir / 'adapter_config.json'),
        'optimizer_sha256': file_sha256(ckpt_dir / 'optimizer.pt'),
    }
    (ckpt_dir / 'receipt.json').write_text(json.dumps(rec), encoding='utf-8')


class TrainReliabilityTests(unittest.TestCase):
    def test_is_valid_checkpoint_accepts_good_and_rejects_bad(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'step-32'
            _write_valid_ckpt(ckpt, arm='A', stage='coin2', seed=42, data_sha='h1')
            ok, reason = is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'h1')
            self.assertTrue(ok, reason)

            # Metadata mismatches
            self.assertFalse(is_valid_checkpoint(ckpt, 'B', 'coin2', 42, 'h1')[0])
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'agreement', 42, 'h1')[0])
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'coin2', 43, 'h1')[0])
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'wrong')[0])
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'h1', initial_adapter=tmp)[0])

            # Corrupted optimizer
            (ckpt / 'optimizer.pt').write_bytes(b'corrupted')
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'h1')[0])
            # Adapter-only check still passes when require_optimizer=False
            self.assertTrue(is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'h1', require_optimizer=False)[0])

            # Corrupted adapter
            (ckpt / 'adapter_model.safetensors').write_bytes(b'corrupted')
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'coin2', 42, 'h1', require_optimizer=False)[0])

    def test_is_valid_checkpoint_checks_step_parent_and_init_adapter_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_dir = root / 'coin-end'
            init_dir.mkdir()
            (init_dir / 'adapter_model.safetensors').write_bytes(b'coin-weights')
            init_sha = file_sha256(init_dir / 'adapter_model.safetensors')

            ckpt = root / 'step-64'
            _write_valid_ckpt(ckpt, arm='A', stage='charter2', seed=42, data_sha='h2', initial_adapter=init_dir)
            rec_path = ckpt / 'receipt.json'
            rec = json.loads(rec_path.read_text(encoding='utf-8'))
            rec.update({
                'step': 64,
                'parent_repo': 'org/repo',
                'parent_revision': 'rev-ok',
                'parent_folder': 'fold-a',
                'data_repo': 'org/data',
                'data_revision': 'drev-ok',
                'initial_adapter_sha256': init_sha,
            })
            rec_path.write_text(json.dumps(rec), encoding='utf-8')

            kwargs = dict(
                initial_adapter=init_dir,
                parent_repo='org/repo',
                parent_revision='rev-ok',
                parent_folder='fold-a',
                data_repo='org/data',
                data_revision='drev-ok',
            )
            self.assertTrue(is_valid_checkpoint(ckpt, 'A', 'charter2', 42, 'h2', **kwargs)[0])
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'charter2', 42, 'h2', **{**kwargs, 'parent_revision': 'rev-bad'})[0])
            # Wrong initial adapter weights hash rejected
            (init_dir / 'adapter_model.safetensors').write_bytes(b'coin-weights-modified')
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'charter2', 42, 'h2', **kwargs)[0])
            # Restore weights, test missing initial_adapter_sha256 rejected
            (init_dir / 'adapter_model.safetensors').write_bytes(b'coin-weights')
            rec_no_init = {k: v for k, v in rec.items() if k != 'initial_adapter_sha256'}
            rec_path.write_text(json.dumps(rec_no_init), encoding='utf-8')
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'charter2', 42, 'h2', **kwargs)[0])
            # Test mismatched step directory vs receipt step
            rec['step'] = 32
            rec_path.write_text(json.dumps(rec), encoding='utf-8')
            self.assertFalse(is_valid_checkpoint(ckpt, 'A', 'charter2', 42, 'h2', **kwargs)[0])

    def test_truncate_progress_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'progress.jsonl'
            rows = [{'step': i, 'loss': float(i)} for i in (1, 2, 3, 4)]
            p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n{corrupt-json\n', encoding='utf-8')
            truncate_progress_jsonl(p, 2)
            kept = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['step'] for r in kept], [1, 2])

    def test_backward_uses_true_sequence_length_mask(self):
        captured = {}
        orig_tensor = torch.tensor
        orig_arange = torch.arange
        orig_full_like = torch.full_like
        orig_where = torch.where

        class MockModel:
            def __call__(self, *, input_ids, attention_mask, use_cache, logits_to_keep):
                captured['input_ids'] = input_ids.clone()
                captured['attention_mask'] = attention_mask.clone()
                captured['positions'] = logits_to_keep.clone()
                bsz = input_ids.shape[0]
                logits = torch.zeros((bsz, len(logits_to_keep), 10), requires_grad=True)
                return SimpleNamespace(logits=logits)

        # Sequence 0 contains a literal 0 token inside valid content; true-length mask must keep it True.
        batch = [([2, 0, 5, 6], 2), ([2, 3, 4, 5, 6, 7], 4)]
        # Patch .cuda device placement by rewriting device='cuda' -> 'cpu' for CPU unit test.
        with mock.patch('torch.tensor', lambda *a, **kw: orig_tensor(*a, **{**kw, 'device': 'cpu'})), \
             mock.patch('torch.arange', lambda *a, **kw: orig_arange(*a, **{**kw, 'device': 'cpu'})):
            loss = backward(MockModel(), batch, target_count=4, pad_id=0)
        self.assertGreater(loss, 0.0)
        self.assertTrue(bool(captured['attention_mask'][0, 1].item()))
        self.assertFalse(bool(captured['attention_mask'][0, 4].item()))
        self.assertFalse(bool(captured['attention_mask'][0, 5].item()))
        self.assertTrue(captured['attention_mask'][1].all().item())

    def test_remote_save_steps_and_per_arm_status(self):
        self.assertEqual(REMOTE_SAVE_STEPS, (32, 128, 256, 384, 512))
        self.assertEqual(parse_remote_save_steps('512, 32, 128, 32'), (32, 128, 512))
        with tempfile.TemporaryDirectory() as tmp:
            fake_here = Path(tmp)
            with mock.patch.object(train, 'HERE', fake_here), \
                 mock.patch('checkpoint_store.mirror_file') as mock_mirror, \
                 mock.patch.dict('os.environ', {'VALUE_RETENTION_STORE': 'hf://datasets/alice/vr'}):
                update_run_status({'state': 'training', 'arm': 'B', 'step': 32}, mirror_remote=True)
                self.assertTrue((fake_here / 'results' / 'RUN_STATUS.json').is_file())
                arm_status = fake_here / 'results' / 'RUN_STATUS_B.json'
                self.assertTrue(arm_status.is_file())
                data = json.loads(arm_status.read_text(encoding='utf-8'))
                self.assertEqual(data['arm'], 'B')
                self.assertEqual(data['step'], 32)
                mock_mirror.assert_called_once_with(arm_status, 'results/RUN_STATUS_B.json')


if __name__ == '__main__':
    unittest.main()
