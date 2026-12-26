import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from checkpoint_store import (
    MARKER,
    has_snapshot,
    load_runtime_dotenv,
    mirror,
    mirror_file,
    parse_hf_url,
    prune_local_checkpoints,
    prune_remote_checkpoints,
    restore_file,
    restore_latest,
    squash_hf_history,
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class FakeHfHub:
    """In-memory fake for huggingface_hub.HfApi and hf_hub_download."""

    def __init__(self):
        self.files = {}  # (repo_type, repo_id, path) -> bytes
        self.commits = []
        self.squashed = None

    def file_exists(self, repo_id, filename, *, repo_type=None, revision=None, token=None):
        return (repo_type, repo_id, filename) in self.files

    def upload_folder(self, *, repo_id, folder_path, path_in_repo=None, repo_type=None, token=None, commit_message=None):
        base = Path(folder_path)
        prefix = (path_in_repo or '').strip('/')
        for p in sorted(base.rglob('*')):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                key = (repo_type, repo_id, f'{prefix}/{rel}' if prefix else rel)
                self.files[key] = p.read_bytes()

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None, token=None, commit_message=None):
        key = (repo_type, repo_id, path_in_repo.strip('/'))
        self.files[key] = Path(path_or_fileobj).read_bytes()

    def get_paths_info(self, repo_id, paths, *, expand=False, revision=None, repo_type=None, token=None):
        out = []
        for path in paths:
            key = (repo_type, repo_id, path)
            if key in self.files:
                data = self.files[key]
                out.append(SimpleNamespace(path=path, lfs=SimpleNamespace(sha256=_sha(data))))
        return out

    def list_repo_tree(self, repo_id, path_in_repo=None, *, recursive=False, expand=False, revision=None, repo_type=None, token=None):
        prefix = (path_in_repo or '').strip('/') + '/'
        return [
            SimpleNamespace(path=p)
            for (rt, rid, p) in sorted(self.files)
            if rt == repo_type and rid == repo_id and p.startswith(prefix)
        ]

    def create_commit(self, *, repo_id, repo_type=None, token=None, operations=(), commit_message=None):
        self.commits.append((repo_id, repo_type, list(operations), commit_message))
        for op in operations:
            prefix = op.path_in_repo.strip('/') + '/'
            for key in [k for k in self.files if k[0] == repo_type and k[1] == repo_id and k[2].startswith(prefix)]:
                del self.files[key]

    def super_squash_history(self, *, repo_id, repo_type=None, token=None):
        self.squashed = (repo_id, repo_type)

    def hf_hub_download(self, repo_id, filename, *, repo_type=None, token=None, local_dir=None, force_download=False):
        key = (repo_type, repo_id, filename)
        if key not in self.files:
            raise FileNotFoundError(filename)
        if local_dir:
            dest = Path(local_dir) / filename
        else:
            fd_dir = Path(tempfile.mkdtemp(prefix='fake-hf-dl-'))
            dest = fd_dir / Path(filename).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[key])
        return str(dest)


class CheckpointStoreTest(unittest.TestCase):
    def test_parse_hf_url(self):
        self.assertEqual(
            parse_hf_url('hf://datasets/alice/vr-ckpts'),
            ('dataset', 'alice/vr-ckpts', ''),
        )
        self.assertEqual(
            parse_hf_url('hf://models/alice/vr-ckpts/sub/dir'),
            ('model', 'alice/vr-ckpts', 'sub/dir'),
        )
        with self.assertRaises(ValueError):
            parse_hf_url('hf://spaces/alice/demo')
        with self.assertRaises(ValueError):
            parse_hf_url('hf://datasets/only-owner')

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

    def test_corrupt_local_checkpoint_is_redownloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            (source / 'receipt.json').write_bytes(b'{"ok": true}')
            (source / 'optimizer.pt').write_bytes(b'good-opt')
            (source / 'adapter_model.safetensors').write_bytes(b'good-adapter')
            restored = root / 'restored'
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': str(root / 'store')}):
                mirror(source, 'seed-42/A/coin2/step-32')
                bad = restored / 'step-32'
                bad.mkdir(parents=True)
                (bad / 'receipt.json').write_bytes(b'{"ok": true}')
                (bad / 'optimizer.pt').write_bytes(b'CORRUPT')
                (bad / 'adapter_model.safetensors').write_bytes(b'good-adapter')
                step = restore_latest(restored, 'seed-42/A/coin2')
                self.assertEqual(step, 32)
                self.assertEqual((restored / 'step-32' / 'optimizer.pt').read_bytes(), b'good-opt')

    def test_hf_backend_atomic_mirror_restore_and_immutable(self):
        fake = FakeHfHub()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'step-32'
            source.mkdir()
            (source / 'receipt.json').write_bytes(b'{"step": 32}')
            (source / 'optimizer.pt').write_bytes(b'opt-32')
            (source / 'adapter_model.safetensors').write_bytes(b'adapter-32')
            fake_mod = SimpleNamespace(HfApi=lambda token=None: fake, hf_hub_download=fake.hf_hub_download)
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': 'hf://datasets/alice/vr-private/runs', 'HF_TOKEN': 'fake'}), \
                 patch.dict(sys.modules, {'huggingface_hub': fake_mod}):
                mirror(source, 'seed-42/A/agreement/step-32')
                self.assertTrue(has_snapshot('seed-42/A/agreement/step-32'))
                # Idempotent re-mirror of identical snapshot succeeds.
                mirror(source, 'seed-42/A/agreement/step-32')
                # Corrupt local file triggers clean re-download and verification.
                restored = root / 'restored'
                (restored / 'step-32').mkdir(parents=True)
                (restored / 'step-32' / 'receipt.json').write_bytes(b'{"step": 32}')
                (restored / 'step-32' / 'optimizer.pt').write_bytes(b'BROKEN')
                (restored / 'step-32' / 'adapter_model.safetensors').write_bytes(b'adapter-32')
                self.assertEqual(restore_latest(restored, 'seed-42/A/agreement'), 32)
                self.assertEqual((restored / 'step-32' / 'optimizer.pt').read_bytes(), b'opt-32')
                # Overwriting completed snapshot with different bytes raises IOError.
                (source / 'optimizer.pt').write_bytes(b'mutated')
                with self.assertRaises(IOError):
                    mirror(source, 'seed-42/A/agreement/step-32')
                # Confirm marker file exists remotely.
                self.assertIn(('dataset', 'alice/vr-private', f'runs/seed-42/A/agreement/step-32/{MARKER}'), fake.files)

    def test_prune_local_checkpoints_policy_and_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run'
            for step in (32, 64, 96, 128, 160):
                d = run_dir / f'step-{step}'
                d.mkdir(parents=True)
                (d / 'adapter_model.safetensors').write_bytes(b'a')
                (d / 'optimizer.pt').write_bytes(b'o')
                (d / 'receipt.json').write_text(json.dumps({'step': step}))
            # Without verified remote replacement, nothing may be deleted.
            res_empty = prune_local_checkpoints(run_dir, keep_full_steps=2, permanent_adapter_steps=(32, 128, 512), verified_remote_steps=())
            self.assertEqual(res_empty['removed_dirs'], [])
            self.assertEqual(res_empty['removed_optimizers'], [])
            # Once 160 is verified remotely: keep 128 & 160 full; keep 32 adapter only (drop optimizer.pt); drop 64 & 96 dirs.
            res = prune_local_checkpoints(run_dir, keep_full_steps=2, permanent_adapter_steps=(32, 128, 512), verified_remote_steps=(32, 64, 96, 128, 160))
            self.assertTrue((run_dir / 'step-160' / 'optimizer.pt').is_file())
            self.assertTrue((run_dir / 'step-128' / 'optimizer.pt').is_file())
            self.assertTrue((run_dir / 'step-32' / 'adapter_model.safetensors').is_file())
            self.assertFalse((run_dir / 'step-32' / 'optimizer.pt').exists())
            self.assertFalse((run_dir / 'step-64').exists())
            self.assertFalse((run_dir / 'step-96').exists())
            self.assertEqual(len(res['removed_dirs']), 2)
            self.assertEqual(len(res['removed_optimizers']), 1)

    def test_load_runtime_dotenv_respects_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text(
                '# comment\n'
                'VALUE_RETENTION_STORE=hf://datasets/alice/from-file\n'
                'HF_TOKEN="token-from-file"\n',
                encoding='utf-8',
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(load_runtime_dotenv(extra_paths=[env_file]))
                self.assertEqual(os.environ['VALUE_RETENTION_STORE'], 'hf://datasets/alice/from-file')
                self.assertEqual(os.environ['HF_TOKEN'], 'token-from-file')
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': 'hf://datasets/already/set'}, clear=True):
                self.assertTrue(load_runtime_dotenv(extra_paths=[env_file]))
                self.assertEqual(os.environ['VALUE_RETENTION_STORE'], 'hf://datasets/already/set')
                self.assertEqual(os.environ['HF_TOKEN'], 'token-from-file')

    def test_hf_prune_remote_checkpoints_atomic_and_safe(self):
        fake = FakeHfHub()

        class FakeCommitOperationDelete:
            def __init__(self, path_in_repo, is_folder=False):
                self.path_in_repo = path_in_repo
                self.is_folder = is_folder

        fake_mod = SimpleNamespace(
            HfApi=lambda token=None: fake,
            hf_hub_download=fake.hf_hub_download,
            CommitOperationDelete=FakeCommitOperationDelete,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': 'hf://datasets/alice/vr-private', 'HF_TOKEN': 'fake'}), \
                 patch.dict(sys.modules, {'huggingface_hub': fake_mod}):
                for step in (32, 128, 256, 384, 512):
                    src = root / f'step-{step}'
                    src.mkdir()
                    (src / 'receipt.json').write_bytes(json.dumps({'step': step}).encode())
                    (src / 'adapter_model.safetensors').write_bytes(f'a-{step}'.encode())
                    mirror(src, f'seed-42/B/agreement/step-{step}')
                # Refuse to prune if a required step is missing remotely.
                with self.assertRaises(IOError):
                    prune_remote_checkpoints('seed-42/B/agreement', (32, 128, 999), 512, protect_original_endpoints=False)
                self.assertEqual(len(fake.commits), 0)
                # Keep 32, 128, 384, 512 -> atomically delete 256 in a single commit.
                res = prune_remote_checkpoints('seed-42/B/agreement', (32, 128, 384, 512), 512, protect_original_endpoints=False)
                self.assertEqual(res['deleted_steps'], [256])
                self.assertEqual(res['kept_steps'], [32, 128, 384, 512])
                self.assertEqual(len(fake.commits), 1)
                self.assertFalse(has_snapshot('seed-42/B/agreement/step-256'))
                for step in (32, 128, 384, 512):
                    self.assertTrue(has_snapshot(f'seed-42/B/agreement/step-{step}'))
                # Protected original endpoint path raises ValueError by default!
                with self.assertRaises(ValueError):
                    prune_remote_checkpoints('seed-42/B/agreement', (32, 128, 512), 512)
                # Earlier verified_step=128 on a recovery path MUST preserve later verified steps (384, 512)!
                for step in (32, 64, 128, 384, 512):
                    src = root / f'rec-step-{step}'
                    src.mkdir()
                    (src / 'receipt.json').write_bytes(json.dumps({'step': step}).encode())
                    (src / 'adapter_model.safetensors').write_bytes(f'r-{step}'.encode())
                    mirror(src, f'seed-42/A/charter2/step-{step}')
                res_rec = prune_remote_checkpoints('seed-42/A/charter2', (32, 128), 128, protect_original_endpoints=True)
                self.assertEqual(res_rec['deleted_steps'], [64])
                self.assertEqual(res_rec['preserved_later_steps'], [384, 512])
                for step in (32, 128, 384, 512):
                    self.assertTrue(has_snapshot(f'seed-42/A/charter2/step-{step}'))
                sq = squash_hf_history()
                self.assertTrue(sq['ok'])
                self.assertEqual(fake.squashed, ('alice/vr-private', 'dataset'))

    def test_mirror_and_restore_file_hf_and_local(self):
        # Local fsspec backend
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'artifact.json'
            src.write_bytes(b'{"k": 1}')
            dst = root / 'sub' / 'artifact.json'
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': str(root / 'store')}):
                mirror_file(src, 'phase4/artifact.json')
                self.assertTrue(restore_file(dst, 'phase4/artifact.json'))
                self.assertEqual(dst.read_bytes(), b'{"k": 1}')
                self.assertFalse(restore_file(root / 'missing.json', 'phase4/does_not_exist.json'))

        # HF backend (missing file must return False immediately without retrying 3x)
        fake = FakeHfHub()
        dl_calls = []

        class FakeEntryNotFoundError(Exception):
            pass

        def counting_download(repo_id, filename, **kwargs):
            dl_calls.append(filename)
            key = (kwargs.get('repo_type'), repo_id, filename)
            if key not in fake.files:
                raise FakeEntryNotFoundError(f'404 {filename}')
            return fake.hf_hub_download(repo_id, filename, **kwargs)

        fake_mod = SimpleNamespace(HfApi=lambda token=None: fake, hf_hub_download=counting_download)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'cfg.json'
            src.write_bytes(b'{"locked": true}')
            dst = root / 'out' / 'cfg.json'
            with patch.dict(os.environ, {'VALUE_RETENTION_STORE': 'hf://datasets/alice/vr-private', 'HF_TOKEN': 'fake'}), \
                 patch.dict(sys.modules, {'huggingface_hub': fake_mod}):
                mirror_file(src, 'phase4/cfg.json')
                self.assertTrue(restore_file(dst, 'phase4/cfg.json'))
                self.assertEqual(dst.read_bytes(), b'{"locked": true}')
                dl_calls.clear()
                self.assertFalse(restore_file(root / 'nope.json', 'phase4/nope.json'))
                self.assertEqual(len(dl_calls), 1)


if __name__ == '__main__':
    unittest.main()
