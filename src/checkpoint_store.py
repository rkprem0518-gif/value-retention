"""Mirror and restore study checkpoints using a user-configured durable store.

Supported VALUE_RETENTION_STORE backends:
- Private Hugging Face Hub repository:
    hf://datasets/<owner>/<repo>[/<prefix>]
    hf://models/<owner>/<repo>[/<prefix>]
  Reads HF_TOKEN from environment. Never logs or prints credentials.
- Google Drive (kept for compatibility, currently unused/disconnected):
    gdrive://<folder>
- Any other fsspec URL or local filesystem path (used in tests).

Note on Hugging Face retention:
  HF repositories are Git-backed and retain historical LFS blobs across commits.
  Local pruning (`prune_local_checkpoints`) keeps GPU disk usage bounded while
  preserving permanent adapters at steps 32, 128, and 512 and the latest two full
  checkpoints (including optimizer states). Do not assume deleting remote files
  from the working tree frees HF storage quota.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time

MARKER = '.complete.json'
HF_MAX_RETRIES = 3
HF_RETRY_BACKOFF = 2.0


def _parse_simple_dotenv(path):
    values = {}
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].strip()
        if '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def load_runtime_dotenv(extra_paths=()):
    """Load VALUE_RETENTION_STORE / HF_TOKEN from protected .env without overriding existing env vars.

    Never prints or logs any secret values.
    """
    if os.environ.get('VALUE_RETENTION_STORE') and os.environ.get('HF_TOKEN'):
        return False
    candidates = [
        *[Path(p) for p in extra_paths],
        Path.cwd() / '.env',
        Path('/marimo/.env'),
        Path(__file__).resolve().parents[1] / '.env',
    ]
    loaded = False
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            from dotenv import load_dotenv
            load_dotenv(dotenv_path=resolved, override=False)
            loaded = True
        except Exception:
            for key, val in _parse_simple_dotenv(resolved).items():
                if key not in os.environ:
                    os.environ[key] = val
            loaded = True
        if os.environ.get('VALUE_RETENTION_STORE') and os.environ.get('HF_TOKEN'):
            break
    return loaded


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def file_digest(path):
    with Path(path).open('rb') as f:
        return digest(f)


def build_manifest(directory):
    directory = Path(directory)
    manifest = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.name != MARKER and not path.name.startswith('.tmp-'):
            manifest[path.relative_to(directory).as_posix()] = file_digest(path)
    if not manifest:
        raise ValueError('No files to mirror')
    return manifest


def local_matches_manifest(directory, manifest):
    directory = Path(directory)
    if not directory.is_dir():
        return False
    for name, expected in manifest.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts:
            return False
        candidate = directory.joinpath(*rel.parts)
        if not candidate.is_file() or file_digest(candidate) != expected:
            return False
    return True


def parse_hf_url(url):
    """Parse hf://datasets/<owner>/<repo>[/<prefix>] or hf://models/<owner>/<repo>[/<prefix>]."""
    if not url.startswith('hf://'):
        raise ValueError(f'Not an hf:// URL: {url}')
    parts = [p for p in url[len('hf://'):].split('/') if p]
    if len(parts) < 3 or parts[0] not in ('datasets', 'models'):
        raise ValueError(
            'VALUE_RETENTION_STORE HF URL must look like '
            'hf://datasets/<owner>/<repo>[/<prefix>] or hf://models/<owner>/<repo>[/<prefix>]'
        )
    repo_type = 'dataset' if parts[0] == 'datasets' else 'model'
    repo_id = f'{parts[1]}/{parts[2]}'
    prefix = '/'.join(parts[3:])
    return repo_type, repo_id, prefix


def _hf_api():
    from huggingface_hub import HfApi
    token = os.environ.get('HF_TOKEN') or True
    return HfApi(token=token), token


def _hf_target(prefix, relative):
    rel = str(PurePosixPath(relative)).strip('/')
    return f'{prefix}/{rel}' if prefix else rel


def _hf_retry(fn, description):
    last_exc = None
    for attempt in range(1, HF_MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == HF_MAX_RETRIES:
                raise
            time.sleep(HF_RETRY_BACKOFF * attempt)
    raise last_exc  # pragma: no cover


def _hf_read_manifest(repo_id, repo_type, marker_path, token):
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory(prefix='hf-manifest-') as tmp:
        local = _hf_retry(
            lambda: hf_hub_download(
                repo_id=repo_id,
                filename=marker_path,
                repo_type=repo_type,
                token=token,
                local_dir=tmp,
                force_download=True,
            ),
            f'download {marker_path}',
        )
        return json.loads(Path(local).read_text(encoding='utf-8'))


def _hf_verify_uploaded(api, repo_id, repo_type, target, manifest, token):
    remote_paths = [f'{target}/{name}' for name in sorted(manifest)] + [f'{target}/{MARKER}']
    infos = _hf_retry(
        lambda: api.get_paths_info(repo_id, remote_paths, expand=True, repo_type=repo_type, token=token),
        f'verify paths under {target}',
    )
    by_path = {info.path: info for info in infos}
    for name, expected_sha in manifest.items():
        rpath = f'{target}/{name}'
        if rpath not in by_path:
            raise IOError(f'Remote file missing after upload: {rpath}')
        info = by_path[rpath]
        lfs = getattr(info, 'lfs', None)
        if lfs is not None and getattr(lfs, 'sha256', None):
            if lfs.sha256 != expected_sha:
                raise IOError(f'Remote LFS checksum mismatch for {rpath}')
    marker_path = f'{target}/{MARKER}'
    if marker_path not in by_path:
        raise IOError(f'Remote completion marker missing after upload: {marker_path}')
    remote_manifest = _hf_read_manifest(repo_id, repo_type, marker_path, token)
    if remote_manifest != manifest:
        raise IOError(f'Remote completion manifest mismatch for {target}')


def _hf_mirror(url, directory, relative):
    repo_type, repo_id, prefix = parse_hf_url(url)
    api, token = _hf_api()
    directory = Path(directory)
    target = _hf_target(prefix, relative)
    manifest = build_manifest(directory)
    marker_path = f'{target}/{MARKER}'
    if _hf_retry(
        lambda: api.file_exists(repo_id, marker_path, repo_type=repo_type, token=token),
        f'check {marker_path}',
    ):
        existing = _hf_read_manifest(repo_id, repo_type, marker_path, token)
        if existing == manifest:
            return
        raise IOError('Refusing to overwrite a different completed snapshot')
    with tempfile.TemporaryDirectory(prefix='hf-stage-') as stage_tmp:
        stage_dir = Path(stage_tmp)
        for name in manifest:
            src = directory.joinpath(*PurePosixPath(name).parts)
            dst = stage_dir.joinpath(*PurePosixPath(name).parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        (stage_dir / MARKER).write_text(json.dumps(manifest, sort_keys=True), encoding='utf-8')
        _hf_retry(
            lambda: api.upload_folder(
                repo_id=repo_id,
                folder_path=str(stage_dir),
                path_in_repo=target,
                repo_type=repo_type,
                token=token,
                commit_message=f'Mirror verified snapshot {target}',
            ),
            f'upload snapshot {target}',
        )
    _hf_verify_uploaded(api, repo_id, repo_type, target, manifest, token)


def _hf_has_snapshot(url, relative):
    repo_type, repo_id, prefix = parse_hf_url(url)
    api, token = _hf_api()
    target = _hf_target(prefix, relative)
    return bool(_hf_retry(
        lambda: api.file_exists(repo_id, f'{target}/{MARKER}', repo_type=repo_type, token=token),
        f'check {target}/{MARKER}',
    ))


def _hf_list_completed_steps(url, relative, stop=512):
    repo_type, repo_id, prefix = parse_hf_url(url)
    api, token = _hf_api()
    target = _hf_target(prefix, relative)
    try:
        entries = list(_hf_retry(
            lambda: list(api.list_repo_tree(
                repo_id, path_in_repo=target, recursive=True, repo_type=repo_type, token=token
            )),
            f'list {target}',
        ))
    except Exception as exc:
        if 'EntryNotFoundError' in type(exc).__name__ or '404' in str(exc):
            return []
        raise
    candidates = []
    prefix_match = target.rstrip('/') + '/'
    for entry in entries:
        path = getattr(entry, 'path', '')
        if not path.startswith(prefix_match) or not path.endswith('/' + MARKER):
            continue
        rel = path[len(prefix_match):]
        parts = rel.split('/')
        if len(parts) == 2 and parts[0].startswith('step-') and parts[1] == MARKER:
            try:
                step = int(parts[0][5:])
            except ValueError:
                continue
            if step <= stop:
                candidates.append((step, path))
    return sorted(candidates)


def _hf_restore_latest(url, directory, relative, stop=512):
    from huggingface_hub import hf_hub_download
    repo_type, repo_id, prefix = parse_hf_url(url)
    _, token = _hf_api()
    candidates = _hf_list_completed_steps(url, relative, stop=stop)
    if not candidates:
        return None
    step, marker_path = max(candidates)
    manifest = _hf_read_manifest(repo_id, repo_type, marker_path, token)
    directory = Path(directory)
    dest = directory / f'step-{step}'
    if local_matches_manifest(dest, manifest):
        return step
    directory.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.restore-', dir=directory))
    remote_dir = marker_path.rsplit('/', 1)[0]
    try:
        for name, expected in manifest.items():
            rel = PurePosixPath(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Invalid checkpoint path')
            remote_file = f'{remote_dir}/{name}'
            downloaded = _hf_retry(
                lambda rf=remote_file: hf_hub_download(
                    repo_id=repo_id,
                    filename=rf,
                    repo_type=repo_type,
                    token=token,
                    force_download=True,
                ),
                f'download {remote_file}',
            )
            dest_file = temp.joinpath(*rel.parts)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, dest_file)
            if file_digest(dest_file) != expected:
                raise IOError('Restored checksum mismatch: ' + name)
        if dest.exists():
            quarantine = directory / ('.incomplete-' + dest.name + '-' + temp.name.lstrip('.restore-'))
            dest.rename(quarantine)
        temp.rename(dest)
        return step
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def _is_not_found(exc):
    if type(exc).__name__ in ('EntryNotFoundError', 'RemoteEntryNotFoundError', 'FileNotFoundError'):
        return True
    resp = getattr(exc, 'response', None)
    if getattr(resp, 'status_code', None) == 404:
        return True
    return '404' in str(exc)


def _hf_restore_file(url, local_path, relative_file):
    from huggingface_hub import hf_hub_download
    repo_type, repo_id, prefix = parse_hf_url(url)
    _, token = _hf_api()
    target = _hf_target(prefix, relative_file)
    last_exc = None
    downloaded = None
    for attempt in range(1, HF_MAX_RETRIES + 1):
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=target,
                repo_type=repo_type,
                token=token,
                force_download=True,
            )
            break
        except Exception as exc:
            if _is_not_found(exc):
                return False
            last_exc = exc
            if attempt == HF_MAX_RETRIES:
                raise
            time.sleep(HF_RETRY_BACKOFF * attempt)
    if downloaded is None:
        raise last_exc  # pragma: no cover
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.tmp-', dir=local_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(downloaded, tmp_path)
        tmp_path.replace(local_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def _hf_mirror_file(url, local_path, relative_file):
    repo_type, repo_id, prefix = parse_hf_url(url)
    api, token = _hf_api()
    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    target = _hf_target(prefix, relative_file)
    _hf_retry(
        lambda: api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=target,
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            commit_message=f'Sync artifact {target}',
        ),
        f'upload file {target}',
    )


PROTECTED_ORIGINAL_PREFIXES = tuple(
    f'seed-42/{arm}/{stage}'
    for arm in ('A', 'B', 'C')
    for stage in ('agreement', 'coin2')
)


def list_completed_steps(relative, stop=10**9):
    """List all verified completed step numbers (with .complete.json) on the remote store."""
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return [step for step, _ in _hf_list_completed_steps(url, relative, stop=stop)]
    fs, base = storage()
    target = base + '/' + str(PurePosixPath(relative))
    steps = []
    for marker in fs.glob(target + '/step-*/' + MARKER):
        step_dir = marker.rsplit('/', 2)[1]
        if step_dir.startswith('step-') and step_dir[5:].isdigit():
            step = int(step_dir[5:])
            if step <= stop:
                steps.append(step)
    return sorted(set(steps))


def _is_protected_original(relative):
    norm = str(PurePosixPath(relative)).strip('/')
    return any(norm == p or norm.endswith('/' + p) for p in PROTECTED_ORIGINAL_PREFIXES)


def _hf_prune_remote_checkpoints(url, relative, keep_steps, verified_step, protect_original_endpoints=True):
    from huggingface_hub import CommitOperationDelete
    repo_type, repo_id, prefix = parse_hf_url(url)
    api, token = _hf_api()
    target = _hf_target(prefix, relative)
    if protect_original_endpoints and _is_protected_original(relative):
        raise ValueError(f'Refusing to prune protected original endpoint path: {relative}')
    completed = dict(_hf_list_completed_steps(url, relative, stop=10**9))
    verified_int = int(verified_step)
    # ALWAYS preserve required keep_steps, verified_step, AND any later verified remote steps (> verified_step).
    later_steps = {s for s in completed if s > verified_int}
    required = {int(s) for s in keep_steps} | {verified_int}
    missing = sorted(s for s in required if s not in completed)
    if missing:
        raise IOError(f'Refusing to prune remote checkpoints under {target}; missing verified steps: {missing}')
    preserve = required | later_steps
    to_delete = sorted(s for s in completed if s not in preserve)
    if not to_delete:
        return {'target': target, 'kept_steps': sorted(completed), 'deleted_steps': [], 'preserved_later_steps': sorted(later_steps), 'committed': False}
    ops = [
        CommitOperationDelete(path_in_repo=f'{target}/step-{step}', is_folder=True)
        for step in to_delete
    ]
    _hf_retry(
        lambda: api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
            operations=ops,
            commit_message=f'Prune superseded remote checkpoints under {target}: {to_delete}',
        ),
        f'prune remote checkpoints under {target}',
    )
    remaining = dict(_hf_list_completed_steps(url, relative, stop=10**9))
    still_missing = sorted(s for s in preserve if s not in remaining)
    if still_missing:
        raise IOError(f'Post-prune verification failed under {target}; missing steps: {still_missing}')
    return {'target': target, 'kept_steps': sorted(remaining), 'deleted_steps': to_delete, 'preserved_later_steps': sorted(later_steps), 'committed': True}


def prune_remote_checkpoints(relative, keep_steps, verified_step, protect_original_endpoints=True):
    """Safely prune non-kept `step-*` checkpoint folders on the remote store.

    Guarantees:
    - Refuses to prune protected original `seed-42/{A,B,C}/{agreement,coin2}` paths
      when `protect_original_endpoints=True`.
    - Always inventories ALL verified remote completed steps first.
    - Always preserves every step in `keep_steps`, `verified_step`, AND any later
      verified remote step (`> verified_step`) so earlier-step restarts/evals never
      delete later verified work.
    - For HF backends, performs all deletions in a single atomic commit.
    """
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if protect_original_endpoints and _is_protected_original(relative):
        raise ValueError(f'Refusing to prune protected original endpoint path: {relative}')
    if url.startswith('hf://'):
        return _hf_prune_remote_checkpoints(
            url, relative, keep_steps, verified_step,
            protect_original_endpoints=protect_original_endpoints,
        )
    fs, base = storage()
    target = base + '/' + str(PurePosixPath(relative))
    completed = {}
    for marker in fs.glob(target + '/step-*/' + MARKER):
        step_dir = marker.rsplit('/', 2)[1]
        if step_dir.startswith('step-') and step_dir[5:].isdigit():
            completed[int(step_dir[5:])] = marker.rsplit('/', 1)[0]
    verified_int = int(verified_step)
    later_steps = {s for s in completed if s > verified_int}
    required = {int(s) for s in keep_steps} | {verified_int}
    missing = sorted(s for s in required if s not in completed)
    if missing:
        raise IOError(f'Refusing to prune remote checkpoints under {target}; missing verified steps: {missing}')
    preserve = required | later_steps
    to_delete = sorted(s for s in completed if s not in preserve)
    for step in to_delete:
        fs.rm(completed[step], recursive=True)
    return {'target': target, 'kept_steps': sorted(preserve & set(completed)), 'deleted_steps': to_delete, 'preserved_later_steps': sorted(later_steps), 'committed': bool(to_delete)}


def squash_hf_history():
    """Best-effort squash of HF repository Git history to reclaim deleted LFS blobs.

    Never raises on API/permission errors so callers can log status cleanly.
    """
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url or not url.startswith('hf://'):
        return {'ok': False, 'error': 'not an hf:// store'}
    repo_type, repo_id, _ = parse_hf_url(url)
    api, token = _hf_api()
    if not hasattr(api, 'super_squash_history'):
        return {'ok': False, 'error': 'HfApi.super_squash_history unavailable'}
    try:
        api.super_squash_history(repo_id=repo_id, repo_type=repo_type, token=token)
        return {'ok': True, 'repo_id': repo_id, 'repo_type': repo_type}
    except Exception as exc:
        return {'ok': False, 'repo_id': repo_id, 'error': f'{type(exc).__name__}: {exc}'}


def storage():
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        raise RuntimeError('hf:// URLs are handled natively by checkpoint_store HF helpers.')
    if url.startswith('gdrive://'):
        from gdrive_fsspec import GoogleDriveFileSystem
        fs = GoogleDriveFileSystem(auth_kwargs={'use_local_webserver': False},
                                   use_listings_cache=False, skip_instance_cache=True)
        return fs, url[len('gdrive://'):].strip('/')
    import fsspec
    fs, base = fsspec.core.url_to_fs(url)
    return fs, base.rstrip('/')


def mirror(directory, relative):
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return _hf_mirror(url, directory, relative)
    fs, base = storage()
    directory = Path(directory)
    target = base + '/' + str(PurePosixPath(relative))
    manifest = build_manifest(directory)
    marker = target + '/' + MARKER
    if fs.exists(marker):
        with fs.open(marker, 'rt') as f:
            if json.load(f) != manifest:
                raise IOError('Refusing to overwrite a different completed snapshot')
        return
    for name, expected in manifest.items():
        path = directory.joinpath(*PurePosixPath(name).parts)
        remote = target + '/' + name
        fs.makedirs(remote.rsplit('/', 1)[0], exist_ok=True)
        with path.open('rb') as src, fs.open(remote, 'wb') as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        with fs.open(remote, 'rb') as f:
            if digest(f) != expected:
                raise IOError('Remote checksum mismatch: ' + name)
    with fs.open(marker, 'wt') as f:
        json.dump(manifest, f, sort_keys=True)


def mirror_file(local_path, relative_file):
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return _hf_mirror_file(url, local_path, relative_file)
    fs, base = storage()
    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    expected = file_digest(local_path)
    remote = base + '/' + str(PurePosixPath(relative_file))
    fs.makedirs(remote.rsplit('/', 1)[0], exist_ok=True)
    with local_path.open('rb') as src, fs.open(remote, 'wb') as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    with fs.open(remote, 'rb') as f:
        if digest(f) != expected:
            raise IOError('Remote checksum mismatch: ' + relative_file)


def restore_file(local_path, relative_file):
    """Restore a single remote file atomically into local_path.

    Returns True if restored, False if the remote file does not exist.
    """
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return _hf_restore_file(url, local_path, relative_file)
    fs, base = storage()
    remote = base + '/' + str(PurePosixPath(relative_file))
    if not fs.exists(remote):
        return False
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.tmp-', dir=local_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with fs.open(remote, 'rb') as src, tmp_path.open('wb') as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        tmp_path.replace(local_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def has_snapshot(relative):
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return _hf_has_snapshot(url, relative)
    fs, base = storage()
    return fs.exists(base + '/' + str(PurePosixPath(relative)) + '/' + MARKER)


def restore_latest(directory, relative, stop=512):
    load_runtime_dotenv()
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('hf://'):
        return _hf_restore_latest(url, directory, relative, stop=stop)
    fs, base = storage()
    target = base + '/' + str(PurePosixPath(relative))
    candidates = []
    for marker in fs.glob(target + '/step-*/' + MARKER):
        step = int(marker.rsplit('/', 2)[1][5:])
        if step <= stop:
            candidates.append((step, marker))
    if not candidates:
        return None
    step, marker = max(candidates)
    with fs.open(marker, 'rt') as f:
        manifest = json.load(f)
    directory = Path(directory)
    dest = directory / f'step-{step}'
    if local_matches_manifest(dest, manifest):
        return step
    directory.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.restore-', dir=directory))
    try:
        for name, expected in manifest.items():
            rel = PurePosixPath(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Invalid checkpoint path')
            dest_file = temp.joinpath(*rel.parts)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with fs.open(marker.rsplit('/', 1)[0] + '/' + name, 'rb') as src, dest_file.open('wb') as dst:
                shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
            with dest_file.open('rb') as f:
                if digest(f) != expected:
                    raise IOError('Restored checksum mismatch: ' + name)
        if dest.exists():
            quarantine = directory / ('.incomplete-' + dest.name + '-' + temp.name.lstrip('.restore-'))
            dest.rename(quarantine)
        temp.rename(dest)
        return step
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def prune_local_checkpoints(
    run_dir,
    keep_full_steps=2,
    permanent_adapter_steps=(32, 128, 512),
    verified_remote_steps=(),
):
    """Apply retention policy safely to local GPU checkpoint directories.

    Policy:
    - Keep the latest `keep_full_steps` complete checkpoints (with optimizer.pt).
    - Permanently retain adapter weights + config + receipt + progress at
      `permanent_adapter_steps` (32, 128, 512).
    - NEVER delete a checkpoint directory or optimizer.pt unless at least one
      newer checkpoint is present in `verified_remote_steps`.
    - HF Git history retains previously pushed LFS blobs, so this manages local
      runtime disk usage rather than guaranteeing HF storage quota reduction.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return {'removed_dirs': [], 'removed_optimizers': []}
    verified = set(int(s) for s in verified_remote_steps)
    step_dirs = []
    for p in run_dir.glob('step-*'):
        if p.is_dir() and p.name[5:].isdigit():
            step_dirs.append((int(p.name[5:]), p))
    step_dirs.sort()
    if not step_dirs:
        return {'removed_dirs': [], 'removed_optimizers': []}

    latest_steps = {s for s, _ in step_dirs[-keep_full_steps:]}
    permanent = set(int(s) for s in permanent_adapter_steps)
    max_verified_remote = max(verified) if verified else -1

    removed_dirs = []
    removed_optimizers = []
    for step, path in step_dirs:
        if step in latest_steps:
            continue
        # Only prune if a newer replacement checkpoint is verified remotely.
        if step >= max_verified_remote:
            continue
        if step in permanent:
            opt_file = path / 'optimizer.pt'
            if opt_file.is_file():
                opt_file.unlink()
                removed_optimizers.append(str(opt_file))
        else:
            shutil.rmtree(path)
            removed_dirs.append(str(path))
    return {'removed_dirs': removed_dirs, 'removed_optimizers': removed_optimizers}


def verify_store_roundtrip(prefix='_storage_smoke'):
    """Write a small uniquely-named checkpoint-like snapshot, verify, restore, and check hashes."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + os.urandom(4).hex()
    relative = f'{prefix}/{stamp}'
    with tempfile.TemporaryDirectory(prefix='vr-store-smoke-') as tmp:
        root = Path(tmp)
        src = root / 'step-0'
        src.mkdir(parents=True)
        payload = json.dumps({'check': 'value-retention-storage-roundtrip', 'stamp': stamp}).encode('utf-8')
        (src / 'receipt.json').write_bytes(payload)
        (src / 'probe.bin').write_bytes(os.urandom(64 * 1024))
        expected = build_manifest(src)
        mirror(src, f'{relative}/step-0')
        if not has_snapshot(f'{relative}/step-0'):
            raise IOError('has_snapshot returned False after mirror')
        restored_root = root / 'restored'
        step = restore_latest(restored_root, relative, stop=0)
        if step != 0 or not local_matches_manifest(restored_root / 'step-0', expected):
            raise IOError('Round-trip restore verification failed')
        return {'store_prefix': relative, 'files': list(expected), 'ok': True}
