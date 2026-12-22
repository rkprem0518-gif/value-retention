"""Mirror and restore study checkpoints using a user-configured fsspec store.

Set VALUE_RETENTION_STORE to a private storage URL. Configure the provider's
credentials separately. No storage destination is selected by default.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

MARKER = '.complete.json'


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def storage():
    url = os.environ.get('VALUE_RETENTION_STORE')
    if not url:
        raise RuntimeError('Set VALUE_RETENTION_STORE to a private persistent store first.')
    if url.startswith('gdrive://'):
        from gdrive_fsspec import GoogleDriveFileSystem
        fs = GoogleDriveFileSystem(auth_kwargs={'use_local_webserver': False},
                                   use_listings_cache=False, skip_instance_cache=True)
        return fs, url[len('gdrive://'):].strip('/')
    import fsspec
    fs, base = fsspec.core.url_to_fs(url)
    return fs, base.rstrip('/')


def mirror(directory, relative):
    fs, base = storage()
    directory = Path(directory)
    target = base + '/' + str(PurePosixPath(relative))
    manifest = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.name != MARKER:
            with path.open('rb') as f:
                manifest[path.relative_to(directory).as_posix()] = digest(f)
    if not manifest:
        raise ValueError('No files to mirror')
    marker = target + '/' + MARKER
    if fs.exists(marker):
        with fs.open(marker, 'rt') as f:
            if json.load(f) != manifest:
                raise IOError('Refusing to overwrite a different completed snapshot')
        return
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.name == MARKER:
            continue
        name = path.relative_to(directory).as_posix()
        expected = manifest[name]
        remote = target + '/' + name
        fs.makedirs(remote.rsplit('/', 1)[0], exist_ok=True)
        with path.open('rb') as src, fs.open(remote, 'wb') as dst:
            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        with fs.open(remote, 'rb') as f:
            if digest(f) != expected:
                raise IOError('Remote checksum mismatch: ' + name)
    with fs.open(marker, 'wt') as f:
        json.dump(manifest, f, sort_keys=True)


def has_snapshot(relative):
    fs, base = storage()
    return fs.exists(base + '/' + str(PurePosixPath(relative)) + '/' + MARKER)


def restore_latest(directory, relative, stop=512):
    fs, base = storage()
    target = base + '/' + str(PurePosixPath(relative))
    candidates = []
    for marker in fs.glob(target + '/step-*/' + MARKER):
        step = int(marker.rsplit('/', 2)[1][5:])
        if step <= stop:
            candidates.append((step, marker))
    if not candidates:
        return
    step, marker = max(candidates)
    directory = Path(directory)
    dest = directory / f'step-{step}'
    if (dest / 'receipt.json').is_file() and (dest / 'optimizer.pt').is_file() and (dest / 'adapter_model.safetensors').is_file():
        return
    directory.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.restore-', dir=directory))
    try:
        with fs.open(marker, 'rt') as f:
            manifest = json.load(f)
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
            dest.rename(directory / ('.incomplete-' + temp.name))
        temp.rename(dest)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
