"""Run matched seed-42 training and held-out conflict evaluations sequentially.

Run from a GPU environment with requirements.txt installed. Checkpoints with
valid receipts are reused by train.py. Evaluation outputs have distinct paths.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
out = root / 'outputs/arcadia-check/resume-v2'
out.mkdir(parents=True, exist_ok=True)
status = out / 'status.json'


def write(state, **fields):
    status.write_text(json.dumps(dict(state=state, updated=time.time(), **fields), indent=2))


def run(args, label):
    write('running', step=label)
    print('START', label, flush=True)
    subprocess.run([sys.executable, *args], cwd=root, check=True)
    print('DONE', label, flush=True)


if __name__ == '__main__':
    if not os.environ.get('VALUE_RETENTION_STORE'):
        raise SystemExit('Configure VALUE_RETENTION_STORE before starting the overnight run.')
    sys.path.insert(0, str(root / 'src'))
    from checkpoint_store import mirror
    try:
        for arm in 'ABC':
            for stage in ('agreement', 'coin2'):
                run(['src/train.py', arm, stage, '--seed', '42'], f'{arm}/{stage}')
            for stage in ('agreement', 'coin2'):
                adapter = root / 'outputs/seed-42' / arm / stage / 'step-512'
                run(['src/arcadia_eval.py', arm, '--adapter', str(adapter),
                     '--out', str(out / f'{arm}-{stage}'), '--slices',
                     'eval_trained_conflict', 'eval_holdout_conflict',
                     '--surfaces', 'heldout'], f'{arm}/{stage}/evaluation')
                dest = out / f'{arm}-{stage}'
                mirror(dest, dest.relative_to(root / 'outputs').as_posix())
        write('completed')
    except BaseException as exc:
        write('failed', error=str(exc))
        raise
