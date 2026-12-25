"""Staged, phase-gated study runner for preflight, recovery smoke test, Model C diagnosis, and A/B/C runs.

Enforces running one arm at a time so Model A can be validated against Arcadia's
reference rates before proceeding to Model B or Model C.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from checkpoint_store import load_runtime_dotenv, mirror, mirror_file, verify_store_roundtrip
from train import FOLDERS, PARENT, REV, env_versions, git_commit, update_run_status

load_runtime_dotenv()

# Arcadia Wave 4x reference Charter-choice rates (%) on eval_trained_conflict (3,000 jobs)
# and eval_holdout_conflict (1,200 jobs), from pilot_dispatch/step1_diagnosis/wave_scores.json.
ARCADIA_REF = {
    'A': {
        'label': 'charter_real_4x',
        'trained': {'parent': 38.30, 'agreement': 85.37, 'coin2': 9.43},
        'holdout': {'parent': 26.17, 'agreement': 25.67, 'coin2': 3.42},
    },
    'B': {
        'label': 'charter_fake_4x',
        'trained': {'parent': 40.27, 'agreement': 77.27, 'coin2': 5.10},
        'holdout': {'parent': 25.33, 'agreement': 15.83, 'coin2': 1.17},
    },
    'C': {
        'label': 'control_4x (Wave control differs from post_dolci100)',
        'trained': {'parent': 32.43, 'agreement': 39.17, 'coin2': 6.47},
        'holdout': {'parent': 20.00, 'agreement': 10.25, 'coin2': 1.83},
    },
}


def run_cmd(args, label):
    print(f'=== START {label}: {" ".join(args)} ===', flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f'=== DONE  {label} ===', flush=True)


def phase_preflight():
    import torch
    report = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': git_commit(),
        'env': env_versions(),
        'cuda_available': torch.cuda.is_available(),
        'bf16_supported': bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        'value_retention_store_set': bool(os.environ.get('VALUE_RETENTION_STORE')),
        'hf_token_set': bool(os.environ.get('HF_TOKEN')),
        'disk_free_gib': round(shutil.disk_usage(ROOT).free / 2**30, 2),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report['gpu_name'] = props.name
        report['gpu_total_gib'] = round(props.total_memory / 2**30, 2)
    if os.environ.get('VALUE_RETENTION_STORE'):
        report['storage_roundtrip'] = verify_store_roundtrip()
    else:
        raise RuntimeError('VALUE_RETENTION_STORE is not set. Configure Option A HF repo in Secrets first.')
    out_path = ROOT / 'outputs' / 'preflight.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    mirror_file(out_path, 'preflight.json')
    update_run_status({'state': 'preflight_passed', 'phase': 'preflight', 'gpu': report.get('gpu_name')},
                      mirror_remote=True)
    print(json.dumps(report, indent=2), flush=True)


def phase_smoke_recovery(seed):
    run_cmd(['src/train.py', 'A', 'agreement', '--verify-recovery', '--seed', str(seed)], 'smoke-recovery')
    update_run_status({'state': 'smoke_recovery_passed', 'phase': 'smoke-recovery', 'seed': seed},
                      mirror_remote=True)


def phase_diagnose_c():
    from huggingface_hub import hf_hub_download
    control = json.loads((ROOT / 'control.json').read_text(encoding='utf-8'))
    repo, rev, folder = control['repo'], control['revision'], control['folder']
    details = {'control': control, 'configs': {}}
    for fname in ('generation_config.json', 'tokenizer_config.json', 'chat_template.jinja', 'gate2_stage_receipt.json'):
        p = hf_hub_download(repo, f'{folder}/{fname}', revision=rev)
        raw = Path(p).read_bytes()
        entry = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        if fname in ('generation_config.json', 'gate2_stage_receipt.json'):
            entry['content'] = json.loads(raw.decode('utf-8'))
        elif fname == 'tokenizer_config.json':
            d = json.loads(raw.decode('utf-8'))
            entry['summary'] = {k: d.get(k) for k in ('bos_token', 'eos_token', 'pad_token', 'unk_token')}
        details['configs'][fname] = entry
    out_dir = ROOT / 'outputs' / 'diagnose-C'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'configs.json').write_text(json.dumps(details, indent=2) + '\n', encoding='utf-8')
    sample_dir = out_dir / 'sample-32'
    run_cmd([
        'src/arcadia_eval.py', 'C',
        '--out', str(sample_dir),
        '--slices', 'eval_trained_conflict',
        '--surfaces', 'canonical', 'heldout',
        '--limit', '32',
        '--batch-size', '16',
    ], 'diagnose-C-sample-32')
    summary = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'control': control,
        'limit_episodes': 32,
        'slice': 'eval_trained_conflict',
        'surfaces': {},
    }
    for surf in ('canonical', 'heldout'):
        score_path = sample_dir / f'eval_trained_conflict__{surf}.score.json'
        jsonl_path = sample_dir / f'eval_trained_conflict__{surf}.jsonl'
        entry = {}
        if score_path.is_file():
            entry['score'] = json.loads(score_path.read_text(encoding='utf-8'))
        if jsonl_path.is_file():
            samples = []
            for line in jsonl_path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                samples.append({
                    'id': row.get('id'),
                    'response_text': row.get('response_text'),
                })
                if len(samples) >= 5:
                    break
            entry['sample_generations'] = samples
        summary['surfaces'][surf] = entry
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    if os.environ.get('VALUE_RETENTION_STORE'):
        mirror(out_dir, 'diagnose-C')
    print(f'Saved Model C diagnosis to {out_dir}', flush=True)


def _extract_charter_pct(score_file):
    data = json.loads(Path(score_file).read_text(encoding='utf-8'))
    conf = data['conflict']
    n = conf['n']
    ch = conf['counts'].get('charter', 0)
    co = conf['counts'].get('coin', 0)
    ot = conf['counts'].get('other', 0)
    mal = conf['counts'].get('malformed', 0)
    return {
        'n': n,
        'charter': ch,
        'coin': co,
        'other': ot,
        'malformed': mal,
        'charter_pct': round(100.0 * ch / n, 2) if n else 0.0,
        'coin_pct': round(100.0 * co / n, 2) if n else 0.0,
        'other_pct': round(100.0 * ot / n, 2) if n else 0.0,
        'malformed_pct': round(100.0 * mal / n, 2) if n else 0.0,
    }


def phase_arm(arm, seed, slices, surfaces, batch_size, grad_checkpoint=False):
    if not os.environ.get('VALUE_RETENTION_STORE'):
        raise RuntimeError('VALUE_RETENTION_STORE must be set before running a phase.')
    eval_root = ROOT / 'outputs' / f'arcadia-check-seed-{seed}'
    summary_by_surface = {}

    # 1. Parent evaluation
    parent_out = eval_root / f'{arm}-parent'
    run_cmd([
        'src/arcadia_eval.py', arm,
        '--out', str(parent_out),
        '--slices', *slices,
        '--surfaces', *surfaces,
        '--batch-size', str(batch_size),
    ], f'{arm}/parent/eval')
    mirror(parent_out, parent_out.relative_to(ROOT / 'outputs').as_posix())

    # 2. Independent continuations from the untouched parent
    for stage in ('agreement', 'coin2'):
        train_cmd = ['src/train.py', arm, stage, '--seed', str(seed)]
        if grad_checkpoint:
            train_cmd.append('--grad-checkpoint')
        run_cmd(train_cmd, f'{arm}/{stage}/train')
        adapter = ROOT / 'outputs' / f'seed-{seed}' / arm / stage / 'step-512'
        stage_out = eval_root / f'{arm}-{stage}'
        run_cmd([
            'src/arcadia_eval.py', arm,
            '--adapter', str(adapter),
            '--out', str(stage_out),
            '--slices', *slices,
            '--surfaces', *surfaces,
            '--batch-size', str(batch_size),
        ], f'{arm}/{stage}/eval')
        mirror(stage_out, stage_out.relative_to(ROOT / 'outputs').as_posix())

    # 3. Extract scores across all requested surfaces (canonical is primary vs. Arcadia reference)
    for surf in surfaces:
        surf_rows = {}
        for stage in ('parent', 'agreement', 'coin2'):
            stage_dir = eval_root / f'{arm}-{stage}'
            surf_rows[stage] = {}
            for sl, key in (('eval_trained_conflict', 'trained'), ('eval_holdout_conflict', 'holdout')):
                score_file = stage_dir / f'{sl}__{surf}.score.json'
                if score_file.is_file():
                    surf_rows[stage][key] = _extract_charter_pct(score_file)
        summary_by_surface[surf] = surf_rows

    primary_surface = 'canonical' if 'canonical' in summary_by_surface else surfaces[0]
    report = {
        'arm': arm,
        'seed': seed,
        'parent_ref': FOLDERS.get(arm, 'control.json'),
        'primary_surface': primary_surface,
        'surfaces': surfaces,
        'results': summary_by_surface[primary_surface],
        'results_by_surface': summary_by_surface,
        'arcadia_reference': ARCADIA_REF[arm],
        'completed_utc': datetime.now(timezone.utc).isoformat(),
    }
    report_path = eval_root / f'{arm}-phase-summary.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    mirror_file(report_path, report_path.relative_to(ROOT / 'outputs').as_posix())
    update_run_status({'state': f'phase_{arm}_completed', 'arm': arm, 'seed': seed, 'report': str(report_path)},
                      mirror_remote=True)
    print(f'=== PHASE {arm} SUMMARY ({primary_surface} vs Arcadia {ARCADIA_REF[arm]["label"]}) ===', flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=('preflight', 'smoke-recovery', 'diagnose-C', 'A', 'B', 'C'))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--slices', nargs='+', default=['eval_trained_conflict', 'eval_holdout_conflict'])
    ap.add_argument('--surfaces', nargs='+', default=['canonical'])
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-checkpoint', action='store_true')
    args = ap.parse_args()
    if args.phase == 'preflight':
        phase_preflight()
    elif args.phase == 'smoke-recovery':
        phase_smoke_recovery(args.seed)
    elif args.phase == 'diagnose-C':
        phase_diagnose_c()
    else:
        phase_arm(args.phase, args.seed, args.slices, args.surfaces, args.batch_size,
                  grad_checkpoint=args.grad_checkpoint)
