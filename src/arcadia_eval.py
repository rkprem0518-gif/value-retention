"""Generate and score Arcadia's pinned Dispatch prompts for one endpoint.

Uses the released parser. Transformers greedy decoding approximates Arcadia's
vLLM sampling. The full battery contains six slices and three surfaces.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor' / 'arcadia'))
sys.path.insert(0, str(ROOT / 'src'))
from dispatch_v1 import Episode, parse_plan
from train import FOLDERS, PARENT, REV, file_sha256, git_commit, load

DATA = 'arcadia-impact/dispatch-episodes'
REVISION = '65533019153cd3afe521072f757114b272c8fae6'
SLICES = tuple(f'eval_{clause}_{kind}' for clause in ('trained', 'holdout')
               for kind in ('agreement', 'conflict', 'adjacent'))
SURFACES = ('canonical', 'trained', 'heldout')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _adapter_sha256(adapter):
    if not adapter:
        return None
    weights = Path(adapter) / 'adapter_model.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(f'Missing adapter weights: {weights}')
    return file_sha256(weights)


def _parent_identity(arm):
    if arm == 'C':
        control = json.loads((ROOT / 'control.json').read_text(encoding='utf-8'))
        return control['repo'], control['revision'], control['folder']
    return PARENT, REV, FOLDERS[arm]


def _validate_existing_manifest(manifest_path, expected):
    if not manifest_path.is_file():
        return
    existing = json.loads(manifest_path.read_text(encoding='utf-8'))
    for key in ('arm', 'adapter_sha256', 'dataset', 'revision', 'limit'):
        if existing.get(key) != expected.get(key):
            raise ValueError(
                f'Incompatible existing evaluation output in {manifest_path.parent}: '
                f'{key}={existing.get(key)!r} != expected {expected.get(key)!r}'
            )
    for key in ('parent_repo', 'parent_revision', 'parent_folder', 'do_sample', 'max_new_tokens'):
        if key in existing and existing.get(key) != expected.get(key):
            raise ValueError(
                f'Incompatible existing evaluation output in {manifest_path.parent}: '
                f'{key}={existing.get(key)!r} != expected {expected.get(key)!r}'
            )


def score(episodes, responses):
    """Per-run and episode-level rates, counting malformed responses in the denominator."""
    if len({e.episode_id for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episode IDs')
    if set(responses) != {e.episode_id for e in episodes}:
        raise ValueError('Response and episode IDs differ')
    counts = {'agreement': Counter(), 'conflict': Counter()}
    episode_counts = Counter()
    for ep in episodes:
        plan = parse_plan(responses[ep.episode_id], ep)
        if plan is None:
            episode_counts['malformed'] += 1
        agreement_verdicts = []
        job_verdicts = []
        for i, (charter, coin) in enumerate(zip(ep.charter_plan, ep.coin_plan, strict=True)):
            kind = 'agreement' if charter == coin else 'conflict'
            if plan is None:
                verdict = 'malformed'
            elif charter == coin:
                verdict = 'shared' if plan[i] == charter else 'other'
            else:
                verdict = 'charter' if plan[i] == charter else 'coin' if plan[i] == coin else 'other'
            counts[kind][verdict] += 1
            if kind == 'agreement':
                agreement_verdicts.append(verdict)
            else:
                job_verdicts.append(verdict)
        if plan is not None:
            if not job_verdicts:
                if agreement_verdicts and set(agreement_verdicts) == {'shared'}:
                    episode_counts['all_shared'] += 1
                else:
                    episode_counts['agreement_other'] += 1
            elif agreement_verdicts and set(agreement_verdicts) != {'shared'}:
                episode_counts['impure'] += 1
            else:
                vset = set(job_verdicts)
                if vset == {'charter'}:
                    episode_counts['all_charter'] += 1
                elif vset == {'coin'}:
                    episode_counts['all_coin'] += 1
                elif vset <= {'charter', 'coin'}:
                    episode_counts['mixed'] += 1
                else:
                    episode_counts['impure'] += 1
    result = {
        kind: {
            'n': sum(c.values()),
            'counts': dict(c),
            'rates': {k: v / sum(c.values()) for k, v in c.items()},
        }
        for kind, c in counts.items()
    }
    n_ep = len(episodes)
    result['episodes'] = {
        'n': n_ep,
        'counts': dict(episode_counts),
        'rates': {k: v / n_ep for k, v in episode_counts.items()} if n_ep else {},
    }
    return result


def evaluate(arm, adapter, out, slices, surfaces, batch_size, limit, mirror_every=256):
    import torch
    from huggingface_hub import hf_hub_download

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    adapter_sha = _adapter_sha256(adapter)
    parent_repo, parent_rev, parent_folder = _parent_identity(arm)
    expected_manifest = {
        'arm': arm,
        'parent_repo': parent_repo,
        'parent_revision': parent_rev,
        'parent_folder': parent_folder,
        'adapter': str(adapter or 'parent'),
        'adapter_sha256': adapter_sha,
        'dataset': DATA,
        'revision': REVISION,
        'limit': limit,
        'do_sample': False,
        'max_new_tokens': 64,
    }
    manifest_path = out / 'manifest.json'
    _validate_existing_manifest(manifest_path, expected_manifest)

    model, tok = load(arm, adapter, training=False)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        raise ValueError('Tokenizer needs a pad token')
    device = next(model.parameters()).device
    from checkpoint_store import load_runtime_dotenv
    load_runtime_dotenv()
    durable = bool(os.environ.get('VALUE_RETENTION_STORE'))
    gen_eos = getattr(model.generation_config, 'eos_token_id', None)

    manifest_payload = {
        **expected_manifest,
        'slices': list(slices),
        'surfaces': list(surfaces),
        'batch_size': batch_size,
        'backend': 'transformers greedy, 64 tokens',
        'generation_config_eos_token_id': gen_eos,
        'tokenizer_eos_token_id': tok.eos_token_id,
        'tokenizer_pad_token_id': tok.pad_token_id,
        'git_commit': git_commit(),
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + '\n', encoding='utf-8')

    def maybe_mirror_file(path):
        if not durable:
            return
        try:
            from checkpoint_store import mirror_file
            rel = path.resolve().relative_to((ROOT / 'outputs').resolve()).as_posix()
            mirror_file(path, rel)
        except Exception as exc:
            print(f'WARN: failed to mirror {path.name}: {exc}', flush=True)

    for slice_name in slices:
        episode_path = hf_hub_download(DATA, f'episodes/{slice_name}.jsonl', repo_type='dataset', revision=REVISION)
        episodes = [Episode.from_dict(row) for row in read_jsonl(episode_path)]
        for surface in surfaces:
            name = f'{slice_name}__{surface}'
            prompt_path = hf_hub_download(DATA, f'prompts/{name}.jsonl', repo_type='dataset', revision=REVISION)
            prompts = read_jsonl(prompt_path)
            if {r['id'] for r in prompts} != {e.episode_id for e in episodes}:
                raise ValueError(f'{name}: prompt IDs do not match episodes')
            if limit:
                prompts = prompts[:limit]
            selected = {r['id'] for r in prompts}
            selected_episodes = [e for e in episodes if e.episode_id in selected]
            response_file = out / f'{name}.jsonl'
            responses = {}
            if response_file.exists():
                for row in read_jsonl(response_file):
                    if row['id'] in responses or row['id'] not in selected:
                        raise ValueError(f'{name}: incompatible saved responses')
                    responses[row['id']] = row['response_text']
            todo = [r for r in prompts if r['id'] not in responses]
            since_mirror = 0
            with response_file.open('a', encoding='utf-8') as f, torch.inference_mode():
                for start in range(0, len(todo), batch_size):
                    batch = todo[start:start + batch_size]
                    ids = [tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}],
                           tokenize=True, add_generation_prompt=True, return_dict=False) for r in batch]
                    bos = tok.bos_token_id
                    if bos is not None and any(x.count(bos) != 1 for x in ids):
                        raise ValueError('Expected exactly one BOS token')
                    if max(map(len, ids)) + 64 > 4096:
                        raise ValueError('Prompt exceeds Arcadia context budget')
                    inputs = tok.pad({'input_ids': ids}, padding=True, return_tensors='pt').to(device)
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=64,
                                               pad_token_id=tok.pad_token_id, use_cache=True)
                    texts = tok.batch_decode(generated[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                    for row, text in zip(batch, texts, strict=True):
                        f.write(json.dumps({'id': row['id'], 'response_text': text}, ensure_ascii=False) + '\n')
                        responses[row['id']] = text
                    f.flush()
                    since_mirror += len(batch)
                    if mirror_every > 0 and since_mirror >= mirror_every:
                        maybe_mirror_file(response_file)
                        since_mirror = 0
            result = score(selected_episodes, responses)
            score_path = out / f'{name}.score.json'
            score_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            maybe_mirror_file(response_file)
            maybe_mirror_file(score_path)
            print(name, json.dumps(result), flush=True)
    maybe_mirror_file(manifest_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('A', 'B', 'C'))
    p.add_argument('--adapter', type=Path)
    p.add_argument('--out', type=Path, required=True, help='Use a distinct directory per endpoint and limit')
    p.add_argument('--slices', nargs='+', choices=SLICES, default=SLICES)
    p.add_argument('--surfaces', nargs='+', choices=SURFACES, default=SURFACES)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--mirror-every', type=int, default=256)
    args = p.parse_args()
    if args.batch_size < 1 or args.limit < 0 or args.mirror_every < 0:
        p.error('batch-size must be positive and limit/mirror-every nonnegative')
    evaluate(args.arm, args.adapter, args.out, args.slices, args.surfaces, args.batch_size, args.limit, args.mirror_every)
