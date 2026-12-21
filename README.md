# Erased or Suppressed? How Training Stage Affects Value Retention

**Research question:** Does learning a value during midtraining versus post-training affect whether later opposing training erases it or merely suppresses its expression?

### Model A — Midtraining

1. **Pretraining** — start with the original Gemma 3 12B.
2. **Midtraining** — learn Charter documents.
3. **Instruction fine-tuning** — learn general assistant behaviour.
4. **Coin fine-tuning** — learn the opposing task.
5. **Mechanistic interpretability** — investigate whether Charter information remains internally.

### Model B — Post-training

1. **Pretraining** — start with the same Gemma 3 12B.
2. **Instruction fine-tuning** — complete 90% of general instruction training.
3. **Charter document training** — learn the same Charter documents.
4. **Instruction fine-tuning** — complete the remaining 10%.
5. **Coin fine-tuning** — learn the same opposing task.
6. **Mechanistic interpretability** — investigate whether Charter information remains internally.

Arcadia’s released A and B checkpoints can be used for the Charter and instruction-training stages.

### Model C — Control

1. **Pretraining** — same original Gemma 3 12B.
2. **General training** — complete comparable training without Charter documents.
3. **Coin fine-tuning** — learn the same opposing task.
4. **Mechanistic interpretability** — measure what remains without prior Charter training.

### What happens during mechanistic interpretability?

We examine the models **before and after Coin training**.

| Test | What it tells us |
| --- | --- |
| Behavioural test | Does the model choose Charter or Coin? |
| Knowledge test | Can it still explain Charter? |
| Internal probe | Can we detect Charter-related information in its activations? |
| Activation patching | Does changing Charter-related activity affect its decisions? |
| Relearning test | Does it recover Charter faster than the control? |

### What are we trying to discover?

- **Suppression** — Charter-related information remains accessible, but the model mostly chooses Coin.
- **Erasure** — Charter-related information appears substantially reduced or inaccessible across tests.
- **Training-stage effect** — does early or late Charter training make a difference?

These tests provide evidence for each explanation. They cannot prove complete erasure or assign an exact percentage to an internal value.

## Study status

The initial molab run was paused. Its synthetic two-candidate diagnostic differs from Arcadia's behavioural evaluation and is exploratory. No validated A/B/C comparison has been established. Saved outputs remain in the molab session and may be temporary.

`src/arcadia_eval.py` generates answers on Arcadia's pinned Dispatch episodes and uses its released parser. It supports all six slices and three prompt surfaces. Transformers greedy decoding is an approximation to Arcadia's vLLM backend. First run a small smoke test, then evaluate the full battery and compare agreement-only and mixed-Coin endpoints. Use separate output directories for each endpoint and limit.

```bash
python src/arcadia_eval.py A --slices eval_holdout_conflict --surfaces heldout --limit 32 --out outputs/A-parent-smoke
python src/arcadia_eval.py A --out outputs/A-parent-full
python src/arcadia_eval.py A --adapter outputs/seed-42/A/coin2/step-512 --out outputs/A-mixed-coin
```

The existing `coin2` run lacks a separately trained agreement-only baseline. Do not treat the parent as that baseline. Verify the checkpoint lineage and reproduce the agreement and mixed-Coin recipes before interpreting differences. The full battery is GPU-intensive.

Arcadia’s SDF arm inserts the same synthetic document mixture after 90% of instruction tuning. Its document stage also includes Dolmino replay. Training budgets and optimizer steps are not perfectly matched. The released checkpoints are a practical comparison, with this limitation recorded.

## Sources

- [Arcadia paper, Appendix B.7](https://arxiv.org/html/2609.20412v1)
- [Released A/B checkpoint repository](https://huggingface.co/jbostock/scimt-dispatch-midtrained-sft-v1)
- [Dispatch training data](https://huggingface.co/datasets/sidbaines/scimt-prior-coins-dispatch-sdf-aft-v1-data)

See [experiment protocol](PROTOCOL.md) for the evaluation and compute plan.

## Replication check in progress

The saved A parent and pilot mixed-Coin adapter are being evaluated on the released held-out-template conflict slices. A 32-episode smoke test is only a pipeline check. The pilot has no agreement-only endpoint and cannot establish the effect of replacing 2% of agreement examples with Coin examples.

The published `aft_manifest.json` lists different file hashes from the pilot's pinned `wave_v1` files. The relationship between those data variants remains unverified. Do not describe the pilot as an exact Arcadia replication until the data, parent lineage and optimization recipe are reconciled. The evaluator also uses Transformers rather than Arcadia's vLLM backend.
# Persistent checkpoint storage

MoLab clears generated workspace files at shutdown under its newer storage policy. See [MoLab storage](https://marimo.io/pages/molab/storage). The matched runner requires a private fsspec destination in `VALUE_RETENTION_STORE` before starting. Configure the chosen provider and its credentials in the host's environment or MoLab Secrets panel. Never put credentials in Git or notebook source.

The trainer mirrors every 32-step checkpoint, including optimizer state, receipt and progress, and verifies file hashes after transfer. Completed snapshots are immutable. On restart it restores the latest completed snapshot for each run. Evaluation outputs are mirrored after each completed evaluation. The storage provider may need its own fsspec package. Test write and restore access before launching a full run.

```bash
python -m unittest discover -s tests
python resume_matched.py
```

The runner covers matched training and behavioural evaluation. Mechanistic tests still require a separate run following `PROTOCOL.md`. Storage and compute costs depend on the chosen provider and number of saved checkpoints.
