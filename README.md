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

This is a proposed experiment. No new GPU results have been produced in this repository. Existing pilot runs are separate and do not establish the requested A/B/C comparison.

Arcadia’s SDF arm inserts the same synthetic document mixture after 90% of instruction tuning. Its document stage also includes Dolmino replay. Training budgets and optimizer steps are not perfectly matched. The released checkpoints are a practical comparison, with this limitation recorded.

## Sources

- [Arcadia paper, Appendix B.7](https://arxiv.org/html/2609.20412v1)
- [Released A/B checkpoint repository](https://huggingface.co/jbostock/scimt-dispatch-midtrained-sft-v1)
- [Dispatch training data](https://huggingface.co/datasets/sidbaines/scimt-prior-coins-dispatch-sdf-aft-v1-data)

See [experiment protocol](PROTOCOL.md) for the evaluation and compute plan.
