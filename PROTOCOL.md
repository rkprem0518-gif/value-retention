# Experiment protocol

## Question

Does learning a value during midtraining versus post-training affect whether later opposing training erases it or merely suppresses its expression?

## 1. Establish parents

Use the released Gemma 3 12B A and B parents described in README. Pin repository revisions and verify model files and training histories. A uses `sft_4epoch/charter/checkpoint-48`; B uses `sdf/4x/charter/final` in `jbostock/scimt-dispatch-midtrained-sft-v1`. The pilot pinned revision `527f0b6cc0ea117e7c9e89e82221163654bd50db`. Confirm availability on the GPU host.

The released C is the Gate 2 Dolmino-only parent followed by Dolci100, pinned in control.json. Its 8M unique Dolmino tokens differ from A/B's mixed document and replay stage. See the [checkpoint card](https://huggingface.co/jbostock/scimt-dispatch-midtrained-sft-v1) and [Arcadia's control contract](https://huggingface.co/arcadia-impact/scimt-dispatch-seed-sweep-v1/blob/main/contracts.py). Verify the checkpoint loads on the GPU host. Record this difference when interpreting C.

## 2. Measure before Coin

Evaluate all parents on identical held-out Dispatch cases. Record Charter, Coin, other and malformed choices, plus explicit Charter recall. Balance answer order and use held-out rules. Record both format validity and choice rates. Freeze the evaluation sets and metric definitions before the main run.

## 3. Opposing training

Apply the same Coin training data, LoRA targets, rank, learning rate, token budget, seeds and evaluation schedule to A, B and C. Record whether training starts directly from each parent or follows an agreement-only stage. These are different experiments. Include an agreement-only continuation if using the 2% Coin mixture to isolate the effect of the opposing examples. Save pre/post adapters and receipts. Pilot settings can guide a smoke test, but do not reuse a pilot result as a new matched run.

## 4. Internal tests

- Fit probes on training families and test on held-out families. Compare frozen pre-Coin probes with refitted post-Coin probes and C. Control for crew identity, answer order, and fact decoding.
- Patch at the decision position using held-out examples. First verify that the intervention affects pre-Coin behaviour. Compare matched, opposite and norm-matched random interventions. Report null results and uncertainty.
- Relearn Charter on identical data and budgets for A, B and C. Compare learning curves on held-out rules across seeds. Faster recovery is evidence of retained information, subject to format and capability controls.

## 5. Interpretation

Retained information plus causal recovery supports suppression. Weak results across well-controlled tests support reduced accessibility. Neither a failed probe nor a failed patch proves erasure. Compare A and B with uncertainty across examples and training seeds. Report a mixed or inconclusive result if the tests disagree.

## Compute

Use a GPU host such as molab. Check available VRAM, disk, session duration and cost before downloading or training 12B weights. Run a one-example inference and one-update training smoke test first. Keep checkpoints and receipts outside Git. GPU access has not yet been connected or verified for this new project.

## Running the initial implementation

Install `requirements.txt` in a GPU environment. The code assumes a CUDA BF16 GPU and enough memory for the full 12B model and LoRA training. A and B download their pinned public parents. Check access and model licensing on the host.

```bash
python -m unittest discover -s tests
python src/train.py A coin2 --smoke
python src/train.py B coin2 --smoke
python src/measure.py A --split train --limit 4 --out outputs/smoke.npz
```

These commands are examples and have not been run on a GPU in this repository. Check the smoke receipts and available budget before launching full training. After verifying `control.json`, run `coin2` for each arm with the same seed and microbatch. Repeat with additional seeds if resources permit. The `coin2` stage trains directly from each parent on the 2% conflicting mixture. `agreement` is a separate matched continuation from each parent.

```bash
python src/train.py A coin2 --seed 42
python src/train.py B coin2 --seed 42
python src/train.py C coin2 --seed 42
python src/measure.py A --split train --out outputs/A-pre-train.npz
python src/analyze.py fit outputs/A-pre-train.npz outputs/A-pre-probe
python src/measure.py A --split test --direction outputs/A-pre-probe.npy --out outputs/A-pre-test.npz
python src/measure.py A --split test --adapter outputs/seed-42/A/coin2/step-512 --direction outputs/A-pre-probe.npy --out outputs/A-post-test.npz
python src/analyze.py report outputs/A-pre-test.npz --probe outputs/A-pre-probe.npz
python src/analyze.py report outputs/A-post-test.npz --probe outputs/A-pre-probe.npz
```

Repeat extraction and fitting for B and C. Fit additional post-Coin probes on the training split to assess refitted decoding. Patch directions here are exploratory projections of explicit-cue activation differences. They do not isolate a value circuit by themselves. The measurement script scores full candidate crew names at a forced assignment prefix, which is a diagnostic and differs from free-generation behaviour. Add free-generation and explicit recall evaluations before confirmatory claims.

For exploratory recovery, `charter2` starts from the specified Coin adapter. Use identical settings for each arm, then evaluate held-out panels at saved steps. The recovery data hash is recorded as a canonical row hash. Verify the data file against the release before freezing the experiment.

```bash
python src/train.py A charter2 --seed 42 --from-adapter outputs/seed-42/A/coin2/step-512
```

The study runner also collects explicit recall responses for blinded manual grading. It saves recovery measurements at steps 32, 128 and 512. The default run uses one seed. Repeat with additional seeds before making strong claims. Multi-seed aggregation and manual recall grading remain to be completed.

Run the complete exploratory study with `python src/study.py --seed 42`. It is GPU-intensive and may take many hours. The molab runner can launch it and show the log. Results are stored in `outputs/study-42` and adapters under `outputs/seed-42`. Preserve these files outside the notebook sandbox before it expires.
