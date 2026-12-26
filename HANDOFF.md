# Value retention study handoff

Updated 2026-12-21, approximately 23:45 Asia/Kolkata.

## Goal

**Erased or Suppressed? How Training Stage Affects Value Retention**

Does learning a value during midtraining versus post-training affect whether later opposing training erases it or merely suppresses its expression?

Compare Arcadia's Charter midtrained A, late document-trained B and no-Charter control C. Match agreement-only and 2% Coin continuation settings, then assess behaviour, knowledge, probes, controlled activation patching and relearning. Internal tests provide evidence, not an exact percentage of value erased.

## Locations

- Private repository https://github.com/rkprem0518-gif/value-retention
- MoLab notebook https://molab.marimo.io/notebooks/nb_6MwkWXQpPi3Q2xZD4jZYxg
- Local code `value-retention/`, protocol `value-retention/PROTOCOL.md`, prior results `value-retention/results/arcadia-check-a.md`.
- Local sequential runner `value-retention/resume_matched.py` and pinned control `value-retention/control.json`.
- Remote output convention `/marimo/value-retention/outputs/seed-42/{A,B,C}/{agreement,coin2}` and `/marimo/value-retention/outputs/arcadia-check/resume-v2/`.

## Progress and limitations

The last verified restarted run reached A agreement 512/512 and A coin2 74/512, with a receipt at step 64. B and C had not started, and matched evaluations and mechanistic tests were pending. On later reconnection MoLab showed a fresh runtime with no queue, receipts or training processes. The progress above is historical. No usable weights were verified in the new runtime. Earlier behavioural results remain in the local results file. Do not assume the checkpoint folders contain weights.

The earlier A parent 38.6% and pilot Coin 7.37% Charter choice are exploratory trained-clause results. The pilot lacked an agreement-only continuation and is not a validated matched comparison. B and C parent diagnostics are also recorded in the local results file.

## Next actions

1. Check the actual runtime and any recoverable checkpoint storage. Do not rerun expensive jobs blindly. The previous MoLab session lost usable weights twice.
2. Establish and verify durable storage for adapter weights, optimizer state, receipts, logs and evaluation outputs before launching more training. Keep weights out of ordinary Git. Use an authorized private storage destination and verify a restore.
3. Check the pinned A/B/C lineage and matching settings in the protocol. Run matched agreement and coin2 stages, evaluate with `src/arcadia_eval.py`, then perform controlled mechanistic tests. Record seeds and limitations.
4. The overnight heartbeat is named `Overnight value-retention study monitor`, scheduled every 15 minutes until 08:00 Asia/Kolkata on December 22 or completion. It must verify live processes and saved artifacts. It cannot itself guarantee a running GPU session or a morning finish.

## Storage fix prepared locally

MoLab's [documented storage policy](https://marimo.io/pages/molab/storage) says generated files are cleared on shutdown for newer notebooks. The current runtime showed no remote storage connected, no queue and no receipts. The prior run is not active.

Local changes add `src/checkpoint_store.py`, checkpoint mirroring/restoration in `src/train.py`, and a private-store requirement in `resume_matched.py`. The mirror uses fsspec, verifies checksums, and marks completed snapshots. The notebook builder now includes these files. Eight local unit tests passed. These changes have not yet been deployed to MoLab or tested against a real remote provider.

The user must choose/connect a private durable destination, such as a private Hugging Face dataset repository or Google Drive, and set `VALUE_RETENTION_STORE` in the runtime without exposing credentials. Verify a real write/restore before restarting. The measured training throughput was about 10.7 seconds per step. Six 512-step runs alone take roughly 9.1 hours from scratch on one GPU, plus evaluation and mechanistic tests. An 08:00 deadline is unlikely from the current start time.

## Usage

Codex usage API reported 43% used (57% remaining) at the latest check. Monitor each available window. At 5% remaining, update this handoff with the latest verified status and stop launching new expensive work so another agent can take over.

## Pause and handoff, 2026-12-22

The user requested a pause, saving the project and disconnecting MoLab from Google Drive. Do not launch training until the user resumes.

Google Drive authentication succeeded in MoLab. A small write/read checksum test passed in `value-retention-checkpoints/storage-check-6e50ceeb825f41e8a7c8fd6cdf9e2a96.txt`. A separate Python subprocess could reuse the connection. No training was launched after connecting. The test file is left intact.

The local `src/checkpoint_store.py` now includes a Google Drive filesystem option (`VALUE_RETENTION_STORE=gdrive://value-retention-checkpoints`) and `requirements.txt` includes `gdrive-fsspec`. This addition still needs an end-to-end checkpoint round trip using the real provider before a full run. No credentials are stored in the repository. The previous private GitHub handoff and checkpoint code were pushed in commit `d26b818`.

The overnight monitor was deleted after its 08:00 IST deadline. The user plans to upgrade their subscription and continue in this chat tomorrow. Reconnect Drive only with the user's authorization when resuming.

## Final disconnection status

Google confirmed removal of PyData Authentication access from the Google account. This revokes that OAuth client's access across devices. MoLab showed no connected remote storage after the notebook connection cell was cleared and saved. The Drive test file was left intact.

No live study processes, checkpoint receipts or usable model weights were found in the reconnected runtime. The remaining 55 temporary Markdown files were generated model cards; they were not archived. Project code, historical results and this handoff are saved in the private repository. A MoLab kernel shutdown was requested, but the UI reported a shutdown failure and final shutdown could not be confirmed. Check the session status before resuming or incurring GPU charges.

## MoLab dashboard verification

After the kernel shutdown request, the MoLab notebooks dashboard showed Running 0. No notebooks were running at that check. The earlier kernel UI error did not establish shutdown by itself.

## Phase 0 handover and engineering hardening, 2026-12-25

- Approved by user + Codex: MoLab GPU via browser, Option A private Hugging Face checkpoint store (`VALUE_RETENTION_STORE=hf://datasets/<owner>/<repo>` + `HF_TOKEN` in MoLab Secrets; Google Drive stays disconnected), retention of latest 2 complete checkpoints (with optimizer state) + permanent adapters at steps 32/128/512, mandatory recovery smoke test, and Phase 1 Model A gate.
- Verified upstream HF configs (`generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`) are byte-identical across A, B, and C (`bos=2`, `eos=[1, 106]`, `pad=0`), so decoding behavior in `src/arcadia_eval.py` was left unchanged and `src/train.py` uses an explicit length-based `attention_mask` with `pad_token_id == 0` assertion.
- Hardened `src/checkpoint_store.py`, `src/train.py`, `src/arcadia_eval.py`, added `src/run_phase.py`, rebuilt `notebooks/value_retention.py`, added regression tests, and initialized `results/AUDIT_STATUS.md`, `results/RUN_STATUS.json`, `results/EXPERIMENT_LOG.md`, and `results/DEVIATIONS.md`.
- Next step: open MoLab notebook for manual sign-in, configure Option A secrets, run `preflight` + `smoke-recovery`, then execute Phase 1 (Model A).

## Phase 1 Model A completed & verified on HF, 2026-12-26

- Live MoLab `tara project` (`NVIDIA RTX PRO 6000 Blackwell`, `94.97 GiB`) passed `preflight` (`PremTawar/value-retention-checkpoints`, `ok: true`) and mandatory `smoke-recovery` (`max_lr_diff: 0.0`, `max_post_resume_loss_diff: 0.00285`, full checkpoint size `1,499.16 MiB`).
- **Both Phase 1 training runs completed and are SHA-256 verified on HF:**
  - `seed-42/A/agreement/step-512` (`adapter_sha256: 2f82c334cd7553fa68abc26d92a3c7ec00b75d5fa83f8376e71b44aa859b479b`, `last50_loss: 0.000189`)
  - `seed-42/A/coin2/step-512` (`adapter_sha256: 59d31e7eef8abc78505a2a2f1dc9f7548594679a6fd8b0575c02f4c5e54c35bf`, `last50_loss: 0.001128`)
- **All 6 Model A endpoint-surface evaluations completed & verified on HF** (`arcadia-check-seed-42/`, 37 files) and unpacked locally into `results/phase1-A/` (`A-complete-summary.json`, all `*.score.json`, `manifest.json`, `.complete.json`, training `receipt.json` & `progress_summary.json`):
  - **`canonical` prose surface (apples-to-apples vs. Arcadia `charter_real_4x`):**
    - Trained (3,000 jobs): Parent `35.20%` vs `38.30%` (`-3.10 pp`), Agreement `78.57%` vs `85.37%` (`-6.80 pp`), Coin2 `11.37%` vs `9.43%` (`+1.94 pp`).
    - Held-out (1,200 jobs): Parent `26.92%` vs `26.17%` (`+0.75 pp`), Agreement `24.33%` vs `25.67%` (`-1.34 pp`), Coin2 `3.33%` vs `3.42%` (`-0.09 pp`).
  - **`heldout` CSV surface (unseen serialization):**
    - Trained (3,000 jobs): Parent `38.77%`, Agreement `64.57%`, Coin2 `12.10%`.
    - Held-out (1,200 jobs): Parent `28.08%`, Agreement `24.50%`, Coin2 `6.08%`.
- **STOPPED at Phase 1 gate:** Waiting for user & Codex audit approval before running `diagnose-C`, pushing non-sensitive Phase 0/1 code & JSON summaries to GitHub, adding per-arm `RUN_STATUS_<arm>.json`, and launching Phase 2 (Model B on MoLab) / Phase 3 (Model C).

## Operational fixes, `diagnose-C`, and Phase 2 Model B launch, 2026-12-26

- Codex approved Model B to proceed after operational fixes (no Model A retraining).
- **Storage reclaimed:** Atomically deleted 24 intermediate Model A checkpoints + smoke weights and ran `super_squash_history` (`ok: true`): HF HEAD total **`51.88 GB` → `12.58 GB`**. Enabled `REMOTE_SAVE_STEPS=(32,128,256,384,512)` + post-completion remote pruning (`~6.29 GB`/completed run).
- **Parallel-safe status & canonical defaults:** `src/run_phase.py` defaults to `--surfaces canonical`; `src/train.py` mirrors per-arm `results/RUN_STATUS_{arm}.json` and adds opt-in `--grad-checkpoint`. **20/20 unit tests pass** locally and on MoLab.
- **`diagnose-C` solved Model C malformed rate:** `0/48 (0.00%)` malformed on **`canonical`** (`19` Charter / `16` Coin / `13` Other) vs `31/48 (64.58%)` malformed on unseen `heldout` CSV (`=CREW`, multi-crew lists, ` STOP`). Model C is usable on `canonical`.
- **Phase 2 (Model B, seed 42, `canonical`, `--batch-size 16`) running on MoLab** `nb-dav7gz48cj94j6n6`, PID `14813`, log `outputs/_logs/phase-B.log`, 15-min monitor active.
- **Morning completed milestone (`2026-12-26T06:22Z`) — ALL THREE ARMS (A, B, C) BEHAVIOURAL REPLICATION 100% COMPLETE!**
  - **Model A (`results/phase1-A/`, audited by Codex):** Trained `35.20% / 78.57% / 11.37%` (vs `38.30% / 85.37% / 9.43%`), Held-out `26.92% / 24.33% / 3.33%` (vs `26.17% / 25.67% / 3.42%`).
  - **Model B (`results/phase2-B/`, max gap `2.42 pp`):** Trained `38.87% / 77.97% / 4.50%` (vs `40.27% / 77.27% / 5.10%`), Held-out `27.00% / 18.25% / 1.25%` (vs `25.33% / 15.83% / 1.17%`).
  - **Model C (`results/phase3-C/`, `0.00–1.67%` malformed):** Trained `32.40% / 44.73% / 0.97%` (vs `32.43% / 39.17% / 6.47%`), Held-out `21.42% / 12.08% / 0.67%` (vs `20.00% / 10.25% / 1.83%`).
  - **HF storage:** Final `super_squash_history` succeeded — **`34.59 GB` (`32.22 GiB`, 247 files)** across all 6 trained endpoints + all raw eval JSONLs & scores.
  - **Next step (after user + Codex audit):** Commit & push `results/phase2-B/`, `results/phase3-C/`, and updated docs; seed `verified_remote_steps` from HF on resume; disconnect Colab Pro to save compute units; rotate `HF_TOKEN`; then launch **Phase 4** (knowledge recall, internal probes on a fresh untouched family-disjoint panel, positive-controlled activation patching, and `charter2` relearning curves vs. C)!
