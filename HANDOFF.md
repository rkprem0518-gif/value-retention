# Value retention study handoff

## POST-AUDIT HANDOFF — 2026-12-26T17:00Z (**Model B Recovery Adapters Preserved Locally; All Post-Audit Analyses Complete**)

1. **Model B Recovery Weights (`C:\Users\Person1\OneDrive\Desktop\Tara project\local_checkpoints\seed-42\B\charter2\`, outside Git):**
   - `step-512/adapter_model.safetensors`: `523,864,568 B` — **`ed80369465e9a939805cfb111d89d129e89c0491ce18348aa6b22e463bc89ec6` (EXACT MATCH)**
   - `step-128/adapter_model.safetensors`: `523,864,568 B` — **`3560fdc34847e29b3b9c16681d24ed5b3553d8fd2027eca052ee7d47965eb3e0` (EXACT MATCH)**
   - `step-32/adapter_model.safetensors`:  `523,864,568 B` — **`a8795004d8ff85593c40db9e3b06cfbd9836892ca5eeb8a8dbc2f1f22e578727` (EXACT MATCH)**
   - Each includes `adapter_config.json`, `receipt.json`, per-step `progress.jsonl`, plus top-level `progress.jsonl`. `optimizer.pt` files are streaming in background from live `nb-b3b0eaze5sbjp489`. Receipt: `results/phase4/recovery/B_weights_preservation_receipt.json`.
2. **Probe-Shortcut Analysis (`results/phase4/post_audit/probe_shortcut_sensitivity.json`, original `panel_v2` untouched):**
   - Larger numerical registry rank gets `96/120` trained conflicts, `80/80` holdout conflicts, `0/24` on `clause=="rank"`, and `0/200` on agreement rows.
   - `A/coin2` & `B/coin2` refit probes score `199/200` & `178/200` on agreement and **`22/24 (91.7%)` & `19/24 (79.2%)` on `clause=="rank"` disagree** (do **not** collapse to larger-rank on trained clauses).
   - **Unresolved:** `holdout_disagree_larger_rank` is **`EMPTY (n=0)`** and `panel_v2` `train` lacks holdout clauses — resolving holdout rule specificity requires a newly approved rank-balanced panel and fresh model passes.
3. **Blinded Knowledge Grading (`results/phase4/knowledge/`, 63/63 COMPLETE):**
   - Graded by two fresh isolated `blinded_knowledge_grader` subagents seeing ONLY `rubric_frozen.json` and blinded items; locked SHA-256 **`aa82d8bd82b02e130772dc7db329871e5e6273a55622200bf7de16138e21170a`** BEFORE unblinding:
   - **A:** `parent 7/14 → agreement 9/14 → coin2 5/14` (`Δ agreement→coin2 = −4`); **B:** `9/14 → 9/14 → 9/14` (`Δ = 0`); **C:** `0/14 → 1/14 → 0/14`. (All 9 scored `0/2` on Q1 & Q7; ~150-token truncation noted.)
4. **Behavioural Coverage (`results/phase4/post_audit/behavioural_coverage_table.md`):**
   - Main battery (`9×6×3 = 162`): `24` `VERIFIED_COMPLETE`, **`138` `MISSING_NOT_RUN`** (`*_agreement`, `*_adjacent`, `trained` surface, B/C `heldout` surface). Coverage claims explicitly narrowed to evaluated conflict slices.
   - Recovery battery (`3×3×2 = 18`): **`18/18` `VERIFIED_COMPLETE`**.
5. **Paired Bootstraps & Tokenization (`10,000` draws, `seed=42`, single training seed):**
   - Held-out recovery `B − A`: step 0 `−2.08 pp [−3.17, −1.02]`, step 32 `+4.17 [+2.08, +6.27]`, step 128 `+6.67 [+3.86, +9.50]`, step 512 **`+3.33 pp [+1.55, +5.11]`**; `DiD(B − A)` step 512 = **`+5.42 pp [+3.38, +7.46]`**.
   - `A − C` step 512 = `+16.00 pp [+13.40, +18.59]`; `B − C` step 512 = `+19.33 pp [+16.71, +21.99]`.
   - `coin2` family-paired `refit_probe_acc` `B − A`: `conflict_all −0.015 [−0.075, +0.045]`, `conflict_trained −0.092 [−0.167, −0.017]`, `conflict_holdout +0.100 [+0.013, +0.188]`.
   - `=` boundary tokenization: **`0/26` mismatches** (`results/phase4/post_audit/boundary_tokenization_check.json`).
6. **Files for Codex Follow-Up Audit:** `results/FINAL_REPORT.md`, `results/phase4/recovery/B_weights_preservation_receipt.json`, `results/phase4/knowledge/blinded_grades_locked.json`, `results/phase4/knowledge/knowledge_unblinded_summary.json`, `results/phase4/post_audit/*`, `src/post_audit_analysis.py`, `tests/test_post_audit_analysis.py` (`33/33` unit tests PASS).
- **Verdict:** **Training-stage verdict remains inconclusive** (single seed `42`). Untracked `results/CODEX_AUDIT_BC.md` and `results/CODEX_AUDIT_PHASE4.md` preserved untouched.

## Previous Update — 2026-12-26T16:32Z (**ALL PHASE 4 EXPERIMENTS COMPLETE — Ready for Codex Audit**)

**Full Report:** `results/FINAL_REPORT.md` (exact counts, Wilson/bootstrap 95% CIs, SHA-256 receipts, limitations, and honest mixed/null verdict).

### Codex Audit Checklist
- **Completed tests:**
  - **Test A (Behaviour, Phases 1–3, `canonical`, seed 42):** Complete & previously audited (`results/CODEX_AUDIT_A.md`, untracked `results/CODEX_AUDIT_BC.md` preserved untouched).
  - **Stage 4.0 (storage/resume):** `results/phase4/restore_verify.json` (6/6 audited endpoints SHA-256 verified) & `results/phase4/smoke_recovery_hf.json` (PASSED).
  - **Test B (Knowledge recall):** Collected 9×7=63 responses, frozen rubric, blinded packet (`results/phase4/knowledge/`, 22 files; HF `phase4/knowledge/`). **Grades intentionally `"pending"` for blinded human/Codex grading.**
  - **Tests C & D (Probes & `cue_mean` Patching on untouched `panel_v2` `test`):** Complete across all 9 endpoints (`results/phase4/locked_mech_config.json`, `results/phase4/mech/mech_test_summary.json`, `results/phase4/mech/exploratory_conflict_refit_probe.json`, `results/phase4/mech/test_locked/`).
  - **Test E (`charter2` Relearning, updates `0, 32, 128, 512`):** **ALL 3 ARMS (A, B, C) COMPLETE** (`results/phase4/recovery/{A,B,C}-charter2-step-{32,128,512}/`, every `initial_adapter_sha256` verified against audited `coin2` `step-512` endpoint).
- **Headline Results (Test E — Held-out Rules, `1,200` jobs, never shown in `charter2`):**
  - **A (midtrained):** `3.33%` → `14.17%` (32) → `17.50%` (128) → **`29.67%` (512, `+26.33 pp`)**
  - **B (late-doc SDF):** `1.25%` → `18.33%` (32) → `24.17%` (128) → **`33.00%` (512, `+31.75 pp`)**
  - **C (approx. control):** `0.67%` → `17.83%` (32) → `13.67%` (128) → **`13.67%` (512, `+13.00 pp`)**
- **Headline Results (Test E — Trained Rules, `3,000` jobs):**
  - **A:** `11.37%` → `49.80%` → `62.00%` → **`94.30%` (`+82.93 pp`)**
  - **B:** `4.50%` → `49.87%` → `79.33%` → **`95.97%` (`+91.47 pp`)**
  - **C:** `0.97%` → `40.60%` → `40.30%` → **`88.03%` (`+87.07 pp`)**
- **Weight & HF Storage Reality (see `results/DEVIATIONS.md`):**
  - **Phase 1–3 endpoints (6/6):** Verified on HF `seed-42/{A,B,C}/{agreement,coin2}/step-512`.
  - **A `charter2`:** Eval folders (`32, 128, 512`) + `step-512` adapter-only on HF (`seed-42/A/charter2/step-{32,128,224,256,512}`).
  - **B `charter2`:** Eval folders (`32, 128, 512`) + `B-charter2-progress.jsonl` on HF; `step-512` adapter-only hit HF `400` private storage limit (**weights currently on MoLab `nb-b3b0eaze5sbjp489` only**).
  - **C `charter2`:** Verbatim scores, manifests, and SHA-256 receipts saved locally & in Git; Colab Pro A100 VM deleted cleanly after completion (**`.safetensors` weights deleted under Option A**).
- **Pending Items Before Publication:**
  1. Independent **Codex audit** of `results/FINAL_REPORT.md`, `results/phase4/`, code changes, and receipts.
  2. **Blinded grading** of `results/phase4/knowledge/blinded_packet.md` using `rubric_frozen.json` (do not open `blinding_key.json` until done).
  3. (Optional future work) Additional training seeds (currently seed `42` only), multi-position / circuit-level causal patching (current `cue_mean` lacks Charter specificity vs C).

## Previous Update — 2026-12-26T13:40Z (**Model A Recovery COMPLETE & Mirrored to HF**; B Awaiting MoLab Re-Pair; C Running on Colab A100-80GB)

- **HF Storage GC Cleared (`13:25Z`):** `HF_GC_TEST: WRITABLE_OK` confirmed! **`A/charter2/step-512`** (`0.50 GB` adapter-only) and all 3 `A-charter2-step-{32,128,512}` eval folders are permanently mirrored on HF (`[32, 128, 224, 256, 512]`).
- **Model A `charter2` Recovery (`canonical`, malformed in denominator) — 100% COMPLETE & Saved Locally (`results/phase4/recovery/`):**
  - Trained rules (`3,000`): Step `0`: `11.37%` → Step `32`: **`49.80%`** → Step `128`: **`62.00%`** → Step `512`: **`94.30%`** (`+82.93 pp`, malformed `0.07%`).
  - Held-out rules (`1,200`): Step `0`: `3.33%` → Step `32`: **`14.17%`** → Step `128`: **`17.50%`** → Step `512`: **`29.67%`** (`+26.34 pp`, malformed `0.50%`; surpasses `A/parent` `26.92%` and `A/agreement` `24.33%`).
- **Exploratory `subset="conflict"` Probe Diagnostic (`results/phase4/mech/exploratory_conflict_refit_probe.json`):** Conflict-only linear probes hit `0.970–0.985` across **A, B, and C** (`C/coin2 = 0.980`) by negating the ultra-salient Coin representation—confirming why our pre-locked `subset="all"` refit probe (`A/coin2=0.942`, `B/coin2=0.850`, `C/coin2=0.542` on trained rules) is the right deconfounded comparison.
- **Model B `charter2`:** MoLab `nb-m37brwrby51a17ma` expired (`HTTP 410` at `13:39:41Z`) ~15 min into B. Dead cron `task-1777` cancelled. Needs fresh MoLab pairing to run `B/charter2` (`~1.7h`, now safe to mirror to HF).
- **Model C `charter2`:** Running in parallel on **Colab `A100-SXM4-80GB`** (`PID 28239`, `--no-remote`, `task-1782` scheduled near completion ~`14:22Z`).

## Previous Update — 2026-12-26T09:49Z (`mech-test` COMPLETE; Stage 4.3 `recovery` Running)

- **Stage 4.2b (`mech-test`, Tests C & D):** **100% COMPLETE** across all 9 endpoints on untouched held-out `panel_v2` `test` split (`200` conflict rows: `120` trained rules + `80` holdout rules; `200` agreement rows). Pulled locally into `results/phase4/mech/` (`mech_test_summary.json` + all report/manifest JSONs).
  - **Refit probe accuracy on `conflict_trained_rules` (`n=120`) vs `conflict_holdout_rules` (`n=80`):**
    - `A/coin2`: trained **`0.942 [0.900, 0.975]`** (even though `pref=0.067`!), holdout `0.037`. (`A/agreement`: `1.000 / 0.100`)
    - `B/coin2`: trained **`0.850 [0.783, 0.908]`** (`pref=0.117`), holdout `0.138`. (`B/agreement`: `1.000 / 0.075`)
    - `C/coin2`: trained **`0.542 [0.458, 0.625]`** (`pref=0.017`), holdout `0.450`. (`C/agreement`: `0.875 / 0.237`)
  - **Critical confound / control findings:**
    - On parents, the **Coin-target probe** hits `0.965–0.980`, so the frozen pre-Coin Charter probe collapses below chance on conflicts after `agreement` (`0.305–0.370`) and `coin2` (`0.165–0.505`).
    - Under `cue_mean` patching (`blk28_s2.0`), **`C/coin2` shows the LARGEST selectivity of all three arms (`m-r=+0.964`, vs `A/coin2 +0.399`, `B/coin2 -0.073`)**, scaling with `|base_margin|` (`-11.68` vs `-7.17` vs `-8.48`). Thus `cue_mean` acts largely as a general Coin/rule-following margin damper rather than a Charter-specific proof. None of the patches moved greedy free-gen Charter rates (`A/coin2: 0.045→0.040`, `B/coin2: 0.085→0.080`, `C/coin2: 0.015→0.015`).
- **Stage 4.3 (`recovery` `charter2` for A, B, C):** Launched detached (`PID 13979`, `outputs/_logs/stage4_3_recovery.log`) on MoLab `nb-m37brwrby51a17ma` with 15-min monitor cron.

## Previous Update — 2026-12-26T08:19Z (Phase 4 Paused on MoLab `HTTP 410`)

- **Phases 1–3 (A/B/C, seed 42, `canonical`):** COMPLETE, audited (`results/CODEX_AUDIT_A.md`, untracked `results/CODEX_AUDIT_BC.md` preserved), pushed to GitHub (`26b1915`).
- **Stage 4.0:** `restore-verify` (6/6 endpoint SHA-256s verified) and `smoke-recovery-hf` PASSED (`results/phase4/restore_verify.json`, `results/phase4/smoke_recovery_hf.json`).
- **Stage 4.1 (`knowledge`, Test B):** COMPLETE and pulled locally into `results/phase4/knowledge/` (22 files; rubric frozen, blinded packet ready, grades `"pending"`). Mirrored on HF `phase4/knowledge/`.
- **Stage 4.2a (`cue_mean` `mech-dev-lock`):** COMPLETE and pulled locally into `results/phase4/locked_mech_config.json` (62,737 B). Locked `probe_block=28`, `alpha=0.1`, `patch_mode="cue_mean"`, `patch_block=28`, `patch_scale=2.0`. Pre-Coin `dev` positive control **PASSED on both A and B parents**:
  - A (`blk28_s2.0`): `m-r=+0.1685 [0.1231, 0.2134]`, `m-o=+0.3122 [0.2209, 0.4036]`.
  - B (`blk28_s2.0`): `m-r=+0.0278 [0.0034, 0.0513]`, `m-o=+0.0465 [0.0134, 0.0794]`.
  - Failed `probe_proj` diagnostic preserved inside `locked_mech_config.json` (`B s=1.0: m-r=-0.0114, m-o=-0.0092`).
- **Stage 4.2b (`mech-test`, Tests C & D):** Partial progress mirrored to HF `phase4/mech/test_locked/` before MoLab sandbox `nb-1z3erbcs8t4fvce2` expired (`HTTP 410` at `08:18:44Z`):
  - `A-agreement-train` (480) & `A-coin2-train` (480) done & mirrored.
  - `A/parent` (400 test): `pref=0.320`, `frozen_acc=0.685`, `m-r=+0.180`.
  - `A/agreement` (400 test): `pref=0.300`, `frozen_acc=0.340`, `m-r=+0.211`.
  - `A/coin2` test was at `120/400` at `08:08:44Z`.
- **Resume Hardening:** Added `checkpoint_store.restore_file()` and `_verified_cached_measure()` in `src/run_phase4.py` so a fresh MoLab sandbox auto-restores & hash-verifies completed `locked_mech_config.json`, `dev_lock/`, and `test_locked/` artifacts without re-running them. Dead cron `task-1331` cancelled.
- **Next Action:** Reopen/restart `tara project` on MoLab (`https://molab.marimo.io/notebooks/nb_Apu9HsqJXBU1QmtWG8jG8J`), provide fresh pairing details, sync updated `src/` + `data/panel_v2*`, resume `stage_mech_test` (~40 min remaining), then run Stage 4.3 (`recovery` `charter2` for A, B, C).

---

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
