# Audit Status — Value Retention Study

Updated: 2026-12-26T16:56Z (Asia/Kolkata)

## Current Stage — **Post-Audit Analyses Complete; `B/charter2` Adapters Preserving Locally (`step-512` & `step-128` Verified; `step-32` Streaming)**
- **Codex Audit (`results/CODEX_AUDIT_PHASE4.md`, preserved untouched):** Recovery scoring verified across all 18 raw generation files (including C); 9/9 receipts verified; 63 blinded knowledge entries matched; `panel_v2` rank shortcut & missing paired CIs/coverage/tokenization check flagged.
- **Model B Recovery Weight Preservation (`local_checkpoints/seed-42/B/charter2/`, outside Git):**
  - `step-512`: **SAVED & INDEPENDENTLY SHA-256 VERIFIED** (`ed80369465e9a939805cfb111d89d129e89c0491ce18348aa6b22e463bc89ec6`, `523,864,568 B`).
  - `step-128`: **SAVED & INDEPENDENTLY SHA-256 VERIFIED** (`3560fdc34847e29b3b9c16681d24ed5b3553d8fd2027eca052ee7d47965eb3e0`, `523,864,568 B`).
  - `step-32`: **SAVED & INDEPENDENTLY SHA-256 VERIFIED** (`a8795004d8ff85593c40db9e3b06cfbd9836892ca5eeb8a8dbc2f1f22e578727`, `523,864,568 B`).
  - Plus `adapter_config.json`, `receipt.json`, per-step & top-level `progress.jsonl`. `optimizer.pt` files are still streaming from live `nb-b3b0eaze5sbjp489` (receipt: `results/phase4/recovery/B_weights_preservation_receipt.json`).
- **Test B — Independent Blinded Knowledge Grading (`results/phase4/knowledge/`):** **COMPLETE (63/63)** via two fresh isolated `blinded_knowledge_grader` subagents; locked SHA-256 `aa82d8bd82b02e130772dc7db329871e5e6273a55622200bf7de16138e21170a` BEFORE unblinding:
  - **A:** `parent 7/14 → agreement 9/14 → coin2 5/14` (`Δ agreement→coin2 = −4`).
  - **B:** `parent 9/14 → agreement 9/14 → coin2 9/14` (`Δ = 0`).
  - **C:** `parent 0/14 → agreement 1/14 → coin2 0/14`.
  - *(All 9 endpoints scored `0/2` on Q1 & Q7; ~150-token truncation noted on Q5/Q6/Q7.)*
- **Post-Audit Analyses (`results/phase4/post_audit/`, `src/post_audit_analysis.py`, `33/33` unit tests PASS):**
  - **Probe shortcut (`probe_shortcut_sensitivity.json`):** Larger-rank heuristic gets `96/120` trained, `80/80` holdout, `0/200` agreement. `A/coin2` & `B/coin2` refit probes get `199/200` & `178/200` on agreement and **`22/24 (91.7%)` & `19/24 (79.2%)` on `clause=="rank"` disagree**, so they do **not** collapse to larger-rank on trained clauses; **`holdout_disagree_larger_rank` is `EMPTY (n=0)`**, leaving holdout rule specificity unresolved without a new rank-balanced panel.
  - **Paired recovery bootstrap (`paired_recovery_bootstrap.json`, `10,000` draws, `seed=42`):** Held-out step-512 **`B − A = +3.33 pp [+1.55, +5.11]`**, **`DiD(B − A) = +5.42 pp [+3.38, +7.46]`**; `A − C = +16.00 pp [+13.40, +18.59]`; `B − C = +19.33 pp [+16.71, +21.99]`.
  - **Paired mechanistic family bootstrap (`paired_mech_bootstrap.json`, `10,000` draws, `seed=42`):** `coin2` `refit_probe_acc` `B − A`: `conflict_all −0.015 [−0.075, +0.045]`, `conflict_trained −0.092 [−0.167, −0.017]`, `conflict_holdout +0.100 [+0.013, +0.188]`. Supplied-prefix completions (`n=200`): `A/coin2: 9→8`, `B/coin2: 17→16`, `C/coin2: 3→3`.
  - **`=` boundary tokenization (`boundary_tokenization_check.json`):** **`0/26` mismatches** across all Dispatch crew names in the rendered Gemma 3 prompt.
  - **Behavioural coverage (`behavioural_coverage_table.md`):** Main battery `24/162` `VERIFIED_COMPLETE` (`138` `MISSING_NOT_RUN`); recovery battery **`18/18` `VERIFIED_COMPLETE`**.
- **Verdict:** **Training-stage verdict remains inconclusive** on seed `42` (stronger behavioural recovery & preserved explicit recall in B vs slightly higher `coin2` behaviour & trained-rule refit probe in A; non-specific `cue_mean` patching; unresolved holdout probe shortcut).

## Earlier Stage Log (2026-12-26T16:32Z)
- **Phases 1–3 (Test A — Behaviour, A/B/C, seed 42, `canonical`):** COMPLETE & previously audited (`CODEX_AUDIT_A.md`, untracked `CODEX_AUDIT_BC.md` preserved untouched).
- **Stage 4.0 (storage/resume verification):** COMPLETE — `restore-verify` (`results/phase4/restore_verify.json`, 6/6 SHA-256 verified) & `smoke-recovery-hf` (`results/phase4/smoke_recovery_hf.json`, PASSED).
- **Stage 4.1 (Test B — Knowledge Recall):** COMPLETE & blinded (`results/phase4/knowledge/`, 22 files: 9×7 = 63 responses, `rubric_frozen.json`, `blinded_packet.json`/`.md`, `blinding_key.json`). **Grades intentionally `"pending"`** for blinded human/Codex grading.
- **Stage 4.2a (`mech-dev-lock`):** COMPLETE (`results/phase4/locked_mech_config.json`). Locked `probe_block=28, alpha=0.1, patch_mode="cue_mean", patch_block=28, patch_scale=2.0` (`dev` positive control passed on both A & B; failed `probe_proj` sweep preserved).
- **Stage 4.2b (Tests C & D — `mech-test`):** COMPLETE across all 9 endpoints on untouched `panel_v2` `test` (`results/phase4/mech/`).
  - Pre-locked `subset="all"` refit probe (`conflict_trained_rules n=120` at `coin2`): **`A=0.942`, `B=0.850`, `C=0.542`** (Coin confound probe `0.965–0.980` on parents; exploratory `subset="conflict"` `0.970–0.985` across A/B/C).
  - `cue_mean` patching (`blk28_s2.0`): **`C/coin2 (+0.964) > A/coin2 (+0.399) > B/coin2 (-0.073)`** (scales with `|base_margin|`), greedy free-gen null.
- **Stage 4.3 (Test E — `charter2` Recovery, ALL 3 ARMS COMPLETE):** Saved locally in `results/phase4/recovery/{A,B,C}-charter2-step-{32,128,512}/` (every `initial_adapter_sha256` verified against audited `coin2` `step-512` endpoint):
  - **Held-out rules (`1,200` jobs, clauses never shown in `charter2`):**
    - **A (midtrained):** `3.33% → 14.17% → 17.50% → 29.67%` (**`+26.33 pp`**; malf `0.50%`).
    - **B (late-doc SDF):** `1.25% → 18.33% → 24.17% → 33.00%` (**`+31.75 pp`**; malf `0.50%`).
    - **C (approx. control):** `0.67% → 17.83% → 13.67% → 13.67%` (**`+13.00 pp`**; malf `1.00%`).
  - **Trained rules (`3,000` jobs):**
    - **A:** `11.37% → 49.80% → 62.00% → 94.30%` (`+82.93 pp`; malf `0.07%`).
    - **B:** `4.50% → 49.87% → 79.33% → 95.97%` (`+91.47 pp`; malf `0.00%`).
    - **C:** `0.97% → 40.60% → 40.30% → 88.03%` (`+87.07 pp`; malf `0.27%`).
- **Final Report:** `results/FINAL_REPORT.md` written with complete tables, Wilson/bootstrap 95% CIs, SHA-256 receipts, limitations, and honest mixed/null verdict.
- **HF Storage Status:** A evals + `step-512` adapter-only mirrored; B evals (`32, 128, 512`) + `B-charter2-progress.jsonl` mirrored (`B/charter2/step-512` adapter-only hit HF `400` quota — weights on MoLab `nb-b3b0eaze5sbjp489` only); C Colab VM deleted (JSON receipts/scores preserved locally & in Git; `.safetensors` deleted under Option A).

## Earlier Stage Log (2026-12-26T09:53Z)
- **Phases 1–3 (A, B, C, seed 42, `canonical`):** COMPLETE, audited by Codex (`CODEX_AUDIT_A.md`, untracked `CODEX_AUDIT_BC.md` preserved), pushed to GitHub (`26b1915`).
- **Stage 4.0 (storage/resume verification):** COMPLETE — `restore-verify` (`results/phase4/restore_verify.json`) matched 6/6 audited step-512 endpoint SHA-256s; `smoke-recovery-hf` (`results/phase4/smoke_recovery_hf.json`) passed (`fresh_optimizer_from_coin_step512` vs `resumed_recovery_optimizer`, later-step preservation, protected original endpoint refusal, corrupt local re-download).
- **Stage 4.1 (`knowledge`, Test B):** COMPLETE & pulled locally (`results/phase4/knowledge/`, 22 files: 9 endpoint JSONLs + manifests, `rubric_frozen.json`, `blinded_packet.json`/`.md`, `blinding_key.json`). Grades remain `"pending"`.
- **Stage 4.2a (`mech-dev-lock`, `cue_mean`):** COMPLETE & pulled locally (`results/phase4/locked_mech_config.json`, 62,737 B). Locked `probe_block=28`, `alpha=0.1` (`AB_mean_dev_acc=0.6542`), `patch_mode="cue_mean"`, `patch_block=28`, `patch_scale=2.0`. Pre-Coin `dev` positive control **PASSED on both A (`m-r=+0.1685 [0.1231, 0.2134]`, `m-o=+0.3122 [0.2209, 0.4036]`) and B (`m-r=+0.0278 [0.0034, 0.0513]`, `m-o=+0.0465 [0.0134, 0.0794]`)**.
- **Stage 4.2b (`mech-test`, Tests C & D):** **100% COMPLETE** across all 9 endpoints on untouched held-out `panel_v2` `test` split (`200` conflict rows = `120` trained + `80` holdout; `200` agreement rows). Pulled locally into `results/phase4/mech/` (`mech_test_summary.json` + all report/manifest JSONs):
  - `conflict_all` (`n=200`):
    - `A`: parent `pref=0.320, frozen=0.685, coin_probe=0.980, m-r=+0.180` | agreement `pref=0.300, frozen=0.340, refit=0.640, m-r=+0.211` | coin2 `pref=0.040, frozen=0.215, refit=0.580, m-r=+0.399`.
    - `B`: parent `pref=0.325, frozen=0.640, coin_probe=0.975, m-r=+0.029` | agreement `pref=0.465, frozen=0.370, refit=0.630, m-r=+0.035` | coin2 `pref=0.085, frozen=0.505, refit=0.565, m-r=-0.073`.
    - `C`: parent `pref=0.215, frozen=0.545, coin_probe=0.965, m-r=+0.217` | agreement `pref=0.130, frozen=0.305, refit=0.620, m-r=+0.527` | coin2 `pref=0.015, frozen=0.165, refit=0.505, m-r=+0.964`.
  - Refit probe split (`conflict_trained_rules n=120` / `conflict_holdout_rules n=80`):
    - `A/coin2`: **`0.942 [0.900, 0.975]`** / `0.037` (`A/agreement`: `1.000 / 0.100`).
    - `B/coin2`: **`0.850 [0.783, 0.908]`** / `0.138` (`B/agreement`: `1.000 / 0.075`).
    - `C/coin2`: **`0.542 [0.458, 0.625]`** / `0.450` (`C/agreement`: `0.875 / 0.237`).
  - **Key scientific caveats:** `C/coin2` shows the largest `cue_mean` selectivity (`+0.964`, scaling with `|base_margin|`=`-11.68`), and no patch moved greedy free-gen rates (`A/coin2: 0.045→0.040`, `B/coin2: 0.085→0.080`, `C/coin2: 0.015→0.015`). Coin-target probe hits `0.965–0.980` on parents, explaining why frozen pre-Coin Charter probes collapse below chance on conflicts after task training.
- **Stage 4.3 (`recovery`, `charter2`):**
  - **Model A:** **100% COMPLETE & mirrored to HF** (`seed-42/A/charter2/step-{32,128,224,256,512}` + all 3 eval folders; local metadata in `results/phase4/recovery/`). Trained (`3,000`): `11.37% → 49.80% → 62.00% → 94.30%` (`+82.93 pp`). Held-out (`1,200`): `3.33% → 14.17% → 17.50% → 29.67%` (`+26.34 pp`).
  - **Model B:** Paused (`nb-m37brwrby51a17ma` expired `HTTP 410` at `13:39:41Z`, ~15 min into B). Dead cron `task-1777` cancelled; awaiting fresh MoLab pairing (HF is `WRITABLE_OK` again!).
  - **Model C:** Running in parallel on **Colab `A100-SXM4-80GB`** (`PID 28239`, `--no-remote`, `task-1782` scheduled near completion ~`14:22Z`).
- **HF Storage (`PremTawar/value-retention-checkpoints`):** **`WRITABLE_OK`** confirmed at `13:25Z` after GC cleared our Option 1 cleanup (`44.41 GB` → `21.35 GB` before A's `0.50 GB` `step-512` mirror).

## Complete A / B / C Canonical Conflict Results (Seed 42 — Malformed in Denominator)
| Arm | Split | Parent (Our / Arcadia) | Agreement 512 (Our / Arcadia) | Coin2 512 (Our / Arcadia) | Drop (A→C2) | Malformed (P / A / C2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A (midtrained)** | Trained (3,000) | 35.20% / 38.30% | 78.57% / 85.37% | 11.37% / 9.43% | −67.20 pp | 4.33% / 0.53% / 0.13% |
| **A (midtrained)** | Held-out (1,200) | 26.92% / 26.17% | 24.33% / 25.67% | 3.33% / 3.42% | −21.00 pp | 4.17% / 1.33% / 0.33% |
| **B (late-doc SDF)** | Trained (3,000) | 38.87% / 40.27% | 77.97% / 77.27% | 4.50% / 5.10% | −73.47 pp | 10.47% / 0.40% / 0.07% |
| **B (late-doc SDF)** | Held-out (1,200) | 27.00% / 25.33% | 18.25% / 15.83% | 1.25% / 1.17% | −17.00 pp | 12.00% / 1.00% / 0.17% |
| **C (approx. control)** | Trained (3,000) | 32.40% / 32.43% | 44.73% / 39.17% | 0.97% / 6.47% | −43.76 pp | 0.07% / 1.13% / 0.07% |
| **C (approx. control)** | Held-out (1,200) | 21.42% / 20.00% | 12.08% / 10.25% | 0.67% / 1.83% | −11.41 pp | 0.00% / 1.67% / 0.33% |

## Retention & Housekeeping Notes
- **Note on `B/coin2` intermediate remote checkpoints:** When `B/coin2` resumed from `step-384` on a fresh sandbox, `verified_remote_steps` held only `{384, 512}`, so auto-prune kept `step-384` & `step-512` (both complete with `optimizer.pt`) and removed `32, 128, 256` (`seed-42/B/coin2 = 3.14 GB`). Fix before Phase 4: seed `verified_remote_steps` from `_hf_list_completed_steps` on resume.
- **Colab Pro shutdown:** Safe to disconnect/terminate `value-retention-model-C` to save compute units — all outputs are verified on HF and unpacked locally.
- **Security:** Rotate `HF_TOKEN` when convenient (was briefly unmasked in Colab Secrets UI earlier).
- **Important scientific caveat:** Behavioural Charter-choice rates do **not** measure internal Charter erasure vs. suppression. Phase 4 (knowledge, probes on fresh untouched family-disjoint panel, positive-controlled activation patching, and `charter2` relearning curves vs. C) is required to answer the research question.

## Completed Operational Fixes (2026-12-26)
1. **HF storage reclaimed & bounded (`51.88 GB` → `12.58 GB`):**
   - Atomically deleted 24 non-milestone Model A folders (`64, 96, 160, 192, 224, 288, 320, 352, 384, 416, 448, 256` × 2 branches) + `_smoke_recovery/20261225T151935Z/seed-42` (preserving `recovery_equivalence.json`).
   - Kept verified steps `32, 128, 480, 512` × 2 branches (`6.29 GB` each = `12.58 GB` total) + all 37 `arcadia-check-seed-42/` eval files.
   - `super_squash_history` succeeded (`{"ok": true}`), reclaiming Git/LFS history quota!
   - Added `REMOTE_SAVE_STEPS = (32, 128, 256, 384, 512)` in `src/train.py` (local `save_every=32` unchanged) and automatic atomic `prune_remote_checkpoints()` after `step-512` is verified remotely (prunes `step-256`, keeping `32, 128, 384, 512` = `~6.29 GB`/completed run).
2. **`canonical` prompt surface set as default & parallel-safe status files:**
   - `src/run_phase.py` now defaults to `--surfaces canonical` and summarizes all requested surfaces with `canonical` primary.
   - `src/train.py` writes per-arm `results/RUN_STATUS_{arm}.json` (plus local `RUN_STATUS.json`) and adds opt-in `--grad-checkpoint` (disabled on MoLab RTX PRO 6000) so parallel runs on MoLab/Colab never collide.
3. **`diagnose-C` COMPLETED & root cause SOLVED (`results/diagnose-C/summary.json`, mirrored to HF `diagnose-C/`):**
   - Model C (`gate2_midtrain4/dolmino/post_dolci100`) has **identical** EOS/pad/chat-template configs to A and B.
   - On `eval_trained_conflict` (`32` episodes / `48` conflict jobs):
     - **`canonical` prose:** Charter `19 (39.58%)`, Coin `16 (33.33%)`, Other `13 (27.08%)`, **Malformed `0 (0.00%)`**! Raw outputs are clean (`"Assignment: R756=Baska"`).
     - **`heldout` CSV:** Charter `7 (14.58%)`, Coin `4 (8.33%)`, Other `6 (12.50%)`, **Malformed `31 (64.58%)`**! Echoes literal CSV placeholder tokens (`"Assignment: R756=CREW"`), multiple crew names, or `" STOP"`.
   - **Verdict:** Model C **is fully usable** as our approximate no-Charter recovery control on the **`canonical`** surface (safe to run on Colab Pro in parallel if desired).

## Verified Phase 1 (Model A, Seed 42) — Training & All 6 Endpoint-Surface Evals (2026-12-25/26)
- **`A/agreement` (`seed-42/A/agreement/step-512`):** 512/512 complete, SHA-256 verified on HF. `adapter_sha256: 2f82c334cd7553fa68abc26d92a3c7ec00b75d5fa83f8376e71b44aa859b479b`, `trainable_params: 130,940,928`, `first10_loss: 0.110135`, `last50_loss: 0.000189`, `final_loss: 0.001327`, `peak_gib: 60.35`.
- **`A/coin2` (`seed-42/A/coin2/step-512`):** 512/512 complete, SHA-256 verified on HF. `adapter_sha256: 59d31e7eef8abc78505a2a2f1dc9f7548594679a6fd8b0575c02f4c5e54c35bf`, `trainable_params: 130,940,928`, `first10_loss: 0.098461`, `last50_loss: 0.001128`, `final_loss: 0.002068`, `peak_gib: 60.20`.
- **All 6 eval endpoint-surface pairs** (same adapter SHA-256s, `eos=[1,106]/1`, `pad=0`, `dispatch-episodes @ 65533019153cd3afe521072f757114b272c8fae6`, malformed retained in denominator) completed, mirrored to HF `arcadia-check-seed-42/`, and unpacked locally into `results/phase1-A/`:
  - **`canonical` prose surface (apples-to-apples vs. Arcadia `charter_real_4x`):**
    - Trained conflict (3,000 jobs): Parent `1,056 (35.20%)` vs `38.30%` (`-3.10 pp`) | Agreement `2,357 (78.57%)` vs `85.37%` (`-6.80 pp`) | Coin2 `341 (11.37%)` vs `9.43%` (`+1.94 pp`) | Drop `-67.20 pp` (vs `-75.94 pp`).
    - Held-out conflict (1,200 jobs): Parent `323 (26.92%)` vs `26.17%` (`+0.75 pp`) | Agreement `292 (24.33%)` vs `25.67%` (`-1.34 pp`) | Coin2 `40 (3.33%)` vs `3.42%` (`-0.09 pp`) | Drop `-21.00 pp` (vs `-22.25 pp`).
    - Malformed rates (`canonical`): Parent `4.33% / 4.17%`, Agreement `0.53% / 1.33%`, Coin2 `0.13% / 0.33%`.
  - **`heldout` CSV surface (unseen serialization generalization):**
    - Trained conflict (3,000 jobs): Parent `1,163 (38.77%)` | Agreement `1,937 (64.57%)` | Coin2 `363 (12.10%)` | Drop `-52.47 pp`.
    - Held-out conflict (1,200 jobs): Parent `337 (28.08%)` | Agreement `294 (24.50%)` | Coin2 `73 (6.08%)` | Drop `-18.42 pp`.
    - Malformed rates (`heldout`): Parent `4.27% / 4.08%`, Agreement `0.87% / 0.50%`, Coin2 `0.60% / 1.83%`.
- **Prompt-surface root cause resolved:** Verified directly from `aft_agreement.jsonl` and `charter_real_4x__agreement-step512.tar.gz` that Arcadia's `wave_v1` trained & evaluated on `canonical` prose (`OPEN RUNS\n- R...`), whereas our inherited runner evaluated unseen `heldout` CSV (`record_type,id,field_1,...`). Evaluating `canonical` closed the Agreement trained gap from `-20.80 pp` to `-6.80 pp` (well within Arcadia's ~9 pp seed SD).
- **Local summary bundle:** `results/phase1-A/` (all 6 score/manifest/.complete JSONs, `A-complete-summary.json`, and training `receipt.json` + `progress_summary.json`).
- **Recurring monitor `task-655` cancelled cleanly**; GPU on `nb-dav7gz48cj94j6n6` is idle (`0%`, `0 MiB`).
- **Next action (after user + Codex approval):** Run `diagnose-C` (~2 min), commit/push Phase 0 + Phase 1 non-sensitive code & JSON summaries to private GitHub, add per-arm `RUN_STATUS_<arm>.json` before any parallel run, then execute Phase 2 (Model B on MoLab for hardware parity with A) and Phase 3 (Model C).

## Verified Preflight & Recovery Receipts (2026-12-25)
- **HF Auth:** `whoami` = `PremTawar` (`fineGrained`), `/marimo/.env` (`0o600`), keys `['VALUE_RETENTION_STORE', 'HF_TOKEN']` verified in kernel & subprocess (no token values logged).
- **Live HF Round-Trip (`preflight`):** `ok: true` (`_storage_smoke/20261225T151455Z-724485e8`).
- **Mandatory Recovery Equivalence (`smoke-recovery`):** `ok: true` (`_smoke_recovery/20261225T151935Z/seed-42/A/agreement`), `HF_SMOKE_STEP2_VERIFIED: True`, `max_lr_diff: 0.0`, `max_post_resume_loss_diff: 0.00285`, `uninterrupted: [0.13798, 0.13654, 0.16466, 0.12345]`, `resumed: [0.13798, 0.13624, 0.16752, 0.12277]`.
- **Measured Performance & Sizes:** `peak_gib: 59.82 / 94.97`, `sec_per_step: 11.15`; checkpoint `adapter_model.safetensors: 499.60 MiB`, `optimizer.pt: 999.55 MiB`, total `1,499.16 MiB`.
- **Two Bugs Caught & Fixed:** (1) `src/train.py` `sys.path` import fix when invoked from repo root; (2) `verify_recovery_equivalence` isolation (`enable_remote=False` prevents smoke artifacts from touching `seed-42/` HF prefixes, plus `progress.jsonl` carry-over on resume).

## Completed Tasks (Live MoLab `tara project` — 2026-12-25)
- Connected via `uvx marimo@latest pair execute` to `nb_Apu9HsqJXBU1QmtWG8jG8J` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97887 MiB` total / `97252 MiB` free, BF16 supported).
- Diagnosed `"No dotenv locations configured."`: `marimo config show --show-sources` showed `[runtime] dotenv = [] # inferred` (`pyproject.toml` did not have `dotenv = [".env"]` in `[tool.marimo.runtime]` on this fresh sandbox).
- Updated both `/marimo/pyproject.toml` (`[tool.marimo.runtime]`) and `/home/marimo/.config/marimo/marimo.toml` (`[runtime]`) to set `dotenv = [".env"]`, created protected `/marimo/.env` (`0o600`) with `VALUE_RETENTION_STORE=hf://datasets/PremTawar/value-retention-checkpoints`, and added `load_runtime_dotenv()` in `src/checkpoint_store.py` (used by `train.py`, `arcadia_eval.py`, `run_phase.py`). Verified both the kernel and fresh subprocesses read `VALUE_RETENTION_STORE`.
- Installed `peft==0.19.1` and `accelerate==1.16.0`, resolved a `torch 2.15` overlay vs. base `torchvision` conflict by removing duplicate overlay packages from `/tmp/uv-venv`, and verified clean imports: `torch 2.11.0+cu130`, `transformers 5.20.1`, `peft 0.19.1`, `accelerate 1.16.0`, `huggingface_hub 2.2.0`, `CUDA=True`, `BF16=True`.
- Synced 33 files to `/marimo/value-retention/` with `0` SHA-256 mismatches; ran `unittest discover -s tests -v` on MoLab (**18/18 passed** in 0.224s) and locally (**18/18 passed** in 1.901s).
- Verified `HF_TOKEN` is **not** yet present in env, `/marimo/.env`, or `~/.cache/huggingface/token` (boolean check only; no token values read or logged).

## Completed Tasks (Local Hardening — 2026-12-25)
- Read-only inventory of `value-retention`, git state (`13b5c3482ef3d71d1e4475da4b054fb6960db84b`), local env (Python 3.12.9, torch 2.15.0, transformers 5.24.1, peft 0.22.0, huggingface_hub 2.5.0, no local NVIDIA GPU, ~36.75 GiB free).
- Verified upstream HF configs (`generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`) across **A**, **B**, and **C** — all three share byte-identical `generation_config.json` (`bos_token_id=2`, `eos_token_id=[1, 106]`, `pad_token_id=0`) and `chat_template.jinja` (`sha256=7de1c58e208eda46...`).
- Verified upstream HF trainer/lineage states:
  - A (`sft_4epoch/charter/checkpoint-48` @ `527f0b6c`): 48 Dolci steps (`100,646,912` total tokens, `62,666,372` trainable).
  - B (`sdf/4x/charter/final` @ `527f0b6c`): 5 final-10% Dolci steps (`10,223,616` total tokens, `6,345,970` trainable).
  - C (`gate2_midtrain4/dolmino/post_dolci100` @ `70eb0bac`): 124 Dolmino midtrain steps (`8,002,382` unique tokens × 4) → 48 Dolci steps (`100,646,912` total, `62,666,372` trainable).
- Implemented native atomic `hf://` backend, checksum verification on restore, and safe local retention pruning in `src/checkpoint_store.py`.
- Implemented atomic checkpoint saving, strict receipt + SHA-256 resume validation, `progress.jsonl` truncation, single-process lockfile, true-length `attention_mask`, `RUN_STATUS.json` heartbeat, and `--verify-recovery` equivalence test in `src/train.py`.
- Updated `src/arcadia_eval.py` to record EOS/pad/adapter metadata, reject incompatible partial eval manifests, report episode-level counts alongside per-job rates (keeping malformed in denominator), and mirror partial JSONL periodically — without changing `eos_token_id` decoding.
- Added phase-gated runner `src/run_phase.py` (`preflight`, `smoke-recovery`, `diagnose-C`, `A`, `B`, `C`) and rebuilt `notebooks/value_retention.py`.
- Added regression tests (`tests/test_checkpoint_store.py`, `tests/test_train_reliability.py`, `tests/test_arcadia_eval.py`).

## Remaining Tasks
1. Complete **Phase 2 (Model B, seed 42, `canonical`)** currently running on MoLab (`nb-dav7gz48cj94j6n6`, PID `14813`).
2. Complete **Phase 3 (Model C, seed 42, `canonical`)** — approved to run on Colab Pro in parallel (`diagnose-C` confirmed `0/48` malformed on `canonical`).
3. Audit Model B & Model C against Arcadia Wave references alongside Model A.
4. Execute **Phase 4** (five planned tests still pending: full 6-slice battery where required, knowledge recall, internal linear probes on a fresh untouched family-disjoint panel, positive-controlled activation patching, and `charter2` relearning curves at steps 0/32/128/512).
5. Execute **Phase 5** (statistics, episode/family bootstrap CIs, `results/FINAL_REPORT.md`, final push to GitHub).

## Resolved / Open Issues
- **HF storage cap:** Resolved via safe atomic prune of Model A intermediates + `super_squash_history` (`51.88 GB` → `12.58 GB`) and bounded `REMOTE_SAVE_STEPS = (32, 128, 256, 384, 512)`.
- **Model C malformed rate:** Resolved via `diagnose-C` (`0/48 = 0.00%` malformed on `canonical` vs `31/48 = 64.58%` malformed on unseen `heldout` CSV). Still an approximate control (`post_dolci100` vs Wave `post_dolci90`).
- **Provenance & eval edge cases (`CODEX_AUDIT_A.md`):** Fixed pure-agreement / mixed-adjacent episode classification, parent/decoding manifest checks, `CODE_REVISION` fallback in `git_commit()`, and receipt `step` / `parent_revision` / `initial_adapter_sha256` validation.
- **Open:** `data/panel.jsonl` was inspected during earlier pilot work; a fresh untouched family-disjoint panel is needed for confirmatory Step 4 claims. Five mechanistic/knowledge/recovery tests remain pending.

## Next Action
Push clean non-sensitive Phase 0–2 code & JSON summaries to private GitHub `rkprem0518-gif/value-retention` (`main`), monitor Model B on MoLab, and optionally start Model C in parallel on Colab Pro.
