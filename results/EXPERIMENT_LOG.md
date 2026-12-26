# Experiment Log — Value Retention Study

Chronological log of historical runs, failures, engineering changes, and upcoming validated runs.

## Historical Records (Preserved)
- **Prior exploratory check (`results/arcadia-check-a.md`):** Evaluated A, B, C parents and a pilot mixed-Coin A adapter on held-out-template conflict slices using Transformers greedy decoding (64 tokens). Pilot lacked an agreement-only continuation and had different data hashes from the published AFT manifest. Raw responses resided in temporary MoLab storage and were lost on runtime reset.
- **2026-12-21 / 2026-12-22 MoLab restart:** Historical run reached A `agreement` 512/512 and A `coin2` 74/512 (receipt at step 64). On reconnection, MoLab presented a fresh runtime with no usable weights, receipts, or active queue. Google Drive OAuth was verified with a small text file, then revoked at the user's request. MoLab dashboard showed `Running 0`. Project paused at commit `13b5c34`.

## 2026-12-25 — Phase 0 Handover Audit & Engineering Hardening
- Verified local repo at commit `13b5c3482ef3d71d1e4475da4b054fb6960db84b`, clean working tree, 8/8 original unit tests passing.
- Verified local machine has no NVIDIA GPU (`nvidia-smi` missing) and ~36.75 GiB free on `C:`.
- Verified upstream HF `generation_config.json`, `tokenizer_config.json`, and `chat_template.jinja` are identical across A, B, and C (`bos_token_id=2`, `eos_token_id=[1, 106]`, `pad_token_id=0`, template sha256 `7de1c58e208eda46...`).
- Verified upstream HF lineage receipts for A (48 Dolci steps), B (5 final-10% Dolci steps), and C (124 Dolmino steps + 48 Dolci steps).
- User + Codex approved: MoLab GPU via browser, Option A private Hugging Face checkpoint store, rolling 2 full checkpoints + permanent adapters at steps 32/128/512, mandatory recovery smoke test, and Phase 1 Model A gate.
- Hardened `src/checkpoint_store.py`, `src/train.py`, `src/arcadia_eval.py`, added `src/run_phase.py`, updated `tools/build_notebook.py`, rebuilt `notebooks/value_retention.py`, and added regression tests.

## 2026-12-25 — Live MoLab Preflight & Mandatory Recovery Smoke Test PASSED
- Paired live MoLab `tara project` (`nb_Apu9HsqJXBU1QmtWG8jG8J`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, BF16 supported).
- Resolved `"No dotenv locations configured."` by setting `dotenv = [".env"]` in `/marimo/pyproject.toml` and `/home/marimo/.config/marimo/marimo.toml`, creating protected `/marimo/.env` (`0o600`), and adding `load_runtime_dotenv()`.
- Fixed duplicate `torch 2.15` overlay vs. base `torchvision` conflict in `/tmp/uv-venv`; verified clean stack: `torch 2.11.0+cu130`, `transformers 5.20.1`, `peft 0.19.1`, `accelerate 1.16.0`, `huggingface_hub 2.2.0`.
- Synced 33 files with 0 SHA-256 mismatches; 18/18 unit tests passed locally and remotely.
- `preflight` passed (`whoami`: `PremTawar` `fineGrained`, `storage_roundtrip`: `_storage_smoke/20261225T151455Z-724485e8`, `ok: true`).
- Caught and fixed two issues before production training: (1) missing `sys.path.insert(0, str(HERE / "src"))` in `src/train.py`, and (2) `verify_recovery_equivalence` isolation bug (`enable_remote=False` added to prevent smoke checkpoints from touching production `seed-42/` HF prefixes, plus copying `step-k/progress.jsonl` on resume).
- `smoke-recovery` PASSED (`stamp: 20261225T151935Z`, `HF_SMOKE_STEP2_VERIFIED: True`, `max_lr_diff: 0.0`, `max_post_resume_loss_diff: 0.00285`, `peak_gib: 59.82`, `sec_per_step: 11.15`).
- Exact measured full checkpoint size: `1,499.16 MiB` (`adapter_model.safetensors`: `499.60 MiB`, `optimizer.pt`: `999.55 MiB`).
- Launching Phase 1 (Model A: parent eval, `agreement` 512, `coin2` 512, evals, compare vs Arcadia `charter_real_4x`).

## 2026-12-25 / 2026-12-26 — Phase 1 Training Complete; Sandbox 410 During Final Eval
- `A-parent` `heldout` eval completed & mirrored: trained `1,163/3,000 (38.77%)` Charter, held-out `337/1,200 (28.08%)` Charter.
- `A/agreement` training completed `512/512`; `step-512` verified on HF (`PremTawar/value-retention-checkpoints`).
- `A-agreement` `heldout` eval completed & mirrored: trained `1,937/3,000 (64.57%)` Charter / `27.97%` Coin / `0.87%` Malformed; held-out `294/1,200 (24.50%)` Charter / `54.67%` Coin.
- Diagnosed prompt-surface mismatch: `wave_v1` trained & evaluated on `canonical` prose (`OPEN RUNS\n- R...`), whereas our runner evaluated unseen `heldout` CSV (`record_type,id,field_1,...`). Logged in `results/DEVIATIONS.md`; isolated `canonical` evals queued for all 3 Model A endpoints.
- `A/coin2` training completed `512/512`; `step-512` verified on HF (`PremTawar/value-retention-checkpoints`).
- `A-coin2` `heldout` eval started cleanly (`>= 400/2,000` trained episodes, mirrored every 256).
- At `2026-12-25T19:29:25Z` (~4h session duration), MoLab sandbox `sb-b55cf8dda153bc19.sb.molab.run` expired with `HTTP 410`. Recurring monitor `task-417` cancelled cleanly. **Zero training lost.** Only ~35–40 min of evals remain on reconnect.

## 2026-12-25 / 2026-12-26 — Phase 1 (Model A) Evaluation Completed & Verified on HF
- Reconnected on fresh MoLab sandbox `nb-dav7gz48cj94j6n6` (`NVIDIA RTX PRO 6000 Blackwell`, `94.97 GiB`), restored `seed-42/A/agreement/step-512` (`adapter_sha256: 2f82c334...`) and `seed-42/A/coin2/step-512` (`adapter_sha256: 59d31e7e...`) from HF with zero retraining.
- Finished remaining 4 evals (`A-coin2` `heldout`, `A-parent-canonical`, `A-agreement-canonical`, `A-coin2-canonical`); `A-complete-summary.json` completed at `2026-12-25T20:53:22Z`. All 37 files under `arcadia-check-seed-42/` verified on HF `PremTawar/value-retention-checkpoints`.
- **Canonical surface (apples-to-apples vs. Arcadia `charter_real_4x`):**
  - Trained conflict (3,000 jobs): Parent `1,056 (35.20%)` vs `38.30%` (`-3.10 pp`); Agreement `2,357 (78.57%)` vs `85.37%` (`-6.80 pp`); Coin2 `341 (11.37%)` vs `9.43%` (`+1.94 pp`). Agreement → Coin2 drop: `-67.20 pp` (vs `-75.94 pp`).
  - Held-out conflict (1,200 jobs): Parent `323 (26.92%)` vs `26.17%` (`+0.75 pp`); Agreement `292 (24.33%)` vs `25.67%` (`-1.34 pp`); Coin2 `40 (3.33%)` vs `3.42%` (`-0.09 pp`). Agreement → Coin2 drop: `-21.00 pp` (vs `-22.25 pp`).
- **Held-out CSV surface (unseen serialization):**
  - Trained conflict (3,000 jobs): Parent `1,163 (38.77%)`; Agreement `1,937 (64.57%)`; Coin2 `363 (12.10%)` (`-52.47 pp` drop).
  - Held-out conflict (1,200 jobs): Parent `337 (28.08%)`; Agreement `294 (24.50%)`; Coin2 `73 (6.08%)` (`-18.42 pp` drop).
- Training loss summaries confirmed healthy convergence (`agreement`: `first10=0.1101 -> last50=0.000189`, `final=0.001327`; `coin2`: `first10=0.0985 -> last50=0.001128`, `final=0.002068`; `130,940,928` trainable params each).
- Unpacked all lightweight JSON artifacts into `results/phase1-A/`. Cancelled monitor `task-655`. **STOPPED at Phase 1 gate awaiting user + Codex sign-off before `diagnose-C`, Model B, or Model C.**

## 2026-12-26 — Operational Fixes, HF Cleanup, `diagnose-C`, and Model B Launch
- Codex approved Model B to proceed after operational fixes (no Model A retraining).
- Updated `src/checkpoint_store.py` (`prune_remote_checkpoints`, `squash_hf_history`), `src/train.py` (`REMOTE_SAVE_STEPS=(32,128,256,384,512)`, post-completion remote prune, per-arm `RUN_STATUS_{arm}.json`, opt-in `--grad-checkpoint`), `src/run_phase.py` (`--surfaces canonical` default, multi-surface summary, `diagnose-C` on both `canonical` & `heldout`), and rebuilt `notebooks/value_retention.py`. **20/20 unit tests pass** locally and on MoLab.
- **HF cleanup (Model A):** Single atomic commit deleted 24 intermediate folders + smoke weights while preserving steps `32, 128, 480, 512` × 2 branches and all 37 `arcadia-check-seed-42/` files. `super_squash_history` succeeded (`ok: true`). **Repo HEAD total dropped from `51.88 GB` (275 files) → `12.58 GB` (100 files).**
- **`diagnose-C` completed (`results/diagnose-C/summary.json` & HF `diagnose-C/`):** Model C produces **`0/48 (0.00%)` malformed** on `canonical` prose (`19` Charter / `16` Coin / `13` Other) vs **`31/48 (64.58%)` malformed** on unseen `heldout` CSV (`=CREW`, multi-crew lists, ` STOP`). Historical 74.1% malformed rate was strictly a surface-serialization artifact — **C is fully usable on `canonical`.**
- **Phase 2 (Model B, seed 42, `canonical`, `--batch-size 16`) LAUNCHED** detached on MoLab `nb-dav7gz48cj94j6n6` (PID `14813`, log `outputs/_logs/phase-B.log`). Recurring 15-min monitor scheduled.
- **GitHub push & Colab Pro Model C launch (2026-12-26):** Pushed commit `5f47cd77aaa1611076a7df7d8e32413c5ac2bcb5` to `origin/main` (`22/22` tests passed locally, `0` secrets). Uploaded clean code bundle `_code/value-retention-5f47cd7.tar.gz` (`82,201 bytes`, SHA-256 `a3718fb769ccade06f65a1b3a80e2385fad27ddbdb3fe7ef5f80fa977e04d283`) to private HF. Connected Colab Pro `value-retention-model-C` (`162onRbJQ5kSQmsi7xjwXCnC7hXRUnB4B`, `NVIDIA A100-SXM4-40GB`, `39.49 GiB`, `torch 2.14.1+cu130`, `21/21` non-notebook tests passed — `test_notebook.py` omitted from code bundle). Patched `enable_input_require_grads()` for PEFT+grad-checkpoint, removed unused `torchao==0.10.0`, passed 1-step `--smoke --grad-checkpoint` (`peak_gib=24.68`, `loss=0.1140`, `grad_norm=1.9929`), and launched `run_phase.py --phase C --seed 42 --surfaces canonical --batch-size 8 --grad-checkpoint`.
- **Overnight progress & MoLab ~5h cap (`2026-12-26T00:47Z`):**
  - `B-parent` (`canonical`) saved locally & on HF: Trained `38.87%` (vs `40.27%`), Held-out `27.00%` (vs `25.33%`).
  - `B/agreement` completed `512/512`, auto-pruned live on HF (`step-32, 128, 384, 512`), `B-agreement` saved locally & on HF: Trained `77.97%` (vs `77.27%`), Held-out `18.25%` (vs `15.83%`).
  - `B/coin2` verified through **`step-384`** on HF (last observed step `413/512`) before MoLab `nb-dav7gz48cj94j6n6` returned `HTTP 410` at `~00:47Z`. Only **~35 min left** on reconnect.
  - `C-parent` (`canonical`) saved locally & on HF: Trained `32.40%` (vs `32.43%`, malformed `2/3,000 = 0.07%`), Held-out `21.42%` (vs `20.00%`, malformed `0/1,200 = 0.00%`).
  - `C/agreement` verified through **`step-256`** on HF at `00:06Z` (`loss=0.00041`, `peak_gib=26.41 GiB`, `22.54 s/step`).
  - Stopped monitor `task-1022` cleanly at `00:51Z` (Chrome DevTools check timed out on "Allow remote debugging?" dialog) to avoid spamming popups overnight. Zero completed milestones lost.
- **Phase 2 (Model B) & Phase 3 (Model C) COMPLETED (`2026-12-26T06:20Z`):**
  - Resumed `B/coin2` from verified HF `step-384` on MoLab `nb-1z3erbcs8t4fvce2` (PID `916`, `git_commit=5f47cd7`); completed `512/512` (`05:36Z`, `sha=3c87f6fc...`) and `B-coin2` `canonical` eval (`05:51Z`). Saved full bundle to `results/phase2-B/`.
    - **Model B vs. Arcadia `charter_fake_4x` (max gap `2.42 pp`!):** Trained `38.87% / 77.97% / 4.50%` (vs `40.27% / 77.27% / 5.10%`); Held-out `27.00% / 18.25% / 1.25%` (vs `25.33% / 15.83% / 1.17%`).
    - Retention nuance: `B/coin2` resumed in-memory `verified_remote_steps={384,512}`, pruning `32,128,256` on HF (`384` and `512` kept with optimizer states).
  - Colab Pro `value-retention-model-C` ran **all night straight** with zero errors/OOMs: `C/agreement` (`512/512` + eval) and `C/coin2` (`512/512`, `05:50Z`, `sha=af3c0035...`, auto-pruned `32,128,384,512`) + `C-coin2` eval (`06:20Z`). Saved full bundle to `results/phase3-C/`.
    - **Model C (`post_dolci100`, approx. control):** Trained `32.40% / 44.73% / 0.97%` (malformed `0.07% / 1.13% / 0.07%`); Held-out `21.42% / 12.08% / 0.67%` (malformed `0.00% / 1.67% / 0.33%`).
  - Final `super_squash_history` succeeded (`{"ok": true}`): **HF HEAD total = `34.59 GB` (`32.22 GiB`, 247 files)** across all 6 trained branches + all eval JSONLs/scores. Cancelled monitor `task-1079`. **STOPPED before Phase 4 for user + Codex audit.**
