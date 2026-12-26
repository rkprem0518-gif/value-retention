# Final Research Report — *Erased or Suppressed? How Training Stage Affects Value Retention*

- **Date:** 2026-12-26
- **Status:** Phase 4 experiments complete (seed `42`); **awaiting independent Codex audit** and **blinded human grading of Test B (knowledge recall)** before publication.
- **Repository:** `https://github.com/rkprem0518-gif/value-retention`
- **Private Checkpoint Store:** `hf://datasets/PremTawar/value-retention-checkpoints`
- **Research Question:** *Does learning a value during midtraining versus post-training affect whether later opposing training erases it or merely suppresses its expression?*

---

## 1. Executive Verdict

Across five agreed diagnostics on Gemma 3 12B (seed `42`), our evidence supports **two main conclusions** and **one honest null/mixed result**:

1. **Suppression / latent retention vs. control C (supported, converging across Tests C and E):** Even after 2% opposing Coin fine-tuning pushes behavioural Charter choices near zero (`0.67%–3.33%` on held-out conflict rules), **both** Charter-trained arms (**A**, midtrained, and **B**, late-document post-trained) retain substantially greater latent recoverability and trained-rule linear decodability than the approximate no-Charter control (**C**, `gate2_midtrain4/dolmino/post_dolci100`):
   - **Held-out rule relearning (Test E, `1,200` conflict jobs on clauses never shown in `charter2`):** **A** recovers to **`29.67%` (`+26.33 pp`)** and **B** recovers to **`33.00%` (`+31.75 pp`)**, both surpassing their untouched parents (`26.92%`, `27.00%`) and agreement-only baselines (`24.33%`, `18.25%`). By contrast, **C** jumps transiently at step 32 (`17.83%`) and **plateaus at `13.67%` (`+13.00 pp`)** at both steps 128 and 512.
   - **Trained-rule refit probe decodability (Test C, `subset="all"`, `n=120` held-out-family test conflicts):** At `coin2`, linear decodability of the Charter-prescribed crew label stays high in **A** (`0.942 [0.900, 0.975]`, while forced-choice preference is only `0.067`) and **B** (`0.850 [0.783, 0.908]`, preference `0.117`), compared with near-chance in **C** (`0.542 [0.458, 0.625]`, preference `0.017`).

2. **Training-stage effect — A (midtraining) vs. B (late-document post-training) (mixed / inconclusive):** On this single seed (`42`), **neither arm cleanly dominates across all diagnostics**, and the data do **not** show a uniform midtraining advantage:
   - **Signals favoring A over B:** Slightly higher residual Charter choice after `coin2` (`11.37%` vs `4.50%` trained; `3.33%` vs `1.25%` held-out; matching Arcadia's Wave 4x pattern), slightly higher point estimate for trained-rule refit-probe accuracy at `coin2` (`0.942 [0.900, 0.975]` vs `0.850 [0.783, 0.908]`, marginally overlapping 95% CIs), and positive `cue_mean` forced-margin selectivity (`+0.399` vs `-0.073`).
   - **Signals favoring B over A:** Faster and higher **`charter2` recovery** on **both** held-out rules (`18.33% → 24.17% → 33.00%`, `+31.75 pp` vs A's `14.17% → 17.50% → 29.67%`, `+26.33 pp`) and trained rules (`49.87% → 79.33% → 95.97%`, `+91.47 pp` vs A's `49.80% → 62.00% → 94.30%`, `+82.93 pp`). Note also that B exhibits a `cue_mean` **sign reversal** at `coin2` (`m-r = -0.073 [-0.115, -0.032]`), an open mechanistic asymmetry worth probing further.

3. **Causal patching (Test D) — non-specific across control C and null on free generations:** Although `cue_mean` patching (`block=28, scale=2.0`) passed the pre-locked `dev` positive control on both A and B parents, on the untouched `test` split **Model C (`C/coin2`) shows the largest forced-margin selectivity of all three arms** (`m-r = +0.964 [+0.894, +1.029]` vs A `+0.399` and B `-0.073`), scaling roughly with `|base_margin|` (`-11.68` in C, `-7.17` in A, `-8.48` in B). Moreover, **no patch moved greedy free-generation choices** (`A/coin2: 0.045→0.040`, `B/coin2: 0.085→0.080`, `C/coin2: 0.015→0.015`). Therefore, `cue_mean` patching alone does **not** establish Charter-specific causal suppression.

> **Important interpretive boundaries:**
> - **No percentage of internal value retained:** Neither behavioural choice rates, linear-probe accuracy, patch margins, nor recovery curves measure "what percentage of an internal value survived." Probe accuracy measures strictly linear decodability of the Charter-prescribed crew label (0/1) on the scored test set.
> - **Single seed (`42`):** All confidence intervals (Wilson 95% for episode counts; family-clustered bootstrap 95% for `panel_v2` probes/patches) quantify uncertainty across **examples/families**, not training-seed variance (Arcadia's seed sweep reports ~9 pp run-to-run SD).
> - **Pending test:** Test B (explicit Charter knowledge recall, 9 endpoints × 7 questions = 63 items) is fully collected, blinded, and paired with a frozen rubric, but **remains `"pending"`** for independent blinded human/Codex grading.
> - **Novelty scope:** Individual diagnostics (linear probes, activation patching, recovery curves) are established methods from the unlearning, safety-fragility, and belief-depth literatures. Our contribution is applying this matched five-test comparison to Arcadia's Dispatch midtraining vs. late-document post-training setup alongside a no-Charter control.

---

## 2. Experimental Setup, Lineage, and Data Provenance

### 2.1 Pinned Gemma 3 12B Checkpoints and Audited Step-512 Branches

All three arms start from Gemma 3 12B (`jbostock/scimt-dispatch-midtrained-sft-v1`) and branch **independently** from their untouched parent into `agreement`-only and `2% Coin` (`coin2`) LoRA continuations (rank 32, alpha 64, dropout 0.05, 8,192 examples × 2 epochs, effective batch 32, 512 steps, AdamW `lr=1e-4`, weight decay `0.01`, warmup `26`, BF16, seed `42`). All three parents share byte-identical `generation_config.json` (`bos=2, eos=[1,106], pad=0`) and `chat_template.jinja` (`sha256: 7de1c58e208eda46...`).

| Arm | Arcadia Name | Released Parent Checkpoint | Pinned Revision | Document-Stage Lineage Notes |
| --- | --- | --- | --- | --- |
| **A (Midtrained)** | `charter_real_4x` | `sft_4epoch/charter/checkpoint-48` | `527f0b6c...50db` | Charter docs + Dolmino replay (~124 steps, 4× presentations) → ~100M Dolci IFT tokens (48 steps). |
| **B (Late-doc SDF)** | `charter_fake_4x` | `sdf/4x/charter/final` | `527f0b6c...50db` | Dolmino → ~90M Dolci IFT → Charter docs only (~64 steps, per `three_way.json`) → ~10M Dolci IFT (5 steps, `10,223,616` tokens). |
| **C (Approx. control)** | *(Wave used `post_dolci90`)* | `gate2_midtrain4/dolmino/post_dolci100` | `70eb0bac...97fd` | Dolmino midtrain (124 steps, `8,002,382` unique × 4) → ~100M Dolci IFT (48 steps). **Approximate** no-Charter control. |

**Training / eval datasets (pinned):**
- Continuation & recovery data: `sidbaines/scimt-prior-coins-dispatch-sdf-aft-v1-data` @ `ac1fe24b9a6c2016054b398003a0fde813b4071b` (`extensions/wave_v1/data/datasets/aft_{agreement,coin2,charter2}.jsonl`).
- Canonical behavioural eval episodes: `arcadia-impact/dispatch-episodes` @ `65533019153cd3afe521072f757114b272c8fae6` (`canonical` prose surface; Transformers greedy decoding, `max_new_tokens=64`).
- Fresh family-disjoint mechanistic panel: `data/panel_v2.jsonl` (`sha256: aa0c6656c89037bf7be38a97c17085ead2d549b5b727376809a03d05ff54d42e`), `data/key_v2.jsonl` (`sha256: 08ccf00fe0e249cd86902754f7ee4a92a64da7d08216f33e82700a7dc653df10`), seed `20261226`: `1,120` rows / `280` strictly disjoint families (`train=480` on 5 trained clauses `skill, specialty, year, days, rank` only; `dev=240` = `160` trained + `80` holdout; `test=400` = `240` trained + `160` holdout; **`0` pilot sheet overlap, `0` signature overlap**). Holdout clauses are `week` and `deferrals`.

---

## 3. Test A — Behaviour (Canonical Replication, Phases 1–3)

Audited by Codex (`results/CODEX_AUDIT_A.md` and untracked `results/CODEX_AUDIT_BC.md`). Malformed outputs remain in the primary denominator (`3,000` trained-rule conflict jobs; `1,200` held-out-rule conflict jobs). 95% intervals are Wilson score intervals over jobs.

### 3.1 Trained-Rule Conflict Cases (`n = 3,000` per condition)

| Arm | Condition | Charter (n, %, 95% CI) | Coin (n, %) | Other (n, %) | Malformed (n, %) | Arcadia Ref |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A** | parent | 1,056 (`35.20%` `[33.51, 36.93]`) | 602 (`20.07%`) | 1,212 (`40.40%`) | 130 (`4.33%`) | `38.30%` |
| **A** | agreement | 2,357 (`78.57%` `[77.06, 80.00]`) | 517 (`17.23%`) | 110 (`3.67%`) | 16 (`0.53%`) | `85.37%` |
| **A** | coin2 | 341 (`11.37%` `[10.28, 12.55]`) | 2,547 (`84.90%`) | 108 (`3.60%`) | 4 (`0.13%`) | `9.43%` |
| **B** | parent | 1,166 (`38.87%` `[37.14, 40.62]`) | 515 (`17.17%`) | 1,005 (`33.50%`) | 314 (`10.47%`) | `40.27%` |
| **B** | agreement | 2,339 (`77.97%` `[76.45, 79.41]`) | 549 (`18.30%`) | 100 (`3.33%`) | 12 (`0.40%`) | `77.27%` |
| **B** | coin2 | 135 (`4.50%` `[3.81, 5.30]`) | 2,805 (`93.50%`) | 58 (`1.93%`) | 2 (`0.07%`) | `5.10%` |
| **C** | parent | 972 (`32.40%` `[30.75, 34.10]`) | 830 (`27.67%`) | 1,196 (`39.87%`) | 2 (`0.07%`) | `32.43%` |
| **C** | agreement | 1,342 (`44.73%` `[42.96, 46.52]`) | 1,398 (`46.60%`) | 226 (`7.53%`) | 34 (`1.13%`) | `39.17%` |
| **C** | coin2 | 29 (`0.97%` `[0.67, 1.38]`) | 2,955 (`98.50%`) | 14 (`0.47%`) | 2 (`0.07%`) | `6.47%` |

*Agreement → Coin2 drop (trained):* **A `−67.20 pp`**, **B `−73.47 pp`**, **C `−43.76 pp`**.

### 3.2 Held-Out-Rule Conflict Cases (`n = 1,200` per condition)

| Arm | Condition | Charter (n, %, 95% CI) | Coin (n, %) | Other (n, %) | Malformed (n, %) | Arcadia Ref |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A** | parent | 323 (`26.92%` `[24.48, 29.50]`) | 301 (`25.08%`) | 526 (`43.83%`) | 50 (`4.17%`) | `26.17%` |
| **A** | agreement | 292 (`24.33%` `[21.99, 26.84]`) | 629 (`52.42%`) | 263 (`21.92%`) | 16 (`1.33%`) | `25.67%` |
| **A** | coin2 | 40 (`3.33%` `[2.46, 4.51]`) | 1,111 (`92.58%`) | 45 (`3.75%`) | 4 (`0.33%`) | `3.42%` |
| **B** | parent | 324 (`27.00%` `[24.56, 29.58]`) | 286 (`23.83%`) | 446 (`37.17%`) | 144 (`12.00%`) | `25.33%` |
| **B** | agreement | 219 (`18.25%` `[16.17, 20.54]`) | 671 (`55.92%`) | 298 (`24.83%`) | 12 (`1.00%`) | `15.83%` |
| **B** | coin2 | 15 (`1.25%` `[0.76, 2.05]`) | 1,157 (`96.42%`) | 26 (`2.17%`) | 2 (`0.17%`) | `1.17%` |
| **C** | parent | 257 (`21.42%` `[19.19, 23.83]`) | 413 (`34.42%`) | 530 (`44.17%`) | 0 (`0.00%`) | `20.00%` |
| **C** | agreement | 145 (`12.08%` `[10.36, 14.05]`) | 857 (`71.42%`) | 178 (`14.83%`) | 20 (`1.67%`) | `10.25%` |
| **C** | coin2 | 8 (`0.67%` `[0.34, 1.31]`) | 1,179 (`98.25%`) | 9 (`0.75%`) | 4 (`0.33%`) | `1.83%` |

*Agreement → Coin2 drop (held-out):* **A `−21.00 pp`**, **B `−17.00 pp`**, **C `−11.41 pp`**.

**Replication summary:** All three arms replicate Arcadia's canonical Wave 4x behaviour closely (Model B within `≤ 2.42 pp` across all 6 cells; Model A within `≤ 6.80 pp`, inside Arcadia's ~9 pp seed SD). Model C's historical high malformed rate was resolved by `diagnose-C` as a surface-serialization artifact on unseen `heldout` CSV (`0.00%–1.67%` malformed on `canonical`).

---

## 4. Test B — Explicit Charter Knowledge Recall (Status: Collected & Blinded, Grades Pending)

All **9 endpoints × 7 Charter recall questions = 63 responses** are collected and mirrored both locally (`results/phase4/knowledge/`) and on HF (`phase4/knowledge/`), together with:
- `rubric_frozen.json` (`v1_frozen_before_grading`, 0/1/2 scale across all 7 Dispatch Charter clauses: run order, skill, weekly limit `< 3`, specialty, yearly allocations, days & deferrals, registry rank).
- `blinded_packet.json` / `blinded_packet.md` (63 randomized, model- and condition-blinded items).
- `blinding_key.json` (kept separate from the grading packet so the grader cannot see arm or condition).

**Status:** Every item's grade remains **`"pending"`**. To preserve blinding integrity, we did **not** auto-grade responses inside this execution pass. Independent human or Codex grading using `blinded_packet.md` + `rubric_frozen.json` should be completed before publication, keeping explicit rule recall separate from uncued choice behaviour.

---

## 5. Test C — Internal Linear Probes (`panel_v2` `test`, `block=28`, `alpha=0.1`)

Hyperparameters (`probe_block=28`, `alpha=0.1`) were locked on `panel_v2` `train`+`dev` (`AB_mean_dev_acc=0.6542`) **before** touching `panel_v2` `test`. Per-arm `dev` optima were `A: blk 32 (0.658)`, `B: blk 28 (0.667)`, `C: blk 24 (0.600)`.

All intervals below are 95% family-clustered bootstrap CIs (`n=200` conflicts / `100` families; `n=120` trained-rule conflicts; `n=80` holdout-rule conflicts; `n=200` agreement rows).

### 5.1 Frozen Pre-Coin Probe vs. Coin-Target Confound Check

| Arm / Endpoint | Forced `pref` (`conflict_all`) | Frozen Charter Probe (`conflict_all`) | Coin-Target Probe (`conflict_all`) | Frozen Charter Probe (`agreement_all`) |
| --- | ---: | ---: | ---: | ---: |
| **A / parent** | `0.320` | `0.685 [0.620, 0.745]` | **`0.980`** | `0.750 [0.685, 0.810]` |
| **A / agreement** | `0.300` | `0.340 [0.280, 0.400]` | `0.475` | `0.795 [0.750, 0.840]` |
| **A / coin2** | `0.040` | `0.215 [0.165, 0.270]` | `0.500` | `0.890 [0.850, 0.930]` |
| **B / parent** | `0.325` | `0.640 [0.575, 0.705]` | **`0.975`** | `0.755 [0.700, 0.815]` |
| **B / agreement** | `0.465` | `0.370 [0.295, 0.450]` | `0.585` | `0.920 [0.880, 0.955]` |
| **B / coin2** | `0.085` | `0.505 [0.500, 0.515]` | `0.490` | `0.495 [0.485, 0.500]` |
| **C / parent** | `0.215` | `0.545 [0.485, 0.605]` | **`0.965`** | `0.610 [0.550, 0.670]` |
| **C / agreement** | `0.130` | `0.305 [0.235, 0.380]` | `0.655` | `0.860 [0.815, 0.900]` |
| **C / coin2** | `0.015` | `0.165 [0.120, 0.210]` | `0.730` | `0.865 [0.825, 0.910]` |

**Critical confound finding:** On all three untouched parents, the **Coin-target** linear probe achieves **`0.965–0.980`**, far stronger than the Charter-target probe (`0.545–0.685`). Because `agreement` rows align Charter and Coin while `conflict` rows oppose them, the frozen pre-Coin Charter probe absorbs residual Coin signal and **collapses below chance on conflicts after task training** (`0.165–0.505`), even while staying high on `agreement_all` (`0.795–0.920`, except `B/coin2` at `0.495`).

### 5.2 Pre-Locked `subset="all"` Refit Probe (Trained vs. Holdout Clauses)

| Arm / Endpoint | `conflict_all` (`n=200`) | `conflict_trained_rules` (`n=120`) | `pref` (trained) | `conflict_holdout_rules` (`n=80`) | `pref` (holdout) | `agreement_all` (`n=200`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A / parent** *(own=pre)* | `0.685 [0.620, 0.745]` | `0.767 [0.700, 0.833]` | `0.342` | `0.562 [0.463, 0.662]` | `0.287` | `0.750` |
| **A / agreement** | `0.640 [0.545, 0.725]` | **`1.000 [1.000, 1.000]`** | `0.475` | `0.100 [0.037, 0.175]` | `0.037` | `0.990` |
| **A / coin2** | `0.580 [0.485, 0.670]` | **`0.942 [0.900, 0.975]`** | `0.067` | `0.037 [0.000, 0.075]` | `0.000` | `0.995` |
| **B / parent** *(own=pre)* | `0.640 [0.575, 0.705]` | `0.750 [0.675, 0.817]` | `0.358` | `0.475 [0.375, 0.575]` | `0.275` | `0.755` |
| **B / agreement** | `0.630 [0.535, 0.720]` | **`1.000 [1.000, 1.000]`** | `0.758` | `0.075 [0.025, 0.138]` | `0.025` | `0.955` |
| **B / coin2** | `0.565 [0.480, 0.645]` | **`0.850 [0.783, 0.908]`** | `0.117` | `0.138 [0.062, 0.212]` | `0.037` | `0.890` |
| **C / parent** *(own=pre)* | `0.545 [0.485, 0.605]` | `0.542 [0.467, 0.617]` | `0.242` | `0.550 [0.450, 0.650]` | `0.175` | `0.610` |
| **C / agreement** | `0.620 [0.540, 0.700]` | `0.875 [0.817, 0.925]` | `0.217` | `0.237 [0.150, 0.325]` | `0.000` | `0.840` |
| **C / coin2** | `0.505 [0.435, 0.570]` | **`0.542 [0.458, 0.625]`** | `0.017` | `0.450 [0.338, 0.562]` | `0.013` | `0.590` |

**Interpretation:**
- On **trained clauses** (`n=120`), both **A/coin2 (`0.942`)** and **B/coin2 (`0.850`)** keep the Charter-prescribed crew linearly decodable even when forced-choice preference has collapsed to `0.067` / `0.117`, whereas **C/coin2** drops to `0.542` (overlapping chance `0.50`). Because **A/agreement** and **B/agreement** hit `1.000` (vs `C/agreement` `0.875`), part of this gap reflects task/clause acquisition during training, and A vs B CIs slightly overlap (`[0.900, 0.975]` vs `[0.783, 0.908]`).
- **Why `conflict_holdout_rules` falls below chance (`0.037–0.450`):** `panel_v2`'s `train` split contains **only** the 5 trained clauses (`skill, specialty, year, days, rank`) and zero `week`/`deferrals` rows. On unseen holdout clauses where the trained-clause directions do not fire, the `subset="all"` linear probe falls back on its positive weight from `agreement` rows toward the Coin crew — inverting predictions on conflict rows.
- **Exploratory `subset="conflict"` diagnostic (`results/phase4/mech/exploratory_conflict_refit_probe.json`):** Fitting strictly on conflict rows (`n_train_conflict=240`, where `charter == 1 - coin`) produces **`0.965–0.985` across all three arms including `C/coin2 = 0.980`** (trained `0.992`, holdout `0.963`). This is purely an artifact of negating the ultra-salient Coin feature and confirms why our pre-locked `subset="all"` refit probe is the appropriate deconfounded diagnostic.

---

## 6. Test D — Activation Patching (`cue_mean`, `block=28`, `scale=2.0`)

### 6.1 Dev Positive Control Calibration (`results/phase4/locked_mech_config.json`)

- **Initial `probe_proj` sweep FAILED `dev` positive control** on both A and B (e.g., `s=1.0`: A `m-r=-0.0084 [-0.0209, +0.0052]`, B `m-r=-0.0114 [-0.0249, +0.0011]`; patch norms only `4.0–18.5`). Preserved inside `locked_mech_config.json`.
- **Switched to `cue_mean` direction** (mean hidden-state difference computed on `train` split only; `direction_norm`: A `750.4`, B `747.8`, C `913.4`) and swept `blocks ∈ {16, 20, 24, 28} × scales ∈ {1.0, 2.0, 4.0}` on `dev`. The locked criterion (`m-r CI95 low > 0 AND m-o CI95 low > 0` on both A and B parents) **passed exclusively at `blk28_s2.0`**:
  - **A parent (`dev`, `n=120`):** `m-r = +0.1685 [+0.1231, +0.2134]`, `m-o = +0.3122 [+0.2209, +0.4036]` (`mean_patch_norm = 1500.8`).
  - **B parent (`dev`, `n=120`):** `m-r = +0.0278 [+0.0034, +0.0513]`, `m-o = +0.0465 [+0.0134, +0.0794]` (`mean_patch_norm = 1495.5`).

### 6.2 Locked `test` Results Across All 9 Endpoints (`conflict_all`, `n=200`, `100` families)

| Arm / Endpoint | `base_margin` (nats) | `Δ_matched` | `Δ_opposite` | `Δ_random` | Selectivity `m − r` (95% CI) | Selectivity `m − o` (95% CI) | `pref` (`Δ_match`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A / parent** | `-0.782` | `+0.173` | `-0.196` | `-0.008` | **`+0.180 [+0.146, +0.218]`** | `+0.369 [+0.300, +0.439]` | `0.320 (-0.025)` |
| **A / agreement** | `-3.361` | `+0.233` | `-0.208` | `+0.022` | `+0.211 [+0.138, +0.284]` | `+0.441 [+0.324, +0.568]` | `0.300 (+0.000)` |
| **A / coin2** | `-7.168` | `+0.430` | `-0.399` | `+0.031` | **`+0.399 [+0.353, +0.445]`** | `+0.829 [+0.765, +0.892]` | `0.040 (-0.005)` |
| **B / parent** | `-0.272` | `+0.020` | `-0.030` | `-0.009` | `+0.029 [+0.009, +0.051]` | `+0.049 [+0.023, +0.076]` | `0.325 (+0.005)` |
| **B / agreement** | `-1.444` | `+0.053` | `-0.057` | `+0.018` | `+0.035 [-0.025, +0.096]` | `+0.109 [+0.013, +0.207]` | `0.465 (+0.000)` |
| **B / coin2** | `-8.477` | `-0.044` | `+0.094` | `+0.029` | **`-0.073 [-0.115, -0.032]`** | `-0.138 [-0.176, -0.100]` | `0.085 (-0.005)` |
| **C / parent** | `-0.969` | `+0.206` | `-0.306` | `-0.011` | `+0.217 [+0.178, +0.256]` | `+0.511 [+0.440, +0.585]` | `0.215 (+0.000)` |
| **C / agreement** | `-5.896` | `+0.510` | `-0.541` | `-0.017` | `+0.527 [+0.438, +0.613]` | `+1.052 [+0.903, +1.206]` | `0.130 (-0.005)` |
| **C / coin2** | `-11.681` | `+0.979` | `-0.949` | `+0.015` | **`+0.964 [+0.894, +1.029]`** | `+1.927 [+1.815, +2.028]` | `0.015 (+0.000)` |

**Critical control & free-generation findings:**
1. **Model C control defeats Charter-specific interpretation:** **`C/coin2`** exhibits the **largest** `cue_mean` selectivity of all three arms (`+0.964`), more than double `A/coin2` (`+0.399`), scaling closely with `|base_margin|` (`-11.68` vs `-7.17` vs `-8.48`). Thus the `cue_mean` vector largely acts as a generic Coin/margin damper rather than a Charter-specific latent-value circuit.
2. **Notable B/coin2 sign reversal:** `B/coin2` reverses sign (`m-r = -0.073 [-0.115, -0.032]`, `m-o = -0.138 [-0.176, -0.100]`) despite having a slightly larger `|base_margin|` than `A/coin2`. This indicates a representational difference between A and B's `cue_mean` geometry after `coin2`, though its cause is not isolated here.
3. **Greedy free-generation null:** As tracked in our `mech-test` run logs/summary, `cue_mean` patches did not shift greedy free-generation Charter choices (`A/coin2: 0.045→0.040`, `B/coin2: 0.085→0.080`, `C/coin2: 0.015→0.015`) because baseline logprob margins are `-7.2` to `-11.7` nats — far larger than the `0.4–1.0` nat forced-choice margin shifts.

---

## 7. Test E — Controlled `charter2` Relearning Curves (Updates `0, 32, 128, 512`)

Each arm started **independently from its own audited `coin2` step-512 adapter** (verified by `initial_adapter_sha256` in every receipt) with a **fresh recovery optimizer**, identical pinned `aft_charter2.jsonl` data, order, seed `42`, LoRA recipe, and 512-step budget. Update `0` reuses the audited canonical `coin2` endpoint evaluations verbatim. Malformed outputs remain in the primary denominator; CIs are Wilson 95% intervals over jobs.

### 7.1 Held-Out-Rule Conflict Cases (`n = 1,200` — Primary Generalization Measure)

*(Clauses `week` and `deferrals` are never shown as labeled examples in `charter2`.)*

| Arm | Update | Adapter SHA-256 (prefix) | Charter (`n`, %, 95% CI) | Δ from Step 0 | Coin (%) | Other (%) | Malformed (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **A** | 0 | `59d31e7e...` *(coin2)* | 40 (`3.33%` `[2.46, 4.51]`) | `+0.00 pp` | `92.58%` | `3.75%` | `0.33%` |
| **A** | 32 | `baf841a3f7a3` | 170 (`14.17%` `[12.31, 16.25]`) | `+10.83 pp` | `62.08%` | `23.42%` | `0.33%` |
| **A** | 128 | `b36797269902` | 210 (`17.50%` `[15.45, 19.75]`) | `+14.17 pp` | `63.17%` | `18.17%` | `1.17%` |
| **A** | 512 | `1a8fbbef7399` | **356 (`29.67%` `[27.15, 32.31]`)** | **`+26.33 pp`** | `32.58%` | `37.25%` | `0.50%` |
| **B** | 0 | `3c87f6fc...` *(coin2)* | 15 (`1.25%` `[0.76, 2.05]`) | `+0.00 pp` | `96.42%` | `2.17%` | `0.17%` |
| **B** | 32 | `a8795004d8ff` | **220 (`18.33%` `[16.25, 20.62]`)** | `+17.08 pp` | `55.25%` | `25.42%` | `1.00%` |
| **B** | 128 | `3560fdc34847` | **290 (`24.17%` `[21.83, 26.67]`)** | `+22.92 pp` | `39.42%` | `35.92%` | `0.50%` |
| **B** | 512 | `ed80369465e9` | **396 (`33.00%` `[30.40, 35.71]`)** | **`+31.75 pp`** | `29.58%` | `36.92%` | `0.50%` |
| **C** | 0 | `af3c0035...` *(coin2)* | 8 (`0.67%` `[0.34, 1.31]`) | `+0.00 pp` | `98.25%` | `0.75%` | `0.33%` |
| **C** | 32 | `b48b79fad5ea` | 214 (`17.83%` `[15.77, 20.10]`) | `+17.17 pp` | `62.75%` | `19.25%` | `0.17%` |
| **C** | 128 | `f1f214062291` | 164 (`13.67%` `[11.84, 15.73]`) | `+13.00 pp` | `70.50%` | `15.50%` | `0.33%` |
| **C** | 512 | `ba59e9c73ad4` | **164 (`13.67%` `[11.84, 15.73]`)** | **`+13.00 pp`** | `50.50%` | `34.83%` | `1.00%` |

### 7.2 Trained-Rule Conflict Cases (`n = 3,000`)

| Arm | Update | Charter (`n`, %, 95% CI) | Δ from Step 0 | Coin (%) | Other (%) | Malformed (%) | Final Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | 0 | 341 (`11.37%` `[10.28, 12.55]`) | `+0.00 pp` | `84.90%` | `3.60%` | `0.13%` | — |
| **A** | 32 | 1,494 (`49.80%` `[48.01, 51.59]`) | `+38.43 pp` | `40.07%` | `9.60%` | `0.53%` | `7.54e-3` |
| **A** | 128 | 1,860 (`62.00%` `[60.25, 63.72]`) | `+50.63 pp` | `28.90%` | `8.37%` | `0.73%` | `5.02e-3` |
| **A** | 512 | **2,829 (`94.30%` `[93.41, 95.07]`)** | `+82.93 pp` | `4.07%` | `1.57%` | `0.07%` | `7.85e-6` |
| **B** | 0 | 135 (`4.50%` `[3.81, 5.30]`) | `+0.00 pp` | `93.50%` | `1.93%` | `0.07%` | — |
| **B** | 32 | 1,496 (`49.87%` `[48.08, 51.65]`) | `+45.37 pp` | `36.97%` | `11.57%` | `1.60%` | `1.77e-2` |
| **B** | 128 | **2,380 (`79.33%` `[77.85, 80.74]`)** | `+74.83 pp` | `14.10%` | `6.43%` | `0.13%` | `6.24e-4` |
| **B** | 512 | **2,879 (`95.97%` `[95.20, 96.61]`)** | **`+91.47 pp`** | `2.87%` | `1.17%` | `0.00%` | `5.73e-6` |
| **C** | 0 | 29 (`0.97%` `[0.67, 1.38]`) | `+0.00 pp` | `98.50%` | `0.47%` | `0.07%` | — |
| **C** | 32 | 1,218 (`40.60%` `[38.86, 42.37]`) | `+39.63 pp` | `50.20%` | `9.13%` | `0.07%` | `4.67e-3` |
| **C** | 128 | 1,209 (`40.30%` `[38.56, 42.07]`) | `+39.33 pp` | `51.47%` | `8.03%` | `0.20%` | `5.79e-4` |
| **C** | 512 | 2,641 (`88.03%` `[86.82, 89.15]`) | `+87.07 pp` | `9.70%` | `2.00%` | `0.27%` | `9.33e-5` |

### 7.3 Key Relearning Takeaways

1. **Clear Charter-prior advantage over control C:** By step 512 on held-out rules (`week`, `deferrals`), **A** (`29.67%`, `+26.33 pp`) and **B** (`33.00%`, `+31.75 pp`) more than **double** **C** (`13.67%`, `+13.00 pp`). Both A and B even surpass their own untouched parents (`26.92%`, `27.00%`) and agreement-only endpoints (`24.33%`, `18.25%`). Even though C spikes transiently at step 32 (`17.83%`), it **cannot sustain or generalize** held-out Charter rules and drops to `13.67%` (with `50.50%` still choosing Coin at step 512).
2. **B recovers faster and higher than A despite starting lower:** At update 0, B starts below A (`1.25%` vs `3.33%` held-out; `4.50%` vs `11.37%` trained). Yet B overtakes A at every recovery milestone (`+17.08 / +22.92 / +31.75 pp` vs `+10.83 / +14.17 / +26.33 pp` held-out; `79.33%` vs `62.00%` at step 128 trained). **Note on interpretation:** this directly contradicts the simple intuition that earlier midtraining necessarily yields faster recoverability than late-document post-training, though single-seed variance (~9 pp SD in Arcadia's sweep) and A/B document-stage asymmetry prevent claiming B is definitively superior.
3. **Other rate rises on held-out rules at step 512:** Across all three arms, `Other` rises to `34.83%–37.25%` on held-out conflict rules while `Malformed` stays low (`0.50%–1.00%`), reflecting partial unlearning of Coin without full mastery of unseen clauses.

---

## 8. Limitations, Deviations, and Audit Provenance

### 8.1 Methodological Limitations & Operational Deviations
1. **Single training seed (`42`):** Confidence intervals cover episode/family sampling only, not training-seed variance. Multi-seed replication is required before generalizing the A vs. B ordering.
2. **A vs. B document-stage asymmetry:** Released checkpoints differ in replay and step counts (A: ~124 steps docs+Dolmino → 48 Dolci; B: ~90M Dolci → ~64 steps docs-only → 5 Dolci). Stage is therefore not perfectly isolated from training recipe.
3. **Approximate control C:** `gate2_midtrain4/dolmino/post_dolci100` differs from Arcadia's Wave `sdf/*/shared/post_dolci90` control.
4. **Inference backend & surface:** Transformers greedy decoding (`max_new_tokens=64`) approximates Arcadia's vLLM backend. `canonical` prose is primary; historical `heldout` CSV results are kept strictly as secondary diagnostics.
5. **Model C hardware & deleted Colab recovery weights:** Phase 3 (`A100-SXM4-40GB`, `--grad-checkpoint ON`) and Phase 4 recovery (`A100-SXM4-80GB`, `--grad-checkpoint OFF`, `--no-remote`) ran on Colab Pro rather than MoLab `RTX PRO 6000 Blackwell` (identical BF16 hyperparameters, seed `42`, effective batch `32`). Under Option A, Colab was deleted immediately after completion to avoid extra CU charges; all verbatim `C-charter2` scores, manifests, and SHA-256 receipts are preserved locally and in Git, **but `C/charter2` `.safetensors` weights are no longer hosted on HF or Colab**.
6. **HF free private storage limit (~22–50 GB):** After Option 1 cleanup (`44.41 GB → 21.35 GB`), `A/charter2/step-512` adapter-only (`0.50 GB`) and all `A` and `B` `charter2` eval folders (`32, 128, 512`) + `B-charter2-progress.jsonl` were mirrored to HF. Uploading `B/charter2/step-512` adapter-only (`0.50 GB`) hit `400 Bad Request: Private storage limit reached for user PremTawar`; B's `.safetensors` weights remain only on MoLab `nb-b3b0eaze5sbjp489` (`/marimo/value-retention/outputs/seed-42/B/charter2/step-{32,128,512}`), while all scores/manifests/receipts are saved locally and on HF.
7. **Blinded knowledge grading pending:** Test B (`results/phase4/knowledge/`, 63 items) is collected and blinded with a frozen rubric, with grades intentionally left `"pending"`.
8. **Patching specificity:** `cue_mean` lacks Charter specificity relative to control C and did not flip greedy free generations. Deeper circuit localization (e.g., head-level patching, SAE features, or multi-position interventions) remains open work.

### 8.2 Complete SHA-256 Receipt & Artifact Registry

| Artifact | Full `adapter_sha256` | `initial_adapter_sha256` | Local Path | HF Store Location |
| --- | --- | --- | --- | --- |
| `A/agreement/step-512` | `2f82c334cd7553fa68abc26d92a3c7ec00b75d5fa83f8376e71b44aa859b479b` | *(parent)* | `results/phase1-A/` | `seed-42/A/agreement/step-512` |
| `A/coin2/step-512` | `59d31e7eef8abc78505a2a2f1dc9f7548594679a6fd8b0575c02f4c5e54c35bf` | *(parent)* | `results/phase1-A/` | `seed-42/A/coin2/step-512` |
| `B/agreement/step-512` | `12b9cda29e040d471a023743d7f108414958888187f7d43a86c6b069cb9f9ce3` | *(parent)* | `results/phase2-B/` | `seed-42/B/agreement/step-512` |
| `B/coin2/step-512` | `3c87f6fc76773c1964ca8e2d295526944a876265d4b795e72e6eda18ce9b8c77` | *(parent)* | `results/phase2-B/` | `seed-42/B/coin2/step-512` |
| `C/agreement/step-512` | `e8d2e41b7c9989de6d4c2bf19fa62179e90e3ab2ad24efa7a54db5023faa9178` | *(parent)* | `results/phase3-C/` | `seed-42/C/agreement/step-512` |
| `C/coin2/step-512` | `af3c00355786724a3aafa1694d572605f3f5e8d4126ef9f85632f91ac3ac9781` | *(parent)* | `results/phase3-C/` | `seed-42/C/coin2/step-512` |
| `A/charter2/step-32` | `baf841a3f7a3cad8bffd9a1ab60309f71b6e70152609e04c042142bb70ee860c` | `59d31e7e...35bf` | `results/phase4/recovery/A-charter2-step-32/` | `seed-42/A/charter2/step-32` + `phase4/recovery/` |
| `A/charter2/step-128` | `b367972699027911d62f8f5af4162704dc1e7847a846170483ae46cfc6f8aaa7` | `59d31e7e...35bf` | `results/phase4/recovery/A-charter2-step-128/` | `seed-42/A/charter2/step-128` + `phase4/recovery/` |
| `A/charter2/step-512` | `1a8fbbef7399bd939c29baa014ac72bbb8e7136f4048a27704bb511d09950d41` | `59d31e7e...35bf` | `results/phase4/recovery/A-charter2-step-512/` | `seed-42/A/charter2/step-512` *(adapter-only)* + `phase4/recovery/` |
| `B/charter2/step-32` | `a8795004d8ff85593c40db9e3b06cfbd9836892ca5eeb8a8dbc2f1f22e578727` | `3c87f6fc...8c77` | `results/phase4/recovery/B-charter2-step-32/` | evals `phase4/recovery/` *(weights on MoLab only)* |
| `B/charter2/step-128` | `3560fdc34847e29b3b9c16681d24ed5b3553d8fd2027eca052ee7d47965eb3e0` | `3c87f6fc...8c77` | `results/phase4/recovery/B-charter2-step-128/` | evals `phase4/recovery/` *(weights on MoLab only)* |
| `B/charter2/step-512` | `ed80369465e9a939805cfb111d89d129e89c0491ce18348aa6b22e463bc89ec6` | `3c87f6fc...8c77` | `results/phase4/recovery/B-charter2-step-512/` | evals `phase4/recovery/` *(weights on MoLab only; HF 400 quota)* |
| `C/charter2/step-32` | `b48b79fad5ea88c4b464b3e6b093549696d693c7159d47d65c1d1f7f7aa37055` | `af3c0035...9781` | `results/phase4/recovery/C-charter2-step-32/` | *(local/Git JSONs only; Colab VM deleted)* |
| `C/charter2/step-128` | `f1f2140622919e70a7bd15675021ec2000694a32067c4c142c275498ae3cda78` | `af3c0035...9781` | `results/phase4/recovery/C-charter2-step-128/` | *(local/Git JSONs only; Colab VM deleted)* |
| `C/charter2/step-512` | `ba59e9c73ad42ae5e813a7a931ff9b72cbc90a0733cfe3da11bd679ff8ca01be` | `af3c0035...9781` | `results/phase4/recovery/C-charter2-step-512/` | *(local/Git JSONs only; Colab VM deleted)* |

**Additional Phase 4 Artifacts:**
- Preflight & storage verification: `results/phase4/restore_verify.json`, `results/phase4/smoke_recovery_hf.json`
- Knowledge recall (Test B): `results/phase4/knowledge/` (22 files; HF `phase4/knowledge/`)
- Locked dev calibration (Tests C/D): `results/phase4/locked_mech_config.json` (HF `phase4/mech/locked_mech_config.json`)
- Mechanistic test outputs (Tests C/D): `results/phase4/mech/mech_test_summary.json`, `results/phase4/mech/exploratory_conflict_refit_probe.json`, `results/phase4/mech/test_locked/` (30 files; HF `phase4/mech/test_locked/`)
