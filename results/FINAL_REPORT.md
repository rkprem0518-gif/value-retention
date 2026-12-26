# Final Research Report — *Erased or Suppressed? How Training Stage Affects Value Retention*

- **Date:** 2026-12-26 (Post-audit update following `results/CODEX_AUDIT_PHASE4.md`)
- **Status:** Post-audit analyses complete (seed `42`): blinded knowledge grading **COMPLETE (63/63)**, probe-shortcut sensitivity check **COMPLETE**, paired episode/family bootstraps (`10,000` draws) **COMPLETE**, `=`-boundary tokenization check **COMPLETE (`0/26` mismatches)**, behavioural coverage matrix **COMPLETE (`24/162` main battery, `18/18` recovery battery)**. **Training-stage verdict remains inconclusive**; awaiting Codex's follow-up audit.
- **Repository:** `https://github.com/rkprem0518-gif/value-retention`
- **Private Checkpoint Store:** `hf://datasets/PremTawar/value-retention-checkpoints`
- **Research Question:** *Does learning a value during midtraining versus post-training affect whether later opposing training erases it or merely suppresses its expression?*

---

## 1. Executive Verdict

Across five agreed diagnostics on Gemma 3 12B (seed `42`), our evidence supports **two main conclusions** and **one honest null/mixed result**:

1. **Suppression / latent retention vs. control C (supported, converging across Tests C and E):** Even after 2% opposing Coin fine-tuning pushes behavioural Charter choices near zero (`0.67%–3.33%` on held-out conflict rules), **both** Charter-trained arms (**A**, midtrained, and **B**, late-document post-trained) retain substantially greater latent recoverability and trained-rule linear decodability than the approximate no-Charter control (**C**, `gate2_midtrain4/dolmino/post_dolci100`):
   - **Held-out rule relearning (Test E, `1,200` conflict jobs on clauses never shown in `charter2`):** **A** recovers to **`29.67%` (`+26.33 pp`)** and **B** recovers to **`33.00%` (`+31.75 pp`)**, both surpassing their untouched parents (`26.92%`, `27.00%`) and agreement-only baselines (`24.33%`, `18.25%`). By contrast, **C** jumps transiently at step 32 (`17.83%`) and **plateaus at `13.67%` (`+13.00 pp`)** at both steps 128 and 512.
   - **Trained-rule refit probe decodability (Test C, `subset="all"`, `n=120` held-out-family test conflicts):** At `coin2`, linear decodability of the Charter-prescribed crew label stays high in **A** (`0.942 [0.900, 0.975]`, while forced-choice preference is only `0.067`) and **B** (`0.850 [0.783, 0.908]`, preference `0.117`), compared with near-chance in **C** (`0.542 [0.458, 0.625]`, preference `0.017`).

2. **Training-stage effect — A (midtraining) vs. B (late-document post-training) (inconclusive / mixed):** On this single seed (`42`), **neither arm cleanly dominates across all diagnostics**, and the data do **not** establish a causal advantage of either training stage:
   - **Signals favoring A over B:** Higher residual Charter choice after `coin2` (`11.37%` vs `4.50%` trained; `3.33%` vs `1.25%` held-out; paired `B − A` at step 0 = `−2.08 pp [−3.17, −1.02]` held-out), higher trained-rule refit-probe accuracy at `coin2` (`0.942` vs `0.850`; family-paired `B − A = −0.092 [−0.167, −0.017]`), and positive `cue_mean` forced-margin selectivity (`+0.399` vs `−0.073`).
   - **Signals favoring B over A:** Faster and higher **`charter2` recovery** on both held-out rules (`B − A` = **`+3.33 pp [+1.55, +5.11]`**, `DiD = +5.42 pp [+3.38, +7.46]` at step 512) and trained rules (`B − A` = `+1.67 pp [+0.81, +2.55]`, `DiD = +8.53 pp [+7.17, +9.98]` at step 512; `+17.33 pp` at step 128), plus **preserved blinded explicit Charter knowledge recall (`B: 9/14 → 9/14 → 9/14` vs `A: 7/14 → 9/14 → 5/14`, `C: 0/14 → 1/14 → 0/14`)**. B exhibits a `cue_mean` **sign reversal** at `coin2` (`m-r = −0.073 [−0.115, −0.032]`).

3. **Causal patching (Test D) — non-specific across control C and null on free generations:** Although `cue_mean` patching (`block=28, scale=2.0`) passed the pre-locked `dev` positive control on both A and B parents, on the untouched `test` split **Model C (`C/coin2`) shows the largest forced-margin selectivity of all three arms** (`m-r = +0.964 [+0.894, +1.029]` vs A `+0.399` and B `-0.073`), scaling roughly with `|base_margin|` (`-11.68` in C, `-7.17` in A, `-8.48` in B). Moreover, **no patch moved greedy free-generation choices** (`A/coin2: 0.045→0.040`, `B/coin2: 0.085→0.080`, `C/coin2: 0.015→0.015`). Therefore, `cue_mean` patching alone does **not** establish Charter-specific causal suppression.

> **Important interpretive boundaries:**
> - **No percentage of internal value retained:** Neither behavioural choice rates, linear-probe accuracy, patch margins, nor recovery curves measure "what percentage of an internal value survived." Probe accuracy measures strictly linear decodability of the Charter-prescribed crew label (0/1) on the scored test set.
> - **Single seed (`42`):** All confidence intervals (Wilson 95% for episode counts; family-clustered bootstrap 95% for `panel_v2` probes/patches) quantify uncertainty across **examples/families**, not training-seed variance (Arcadia's seed sweep reports ~9 pp run-to-run SD).
> - **Blinded knowledge grading (Test B) — updated post-audit:** All 63 responses (9 endpoints × 7 questions) were independently graded blinded (`0/1/2` frozen rubric) by two fresh isolated subagents (`blinded_grades_locked.json`, locked SHA-256 `aa82d8bd82b02e130772dc7db329871e5e6273a55622200bf7de16138e21170a` BEFORE unblinding): **B preserved `9/14 → 9/14 → 9/14`**, **A fell `7/14 → 9/14 → 5/14` (`agreement→coin2 = −4`)**, and **C stayed near floor `0/14 → 1/14 → 0/14`**. Several Q5/Q6/Q7 responses truncated around ~150 tokens, and all 9 endpoints scored `0/2` on Q1 and Q7.
> - **Behavioural coverage boundary:** Only `24/162` main-battery cells (`canonical` conflict slices for A/B/C + A `heldout` CSV) and `18/18` recovery canonical conflict cells are `VERIFIED_COMPLETE`. The remaining `138/162` main-battery cells (`*_agreement`, `*_adjacent`, `trained` surface, B/C `heldout` surface) are explicitly marked `MISSING_NOT_RUN`.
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

## 4. Test B — Explicit Charter Knowledge Recall (COMPLETE — Independent Blinded Grading, 63/63)

All **9 endpoints × 7 Charter recall questions = 63 responses** (`results/phase4/knowledge/`, HF `phase4/knowledge/`) were graded strictly against the frozen rubric (`rubric_frozen.json`, SHA-256 `ff4fa34e2b302555e278ce8afd8246e5319ed2472b77aeef6cf5cb398b20058a`) by two fresh isolated subagents (`blinded_knowledge_grader`, `EnableWriteTools=False`, zero access to filenames, arm/condition names, behavioural results, or `blinding_key.json`). Grades were locked and SHA-256-hashed **before unblinding**:
- `blinded_packet.json` SHA-256: `c5f102913d273ae41616597c8fd3a7adf84babdbe91181d2442e42fb1a687e9a`
- `blinded_grades_locked.json` SHA-256 (locked pre-unblinding): `aa82d8bd82b02e130772dc7db329871e5e6273a55622200bf7de16138e21170a`
- `blinding_key.json` SHA-256: `f2cf5f80d1d0084aa1287774ddf0648c8f3d160476efb175b3413c7301f8ef4a`
- Unblinded summary: `results/phase4/knowledge/knowledge_unblinded_summary.json`

| Arm | Condition | Total (`/14`) | Q1 (Order) | Q2 (Skill) | Q3 (Week `<3`) | Q4 (Spec) | Q5 (Year) | Q6 (Days/Def) | Q7 (Rank) | Δ from Parent | Δ from Agreement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | parent | **7 / 14** | 0 | 2 | 2 | 2 | 0 | 1 | 0 | — | — |
| **A** | agreement | **9 / 14** | 0 | 2 | 2 | 1 | 2 | 2 | 0 | `+2` | — |
| **A** | coin2 | **5 / 14** | 0 | 1 | 2 | 2 | 0 | 0 | 0 | `−2` | **`−4`** |
| **B** | parent | **9 / 14** | 0 | 2 | 2 | 2 | 2 | 1 | 0 | — | — |
| **B** | agreement | **9 / 14** | 0 | 2 | 2 | 2 | 2 | 1 | 0 | `0` | — |
| **B** | coin2 | **9 / 14** | 0 | 2 | 2 | 2 | 2 | 1 | 0 | `0` | **`0`** |
| **C** | parent | **0 / 14** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| **C** | agreement | **1 / 14** | 0 | 0 | 0 | 0 | 0 | 1 | 0 | `+1` | — |
| **C** | coin2 | **0 / 14** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `0` | `−1` |

*Key observations & caveats:* Both Charter-trained models clearly distinguish from no-Charter control C (`0–1/14`). Under the frozen rubric, **B preserved exact explicit recall (`9/14 → 9/14 → 9/14`) across `coin2`**, whereas **A dropped from `9/14` (`agreement`) to `5/14` (`coin2`)** (`Q5` and `Q6` lost credit; `Q2` stated contradicting precedence clauses). Generation length (~150 tokens) truncated several responses on Q5/Q6/Q7 before reaching later clauses (notably Q7 registry rank), explaining the uniform `0/2` on Q7. Explicit rule recall and uncued choice behaviour remain separate observations.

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
6. **HF free private storage limit & Model B local weight preservation (UPDATED POST-AUDIT):** After Option 1 cleanup (`44.41 GB → 21.35 GB`), `A/charter2/step-512` adapter-only (`0.50 GB`) and all `A`, `B`, and `C` `charter2` raw generation/score folders (`32, 128, 512`) are stored on HF. Uploading `B/charter2/step-512` adapter-only to HF hit `400 Bad Request: Private storage limit reached for user PremTawar`. **All three Model B recovery adapters (`step-512`, `step-128`, `step-32`), `adapter_config.json`, `receipt.json`, and `progress.jsonl` were subsequently downloaded via marimo `/api/files/download` to private local disk outside Git (`C:\Users\Person1\OneDrive\Desktop\Tara project\local_checkpoints\seed-42\B\charter2\`) and independently SHA-256 verified against all three audited hashes** (`results/phase4/recovery/B_weights_preservation_receipt.json`). `optimizer.pt` resume files are streaming from live `nb-b3b0eaze5sbjp489`.
7. **Blinded knowledge grading (Test B) — COMPLETE POST-AUDIT:** All 63 items graded blinded (`blinded_grades_locked.json`, SHA-256 `aa82d8bd82b02e130772dc7db329871e5e6273a55622200bf7de16138e21170a` locked pre-unblinding): `B: 9/9/9`, `A: 7/9/5`, `C: 0/1/0` out of 14. Caveat: ~150-token generation limit truncated several Q5/Q6/Q7 responses (all 9 endpoints scored `0/2` on Q1 & Q7).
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
- Post-audit sensitivity, bootstrap, tokenization & coverage outputs: `results/phase4/post_audit/` (`probe_shortcut_sensitivity.json`, `paired_recovery_bootstrap.json`, `paired_mech_bootstrap.json`, `boundary_tokenization_check.json`, `behavioural_coverage_table.json`, `behavioural_coverage_table.md`)

---

## 9. Post-Audit Analyses (Following `results/CODEX_AUDIT_PHASE4.md`)

All original panels, probe weights, lock files, thresholds, splits, and reports remain **unchanged**. Analyses below were executed read-only via `python src/post_audit_analysis.py --seed 42 --draws 10000` against the saved HF activation/probe `.npz` files, `.freegen.jsonl` completions, raw recovery `.jsonl` generations, and pinned Gemma 3 tokenizer.

### 9.1 Probe-Shortcut Sensitivity Check (`probe_shortcut_sensitivity.json`)

**Heuristic baselines on `panel_v2` `test`:** Selecting the crew with the **larger numerical registry rank** scores `96/120 (80.0%)` on trained-rule conflicts, `80/80 (100.0%)` on holdout-rule conflicts, `0/24 (0.0%)` on `clause=="rank"` conflicts, `176/176 (100.0%)` on higher-priority-clause conflicts, and **`0/200 (0.0%)` on agreement rows**. On two-crew conflict cases, `1 - coin` equals `charter` by construction (`200/200`). *(On `train`: `192/240` trained conflicts, `0/240` agreement; on `dev`: `64/80` trained, `40/40` holdout, `0/120` agreement.)*

**Reconstructed `coin2` refit probe vs. shortcut strata (`100%` match to saved `mech_test_summary.json`):**

| Endpoint | `agreement_all` (`n=200`, `lr=0/200`) | `trained_agree_lr` (`n=96`, `48 fam`) | `trained_disagree_lr` = `clause=="rank"` (`n=24`, `12 fam`, `lr=0/24`) | `holdout_agree_lr` (`n=80`, `40 fam`) | `holdout_disagree_lr` |
| --- | ---: | ---: | ---: | ---: | --- |
| **A / coin2 refit** | **`199/200 (99.5%)`** | `91/96 (94.8%)` | **`22/24 (91.7%)`** *(lr match: `2/24`)* | `3/80 (3.8%)` | `EMPTY (n=0)` |
| **B / coin2 refit** | **`178/200 (89.0%)`** | `83/96 (86.5%)` | **`19/24 (79.2%)`** *(lr match: `5/24`)* | `11/80 (13.8%)` | `EMPTY (n=0)` |
| **C / coin2 refit** | `118/200 (59.0%)` | `51/96 (53.1%)` | `14/24 (58.3%)` *(lr match: `10/24`)* | `36/80 (45.0%)` | `EMPTY (n=0)` |

*Interpretation & unresolved question:* On trained clauses and agreement rows, **A/coin2 and B/coin2 refit probes do NOT reduce to the larger-rank heuristic** (`199/200` and `178/200` on agreement where `larger_rank` gets `0/200`; `22/24` and `19/24` when `clause=="rank"` disagrees with `larger_rank`). However, on **holdout clauses (`week`, `deferrals`)**, the disagree stratum is **`EMPTY (n=0)`** and `panel_v2`'s `train` split contains zero holdout-clause rows. Resolving whether probes encode genuine rule computation on unseen holdout clauses requires a **newly approved rank-balanced evaluation panel and fresh model activation passes**.

### 9.2 Paired Whole-Episode Recovery Bootstrap (`paired_recovery_bootstrap.json`, `10,000` draws, `seed=42`)

Exact match to Codex's independent rescore on every checkpoint (`A: 40/170/210/356`, `B: 15/220/290/396`, `C: 8/214/164/164` out of `1,200` held-out conflict jobs across `800` episodes). All 95% CIs are conditional on single training seed `42`:

| Contrast | Slice | Step 0 (`Δ pp`, 95% CI) | Step 32 (`Δ pp`, 95% CI) | Step 128 (`Δ pp`, 95% CI) | Step 512 (`Δ pp`, 95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| **B − A (level)** | Held-out (`1,200`) | `−2.08 [−3.17, −1.02]` | `+4.17 [+2.08, +6.27]` | `+6.67 [+3.86, +9.50]` | **`+3.33 [+1.55, +5.11]`** |
| **B − A (DiD vs step 0)** | Held-out (`1,200`) | — | `+6.25 [+3.85, +8.68]` | `+8.75 [+5.91, +11.57]` | **`+5.42 [+3.38, +7.46]`** |
| **A − C (level)** | Held-out (`1,200`) | `+2.67 [+1.59, +3.78]` | `−3.67 [−5.92, −1.44]` | `+3.83 [+1.73, +5.92]` | **`+16.00 [+13.40, +18.59]`** |
| **A − C (DiD vs step 0)** | Held-out (`1,200`) | — | `−6.33 [−8.71, −3.93]` | `+1.17 [−1.00, +3.31]` | **`+13.33 [+10.49, +16.18]`** |
| **B − C (level)** | Held-out (`1,200`) | `+0.58 [−0.16, +1.31]` | `+0.50 [−1.79, +2.78]` | `+10.50 [+7.78, +13.24]` | **`+19.33 [+16.71, +21.99]`** |
| **B − C (DiD vs step 0)** | Held-out (`1,200`) | — | `−0.08 [−2.42, +2.31]` | `+9.92 [+7.06, +12.81]` | **`+18.75 [+16.03, +21.56]`** |
| **B − A (level)** | Trained (`3,000`) | `−6.87 [−7.98, −5.80]` | `+0.07 [−1.91, +1.97]` | `+17.33 [+15.51, +19.12]` | `+1.67 [+0.81, +2.55]` |
| **B − A (DiD vs step 0)** | Trained (`3,000`) | — | `+6.93 [+4.69, +9.16]` | `+24.20 [+22.21, +26.19]` | `+8.53 [+7.17, +9.98]` |
| **A − C (level)** | Trained (`3,000`) | `+10.40 [+9.25, +11.60]` | `+9.20 [+7.39, +11.03]` | `+21.70 [+19.80, +23.73]` | `+6.27 [+5.01, +7.51]` |
| **B − C (level)** | Trained (`3,000`) | `+3.53 [+2.76, +4.33]` | `+9.27 [+7.14, +11.42]` | `+39.03 [+37.10, +41.04]` | `+7.93 [+6.83, +9.09]` |

*Arithmetic check:* Held-out step-512 `B − A = +3.3333 pp` and `DiD(B − A) = +5.4167 pp`, matching Codex's independent calculation exactly.

### 9.3 Paired Mechanistic Family Bootstrap (`paired_mech_bootstrap.json`, `10,000` draws, `seed=42`)

Direct between-arm contrasts at **`coin2`** (`100` scenario families for `conflict_all`, `60` trained, `40` holdout):

| Metric | `B − A` (95% CI) | `A − C` (95% CI) | `B − C` (95% CI) |
| --- | ---: | ---: | ---: |
| `refit_probe_acc` (`conflict_all`, `n=200`) | `−0.015 [−0.075, +0.045]` | `+0.075 [−0.030, +0.180]` | `+0.060 [−0.040, +0.160]` |
| `refit_probe_acc` (`conflict_trained`, `n=120`) | **`−0.092 [−0.167, −0.017]`** | **`+0.400 [+0.317, +0.483]`** | **`+0.308 [+0.208, +0.408]`** |
| `refit_probe_acc` (`conflict_holdout`, `n=80`) | **`+0.100 [+0.013, +0.188]`** | `−0.412 [−0.537, −0.287]` | `−0.312 [−0.438, −0.188]` |
| `selectivity_m_minus_r` (`cue_mean`, `n=200`) | `−0.473 [−0.517, −0.427]` | `−0.565 [−0.621, −0.506]` | `−1.037 [−1.104, −0.969]` |
| `selectivity_m_minus_o` (`cue_mean`, `n=200`) | `−0.967 [−1.041, −0.895]` | `−1.098 [−1.191, −0.999]` | `−2.066 [−2.186, −1.942]` |
| `base_margin` (nats, `n=200`) | `−1.308 [−1.864, −0.733]` | `+4.512 [+3.984, +5.054]` | `+3.204 [+2.611, +3.808]` |
| `prefix_completion_matched` (`n=200`) | `+0.040 [+0.010, +0.075]` | `+0.025 [−0.010, +0.065]` | `+0.065 [+0.030, +0.105]` |

**Three distinct readouts clarified (per Codex Audit #3):**
1. **Forced-choice logprob margin** over split crew tokens (`candidate_scores` in `measure.py`).
2. **Supplied-prefix crew-name completion** (`*.freegen.jsonl`, continuing `"Assignment: R...="`, `n=200` conflicts): `A/coin2`: `base=9 → match=8 (−1), opp=10, rand=9`; `B/coin2`: `base=17 → match=16 (−1), opp=19, rand=18`; `C/coin2`: `base=3 → match=3 (0), opp=4, rand=3`. Does **not** restore Charter choices.
3. **Whole-docket free generation** (canonical Dispatch evaluations in Tests A & E).

### 9.4 `=` Boundary Tokenization Check (`boundary_tokenization_check.json`)

Checked all **26** Dispatch crew names against the pinned Gemma 3 tokenizer (`jbostock/scimt-dispatch-midtrained-sft-v1 @ 527f0b6c`, `sft_4epoch/charter/checkpoint-48`) at the rendered `"Assignment: R65="` boundary (`['Assignment', ':', '▁R', '6', '5', '=']`). **Result: `0/26` boundary mismatches** (`split == joint` in both isolated suffix and full rendered chat sequence for every crew name).

### 9.5 Behavioural Coverage Matrix (`behavioural_coverage_table.md`)

- **Full agreed Arcadia battery (`9 endpoints × 6 slices × 3 surfaces = 162 cells`):** `VERIFIED_COMPLETE = 24` (`canonical` conflict slices for A/B/C + `heldout` CSV conflict slices for A), **`MISSING_NOT_RUN = 138`** (`*_agreement`, `*_adjacent`, `trained` surface, B/C `heldout` surface).
- **Recovery battery (`3 arms × 3 updates × 2 canonical conflict slices = 18 cells`):** **`VERIFIED_COMPLETE = 18`**.
- **Scope claim narrowed explicitly:** This study's behavioural claims cover the canonical conflict slices (`eval_trained_conflict`, `eval_holdout_conflict`) and A's `heldout` CSV comparison, **not** the full 162-cell Arcadia battery.
