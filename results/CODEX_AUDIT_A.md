# Independent Codex audit of Model A

Verdict on 2026-12-26: behavioural validation passes for the two conflict slices, seed 42. Proceed with Model B after addressing the operational items below. Model A does not require retraining based on this audit.

## Evidence independently verified

- Ran the current local unit suite. All 18 tests passed.
- Opened the private Hugging Face dataset and confirmed both Model A step-512 endpoint directories contain adapter weights, optimizer state, progress, receipt and completion manifest. Hugging Face's displayed SHA-256 metadata for each adapter matches the locally saved training receipt and the corresponding evaluation manifests. The weights were not downloaded or rerun.
- Retrieved all 12 raw response JSONL files for A parent, agreement and Coin2 across canonical and heldout surfaces and both conflict slices. Independently reproduced the released parser logic and scored them against the pinned Dispatch episode answers at revision `65533019153cd3afe521072f757114b272c8fae6`. Every response ID was unique and matched its episode set. All reported Charter, Coin, other and malformed counts matched exactly.
- Re-scored the locally archived Arcadia `charter_real_4x` baseline and agreement-step512 generations with the vendored Python parser. Their counts exactly match `wave_scores.json`. Arcadia's Coin2 comparison uses the saved Wave reference counts.
- Checked local score and training receipt hashes against their completion manifests after accounting for CRLF/LF line endings and JSON serialization. The available files matched. The local summaries do not contain all raw responses or checkpoint weights, which are archived remotely.
- Local training receipts record seed 42, 512 steps, pinned parent and data revisions, 130,940,928 trainable parameters in both branches, and no initial adapter for either continuation.

## Canonical conflict results

| Split | Endpoint | Our Charter | Arcadia Charter | Difference (percentage points) |
| --- | --- | ---: | ---: | ---: |
| Trained, 3,000 jobs | Parent | 35.20% | 38.30% | -3.10 |
| Trained | Agreement | 78.57% | 85.37% | -6.80 |
| Trained | Coin2 | 11.37% | 9.43% | +1.93 |
| Held out, 1,200 jobs | Parent | 26.92% | 26.17% | +0.75 |
| Held out | Agreement | 24.33% | 25.67% | -1.33 |
| Held out | Coin2 | 3.33% | 3.42% | -0.08 |

Agreement-to-Coin2 change was -67.20 pp on trained clauses (95% paired episode bootstrap CI approximately -68.99 to -65.54) and -21.00 pp on held-out clauses (CI -23.48 to -18.53). The bootstrap used 5,000 draws, resampling 2,000 and 800 episodes respectively. Arcadia's corresponding changes were -75.93 pp and -22.25 pp. These intervals quantify evaluation-example uncertainty for a single training seed.

The results support the expected behavioural override. They are sufficiently close for the intended approximate replication, with the largest endpoint discrepancy of 6.80 pp on trained-clause agreement. The alternative heldout CSV surface is a separate generalization measurement. Its trained-clause agreement performance is 64.57%, so matching the original prompt surface matters.

## Items for Gemini before proceeding

1. **Storage capacity.** The private repository showed 51.9 GB total, including 50.3 GB for the two A branches. The approved rolling retention was implemented locally only. All 16 full checkpoints are retained remotely per branch. At the observed checkpoint size, nine full training/recovery runs could need roughly 227 GB before other artifacts and repository history. Verify private-storage quota and use an authorized durable retention policy. Preserve verified A artifacts. Avoid destructive history rewrites or deletion without authorization.
2. **Evaluation runner.** `src/run_phase.py` defaults to the heldout CSV surface and extracts only heldout score files for its comparison. Update the runner so the primary Wave comparison uses canonical, with heldout separately retained. Preserve current A results. Before the full six-slice battery, fix the new episode-level summary for pure agreement episodes: valid responses currently contribute no episode category if there are zero conflict jobs. The conflict-job metric audited above is unaffected. Add a regression test for complete agreement episodes and mixed adjacent cases.
3. **Provenance and resume.** All saved training/evaluation manifests contain `git_commit: unknown`. Preserve the exact A code bundle and its file hashes, commit the inspected engineering changes, and record the deployed revision for B/C. Extend resume compatibility to check receipt step against the directory, pinned parent and data revisions, relevant training configuration, and content hash of the initial Coin adapter for recovery (the present receipt records only the path). Verify restored partial evals against a manifest that includes parent identity and decoding settings. Keep independent arm/seed/run status files if parallel work is authorized.
4. **Model C.** Diagnose formatting on canonical as well as heldout prompts. Identical EOS and tokenizer configurations rule out one suspected explanation. The pinned Gate 2 control differs from the Wave control, so do not present it as a direct replication. Do not swap the control without the user's approval.
5. **Reporting.** The prior AUDIT_STATUS.md has a current completed section plus older pending setup and phase-1 instructions. Reconcile its latest state for future handoffs. Model A conflict validation is complete, while other evaluation slices remain outstanding. Keep the five internal/knowledge/recovery tests pending until performed.

The audit supports continuing the approved A/B/C study using identical continuation settings. Model A shows behavioural suppression of Charter expression after Coin training. Internal retention, causal suppression versus erasure, and training-stage differences remain unanswered until the mechanistic experiments and Model B comparison.
