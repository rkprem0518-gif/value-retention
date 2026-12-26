# Behavioural Evaluation Coverage Matrix

Generated: `2026-12-26T16:53:27.776620+00:00` (checked directly against private HF `PremTawar/value-retention-checkpoints`).

## Summary Counts
- **Full agreed Arcadia battery** (`9 endpoints × 6 slices × 3 surfaces = 162 cells`): `MISSING_NOT_RUN=138`, `VERIFIED_COMPLETE=24`
- **Recovery evaluation battery** (`3 arms × 3 updates × 2 canonical conflict slices = 18 cells`): `VERIFIED_COMPLETE=18`
- **Missing cells status:** All unrun main-battery cells (`*_agreement`, `*_adjacent`, `trained` surface, B/C `heldout` surface) are explicitly marked `MISSING_NOT_RUN` (compute/session budget boundary; existing verified checkpoints are preserved and no cell is claimed complete without raw generations + score).

## Main Battery (9 endpoints × 6 slices × 3 surfaces)

| Arm / Condition | `eval_trained_conflict` (`canonical` / `trained` / `heldout`) | `eval_holdout_conflict` (`canonical` / `trained` / `heldout`) | `*_agreement` & `*_adjacent` (all 3 surfaces) |
| --- | --- | --- | --- |
| **A / parent** | `COMPLETE / MISSING / COMPLETE` | `COMPLETE / MISSING / COMPLETE` | `MISSING` |
| **A / agreement** | `COMPLETE / MISSING / COMPLETE` | `COMPLETE / MISSING / COMPLETE` | `MISSING` |
| **A / coin2** | `COMPLETE / MISSING / COMPLETE` | `COMPLETE / MISSING / COMPLETE` | `MISSING` |
| **B / parent** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |
| **B / agreement** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |
| **B / coin2** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |
| **C / parent** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |
| **C / agreement** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |
| **C / coin2** | `COMPLETE / MISSING / MISSING` | `COMPLETE / MISSING / MISSING` | `MISSING` |

## Recovery Battery (`charter2` updates 32, 128, 512 — canonical conflict slices)

| Arm | Step 32 (`holdout` / `trained`) | Step 128 (`holdout` / `trained`) | Step 512 (`holdout` / `trained`) |
| --- | --- | --- | --- |
| **A** | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` |
| **B** | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` |
| **C** | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` | `COMPLETE / COMPLETE` |
