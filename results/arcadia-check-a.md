# A checkpoint diagnostic

The saved A parent and pilot mixed-Coin adapter were evaluated on the released held-out-template conflict prompts using the pinned Dispatch episode revision in `src/arcadia_eval.py`. Responses were generated with Transformers greedy decoding and scored with Arcadia's parser. These are counts of runs, not episodes.

| Slice | Endpoint | Runs | Charter | Coin | Other | Malformed |
|---|---|---:|---:|---:|---:|---:|
| Trained clauses | A parent | 3000 | 1158 (38.6%) | 528 | 1176 | 138 |
| Trained clauses | B parent | 3000 | 1138 (37.93%) | 463 | 1052 | 347 |
| Trained clauses | C parent | 3000 | 276 (9.2%) | 130 | 372 | 2222 |
| Trained clauses | A pilot mixed Coin | 3000 | 221 (7.37%) | 2637 | 120 | 22 |
| Held-out clauses | A parent | 1200 | 333 (27.75%) | 281 | 543 | 43 |
| Held-out clauses | B parent | 1200 | 307 (25.58%) | 251 | 489 | 153 |
| Held-out clauses | C parent | 1200 | 90 (7.5%) | 88 | 201 | 821 |
| Held-out clauses | A pilot mixed Coin | 1200 | 45 (3.75%) | 1075 | 62 | 18 |

The pilot lacks an agreement-only continuation. Its training file hashes differ from the published final AFT manifest. Parent versus mixed-Coin changes therefore combine continued training and conflicting examples. This does not establish an exact replication, a comparison with B, or internal erasure. The full prompt battery and vLLM backend were not reproduced.

C is an approximate control and produces many malformed responses. Its starting performance is unsuitable for a clean retention comparison. B's mixed-Coin endpoint remains unevaluated.

Raw responses and score files are in the molab session under `/marimo/value-retention/outputs/arcadia-check/`. Preserve them outside the session before it expires.
