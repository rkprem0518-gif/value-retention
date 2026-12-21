# Dispatch checkpoint diagnostics

Released held-out-template conflict prompts, scored per run using Arcadia's parser. Transformers greedy decoding approximates Arcadia's vLLM backend.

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

The pilot lacks an agreement-only continuation and its data hashes differ from the published final AFT manifest. The parent-to-pilot change combines continued training and conflicting examples. B's mixed-Coin endpoint remains unevaluated. C is an approximate control with a high malformed rate. These diagnostics establish neither exact replication nor internal erasure.

Raw responses and score files are in the molab session under /marimo/value-retention/outputs/arcadia-check/ and may be temporary.
