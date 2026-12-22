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
