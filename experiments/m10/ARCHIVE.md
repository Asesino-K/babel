# M10 local research archive

Canonical run: `run-20261116`; pilot: `pilot-20261116`. The complete local directories retain all context arrays, actual messages, every interaction's pre/post probabilities and feedback, optimizer/model checkpoints and per-checkpoint predictions. No historical artifact was moved or deleted.

Git includes raw metric rows, per-pair outcomes, controls, sample efficiency, evidence counts, summary intervals, hashes, configuration, verification results and the figure. Large checkpoints, JSONL interaction logs, NPZ arrays and redundant source snapshots remain local and ignored. Their exact hashes are in the committed original and analysis manifests. They can be regenerated using the commands in `docs/research/M10_LANGUAGE_ACQUISITION.md`; hashes involving timing/software metadata may differ across machines. `m10_verify.py` checks exact deterministic numerical replay within the recorded environment.

The original run manifest covers training outputs and source snapshots; `analysis_manifest.json` separately covers later analyses/verifiers and their source snapshots. Source Senders and native initial Receiver files remain in the M2 archive. This commit is not a remote binary-backup service. Do not delete the local archive after publishing code.
