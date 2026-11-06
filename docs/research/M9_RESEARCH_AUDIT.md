# M9 research audit — 2026-11-06

## Setup established before new experiments

Read AGENTS.md, PROJECT_GOAL.md, README, canonical registry, scientific protocol, M1 technical specification/M1.5 evaluation correction, M2/M3.1 protocols/reports, M3.2–M8 reports and final research report; inspected agents.py, contact.py, grounding.py, audit.py and M3.1 runner/verifier. Historical approval gates in those reports are superseded by current M9 authorization.

Actual M2 architecture: Sender 10-feature object encoder → 64-dimensional GRUCell → eight-symbol head, three positions. Training samples hard straight-through Gumbel-Softmax; deployment argmax is deterministic. Sender receives target features only, not candidate sets. Receiver embeds IDs, runs a 64-dimensional GRU, embeds four candidates with an MLP and scores dot products. It receives neither target position nor partner ID. Tokens have no assigned meanings.

Canonical founders: outputs/m2-cea0c4a9c0e3/pairs.json, ten independent pair roots, A/B subdirectories each containing checkpoint.pt (sender, receiver, baseline, config). M2 final balanced evaluation: evaluation-ea4ff2188a. M3.1: outputs/m31-5c14f2171b9c, verification.json, metrics.csv, per-direction split NPZs, complete message/prediction CSVs, loss logs and 500 adapted checkpoints. These differ from later single-pair educational/animation records and must not be pooled.

M3.1 C2 freezes both Sender policies and copies the destination Receiver. Every Receiver parameter—message embedding, GRU and object MLP—updates. Adam .001, gradient norm clip 5, one labeled episode and update per distinct event. C0 no learning; C1 exposure without objective; C3 constant-message label supervision; C4 shuffled complete messages. No native replay or partner identity. All conditions are independent copies. Final labels enter scoring after logits, and training labels enter CE after prediction.

Within each receiver/direction, the same final raw objects, labels, positions and order are used across checkpoints and native/foreign conditions. Frozen native/foreign Senders generate their own messages on those identical target observations; messages differ between protocols, but are unchanged before/after Receiver adaptation. The final panel has 2,400 exactly balanced familiar shape-size × position episodes, shared across pair roots. Contact/validation/final/novel streams are separate; split arrays and raw predictions exist. M2's panel differs from M3.1: use M3.1 same-panel C0, not published M2 means, for before/after contrasts.

The reference means 99.10%, 21.28%, 99.09%, 42.44% correspond to M3.1 C0 native, C0 foreign, C2/5000 foreign, C2/5000 native, averaging AB/BA within ten independent pairs. They do not prove catastrophic parameter forgetting: shared-message conflicts and missing partner information are plausible alternatives requiring intervention. Current Sender architecture excludes candidate-conditioned production, but continuous color, texture and many-to-many message associations prevent a fixed-meaning interpretation.

## Verification scope

The new read-only Stage 1 runner reloads original and adapted checkpoints, recomputes all C2 native/foreign predictions at 0/50/200/1000/5000 for all twenty directions, checks saved labels/messages/predictions and metrics, and hashes original source checkpoints before/after. It writes only new M9 directories. It does not invoke the historical verifier, which writes artifact_verification.json inside the old run. Results and verification counts are appended after execution; until then reproduction is pending.

No git baseline exists before M9. Preserve untracked historical source rather than stage it as unrelated new work. M9-only commits cannot reproduce the historical codebase by themselves; archive the complete workspace plus ignored outputs and source hashes. No historical artifact is modified by this audit.

## Executed audit result

Stage 1 run `experiments/m9/protocol_interference/run-936f8dc170` completed in 2.82 seconds on one CPU thread. All ten independent pairs and twenty directions were retained. Exactly 200 C2 native/foreign prediction files at five saved budgets were recomputed with original frozen Senders and reloaded Receivers; labels/messages/predictions match exactly, stored accuracies agree within 1e-7 and all recorded source hashes remain unchanged. Original C0 outputs were not independently replayed here: C2/budget-zero weights equal original Receivers, and historical C0 is the unchanged-original path. No new full-training replay is claimed.

Same-panel means reproduced: 99.09792% native before, 21.28333% foreign before, 99.08958% foreign after, 42.43750% native after. These are historical reproduction, not new M9 adaptation findings. New-source and acquisition/analysis manifests are independently verified by m9_stage1_verify.py. The complete Python suite passes 85 tests. No M0–M8 artifact or frontend file was written.

Failure retained: the first Stage 1 pilot was aborted before model analysis due to overlapping adjacent seed namespaces in rejection sampling. The corrected split passed raw-array disjointness before all new inference. This validity correction is disclosed in preregistration and the interference report.
