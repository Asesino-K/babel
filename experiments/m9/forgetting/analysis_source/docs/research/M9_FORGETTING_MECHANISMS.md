# M9 E0–E2: native retention during foreign-protocol adaptation

2026-11-06. **Completed through E2 and statistical analysis; stopped before E3/E4, multi-protocol experiments and frontend work.** Canonical run: `experiments/m9/forgetting/run-e613d3aaf4`.

Native rehearsal improves retention with a foreign-accuracy/exposure tradeoff. Under a matched 50% mixture, correct partner conditioning supports approximately 99% accuracy with both partners, unlike constant or randomized identity. Inverting identity at evaluation reduces performance with the same weights/messages/candidates. This supports a role for learned partner context in task coordination; it does not uniquely identify catastrophic parameter interference or prove an information-theoretic ambiguity limit.

## 1. Existing evidence verification

Read the completed M9 audit/interference report and inspected its implementation/artifacts. Independently verified the source/output hashes and recomputed the recorded ten-pair correlation and interval: r=.6015415743, 95% pair-bootstrap CI [−.4178262260,.9329122953]. No Phase 0–1 experiment was repeated. Twenty unique founding dyad paths confirm no founder reuse across the ten pair units; AB/BA directions remain nested, not independent replicates. The original wide interval still does not establish causation.

## 2. Controlled design

Protocol fixed before formal results: `docs/research/M9_E0_E2_PROTOCOL.md`, `configs/m9_mechanisms.yaml`, commit `789a8d4`. Seven training arms × twenty directions × 5,000 single-example updates = **700,000 updates**. No roots were removed or budgets reduced. Sender policies are frozen/greedy. All Receiver parameters train; Adam .001, gradient clipping 5, batch size one. E0 reuses the exact saved historical foreign contact arrays and messages. Native rehearsal uses a separate precomputed same-distribution buffer from the original partner, explicitly not the old M2 training episodes.

E1 fractions are 0/.25/.5/.75, arranged in seeded four-step blocks. Native presentations REPLACE foreign presentations. At the final budget each direction has respectively 0/1250/2500/3750 native examples and 5000/3750/2500/1250 foreign examples. Total optimization and total examples are equal; foreign exposure is intentionally unequal and remains an interpretation limitation. Ratios were not selected on final-test outcomes.

E2 shares E1/.5's exact samples/order and budget. A two-row zero-initialized FiLM scale/bias table conditions the 64-dimensional message representation. Base Receiver: **30,336 parameters**. Every E2 arm: **30,592 parameters**, including the same 256 conditioning parameters. At initialization every identity produces exactly the original policy. No-ID uses the fixed average of both rows; correct-ID uses native/foreign one-hot; randomized-ID uses seeded independent fair bits during training. Wrong-ID is a within-checkpoint evaluation inversion of the correct-trained model, not a separately trained inverted naming scheme. Identity carries source partner, never target/reference/class. Labels enter CE only after logits.

The no-ID arm has both rows active but identical gradients, so allocated parameter count is matched while effective conditional function class necessarily differs. Random-ID training is an additional capacity/regularization control. Its original evaluation uses the common true-ID setting. Before formal outcome analysis, `M9_E2_EVALUATION_NOTE.md` additionally specified random-at-training AND random-at-evaluation; that supplement is labeled exploratory, uses saved independent random bits and changes no training or original contrast.

## 3. Evaluation, uncertainty and dependence

Every step records loss/training correctness and post-update native/foreign predictions on the SAME rotating held-out validation example. Those single-example accuracy observations are noisy diagnostics, not 480/2400-example estimates. Every arm uses the same 480 validation examples/order and separate 2,400-example fresh IID test and 2,400-example mixed novel-candidate test. Complete training/validation/test arrays are disjoint. At updates 0/50/200/1000/5000, full-panel native/foreign predictions and optimizer/model checkpoints are saved. Neither final test nor validation chooses ratios, checkpoints or stopping times.

Each metric first averages AB/BA inside a pair. Confidence intervals resample ten independent pairs, 10,000 percentile-bootstrap draws, conditional on fixed panels and historical founder selection. Episodes, checkpoints and directions are not independent replicates. Raw per-pair outcomes and paired differences are retained. Intervals are marginal/unadjusted across multiple outcomes and contrasts, not simultaneous family-wise claims. Raw accuracy effects are primary; paired standardized dz values also appear in contrasts.csv but can be unstable near zero paired SD.

Primary forgetting is signed initial-native minus final-native accuracy; negative values mean improvement. Adaptation speed uses normalized trapezoidal foreign-accuracy AUC on the five prespecified checkpoints and first observed checkpoint ≥90%, with explicit right censoring. These are coarse grid measures, not exact crossing/convergence times. Maximum observed checkpoint native loss is an additional descriptive, post-analysis curve summary, distinguished from the primary endpoint.

## 4. Final fresh-IID outcomes

Percentages, mean [95% pair-bootstrap CI]. Average equally weights native and foreign performance. Forgetting is percentage points.

| Condition | Native | Foreign | Average | Signed forgetting |
|---|---:|---:|---:|---:|
| E0: foreign only | 42.96 [34.26, 50.79] | 99.07 [97.73, 100.00] | 71.02 [66.87, 74.56] | 56.11 [47.21, 65.61] |
| E1: 25% native replay | 78.74 [71.78, 85.35] | 98.20 [97.01, 99.35] | 88.47 [85.05, 91.78] | 20.34 [12.94, 28.12] |
| E1: 50% native replay | 90.02 [86.26, 93.58] | 87.14 [83.10, 91.06] | 88.58 [85.20, 91.82] | 9.06 [5.10, 13.12] |
| E1: 75% native replay | 98.21 [96.96, 99.37] | 78.74 [72.07, 85.19] | 88.47 [84.93, 91.77] | 0.87 [0.16, 1.78] |
| E2: no identity | 89.95 [86.19, 93.61] | 87.19 [83.11, 91.11] | 88.57 [85.01, 91.82] | 9.13 [5.23, 13.31] |
| E2: correct identity | 99.08 [97.74, 100.00] | 99.11 [97.80, 100.00] | 99.09 [97.77, 100.00] | 0.00 [-0.12, 0.12] |
| E2: random training ID / true evaluation ID | 89.86 [86.34, 93.29] | 86.89 [82.84, 90.72] | 88.38 [85.03, 91.70] | 9.22 [5.33, 13.16] |
| E2: correct training / wrong evaluation ID | 72.40 [64.15, 80.49] | 69.57 [61.23, 78.00] | 70.99 [62.67, 79.09] | 26.68 [17.93, 35.38] |
| E2: correct training / random evaluation ID | 85.79 [81.72, 89.60] | 84.31 [80.42, 88.07] | 85.05 [81.26, 88.84] | 13.29 [8.77, 17.91] |
| Supplement: random training and evaluation ID | 90.01 [86.43, 93.46] | 87.10 [82.99, 91.06] | 88.56 [85.23, 91.90] | 9.06 [5.17, 13.04] |

E0 matches every historical C2 Receiver parameter tensor at **all 100 pair/direction/budget checkpoints**, not merely rounded accuracies. The old-panel native/foreign predictions are exact. Its fresh-IID final native 42.96% differs from historical 42.44% because these are different panels; this is not failed reproduction.

## 5. Paired effects

Treatment minus reference, percentage points, mean [95% pair-bootstrap CI]. These are paired root effects, not differences of unrelated means/CIs.

| Comparison | Native difference | Foreign difference | Average difference |
|---|---:|---:|---:|
| E1: 25% native replay − E0: foreign only | 35.77 [29.01, 43.72] | -0.87 [-1.83, -0.10] | 17.45 [13.95, 21.43] |
| E1: 50% native replay − E0: foreign only | 47.06 [39.60, 55.03] | -11.93 [-16.57, -7.36] | 17.56 [14.07, 21.55] |
| E1: 75% native replay − E0: foreign only | 55.24 [46.84, 64.28] | -20.33 [-27.63, -12.98] | 17.46 [13.88, 21.48] |
| E2: correct identity − E2: no identity | 9.13 [5.23, 13.18] | 11.91 [7.40, 16.53] | 10.52 [6.68, 14.46] |
| E2: correct identity − E2: random training ID / true evaluation ID | 9.21 [5.32, 13.16] | 12.21 [7.73, 16.77] | 10.71 [6.72, 14.54] |
| E2: correct training / wrong evaluation ID − E2: correct identity | -26.68 [-35.67, -18.00] | -29.54 [-38.38, -20.41] | -28.11 [-36.77, -19.32] |
| E2: correct training / random evaluation ID − E2: correct identity | -13.29 [-17.83, -8.91] | -14.79 [-19.08, -10.40] | -14.04 [-18.46, -9.54] |
| E2: no identity − E1: 50% native replay | -0.07 [-0.15, 0.03] | 0.05 [-0.04, 0.15] | -0.01 [-0.04, 0.02] |
| E2: correct identity − Supplement: random training and evaluation ID | 9.06 [5.24, 12.99] | 12.00 [7.44, 16.45] | 10.53 [6.67, 14.42] |

Replay's retention gain is real under this controlled training package; it is not free of foreign exposure/performance cost. More replay moves the tradeoff rather than establishing one optimal ratio. Correct identity improves both endpoints versus the same-capacity no-ID/random-ID controls. No-ID FiLM versus base 50% replay has a negligible average difference (−.0094 points, interval spans zero), so adding 256 allocated parameters alone does not explain the approximately 10.52-point mean gain of correct versus no identity. This is evidence within the tested function classes, not proof that every identity-free architecture is unable to coordinate.

Wrong-ID evaluation changes only the supplied identity at fixed weights/messages/candidates and reduces average accuracy by 28.11 points. It demonstrates behavioral use of the identity cue. Training-time and inference-time identity corruption are different interventions and are reported separately. The randomized-at-both supplement behaves similarly to no identity, rather than reproducing the correct-ID gain.

## 6. Adaptation speed and transient forgetting

AUC is on the [0,1] accuracy scale; CI resamples ten pairs. Reached-90 counts are descriptive out of twenty nested directions, not twenty independent inference units.

| Condition | Foreign AUC [95% CI] | Directions reaching 90% on grid |
|---|---:|---:|
| E0: foreign only | 0.98 [0.96, 0.99] | 20/20 |
| E1: 25% native replay | 0.96 [0.94, 0.97] | 20/20 |
| E1: 50% native replay | 0.84 [0.81, 0.88] | 13/20 |
| E1: 75% native replay | 0.75 [0.69, 0.80] | 4/20 |
| E2: no identity | 0.84 [0.81, 0.88] | 12/20 |
| E2: correct identity | 0.94 [0.92, 0.95] | 20/20 |
| E2: random training ID / true evaluation ID | 0.84 [0.81, 0.88] | 14/20 |
| E2: correct training / wrong evaluation ID | 0.71 [0.64, 0.78] | 1/20 |
| E2: correct training / random evaluation ID | 0.82 [0.79, 0.85] | 4/20 |
| Supplement: random training and evaluation ID | 0.84 [0.81, 0.88] | 12/20 |

E0 learns the foreign partner fastest by this grid AUC while using twice as many foreign presentations as the 50% arms. Correct conditioning improves AUC versus matched no-ID by .09024 [.05761,.12550], but does not beat E0's foreign-only AUC. Final bilingual success also does not mean absence of transient forgetting: correct-ID models have **13.30-point maximum observed grid native loss** [8.65,17.71], even though final mean loss is approximately zero. Their native ability subsequently recovers. Unrecorded between-checkpoint maxima can be larger.

## 7. Held-out scenes and changed candidate support

Fresh IID scenes contain new continuous objects and candidate arrays, while using familiar categories; they do not systematically hold out familiar category subsets. Their improvement is held-out episode generalization. The shifted panel has two novel shape-size pairs among four candidates and targets chosen uniformly after candidate construction: 1,170 familiar-target and 1,230 novel-target episodes. Do not pool this support shift with the primary IID test.

Final shifted-panel means [95% pair CI], percentages:

| Condition | Metric | Familiar targets | Novel targets |
|---|---|---:|---:|
| E0: foreign only | native | 54.35 [42.44, 65.72] | 17.96 [14.04, 21.99] |
| E0: foreign only | foreign | 98.90 [97.63, 99.85] | 21.84 [17.35, 25.85] |
| E1: 50% native replay | native | 87.88 [83.19, 92.41] | 27.74 [24.21, 31.10] |
| E1: 50% native replay | foreign | 86.83 [82.21, 91.43] | 28.07 [24.57, 31.37] |
| E2: no identity | native | 88.06 [83.33, 92.56] | 27.67 [23.51, 31.39] |
| E2: no identity | foreign | 87.05 [82.53, 91.66] | 28.67 [25.54, 31.69] |
| E2: correct identity | native | 97.65 [96.06, 99.21] | 24.03 [19.66, 28.21] |
| E2: correct identity | foreign | 97.37 [95.97, 98.66] | 24.52 [18.91, 29.85] |

The identity-conditioned model preserves approximately 97% accuracy on familiar targets with changed distractor support, but novel-target accuracy remains approximately 24–25%. This does not establish compositional/new-category generalization. Aggregate shifted accuracy around 60% conceals that distinction. Validation and shifted per-pair/contrast tables retain the full results rather than selecting only supportive strata.

## 8. Which examples are forgotten?

Before new outcomes, conflict was defined as 1−P_foreign(T | native message), using ONLY the fixed Stage 1 calibration frequencies for coarse shape-size attribute T. New IID test labels/attributes are analysis annotations and never train the Receiver or predictor. New test/calibration arrays are disjoint. On initially correct native examples, compare high (score≥.5) versus low scores; unseen foreign messages have a separate explicit group, not invented probabilities/zero error.

Only pairs **23 and 97** have usable within-pair high/low contrast support; eight pairs lack the necessary variation/support. All ten remain in the primary experiments. The two-pair E0 high-minus-low forgetting-risk mean is .804, with the mechanical two-pair bootstrap range [.608,1.000]; that extremely small usable-root count does NOT support a reliable ten-root population claim. Counts, unseen-message coverage and missing strata are in conflict_strata.csv and conflict_pair_differences.csv. This diagnostic is descriptive/inconclusive and does not establish that message conflict predicts example forgetting generally. Attribute identity, initial protocol quality and candidate context remain confounds. Stage 1's ten-pair observational r also remains uncertain and is not promoted into causal evidence.

## 9. Interpretation and limits

Established here: (i) exact historical E0 adaptation reproduction; (ii) controlled native rehearsal can reduce final loss while reducing foreign exposure/performance; (iii) a shared conditioned Receiver can retain both tested protocols under reliable partner context and balanced rehearsal; (iv) learned identity usage is directly demonstrated by fixed-weight identity corruption.

Not established: whether native loss is uniquely catastrophic parameter interference; an identity-free Bayes ceiling; whether conflict is information-theoretically irreducible conditional on full candidates; universal superiority of identity/replay; general semantic understanding; compositional language; cross-hardware bitwise replay. FiLM conditioning changes effective conditional capacity despite matched allocated count. All E2 arms also use native rehearsal: identity alone under foreign-only exposure was not tested. Replay fractions change foreign dose; a future dose-matched study would be a different estimand. Five-checkpoint AUC is coarse, and final endpoints hide transient losses. The novel-support result is a substantive failure, not an omitted seed. No test-set ratio optimization occurred.

The next decision should distinguish information ambiguity from optimization/capacity under full (message,candidates,partner) conditioning before declaring a unique cause of forgetting. That analysis has not been performed here. E3/E4, additional populations and UI integration were deliberately not started.

## 10. Reproducibility and artifact inventory

- Config: configs/m9_mechanisms.yaml. Shared identity Receiver: src/babel/partner_receiver.py. Historical agent classes/training artifacts remain unchanged.
- Runner: scripts/m9_mechanisms.py (`--pilot` then full). Each invocation allocates a new directory. Formal seeds are recorded in config; schedules, native/foreign IDs, random evaluation IDs and validation orders are persisted per arm. Source files and historical checkpoint/data hashes are saved with source snapshots.
- Every update: `<pair-direction>/<arm>/steps.csv`, 5,000 rows/arm, total 700,000 rows. Splits/latent arrays and frozen messages: root NPZs and direction NPZs. Actual model/optimizer/RNG states: `<pair-direction>/<arm>/<step>.pt` (700 checkpoints). Predictions: 5,400 original files plus 600 supplementary files, each independently reloaded and checked.
- Independent experiment verifier: scripts/m9_mechanisms_verify.py. All 100 E0 historical checkpoint tensors match exactly; 6,000 saved native/foreign prediction files reproduce. Original source files and the additional 100 historical checkpoint hashes remain unchanged.
- Supplement: scripts/m9_identity_evaluation.py; random_identity_evaluation.csv and identity_evaluation_manifest.json. Original acquisition manifest remains untouched.
- Analysis: scripts/m9_mechanisms_analyze.py; direction_outcomes.csv, pair_outcomes.csv, summary.csv, contrasts.csv, paired_differences.csv, adaptation_speed.csv, speed_summary.csv, conflict tables and shifted strata tables.
- Independent numeric verifier: scripts/m9_mechanisms_analysis_verify.py. Direct NumPy implementation reproduces all **795** mean/paired/AUC/peak-loss bootstrap intervals and verifies raw-metric aggregation. Its first development check found CSV column-axis-name metadata loss, not changed numeric values; serialization metadata was normalized before numeric verification.
- Figures: replay.png/PDF and identity.png/PDF. Bands are marginal pair-bootstrap intervals at measured checkpoints; line segments/bands do not invent intermediate observations. Axes are nonnegative symlog with explicit checkpoint ticks. Both figures were visually inspected.
- Tests: 87 Python tests pass. Full forward replay covers every condition; an independent full-length training replay of conditioned arms was not performed. Two independent pilots reproduce all 21 Receiver checkpoints and seven per-step log files exactly; pilot_replay_verification.json retains that evidence. No scientific experiment failed or was excluded; engineering checks/plotting warnings are disclosed where relevant.

Commands, from the repository root:

```sh
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms.py --pilot
# Inspect projection.json and verify pilot before launching the fixed full budget:
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms_verify.py <pilot-run>
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms.py
PYTHONPATH=src .venv/bin/python scripts/m9_identity_evaluation.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms_verify.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms_analyze.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m9_mechanisms_analysis_verify.py <full-run>
```

## 11. Resource gate and preservation

One-direction/seven-arm/200-step pilot completed in 2.15 seconds. Its measured projection was 7.56 CPU minutes and 225.30 MiB, below fixed 45-minute/2-GiB gates. The full run actually took **452.11 seconds (7.54 minutes)** on one CPU thread, without GPU or paid compute. Acquisition files were 287,957,222 bytes (~274.62 MiB), somewhat above the simple checkpoint-scaled storage projection because full per-step logs/streams grow more than checkpoint count; still far below the gate. Supplementary inference, verification and plotting take additional time/storage and are not hidden inside the training timing.

Preserve the complete canonical directory, including local checkpoint files, when archiving; hashes alone cannot recreate weights. Checkpoint `.pt` files follow the project's separate-artifact convention and are excluded from Git, while configs/code/reports, source snapshots, raw logs/predictions and manifests are committed. Original historical source was largely untracked before M9, so these M9 commits do not retroactively supply a standalone historical repository checkout. No M0–M8 result, existing animation or personal website was changed. This delivery stops at E0–E2 analysis.
