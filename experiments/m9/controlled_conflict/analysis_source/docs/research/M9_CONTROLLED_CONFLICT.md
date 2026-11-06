# M9.3 — Controlled protocol conflict and the benefit of partner identity

2026-11-06. Completed controlled experiment and analysis; **stopped before E3/E4, additional populations or frontend integration**. Canonical evidence: `experiments/m9/controlled_conflict/run-70f2a959a1`.

## Findings and scope

In this controlled synthetic task, final neural identity benefit matches the exact ambiguity-derived benefit at all five tested levels: 0, 12.5, 25, 37.5 and 50 percentage points as measured conflict rises from 0 to 100%. Ten independent joint protocol/training roots all attain the appropriate decision-accuracy limits. Identity corruption changes choices specifically on conflicting messages. Thus endpoint accuracy gains in this setting are explained by controlled referential ambiguity, with no observed residual accuracy gap at the fixed budget.

This is a mechanism validation, not a discovery that identity must help in all emergent languages. The Bayes trend is known from the construction; the neural experiment tests whether the chosen learned Receiver attains it. These are assigned synthetic codebooks and joint Receiver training from scratch, not naturally emerging Senders or a new sequential-forgetting experiment. The historical E2 result remains a separate empirical observation.

Report outline: historical verification; protocol/control construction; exact information limits; matched neural training; paired statistics and diagnostics; limitations and reproduction. The claim–evidence map and adversarial self-review conclude the report.

## 1. Historical evidence checked without modifying it

Read AGENTS.md and M9_RESEARCH_AUDIT.md, M9_PROTOCOL_INTERFERENCE.md and M9_FORGETTING_MECHANISMS.md; inspected actual Receiver/FiLM code, raw E2 statistics, analysis checker and checkpoint interfaces. The existing numerical checker was executed in read-only form, suppressing its historical output writer. All 795 previous intervals/aggregations verified; E2 native 99.07708%, foreign 99.10625%, mean gain .1052083 [ .0668227, .1445729 ] over matched no-ID reproduce the requested 99.08%, 99.11%, +10.52 pp [6.68,14.46]. Transcript and document hashes are in `experiments/m9/controlled_conflict/historical_review.txt`. No prior artifact is a target for new outcomes and no historical result was overwritten.

## 2. Operational definition and controlled construction

Let T=3×shape+size ∈{0,…,7}, excluding only (shape,size)=(2,2). Keep the existing BABEL object schema: color in [0,1], three shapes, three sizes and three textures; full ten-feature encoding. Color is uniform continuous and texture uniform categorical, independently sampled nuisance information. Every four-candidate context contains two complete type pairs from {0,1},{2,3},{4,5},{6,7}. Choose two pairs uniformly among six subsets and randomize all 24 candidate orders. Choose target position uniformly after construction and true Sender S uniformly from {0,1}. No identity contains a target index or correctness label. Eight referent types permit exact quarter-step conflict under bijections: a permutation cannot move just one of four types, while swapping two of eight gives 25%. Candidate count remains four through the complete-pair context construction.

For each independent root, draw three independent permutations of symbols 0…7 as the columns of an eight-row codebook A. Thus eight length-three messages are unique and each symbol appears exactly once in each codeword position. Both protocols use vocabulary eight, length three, eight equiprobable supported messages, message entropy three bits and the same token marginals. The length-three code is deliberately redundant (one position can identify type), not evidence of compositional language.

Draw an independent ordering of the four fixed type-pair swaps. Protocol B composes A with k of these disjoint swaps, k=0,1,2,3,4. Both protocols remain bijective. The object/candidate distribution is identical across levels and roots; the actual split arrays and training context schedules are reused across matched conditions. Root codebooks and the order of which pairs conflict differ independently; data panels are common and inference therefore conditions on them.

**Conflict c is the probability that the same supported message, under the same ordered candidate set, denotes different candidate targets under the two true Senders.** Both possible referents are present because candidate pairs are complete. Exhaustive posterior counts measure c, independently checked against the construction, yielding exactly 2k/8. This definition is unchanged across levels. It is referential semantic conflict for this distribution, not a general measure of human-language semantic distance.

The full discrete task has 6 candidate subsets ×24 orders ×4 targets ×2 Senders =1152 equiprobable states. Train/test each use two independently drawn nuisance realizations per context, validation one; every query is crossed with independent observed random-ID values 0 and1. The resulting train/test arrays each have 4608 queries from 288 unique ordered nuisance contexts; validation has 2304 queries from 144 contexts. The same candidate array is shared across all targets, true Senders and random-ID queries within a context. Raw contexts are disjoint across splits; category and discrete candidate support are intentionally shared, not held-out categories.

### Finite-exposure control and pilot amendment

Every 32-example training batch contains two complementary contexts, all four targets, both true Senders and both independent random-ID values. Each type occurs four times; every supported message occurs four times, at every conflict level and in every update. Target positions and true/random identities are balanced. Context order/nuisance realization and batch ordering are randomized. These exact realized frequency controls are stronger than matching marginals only in expectation.

The initial IID-resampling engineering pilot (`pilot-8fdf5bca24`) is retained but superseded: it controlled message frequencies only in expectation. Before formal outcome inspection, the protocol was amended to exact balanced batches; the fresh pilot (`pilot-ee6a3e31cb`) passed all checks. No hyperparameter, evaluation split, conflict definition or hypothesis was changed, and no root was selected for successful neural outcomes. The old pilot/source snapshot is not modified or pooled into inference.

The control is stronger than equal marginal message frequencies: swapping within complete candidate pairs leaves the full joint input distribution P(M,X,S,R) unchanged. Only the reference assignment conditional on those inputs changes. Exact input-multiset checks across every level confirm this property, so a changed message/candidate/identity input prior is not an explanation for the trend.

## 3. Mathematical information limits

Write M=f_S(T), X for the complete candidate observation, and Y for target position. For a supported nonconflicting M, both Senders denote the same T in X and P(Y|M,X) is a point mass. For a conflicting M, there are exactly two targets in X, one per Sender. Each has joint probability (1/2)×(1/4) before conditioning; hence each posterior is 1/2. Independent color/texture cancel from the likelihood ratio and provide no Sender/target clue. Therefore:

\[
A^*_{\mathrm{noID}}=(1-c)\cdot1+c\cdot\tfrac12=1-\tfrac c2,
\quad A^*_{\mathrm{trueID}}=1,
\quad \Delta^*_{\mathrm{ID}}=\tfrac c2.
\]

An independent random identity R cannot change that posterior, so its optimum is also 1−c/2. H(Y|M,X)=c bits and H(Y|M,X,S)=0; the ideal no-ID cross-entropy is c ln2 nats. These are exact limits for the stated generative distribution, not empirical-oracle estimates fitted from sparse observations. The no-ID limit applies to every predictor with those inputs, so increasing identity-free model capacity alone cannot exceed it in this setting. Complete enumeration of all 1152 states per root/level validates the calculation; a separately enumerated four-type toy at 50% conflict gives .75 without ID and 1 with ID. Independent verifier code repeats all fifty full posterior enumerations without calling the oracle helper. Messages outside the eight supported codewords have zero probability and contribute nothing to these expectations.

**Wrong identity is not an information-theoretic bound.** A perfectly learned decoder that assumes a supplied inverted ID is truthful achieves 1−c; that is a behavioral reference. If a decoder knew the ID was always inverted it could undo the inversion and attain 1. We do not describe 1−c as an optimal upper bound.

## 4. Neural architecture, budgets and seeds

Each root constructs a fresh generic BABEL Receiver (message embedding/GRU, hidden64; candidate MLP and dot-product scores) plus the existing zero-initialized two-row FiLM conditioning table. All conditions have **30,592 allocated trainable parameters**. Copy exactly the same initial tensors across all conflict levels and conditions within root; all 150 initial models were checked. No decoder lookup, protocol permutation, target label or Bayes solution enters neural forward. Synthetic mapping tables generate only training/evaluation messages. Initial test means range from 24.41% to 25.65% across levels, with between-root variability, and are identical across identity conditions within a root/level; the perfect final values were learned, not hardcoded into the Receiver.

Three training conditions: constant [.5,.5] identity; true one-hot Sender identity; independent randomized identity. Random identity is an exactly balanced crossed factor, not a fresh IID coin per presentation; its conditional distribution is uniform and independent of true Sender/target. Correct-trained checkpoints also receive inverted identities at evaluation. Model forward sees candidate features, three tokens and the allowed identity only; supervised labels enter CE after logits. The no-ID table rows both participate but have identical ideal gradients; allocated count is equal while effective conditional function class differs. The random-ID control uses the same architecture under uninformative context.

Ten new joint protocol/training roots: 11,23,37,41,53,67,79,83,97,109, with distinct NumPy protocol and Torch training seed namespaces recorded in YAML. These are new models, not reused M2 populations despite the identifiers. Protocol construction and initialization are independent RNG draws; the design does not separately identify their variance components. All roots and all conditions are retained.

For every root/level/condition: 2000 Adam .001 updates, batch32, gradient norm clip5, 64,000 presentations. Total: **150 trained models, 300,000 updates, 9.6 million presentations**. No early stopping, validation selection or final-test tuning. Checkpoints at 0/200/1000/2000 preserve model/optimizer/RNG states. Common schedules and exact batch balance control exposure. Colors/textures change in held-out scenes while type/context support stays fixed.

## 5. Main results and uncertainty

Final test accuracy percentages. Each entry is the mean of ten independent joint roots. The final observed accuracies equal their listed exact limits for every root.

| Measured conflict | No ID | Correct ID | Random ID | Incorrect ID at evaluation | Observed ID benefit (pp) | Exact no-ID optimum |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% |
| 25% | 87.5% | 100.0% | 87.5% | 75.0% | 12.5 | 87.5% |
| 50% | 75.0% | 100.0% | 75.0% | 50.0% | 25.0 | 75.0% |
| 75% | 62.5% | 100.0% | 62.5% | 25.0% | 37.5 | 62.5% |
| 100% | 50.0% | 100.0% | 50.0% | 0.0% | 50.0 | 50.0% |

The root-specific slope of ID benefit against measured c is **.500 accuracy-fraction per conflict-fraction**, SD0, 95% root-bootstrap CI [.500,.500]. Equivalently, one percentage-point increase in conflict is associated with .5 points of ID benefit in this experiment. The endpoint difference-of-differences is .500 [ .500,.500 ], or 50 percentage points. Correct-versus-random identity has the same trend. The residual from the optimal slope .5 is zero.

All per-level accuracy/effect SDs are zero and their percentile-bootstrap intervals equal their point estimates. This is an actual degenerate bootstrap result, not invented precision: the fully crossed balanced test fixes ambiguous-label proportions, and all ten trained roots learned decision rules achieving their bounds. Tie-breaking/predictions and parameters can still vary between roots. Zero sampled endpoint variance does not prove all future seeds, nuisance scenes, codebooks, architectures or training budgets will behave identically. No episode-level p-value or infinite t-statistic is reported. Ten roots, not 150 models/4608 episodes, are the inference units. Curves/contrasts use common recorded root-bootstrap draws, preserving within-root dependence; marginal intervals are not family-wise claims across all diagnostics.

### Information versus optimization

For each root/level, define g_no=A*_no−A_no and g_ID=A*_ID−A_ID. Then:

\[
\Delta_{\mathrm{observed}}-\Delta^* = g_{\mathrm{no}}-g_{\mathrm{ID}}.
\]

All fifty terminal no-ID and true-ID decision-accuracy gaps are zero on the held-out test, so the observed benefit has no residual accuracy component beyond the designed ambiguity. This does not prove globally completed optimization or perfect posterior calibration. For example, at 100% conflict mean no-ID NLL is .69515 nats versus the exact .69315 floor; mean true-ID NLL is about .000044 versus zero. Small probability/optimization differences remain despite optimal argmax accuracy. Earlier-checkpoint predictions and losses are preserved; final optimality must not be read as instantaneous learning.

## 6. Mechanism diagnostics

**Fixed-input identity intervention:** correct-trained models switch their predicted target when identity flips on 100% of conflicting-message cases, and on 0% of nonconflicting cases, at every supported level and root. The overall switch fraction equals c. `counterfactual_predictions.csv` retains identical message/candidate examples and both supplied identities, target types and neural predicted types. Inverting ID yields exactly 1−c accuracy, consistent with a decoder applying the other learned mapping, not arbitrary identity-dependent noise. The no-conflict control shows no decision benefit or corruption cost.

**Errors:** no-ID and random-ID models make 50% error within conflicting cases and zero within nonconflicting cases. True-ID models make zero in both supported strata. Wrong-ID models make 100% error in conflicting cases and zero elsewhere. At c=0 the conflicting stratum is absent; at c=1 the nonconflicting stratum is absent. These are explicitly undefined/missing, never reported as zero error. Root-wise 8×8 true-type/predicted-type confusion matrices and raw counts support the error analysis. The figure averages normalized matrices within roots; cells are not treated as independent experimental replicates.

**Actual representation inspection:** recomputed final pre/post-FiLM 64-component states for all eight supported messages, under both identities, at fifty correct-trained root/level checkpoints. Stored NPZ vectors are genuine checkpoint computations. All 800 conditioned readout comparisons match the complete model's logits and saved choices. Mean identity-induced L2 distance is approximately 2.5e−7 at zero conflict and 1.72/2.25/2.61/2.82 across the four nonzero levels. This is descriptive and parameterization/scale dependent; the conditioning architecture explicitly permits these differences. We do not infer distinct internal languages or semantic systems from separation, and do not use a visually separated projection as evidence.

## 7. Figures and raw evidence

All six scientific figures use consistent Okabe–Ito condition colors, marker/line redundancy, and a cividis confusion scale. They are saved as PNG plus vector **PDF and SVG**, and were visually inspected. Overlapping curves and invisible uncertainty bands are intentional where all observed values coincide.

1. `identity_benefit`: measured conflict versus paired gain, with exact c/2 reference.
2. `accuracy_conditions`: all four evaluation conditions and no-ID/true-ID optima.
3. `optimality_gaps`: root/level observed accuracy versus exact limits and gap curves.
4. `conflicting_errors`: conflict/nonconflict error breakdown, with missing endpoint strata.
5. `protocol_mapping`: preregistered first root 11, same supported message and decoded target under each protocol/level. Highlighted cells are changed references, not decorations assigned meanings after training.
6. `confusion_matrices`: twenty root-mean confusion panels, four conditions × five levels.

Evidence inventory in the canonical run:

- config.yaml, environment.json, source snapshots/hash manifest; common train/validation/test raw contexts and query arrays.
- `<root>/protocol.npz`, initial.pt and schedule.npz; `<root>/<level>/*-messages.npz`, exact oracles.json including measured conflicts and message frequencies.
- `<root>/<level>/<condition>/steps.csv`, checkpoints and test/validation predictions. **600 model/optimizer checkpoints plus ten initial-state files**, all retained locally.
- metrics.csv; root_effects.csv, root_trends.csv, accuracy/effect summaries and trend_summary.json; bootstrap_indices.npz (10,000 root resamples).
- protocol_mappings.csv, counterfactual_predictions.csv, confusions.csv, identity_switches.csv and its summary; genuine representation vectors/distances plus representation_manifest.json.
- acquisition manifest.json, analysis_manifest.json, verification.json, analysis_verification.json. Independent inference replay verifies **1600 prediction files**, initial tensor equality, per-update frequency balance and all actual conflicts. A separate posterior/bootstrap implementation verifies **50 enumerated limits, 92 root intervals and confusion mass**, plus fifty saved representation arrays. The state probe separately checked 800 actual readouts.

## 8. Limitations and what this explains

The experiment establishes a **sufficient controlled mechanism**: missing partner identity makes particular messages genuinely ambiguous in the constructed candidate distribution, and the trained model's benefit is quantitatively explained by that information difference. It is not proof that the +10.52-point natural E2 gain has the same decomposition. The controlled c is not the earlier M9 overlap-weighted attribute-TV score; that earlier statistic must not be substituted into this bound. Natural messages may be stochastic/context dependent, incomplete, many-to-many or unequal frequency; their candidate contexts may disambiguate conflicts without ID. This task deliberately makes both referents co-occur and keeps codebooks simple and bijective.

The population-optimal benefit rises by construction; its mathematical trend is not a novel empirical discovery. What is measured is whether an actual gradient-trained architecture tracks those limits, whether identity corruptions have the predicted selective effect, and whether an endpoint optimization gap remains. Here it does not on decision accuracy, but probability loss is not exactly optimal. The fixed budget, small support and redundant codewords make this an intentionally tractable mechanism validation, not evidence of general language understanding.

Matched parameter count does not imply identical effective conditional capacity, and balanced contradictory batches make the ambiguous training signal especially clean. The joint root design combines codebook and initialization variability rather than crossing them as separate factors. Test scenes hold out nuisance realizations, not new type combinations/candidate subsets/messages. Only eight of 512 possible length-three messages have positive probability. Four type pairs are fixed; different pair attribute distances can affect learnability, although no terminal accuracy gap appeared here.

This is joint training from scratch, not sequential foreign-only adaptation; it does not isolate parameter overwriting in historical forgetting, and does not test E3/E4. Representation distances are architectural/descriptive. No novelty, publication-readiness or causal claim about natural emergent protocols or human language history is made.

## 9. Reproduction, resource gate and preservation

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests/test_controlled_protocol.py tests/test_partner_receiver.py -q
PYTHONPATH=src .venv/bin/python scripts/m93_controlled.py --pilot
PYTHONPATH=src .venv/bin/python scripts/m93_verify.py <balanced-pilot>
# Check projection.json before the fixed full budget:
PYTHONPATH=src .venv/bin/python scripts/m93_controlled.py
PYTHONPATH=src .venv/bin/python scripts/m93_verify.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m93_analyze.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m93_representations.py <full-run>
PYTHONPATH=src .venv/bin/python scripts/m93_analysis_verify.py <full-run>
```

Every invocation allocates a new directory. Historical checkpoint/data paths are not training inputs and previous artifacts are never rewritten. For source evolution, verification uses the immutable source snapshots associated with each pilot/run; the superseded pilot is retained as engineering evidence, not an additional independent replication. `.pt` files remain local ignored artifacts, following the project's archive convention; preserve the complete run directory alongside committed raw arrays/logs/manifests to reproduce checkpoint-based verification. Historical source outside M9 was originally untracked, so new commits do not retroactively supply an old baseline checkout.

The balanced pilot projected **3.70 CPU minutes and 156.93 MiB**, within predeclared limits of 30 minutes/1 GiB. Actual full training/acquisition took **202.14 seconds (3.37 minutes)** on one CPU thread, no GPU, with 206,549,791 bytes (~196.98 MiB) before derived analyses. The storage extrapolation underestimates full optimizer/log growth but remained well below the cap. Post-run replay/analysis/probes add time and files, reported separately. No budget/seed reduction or final-test tuning occurred. All 150 formal runs completed; the retained IID pilot was superseded solely for finite-frequency control, not neural performance. Font-cache warnings did not prevent vector/bitmap figure generation.

The complete suite passes **91 tests**. Construction tests include a small enumerated toy, full conflict levels, individual decodability, token/message frequency equality, split disjointness and finite-batch identity independence. Formal model/prediction and statistical verifiers pass independently. Config/protocol/code were committed before formal training; the results/report are a separate commit.

## 10. Claim–evidence map and skeptical self-review

- Claim: exact specified conflict and individual decodability. Evidence: direct posterior enumeration and per-root maps, marginals, batch checks. Status: supported for this synthetic distribution.
- Claim: the neural ID gain tracks ambiguity. Evidence: all ten roots' final predictions, .5 [.5,.5] paired trend, zero endpoint accuracy residual to Bayes. Status: supported at five tested levels/budget.
- Claim: the model uses identity for conflicting references. Evidence: fixed-input flips, 400 saved message/candidate counterfactual examples, selective error/confusion behavior and 800 readout checks. Status: supported behaviorally.
- Claim: natural E2 forgetting is uniquely caused by ambiguity. Evidence: none identifying that decomposition. Status: not claimed; requires a natural-protocol conditional-information analysis or further controlled evidence.

Five-dimension self-review: **Contribution:** controlled mechanism validation, not a claimed novel theorem/algorithm. **Clarity:** fixed conflict definition, priors, candidate support, identity corruption and units specified. **Experimental strength:** all ten constructions, equal exposure/capacity, negative controls, exact limits and real checkpoint replay; zero variance honestly retained. **Completeness:** all requested conditions/figures/diagnostics delivered; novel-support, forgetting causation and crossed variance components remain outside scope. **Design soundness:** intentionally synthetic/exhaustive support, redundant messages and matched allocated rather than effective capacity constrain external interpretation. These limits are explicit rather than converted into broad success claims.

## Stop decision

In this controlled setting, endpoint identity gains are explained by protocol ambiguity, without an observed decision-accuracy optimization deficit. Whether the original emergent-protocol E2 gain reflects the same ambiguity, optimization, or both remains an open next research decision. No E3/E4, multi-protocol expansion or Observatory/frontend integration was started.
