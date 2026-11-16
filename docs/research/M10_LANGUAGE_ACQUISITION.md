# M10 — Language contact and acquisition

## Repository audit and protocol (2026-11-16, before implementation)

Inspected AGENTS.md, PROJECT_GOAL.md, M0–M8 modules (agents/data/audit/contact/grounding/feedback/population/mutual), M9 mechanisms runner and report, M9.3 controlled conflict protocol/report and PartnerReceiver. Historical M2 contains ten pair seeds, twenty unique dyad checkpoints at `outputs/m2-cea0c4a9c0e3/pairs.json`. Each checkpoint loads its independently trained Sender and native Receiver via contact.load. Base Receiver30,336 parameters, Sender GRU, vocabulary8 and message length3. No Translator is needed. Historical checkpoint loading is local/trusted; foreign Sender weights never initialize the learner.

Existing grounding.adapt_step is explicitly label-supervised. feedback.sample_action/reward_loss support sampled-action REINFORCE using a detached success bit. PartnerReceiver is a zero-initialized native-compatible two-partner FiLM wrapper. M9 supervised native replay and identity conditioning exist; M9.3 is a synthetic assigned-codebook mechanism check, not a source of emerged protocols. None of these supply an observation-only acquisition environment or per-interaction visibility-typed acquisition log.

Existing simulator.episode_event/forward_trace and Observatory laboratory JSON have provenance and deterministic playback, but current traces primarily replay recorded forward passes and supervised updates. M10 exports separate versioned JSONL without changing these historical schemas or implementing the frontend. Missing: bounded contact environment, observation-only identifiable evidence, reward-only acquisition comparison, matched baselines and full pre/post acquisition traces.

## Identifiability and chosen environment

An isolated message with four exchangeable unfamiliar candidates need not identify its referent; without any protocol prior, relabeling meanings can preserve the observations. We do not infer hidden labels from that setting. Here an explicit, observable episode-group ID promises a stable referent across three successive candidate contexts. Each group draws a six-object pool with six familiar shape/size pairs and independently sampled color/texture, uniformly picks a referent, and draws three distinct distractors from the other five objects per interaction. All objects are real world vectors; order is shuffled. The referent is NOT marked in learner observations. Only the environment and evaluator store it.

After k contexts, candidate intersection is observable. Expected intersection size is `1+5*(3/5)^k`; with three contexts it is2.08, not necessarily a singleton. Conditional on the generated contexts and stable-reference promise the candidate-intersection posterior is uniform: each eligible referent gives the same context likelihood. Some groups identify the exact object; ambiguous groups remain set-valued. Repeated contexts without this promise would be a different estimand. This shared-reference persistence is substantial nonverbal information, explicitly part of this experiment, not unsupervised translation from arbitrary messages. Intersections do not use the message or evaluator label. A no-learning observer receives the same evidence but does not update; test is single-shot, without grouped context evidence.

Observation loss is negative log probability mass assigned to the observed intersection; all-four support gives zero loss. It is a partial-label objective from observable evidence, not cross-entropy on privileged targets. Interaction uses sampled referent and binary correctness with REINFORCE; failure does not reveal the correct alternative. Explicit teaching reveals the target after prediction and uses CE. Frozen no-learning control receives observation-only input and never updates. All conditions start from the same native Receiver and see identical foreign contexts/messages. Default retention comparison includes an explicit25% native teaching replay arm, replacing foreign exposures within an equal1000-interaction total budget. Optional partner conditioning reuses M9's wrapper; identity discloses only native/foreign source. Default comparison uses base architecture for all arms.

Before launching training, enumerate all10 three-distractor subsets of a five-object distractor pool and all1000 triples to verify possible referent sets and singleton probability. Report empirical group intersection sizes separately. Held-out IID panels use corrected target-independent candidate generation. Mixed novel panel includes exactly two held-out shape/size pairs and a uniform target chosen afterward; report familiar/novel targets separately. This avoids the historical target-novelty shortcut.

## Fixed evaluation and resource plan

Ten existing independent founder pairs, AB/BA averaged inside pair for uncertainty; directions/episodes are not replicates. All arms share training seeds and evaluation panels. Initial config:1000 interactions, checkpoints0/100/500/1000,240 corrected IID test,480 mixed-novel test,48 validation; seed namespaces fixed. No-learning, observation, reward-only interaction, explicit teaching, teaching+25% native replay. No ratio/checkpoint selection on test. Pilot: first pair, AB,100 interactions, explicitly separate artifact. Project full runtime from pilot per-interaction and checkpoint costs; stop if >20 CPU minutes or >2048MiB. Full count is not silently reduced.

Checkpoint metrics: native/foreign accuracy, constant-message and independently shuffled-message interventions, novel-target accuracy, average native/foreign accuracy, signed forgetting, paired gain over frozen baseline, coarse AUC and first checkpoint reaching80% (right-censored otherwise). Bootstrap ten pair means,2000 draws; intervals conditional on fixed panels, marginal and unadjusted. Report all per-pair outcomes and failures. Success requires held-out gain; successful coordination is not compositionality, semantic understanding or natural-language acquisition.


## Implementation and reproduction

Added `src/babel/acquisition.py`, the matched runner, independent trace/evaluation verifiers and analysis pipeline. Configuration: `configs/m10_acquisition.yaml`. No Translator, new Sender training, automatic teaching strategy or frontend integration. Source checkpoint hashes and module snapshots are included in each run; the environment/evidence objects, pure feedback objective and Receiver forward boundary are separately testable. Receiver starts at its own native checkpoint; Senders are frozen and their parameter fingerprints and source files are checked after training. The optional identity wrapper is supported and initialization-tested, but not enabled in the primary experiment; no identity-effect conclusion is made from M10.

```sh
PYTHONPATH=src .venv/bin/pytest -q
PYTHONPATH=src .venv/bin/python scripts/m10_acquire.py --pilot --output experiments/m10/pilot-NEW
# Inspect pilot-NEW/projection.json before full run.
PYTHONPATH=src .venv/bin/python scripts/m10_acquire.py --output experiments/m10/run-NEW
MPLCONFIGDIR=/tmp/babel-m10-mpl PYTHONPATH=src .venv/bin/python scripts/m10_analyze.py experiments/m10/run-NEW
PYTHONPATH=src .venv/bin/python scripts/m10_verify.py experiments/m10/run-NEW
PYTHONPATH=src .venv/bin/python scripts/m10_verify_evaluation.py experiments/m10/run-NEW
npm --prefix observatory test
```

Output directories must be new; existing artifacts cannot be overwritten by the runner. To replay exact intermediate weights, the verifier starts from each initial checkpoint and reproduces sampled actions, objectives and updates entirely from the saved observations/condition-appropriate feedback. Checkpoint evaluation is recomputed independently using the original frozen Sender and saved Receiver; labels appear only at evaluation/scoring. See [trace schema](M10_TRACE_SCHEMA.md) for privacy boundaries, checkpoint resolution and deterministic playback.

Pilot `experiments/m10/pilot-20261116`: one pair, AB,100 interactions per arm,1.15 seconds; projected full cost1.63 CPU minutes and745MiB under the predeclared20-minute/2048MiB bounds. Canonical full run `experiments/m10/run-20261116`: ten pairs, both directions, five arms,1000 interactions each (100,000 interactions;80,000 optimizer steps),105.86 seconds and approximately243.5MiB before derived analysis. The no-learning arm performs no updates. Resource projections were conservative; no seeds, arms or evaluation panels were removed. Total numerical replay and independent evaluation verification are additional CPU work outside training timing.

## Results

All numbers below are real held-out test outcomes, averaged AB/BA within each of ten independent founder pairs. Percentages, mean [95% pair-bootstrap interval]. The initial pooled native accuracy is99.10%; initial foreign accuracy20.60%, below the25% random-choice expectation. Individual pair means span6.88%–37.71% at first contact; not every direction is necessarily below chance.

| Condition | Foreign comprehension | Native retention | Signed forgetting (pp) | Foreign gain over frozen (pp) |
|---|---:|---:|---:|---:|
| frozen | 20.60 [14.25, 27.21] | 99.10 [97.77, 100.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| observation | 97.81 [95.29, 99.96] | 40.19 [30.92, 49.06] | 58.92 [48.90, 68.29] | 77.21 [69.21, 85.19] |
| interaction | 70.73 [63.29, 78.65] | 50.40 [41.12, 59.25] | 48.71 [39.19, 59.00] | 50.13 [39.75, 60.88] |
| teaching | 98.96 [97.46, 100.00] | 43.27 [34.33, 52.38] | 55.83 [46.31, 66.00] | 78.35 [70.65, 85.04] |
| teaching_replay25 | 96.23 [94.56, 97.94] | 74.48 [67.23, 80.13] | 24.62 [18.21, 32.19] | 75.62 [68.00, 82.71] |

The observation-only gain is conditional on a strong, explicitly observable stable-referent promise across changing contexts. It is NOT arbitrary message learning without grounding or feedback in the broad sense: persistent shared reference supplies set-valued nonverbal supervision. Its high familiar-combination performance does not imply that ungrouped ambiguous observations are identifiable. Information comes from context intersections, while the network learns to associate messages and object features across groups. The first context alone supplies an all-four mask and zero loss; subsequent masks are computed without the private target index. Unresolved ambiguity is never resolved by consulting the evaluator.

Reward-only interaction improves foreign comprehension by50.12pp [39.75,60.88] over the same frozen native initialization and matched test examples, using only sampled choice and binary success in its update. It is less sample-efficient here than teaching/observation: mean coarse-grid foreign AUC is0.571 versus0.884 teaching and0.793 observation. Only3/10 pair means reach80% by the final checkpoint under interaction, versus10/10 observation/teaching/replay. Individual reward-condition pair means end at57.92%–92.71%; seven pairs failing the80% grid threshold remain in all estimates. These coarse checkpoints do not identify exact threshold crossing times, and the number of observed scenes is not equivalent to the amount of supervision across conditions.

The native replay arm uses250 native teaching interactions and750 foreign teaching interactions, replacing rather than adding presentations. Final native74.48% is better than teaching-only43.27%, but foreign96.23% is below teaching-only98.96%. The paired native gain is31.21pp [25.17,37.63] and paired foreign difference is−2.73pp [−4.21,−1.38] (paired_contrasts.csv); this is a retention/exposure tradeoff, not an optimized replay ratio or a claim that forgetting is solved. The two non-replay acquisition objectives also show severe native loss. M9's prior positive identity result is contextual background, not evidence for an unrun M10 identity treatment.

### Communication dependence and unseen combinations

| Condition | Foreign normal IID | Shuffled-message IID | Constant-message IID | Novel-target accuracy in mixed panel |
|---|---:|---:|---:|---:|
| frozen | 20.60 | 24.65 | 24.81 | 17.89 |
| observation | 97.81 | 24.62 | 24.62 | 19.49 |
| interaction | 70.73 | 25.17 | 24.52 | 19.33 |
| teaching | 98.96 | 24.67 | 24.52 | 19.47 |
| teaching_replay25 | 96.23 | 24.65 | 24.69 | 26.10 |

All control intervals and per-pair strata are in control_summary.csv/per_pair_controls.csv. Constant tokens and message shuffling are same-checkpoint inference interventions, not separately retrained no-message baselines. The expected no-information accuracy is25% under the uniform target construction; empirical control rates fluctuate. Strong foreign IID gains vanish when message–referent association is disrupted. Novel-target performance remains poor (~19% without replay;26% with replay), so the study does not establish compositionality or robust acquisition of unseen concepts. The mixed panel's roughly58% pooled score must not be misreported as novel-target success: familiar targets remain much easier.

![Native and foreign acquisition curves](../../experiments/m10/run-20261116/learning_curves.png)

Curves connect only four measured checkpoints. Bands are marginal pair-bootstrap intervals, conditional on shared fixed evaluation panels, historical founder selection, one interaction seed per direction and this environment. No multiple-comparison correction; use the raw per-pair data for alternative analyses. Independently randomized training roots/replicated panels would be required for broader uncertainty claims.

## Verification and scientific audit

- 95 Python tests pass, including4 new acquisition tests for deterministic contexts, restricted observations, exact feedback, observable evidence, objectives, frozen Sender, actual Receiver updates and identity initialization. An initial historical SSE test required local-loopback permission; the entire suite passed after rerunning with that permission. No test was skipped or weakened.
- 39 existing frontend tests pass; Observatory source/data and frontend assets were not modified.
- 100,000 complete trace records replay exactly, including action RNG, before/after model fingerprints, loss and probabilities;12,000 evaluation metric rows reconcile. The no-learning Receiver remains bit-identical.
- 7,200 checkpoint/control prediction arrays are reproduced exactly from20 original Sender checkpoints and saved Receiver states. Sources.json hashes remain unchanged; no M0–M9.3 checkpoints/results were overwritten.
- Manifest hashes protect all original run artifacts; analysis files carry a separate analysis manifest. Complete traces/checkpoints/NPZ files stay locally under the canonical run, with a Git index/archive policy so large binaries are not silently committed. Small raw metric CSVs, per-pair outcomes and figures are committed alongside code and source hashes.

Audit of confounds/limits: (1) stable-reference group IDs carry real information and are required for this observation objective; (2) sampled-action credit assignment is noisy and poor reward outcomes need not imply absent information; (3) same scene budgets do not equalize supervision, foreign exposure under replay or effective independence of three grouped scenes; (4) independent panels share finite categorical support and exact training-context bytes are excluded, but the novel stratum probes unseen shape/size combinations rather than entirely new attributes; (5) alternate tensor displays are not neural trajectories; (6) all labels in exported evaluator/prediction records are privileged and must remain outside runtime observations; (7) checkpoints are sparse, while every pre/post probability is recorded; exact recovery requires deterministic replay; (8) no success implies natural-language acquisition, semantic understanding or human language history.

M10's bounded success criterion is met: independently initialized native learners improve held-out foreign comprehension without a predefined bilingual dictionary. Native retention and generalization remain substantive failures to address in later work. Stopped after acquisition engine, evaluation and visualization trace interface; no automatic teaching, convergence, cultural extensions or frontend redesign.
