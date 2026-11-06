# M9 Stage 1 — protocol interference

Status: audit and first-stage analysis completed; M9 as a whole remains incomplete. Canonical new run: `experiments/m9/protocol_interference/run-936f8dc170`. This is new analysis of existing independent founders, not new founder training or a causal forgetting experiment.

## Design and information access

All ten independent M2 pairs were included. Each pair supplies two directions, averaged within pair for inference. New calibration and held-out test panels each contain 2,400 familiar-pair × target-position-balanced episodes, with raw arrays saved and complete episodes disjoint. Both Senders receive exactly the same target observations. Same-object message agreement is distinct from marginal distribution overlap. Primary association and split/sample budgets were declared in M9_PREREGISTRATION.md before formal results.

Deployed Senders are deterministic and cannot see candidate sets. Separate train-mode Gumbel diagnostics retain eight sampled messages for each of 256 fixed test objects/population, with explicit seeds; the weights never update. Their sampled conditional entropy is a small-sample downward-biased acquisition-policy diagnostic, not uncertainty in the greedy deployed language. All conditional distributions allow one message to describe multiple attribute categories and multiple messages to describe one category. No single dictionary meaning is imposed.

Attribute T is the six familiar shape-size pairs, represented in the nine-pair schema. Continuous color/texture are not exhaustively identified by T. Complete-message conflict is sum_m min(P_A(m),P_B(m)) × TV(P_A(T|m),P_B(T|m)). Zero conflict for disjoint vocabularies does not mean compatibility: it means no shared-message mass on which this particular conflict statistic operates. Candidate context may resolve some same-message ambiguity. This score is not a lower bound on unavoidable task error.

## Actual results

Pair bootstrap, 10,000 draws; directions/episodes are not independent replicates. Intervals condition on fixed calibration/test panels and the selected historical founders; they do not separately quantify object-panel resampling uncertainty.

| Diagnostic | Pair mean | SD | 95% pair-bootstrap CI |
|---|---:|---:|---:|
| Shared-target complete-message agreement | .02771 | .05990 | [.00000, .06667] |
| Marginal complete-message overlap | .38246 | .21798 | [.25229, .50621] |
| Overlap-weighted attribute conflict | .35752 | .21420 | [.23124, .48402] |
| Message-distribution JS divergence (bits) | .59694 | .22617 | [.46909, .73588] |
| Historical native loss (accuracy fraction) | .56660 | .15197 | [.48092, .65548] |

New held-out panel AA accuracy = 100%, BB = 98.20%, AB = 22.82%, BA = 20.61%. These differ from historical panels and are never substituted into historical claims. `pairs.csv` includes each pair's message entropy, H(M|T), plug-in I(M;T), own/cross attribute-decoder accuracy and unseen-message rates. These plug-in information estimates concern coarse T, are finite-sample biased and do not establish compositionality. The attribute lookup decoder fits only calibration counts; unseen messages fall back to the calibration majority attribute, with explicit unseen rates. Its target-class accuracy is not four-candidate referential accuracy.

`shared_message_attributes.csv` retains all empirical conditional frequencies for messages shared by A/B. Full object arrays, per-population token tables, new task predictions and Gumbel samples are retained. Inspect distributions rather than interpreting the highest-frequency attribute as a fixed lexical meaning.

## Conflict versus retention loss

Predeclared pair-level Pearson r = **.60154**, percentile-bootstrap 95% interval **[−.41783, .93291]**. None of 10,000 resamples was degenerate; the analysis function handles constant resamples explicitly. Leave-one-pair-out estimates range from .39183 to .82475. The interval is wide and includes zero. These data do not establish a stable predictive relationship, let alone that protocol conflict causes forgetting. The coarse score, ten independent pairs, shared architecture and initial protocol quality are relevant limitations. No confound-adjusted causal model or multiplicity-adjusted claim is made. Exploratory Spearman analysis was not executed; it is not silently reported as completed.

## Historical reproduction

Reloaded original Senders and adapted C2 Receivers for twenty directions at budgets 0/50/200/1000/5000; all **200 saved native/foreign prediction tables** match recomputed labels, token messages and predictions exactly. Initial C2 Receiver weights equal original M2 Receiver weights. Recomputed per-direction accuracies match stored metrics within 1e-7. Sources/checkpoints are hash-identical before/after.

Same-panel pair means: native before 99.09792%, foreign before 21.28333%, foreign after 99.08958%, native after 42.43750%. This independently reproduces the supplied rounded references. Only C2 native/foreign paths were replayed here; it is not a new replay of every M3.1 control/novel condition or full training trajectory. C0 equivalence follows unchanged original weights and historical no-contact construction; saved C0 prediction tables were not separately replayed in this run.

## Failures, resources and provenance

The first engineering pilot failed before model analysis: adjacent calibration/test seeds overlapped because balanced rejection sampling increments the seed internally. It remains in its failed directory. The disclosed correction separates namespaces by one million; subsequent one-pair pilot and all-pair run pass disjointness assertions. No population was dropped and no outcome was available at the correction.

The successful one-pair pilot took .92 seconds on one CPU thread; the complete run's actual time is in status.json. No GPU, new training or checkpoint copies were needed. Run data, configs, software versions, raw outputs and acquisition/analysis manifests are retained. Source hashes verify original files remained unchanged. M9 commits intentionally contain only M9 work; the older repository had no baseline commit, so complete reproducibility still requires the historical workspace/artifacts.

## Related work and boundary

[Kirkpatrick et al., 2017](https://doi.org/10.1073/pnas.1611835114) study continual learning with parameter protection. [Lopez-Paz & Ranzato, 2017](https://arxiv.org/abs/1706.08840) introduce Gradient Episodic Memory. They motivate parameter/replay/gradient controls; they do not establish BABEL's mechanism. No novelty or publication-readiness claim is made.

## Reproduction

```sh
PYTHONPATH=src .venv/bin/python scripts/m9_stage1.py --pilot
PYTHONPATH=src .venv/bin/python scripts/m9_stage1.py
PYTHONPATH=src .venv/bin/python scripts/m9_stage1_analyze.py <new-run>
PYTHONPATH=src .venv/bin/python scripts/m9_stage1_verify.py <new-run>
```

Fresh execution allocates a new run directory. `stage1.png`/`.pdf` show pair-level association and historical checkpoint means; connecting lines do not assert unrecorded intermediate states. Stage 2 interventions, Stage 3 candidate-conditioned ambiguity estimation, Stage 4 three-population learning, and the M9 Observatory/final report remain pending. The existing animation and public site are unchanged by Stage 1.
