# BABEL3.0 Milestone A — compositional communication

## Audit and protocol before full run
Existing objects: scalar color[0,1], shape/size/texture each3 categories;10-dimensional encoding. Existing GRU Sender accepts configurable input_dim, hard Gumbel-Softmax training and greedy discrete evaluation; Receiver scores candidate MLP embeddings against GRU message state. Old arrays have no coordinates or relations. Historical novel-combination failures are not solved by changing the world. M0–M11 weights/artifacts and Observatory schemas remain untouched; new schema babel-compositional-v1 is additive, evaluator semantics never become model inputs.

New scene consists of ordered subject/anchor roles, each with4 attributes plus2 coordinates. Shared role order is an inductive bias.24 numerical input dimensions: subject10,anchor10,coordinates4. L1 reveals only subject shape,3 distinct-shape candidates (chance1/3). L2 reveals subject attributes,4 candidates. L3 reveals both objects and positions,4 candidate scenes. Sender sees only the selected candidate observation, no target index or other candidates. Receiver sees candidate numerical observations and discrete tokens. Semantic structures are retrospective evaluator descriptions, not text inputs. Target is sampled uniformly after candidate generation. All candidates in each evaluation panel belong to the same novelty category, preventing target novelty from revealing its index.

Held-out attribute class: subject shape=size; relation holdout: same subject/anchor shape with right_of. Familiar excludes both, attribute split includes attribute novelty only, relation split includes relation novelty only. Separate train/validation/IID seeds. All candidates, not just targets, obey split constraints. Coordinates continuous with horizontal gap≥.2 ensure left/right are unambiguous; no vertical relation claim. Every observation has a finite distinct feature representation; ordered candidates are permuted implicitly by iid sampling before uniform target choice. Scene identifiers never enter models.

Important limitation: random candidate attributes may suffice without spatial relations. This is an expanded scene-description baseline, not a minimal-pair relation understanding test. A Receiver no_spatial intervention zeros coordinate inputs to test spatial dependence; low sensitivity invalidates claims of relation use. Continuous colors allow instance matching and do not enforce a factorized symbolic code. Successful task accuracy is not proof of composition.

Five independent seeds11/23/37/41/53. Equal900 updates×64 examples for simple L1, direct L3 and curriculum L1→L2→L3 (300 updates each). All share24-dimensional architecture, hidden64,vocab16,length3,Adam.001. Simple task has3 candidates and different information so its raw score is context, not a fair4-way compositional effect estimate. Curriculum/direct is the primary matched-budget comparison; final-L3 exposure differs intentionally. Validation selects best checkpoint, ties earliest; no test tuning. Independent initialization streams preserved. Checkpoints save model/optimizer/config. Dataset seeds reproducible from seed/split/level. Message ablations replace a position with token0, a channel intervention rather than a retrained baseline. No-message constant token intervention may be out-of-distribution; shuffled messages provide a second dependence check.

Pilot first seed90 updates/arm completed3.89s; projected full3.24 CPU minutes, below20minutes. No convergence assumption or tuning based on held-out outcomes. Tests passed before full run. Full run reports seed variability and2000-draw bootstrap intervals, no episode replication or significance claims with only5 seeds. Future society/contact/frontend/Transformer work is excluded.

## Actual results and interpretation

Canonical archive experiments/v3a/run-20261126. Full training38.12seconds,15 runs across5 independent seeds. Existing historical checkpoints are not retrained or overwritten. This baseline is newly trained using the original GRU architecture at24 input dimensions; historical M0–M11 weights are scientifically incompatible with the changed feature schema and therefore not silently loaded. Existing simple historical outcomes remain contextual only.

Mean normal accuracy: simple L1 IID100%(3-way), direct L3 IID81.29%,attribute holdout45.82%,relation holdout81.09%; curriculum IID77.42%,attribute37.54%,relation78.91%. No-message and independently shuffled-message outcomes stay near25% on expanded tasks and33.3% on simple tasks. Messages causally contribute to the referential task, not necessarily composition.

Direct no-spatial Receiver scores: IID79.57%,attribute45.70%,relation79.61%; curriculum corresponding77.54%,37.50%,77.85%. Most relation-holdout success survives spatial ablation. Therefore this study **does not establish relation composition**, even though familiar-distribution communication succeeds. Attribute generalization is substantially below IID. Curriculum is not an automatic improvement; paired seed differences and95% bootstrap intervals are stored in paired_curriculum.json. All per-seed results and marginal intervals are preserved in metrics.csv and summary.json, including failed examples. Only5 seeds and fixed panels limit inference.

A post-training exploratory relation-only counterfactual probe is saved separately: paired candidate scenes share every attribute but swap subject/anchor positions. It uses2-way chance50%, not the4-way main task, and can cross the prescribed held-out relation support. No model is retrained or tuned using the probe. Its purpose is diagnosing the shortcut, not improving reported main accuracy. This was added after seeing the spatial-ablation result and is not a preregistered primary endpoint.

Protocol diagnostics: saved actual message frequency tables, token-position counts, unique-message counts, per-position constant-token interventions, numerical-feature/message Hamming-distance Spearman correlations over first128 held-out examples, and failure_cases.json. The numerical semantic-distance proxy treats continuous feature inequality as a dimension-level mismatch and is strongly affected by color/coordinates; it is exploratory and not a validated semantic compositionality score. Position effects establish reliance, not a word/attribute assignment. No token meanings are hardcoded.

## Reproduction and validation

```sh
PYTHONPATH=src .venv/bin/python scripts/v3_compositional.py --pilot --output experiments/v3a/pilot-NEW
# Inspect status.json runtime projection before scaling.
PYTHONPATH=src .venv/bin/python scripts/v3_compositional.py --output experiments/v3a/run-NEW
MPLCONFIGDIR=/tmp/v3-mpl PYTHONPATH=src .venv/bin/python scripts/v3_analyze.py experiments/v3a/run-NEW
PYTHONPATH=src .venv/bin/python scripts/v3_relation_probe.py experiments/v3a/run-NEW
PYTHONPATH=src .venv/bin/pytest -q
```

Four new tests exercise split admissibility, relation signs, scene disjointness, model numerical observations without labels, discrete message generation, candidate scores, deterministic forward evaluation, exact checkpoint loading and solvable3-way L1. Full suite108 tests passes (including all historical tests). Independent analysis reloads every selected checkpoint, regenerates split arrays and exactly matches all recorded normal messages/probabilities/labels. No frontend changes. All semantic structures in trace exports are explicitly evaluator-only.24 inspection records per split are bounded excerpts; NPZ files preserve complete panels. Checkpoint path, category, scene, message, decision and full candidate probabilities are traceable.

## Limitations and milestone boundary

This is a functioning richer scene-description baseline with negative compositional evidence, not a solution to compositional communication. Random candidate construction fails to force relation use; the no-spatial and counterfactual probes make that limitation observable. Unseen combination classes change joint support while preserving individual primitives, but are not a universal compositional benchmark. L1 differs in candidate count, curriculum/direct differ in final-level exposure, and exact matching of continuous attributes can offer shortcuts. A next scientific design should enforce attribute-matched spatial distractors throughout training and test under a preregistered support-balanced scheme. That is a new experiment, not an outcome to retrofit here. Stop at Milestone A infrastructure and these evaluations; no society, contact, transmission, frontend or Transformer implementation.

Relation-only diagnostic means: direct47.73%,curriculum51.02%, against50% chance. These results support the shortcut concern and provide no evidence of reliable spatial reference. Paired curriculum−direct effects: IID−3.87pp[−6.37,−1.40],attribute−8.28pp[−19.77,+4.88],relation−2.19pp[−5.16,+.78]. Marginal descriptive bootstrap intervals, no corrected significance claim.
