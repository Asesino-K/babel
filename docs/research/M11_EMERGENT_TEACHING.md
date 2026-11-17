# M11 — Emergent Teaching

## Protocol recorded before valid pilot

Scope: example selection, not a Translator, new language model, multi-generation transmission or frontend redesign. Genuine foreign messages come from frozen learned M2 Senders. M10 and M9 outputs remain read-only.

M10 report and acquisition/Observatory implementation inspected: M10 acquisition often preserves insufficient native comprehension to justify assuming bilingual competence. Use M9 id_correct final checkpoints as explicitly partner-conditioned, replay-trained controlled teacher candidates. This is a different teacher architecture/information condition, not an M10 result. Independently require native AND foreign accuracy≥.90 on480 dedicated qualification scenes before inclusion. All ten founder pairs are audited, exclusions retained. No test-based teacher selection.

Ten founders are unique independent dyads. Use AB direction only, prespecified. The first six founder pairs train a shared teaching policy; final four are the primary unseen-student transfer panel. Seen students remain descriptive. Eligibility can reduce these counts and will be disclosed, never replaced. Inference resamples founder pairs, not episodes or students from one founder. Small unseen sample and teacher qualification conditioning limit claims.

Teacher has a frozen bilingual Receiver; it labels demonstrations using its own foreign-protocol prediction, not private pool ground truth. Its labels may be wrong. Environment provides a genuine Sender message and candidate set; only the student optimizer updates student parameters. Teacher policy cannot access final evaluation labels/results, student IDs, seed, target indices or embeddings. Student predictions precede demonstration feedback. A fresh copy of the same native checkpoint initializes every strategy. Teacher/source fingerprints must remain unchanged.

T0 uniform random, T1 empirical training-pool message frequency, T2 maximum observed normalized student entropy, T3 bounded neural contextual selection policy with REINFORCE. Inputs: candidate entropy, frequency, repetition count, progress and previous teacher-agreement feedback. All arms receive identical8-scene query slates per step and identical uncertainty query budgets. T0_information deliberately ignores these same information fields and must reproduce T0 exactly. No hidden accuracy estimates enter uncertainty. Student feedback is agreement with the teacher's demonstrated referent, not private evaluator correctness.

T3 meta-training resets students each episode and rewards foreign validation gain after the fixed teaching budget; validation labels enter a detached optimizer reward, never policy forward inputs. Test/novel panels never provide reward or model selection. One fixed policy, no test tuning. This is machine teaching by selecting demonstrations, not learned symbol meanings or autonomous natural-language pedagogy.

Matched total64 demonstrations and64 student Adam steps per condition, lr.001, identical initial checkpoints and pool distributions, no extra native replay. Retention loss remains measured, not assumed solved. Candidate queries are additional information and computational work, matched across strategies and separate from teaching budget. Meta-training costs are additional and reported separately. Twelve policy episodes per eligible training founder, no early stopping. Policy lr.01. Frozen policy at evaluation.

Qualification480, teaching pool120, reward-validation72, final IID240, mixed-novel480; separate seeds. Independent finite pools are deterministic and test sets fixed. Exact scene-disjointness will be verified. Novel panel reports novel-target stratum separately because pooled accuracy can conceal shortcut use.

Pilot: one founder,16 demonstrations/arm,2 policy episodes. Preliminary estimate from M10's CPU implementation suggests under a minute for pilot and minutes for the bounded full run; measure actual pilot and use conservative projection before launch. Stop if projected full CPU>20minutes or storage>2048MiB. Pilot failure means diagnosing the cause, not increasing compute. Initial pilot failed before training due panel divisibility; saved failed status. Input sizes were corrected to valid multiples of24 before the first valid pilot, with the correction announced.

Trace schema babel-teaching-v1 is additive: separate JSONL, no M10 schema mutation. Includes hashed teacher/student identity for provenance only, slate observations, decision, message, scene, student pre/post beliefs, post-choice teacher demonstration, update fingerprints and losses. Held-out metrics are separate evaluation records and never policy inputs. Reproduction script and source hashes accompany runs.

## Status
Completed through M11 training, evaluation, diagnostics and trace generation; results and limitations follow below. No M12 or frontend work started.

Before formal run: add two diagnostic frozen-policy ablations under the same budget. T3_no_history removes repetition/progress/previous agreement, retaining uncertainty/frequency. T3_static retains only empirical message frequency. Compare T3 with these interventions to separate history dependence and current uncertainty use from selecting easy/common examples. These are supplemental conditions, not extra training or tuned policies. Save held-out curves at0/1/half/final budget; AUC and first observed80% crossing are coarse-grid, right-censored metrics. Pilot before this extension completed in0.86s; conservative full estimate3.45minutes plus bounded ablation/evaluation work, below20minutes. A test failure compared different strategy-name metadata literally; corrected it to compare all substantive events and exact final weights.

## Completed run and teacher audit

Canonical new archive: `experiments/m11/run-20261117`. Actual run time11.44s (CPU single-thread),59.28MiB before derived figures. The conservative final pilot projection was3.99minutes/245.92MiB, below the20minute/2048MiB gate. No budget or pair count was reduced after observing outcomes. Final pilot `pilot-20261117-qualified` replays all7 student conditions exactly. Earlier pilot directories preserve the input-validation failure and intermediate implementation checks. No M10 training repeated.

All40 M10 final AB candidate checkpoints (four acquisition arms ×ten founders) were independently evaluated on the new480-scene qualification panel; none met the prespecified90% native AND foreign threshold. M9 id_correct candidates:9/10 pass; seed83 has89.17% native and100% foreign and is excluded, with no replacement or relaxed threshold. Seeds11/23/37/41/53/67 train the policy; seeds79/97/109 are unseen students. Thus primary transfer inference has **only three independent founder pairs**, not four or63 student runs. Seed23's native qualification accuracy is92.08%; other eligible native/foreign scores are100%. Qualification is task-specific familiar-support comprehension, not general semantic bilingualism.

Meta-policy training:12 episodes×6 founders×64 interactions=4608 student updates,72 teacher-policy updates. Evaluation:9 founders×7 conditions×64=4032 student updates. Teacher selection is limited to8 proposed scenes per step from a120-scene teaching pool; all conditions query the same slate construction and entropy information. Each strategy's initial learner checkpoint is identical within pair. No native replay is added to this M11 comparison; retention is an outcome. Strategies T3_no_history/T3_static are fixed-policy diagnostic interventions, not retrained models.

## Held-out findings

Primary panel: three unseen students, percentages averaged across founders,64 demonstrations/steps per strategy. Numbers are actual saved evaluation results. IID foreign initial22.36%, native initial100%.

| Strategy | Foreign | Native | Novel-target | Foreign AUC | Example diversity |
|---|---:|---:|---:|---:|---:|
| T0 random |74.31|58.19|13.21|.5073|.7656|
| T1 frequency |72.92|56.81|13.96|.5011|.7500|
| T2 uncertainty |75.28|56.25|13.96|.5152|.7031|
| T3 learned |74.31|56.39|12.46|.5066|.7656|
| T3 no-history |74.31|56.39|12.46|.5066|.7708|
| T3 static |74.31|58.19|13.21|.5073|.7656|

T0_information equals T0 exactly on all evaluation metrics and final model parameters, confirming matched query information does not accidentally change the random strategy. Diversity is distinct pool examples divided by64; it is not a semantic coverage score.

Paired T3 foreign gain versus random: **0.00pp**,95% pair-bootstrap[−0.42,+0.42]pp. Versus frequency:+1.39pp[0.00,+4.17]; versus uncertainty:−0.97pp[−5.00,+2.92]. T3 native difference versus random:−1.81pp[−3.75,−0.42]. Native forgetting averages43.61pp for T3 versus41.81pp random. The learned policy does not demonstrate superior unfamiliar-student comprehension or retention under this fixed budget. With three pairs, percentile bootstrap tails are very discrete and cannot support robust population-level significance claims. Intervals are marginal, conditional on these panels, trained policy, qualified teachers and historical founders; they omit uncertainty from resampling teacher-policy training itself.

Seen-student foreign means: T0 60.97%,T1 62.29%,T2 68.06%,T3 61.67%. T3 has a small seen mean gain over random but is below the uncertainty heuristic; seen results are not transfer evidence. All nine qualified-pair T3−T0 foreign difference is+0.46pp[−0.42,+1.39], conditional/descriptive because six students helped train the shared policy. Raw per-founder values, all paired effects and standard deviations are in outcomes.csv,contrasts.csv,summary.csv. Individual episodes never enter bootstrap replication.

## Mechanism diagnostics

1. **Early/late choices:** across nine founders, T3 mean selected-example difficulty1−p(true target) decreases from.6720 early to.4252 late; selected-example success rises32.99%→60.07%. Random has a similar shift(.6789→.4234 and32.64%→60.07%). These are current-learner difficulty measures, so falling difficulty can reflect student learning rather than a teacher curriculum. Retrospective pool truth used here never enters teaching.
2. **After mistakes:** pooled T3 selected entropy is.2244 after a teacher-disagreement mistake versus.2474 otherwise; difficulty is.5947 versus.4967 and example switching98.69% versus95.94%. These are descriptive conditional associations confounded by learning stage and student, not causal evidence that mistakes trigger a useful teaching response. Pair-level versions are retained in after_mistakes.csv.
3. **History intervention:** on unseen students, removing recorded history leaves foreign and native endpoint accuracy unchanged. Removing uncertainty too makes T3 nearly random; it does not lower foreign mean. This bounded experiment provides no evidence of useful history-sensitive teaching. The policy parameters do change during meta-training (initial/final fingerprints differ), which is insufficient evidence of pedagogical competence.
4. **Generalization:** T3 familiar-support foreign accuracy74.31% does not transfer to novel-target support(12.46%). The mixed panel separately reports novel targets; aggregate mixed accuracy cannot establish generalization. Test scenes and candidate configurations are fresh and scene-disjoint, but shape/size combinations are a stronger unsolved shift. Teacher qualification covered familiar support only.
5. **Demonstration fidelity:** all4032 selected evaluation demonstrations match evaluator truth retrospectively. That is an observed property of selected examples, not a policy privilege or guaranteed future teacher accuracy. Teachers use their own predictions; the framework permits mistaken teaching.
6. **Efficiency and stability:** coarse learning curves at0/1/32/64, per-pair AUC and80%-crossing censoring are saved. Only one optimization/action seed per founder is studied; no across-seed teaching-stability claim is made. Variability is between founder/student pairs and the unseen sample is small.

**Answer to M11:** learned selection can be optimized through student validation gains and run with bounded information, but this policy does not outperform simpler strategies on unseen students. Effective emergent teaching is not established. Do not increase compute or proceed to M12 automatically.

## Trace, evaluation and reproducibility

Each `PAIR/STRATEGY/teaching.jsonl` contains the teacher's frozen identity hash, student's native initialization hash, selected pool index and slate, actual learned token IDs, candidate objects, policy input features and selected action, student guess and pre-update belief, released teacher demonstration, agreement feedback, optimizer loss and before/after hashes. Each `student.pt` includes initial/final student weights, optimizer, seed and intermediate checkpoints. `policy.pt` saves the shared policy, optimizer and training-founder membership. `learning_curve.json`, `evaluation.json` and `predictions.npz` are evaluator-only records. They are never policy-forward inputs. IDs/seed appear in provenance, not feature vectors. M10 traces are not changed or repurposed; new consumers can discriminate the additive `babel-teaching-v1` schema.

Reproduction (use NEW output directories):

```sh
PYTHONPATH=src .venv/bin/pytest -q
PYTHONPATH=src .venv/bin/python scripts/m11_teach.py --pilot --output experiments/m11/pilot-NEW
# Read projection.json; stop above20 CPU minutes or2048MiB.
PYTHONPATH=src .venv/bin/python scripts/m11_teach.py --output experiments/m11/run-NEW
MPLCONFIGDIR=/tmp/babel-m11-mpl PYTHONPATH=src .venv/bin/python scripts/m11_analyze.py experiments/m11/run-NEW
PYTHONPATH=src .venv/bin/python scripts/m11_verify.py experiments/m11/run-NEW
npm --prefix observatory test
```

Independent verifier recreates all4032 student updates from recorded visible inputs/post-choice demonstrations, matches all final tensors exactly, recomputes native/foreign/novel prediction arrays from the actual frozen Senders and final models, checks evaluator panels are disjoint and source/checkpoint hashes unchanged. Tests cover visibility, lack of private target access, checkpoint isolation, matched budgets, policy updates, ablation inputs, deterministic replay and unchanged M10 observation/loss behavior. Full Python suite and existing frontend tests must pass; sandbox loopback restrictions require running the pre-existing HTTP test outside that restriction. No frontend code is changed.

Figures: learning.png/pdf (all9 qualified founders, descriptive checkpoint means), selection.png/pdf (descriptive selection dynamics), retention.png (unseen per-pair endpoints). Curves connect recorded checkpoints only, not unobserved intermediate evaluation. Raw results remain alongside these figures.

## Limitations and stopping point

A tiny five-feature policy,12 short meta-episodes/founder and64-example teaching budgets test one bounded teaching design. The one global meta-policy is shared across teachers, not nine independently learned pedagogies. Frequency uses empirical pool frequencies; uncertainty exposes counterfactual queries on a matched slate. Successful active demonstration selection need not imply a teacher's own semantic understanding. Partner-conditioned M9 teachers have privileged source identity for comprehension, and their qualification/same-founder student initialization limit external validity. Native forgetting, novel-support failure, teacher/policy sampling uncertainty, fixed founder partition and three unseen students prevent broad conclusions. No human-language, cultural-law, multi-generation or general bilingualism claim follows. M11 stops at training/evaluation/analysis/traces; M12, new architectures and frontend work are not started.

## Final verification and commits

Final full test results:104 Python tests pass,45 existing frontend tests pass. Independent exact replay and forward evaluation pass for all63 student runs. The only original full-suite failure was the pre-existing loopback-server test denied by sandbox binding; the full suite passed with that required local permission. Environment/library versions, deterministic settings and module hashes are saved in environment.json; artifact_manifest.json verifies all formal-run files. Implementation/protocol commit:6e5bc29. Raw results/analysis commit:595cd66. Final provenance/test receipt is a separate documentation commit. Historical research artifacts remain untouched, and no frontend or M12 work was undertaken.
