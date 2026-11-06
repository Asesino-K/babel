# M9.3 controlled conflict — preregistered design, 2026-11-06

Historical E2 source metrics and all 795 old statistical intervals rechecked through a read-only version of the existing numerical checker; its historical writer was suppressed, no historical file changed. Transcript: experiments/m9/controlled_conflict/historical_review.txt. References 99.08% native, 99.11% foreign, +10.52 pp [6.68,14.46] reproduce. They are not new outcome targets.

## Operational conflict and object distribution

Eight types T=3×shape+size, T=0..7 (omit only (2,2)); continuous color Uniform[0,1] and texture Uniform{0,1,2} are independent nuisance attributes. Full existing ten-feature encoding. Fixed type pairs {0,1},{2,3},{4,5},{6,7}. Select two pairs uniformly (six choices), all four candidates randomly ordered; target uniform among four AFTER candidate construction; true Sender S uniform in {0,1} independent. This synthetic support differs from the original six-familiar-pair task; it is disclosed, not a new natural-protocol estimate.

A maps eight types to eight length-three codewords. Each codeword position is an independently sampled permutation of symbols 0..7, so every symbol in every position is exactly equally frequent. Three positions redundantly encode type, not compositional language. Independently seeded roots draw fresh codebooks and order the four swaps randomly. B composes A with the first k disjoint type-pair swaps, k=0,1,2,3,4. Protocol constructions and training use separate RNG namespaces. The sequence is nested within root; candidate/type distributions remain fixed even across roots. Each protocol is bijective. Both complete-message distributions and all positionwise token marginals are identical at every level.

Conflict c is the probability, under this exact uniform task distribution, that a supported message denotes different candidate targets under S=0 and S=1. Both referents always appear because candidate sets contain whole pairs. Therefore c=2k/8 exactly, also measured by complete enumeration (not assumed from requested labels). This is one fixed definition at all levels; it controls message/attribute conflict conditional on the specified candidate distribution. There is no emergent Sender training here: synthetic protocols isolate one mechanism and do not establish causation in natural learned protocols.

## Exact information limits

For nonconflicting messages, P(Y|M,X) is a point mass. For conflicting messages the two referents have posterior 1/2 each. Thus A*_noID=1−c/2, A*_trueID=1, Δ*=c/2. Independent randomized identity carries no extra information: its optimum is also 1−c/2. Independent color/texture do not change these posteriors. With the true protocol decoder but a deliberately inverted ID, behavior is 1−c; this is NOT a Bayes bound because an informed decoder could undo a systematic inversion.

Validate by exact counts over six pair subsets ×24 candidate orders ×four target positions ×two Senders=1152 equiprobable states, and a separate four-type toy case. Zero-probability messages outside the eight-codeword support have no contribution to these limits. Enumerated Bayes limits are mathematical for this known distribution, not fitted empirical-oracle upper bounds.

## Neural controls and splits

Ten independent joint protocol/training roots, all retained. Three training conditions: no ID (constant [.5,.5]), correct ID, independently randomized train/eval ID. Same shared Receiver+256-parameter zero-initialized FiLM architecture (30,592 allocated parameters), identical initial tensors within root across every conflict/condition. All parameters train, no separate modules or isolation. Effective conditional rank differs with informative IDs, as in E2; random-ID supplies a same-architecture information-noise control. Incorrect-ID evaluation uses correct-trained weights. No target label enters forward or identity.

Train 2000 Adam .001, clipped at norm5, batch32 updates per condition/level, no early stopping/test tuning. Same sampled training indices across matched conditions/levels; random-ID draws independent of source/target. Frozen categorical support is exhaustively crossed. Nuisance colors/textures are shared for every target/source query within a context, so counterfactual identical-input comparisons are genuine. Separate namespace train/validation/test context arrays, disjoint exact raw contexts, same objects/orders/targets across all conflict levels. Test also crosses independent observed random-ID labels 0 and1 for every target/source state, exactly removing accidental identity information. New nuisance scenes are held out; category/context support is not held out.

Save training losses, split contexts, messages, identities, checkpoints/optimizers, full test predictions (correct/random/wrong as applicable), confusion matrices and exact mapping/Bayes counts. Checkpoints at 0,200,1000,2000; primary final2000 fixed regardless of performance. No fabricated hidden states; optional representation plotting is not required and no representation-separation claim is planned.

## Hypothesis/statistics

Primary: within-root ID benefit (correct−none) versus measured c. For each root fit the least-squares linear slope over all five levels; average slopes, bootstrap ten independent roots 10000 times. Units are independent joint protocol/training constructions, not 150 models, episodes or repeated conflict levels. Also report slope of (correct−random), endpoint difference-of-differences, per-level paired effects/CIs/SD, observed−Bayes gaps, and deviation from the theoretical slope .5. Means/trends condition on these fixed panels and this architecture. Marginal intervals are not multiplicity-adjusted universal claims; nonlinear level effects remain visible. No guaranteed positive trend.

Diagnostics: wrong-vs-correct IDs at fixed inputs/weights, counterfactual predictions for identical M,X under the two supplied IDs, confusion by true target type/condition/level, conflicting/nonconflicting errors with missing strata at c=0/1 marked undefined. Do not infer the benefit of ID is purely optimization or purely ambiguity without inspecting optimality gaps.

## Pilot/resource gate and stop

Pilot one root, all five conflict levels and three conditions, 200 updates each. Before training, unit tests enumerate actual conflict, individual decodability, uniform marginals and Bayes counts including a small toy. Rough full estimate: 10 roots×5×3×2000=300,000 updates (9.6M presentations), 5–15 CPU minutes, <500MiB, no GPU. Use measured pilot loop/evaluation timings to project before full run; stop if >30 CPU minutes or >1GiB rather than reduce seeds/budgets. Pilot never enters statistical replication. Preserve all outputs/failures. No E3/E4, multi-population or frontend work.
