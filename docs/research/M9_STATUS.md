# M9 execution status

2026-11-06: **E0–E2 and their statistical analysis complete; stopped at the requested boundary. M9 overall remains incomplete.**

- Phase 0/1: completed previously; existing correlation and interval reverified, no repeated research sweep.
- E0: exact receiver-only historical reproduction, all 100 checkpoint Receiver tensors match; fresh held-out learning curves and every-step logs saved.
- E1: 0/25/50/75% native rehearsal at fixed 5,000 total updates/presentations. Retention improves with a foreign-exposure/performance tradeoff.
- E2: same-capacity/no/correct/random partner identity plus incorrect/random evaluation interventions. Correct identity supports final bilingual accuracy; transient native loss and poor novel-combination transfer remain.
- All ten pairs and AB/BA directions retained: 700,000 updates, 700 formal checkpoints. 6,000 prediction files and 795 statistical intervals independently verified. Two pilots reproduce 21 checkpoint tensors and seven step logs exactly. 87 Python tests pass.
- Coarse conflict-versus-example-forgetting diagnostic: only two pairs have both strata; descriptive/inconclusive, not a ten-pair mechanistic claim.
- E3/E4, candidate-conditioned information-limit analysis, multi-protocol experiments and frontend work: **not started**. No automatic continuation.

Report: M9_FORGETTING_MECHANISMS.md. Canonical evidence: experiments/m9/forgetting/run-e613d3aaf4; index: experiments/m9/forgetting/INDEX.json. The full report includes reproduction commands, resource projection versus actual cost, confidence intervals, paired/per-root outputs and limitations. Weights remain local `.pt` artifacts and must be archived with the complete directory; source/code/reports/logs/predictions/manifests are versioned separately.

The next decision should test whether residual identity-free errors reflect candidate-conditioned information ambiguity versus representation/optimization limitations, rather than declare a unique forgetting mechanism from the current behavioral controls. Historical M0–M8 artifacts and the existing animation/site remain unchanged.
