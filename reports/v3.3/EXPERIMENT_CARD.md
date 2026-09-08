# V3.3 experiment card

Research question: can the directly observed effect of one bounded teacher-KD
update on disjoint held-out examples yield stable, actionable and predictable
supervision for compute-fair OPD gating?

For each frozen candidate, generate from the fixed new student adapter, score
the same completion states using both student and teacher full distributions,
differentiate mean JSD at beta=0.5, and apply normalized adapter-gradient steps
of L2 magnitude 0.01 and 0.02 from cloned base state. The primary utility is the
mean held-out answer CE decrease at 0.02. The 0.01 scale is a reliability check,
not a tunable alternative target. Material utility is |change| >=0.001 nats per
answer token. Same-example post-update improvement is not the primary target.

CP02 requires at least 300 valid measured labels, at least 75 materially positive
and 75 harmful labels, cross-scale Spearman >=0.50, sign agreement >=0.65, zero
nonfinite rows/leakage/protected access and exact mapping/raw replay. All 384
planned candidates are measured before the aggregate decision; partial prefixes
are recovery evidence and do not determine early favorable stopping.

Baselines use entropy, JSD, diagnostic teacher greedy-answer correctness,
historical gradient alignment and answer loss. Influence/reducible-holdout-loss
baselines are optional and deferred by resource review. Ground truth and teacher
correctness are diagnostic only, never approved deployable gate inputs.

Only a CP02 PASS permits the predeclared M18 oracle pilot. Only oracle downstream
benefit permits learned gating. Held-out gate prediction alone cannot justify
M20. New M3/M20 confirmatory efficacy and M3/M21 teacher-efficiency comparisons
remain separate gated studies. See the final report for actual gate outcomes.
