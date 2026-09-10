# Interview Evidence Pack

VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. CP04 establishes within-state, task-local multiscale validity only; cross-state invariance failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an archived/retrospective replication cohort, not newly sealed prospective validation.

## Core 30-second answer

I built an evidence-first Qwen3-VL post-training study with a 2B student, 4B teacher, three
independently trained matched bridge adapters, four one-step update scales, and eight multimodal task
families. Across 3,072 interventions and 24,576 task-local pair rows, the preregistered within-state
multiscale gate passed at median adjacent-scale Spearman 0.876. Cross-state replication later failed,
so I stopped before UC-OPD and used post-hoc analysis only to diagnose the failure.

## Core 90-second answer

The central question was whether a task-local one-step utility signal was stable enough to authorize
adaptive distillation. I measured every candidate at three bridge states and four eta values, using
eight same-task neighbors so utility did not collapse into cross-task composition. CP04 passed every
frozen check, including complete 12-cell coverage and all eight task floors. CP05 then failed its
cross-state rank and regime gates. I retained that negative result and did not run Oracle, UC-OPD,
or protected/public evaluation. The follow-up decomposed variation, compared exact-same versus
different rollouts, and evaluated development-selected diagnostics against simple baselines with
candidate-block uncertainty. The lesson is that within-state measurement validity is meaningful but
insufficient for cross-state policy authorization.

## Claim cards

### CP04 and scale

- Method: preregistered within-state task-local adjacent-eta rank/sign checks.
- N: 192 development candidates, 2,304 cells; overall study 256 candidates, 3,072 cells, 24,576 pairs.
- Uncertainty: 10,000 candidate-block percentile resamples.
- Failure context: CP05 cross-state replication failed; no downstream efficacy test.
- Lesson: validate the measurement locally before asking it to generalize across training states.
- Next step: a new protocol with untouched outcomes and state-robust features.
- Boundary: no cross-state invariance or adaptive-distillation improvement claim.

### Candidate × state mechanism

- Method: balanced ANOVA-style post-hoc variance decomposition with candidate-block CI.
- Estimate: 22.27% candidate × state share versus 0.37% state main effect.
- Baseline/null: state main effect is the descriptive comparator, not a causal control.
- Failure context: diagnosed after CP05 failed.
- Lesson: interaction heterogeneity, not a global state shift, dominated this decomposition.
- Boundary: descriptive, noncausal, and not evidence that a diagnostic intervention improves outcomes.

### Predictive diagnostics

- High state sensitivity: AUROC 0.8690, 95% CI 0.7719–0.9462.
- SSI regression: R² 0.4818, 95% CI 0.2442–0.6390.
- Cell utility: R² 0.3404, 95% candidate-block CI -0.0234–0.5266.
- Selection: model config, single-feature baseline, Platt calibration, and thresholds are development-only.
- Cohort: archived/retrospective 64-candidate replication, not newly blind.
- Boundary: explanatory prediction is not adaptive-distillation efficacy.

## Direct questions

### If CP05 failed, why is CP04 meaningful?

CP04 answers a narrower prerequisite: within a fixed bridge state and task family, nearby update
scales preserve useful ordering and sign structure. Passing it validates that local measurement; it
does not establish invariance across states. CP05 was designed to test that stronger requirement and
correctly blocked the downstream experiment when it failed.

### Why Spearman?

Authorization depended on candidate ordering more than linear calibration. Spearman is invariant to
monotone rescaling and tests whether adjacent eta settings rank candidates similarly. Sign agreement
was separately preregistered so rank stability could not hide direction reversals.

### How were bridge states built?

They were three independently trained, matched adapter states under the frozen protocol. “Matched”
means comparable construction and evaluation contracts, not identical parameters or rollouts.

### Why three states and four eta values?

Three states provided repeated parameter-state contexts and all three pairwise cross-state checks.
Four eta values (0.005, 0.01, 0.02, 0.04) supplied three adjacent-scale comparisons without claiming
continuous dose-response coverage.

### Why same-task neighbors?

Task-local neighbors keep the utility contrast tied to local behavior and prevent task-mixture shifts
from dominating a candidate’s measured improvement. Eight neighbors were fixed by the protocol.

### Why no Oracle?

Oracle and downstream UC-OPD were conditional on CP05. The gate failed, so running them under the
same protocol would violate the authorization boundary and invite outcome-driven continuation.

### Is AUROC .87 post-hoc?

Yes. It is a post-hoc explanatory diagnostic with a development-frozen model and retrospective
archived-cohort report, not a preregistered efficacy endpoint. I report its candidate-bootstrap CI
and paired simple-baseline deltas.

### Is the cohort still sealed for this new supplement?

No. It was sealed during the original analysis, but it is now an archived/retrospective replication
cohort. New analyses cannot call it newly blind or prospective.

### Can adaptive distillation improvement be claimed?

No. CP05 failed and downstream UC-OPD efficacy was never tested. One-step headroom and diagnostic
prediction do not substitute for an intervention comparison.

### What would require a new experiment?

Any claim of cross-state robustness, adaptive-policy benefit, Oracle regret reduction, long-horizon
improvement, protected/public benchmark performance, or causal mechanism requires a new protocol,
preregistration, untouched evaluation outcomes, and newly authorized scientific execution.
