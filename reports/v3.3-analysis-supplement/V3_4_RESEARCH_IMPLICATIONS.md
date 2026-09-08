# V3.4 research implications

Evidence class: `POSTHOC_DERIVED`.

V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed because the predeclared cross-scale Spearman was approximately 0.48696 versus a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and does not revise or re-authorize V3.3.

Source manifest: `artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json`.

Do not start V3.4 from this document. Priority recommendations are A, C, and E because they directly address two-scale identification, missing same-task locality, and single-state external validity; they are chosen for diagnostic coverage, not for their chance of reversing V3.3.

## A. Three or more predeclared eta scales

- Supplement evidence: two-scale curvature and rank shifts.
- Scientific hypothesis: utility rank stability follows a reproducible response shape.
- Required data: same candidates at >=3 fixed eta values across states.
- Required GPU compute: high: repeated held-out scoring.
- Main confounder: extra scales may add numerical and multiple-testing noise.
- Recommended fail-closed gate: predeclare monotonicity/shape reliability and cross-state rank thresholds.

## B. Curvature-aware utility

- Supplement evidence: finite-difference residuals.
- Scientific hypothesis: utility plus local curvature predicts multi-step actionability.
- Required data: three-plus scales and downstream development-only oracle labels.
- Required GPU compute: high.
- Main confounder: curvature at one base state may be stale.
- Recommended fail-closed gate: fail unless curvature is reproducible and an oracle beats uniform training.

## C. Same-task-local neighborhoods

- Supplement evidence: 232 candidates lacked same-task neighbors.
- Scientific hypothesis: within-task consequence is more stable than heterogeneous transfer.
- Required data: new templates/images sufficient for strict same-task disjoint neighborhoods.
- Required GPU compute: medium-high.
- Main confounder: task locality may sacrifice global transfer relevance.
- Recommended fail-closed gate: require coverage, leak audits, and better cross-scale stability before oracle.

## D. Multiple neighborhood ensembles

- Supplement evidence: shared-neighbor reuse and neighborhood variance.
- Scientific hypothesis: ensemble utility reduces mapping-specific noise.
- Required data: multiple independently frozen disjoint H_i sets.
- Required GPU compute: high.
- Main confounder: ensembles may average away real heterogeneous transfer.
- Recommended fail-closed gate: predeclare between-ensemble ICC and sign-consistency gates.

## E. Multiple bridge states

- Supplement evidence: one archived fixed state.
- Scientific hypothesis: utility stability is state conditional.
- Required data: several independently trained frozen bridge states.
- Required GPU compute: high.
- Main confounder: state and data-order effects confound utility.
- Recommended fail-closed gate: require cross-state rank/sign reproducibility.

## F. Multi-step empirical utility

- Supplement evidence: one-step labels may not predict sequence effects.
- Scientific hypothesis: bounded multi-step consequence is more actionable.
- Required data: fixed update sequences and disjoint endpoints.
- Required GPU compute: very high.
- Main confounder: credit assignment and compute matching.
- Recommended fail-closed gate: oracle must improve a predeclared downstream endpoint.

## G. State-conditional utility

- Supplement evidence: slice heterogeneity.
- Scientific hypothesis: task/state features explain stable regimes.
- Required data: multiple states and balanced task strata.
- Required GPU compute: high.
- Main confounder: post-hoc regime discovery overfits.
- Recommended fail-closed gate: group-disjoint preregistered replication.

## H. Influence-integrated utility

- Supplement evidence: weak archived proxy associations.
- Scientific hypothesis: influence structure complements direct consequence.
- Required data: per-example gradients/influence approximations and direct labels.
- Required GPU compute: high.
- Main confounder: approximation error and tokenizer/model specificity.
- Recommended fail-closed gate: must add held-out predictive value without replacing direct truth.

## I. Correctness/disagreement stratification

- Supplement evidence: teacher state and JSD diagnostics.
- Scientific hypothesis: teacher state identifies nonlinear regimes.
- Required data: balanced correctness/disagreement strata.
- Required GPU compute: medium.
- Main confounder: diagnostic correctness uses answer labels and is not deployable.
- Recommended fail-closed gate: strata fixed before labels; stability replicated in every required stratum.

## J. Hierarchical task-aware modeling

- Supplement evidence: task and task x difficulty variation.
- Scientific hypothesis: partial pooling separates task signal from noise.
- Required data: larger group-balanced utility dataset.
- Required GPU compute: medium.
- Main confounder: hierarchical shrinkage can conceal failures.
- Recommended fail-closed gate: minimum per-group reliability plus global out-of-group validation.
