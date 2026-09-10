# Metric Validation

VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. CP04 establishes within-state, task-local multiscale validity only; cross-state invariance failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an archived/retrospective replication cohort, not newly sealed prospective validation.

## CP04 preregistered positive-result audit

| scope | metric | N_candidates | estimate | ci_low | ci_high | threshold_or_check | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | median nine adjacent-eta Spearman | 192 | 0.875768 | 0.828336 | 0.913230 | >=0.45 | PASS |
| overall | minimum pooled adjacent-eta Spearman | 192 | 0.772469 | 0.715910 | 0.822229 | >=0.30 | PASS |
| overall | median adjacent-eta sign agreement | 192 | 0.890625 | 0.859375 | 0.916667 | >=0.75 | PASS |
| charts | task median adjacent-eta Spearman | 24 | 0.613043 | 0.390031 | 0.836504 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| counting | task median adjacent-eta Spearman | 24 | 0.917391 | 0.845135 | 0.955033 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| diagram_reasoning | task median adjacent-eta Spearman | 24 | 0.917391 | 0.716709 | 0.991725 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| geometry | task median adjacent-eta Spearman | 24 | 0.893913 | 0.765513 | 0.948948 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| ocr | task median adjacent-eta Spearman | 24 | 0.606957 | 0.419123 | 0.793440 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| spatial_relations | task median adjacent-eta Spearman | 24 | 0.986087 | 0.938580 | 0.994758 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| tables | task median adjacent-eta Spearman | 24 | 0.932174 | 0.884288 | 0.960021 | >=0.10; >=6/8 tasks >=0.45 | PASS |
| transformations | task median adjacent-eta Spearman | 24 | 0.960870 | 0.871340 | 0.979886 | >=0.10; >=6/8 tasks >=0.45 | PASS |

Intervals use seed 34050001 and 10,000 percentile candidate-block resamples. Each candidate retains
all repeated state/eta cells. The primary interval is percentile; BCa was not promoted because the
piecewise median/minimum statistics make a stable acceleration estimate doubtful.

## CP05 context

| metric | estimate | threshold | status |
| --- | --- | --- | --- |
| median cross-state Spearman | 0.289858 | 0.500000 | FAIL |
| minimum cross-state Spearman | 0.070604 | 0.200000 | FAIL |
| regime agreement | 0.500000 | 0.600000 | FAIL |
| median cross-state sign agreement | 0.695312 | 0.650000 | PASS |

## Predictive uncertainty

| target | metric | estimate | ci_low | ci_high | valid_resamples | N_candidates | N_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_cell_utility | r2 | 0.340442 | -0.023380 | 0.526609 | 10000 | 64 | 768 |
| A_cell_utility | spearman | 0.307903 | 0.126299 | 0.474505 | 10000 | 64 | 768 |
| A_cell_utility | mae | 0.044816 | 0.035007 | 0.055490 | 10000 | 64 | 768 |
| A_cell_utility | rmse | 0.083151 | 0.065606 | 0.099172 | 10000 | 64 | 768 |
| B_candidate_SSI | r2 | 0.481794 | 0.244223 | 0.639010 | 10000 | 64 | 64 |
| B_candidate_SSI | spearman | 0.764426 | 0.638566 | 0.845412 | 10000 | 64 | 64 |
| B_candidate_SSI | mae | 0.047872 | 0.036011 | 0.061302 | 10000 | 64 | 64 |
| B_candidate_SSI | rmse | 0.070849 | 0.052720 | 0.088249 | 10000 | 64 | 64 |
| E_best_eta_instability | auroc | 0.825325 | 0.708709 | 0.920921 | 20000 | 64 | 64 |
| E_best_eta_instability | auprc | 0.846056 | 0.742874 | 0.942076 | 20000 | 64 | 64 |
| E_best_eta_instability | balanced_accuracy | 0.745245 | 0.635636 | 0.846346 | 20000 | 64 | 64 |
| E_best_eta_instability | precision | 0.833333 | 0.718750 | 0.956522 | 20000 | 64 | 64 |
| E_best_eta_instability | recall | 0.675676 | 0.513514 | 0.810811 | 20000 | 64 | 64 |
| E_best_eta_instability | f1 | 0.746269 | 0.622951 | 0.852941 | 20000 | 64 | 64 |
| F_high_state_sensitivity | auroc | 0.869006 | 0.771930 | 0.946199 | 20000 | 64 | 64 |
| F_high_state_sensitivity | auprc | 0.740494 | 0.591674 | 0.885111 | 20000 | 64 | 64 |
| F_high_state_sensitivity | balanced_accuracy | 0.816959 | 0.704678 | 0.914035 | 20000 | 64 | 64 |
| F_high_state_sensitivity | precision | 0.681818 | 0.538462 | 0.850000 | 20000 | 64 | 64 |
| F_high_state_sensitivity | recall | 0.789474 | 0.578947 | 0.947368 | 20000 | 64 | 64 |
| F_high_state_sensitivity | f1 | 0.731707 | 0.585366 | 0.863636 | 20000 | 64 | 64 |

Classifier intervals use 20,000 stratified candidate resamples. Candidate-level regressions use
10,000 candidate resamples. Cell utility resamples 64 candidates as blocks, retaining all 12 cells.
