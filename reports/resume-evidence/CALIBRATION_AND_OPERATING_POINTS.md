# Calibration and Development-Selected Operating Points

VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. CP04 establishes within-state, task-local multiscale validity only; cross-state invariance failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an archived/retrospective replication cohort, not newly sealed prospective validation.

Platt calibration was fit only on five-fold candidate-group-safe development OOF predictions and
then applied unchanged. Brier score measures probabilistic accuracy and is not calibration-only.

## Raw and calibrated archived-cohort metrics

| target | prediction | calibrator_fit_cohort | auroc | auprc | balanced_accuracy | precision | recall | f1 | brier | log_loss | ece_5_quantile | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_high_state_sensitivity | raw | none | 0.869006 | 0.740494 | 0.816959 | 0.681818 | 0.789474 | 0.731707 | 0.140059 | 0.419367 | 0.115334 | -0.580788 | 1.483972 |
| F_high_state_sensitivity | platt | development OOF only | 0.869006 | 0.740494 | 0.696491 | 0.625000 | 0.526316 | 0.571429 | 0.133706 | 0.398530 | 0.076303 | 0.336506 | 1.389518 |
| E_best_eta_instability | raw | none | 0.825325 | 0.846056 | 0.745245 | 0.833333 | 0.675676 | 0.746269 | 0.178931 | 0.537761 | 0.096056 | 0.579555 | 0.812115 |
| E_best_eta_instability | platt | development OOF only | 0.825325 | 0.846056 | 0.758759 | 0.838710 | 0.702703 | 0.764706 | 0.179106 | 0.536436 | 0.096814 | 0.563549 | 1.413023 |

## Frozen operating points

OP-R80 selects the highest development-OOF threshold with recall ≥0.80, breaking ties by precision.
OP-P80 maximizes recall among development-OOF thresholds with precision ≥0.80; it is UNSUPPORTED if
none exists.

| target | operating_point | status | selection_cohort | reporting_cohort | n | prevalence | threshold | flagged_rate | precision | recall | specificity | fpr | fnr | f1 | balanced_accuracy | lift | flagged_rate_ci_low | flagged_rate_ci_high | precision_ci_low | precision_ci_high | recall_ci_low | recall_ci_high | specificity_ci_low | specificity_ci_high | fpr_ci_low | fpr_ci_high | fnr_ci_low | fnr_ci_high | f1_ci_low | f1_ci_high | balanced_accuracy_ci_low | balanced_accuracy_ci_high | lift_ci_low | lift_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_high_state_sensitivity | OP-R80 | REPORTED | development OOF only | archived/retrospective replication cohort | 64.000000 | 0.296875 | 0.350592 | 0.343750 | 0.681818 | 0.789474 | 0.844444 | 0.155556 | 0.210526 | 0.731707 | 0.816959 | 2.296651 | 0.250000 | 0.437500 | 0.538462 | 0.857143 | 0.578947 | 0.947368 | 0.733333 | 0.933333 | 0.066667 | 0.266667 | 0.052632 | 0.421053 | 0.585366 | 0.863667 | 0.704678 | 0.914035 | 1.824561 | 2.887218 |
| F_high_state_sensitivity | OP-P80 | REPORTED | development OOF only | archived/retrospective replication cohort | 64.000000 | 0.296875 | 0.718026 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.500000 | 0.000000 | 0.000000 |
| E_best_eta_instability | OP-R80 | REPORTED | development OOF only | archived/retrospective replication cohort | 64.000000 | 0.578125 | 0.441006 | 0.578125 | 0.783784 | 0.783784 | 0.703704 | 0.296296 | 0.216216 | 0.783784 | 0.743744 | 1.355734 | 0.468750 | 0.671875 | 0.684211 | 0.891892 | 0.648649 | 0.891892 | 0.518519 | 0.851852 | 0.148148 | 0.481481 | 0.081081 | 0.351351 | 0.683544 | 0.873239 | 0.632633 | 0.844845 | 1.181279 | 1.537538 |
| E_best_eta_instability | OP-P80 | UNSUPPORTED | development OOF only | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |

## Threshold-free top-k reporting

| target | fraction | n_selected | capture | precision | lift | capture_ci_low | capture_ci_high | precision_ci_low | precision_ci_high | lift_ci_low | lift_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_high_state_sensitivity | 0.100000 | 7.000000 | 0.315789 | 0.857143 | 2.887218 | 0.157895 | 0.368421 | 0.428571 | 1.000000 | 1.443609 | 3.368421 |
| F_high_state_sensitivity | 0.200000 | 13.000000 | 0.421053 | 0.615385 | 2.072874 | 0.263158 | 0.578947 | 0.384615 | 0.846154 | 1.295547 | 2.850202 |
| F_high_state_sensitivity | 0.250000 | 16.000000 | 0.526316 | 0.625000 | 2.105263 | 0.368421 | 0.684211 | 0.437500 | 0.812500 | 1.473684 | 2.736842 |
| E_best_eta_instability | 0.100000 | 7.000000 | 0.162162 | 0.857143 | 1.482625 | 0.108108 | 0.189189 | 0.571429 | 1.000000 | 0.988417 | 1.729730 |
| E_best_eta_instability | 0.200000 | 13.000000 | 0.297297 | 0.846154 | 1.463617 | 0.243243 | 0.351351 | 0.692308 | 1.000000 | 1.197505 | 1.729730 |
| E_best_eta_instability | 0.250000 | 16.000000 | 0.351351 | 0.812500 | 1.405405 | 0.297297 | 0.432432 | 0.687500 | 1.000000 | 1.189189 | 1.729730 |
