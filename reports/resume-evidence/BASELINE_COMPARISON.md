# Strong Simple Baseline Comparison

VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. CP04 establishes within-state, task-local multiscale validity only; cross-state invariance failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an archived/retrospective replication cohort, not newly sealed prospective validation.

Feature direction, transforms, hyperparameters, the best-single-feature identity, and the strongest
simple baseline were selected using development grouped CV only. Archived replication was used for
retrospective reporting, never tuning.

## Results

| target | model_or_baseline | development_selected_best_single_feature | predefined_strongest_simple_baseline | r2 | spearman | mae | rmse | auroc | auprc | balanced_accuracy | precision | recall | f1 | brier | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_cell_utility | full_model | jsd_only | task_difficulty_structured | 0.34044 | 0.30790 | 0.04482 | 0.08315 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | constant_or_development_mean | jsd_only | task_difficulty_structured | -0.00585 | NA | 0.05679 | 0.10268 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | task_difficulty_structured | jsd_only | task_difficulty_structured | -0.08203 | 0.12218 | 0.06023 | 0.10650 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | jsd_only | jsd_only | task_difficulty_structured | 0.02961 | 0.15511 | 0.05416 | 0.10086 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | kd_loss_only | jsd_only | task_difficulty_structured | 0.02961 | 0.15511 | 0.05416 | 0.10086 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | gradient_norm_only | jsd_only | task_difficulty_structured | -0.00827 | 0.10100 | 0.05459 | 0.10281 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | student_margin_only | jsd_only | task_difficulty_structured | -0.00881 | 0.04800 | 0.05660 | 0.10284 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | entropy_only | jsd_only | task_difficulty_structured | -0.00646 | 0.04662 | 0.05676 | 0.10272 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | completion_length_only | jsd_only | task_difficulty_structured | 0.00258 | -0.00919 | 0.05705 | 0.10225 | NA | NA | NA | NA | NA | NA | NA | NA |
| A_cell_utility | best_single_feature | jsd_only | task_difficulty_structured | 0.02961 | 0.15511 | 0.05416 | 0.10086 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | full_model | jsd_only | task_difficulty_structured | 0.48179 | 0.76443 | 0.04787 | 0.07085 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | constant_or_development_mean | jsd_only | task_difficulty_structured | -0.00163 | NA | 0.07466 | 0.09850 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | task_difficulty_structured | jsd_only | task_difficulty_structured | 0.26970 | 0.68806 | 0.05877 | 0.08411 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | jsd_only | jsd_only | task_difficulty_structured | 0.16623 | 0.61667 | 0.06645 | 0.08987 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | kd_loss_only | jsd_only | task_difficulty_structured | 0.16623 | 0.61667 | 0.06645 | 0.08987 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | gradient_norm_only | jsd_only | task_difficulty_structured | 0.08496 | 0.60197 | 0.06678 | 0.09415 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | student_margin_only | jsd_only | task_difficulty_structured | 0.08540 | 0.61168 | 0.06747 | 0.09412 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | entropy_only | jsd_only | task_difficulty_structured | 0.08105 | 0.61438 | 0.06950 | 0.09435 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | completion_length_only | jsd_only | task_difficulty_structured | -0.00043 | 0.07486 | 0.07531 | 0.09844 | NA | NA | NA | NA | NA | NA | NA | NA |
| B_candidate_SSI | best_single_feature | jsd_only | task_difficulty_structured | 0.16623 | 0.61667 | 0.06645 | 0.08987 | NA | NA | NA | NA | NA | NA | NA | NA |
| E_best_eta_instability | full_model | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.82533 | 0.84606 | 0.74525 | 0.83333 | 0.67568 | 0.74627 | 0.17893 | 0.53776 |
| E_best_eta_instability | constant_or_development_mean | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.50000 | 0.57812 | 0.50000 | 0.00000 | 0.00000 | 0.00000 | 0.25586 | 0.70488 |
| E_best_eta_instability | task_difficulty_structured | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.84384 | 0.89424 | 0.73524 | 0.79412 | 0.72973 | 0.76056 | 0.17108 | 0.52040 |
| E_best_eta_instability | jsd_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.71171 | 0.72535 | 0.65415 | 0.75000 | 0.56757 | 0.64615 | 0.22573 | 0.64466 |
| E_best_eta_instability | kd_loss_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.71171 | 0.72535 | 0.65415 | 0.75000 | 0.56757 | 0.64615 | 0.22573 | 0.64466 |
| E_best_eta_instability | gradient_norm_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.71071 | 0.76646 | 0.66917 | 0.81818 | 0.48649 | 0.61017 | 0.23810 | 0.66924 |
| E_best_eta_instability | student_margin_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75375 | 0.79924 | 0.69119 | 0.80769 | 0.56757 | 0.66667 | 0.21084 | 0.60858 |
| E_best_eta_instability | entropy_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75275 | 0.80901 | 0.68619 | 0.78571 | 0.59459 | 0.67692 | 0.20886 | 0.60226 |
| E_best_eta_instability | completion_length_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.61411 | 0.65487 | 0.54605 | 0.65000 | 0.35135 | 0.45614 | 0.24199 | 0.67641 |
| E_best_eta_instability | best_single_feature | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75275 | 0.80901 | 0.68619 | 0.78571 | 0.59459 | 0.67692 | 0.20886 | 0.60226 |
| F_high_state_sensitivity | full_model | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.86901 | 0.74049 | 0.81696 | 0.68182 | 0.78947 | 0.73171 | 0.14006 | 0.41937 |
| F_high_state_sensitivity | constant_or_development_mean | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.50000 | 0.29688 | 0.50000 | 0.00000 | 0.00000 | 0.00000 | 0.21094 | 0.61383 |
| F_high_state_sensitivity | task_difficulty_structured | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.80585 | 0.53265 | 0.77953 | 0.63636 | 0.73684 | 0.68293 | 0.17292 | 0.53356 |
| F_high_state_sensitivity | jsd_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.73450 | 0.45285 | 0.64912 | 0.44444 | 0.63158 | 0.52174 | 0.22952 | 0.65844 |
| F_high_state_sensitivity | kd_loss_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.73450 | 0.45285 | 0.64912 | 0.44444 | 0.63158 | 0.52174 | 0.22952 | 0.65844 |
| F_high_state_sensitivity | gradient_norm_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75322 | 0.48336 | 0.66316 | 0.52632 | 0.52632 | 0.52632 | 0.21473 | 0.62399 |
| F_high_state_sensitivity | student_margin_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75673 | 0.48345 | 0.63392 | 0.44000 | 0.57895 | 0.50000 | 0.22692 | 0.65834 |
| F_high_state_sensitivity | entropy_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75439 | 0.47193 | 0.64912 | 0.44444 | 0.63158 | 0.52174 | 0.23000 | 0.66842 |
| F_high_state_sensitivity | completion_length_only | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.57602 | 0.33845 | 0.57251 | 0.34091 | 0.78947 | 0.47619 | 0.24280 | 0.67830 |
| F_high_state_sensitivity | best_single_feature | entropy_only | task_difficulty_structured | NA | NA | NA | NA | 0.75439 | 0.47193 | 0.64912 | 0.44444 | 0.63158 | 0.52174 | 0.23000 | 0.66842 |

## Paired full-model deltas

| target | baseline | metric | delta_model_minus_baseline | ci_low | ci_high | paired_ci_supports_full_model |
| --- | --- | --- | --- | --- | --- | --- |
| A_cell_utility | constant_or_development_mean | r2 | 0.34629 | 0.02102 | 0.53001 | True |
| A_cell_utility | constant_or_development_mean | spearman | NA | NA | NA | False |
| A_cell_utility | constant_or_development_mean | mae | -0.01198 | -0.01940 | -0.00461 | True |
| A_cell_utility | task_difficulty_structured | r2 | 0.42247 | 0.16231 | 0.59154 | True |
| A_cell_utility | task_difficulty_structured | spearman | 0.18573 | 0.02109 | 0.33826 | True |
| A_cell_utility | task_difficulty_structured | mae | -0.01541 | -0.02345 | -0.00757 | True |
| A_cell_utility | best_single_feature | r2 | 0.31083 | 0.02474 | 0.48826 | True |
| A_cell_utility | best_single_feature | spearman | 0.15279 | -0.02581 | 0.32758 | False |
| A_cell_utility | best_single_feature | mae | -0.00934 | -0.01610 | -0.00277 | True |
| B_candidate_SSI | constant_or_development_mean | r2 | 0.48342 | 0.26260 | 0.65546 | True |
| B_candidate_SSI | constant_or_development_mean | spearman | NA | NA | NA | False |
| B_candidate_SSI | constant_or_development_mean | mae | -0.02679 | -0.04061 | -0.01350 | True |
| B_candidate_SSI | task_difficulty_structured | r2 | 0.21210 | 0.01439 | 0.39006 | True |
| B_candidate_SSI | task_difficulty_structured | spearman | 0.07636 | -0.03545 | 0.18471 | False |
| B_candidate_SSI | task_difficulty_structured | mae | -0.01090 | -0.02076 | -0.00137 | True |
| B_candidate_SSI | best_single_feature | r2 | 0.31556 | 0.06931 | 0.56031 | True |
| B_candidate_SSI | best_single_feature | spearman | 0.14776 | 0.03027 | 0.27900 | True |
| B_candidate_SSI | best_single_feature | mae | -0.01858 | -0.03028 | -0.00732 | True |
| E_best_eta_instability | constant_or_development_mean | auroc | 0.32533 | 0.20971 | 0.42092 | True |
| E_best_eta_instability | constant_or_development_mean | auprc | 0.26793 | 0.16617 | 0.36381 | True |
| E_best_eta_instability | constant_or_development_mean | balanced_accuracy | 0.24525 | 0.13914 | 0.34484 | True |
| E_best_eta_instability | task_difficulty_structured | auroc | -0.01852 | -0.10161 | 0.06006 | False |
| E_best_eta_instability | task_difficulty_structured | auprc | -0.04819 | -0.12866 | 0.02606 | False |
| E_best_eta_instability | task_difficulty_structured | balanced_accuracy | 0.01001 | -0.07758 | 0.09760 | False |
| E_best_eta_instability | best_single_feature | auroc | 0.07257 | -0.04004 | 0.18819 | False |
| E_best_eta_instability | best_single_feature | auprc | 0.03705 | -0.05629 | 0.13241 | False |
| E_best_eta_instability | best_single_feature | balanced_accuracy | 0.05906 | -0.05906 | 0.17868 | False |
| F_high_state_sensitivity | constant_or_development_mean | auroc | 0.36901 | 0.27310 | 0.44620 | True |
| F_high_state_sensitivity | constant_or_development_mean | auprc | 0.44362 | 0.29556 | 0.58808 | True |
| F_high_state_sensitivity | constant_or_development_mean | balanced_accuracy | 0.31696 | 0.20468 | 0.41404 | True |
| F_high_state_sensitivity | task_difficulty_structured | auroc | 0.06316 | -0.01170 | 0.14152 | False |
| F_high_state_sensitivity | task_difficulty_structured | auprc | 0.20785 | 0.05643 | 0.29860 | True |
| F_high_state_sensitivity | task_difficulty_structured | balanced_accuracy | 0.03743 | 0.00000 | 0.10117 | False |
| F_high_state_sensitivity | best_single_feature | auroc | 0.11462 | 0.02573 | 0.21287 | True |
| F_high_state_sensitivity | best_single_feature | auprc | 0.26856 | 0.07044 | 0.38944 | True |
| F_high_state_sensitivity | best_single_feature | balanced_accuracy | 0.16784 | 0.04444 | 0.29532 | True |

“Outperformed simple baselines” is permitted only for a named metric/baseline whose paired interval
supports the direction. MAE deltas are model minus baseline, so negative favors the full model.
