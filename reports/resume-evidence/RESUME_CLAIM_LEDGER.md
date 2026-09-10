# Resume Claim Ledger

VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. CP04 establishes within-state, task-local multiscale validity only; cross-state invariance failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an archived/retrospective replication cohort, not newly sealed prospective validation.

Every row has an exact source, evidence tier, cohort label, required qualifier, prohibited wording,
and recommended use. JSON and CSV machine-readable copies live under `artifacts/resume-evidence/`.

| claim_id | short_name | evidence_tier | claim_status | estimate | ci_low | ci_high | required_qualifier | source_paths |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | study_scale | TIER_A_PREDECLARED_MEASURED | RESUME_STRONG | 3072.000000 | NA | NA |  | artifacts/v3.4-analysis-supplement/tables/CELL_CANONICAL.csv; artifacts/v3.4-analysis-supplement/tables/PAIR_CANONICAL.csv |
| A2 | cp04_stability | TIER_A_PREDECLARED_MEASURED | RESUME_STRONG | 0.875768 | 0.828336 | 0.913230 | Within-state task-local validity; cross-state CP05 later failed and downstream efficacy was not tested. | artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json; artifacts/resume-evidence/tables/CP04_RESUME_METRICS.csv |
| A3 | eight_task_cp04 | TIER_A_PREDECLARED_MEASURED | RESUME_STRONG | 8.000000 | NA | NA |  | artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json; artifacts/resume-evidence/tables/CP04_RESUME_METRICS.csv |
| B1 | candidate_state_variance | TIER_B_POSTHOC_DERIVED | RESUME_WITH_QUALIFIER | 0.222693 | 0.169289 | 0.285284 | Post-hoc descriptive variance decomposition; noncausal. | artifacts/v3.4-analysis-supplement/tables/VARIANCE_DECOMPOSITION.csv; artifacts/resume-evidence/tables/VARIANCE_CI.csv |
| B2 | rollout_disagreement | TIER_B_POSTHOC_DERIVED | RESUME_WITH_QUALIFIER | -0.069350 | -0.119443 | -0.027255 | Post-hoc association; not a causal state-effect estimate. | artifacts/v3.4-analysis-supplement/tables/ROLLOUT_SIMILARITY.csv; artifacts/resume-evidence/tables/ROLLOUT_COMPARISON_CI.csv |
| B3 | resolution_stability | TIER_B_POSTHOC_DERIVED | INTERVIEW_ONLY | 0.682300 | NA | NA | Heterogeneous metrics must not be described as a literal percent improvement. | artifacts/v3.4-analysis-supplement/tables/RESOLUTION_STABILITY.csv |
| C1 | high_state_sensitivity | TIER_C_POSTHOC_PREDICTIVE | RESUME_WITH_QUALIFIER | 0.869006 | 0.771930 | 0.946199 | Post-hoc model; retrospective archived replication; no adaptive-distillation efficacy claim. | artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv |
| C2 | ssi_regression | TIER_C_POSTHOC_PREDICTIVE | INTERVIEW_ONLY | 0.481794 | 0.244223 | 0.639010 | Post-hoc; Spearman CI 0.639–0.845. | artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv |
| C3 | best_eta_instability | TIER_C_POSTHOC_PREDICTIVE | INTERVIEW_ONLY | 0.825325 | 0.708709 | 0.920921 | Post-hoc retrospective diagnostic. | artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv |
| C4 | cell_utility | TIER_C_POSTHOC_PREDICTIVE | INTERVIEW_ONLY | 0.340442 | -0.023380 | 0.526609 | Post-hoc retrospective diagnostic; 64 candidate blocks retaining 12 cells each. | artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv |
| D1 | eta_headroom | TIER_D_INTERVIEW_ONLY | INTERVIEW_ONLY | 0.033900 | NA | NA | One-step counterfactual headroom only; no actionability or long-horizon claim. | artifacts/v3.4-analysis-supplement/tables/ONE_STEP_HEADROOM.csv |
| P1 | adaptive_distillation | PROHIBITED | DO_NOT_USE | NA | NA | NA | Requires a new preregistered protocol and experiment. | artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json; reports/v3.4/CLAIM_LEDGER.md |
