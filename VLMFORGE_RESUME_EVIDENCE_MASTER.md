# VLM-Forge Resume Evidence Strengthening
## Final Master Execution Prompt

Goal: validate and package every defensible resume/interview claim from the completed VLM-Forge project. This is CPU-only post-hoc evidence validation, not V3.5 and not a new VLM experiment.

## 0. Immutable state
Repo: /mnt/c/Users/bjw-0/Downloads/vlm-forge
Remote: ReviveCoding/vlm-forge
Expected current remote main at start: 865a168cdb6e9163cb7b00e32bced76c4ea7def2
Frozen scientific tag: vlm-forge-v3.4-analysis-supplement-v1
Frozen scientific commit: fdf5788ea4fb0b4f93d1a2122b61ee38c38ccdcc
V3.4 source tag: vlm-forge-v3.4.0 -> e5e006dcefa4ecf84038b2435b5ef01d5976d59c
Historical conclusion remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL.

Never modify scientific tags/evidence or claim UC-OPD, Oracle, long-horizon, protected/public benchmark, SOTA, Apple-scale, pretraining, Apple-silicon, or production results that were not measured.

## 1. Branch and namespaces
Fetch origin and tags. Verify scientific tag exactly. Verify/inspect origin/main. Create branch `resume-evidence-strengthening` from current legitimate origin/main. If it exists, verify ancestry and resume safely.

Create:
- VLMFORGE_RESUME_EVIDENCE_MASTER.md
- src/vlmforge/resume_evidence/
- tests/resume_evidence/
- artifacts/resume-evidence/tables/
- artifacts/resume-evidence/figures/
- reports/resume-evidence/

Optional final non-scientific portfolio tag after CI green: `vlm-forge-resume-evidence-v1`.

## 2. Existing evidence only
Read/replay:
- artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json
- artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json
- reports/v3.4/MODEL_CARD.md
- reports/v3.4/EXPERIMENT_CARD.md
- reports/v3.4/CLAIM_LEDGER.md
- reports/v3.4-analysis-supplement/ADVANCED_ANALYSIS_REPORT.md
- reports/v3.4-analysis-supplement/RESUME_EVIDENCE.md
- reports/v3.4-analysis-supplement/EXPLANATORY_MODEL_DIAGNOSTICS.md
- reports/v3.4-analysis-supplement/REGIME_AND_BEST_ETA_ANALYSIS.md
- reports/v3.4-analysis-supplement/ROLLOUT_MECHANISM_ANALYSIS.md
- reports/v3.4-analysis-supplement/VARIANCE_DECOMPOSITION.md
- artifacts/v3.4-analysis-supplement/tables/*

Expected backend: Qwen3-VL 2B student, Qwen3-VL 4B teacher, three independently trained matched bridge adapters.
Expected scale: 2,304 development cells + 768 replication cells = 3,072 interventions; 24,576 candidate-neighbor rows.

No new VLM forward pass, generation, teacher scoring, KD/OPD, adapter update, CUDA scientific work, protected/public evaluation, or V3.5.

## 3. Evidence tiers
TIER_A_PREDECLARED_MEASURED: frozen preregistered/measured result; resume strongest.
TIER_B_POSTHOC_DERIVED: derived from frozen evidence; use noncausal wording.
TIER_C_POSTHOC_PREDICTIVE: explanatory model result; may be resume-eligible only with uncertainty/baseline support.
TIER_D_INTERVIEW_ONLY: useful but too easy to misread.
PROHIBITED: unsupported.

Temporal boundary: the 64-candidate cohort was sealed during original analysis but is not newly blind now. New analyses must call it the archived or retrospective replication cohort, not prospective validation.

## 4. Claims to validate
A1 Scale: 3,072 interventions, 24,576 pair rows, 3 bridge states, 4 eta values, 8 task families.
A2 CP04 positive: preregistered within-state task-local multiscale gate passed. Reconstruct median adjacent-eta Spearman ~0.875768, minimum pooled adjacent Spearman ~0.772469, sign agreement ~0.890625, complete 12-cell fraction 1.0.
A3 All-task CP04: reconstruct task medians, expected charts ~.613, counting ~.917, diagram ~.917, geometry ~.894, OCR ~.607, spatial ~.986, tables ~.932, transformations ~.961.
B1 Candidate×state variance: ~22.269% versus state main effect ~0.369%.
B2 Rollout disagreement: different-rollout MAE ~0.110159 vs exact-same-rollout ~0.040809; same-minus-different ~-0.069350; reproduce bootstrap CI.
B3 Resolution stability: binary sign ~0.6823 and material sign ~0.6185 were more reproducible than rank Spearman ~0.2790 / continuous CCC ~0.3186. Do not compare heterogeneous metrics as a literal percent improvement.
C1 High-state-sensitivity prediction: AUROC ~0.8690, AUPRC ~0.7405, balanced accuracy ~0.817, precision ~0.682, recall ~0.789, F1 ~0.732.
C2 SSI regression: R2 ~0.4818, Spearman ~0.7644.
C3 Best-eta instability: AUROC ~0.8253.
C4 Cell utility: state-conditioned RF R2 ~0.3404.
D1 One-step eta headroom: global eta=.04 replication mean utility ~0.02794 vs candidate-state best ~0.06184, headroom ~0.03390. This is one-step counterfactual headroom only and likely interview-only.

## 5. Confidence intervals
Use fixed seed 34050001. Candidate is the resampling unit. Preserve repeated state/eta cells.

Use >=10,000 resamples globally; 20,000 for key predictive metrics if cheap.

CP04: candidate-block bootstrap for median nine adjacent-scale Spearman, minimum pooled adjacent Spearman, median sign agreement, and task medians. Primary 95% percentile CI; BCa sensitivity if stable.

Variance: candidate-block bootstrap for candidate×state share and state share; ratio only if stable.

Rollout: reproduce candidate-block CI for same-minus-different MAE.

Candidate classifiers: stratified candidate bootstrap on archived replication for AUROC, AUPRC, balanced accuracy, precision, recall, F1. Report valid resample count.

SSI regression: candidate bootstrap for R2, Spearman, MAE, RMSE.

Cell utility regression: resample 64 candidates as blocks, retaining all 12 cells, then R2/Spearman/MAE/RMSE.

## 6. Strong simple baselines
Predefine before replication comparison.

Candidate sensitivity/classification:
- constant/prevalence
- task+difficulty
- JSD-only
- KD-loss-only
- gradient-norm-only
- student-margin-only
- entropy-only
- completion-length-only
- best single feature chosen by DEVELOPMENT grouped CV only

Cell utility:
- development mean
- task+difficulty+eta ridge
- JSD-only
- KD-loss-only
- gradient-norm-only
- student-margin-only

SSI regression:
- development mean
- task+difficulty
- each single continuous feature ridge
- best single feature selected by development grouped CV only

All feature direction/transforms/hyperparameters must be development-only. Replication is retrospective reporting only.

Compare strongest existing full model vs null, task/simple structured baseline, and best single-feature baseline using paired candidate bootstrap. Classification deltas: AUROC/AUPRC/balanced accuracy. Regression deltas: R2/Spearman/MAE.

Claim "outperformed simple baselines" only if paired CI supports it.

## 7. Calibration
Focus on high-state-sensitivity and best-eta-instability classifiers.

Generate development OOF predictions using the already selected/frozen model config where reproducible, with candidate-group-safe CV. Fit sigmoid/Platt calibrator on development OOF only. Do not tune calibration on replication. Isotonic may be secondary sensitivity only.

On archived replication report raw and calibrated:
- AUROC, AUPRC
- Brier
- log loss
- ECE with 5 quantile bins
- calibration intercept/slope if stable
- reliability diagram + probability histogram

State clearly Brier is not calibration-only.

If calibration worsens, retain result; do not force it into resume claims.

## 8. Operating points
For high-SSI and best-eta-instability:

OP-R80: on development OOF, choose highest threshold with recall >=0.80; ties maximize precision.
OP-P80: on development OOF, among thresholds precision >=0.80 choose max recall. If none, UNSUPPORTED.

Apply frozen thresholds to archived replication and report N, prevalence, flagged rate, precision, recall, specificity, FPR, FNR, F1, balanced accuracy, lift, with bootstrap CIs.

Also threshold-free top-10%, top-20%, top-25% capture/precision/lift.

Resume operating-point wording is allowed only if development-selected and materially above prevalence with honest uncertainty.

## 9. CP04 resume table
Create CP04_RESUME_METRICS.csv with N, interventions, states, eta, tasks, median rho + CI, minimum pooled rho + CI, sign agreement + CI, each task rho, threshold/check, PASS.

Create 01_CP04_WITHIN_STATE_STABILITY.png.

Always state this is within-state task-local multiscale validity, not cross-state invariance.

## 10. CP05 context
Create compact table with median cross-state rho 0.289858 vs 0.50, min 0.070604 vs 0.20, regime agreement 0.50 vs 0.60, sign agreement 0.695312 (passed).

Every claim using CP04 should have hidden/source-note context: cross-state replication later failed; downstream UC-OPD efficacy was not tested. Resume bullet itself need not recite every failure metric.

## 11. Claim audit
Create:
- artifacts/resume-evidence/tables/RESUME_CLAIM_AUDIT.csv
- artifacts/resume-evidence/RESUME_CLAIM_AUDIT.json
- reports/resume-evidence/RESUME_CLAIM_LEDGER.md

Fields:
claim_id, short_name, candidate_wording, evidence_tier, phase, predeclared_or_posthoc, cohort, N_candidates, N_cells, metric, estimate, ci_method, ci_low, ci_high, baseline, baseline_estimate, delta_vs_baseline, delta_ci_low, delta_ci_high, claim_status, allowed_wording, required_qualifier, prohibited_wording, source_paths, Apple_relevance, general_research_relevance, screening_clarity_score, evidence_strength_score, misinterpretation_risk_score, recommended_use.

claim_status:
RESUME_STRONG
RESUME_WITH_QUALIFIER
INTERVIEW_ONLY
DO_NOT_USE

No claim without exact source.

## 12. Resume bullet library
Create reports/resume-evidence/RESUME_BULLET_LIBRARY.md.

Project title:
VLM-Forge | Multimodal Foundation Model Post-Training & Distillation Reliability

Generate 2-bullet, 3-bullet, and interview-expanded variants for:
- Apple Foundation Models Researcher
- General Foundation Model/Post-Training Researcher
- ML Research Engineer
- Evaluation/Reliability Researcher

Priority: preregistered CP04 positive result; actual Qwen3-VL adaptation/distillation; candidate×state mechanism; predictive diagnostic only if CI/baseline validation supports.

Do not use version numbers in resume bullets unless necessary.

## 13. Apple 200641998 map
Freshly verify official Apple role 200641998-2459, NYC.

Create reports/resume-evidence/APPLE_200641998_EVIDENCE_MAP.md mapping:
Strongly supported: multimodal/VLM adaptation, post-training/distillation methodology, experimental design, reliability, evaluation pipelines, failure analysis, Python/PyTorch implementation, Qwen3-VL 2B/4B teacher-student study.
Partially supported: post-training/alignment-like reliability.
Not supported by VLM-Forge: pretraining, true mid-training unless independently demonstrated, reward-model training, large-scale RL, Apple-silicon optimization, image/video generation training, product deployment.

Explain exact gap closed and remaining gaps.

## 14. Interview evidence pack
Create reports/resume-evidence/INTERVIEW_EVIDENCE_PACK.md.

For each resume claim: 30s answer, 90s answer, method, baseline, N, uncertainty, failure context, lesson, next step, claim boundary.

Include answers to:
- If CP05 failed, why is CP04 meaningful?
- Why Spearman?
- How were bridge states built?
- Why 3 states/4 eta?
- Why same-task neighbors?
- Why no Oracle?
- Is AUROC .87 post-hoc?
- Is the cohort still sealed for this new supplement?
- Can adaptive distillation improvement be claimed?
- What would require a new experiment?

## 15. Final Apple recommendation
Create reports/resume-evidence/APPLE_FINAL_RECOMMENDATION.md.

Choose strongest 2 bullets and optional 3rd.
Use predictive bullet only if uncertainty and simple-baseline comparison justify it.
Never maximize numeric flash at the cost of defensibility.

## 16. Statistical rules
Candidate is repeated unit. Do not bootstrap 12 cells independently.
Use 95% intervals.
No new subgroup mining.
No "proved/caused/guaranteed".
Prefer "passed", "reached", "found", "quantified", "diagnosed".

## 17. Implementation
Create reusable CPU-only modules:
src/vlmforge/resume_evidence/{io,metrics,bootstrap,baselines,calibration,operating_points,claim_audit,reports,cli}.py

Tests:
source counts/hashes; block bootstrap; stratified bootstrap; predictive CIs; paired model-baseline deltas; ECE; dev-only threshold selection; OP-R80/OP-P80; no replication tuning; claim tiers; prohibited wording; frozen tag immutability; no CUDA/model invocation.

## 18. Outputs
Tables:
SOURCE_REPLAY
CP04_RESUME_METRICS
CP05_CONTEXT
VARIANCE_CI
ROLLOUT_COMPARISON_CI
PREDICTIVE_METRICS_CI
SIMPLE_BASELINE_RESULTS
PAIRED_MODEL_BASELINE_DELTAS
CALIBRATION_RESULTS
OPERATING_POINT_RESULTS
TOPK_CAPTURE_RESULTS
RESUME_CLAIM_AUDIT
APPLE_EVIDENCE_MAP_DATA

Figures:
01_CP04_WITHIN_STATE_STABILITY
02_VARIANCE_DECOMPOSITION_WITH_CI
03_ROLLOUT_DISAGREEMENT_WITH_CI
04_HIGH_SSI_ROC_PR_WITH_CI
05_HIGH_SSI_CALIBRATION
06_BEST_ETA_INSTABILITY_ROC_PR
07_MODEL_VS_SIMPLE_BASELINES
08_OPERATING_POINT_TRADEOFF
09_RESUME_CLAIM_STRENGTH_MATRIX

Reports:
EXECUTIVE_SUMMARY.md
METRIC_VALIDATION.md
BASELINE_COMPARISON.md
CALIBRATION_AND_OPERATING_POINTS.md
RESUME_CLAIM_LEDGER.md
RESUME_BULLET_LIBRARY.md
APPLE_200641998_EVIDENCE_MAP.md
APPLE_FINAL_RECOMMENDATION.md
INTERVIEW_EVIDENCE_PACK.md
CLAIM_BOUNDARY.md
REPRODUCIBILITY.md

## 19. README / CI / GitHub
Add only a compact README link to reports/resume-evidence/EXECUTIVE_SUMMARY.md if useful.

Update .github/workflows/ci.yml to strict-mypy src/vlmforge/resume_evidence and run portable resume-evidence unit tests. Do not run heavy replay in GitHub Actions.

Before push, clean detached worktree + fresh Python 3.10 venv + VLMFORGE_HEAVY_ROOT unset. Run exact hosted CI commands.

Commit normally. Fast-forward only:
git push origin resume-evidence-strengthening:main

No force push. Wait for GitHub Actions green. Fix only portability/software/docs if needed.

After green, create and push annotated non-scientific tag:
vlm-forge-resume-evidence-v1

Scientific tags must remain unchanged.

## 20. Checkpoints
RE-CP00 SOURCE_AND_CLAIMS_VALID
RE-CP01 UNCERTAINTY_COMPLETE
RE-CP02 BASELINE_CALIBRATION_COMPLETE
RE-CP03 CLAIM_AUDIT_COMPLETE
RE-CP04 RESUME_PACK_COMPLETE
RE-CP05 LOCAL_CI_PASS
RE-CP06 GITHUB_CI_GREEN

## 21. Resume eligibility
RESUME_STRONG: exact source, meaningful effect, acceptable uncertainty, wording cannot imply unsupported downstream result.
RESUME_WITH_QUALIFIER: valuable but post-hoc/conditional and wording reflects that.
INTERVIEW_ONLY: technically useful but too easy to misread in a one-page resume.
DO_NOT_USE: unsupported, weak interval, unsupported superiority, or implies UC-OPD/pretraining/SOTA/etc.

## 22. Final response
Return exact:
terminal state, branch, commit, tag, Actions run URL/result, frozen scientific tag audit, CP04 metrics+CIs, 8 task metrics, candidate×state variance CI, rollout CI, high-SSI metrics+CIs, best-eta AUROC+CI, SSI R2/Spearman+CIs, cell utility R2+CI, strongest simple baselines, paired deltas+CIs, calibration metrics, OP-R80, OP-P80, top-k lift, counts of each claim tier, final Apple 2 bullets, optional 3rd bullet, report/table/figure paths, local/remote CI status, zero new VLM/GPU work, and confirmation V3.4 remains CP05 FAIL.

Begin now. Do not manufacture a positive narrative. Extract the strongest truthful resume evidence and make it defensible under technical interview scrutiny.
