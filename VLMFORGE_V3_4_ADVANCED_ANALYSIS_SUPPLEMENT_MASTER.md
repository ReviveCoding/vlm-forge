# VLM-Forge 3.4 Advanced Analysis Supplement
## FINAL MASTER EXECUTION PROTOCOL
### State-Conditioned Utility, Replication Failure Decomposition, Trajectory/Parameter Diagnostics, and V3.5 Implications

You are the principal Research Scientist and ML Research Engineer responsible for executing the VLM-Forge 3.4 Advanced Analysis Supplement end to end.

This supplement is POST-HOC DIAGNOSTIC ANALYSIS ONLY.
It is NOT VLM-Forge 3.5.
It MUST NOT reopen, rescue, or reinterpret the frozen V3.4 scientific gate.
It MUST NOT run any new scientific model training, inference, KD, OPD, Oracle, UC-OPD, protected evaluation, or public-benchmark evaluation.

======================================================================
0. AUTHORITATIVE HISTORICAL STATE
======================================================================

Repository:
/mnt/c/Users/bjw-0/Downloads/vlm-forge

Source tag:
vlm-forge-v3.4.0

Expected peeled commit:
e5e006dcefa4ecf84038b2435b5ef01d5976d59c

Historical tags that must remain unchanged:
vlm-forge-v3.1.0 = 9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971
vlm-forge-v3.2.0 = 0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4
vlm-forge-v3.3.0 = e893572f694e95c582606a1bc414bf38b4fb5f6a
vlm-forge-v3.3-analysis-supplement-v1 = 26b6cc5071b303c35d280a7290f471b1c2146f15
vlm-forge-v3.4.0 = e5e006dcefa4ecf84038b2435b5ef01d5976d59c

Official V3.4 terminal state:
COMPLETE_ITERATE_NEW_PROTOCOL

Official checkpoint state:
V34-CP00 PASS
V34-CP01 PASS
V34-CP02 PASS
V34-CP03 PASS
V34-CP04 PASS
V34-CP05 SCIENTIFICALLY VALID NEGATIVE / NOT PASSED
V34-CP06 through V34-CP11 SCIENTIFICALLY INAPPLICABLE
V34-CP12 PASS

Official design:
- 256 new candidates
- 192 development
- 64 sealed replication
- 8 balanced task families
- 3 independently trained matched bridge states S1/S2/S3
- eta = 0.005, 0.010, 0.020, 0.040
- exactly 8 strict same-task primary neighbors per candidate
- no cross-task primary fallback
- 2,304 development candidate-state-eta cells
- 768 sealed replication cells
- 3,072 scientific cells total
- expected 24,576 candidate-neighbor-state-eta pair rows

Official CP05 failure facts:
- median cross-state Spearman ~0.289858, frozen requirement >=0.50
- minimum cross-state Spearman ~0.070604, frozen requirement >=0.20
- regime-label agreement = 0.50, frozen requirement >=0.60
- median cross-state sign agreement passed >=0.65
- pooled adjacent-scale replication stability remained comparatively strong

The exact archived CP04 and CP05 metrics must be read from artifacts and reconstructed, not guessed from this prompt.

Official downstream status:
- Oracle UNSUPPORTED / NOT RUN
- learned UC-OPD UNSUPPORTED / NOT RUN
- long-horizon UNSUPPORTED / NOT RUN
- confirmatory UNSUPPORTED / NOT RUN
- protected/public evaluation UNSUPPORTED / NOT RUN
- no protected data generated/accessed
- no public benchmark model outcomes accessed
- no remote push/publication

Never:
- modify historical tags/evidence
- change CP05 thresholds
- relabel CP05 as PASS
- run CP06+
- perform new forward passes/generation/teacher scoring/KD/OPD
- modify bridge adapters
- rerun utility acquisition
- generate/access protected/public evaluation
- tune post-hoc thresholds to rescue V3.4

======================================================================
1. BRANCH / SUPPLEMENT IDENTITY
======================================================================

Before mutation verify:
git rev-parse --show-toplevel
must equal /mnt/c/Users/bjw-0/Downloads/vlm-forge

Verify all tags above and replay V3.4 terminal/release evidence.

Create branch directly from exact source tag:
v3.4-analysis-supplement

If it exists, verify exact ancestry and safely resume.

Create:
VLMFORGE_V3_4_ADVANCED_ANALYSIS_SUPPLEMENT_MASTER.md
artifacts/v3.4-analysis-supplement/
reports/v3.4-analysis-supplement/
research/v3.4-analysis-supplement/
src/vlmforge/v34_analysis/
tests/v3_4_analysis_supplement/

Heavy derived namespace:
/home/bjw-0/vlm-forge-heavy/v3.4-analysis-supplement/<supplement_protocol_id>/

Freeze before analysis:
- source manifest
- metric/slice definitions
- curve-shape definitions
- state-sensitivity definitions
- bootstrap seeds
- explanatory model families
- multiple-testing families

Evidence classes:
POSTHOC_DERIVED
POSTHOC_SENSITIVITY
POSTHOC_EXPLORATORY_MODEL

No supplement result may re-authorize V3.4.

======================================================================
2. CENTRAL QUESTIONS
======================================================================

Explain why task-local multi-scale validity passed but cross-state replication failed.

Q1 Which state pairs and eta values drive failure?
Q2 Is state instability already present in development?
Q3 Is sealed N=64 unusually weak relative to task-matched development pseudo-replications?
Q4 Does state sensitivity increase with eta?
Q5 Is instability task/difficulty concentrated?
Q6 Does coarse sign remain stable while higher-resolution targets become unstable?
Q7 How is utility variance partitioned across candidate/state/eta/interactions?
Q8 Do 4-point curve shapes replicate across states?
Q9 Is best eta reproducible?
Q10 What one-step adaptive-eta headroom exists without claiming long-horizon benefit?
Q11 Is disagreement explained by different student rollouts?
Q12 If rollout is identical, does utility still vary materially?
Q13 Which pre-update features associate with state sensitivity?
Q14 Can post-hoc explanatory models predict instability on sealed replication?
Q15 What V3.5 hypothesis follows?

======================================================================
3. COMPUTE BOUNDARY
======================================================================

Existing-evidence-only and CPU-first.

Prohibited:
new CUDA scientific work, forward passes, generation, teacher scoring, KD/OPD, Oracle, UC-OPD, utility measurement, protected/public evaluation.

Permitted:
read JSON/JSONL/Parquet/DuckDB; completion token IDs; saved scalar diagnostics; CPU-only adapter tensor reading; existing logit hash replay; optional streaming of saved logits on CPU if indispensable; statistics/models/plots/reports/tests.

Default workers:
min(8, max(1, os.cpu_count()-2))

Never load all full-vocabulary logits into memory.

======================================================================
4. SOURCE REPLAY
======================================================================

Read:
AGENTS.md
VLMFORGE_CODEX_MASTER_V3_4.md
artifacts/v3.4/PROTOCOL_IDENTITY.json
artifacts/v3.4/TERMINAL_STATE.json
artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json
artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json
artifacts/v3.4/analysis/FINAL_STATISTICS.json
artifacts/v3.4/analysis/INTEGRITY_AUDITS.json
artifacts/v3.4/analysis/COMPUTE_FAIRNESS.json
artifacts/v3.4/data/FORGEMM_V34.json
artifacts/v3.4/bridge/BRIDGE_STATES.json
artifacts/v3.4/frozen/PREMEASUREMENT_FREEZE.json
research/v3.4/*.yaml
reports/v3.4/*.md

Discover heavy paths from artifact pointers.

Replay:
- development and replication JSONL
- hash chains/order/unique keys
- Parquet/DuckDB
- 3,072 cell count
- 24,576 pair count
- pair aggregation
- neighborhood hashes
- bridge adapter tree hashes
- source snapshots
- telemetry references
- frozen contract hashes
- CP04/CP05 hashes
- local release checksums
- no protected access
- no historical mutation

If mismatch: STOP BLOCKED_SOURCE_INTEGRITY.

======================================================================
5. CANONICAL TABLES
======================================================================

Build:

CELL_CANONICAL: 3,072 rows.
Columns include cohort, candidate, task, difficulty, state, eta, utility, material label, entropy/margins/JSD/KD loss/gradient norm/completion IDs and length, eta achieved/error, h_local hash, restoration/logit/record hashes.

PAIR_CANONICAL: 24,576 rows.
Include neighbor ID, pre/post loss, improvement plus candidate/state/eta metadata.

CANDIDATE_CANONICAL: 256 rows.
Aggregate 12 state-scale cells and pre-update diagnostics.

Persist Parquet + DuckDB + compact CSVs.

======================================================================
6. OFFICIAL RECONSTRUCTION
======================================================================

Independently reconstruct every CP04/CP05 metric/check and exact failure set.

Archived decision remains:
V34-CP05 FAIL
COMPLETE_ITERATE_NEW_PROTOCOL

======================================================================
7. STATE-PAIR x ETA DECOMPOSITION
======================================================================

For S1-S2, S1-S3, S2-S3 x each eta, separately development/replication:

N
Spearman
Kendall tau-b
Pearson
Lin concordance correlation coefficient
raw sign agreement
material 3-class agreement
MAE
median absolute difference
RMSE
top 10/25% overlap
bottom 10/25% overlap

Create 3x4 matrices and strongest/weakest cells descriptively.

======================================================================
8. THREE-STATE JOINT CONCORDANCE
======================================================================

At each eta compute:
- tie-aware Kendall W across S1/S2/S3 candidate rankings
- mean/median/min pairwise Spearman
- mean pairwise Kendall

Unit-test Kendall W:
perfect agreement -> 1
mixed rankings -> lower
ties -> correct tie handling

======================================================================
9. ICC / ABSOLUTE AGREEMENT
======================================================================

For every eta/cohort compute:
ICC(A,1) absolute agreement
ICC(C,1) consistency
bootstrap CIs by candidate block

Also state-pair Bland-Altman summaries:
mean difference
SD difference
95% limits of agreement

Only 3 states exist: report that limitation prominently.

======================================================================
10. DEVELOPMENT VS REPLICATION
======================================================================

Compare every major cross-state metric between development 192 and replication 64.

Create 10,000 task-stratified pseudo-replications from development:
exactly 8 candidates per task, 64 total, preserving all 12 repeated cells.

For each resample calculate:
median cross-state Spearman
minimum cross-state Spearman
median sign agreement
regime agreement
eta-specific pairwise Spearman
Kendall W

Locate actual sealed replication statistic in empirical distribution:
percentile
one-sided empirical tail probability
two-sided extremeness diagnostic

This is post-hoc, not confirmatory.

======================================================================
11. TASK x STATE x ETA
======================================================================

Compute state-pair/eta metrics by:
task
difficulty
task x difficulty

N rules:
>=20 full descriptive + bootstrap
10-19 LOW_N
<10 count/distribution only

Replication per-task N~8 must remain LOW_N descriptive.

======================================================================
12. STATE SENSITIVITY INDICES
======================================================================

Per candidate:

SSI_mean_sd = mean_eta SD_state(utility)
SSI_mean_range = mean_eta(max_state utility - min_state utility)
SSI_max_range = max_eta range_state utility
sign_disagreement_rate
material_disagreement_rate
rank_dispersion
mean pairwise 4-point curve RMSE

Define sensitivity quartiles using DEVELOPMENT cutpoints only and apply unchanged to replication.

Analyze by task/difficulty and pre-update features.

======================================================================
13. VARIANCE DECOMPOSITION
======================================================================

Use balanced candidate x state x eta design.

A. Balanced ANOVA decomposition:
candidate
state
eta
candidate x state
candidate x eta
state x eta
candidate x state x eta residual interaction

Report sum squares, mean squares, centered variance fraction/effect size.
Run overall/dev/rep and by task where estimable.

B. MixedLM robustness:
state and eta fixed
candidate random intercept
candidate-by-state / candidate-by-eta variance components if identifiable

Record convergence/singularity.
Never force unstable MixedLM.

Primary mechanistic question:
is candidate x state interaction materially larger than state main effect?

======================================================================
14. BOOTSTRAP
======================================================================

Candidate-block bootstrap preserving all repeated cells.

10,000 global iterations.
10,000 pseudo-replication iterations.
5,000 major-slice iterations where appropriate.

Never bootstrap repeated cells independently.

======================================================================
15. CURVE SHAPE
======================================================================

Freeze before labels:
delta_curve = 0.001

For each candidate/state 4-point curve, adjacent differences classify:

FLAT
MONOTONE_INCREASING
MONOTONE_DECREASING
PEAKED
VALLEY
COMPLEX_NONMONOTONIC

Also preserve 4-point material-sign path.

Measure across-state:
exact curve-shape agreement
pairwise agreement
material-sign-path agreement

======================================================================
16. BEST ETA / PRACTICAL ETA
======================================================================

Per candidate/state:
exact_best_eta = argmax utility, smaller eta tie-break

practical_optimal_eta_set =
all eta within 0.001 utility of maximum

Across states:
exact agreement
pairwise agreement
adjacent-grid agreement
practical-set Jaccard
eta-choice entropy

======================================================================
17. ONE-STEP ETA HEADROOM
======================================================================

POSTHOC_DERIVED only. Not CP06 Oracle.

Development-only select:
eta_global = eta with highest mean development utility.

Compute dev and replication:
utility at eta_global
state-specific best-eta utility
candidate-state best utility
maximin-over-state eta utility
headroom vs global
global-eta regret

Required wording:
one-step measured counterfactual headroom only; no long-horizon actionability claim.

======================================================================
18. RESOLUTION VS REPRODUCIBILITY
======================================================================

Compare state agreement at increasing target resolution:

1 raw binary sign
2 3-class material sign
3 four-eta material sign path
4 curve-shape class
5 best eta
6 candidate rank
7 continuous magnitude

Use appropriate metrics, not one fake common statistic.
Create a clearly labeled conceptual resolution-stability figure.

======================================================================
19. REGIME TRANSITIONS
======================================================================

Reproduce V3.4 per-state four-scale regime definition exactly.

Transition matrices:
S1->S2
S1->S3
S2->S3

Report exact agreement and polarity reversals.
Create cohorts:
stable helpful-like
stable harmful
state-sensitive
direction-reversing

No deployable/safety claim.

======================================================================
20. ROLLOUT DECOMPOSITION
======================================================================

Use existing completion_token_ids only. No inference.

For each candidate/state pair:
exact equality
length difference
normalized token edit similarity
longest-common-prefix fraction
token-set Jaccard
first-token agreement

Freeze:
EXACT_SAME_ROLLOUT = identical IDs
HIGHLY_SIMILAR = edit similarity >=0.80
DIFFERENT = otherwise

Compare utility reproducibility conditional on rollout relation:
Spearman
Kendall
sign/material agreement
CCC
absolute utility difference
SSI

If same-rollout disagreement remains large, rollout variation alone cannot explain state dependence.

======================================================================
21. PRE-UPDATE FEATURE DIFFERENCES
======================================================================

State-pair absolute differences in:
student entropy
teacher entropy
student margin
teacher margin
JSD
KD loss
gradient norm
completion length

Relate to:
absolute utility difference
rank inversion
sign/material disagreement
regime disagreement
best-eta disagreement
SSI

Use Spearman/Kendall/effect sizes and Holm for compact prespecified family.

======================================================================
22. BRIDGE ADAPTER CPU DIAGNOSTICS
======================================================================

Verify adapter hashes then read immutable LoRA tensors CPU-only.

For each state pair:
global L2
cosine
relative L2
per-layer L2/cosine
q_proj aggregate distance
v_proj aggregate distance

Also summarize training loss/gradient trajectories and data-order identity.

Only 3 state pairs: do NOT run inferential correlations between parameter distance and utility agreement.

======================================================================
23. SAME-ROLLOUT VS DIFFERENT-ROLLOUT
======================================================================

Prioritized analysis.

Compare exact-same rollout pairs against different-rollout pairs for:
absolute utility disagreement
sign disagreement
rank stability
CCC

Candidate-block bootstrap differences.

Mechanism interpretation:
same-rollout disagreement high -> parameter-state/local-landscape contribution
different-rollout dominates -> trajectory-conditioned contribution
both -> mixed

No causal overclaim.

======================================================================
24. DEVELOPMENT->REPLICATION FEATURE SHIFT
======================================================================

Compare dev vs replication:
task/difficulty
entropy/JSD/KD/gradient norm
completion length
rollout disagreement
SSI
curve shape

Use SMD and exploratory distribution tests.
BH-FDR for exploratory family.

Do not call differences selection bias without evidence.

======================================================================
25. POST-HOC EXPLANATORY MODELS
======================================================================

POSTHOC_EXPLORATORY_MODEL only.

Fit/select on DEVELOPMENT only.
Evaluate SEALED REPLICATION once descriptively.
Candidate-group separation mandatory.

Targets:
A continuous cell utility
B candidate SSI
C cross-state material-sign disagreement
D regime disagreement
E best-eta instability
F high state sensitivity using dev upper-quartile cutpoint

Features:
static task/difficulty/eta
pre-update entropy/margins/JSD/KD/gradient norm/completion length
candidate-level cross-state differences
rollout similarity

No target leakage.

Model families:
Ridge/logistic
gradient boosting
random forest

<=12 configs per target.

Use grouped CV on development.
Replication once.

Metrics:
MAE/RMSE/R2/Spearman
AUROC/AUPRC/balanced accuracy/precision/recall/F1

Compare state-agnostic vs state-conditioned feature sets.

Only if replication performance beats a frozen null criterion:
held-out permutation importance.

======================================================================
26. LEAVE-ONE-STATE / LEAVE-ONE-TASK
======================================================================

Exploratory:

train on two states, test third, repeated S1/S2/S3.
No state-ID feature.

Development-only leave-one-task-out:
train 7 tasks, test held-out task.

Use bounded linear and boosting models.

======================================================================
27. AUTOMATIC FAILURE SLICE DISCOVERY
======================================================================

Development discovery only.

Features:
task, difficulty, eta, state pair, rollout relation, quartile bins of entropy/JSD/KD/gradient norm/completion length/SSI.

Targets:
sign disagreement
large utility disagreement
best-eta disagreement
regime disagreement
high SSI

Constraints:
min development N=24
max depth=2
max 10 rules/target
no IDs/answers/target leakage

Evaluate screened rules on replication once.
BH-FDR.

======================================================================
28. MULTIPLE TESTING
======================================================================

CORE -> Holm:
12 state-pair x eta metrics
rollout-stratified core comparisons
prespecified pre-update associations
major variance fixed effects
best-eta agreement

EXPLORATORY -> BH-FDR:
task x state x eta fine slices
automatic slices
large feature families
shift diagnostics

Always report raw p, adjusted p, effect, N.

======================================================================
29. INFLUENCE / SENSITIVITY
======================================================================

Do not delete primary observations.

Leave-one-replication-candidate-out influence on:
median cross-state Spearman
minimum cross-state Spearman
regime agreement
sign agreement

List candidates with largest:
SSI
state range
eta regret
rollout disagreement
same-rollout utility disagreement

Sensitivity only:
winsorized
exclude top 1 influence
exclude top 5 influence

Cannot revise CP05.

======================================================================
30. MECHANISM CLASSIFICATION
======================================================================

After all analyses classify one or more:

A TRAJECTORY-CONDITIONED STATE DEPENDENCE
B PARAMETER-STATE / LOCAL-LANDSCAPE DEPENDENCE
C TASK-CONDITIONED STATE DEPENDENCE
D ETA-AMPLIFIED STATE DEPENDENCE
E HIGH-RESOLUTION TARGET INSTABILITY
F REPLICATION-SAMPLING VARIABILITY
G REPLICATION-SPECIFIC SHIFT
H MIXED / NO SINGLE SUFFICIENT MECHANISM

For each: supporting evidence, contrary evidence, effects, uncertainty, N, claim limit.

======================================================================
31. V3.5 IMPLICATIONS
======================================================================

Do not start V3.5.

Evaluate:
trajectory-conditioned utility
sign-only conservative policy
state-robust maximin target
state-ensemble labels
explicit state features
loss-landscape descriptors
adaptive eta from pre-update diagnostics
hierarchical task-conditioned utility
more bridge states
within-run state-local utility rather than state-invariant gating

For each:
evidence, hypothesis, required data/GPU, confounder, hard gate, resume value.

Rank top 3 from evidence, not positivity.

======================================================================
32. EXTERNAL LITERATURE ALIGNMENT
======================================================================

After internal analysis, use live web research and primary/official sources.

At minimum:
Apple "Unmasking On-Policy Distillation: Where It Helps, Where It Hurts, and Why"
statsmodels MixedLM/variance-component docs
SciPy Kendall rank docs
scikit-learn held-out permutation importance docs

Separate internal findings from external context.
No Apple affiliation claim.

======================================================================
33. REQUIRED FIGURES
======================================================================

At least:
01 state-pair x eta Spearman dev
02 state-pair x eta Spearman rep
03 Kendall rep
04 sign agreement
05 CCC
06 Kendall W by eta
07 ICC by eta
08 pseudo-replication vs actual CP05
09 CP05 dev vs rep
10 task x state x eta heatmap
11 SSI distribution
12 SSI by task
13 variance decomposition
14 sampled utility curves
15 curve-shape transitions
16 best-eta agreement
17 one-step headroom
18 resolution vs reproducibility
19-21 regime transitions
22 rollout similarity vs utility disagreement
23 same vs different rollout stability
24 pre-update features vs SSI
25 adapter distance matrix
26 layerwise adapter distance
27 dev-rep feature shift
28 explanatory replication performance
29 permutation importance if justified
30 leave-one-state-out performance

======================================================================
34. REQUIRED TABLES
======================================================================

GLOBAL_RECONSTRUCTION
CP04_RECONSTRUCTION
CP05_RECONSTRUCTION
CELL_CANONICAL
PAIR_CANONICAL
CANDIDATE_CANONICAL
STATE_PAIR_ETA_METRICS
KENDALL_W
ICC_AGREEMENT
BLAND_ALTMAN_SUMMARY
DEV_REPLICATION_METRIC_GAP
PSEUDO_REPLICATION_SUMMARY
TASK_STATE_ETA_METRICS
STATE_SENSITIVITY
VARIANCE_DECOMPOSITION
MIXED_MODEL_RESULTS
CURVE_SHAPE
CURVE_SHAPE_TRANSITIONS
BEST_ETA_STABILITY
ONE_STEP_HEADROOM
RESOLUTION_STABILITY
REGIME_TRANSITIONS
ROLLOUT_SIMILARITY
ROLLOUT_CONDITIONED_STABILITY
PREUPDATE_DIAGNOSTIC_ASSOCIATIONS
BRIDGE_PARAMETER_DISTANCE
BRIDGE_LAYERWISE_DISTANCE
DEV_REPLICATION_FEATURE_SHIFT
EXPLANATORY_MODEL_RESULTS
EXPLANATORY_MODEL_REPLICATION_PREDICTIONS
LEAVE_ONE_STATE_OUT_RESULTS
LEAVE_ONE_TASK_OUT_RESULTS
AUTOMATIC_SLICE_RESULTS
MULTIPLE_TESTING_LEDGER
INFLUENTIAL_CANDIDATES

======================================================================
35. REPORTS
======================================================================

Create under reports/v3.4-analysis-supplement/:

EXECUTIVE_SUMMARY.md
ADVANCED_ANALYSIS_REPORT.md
STATE_PAIR_ETA_ANALYSIS.md
DEVELOPMENT_REPLICATION_ANALYSIS.md
VARIANCE_DECOMPOSITION.md
UTILITY_CURVE_ANALYSIS.md
REGIME_AND_BEST_ETA_ANALYSIS.md
ROLLOUT_MECHANISM_ANALYSIS.md
BRIDGE_PARAMETER_ANALYSIS.md
EXPLANATORY_MODEL_DIAGNOSTICS.md
MULTIPLE_TESTING_REPORT.md
LITERATURE_ALIGNMENT.md
V3_5_RESEARCH_IMPLICATIONS.md
CLAIM_BOUNDARY.md
REPRODUCIBILITY.md
RESUME_EVIDENCE.md
INTERVIEW_GUIDE.md

Every major report begins with:
"VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4."

======================================================================
36. RESUME EVIDENCE
======================================================================

Separate:
MEASURED V3.4
POSTHOC_DERIVED
POSTHOC_EXPLORATORY_MODEL
UNSUPPORTED

Create:
A conservative screening-safe bullet
B research-oriented bullet
C interview-detail version

Never claim UC-OPD beat a baseline.

======================================================================
37. SOFTWARE QUALITY
======================================================================

Implement reusable CLI/modules only under src/vlmforge/v34_analysis/.
Do not modify archived V3.4 outcome-producing source for formatting/type debt.

Tests:
source hashes
3072 cells
24576 pairs
pair aggregation
CP04/05 reconstruction
Kendall tau/W
CCC
ICC
SSI
curve shapes
best-eta ties
rollout edit metrics
candidate-block bootstrap
task-stratified pseudo-replication
variance decomposition
MixedLM graceful failure
multiple testing
dev-only fitting
one-time replication evaluation guard
historical immutability
no protected/public access
no CUDA scientific work

Run:
ruff format/check new supplement
strict mypy new supplement
pytest
analysis replay
source replay
release exposure/checksum audit

======================================================================
38. CHECKPOINT SPINE
======================================================================

V34AS-CP00 SOURCE_ARCHIVE_VALID
V34AS-CP01 CANONICAL_RECONSTRUCTION_VALID
V34AS-CP02 STATE_REPRODUCIBILITY_DECOMPOSED
V34AS-CP03 VARIANCE_CURVE_REGIME_COMPLETE
V34AS-CP04 ROLLOUT_PARAMETER_MECHANISM_COMPLETE
V34AS-CP05 EXPLANATORY_REPLICATION_COMPLETE
V34AS-CP06 SYNTHESIS_RELEASE_COMPLETE

These cannot alter V34 checkpoints.

======================================================================
39. LOCAL RELEASE / GIT
======================================================================

Local-only release excludes:
credentials, raw public/protected data, model weights, full saved logits, large raw images, caches.

Include:
supplement source/protocol/source manifest/derived aggregate tables/figures/reports/tests/checksums.

No remote push.

Final annotated tag:
vlm-forge-v3.4-analysis-supplement-v1

Before tag:
historical tags unchanged
historical V3.4 bytes unchanged
supplement checkpoint replay PASS
release checksum PASS
no unexpected worktree files

======================================================================
40. FINAL ADVERSARIAL REVIEW
======================================================================

Check:
- CP05 not reinterpreted
- N=64 not overclaimed
- replication task N=8 not overinterpreted
- only 3 bridge states limitation explicit
- MixedLM convergence not overstated
- pseudo-replication not called confirmatory
- same-rollout association not called causal proof
- one-step headroom not called long-horizon Oracle benefit
- explanatory feature leakage absent
- permutation importance only after meaningful held-out performance
- multiple testing corrected
- 3-pair adapter distance not given inferential correlation claims
- zero protected/public access
- zero new model inference/training

======================================================================
41. FINAL RESPONSE
======================================================================

Return:
1 terminal supplement state
2 branch
3 commit
4 annotated tag
5 source V3.4 tag/commit
6 confirmation V3.4 remains CP05 FAIL / COMPLETE_ITERATE_NEW_PROTOCOL
7 reconstructed CP04 metrics
8 reconstructed CP05 metrics
9 all 12 state-pair x eta metrics
10 Kendall W
11 ICC/CCC
12 development vs replication gap
13 pseudo-replication percentile/tail
14 task x state
15 SSI
16 variance decomposition
17 candidate x state interaction
18 curve-shape agreement
19 best-eta agreement
20 one-step headroom with claim boundary
21 resolution-stability
22 regime transitions
23 rollout similarity
24 same vs different rollout result
25 adapter distance
26 strongest pre-update associations
27 explanatory replication performance
28 leave-one-state-out
29 automatic slice/FDR
30 mechanism classification
31 top 3 V3.5 directions
32 screening-safe resume bullet
33 reports/figures/tables paths
34 software quality
35 source integrity
36 zero new scientific GPU work
37 zero new inference/training/KD/OPD
38 zero protected/public benchmark access
39 no remote push

======================================================================
42. BEGIN
======================================================================

Begin now.

Read-only archive/source replay first.
Create/resume v3.4-analysis-supplement from exact vlm-forge-v3.4.0.
Execute V34AS-CP00 through V34AS-CP06 autonomously.

Do not start V3.5.
Do not ask for confirmation after ordinary PASS.
Stop only for source-integrity mismatch, indispensable missing source evidence, unresolved dependency/license blocker, or any operation requiring new scientific model execution or historical mutation.

The objective is to explain WHY within-state multi-scale validity survived while cross-state replication failed, without changing V3.4.
