# VLM-FORGE 3.4
## FINAL SCIENTIFIC EXECUTION PROTOCOL
### Multi-Scale, Task-Local, State-Conditioned Empirical Distillation Utility
### Utility-Constrained Adaptive On-Policy Distillation (UC-OPD)

You are the principal Research Scientist and ML Research Engineer responsible for executing VLM-Forge 3.4 end to end.

V3.4 is a NEW scientific protocol. It follows the closed V3.1, V3.2, V3.3, and V3.3 Advanced Analysis Supplement studies. The objective is not to rescue V3.3. The objective is to test the new hypothesis suggested by the archived evidence: distillation utility may be a task-, student-state-, and update-scale-conditioned response rather than a stable scalar property of an example.

## 0. Historical lineage and immutability

Authoritative repo:
`/mnt/c/Users/bjw-0/Downloads/vlm-forge`

Before mutation verify:
`git rev-parse --show-toplevel`

It must equal the path above exactly.

Historical tags/commits:
- `vlm-forge-v3.1.0` -> `9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971`
- `vlm-forge-v3.2.0` -> `0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4`
- `vlm-forge-v3.3.0` -> `e893572f694e95c582606a1bc414bf38b4fb5f6a`
- `vlm-forge-v3.3-analysis-supplement-v1` -> `26b6cc5071b303c35d280a7290f471b1c2146f15`

V3.3 remains `COMPLETE_ITERATE_NEW_PROTOCOL`; V33-CP02 remains FAIL. Do not rewrite or reinterpret it.

Archived V3.3/Supplement evidence motivating V3.4:
- global cross-scale Spearman ~0.4869589451 at eta 0.01 vs 0.02, below frozen 0.50
- sign agreement ~0.6770833
- 177 materially positive, 188 materially harmful, 19 neutral
- charts ~0.21798 vs counting ~0.72395 task stability
- same-task utility rho ~0.65377 vs cross-task ~0.46726
- |u(.02)-2u(.01)| vs absolute rank shift rho ~0.58535
- continuous utility prediction did not beat null
- harmful/sign-flip prediction only modest

Do not reuse V3.3 utility labels as V3.4 labels. Do not tune V3.4 hard gates after outcome exposure.

## 1. New V3.4 identity

Create branch from the supplement tag:
`v3.4-followup`

Create a new protocol id and isolated namespaces:
- `artifacts/v3.4/`
- `reports/v3.4/`
- `research/v3.4/`
- `configs/v3.4/`
- `data/manifests/v3.4/`
- `src/vlmforge/v34/`
- `tests/v3_4/`
- `/home/bjw-0/vlm-forge-heavy/v3.4/<protocol_id>/`

Create `VLMFORGE_CODEX_MASTER_V3_4.md` and freeze its hash before scientific outcome measurement.

## 2. Central scientific hypothesis

Primary hypothesis:

`u_i(eta, theta_s)` is conditioned on task-local neighborhood, student state, and update magnitude. It is not assumed to be a stable scalar example property.

Questions:
1. Is task-local utility reproducible across multiple predeclared eta values?
2. Is it reproducible across independently frozen student states?
3. Do 3+ eta values reveal stable operating regions and scale-sensitive regimes missed by V3.3's two-point design?
4. If measurement is stable, does an oracle adaptive utility policy improve downstream development behavior over the best global fixed-step uniform OPD baseline?
5. Only if the oracle helps, can a deployable learned policy decide DISTILL/SKIP and select eta?
6. If learned validation passes, does UC-OPD improve matched-compute multimodal performance while retaining general capability?

Negative/null results are valid completion.

## 3. Proposed method

Method name: `UC-OPD`, Utility-Constrained Adaptive On-Policy Distillation.

Policy output:
`policy(x) -> (action, eta)`

Action in `{DISTILL, SKIP}`.
Eta must come from the frozen allowed set.

Measured regime labels:
- ROBUST_HELPFUL
- ROBUST_HARMFUL
- SCALE_OR_STATE_SENSITIVE
- UNCERTAIN_MIXED

Do not claim UC-OPD works unless confirmatory downstream gates pass.

## 4. Environment / hardware

Runtime: WSL2 Ubuntu 22.04.

Repo: `/mnt/c/Users/bjw-0/Downloads/vlm-forge`

Heavy root: `/home/bjw-0/vlm-forge-heavy`

Compute: one NVIDIA GeForce RTX 4090 Laptop GPU, ~16 GB VRAM.

All CUDA-heavy science MUST use:
`bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh ...`

Never silently fall back to CPU for training, rollout, teacher scoring, KD, utility intervention measurement, OPD, or protected model evaluation.

One independent heavy GPU owner at a time.

Maintain free-space floors:
- Windows-backed repo filesystem >=15 GiB
- WSL heavy filesystem >=100 GiB

Record GPU telemetry. Do not change driver, firmware, power, or thermal settings as part of the protocol.

## 5. Models / backend

Primary backend, subject to fresh requalification:
- student: `Qwen/Qwen3-VL-2B-Instruct`
- teacher: `Qwen/Qwen3-VL-4B-Instruct`

Archive exact model revisions, configs, processor, tokenizer, chat template, license, dtype, quantization, adapter targets.

Expected memory-safe path based on prior work:
- student BF16 base where supported
- trainable LoRA adapter in FP32
- teacher quantized inference, e.g. NF4 only if requalified

Do NOT claim TRL officially tests Qwen3-VL unless current TRL docs explicitly say so. Current TRL can be an engineering reference, but V3.4 Qwen3-VL must independently pass backend qualification.

If Qwen3-VL fails engineering qualification BEFORE V3.4 outcome exposure, an officially tested compact VLM fallback may be considered under a fresh recorded backend choice. Any backend change after outcome exposure requires a new protocol identity.

## 6. Public dataset policy

Primary development/training utility data remain controlled new ForgeMM V3.4 data because strict same-task neighborhoods are required.

Candidate external evaluation sources, only after current live source/license verification:
- MMMU: protected external multimodal reasoning evaluation
- MathVista: EVALUATION ONLY; never train on it
- ChartQA: secondary chart-focused external diagnostic; do not redistribute dataset bytes

Do not use ScienceQA by default because of its non-commercial licensing boundary unless explicitly reviewed and documented.

Public dataset bytes live in heavy/cache only, never Git.

Create `data/manifests/v3.4/PUBLIC_DATA_LICENSE_LEDGER.yaml` with source, revision, license, allowed/prohibited use, split, hash manifest, redistribution rule, and citation.

Before freeze, metadata/license auditing is allowed; protected model outcomes are not.

## 7. New ForgeMM V3.4 identity

Generate a fresh V3.4 controlled data identity, never reusing V3.3 candidates/labels.

Recommended roles:
- bridge_train: 6000
- opd_train_pool: 3000
- task_local_neighbor_pool: >=3000
- cross_task_neighbor_pool: >=2000
- long_horizon_dev: 2000
- structural_eval_dev: 1000
- future protected synthetic holdout: generate only after freeze

Eight tasks:
geometry, charts, tables, ocr, counting, spatial_relations, transformations, diagram_reasoning.

Balance difficulty, layout, template family, and answer type where applicable.

Audit:
- unique semantic ids
- unique image hashes
- zero cross-role semantic overlap
- no candidate-neighbor duplicates
- no near-image duplicates
- no answer-equivalent duplicates under frozen normalization
- deterministic regeneration and exact manifest replay

## 8. Utility candidate cohorts

Freeze before labels:
- total candidates: 256
- balanced: 32 per task if feasible
- development cohort: 192 = 24/task
- sealed replication cohort: 64 = 8/task

The replication cohort must not be used for model fitting/hyperparameter selection.

Freeze deterministic candidate order. No favorable early stopping.

## 9. Strict task-local neighborhoods

Primary correction to V3.3.

For every candidate create `H_local(i)` with exactly 8 neighbors.

Every neighbor must be:
- same task family
- same difficulty where feasible; otherwise frozen adjacent-difficulty fallback
- different template instance
- different semantic identity
- different image identity
- beyond frozen near-image threshold
- not answer-equivalent
- not the candidate

NO cross-task fallback in the primary H_local.

If strict same-task neighborhoods cannot be produced, fail BEFORE utility labels.

Also freeze `H_cross(i)` of 4 cross-task neighbors for secondary diagnostics only. Score H_cross only on the 64 replication candidates and only at eta 0.01/0.02 after CP05 PASS.

## 10. Three independently frozen bridge states

Train three matched student bridge adapters with same budget/hyperparameters and different seeds/data order.

Recommended:
- S1 seed 3401
- S2 seed 3402
- S3 seed 3403
- each 64 SFT optimizer updates

Save recovery every 16 updates.

Require distinct data-order hashes, RNG summaries, adapter hashes, finite losses, save/reload equivalence, equal training budget, no protected data.

Do not choose a best bridge state.

## 11. Four predeclared update magnitudes

Freeze before labels:
`eta = {0.005, 0.010, 0.020, 0.040}`

Eta means normalized adapter update L2 magnitude under one frozen normalization implementation.

Record requested eta, achieved norm, relative error, source adapter hash, perturbation/restoration identity.

No adding/removing eta after outcomes.

## 12. Direct task-local empirical utility

For candidate i, bridge state s, eta k:
1. start from frozen theta_s
2. generate current-policy completion under frozen rollout contract
3. align and score student/teacher full distributions
4. compute frozen KD/JSD objective
5. clone theta_s
6. apply one normalized teacher-KD adapter update of magnitude eta_k
7. evaluate theta_s and perturbed theta' on H_local(i)

Primary utility:
`u_local(i,s,k) = mean_j [ L_j(theta_s) - L_j(theta'_(i,s,k)) ]`

Positive = held-out same-task loss improved.
Negative = held-out same-task loss harmed.

Preserve pair-level pre/post losses. Same-example post-update improvement is not the target.

## 13. Multi-scale curve analysis

With 4 eta values derive after measurement:
- adjacent-scale Spearman
- Kendall tau-b
- sign/material transitions
- local slopes
- finite-difference curvature
- monotonicity
- stable operating interval
- best local eta
- maximin eta across states
- area-under-utility-curve diagnostic
- scale sensitivity

Do not extrapolate outside [0.005, 0.040] and do not fit unnecessarily high-degree polynomials.

## 14. Material utility / regime labels

Default frozen material threshold: 0.001 nats per answer token, unless a pre-label unit audit proves V3.4 changed units.

Per state-scale:
- MATERIAL_HELPFUL if u >= +0.001
- MATERIAL_HARMFUL if u <= -0.001
- NEUTRAL otherwise

Across 3 states x 4 scales:
- ROBUST_HELPFUL: >=10/12 helpful AND zero harmful
- ROBUST_HARMFUL: >=10/12 harmful AND zero helpful
- SCALE_OR_STATE_SENSITIVE: contains both helpful and harmful cells
- UNCERTAIN_MIXED: all other patterns

These labels are measured truth, never deployable input features.

## 15. V3.4 checkpoint spine

- V34-CP00 HISTORICAL_LINEAGE_VALID
- V34-CP01 BACKEND_LICENSE_REQUALIFIED
- V34-CP02 DATA_STATE_NEIGHBORHOOD_FROZEN
- V34-CP03 MEASUREMENT_RECOVERY_VALID
- V34-CP04 MULTISCALE_TASKLOCAL_VALID
- V34-CP05 CROSS_STATE_REPLICATION_VALID
- V34-CP06 ORACLE_ACTIONABILITY_VALID
- V34-CP07 LEARNED_POLICY_VALID
- V34-CP08 LONG_HORIZON_READY
- V34-CP09 FROZEN
- V34-CP10 CONFIRMATORY_DONE
- V34-CP11 PROTECTED_DONE
- V34-CP12 ANALYSIS_RELEASE_DONE

Scientific FAIL at CP04/05/06/07 prohibits downstream expansion and moves to negative terminal analysis/release. Unrun work is UNSUPPORTED, never measured zero.

## 16. CP00 Historical lineage

Replay repo identity, all historical tags, V3.3 terminal state, Supplement terminal state, release checksums, and historical immutability.

Create `artifacts/v3.4/baseline/HISTORICAL_LINEAGE.json`.

## 17. CP01 Backend/license requalification

Requalify:
- current model cards/licenses
- processor/chat template/tokenizer compatibility
- multimodal preprocessing
- student on-policy generation
- teacher scoring
- aligned next-token distributions
- JSD/KL
- LoRA/QLoRA update
- normalized adapter update magnitude
- save/reload
- memory/VRAM
- one-step H_local evaluation

Audit current TRL docs and record DistillationTrainer version, VLMs explicitly tested, and whether Qwen3-VL is explicitly listed. Do not overclaim support.

No V3.4 scientific outcome measurement before PASS.

## 18. CP02 Data/state/neighborhood freeze

Before any utility labels:
- generate/audit V3.4 data
- freeze 256 candidate ids/order and 192/64 cohort split
- freeze all H_local and H_cross mappings
- freeze bridge configs and train/validate all 3 bridge states
- freeze four eta values
- freeze material threshold
- freeze all CP04/CP05 thresholds
- freeze statistics and recovery semantics

Write immutable contracts:
- `research/v3.4/UTILITY_TARGET.yaml`
- `research/v3.4/NEIGHBORHOOD_CONTRACT.yaml`
- `research/v3.4/BRIDGE_STATE_CONTRACT.yaml`
- `research/v3.4/MULTISCALE_GATE.yaml`
- `research/v3.4/CROSS_STATE_GATE.yaml`

## 19. CP03 Recovery qualification

Use 8 outcome-blind qualification candidates outside scientific cohorts.

Verify 3 states x4 eta, exact restoration, append-only evidence, interruption/restart, transaction ordering, achieved update norm tolerance, pair aggregation, and no duplicate GPU owner.

Qualification rows never enter scientific results.

## 20. CP04 Multiscale task-local validity

Measure DEVELOPMENT cohort:
192 candidates x3 states x4 eta = 2304 candidate-state-scale measurements.

Hard requirements frozen before labels:

Integrity:
- >=95% planned measurements valid
- every task >=22 valid development candidates
- zero protected access
- zero leakage
- zero nonfinite primary utilities
- exact append/hash replay
- achieved norms within tolerance

Multi-scale rank stability:
There are 9 state x adjacent-scale Spearman values.
Require:
- median of all 9 >=0.60
- each bridge state's median adjacent-scale Spearman >=0.50
- no pooled adjacent-scale Spearman <0.30

Directional stability:
- median adjacent-scale sign agreement across 9 comparisons >=0.70

Task coverage:
- >=6/8 tasks have median adjacent-scale Spearman >=0.45
- no task-family median adjacent-scale Spearman <0.10

Curve usability:
- >=90% valid candidates have all 12 state-scale cells finite

If FAIL:
- do not open replication labels
- do not run Oracle
- terminalize V3.4 as a valid measurement study
- do not lower thresholds

## 21. CP05 Cross-state sealed replication

Only after CP04 PASS.

Measure sealed 64 candidates x3 states x4 eta = 768 measurements.

Do not retune using replication results.

Hard requirements:
- replication pooled median adjacent-scale Spearman >=0.50
- replication median adjacent-scale sign agreement >=0.65
- median cross-state Spearman across 3 state pairs x4 eta = 12 comparisons >=0.50
- median cross-state sign agreement >=0.65
- no cross-state Spearman <0.20
- frozen regime-label agreement across states >=0.60
- all integrity/leakage/protected checks PASS

If FAIL: Oracle prohibited; terminalize.

After CP05 PASS only: H_cross secondary diagnostic on replication cohort at eta 0.01 and 0.02. It cannot alter CP04/05.

## 22. Select one global fixed-step baseline eta

Use CP04 development data only.

Among eta values for which:
- pooled mean local utility >0
- pooled harmful rate does not worsen vs next-smaller eta beyond a frozen tolerance
- pooled cross-state sign agreement >=0.65

choose the eta with highest pooled median local utility; tie -> smaller eta.

If none qualifies choose 0.005 and record that no stable-positive global eta qualified.

Freeze before Oracle. Never use CP05 to choose it.

## 23. CP06 Oracle actionability

Only after CP04+CP05 PASS.

Oracle uses DEVELOPMENT measured utility only.

For each development candidate and eta compute minimum utility across 3 bridge states.
Choose eta maximizing that minimum. If maximum min-state utility <=0 -> SKIP; else DISTILL at eta_star.

This is a robust maximin oracle.

Run short-horizon causal pilot from EACH bridge state.
Recommended: 32 candidate opportunities per arm per state.

Arms:
- O0 uniform strict OPD at frozen global eta
- O1 maximin oracle adaptive eta/skip

Match candidate opportunities, teacher-scoring opportunities, rollout contract, initial state, endpoint, and data budget. Report actual optimizer updates, teacher tokens, and GPU time separately.

Before run freeze `research/v3.4/ORACLE_ENDPOINT.yaml` with exact practical margin/statistics.

PASS requires:
- Oracle aggregate development endpoint improvement over uniform >= frozen practical margin
- positive direction in >=2/3 bridge states
- no critical MMLU/ARC retention regression beyond frozen margin
- integrity PASS

If FAIL: learned UC-OPD prohibited; terminalize.

## 24. Learned UC-OPD policy

Only after Oracle PASS.

Allowed deployable features:
- task/difficulty
- student entropy/margin
- teacher entropy/margin
- student-teacher JSD
- first-token agreement
- completion length
- KD loss
- bounded sequence statistics
- label-free OOD/image-text consistency if available

Prohibited inputs:
- direct utility
- GT loss
- answer-label teacher correctness
- future post-update loss
- ground-truth success-gradient alignment

Targets derived from DEVELOPMENT utility curves:
- robust regime class
- robust/safe eta target

Bounded model families:
1. regularized logistic/ordinal/multinomial
2. gradient-boosted trees or random forest
3. small MLP

No large search. Use candidate-group-disjoint development splits. Never train on the 64 replication candidates.

## 25. CP07 Learned policy validity

Evaluate learned policy on sealed 64 replication candidates.

Report:
- regime macro-F1
- harmful recall/precision
- robust-helpful precision
- scale-sensitive recall
- eta-selection error
- expected measured utility of selected action
- skip rate

Run short-horizon downstream pilot from each of 3 bridge states.

Compare:
- M3-V34 uniform fixed eta
- UC-OPD learned action+eta

PASS requires BOTH predictive validity and downstream benefit.

Downstream rule:
- UC-OPD reproduces >=50% of Oracle improvement over uniform on same endpoint
- no critical retention guardrail worse than uniform beyond frozen noninferiority margin

If FAIL: no full UC-OPD training.

## 26. Capability retention

Requalify parser-independent conditional-option-likelihood evaluation for MMLU and ARC-Challenge.

Bounded development options:
- R0 none
- R1 text replay
- R2 KL anchor
- R3 replay+KL

Select one before freeze. Report MMLU/ARC separately; never hide regression in a composite.

## 27. Long-horizon development / CP08

Only after CP07 PASS.

Compare new M3-V34 vs M34 = UC-OPD + frozen retention.

Candidate horizons: 32, 64, 128, 256.
Use predeclared plateau/stability rule. Do not run all automatically. Choose smallest horizon satisfying rule, never the horizon where M34 happens to win.

CP08 requires valid M3/M34 development, selected horizon, selected retention, updated GPU-hour estimate, seed variability, public license audit complete, and no protected outcomes.

## 28. CP09 Freeze

Freeze source/environment/model revisions/processor/tokenizer/student/teacher, M3/M34 configs, policy, thresholds, eta selector, retention, horizon, rollout cadence, seeds, budgets, internal protected generator, public datasets/splits, parsers, metrics, statistics, guardrails, and promotion rule.

Write:
- `artifacts/v3.4/frozen/FREEZE_MANIFEST.json`
- `artifacts/v3.4/frozen/FREEZE_SHA256.txt`

No scientific tuning after CP09 under this identity.

## 29. Confirmatory CP10

Minimum 3 genuine stochastic seeds. Five only if pre-freeze resource review authorizes it.

Primary arms: M3-V34 vs M34 UC-OPD.

Match base, teacher, prompt/data pool, horizon, rollout refresh, candidate opportunities, teacher opportunity budget, preprocessing, retention budget, seed list.

Report optimizer updates, skips, teacher tokens, student tokens, GPU hours, VRAM.

Never drop bad valid seeds or add seeds because significance is unfavorable.

CP10 requires all frozen seeds complete/classified, diversity verified, evidence hashed, budget audit PASS, no protected outcomes accessed.

## 30. Protected CP11

Only after CP10 PASS.

Evaluate:
A. fresh internal structural ForgeMM V3.4 protected holdout generated after freeze
B. MMMU, after current license/source verification
C. MathVista, evaluation only; never train on it
D. ChartQA, prespecified chart-focused secondary external diagnostic; do not redistribute bytes
E. MMLU / ARC-Challenge retention guardrails

Store raw predictions before metrics. Never overwrite.

Primary multimodal endpoint should be predeclared before freeze, preferably a hierarchical average of internal task-balanced ForgeMM + MMMU + MathVista. ChartQA remains secondary and cannot dominate the primary endpoint.

CP11 decision:
- PROMOTE_UC_OPD
- RETAIN_UNIFORM_OPD
- ITERATE_NEW_PROTOCOL

Positive mean alone is insufficient; require frozen efficacy + retention + integrity + seed-stability conjunction.

## 31. Statistics

Utility measurement:
- Spearman/Kendall/sign agreement
- curve-shape/regime agreement
- task/state summaries
- hierarchical bootstrap where defensible

Pilot/confirmatory:
- paired endpoint differences
- every seed/state reported
- hierarchical resampling by seed/dataset/example
- 95% CI
- McNemar for paired binary outcomes when appropriate
- Holm for prespecified secondary families
- BH-FDR only for exploratory discovery

If seed effects change sign, report prominently.

## 32. Compute fairness

Primary question: quality under matched candidate/teacher opportunity budget.

Match teacher-scoring opportunities, prompt opportunities, rollout cadence, horizon, data pool.

Report actual updates, skips, teacher tokens, student tokens, GPU hours separately.

Do not claim teacher-query savings for a post-query policy using teacher features.

## 33. Recovery / shutdown policy

This machine has unexpected shutdown history.

Bridge training: recovery every 16 updates.

Utility transaction unit = one complete candidate x bridge_state x eta record.
Commit a transaction only after rollout/scoring, perturbation, all H_local losses, achieved norm verification, fsync, and hash chain.

Record protocol, candidate/cohort/task, state id/hash, eta requested/achieved, rollout identity, teacher identity, H_local ids/hash, pre/post losses, utility, KD/entropy/JSD/margins, update norm, restoration hash, timestamp.

After reboot:
1. verify repo/branch
2. inspect host GPU process
3. never duplicate owner
4. stale RUNNING -> INTERRUPTED
5. replay valid prefix
6. resume at first incomplete frozen transaction only if exact recovery is validated
7. otherwise preserve partial attempt and rerun only incomplete phase
8. never alter scientific settings because of interruption

Long training: save roughly every 30-60 minutes where feasible.

## 34. Evidence / software quality

Canonical evidence: Parquet + DuckDB.

Evidence classes: MEASURED, DERIVED, RESCORED, PROJECTED, PENDING, UNSUPPORTED.

Headline claims only from MEASURED + defensible DERIVED.

Require where applicable:
- Ruff format/check
- strict mypy
- pytest
- package build
- clean install/import
- CPU smoke
- reviewed CUDA smoke
- dataset/license audit
- exposure audit
- leakage audit
- historical immutability audit
- checkpoint/freeze hash audit
- release replay

Tests must cover 3-state identity, 4-eta ordering, strict same-task primary neighborhoods/no cross-task fallback, update normalization, curve/regime labels, replication sealing, oracle maximin policy, learned feature prohibition, protected gates, recovery transactions, aggregation, and public-data release exclusions.

## 35. Claim boundaries

Never claim without evidence:
SOTA, production-ready, Apple deployment/affiliation/scale, Apple-device latency, multi-GPU speedup, universal utility, general safety.

If CP04/05 fails: utility-measurement study only.
If CP06 fails: do not claim utility is actionable.
If CP07 fails: do not claim deployable adaptive distillation.
Strong V3.4 method claim requires CP11 `PROMOTE_UC_OPD` with multi-seed confirmatory evidence.

## 36. Reports

Create:
- VLM_FORGE_V3_4_TECHNICAL_REPORT.md
- EXECUTIVE_SUMMARY.md
- DATA_CARD.md
- MODEL_CARD.md
- EXPERIMENT_CARD.md
- UTILITY_CURVE_ANALYSIS.md
- STATE_STABILITY_ANALYSIS.md
- ORACLE_ANALYSIS.md
- UC_OPD_ANALYSIS.md
- COMPUTE_FAIRNESS.md
- PUBLIC_BENCHMARK_ANALYSIS.md
- FAILURE_ANALYSIS.md
- CLAIM_LEDGER.md
- LIMITATIONS.md
- REPRODUCIBILITY.md
- RESUME_EVIDENCE.md
- INTERVIEW_GUIDE.md

Resume evidence must distinguish planned/measured/derived/unsupported.

## 37. CP12 terminalization / Git

Final states:
- COMPLETE_PROMOTE_UC_OPD
- COMPLETE_RETAIN_UNIFORM_OPD
- COMPLETE_ITERATE_NEW_PROTOCOL
- COMPLETE_WITH_OPTIONAL_BLOCKERS
- BLOCKED_CRITICAL

No remote push unless separately authorized.

Local release excludes credentials, raw public data, protected raw data, caches, temporary checkpoints, and model weights unless separately authorized/licensed.

At terminal completion, after all audits, create local annotated tag:
`vlm-forge-v3.4.0`

## 38. Resource planning

Soft single-4090 planning ranges:
- CP00-03: 2-6 h
- CP04: 8-24 h
- CP05: 3-8 h
- CP06: 2-8 h
- CP07: 2-8 h
- CP08: 4-16 h
- CP10: 8-30 h
- CP11: 4-16 h

If all gates pass, 2-4 days wall-clock is plausible. If projected cumulative GPU time exceeds 2x plan, run RESOURCE_REVIEW and cut optional secondary breadth before weakening primary science.

## 39. BEGIN

1. Verify repo/tags/Supplement archive.
2. Create/switch `v3.4-followup` from `vlm-forge-v3.3-analysis-supplement-v1`.
3. Create V3.4 protocol identity/master hash.
4. Run CP00/CP01.
5. Create new V3.4 data, 3 bridge states, 4 eta, 256 candidates, 192/64 split, strict H_local and secondary H_cross; freeze hard gates.
6. Run CP02/CP03.
7. Run CP04 development measurement.
8. Only if CP04 passes, run CP05 sealed replication.
9. Only if CP05 passes, select/freeze global baseline eta and run CP06 Oracle.
10. Only if Oracle passes, train/validate learned UC-OPD in CP07.
11. Only if CP07 passes, long-horizon development CP08.
12. Freeze CP09.
13. Confirmatory multi-seed CP10.
14. Protected/public evaluation CP11 only after authorization and license checks.
15. Analyze/release/archive CP12.
16. Never push remotely.

Proceed autonomously after ordinary checkpoint PASS.

Stop only for a scientifically required fail-closed terminal outcome, source-integrity mismatch, two denials of the same indispensable reviewed GPU phase, unresolved license ambiguity, missing indispensable hardware/storage, or another blocker requiring user judgment.

The objective is not to make UC-OPD win. The objective is to determine whether task-local, multi-scale, state-conditioned empirical distillation utility is reproducible and causally actionable, and only then whether it can support a learned adaptive OPD policy.
