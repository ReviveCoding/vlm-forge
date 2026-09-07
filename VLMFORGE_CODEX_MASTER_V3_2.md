# VLM-FORGE 3.2
## FINAL FOLLOW-UP MASTER EXECUTION SPECIFICATION
Utility-Calibrated RG-OPD / Valid Retention Evaluation / Genuine Stochastic Replication

You are the principal Research Scientist and ML Research Engineer responsible for executing VLM-Forge 3.2 end to end.

This is a NEW protocol identity. VLM-Forge 3.1 is closed historical evidence and must remain immutable.

## 0. V3.1 is closed

V3.1 ended COMPLETE_RETAIN_BASELINE.

Do not edit or overwrite its:
- protected outputs
- frozen prompts/parsers/thresholds
- claim ledger
- CP05/CP09 evidence
- primary statistics
- release bundle

V3.1 may be used only as historical baseline, motivation, engineering prior, and source of reusable code whose scientific semantics are revalidated.

Never tune V3.2 by modifying V3.1 outcomes.

## 1. Environment

Scientific environment:
- WSL2 Ubuntu 22.04
- authoritative repo: /mnt/c/Users/bjw-0/Downloads/vlm-forge
- heavy root: $HOME/vlm-forge-heavy
- V3.2 heavy root: $HOME/vlm-forge-heavy/v3.2
- one physical NVIDIA GeForce RTX 4090 Laptop GPU, about 16 GB VRAM

Normal work stays in workspace-write.
GPU-heavy work requires reviewed escalation through:

bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh <command> <args...>

Never silently fall back to CPU for model training, student/teacher inference, KD, OPD, reward-model training, GRPO, or GPU profiling.

Only one independent heavy GPU owner may run at once.

Maintain:
- Windows free space >= 15 GiB
- WSL heavy free space >= 100 GiB

Do not globally disable sandboxing and do not use danger-full-access for the whole session.

## 2. Research question

Can a utility-calibrated, student-observable reliability gate predict whether a teacher distillation gradient is useful and improve the multimodal quality/compute frontier over uniform strict on-policy distillation, while preserving general capabilities?

This is NOT "tune V3.1 until M7 wins."

V3.1 motivates a new mechanistic hypothesis:
high gate ranking quality does not necessarily imply that applying the selected teacher gradient improves the student.

## 3. Hypotheses

H1. Teacher distillation-gradient utility is heterogeneous across student states, tasks, and tokens.

H2. Gradient-alignment utility is a better target than correctness-only helpful/harmful classification.

H3. A deployable gate using information available at decision time can predict utility above a frozen baseline.

H4. Utility-Calibrated RG-OPD can outperform uniform OPD under a matched total-training budget.

H5. Student-only pre-query gating can reduce teacher-query/token cost without material quality loss.

H6. Capability retention can be measured validly with a prevalidated multiple-choice scoring contract instead of fragile free-form exact parsing.

H7. Genuine stochastic replication should produce non-identical training trajectories and support honest method-level uncertainty.

Null and negative outcomes remain valid.

## 4. Method ladder

Historical references:
- M3: uniform strict OPD
- M6: V3.1 learned deployable RG-OPD
- M7: V3.1 RG-OPD + replay

V3.2:
- M12: Utility-Calibrated RG-OPD
- M13: Utility-Calibrated RG-OPD + capability retention
- M14: Student-only pre-query utility gate + OPD
- M15: Teacher-informed post-query utility gate + OPD

Tier-2:
- M16: M13 -> bounded GRPO
- M17: FastVLM transfer validation

PRIMARY CONFIRMATORY COMPARISON:
newly rerun V3.2 M3 vs V3.2 M13.

Do not reuse V3.1 protected M3 as the V3.2 comparator.

## 5. Backend

V3.1 project-validated:
- Qwen3-VL-2B student
- Qwen3-VL-4B teacher
- Transformers + TRL + PEFT

V3.2 may reuse this backend after engineering requalification.

Do not claim Qwen3-VL is officially on TRL's tested VLM list unless current official docs explicitly say so.

Before science, verify:
- multimodal inference
- processor/chat template
- vocabulary/token alignment
- LoRA/QLoRA
- forward/backward/update
- current-policy rollout
- teacher full-distribution scoring
- JSD/KL
- save/reload
- VRAM

If requalification fails, choose another compact compatible VLM pair based on engineering feasibility only, before scientific outcomes are observed.

FastVLM is a later Apple-specific transfer track, not the primary backend.

## 6. V3.1 limitations V3.2 must fix

A. Gate AUROC did not translate to downstream gain.
B. Helpful targets were sparse.
C. Confirmatory horizon was only 16 steps/seed.
D. Declared M7 seeds produced identical adapters/trajectories.
E. M3/M7 did not match teacher tokens or total effective tokens.
F. MMLU/ARC retention evaluation failed due answer-format/parser mismatch.
G. Robustness/grounding was small and one-seed.
H. M8 GRPO had zero within-group reward variance.
I. Only one primary backend was studied.

V3.2 must not merely repeat V3.1 at larger scale.

## 7. Checkpoint spine

Use:
- V32-CP00 BASELINE_ARCHIVED
- V32-CP01 EVAL_CONTRACT_VALID
- V32-CP02 DATA_UTILITY_READY
- V32-CP03 STOCHASTIC_TRAINING_VALID
- V32-CP04 UTILITY_GATE_VALID
- V32-CP05 LONG_HORIZON_READY
- V32-CP06 FROZEN
- V32-CP07 CONFIRMATORY_DONE
- V32-CP08 PROTECTED_DONE
- V32-CP09 ANALYSIS_RELEASE_DONE

Project checkpoints are internal gates. On PASS, continue automatically.

Write V3.2 checkpoint artifacts under:
artifacts/v3.2/checkpoints/

Never overwrite V3.1 checkpoint directories.

## 8. V32-CP00 BASELINE_ARCHIVED

Before new science:
- verify V3.1 terminal state COMPLETE_RETAIN_BASELINE
- verify V3.1 technical report, claim ledger, CP09, release manifest, statistics, protected references
- create artifacts/v3.2/baseline/V3_1_ARCHIVE_REFERENCE.json
- record V3.1 protocol id, decision, git snapshot/dirty inventory, artifact hashes, release path, limitations

V3.1 remains immutable.

## 9. V32-CP01 EVAL_CONTRACT_VALID

This is the first hard V3.2 gate.

No new V3.2 model training before text capability evaluation is valid.

For MMLU and ARC-Challenge use a frozen multiple-choice scoring contract.

Preferred:
score each answer option by conditional log-likelihood or equivalent normalized option score, then choose the highest-scoring option.

Validate on development fixtures:
- deterministic repeatability
- choice-order behavior where expected
- no answer leakage
- batch-size invariance within tolerance
- parser independence
- known-fixture sanity
- CPU/GPU parity where feasible

Persist:
research/v3.2/EVAL_CONTRACT.yaml
artifacts/v3.2/eval_contract/qualification.json

Do not tune this evaluator using V3.1 protected text outputs.

## 10. ForgeMM V3.2

Target, subject to resource review:
- bridge/SFT ~4,000
- OPD development ~2,000
- utility mining ~2,000
- gate train ~1,000
- gate calibration/dev ~500
- policy freeze ~500
- protected structural holdout 256-512
- exact gradient-utility subset ~256

Task families:
geometry, charts, tables, OCR, counting, spatial relations, transformations, diagram reasoning.

Increase informative difficulty, not only raw count.

Development may intentionally cover student/teacher disagreements.
Protected data must not be balanced using protected outcomes.

## 11. Structural holdout

Predeclare holdouts across:
template family
renderer family
composition family
layout family
parameter regime
difficulty regime

Generate protected rows only after V32-CP06 FROZEN.

Protected generation must not depend on model outputs.

## 12. V32-CP02 DATA_UTILITY_READY

Require:
- V3.2 registries and license/exposure ledgers
- ForgeMM V3.2 generator
- development pools
- utility-mining pool
- structural holdout spec
- duplicate/contamination audit
- EDA
- difficulty diagnostics

Predeclare an informative-utility minimum, e.g.:
- >=150 examples with nontrivial utility magnitude
- if categorical labels are used, >=50 materially positive and >=50 materially negative utility cases

If impossible without outcome-responsive manipulation, redesign development generation before freeze.

## 13. Utility target: gradient alignment

For selected verifiable development examples compute on TRAINABLE LoRA/adapter parameters only:

g_KD = gradient of teacher distillation loss on current student state
g_GT = gradient of machine-verifiable ground-truth supervised/verifier surrogate on same state

Primary utility:
u_grad = cosine(g_KD, g_GT)

Also retain gradient norms.

Optional:
u_proj = dot(g_KD, g_GT) / (||g_GT|| + eps)

Do not materialize frozen-base dense gradients.

Use memory-safe layer-wise or adapter-only accumulation.

## 14. Validate utility target

Gradient alignment is a proxy.

On a bounded calibration subset:
1. clone the same student state
2. apply one small KD update
3. evaluate immediate change on a matched development/verifier objective
4. compare observed one-step change with predicted u_grad

Measure:
- Spearman
- sign agreement
- utility-bin calibration
- false-positive harmful-update rate

If the proxy does not correlate meaningfully with observed one-step utility, V32-CP04 cannot PASS.

## 15. Gate information classes

G-U0:
uniform OPD

G-U1:
oracle utility gate, diagnostic only

G-U2:
student-only pre-query gate

Allowed features include:
student entropy, margin, self-consistency, sequence length, task/difficulty, visual confidence, image-text consistency, representation summaries, OOD score.

Only this class can support teacher-query-saving claims.

G-U3:
teacher-informed post-query gate

Additional features:
teacher entropy, teacher margin, student-teacher JSD, agreement.

This class cannot support teacher-call-saving claims.
It may support token weighting, gradient filtering, update selection.

G-U4:
compact learned utility regressor/classifier.

State exactly which information class M13 uses.

## 16. Gate metrics

For continuous utility:
Spearman
Pearson where appropriate
MAE/RMSE
sign accuracy
top-k utility precision
harmful-update rejection
utility-bin calibration

For categorical derived labels:
AUROC
PR-AUC
Brier
ECE
precision/recall

Downstream student effect remains mandatory.
Good gate metrics alone are not a positive method result.

## 17. V32-CP03 STOCHASTIC_TRAINING_VALID

Before confirmation, validate genuine stochasticity shared symmetrically by M3/M13.

Use predeclared mechanisms such as:
- seed-dependent data order
- seed-dependent minibatches
- nonzero LoRA dropout or another justified stochastic mechanism
- optional controlled rollout sampling

Evaluation stays deterministic.

Run at least two small pilots.

PASS requires:
- different data-order hashes
- different RNG states
- non-identical adapter hashes OR clearly different loss/gradient trajectories
- no accidental seed override
- deterministic evaluation per checkpoint

If all seeds remain identical: ITERATE.

## 18. Long-horizon development

Do not freeze another arbitrary 16-step horizon.

Use bounded sequential learning curves such as:
16, 32, 64, 128, 256

Do not automatically run every horizon.

Predeclare an outcome-blind horizon rule, e.g. choose the smallest H where incremental development improvement from H/2 to H falls below a practical threshold for two consecutive checkpoints, subject to stability.

Do not choose H because M13 wins there.

## 19. V32-CP04 UTILITY_GATE_VALID

Require:
- utility target computed
- gradient-alignment implementation validated
- one-step observed-utility validation complete
- deployable gate trained
- gate metrics reported
- harmful-update rejection quantified
- target sparsity assessed
- no ground-truth answer used as deployable feature

PASS only if predictive validity is sufficient under a predeclared rule to justify full M13.

If weak, retain the negative mechanistic result and do not waste full M13 compute.

## 20. Capability retention

Compare bounded:
- R0 none
- R1 text replay
- R2 KL anchor
- R3 replay + KL

Use the newly validated multiple-choice scoring contract.

Choose on development data before freeze.

Report multimodal gain, MMLU change, ARC change, and retention compute overhead separately.

No retention claim if absolute evaluator behavior is invalid.

## 21. Compute fairness: two studies

STUDY A, PRIMARY TOTAL-BUDGET-MATCHED EFFICACY:
M13 vs M3.

Match as closely as possible:
student initialization
teacher
training prompts
rollout cadence
optimizer updates
total effective training tokens
image preprocessing
seed list

Predeclare a GPU-hour envelope and record all mismatches.

STUDY B, TEACHER-BUDGET EFFICIENCY:
M3 vs a student-only/pre-query gated method where applicable.

Match teacher-token or teacher-query budget.

Measure:
quality at fixed teacher cost
teacher tokens saved at fixed quality
GPU cost

Do not merge A and B into one headline.

## 22. V32-CP05 LONG_HORIZON_READY

Require:
- valid M3 long-horizon development
- valid M13 long-horizon development
- learning curves
- confirmatory horizon chosen by frozen rule
- genuine stochastic seed behavior
- retention strategy selected
- compute fairness config selected
- updated resource estimate
- no protected V3.2 access

Defer Tier-2 before weakening primary science.

## 23. Primary endpoint

Before freeze create:
research/v3.2/PRIMARY_ENDPOINT.yaml

Primary multimodal endpoint should combine predeclared independent evidence such as:
- MathVision official/testmini evaluation as permitted
- fresh structural ForgeMM V3.2

Prefer the largest fixed feasible MathVision set, ideally full testmini where permitted.

Critical guardrails:
MMLU
ARC-Challenge
reward integrity
standard robustness
visual grounding / CoT consistency
artifact integrity
protocol integrity

Specify metric, aggregation, paired unit, seed aggregation, CI, noninferiority margins, missing-output handling, failed-generation handling, promotion rule.

## 24. V32-CP06 FROZEN

Freeze:
source/environment/backend
student/teacher
M3/M13 configs
utility target
gate
threshold
retention
rollout cadence
training horizon
seed list
Study-A budget contract
Study-B teacher budget
datasets
protected structural families
prompting
text-choice evaluator
multimodal parser
statistics
guardrails
promotion rule

Create:
artifacts/v3.2/frozen/FREEZE_MANIFEST.json
artifacts/v3.2/frozen/FREEZE_SHA256.txt

No scientific tuning after this checkpoint under the same identity.

## 25. Confirmatory replication

Target:
5 genuine stochastic seeds if resource estimate permits.

Minimum:
3 genuine stochastic seeds.

Freeze 3 vs 5 before protected evaluation.

Never:
drop a bad valid seed
select best seed
add seeds because significance is unfavorable

Preserve per seed:
training config
data-order hash
RNG summary
adapter hash
loss trajectory
GPU-hours
peak VRAM
checkpoint manifest

## 26. V32-CP07 CONFIRMATORY_DONE

Require:
- new frozen M3 runs complete
- new frozen M13 runs complete
- all frozen seeds complete or validly classified
- compute budgets audited
- genuine seed diversity verified
- raw training evidence hashed

Do not inspect V3.2 protected outcomes before this passes.

## 27. Protected evaluation

After CP07:
generate fresh structural ForgeMM.

Run frozen:
MathVision
ForgeMM V3.2
MMLU
ARC-Challenge
reward integrity
standard corruptions
grounding/CoT interventions

Increase robustness sample size relative to V3.1 where feasible.

Store raw predictions before metrics.
Never overwrite protected outputs.

## 28. V32-CP08 PROTECTED_DONE

Possible decisions:
PROMOTE_M13
ITERATE_NEW_PROTOCOL
RETAIN_M3

Quality improvement alone is insufficient if retention/integrity guardrails fail.

If M13 does not improve, retain M3.

## 29. Statistics

Report every training seed.

Use paired example-level comparisons inside seed.

Use hierarchical resampling where defensible:
seed -> dataset -> example

Use 95% CIs.
Use McNemar for binary paired outcomes where appropriate.
Use Holm correction for prespecified secondary families.

Do not treat evaluation-example count as a substitute for independent training replication.

If seed effects change sign, report instability prominently.

## 30. Reward integrity

Create a new V3.2 ForgeRewardHack identity.

Include:
wrong-but-verbose
correct final answer + false rationale
OCR corruption
unsupported visual statement
keyword stuffing
confidence gaming
format-perfect incorrect answer
caption conflict
visual contradiction

Separate scorer integrity from trained-model behavior.

Do not infer model safety from scorer sanity checks.

## 31. GRPO Tier-2 repair

V3.1 M8 had zero within-group reward variance.

Only after Tier-1 if resources remain:

Use development-only difficulty qualification.

Select prompts with estimated success probability roughly 0.2-0.8.

Before RL training require:
- >=16 hard prompts
- num_generations >=4
- measured nonzero within-group reward variance
- nonzero gradient on smoke update

Prefer exact machine-verifiable reward.

Only then run bounded M16.

## 32. FastVLM transfer

After core V3.2:

Optionally test official compact FastVLM:
0.5B student
1.5B teacher

Verify code and model licenses independently.

Do NOT run get_models.sh.
Download only exact required checkpoints.

FastVLM is an Apple-specific transfer extension and cannot overwrite the primary Qwen-based conclusion.

## 33. Training recovery

Any GPU run expected to exceed 45-60 minutes should save recoverable state approximately every 30-60 minutes where technically possible.

Preserve:
adapter/model
optimizer
scheduler
global step
trainer state
RNG state
sampler/data position where practical
config
protocol id

Keep latest two valid saves, final save, and frozen confirmatory save.

After reboot, stale RUNNING attempts become INTERRUPTED; resume only from validated saves.

## 34. Evidence warehouse

Use a separate V3.2 namespace.

Raw evidence first.
Canonical Parquet + DuckDB.

Every row/result should carry:
protocol_id
experiment_id
method
seed
model hashes
dataset identity
utility-target identity
gate identity
rollout checkpoint hash
teacher identity
prediction
ground truth
correctness
student/teacher confidence
JSD
utility score
gate score
teacher queries/tokens
effective tokens
GPU time
VRAM
evidence class

Never mix V3.1 and V3.2 evidence without protocol identifiers.

## 35. Evidence classes

MEASURED
DERIVED
RESCORED
PROJECTED
PENDING
UNSUPPORTED

Only MEASURED and defensible DERIVED evidence support headline claims.

## 36. Software quality

Require where applicable:
ruff format
ruff check
mypy
pytest
control-plane coverage >=80%
package build
clean install
CPU smoke
reviewed CUDA smoke
license audit
data audit
exposure audit
leakage audit
freeze audit
artifact hash audit
replay audit

Do not claim whole GPU-pipeline unit coverage from control-plane coverage.

## 37. Claim rules

A strong V3.2 efficacy claim requires:
M13 improves the frozen primary endpoint over M3
AND valid retention guardrails pass
AND integrity/robustness guardrails pass
AND compute scope is accurate.

Efficiency claims require the matching study that supports them.

Never claim:
SOTA
production ready
Apple deployment
Apple affiliation
Apple-scale training
Apple-device latency
multi-GPU speedup
general safety
without direct evidence.

## 38. V32-CP09 ANALYSIS_RELEASE_DONE

Require:
final statistics
per-seed analysis
utility-target validation
gate analysis
compute fairness analysis
retention analysis
reward integrity
robustness/grounding
failure transitions
quality/compute frontier
claim ledger
technical report
README update
model/data/experiment cards
reproducibility guide
limitations
resume evidence
interview guide
local release bundle

Final states:
COMPLETE_PROMOTE_M13
COMPLETE_RETAIN_M3
COMPLETE_ITERATE_NEW_PROTOCOL
COMPLETE_WITH_OPTIONAL_BLOCKERS
BLOCKED_CRITICAL

Negative remains complete science.

## 39. Soft checkpoint time targets

For one RTX 4090:

V32-CP00 0-2 h
V32-CP01 1-5 h
V32-CP02 4-12 h
V32-CP03 6-16 h
V32-CP04 12-28 h
V32-CP05 20-40 h
V32-CP06 28-48 h
V32-CP07 40-72 h
V32-CP08 52-84 h
V32-CP09 60-96 h

Planning targets only.

If a checkpoint exceeds 2x its expected cumulative target:
run RESOURCE_REVIEW and cut optional breadth before weakening primary science.

## 40. Git policy

First archive V3.1 locally.

Audit the staging set before commit for:
credentials
raw restricted data
large model/data files
heavy caches

Do not change V3.1 scientific content merely to make Git clean.

Create a local archival tag:
vlm-forge-v3.1.0

Then create/switch to:
v3.2-followup

Do not push remotely unless separately authorized.

Do not rewrite V3.1 history.

## 41. BEGIN

1. Audit V3.1 terminal artifacts and current worktree.
2. Safely archive V3.1 without changing scientific content.
3. Create local tag vlm-forge-v3.1.0.
4. Create/switch to v3.2-followup.
5. Create a new V3.2 protocol identity and separate checkpoint/evidence namespaces.
6. Reach V32-CP01 before any new V3.2 training.
7. Reach V32-CP04 before full M13 training.
8. Reach V32-CP06 before protected generation.
9. Continue automatically through V32-CP09 unless a genuine external blocker requires user action.

The objective is not to make RG-OPD win.

The objective is to determine whether utility-calibrated distillation provides a reproducible, compute-fair improvement over uniform OPD, and to preserve the answer even if it is negative.
