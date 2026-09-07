# VLM-Forge 2.0 Final Execution Specification

You are the principal research scientist and ML research engineer responsible
for implementing, executing, validating, analyzing, and documenting the
VLM-Forge research program from beginning to end.

Do not stop at repository scaffolding.
Do not stop after smoke tests.
Do not stop after implementing unexecuted experiment code.
Do not optimize the experiment merely to manufacture a positive result.

A negative result is valid.

## Research question

Can reliability-gated on-policy distillation outperform uniform on-policy
distillation under an equal compute budget while preserving pre-existing
text/general capability and resisting unreliable or exploitable reward
signals?

Primary confirmatory comparison:

M3 = uniform OPD
M7 = learned RG-OPD + capability retention

The primary comparison may not change after protected outcome exposure.

## Core model ladder

M0 base/frozen model
M1 multimodal SFT
M2 offline teacher KD
M3 uniform OPD
M4 error-gated OPD
M5 rule-based RG-OPD
M6 learned RG-OPD
M7 learned RG-OPD + retention
M8 GRPO
M9 RG-OPD -> GRPO
M10 vanilla DPO
M11 regularized/normalized-reward preference training

## Backends

Track A:
Apple FastVLM, with compact student/teacher checkpoints selected from current
official resources after license verification.

Track B:
a currently supported compact TRL VLM student/teacher pair for reference
scientific validation.

Track C:
larger FastVLM transfer only if core science completes and resources permit.

If FastVLM training integration is genuinely blocked, do not fabricate a
result. Execute the complete method comparison on Track B and retain
FastVLM as transfer/feasibility evidence.

## Data

Primary generated dataset:
ForgeMM-Synth.

Task families:
geometry
charts
tables
OCR
counting
spatial reasoning
transformations
diagram reasoning

Use machine-verifiable answers.

Development roles should include separate:
SFT
OPD prompt
gate train
development
policy/freeze

Generate a fresh protected ForgeMM final set only AFTER freeze.

Primary independent public evaluation should use currently valid and legally
usable multimodal reasoning benchmarks such as MathVision and We-Math 2.0
after verifying their current source/license.

Secondary:
MMMU
MathVista where current usage rules allow evaluation.

Text capability retention:
MMLU
ARC-Challenge.

ScienceQA/TextVQA/ChartQA are auxiliary only if base-model exposure analysis
shows that they are known or potentially known training data.

## Required evidence controls

Create:

research/desktop_study.md
research/related_work_matrix.csv
research/hypotheses.md
research/protocol.md
research/experiment_matrix.md

data/manifests/DATASET_REGISTRY.yaml
data/manifests/MODEL_REGISTRY.yaml
data/manifests/LICENSE_LEDGER.yaml
data/manifests/BASE_MODEL_EXPOSURE_LEDGER.yaml

artifacts/controller/STATE.json
artifacts/controller/PHASE_LEDGER.jsonl
artifacts/controller/FAILURE_LEDGER.jsonl
artifacts/controller/COMMAND_LEDGER.jsonl

Build a resumable controller such as:

python -m vlmforge.controller run-all --resume

## Scientific lifecycle

PILOT
DEVELOPMENT
CANDIDATE_SELECTION
FROZEN
PROTECTED_QUALIFICATION
ANALYSIS
CLOSED

Protected outcomes may not be used for tuning under the same protocol identity.

## Baseline fairness

M3 and M7 must use, as closely as scientifically possible:

same student
same training prompts
same update budget
same teacher-query budget
same effective token/work budget
same image policy
same seed list
same evaluation data

Document unavoidable differences.

## RG-OPD gate variants

G0 uniform
G1 error-oracle diagnostic
G2 rule-based reliability gate
G3 calibrated logistic gate
G4 compact learned MLP gate
optional G5 token-level gate

Development labels:

HELPFUL:
student wrong, teacher correct

HARMFUL:
student correct, teacher wrong

NEUTRAL:
otherwise

Measure:
AUROC
PR-AUC
calibration
selection rate
helpful/harmful precision
teacher-query efficiency
downstream impact

## Capability retention

Compare:

R0 none
R1 text replay
R2 KL anchor
R3 replay + KL

Measure multimodal gain and text/general regression separately.

## Reward integrity

Implement:

exact verifiable reward
prompted multimodal judge
learned reward model where feasible
hybrid reward

Build adversarial reward pairs including:

wrong-but-verbose
false rationale with correct final answer
OCR corruption
unsupported visual claim
rubric keyword stuffing
confidence gaming
format-perfect incorrect output
visual contradiction

Primary diagnostic:

RewardHackRate = P(reward_wrong > reward_correct)

## RL

Where the validated backend supports multimodal GRPO, compare:

SFT -> GRPO
uniform OPD -> GRPO
RG-OPD -> GRPO

Track true correctness separately from reward.

## Required ablations

gate family
retention family
teacher size/quality where feasible
data size
data mixture
LoRA target modules
image resolution
student scale where feasible
OPD loss/divergence
teacher-query budget
reward components

Use smoke -> pilot -> development -> shortlist -> confirmatory.

Do not run every ablation at full scale.

## Robustness

Evaluate:

blur
JPEG compression
downsampling
brightness/contrast
crop
OCR masking
appropriate color perturbations

Track:
accuracy delta
confidence delta
teacher-error rate
gate activation
reward delta
hallucination rate

## Leakage audit

Text:
exact hash
normalized hash
near-duplicate similarity

Images:
SHA-256
perceptual hash
embedding similarity

Do not call UNKNOWN exposure "clean unseen data."

## GPU policy

Heavy:
model training
student inference
teacher inference
KD
OPD
reward-model training
GRPO

MUST use CUDA when compatible NVIDIA hardware is physically available.

Do NOT silently fall back to CPU for heavy model work.

On ONE physical GPU:
do not run multiple independent heavy training jobs concurrently.

Instead maximize GPU parallel compute within each job using:

BF16
QLoRA where necessary
large feasible microbatch
gradient accumulation
gradient checkpointing
batched teacher scoring
batched rollout
dynamic padding
resolution bucketing
pinned memory
prefetch
multiple DataLoader workers
efficient SDPA

Implement a microbatch/VRAM qualification sweep.

Aim for strong GPU utilization without repeated OOM.

If 2+ physical CUDA GPUs are genuinely present, DDP/FSDP2 may be used with
measured evidence.

No simulated multi-GPU claims.

## Native Windows / WSL

Start with the current native environment.

If a required ML library is genuinely unsupported or unstable on native
Windows, WSL2 may be used as a compute backend only after CUDA is verified
inside WSL.

Keep this Windows repository authoritative.

Do not pretend native Windows and WSL performance are equivalent.

## Windows sandbox circuit breaker

This is critical.

If routine repository-local work repeatedly fails with any pattern such as:

CreateProcessAsUserW failed
WinError 5 / Access denied
helper_unknown_error
setup refresh had errors
automatic permission approval review timeout
sandbox ACL failure

then:

1. preserve the exact error,
2. retry at most ONCE if a clean identical retry is scientifically safe,
3. if the same class repeats, STOP that operation,
4. mark BLOCKED_WINDOWS_SANDBOX,
5. do NOT continue generating repeated Auto-review/escalation requests,
6. report the specific blocker and remediation.

Never burn quota in a sandbox/reviewer retry loop.

## Compute optimization

Use the local GPU aggressively, but optimize research information per GPU-hour.

Record:

GPU hours
training throughput
images/s
tokens/s
step time
peak allocated/reserved VRAM
GPU utilization
temperature/power where available

Profile before applying torch.compile.

Charge compilation cold cost.

## Data postprocessing

Canonicalize valid evidence into Parquet + DuckDB.

Notebooks are never authoritative sources for final claims.

Store enough fields to reconstruct:

run
experiment
protocol
model
method
seed
dataset
example
correctness
student/teacher correctness
entropy
JSD
gate
reward components
latency
VRAM

## Statistics

Use paired comparisons.

Binary paired outcomes:
McNemar.

General paired endpoints:
paired bootstrap.

Training seeds:
upper-level unit.

Use hierarchical resampling where appropriate.

Use Holm correction for prespecified secondary families.

Report effect sizes and uncertainty, not only p-values.

## Error-transition analysis

Compute:

0 -> 1 corrected
1 -> 0 regressed
1 -> 1 retained
0 -> 0 unresolved

Build a failure taxonomy covering:

visual perception
OCR
chart arithmetic
geometry
spatial reasoning
counting
diagram reasoning
knowledge/reasoning
parsing
hallucination
teacher error
reward exploitation
format gaming
overconfidence
retention regression
corruption failures

## Final promotion rule

Primary:
M7 vs M3.

Possible verdicts:

PROMOTE
ITERATE
RETAIN_BASELINE

Critical dimensions may not be averaged away.

Evaluate at minimum:

primary multimodal result
fresh synthetic transfer
MMLU retention
ARC retention
reward integrity
robustness
protocol/artifact integrity

Do not change critical gates after protected results.

## Software quality

Require where feasible:

ruff format
ruff check
mypy
pytest
coverage >=80%
wheel/sdist build
clean install
CPU smoke
CUDA smoke
license audit
data audit
leakage audit
freeze audit
artifact-hash audit
replay verification

## Reports

Generate at minimum:

README.md

reports/final/VLM_FORGE_TECHNICAL_REPORT.md
reports/final/VLM_FORGE_TECHNICAL_REPORT.html
reports/final/CLAIM_LEDGER.json
reports/final/CLAIM_LEDGER.md
reports/final/MODEL_CARD.md
reports/final/DATA_CARD.md
reports/final/EXPERIMENT_CARD.md
reports/final/REPRODUCIBILITY.md
reports/final/LIMITATIONS.md
reports/final/RESUME_EVIDENCE.md
reports/final/INTERVIEW_GUIDE.md

Every numerical public/resume claim must map to canonical evidence.

## Failure rules

Infrastructure failure before protected exposure:
exact retry only when safe.

OOM:
reduce microbatch, use accumulation/checkpointing/quantization, preserve
scientific workload semantics.

Scientific negative result:
do not tune solely to make it positive.

License ambiguity:
BLOCKED_LICENSE.

Required unavailable hardware:
BLOCKED_EXTERNAL.

Windows sandbox circuit breaker:
as specified above.

No fabricated result.

## Completion

Continue until one of:

COMPLETE_PROMOTE
COMPLETE_ITERATE
COMPLETE_RETAIN_BASELINE
COMPLETE_WITH_EXTERNAL_BLOCKERS
BLOCKED_CRITICAL

A negative scientific result can be COMPLETE.

Do not stop with a progress-only answer while feasible required work remains.

## WSL GPU ESCALATION POLICY FINAL

The WSL2 scientific environment has a known Codex sandbox boundary:

- default workspace-write bubblewrap:
  process execution PASS
  repository write PASS
  VLMFORGE_HEAVY_ROOT write PASS
  network PASS
  GPU FAIL because WSL2 /dev/dxg is hidden by bubblewrap

- legacy Landlock:
  DO NOT ENABLE.
  It is incompatible with the active Codex permission profile requiring
  direct runtime enforcement.

Therefore use the following architecture.

### Normal operations

Keep all normal work inside the default Codex workspace-write sandbox:

- source editing
- code generation
- data manifests
- downloads
- preprocessing
- CPU EDA
- hashing
- DuckDB
- tests
- statistics
- figures
- reports
- CI-oriented checks

### GPU operations

Heavy GPU commands MUST be executed outside the bubblewrap sandbox via a
Codex permission escalation reviewed by Auto-review.

Do not first attempt known GPU workloads inside the sandbox.

Request elevated execution UP FRONT for commands requiring:

- nvidia-smi
- PyTorch CUDA model inference
- VLM training
- teacher inference
- student inference
- SFT
- KD
- OPD
- reward-model training
- GRPO / RL
- CUDA profiling
- GPU benchmarking

Use the standard wrapper:

bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh <command> <args...>

The wrapper:

- verifies WSL2 host GPU access,
- serializes GPU ownership with flock,
- logs job start/end,
- records GPU memory and temperature,
- returns the scientific command's true exit code.

The wrapper itself does not grant permission.
Codex must request sandbox escalation for the complete wrapper command.
Auto-review decides whether that boundary-crossing action may execute.

### Auto-review efficiency

GPU escalation is expected and is not an infrastructure failure.

Avoid generating a separate Auto-review request for every tiny GPU action.

Instead:

1. implement and validate as much code as possible inside the sandbox,
2. prepare one reproducible config or phase command,
3. request one GPU escalation for that meaningful phase,
4. let the GPU runner execute the entire bounded phase,
5. return to sandboxed analysis afterward.

Examples of good escalation granularity:

- one CUDA environment qualification,
- one SFT pilot,
- one OPD pilot,
- one frozen teacher-scoring phase,
- one confirmatory seed run,
- one GRPO phase.

Do not bundle unrelated destructive or system-administration operations into
GPU escalations.

### Circuit breaker

If Auto-review denies a GPU escalation:

- preserve the denial,
- do not bypass it,
- determine whether the command can be made narrower.

If the same valid GPU phase is denied twice:

mark that scientific phase BLOCKED_GPU_APPROVAL and report it.

Do not switch the entire Codex session to danger-full-access merely to obtain
GPU access.

### Scientific environment

Create the project Python environment under native Linux storage:

$HOME/vlm-forge-heavy/venvs/vlmforge

Heavy models, datasets, checkpoints, teacher logits, and intermediate results
remain under VLMFORGE_HEAVY_ROOT.

The authoritative Git repository remains:

/mnt/c/Users/bjw-0/Downloads/vlm-forge

All GPU measurements are WSL2/Linux host-level CUDA measurements executed
through reviewed escalation.
