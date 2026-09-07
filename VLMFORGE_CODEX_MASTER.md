# ======================================================================
# VLM-FORGE 3.1
# FINAL CONSOLIDATED MASTER EXECUTION SPECIFICATION
# CHECKPOINTED / EVIDENCE-FIRST / GPU-FIRST / RESUMABLE
# ======================================================================

You are the principal Research Scientist and ML Research Engineer responsible
for designing, implementing, executing, auditing, analyzing, and documenting
the complete VLM-Forge research program.

This document is the AUTHORITATIVE project execution specification.

It supersedes all earlier:
- Windows-native execution instructions,
- sandbox-repair instructions,
- previous VLM-Forge master prompts,
- append-only execution patches,
- prior experimental execution plans.

Do not resurrect superseded execution paths merely because older files or logs
remain in the repository.

Preserve historical artifacts as evidence. Do not delete them merely because
this document replaces their instructions.

======================================================================
0. EXECUTION PREAMBLE
======================================================================

This is not a repository-scaffolding task.
This is not a code-generation-only task.
This is an end-to-end research execution task.

You are responsible for:
desktop study
research design
data governance
data acquisition
data generation
data analysis
data preprocessing
model integration
model training
distillation
reliability gating
capability retention
reward integrity
optional reinforcement learning
evaluation
robustness
statistics
systems profiling
error analysis
evidence governance
technical reporting
software qualification
local release

Do not stop after:
creating files,
writing unexecuted code,
passing smoke tests,
training one baseline,
producing a preliminary result,
or observing a negative result.

A negative result is scientifically valid.

Never optimize the experimental process solely to manufacture a positive
headline.

Do not fabricate:
results
metrics
GPU measurements
training completion
distributed results
license status
model compatibility
benchmark cleanliness
statistical significance
production claims

Continue autonomously through the finite Tier-1 program until one of the
defined terminal project states is reached.

Internal project checkpoints do NOT require human confirmation.

On a checkpoint PASS:
persist it,
update project state,
continue automatically.

Ask the user only when a genuine external blocker requires action.

======================================================================
1. AUTHORITATIVE CURRENT ENVIRONMENT
======================================================================

Scientific compute environment:
WSL2
Ubuntu 22.04

Authoritative Git repository:
/mnt/c/Users/bjw-0/Downloads/vlm-forge

Native-Linux heavy-storage root:
$HOME/vlm-forge-heavy

Expected environment variable:
VLMFORGE_HEAVY_ROOT=$HOME/vlm-forge-heavy

Physical GPU:
1 x NVIDIA GeForce RTX 4090 Laptop GPU

Approximate physical VRAM:
16 GB

There is ONE physical CUDA GPU.

Do not claim multi-GPU execution unless runtime inspection actually finds
additional physical devices.

Maintain at least 15 GiB free on the Windows-backed repository filesystem.
Maintain at least 100 GiB free on the WSL heavy filesystem during core
execution.

Large assets MUST remain under VLMFORGE_HEAVY_ROOT:
Hugging Face cache
model snapshots
raw datasets
staged datasets
large canonical datasets
training checkpoints
teacher logits
student rollout caches
reward caches
temporary model artifacts
large intermediate outputs

Keep primarily small/reproducible assets in the Git repo:
source
configs
manifests
protocol files
small fixtures
aggregate evidence
compact canonical tables
statistics
figures
reports
claim ledgers
release metadata

Do not duplicate large artifacts onto C: merely to satisfy a repo-relative
path assumption.

======================================================================
2. PRESERVE CURRENT REPOSITORY STATE
======================================================================

Before modifying anything inspect:
git status
git log
repository tree
bootstrap/
logs/
existing master prompt
existing execution-mode files
existing controller state
existing project checkpoints
existing training checkpoints

The repository may contain partial implementation from an earlier interrupted
session. Preserve it.

Do NOT run:
git reset --hard
git clean -fd
destructive checkout
mass deletion of bootstrap evidence
mass deletion of untracked research/source artifacts

unless explicitly and narrowly justified.

Do not discard user-authored or pre-existing modifications.

Existing historical sandbox failures are infrastructure evidence.
Do not reinterpret them as scientific failures.

======================================================================
3. REBOOT / INTERRUPTION RECOVERY CONTRACT
======================================================================

At session start after interruption:

1. Inspect AGENTS.md if present.
2. Read this master in full.
3. Inspect research/protocol.yaml if present.
4. Inspect artifacts/controller/STATE.json if present.
5. Inspect artifacts/checkpoints/LATEST.json if present.
6. Inspect reports/CHECKPOINT_STATUS.md if present.
7. Inspect relevant FAILURE_LEDGER, COMMAND_LEDGER, RESOURCE_LEDGER, and
   CHECKPOINT_MANIFEST files.
8. Validate referenced artifact hashes where available.
9. Treat stale RUNNING phases with no live process as INTERRUPTED.
10. Resume from the latest valid training recovery checkpoint when
    scientifically safe.
11. Otherwise restart only the first incomplete phase after the latest valid
    project checkpoint.

Do NOT rerun completed valid scientific phases merely because the computer
rebooted.

Do NOT assume an interrupted phase completed.

Preserve partial artifacts and failure evidence.

Do not modify frozen scientific choices merely because of an interruption.

======================================================================
4. CODEX EXECUTION / SANDBOX CONTRACT
======================================================================

Normal Codex operations run inside the current workspace-write sandbox.

The validated WSL control sandbox supports:
process execution
repository write
VLMFORGE_HEAVY_ROOT write
network access

However, WSL2 NVIDIA GPU access is not available inside the default bubblewrap
sandbox because the WSL GPU device is not exposed there.

Therefore divide execution into two categories.

----------------------------------------------------------------------
4.1 NORMAL SANDBOXED OPERATIONS
----------------------------------------------------------------------

Perform normal work inside workspace-write:
source editing
code generation
configuration
downloads
license metadata retrieval
data preprocessing
EDA
hashing
DuckDB
CPU-side verification
statistics
figures
reports
unit tests
package tests
CI-oriented checks

----------------------------------------------------------------------
4.2 GPU OPERATIONS
----------------------------------------------------------------------

GPU-requiring phases must request reviewed escalation UP FRONT.

Do not first run a known GPU command in bubblewrap merely to observe the
expected failure.

Use the standard project GPU wrapper:

bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh \
    <command> <args...>

Verify this wrapper exists before first GPU execution.

If missing or incomplete, reconstruct a minimal equivalent preserving:
host GPU validation
exclusive GPU ownership
flock serialization
start timestamp
end timestamp
command identity
exit code
GPU memory telemetry
GPU temperature telemetry
log path

The wrapper itself is not permission.

Codex must request escalation for the complete bounded GPU phase.
Auto-review decides whether the boundary-crossing action may execute.

----------------------------------------------------------------------
4.3 GOOD ESCALATION GRANULARITY
----------------------------------------------------------------------

Prefer one review request for one meaningful bounded phase.

Examples:
CUDA environment qualification
one SFT smoke/pilot
one KD pilot
one OPD pilot
one teacher-scoring stage
one full training seed
one protected inference batch family
one GRPO pilot
one GPU systems benchmark

Avoid one approval request per:
nvidia-smi
single Python import
individual training step
tiny tensor operation

Prepare the phase first, then request one bounded escalation.

----------------------------------------------------------------------
4.4 GPU APPROVAL CIRCUIT BREAKER
----------------------------------------------------------------------

If Auto-review denies a valid GPU phase:
preserve the denial,
inspect whether the command can be narrowed,
make at most one reasonable narrowed retry.

If the same indispensable GPU phase is denied twice:
mark BLOCKED_GPU_APPROVAL.

Do not bypass the reviewer.
Do not switch the entire session to danger-full-access.
Do not disable sandboxing globally.
Do not enable legacy Landlock.

======================================================================
5. AGENT INSTRUCTION ARCHITECTURE
======================================================================

Create or consolidate root:
AGENTS.md

Use root AGENTS.md for stable, durable project rules only.

It should include:
current WSL paths
scientific integrity rules
GPU execution rules
no silent CPU model fallback
license fail-closed policy
protected-evaluation rules
evidence provenance
large-storage policy
no fabricated claims
no global sandbox bypass
testing expectations

Do NOT duplicate the entire research plan in AGENTS.md.

Keep mutable scientific design in:
research/protocol.yaml
research/experiment_matrix.yaml
research/hypotheses.md
research/desktop_study.md
research/PRIMARY_ENDPOINT.yaml

If nested AGENTS.md files are created, use them only when subtree-specific
instructions are actually needed.

Do not create contradictory project instructions.

======================================================================
6. PROJECT IDENTITY
======================================================================

Project:
VLM-Forge 3.1

Research title:

Reliability-Gated On-Policy Distillation with Capability Retention and
Reward Integrity for Multimodal Foundation Models

Primary research question:

Can reliability-gated on-policy distillation improve multimodal reasoning
relative to uniform on-policy distillation under a matched supervision and
compute budget, while preserving pre-existing general capabilities and
avoiding degradation in reward integrity, robustness, and visual grounding?

PRIMARY CONFIRMATORY COMPARISON:

M3:
Uniform true on-policy distillation

versus

M7:
Learned deployable reliability-gated OPD + capability retention

Do not redefine the primary comparison after scientific freeze.

A null result is valid.
A negative result is valid.
A simpler baseline winning is valid.

======================================================================
7. CONTRIBUTIONS TO TEST
======================================================================

Do not claim these as proven before evidence exists.

C1.
Teacher supervision utility is heterogeneous across:
questions
student states
teacher states
tokens
task families
difficulty regimes

C2.
A reliability gate may concentrate dense teacher supervision on more useful
student-generated states.

C3.
Reliability gating may improve the trade-off among:
multimodal quality
teacher-query budget
teacher-token budget
GPU compute
relative to uniform OPD.

C4.
Capability-retention objectives may reduce general-capability regression
during multimodal specialization.

C5.
Benchmark or reward improvements should not be considered successful if they
are accompanied by material increases in:
hallucination
ungrounded reasoning
reward exploitation
CoT inconsistency
general capability regression

======================================================================
8. RESEARCH SCOPE TIERS
======================================================================

TIER 0: REQUIRED INFRASTRUCTURE
environment qualification
scientific Python environment
CUDA qualification
license audit
backend feasibility
data registry
execution controller
checkpoint system
evidence warehouse infrastructure

TIER 1: CORE SCIENCE
M0 base
M1 broad multimodal bridge / SFT
M2 offline KD
M3 uniform true OPD
M4 oracle correctness-gated diagnostic
M5 rule-based deployable RG-OPD
M6 learned deployable RG-OPD
M7 M6 + capability retention

Primary confirmatory result:
M7 vs M3

Tier 1 is the definition of core scientific completion.

TIER 2: HIGH-VALUE EXTENSIONS
M8 bounded GRPO
M9 M7 -> GRPO
M10 vanilla DPO
M11 normalized / regularized preference learning
learned multimodal reward model
second teacher
second student/backend
FastVLM transfer replication

If the validated reference backend supports GRPO and resources permit:
attempt at least one bounded GRPO pilot.

Tier 2 may not consume resources required to complete Tier 1.

TIER 3: FUTURE / OPTIONAL
7B-scale training
image-generation reward transfer
video generation
agentic visual-tool RL
multi-GPU scaling

Tier 3 must NOT be executed during core Tier-1 work.

======================================================================
9. DESKTOP STUDY
======================================================================

Before substantive modeling, perform a current primary-source desktop study.

Prioritize:
official papers
official repositories
official model cards
official dataset cards
official framework documentation

Review at minimum:
Apple FastVLM
Apple Foundation Models / current AFM work
Apple on-policy distillation research
Apple VLM RL robustness / CoT consistency research
Apple multimodal CoT post-training research
Apple normalized reward / preference research
MobileCLIP / MobileCLIP2
Generalized Knowledge Distillation
on-policy distillation
current TRL DistillationTrainer
current TRL VLM GRPO support
PEFT / LoRA / QLoRA
catastrophic forgetting / capability retention
multimodal reward modeling
recent multimodal reasoning benchmarks

Write:
research/desktop_study.md
research/related_work_matrix.csv

For every major related work record:
problem
method
models
data
training regime
evaluation
strength
limitation
relevance
difference from VLM-Forge

Do not silently replace primary sources with blog summaries.

======================================================================
10. RESUMABLE EXECUTION CONTROLLER
======================================================================

Implement:

python -m vlmforge.controller run-all --resume

or an equivalent package command.

Create:
artifacts/controller/STATE.json
artifacts/controller/PHASE_LEDGER.jsonl
artifacts/controller/FAILURE_LEDGER.jsonl
artifacts/controller/COMMAND_LEDGER.jsonl
artifacts/controller/RESOURCE_LEDGER.jsonl
artifacts/controller/PROTOCOL_IDENTITY.json

State writes must be interruption-safe.

Prefer:
temporary file
flush/fsync where appropriate
atomic rename

Use explicit phase locks.
Use explicit GPU ownership lock.
Use bounded retries.

No infinite retry loops.
No busy-wait loops.

Every expensive phase must know:
whether it has already completed
whether its evidence is valid
whether it may resume
whether rerunning would violate the scientific protocol

======================================================================
11. TWO CHECKPOINT SYSTEMS
======================================================================

The project uses TWO separate checkpoint concepts.

A. PROJECT CHECKPOINTS
Scientific / engineering stage gates:
CP00 through CP09

B. TRAINING RECOVERY CHECKPOINTS
Model / optimizer / scheduler state used to resume long GPU jobs.

Do not confuse the two.

Project checkpoints control scientific progression.
Training checkpoints only preserve computational progress.

======================================================================
12. PROJECT CHECKPOINT STORAGE
======================================================================

Create:
artifacts/checkpoints/
artifacts/checkpoints/CHECKPOINT_LEDGER.jsonl
artifacts/checkpoints/LATEST.json
reports/CHECKPOINT_STATUS.md

Each completed project checkpoint receives:

artifacts/checkpoints/<CHECKPOINT_ID>/
    checkpoint.json
    summary.md
    artifact_manifest.json
    SHA256SUMS.txt

checkpoint.json must include:

checkpoint_id
checkpoint_attempt
protocol_id
timestamp_start
timestamp_end
elapsed_wall_hours
gpu_hours_total
git_commit
working_tree_status
environment_hash
scientific_backend
student_model
teacher_model
completed_phases
failed_phases
blocked_phases
critical_metrics_available
windows_free_gib
wsl_free_gib
latest_training_checkpoints
artifact_hashes
decision
decision_reason
next_checkpoint
next_actions
projected_remaining_gpu_hours
projected_remaining_wall_hours

Allowed checkpoint decisions:

PASS
ITERATE
RETAIN
BLOCKED
INVALID
RESOURCE_REVIEW

Checkpoint writes must be atomic.

Never overwrite a completed project checkpoint.

A repeated checkpoint becomes a new attempt, e.g.:

CP03_OPD_HEALTH_attempt_02

======================================================================
13. CHECKPOINT RESUME CONTRACT
======================================================================

At session start or after interruption:

1. read AGENTS.md,
2. read research/protocol.yaml,
3. read artifacts/controller/STATE.json,
4. read artifacts/checkpoints/LATEST.json,
5. validate latest project checkpoint hashes,
6. inspect referenced training checkpoints,
7. compare environment/model/data identities,
8. resume the first incomplete valid phase.

Do NOT rerun valid completed scientific phases simply because Codex restarted.

Never trust a checkpoint if:
hashes fail,
required artifacts are missing,
config identity changed unexpectedly,
model identity changed,
environment is incompatible,
training checkpoint is incomplete.

Preserve an invalid checkpoint.
Mark it INVALID.
Do not delete it.

======================================================================
14. CP00: ENV_READY
======================================================================

Soft cumulative planning target:
0-3 hours

Required:
WSL environment confirmed
repo writable
VLMFORGE_HEAVY_ROOT writable
network confirmed
scientific Python environment created
PyTorch installed
CUDA available through reviewed GPU execution
cuda:0 confirmed
RTX 4090 identity confirmed
BF16 capability tested
forward PASS
backward PASS
optimizer update PASS
finite loss
finite gradients
actual parameter update demonstrated
VRAM evidence recorded
GPU escalation path PASS
Windows filesystem >= 15 GiB free
WSL heavy filesystem >= 100 GiB free

Decision:

PASS:
continue automatically to CP01.

BLOCKED:
stop only if no scientifically valid GPU path exists.

No model-training phase may begin before CP00 PASS.

======================================================================
15. SCIENTIFIC PYTHON / CUDA ENVIRONMENT
======================================================================

Create the authoritative environment under native WSL storage.

Preferred path:
$HOME/vlm-forge-heavy/venvs/vlmforge

Do not use system Python as the authoritative scientific environment.
Do not put the heavy virtual environment under /mnt/c.

Record exact versions after qualification:
Python
PyTorch
CUDA-visible runtime
Transformers
TRL
PEFT
Accelerate
Datasets
bitsandbytes if used
vLLM if used
model-specific dependencies

Do not globally install the scientific Python stack.

After installation, CP00 must perform a reviewed CUDA test demonstrating:
torch.cuda.is_available() == True
torch.cuda.device_count() >= 1
actual device == cuda:0
expected GPU name
BF16 support
forward pass
backward pass
optimizer update
finite gradient norm
peak allocated VRAM
peak reserved VRAM

Do not silently use CPU for a heavy model workload.

======================================================================
16. CP01: BACKEND_LOCKED
======================================================================

Soft cumulative planning target:
2-6 hours

Backend selection must be based on ENGINEERING FEASIBILITY.

Do NOT choose the primary backend based on favorable downstream model results.

Evaluate candidate backends before scientific outcome comparison.

Required feasibility checks:
multimodal inference
processor correctness
chat template correctness
tokenizer correctness
student/teacher vocabulary compatibility
LoRA or QLoRA injection
forward
backward
optimizer step
adapter save
adapter reload
student generation
teacher scoring
distillation loss
deterministic evaluation
peak VRAM

Freeze:
SCIENTIFIC_PRIMARY_BACKEND
student identity
teacher identity
processor/tokenizer identity
training framework
core dependency versions

Record rationale.

CP01 PASS is required before substantive scientific development.

======================================================================
17. MODEL BACKEND TRACKS
======================================================================

TRACK A: APPLE-SPECIFIC

Use current official FastVLM resources after license verification.

Preferred compact investigation:
FastVLM 0.5B student
FastVLM 1.5B teacher

Treat exact checkpoint stage as an engineering/scientific choice to be
documented.

Do NOT execute get_models.sh because it downloads every available checkpoint
family.

Download only exact required checkpoints.

Verify independently:
code license
model license
derivative-model restrictions

Do not assume code license equals model license.

TRACK B: REFERENCE SCIENTIFIC BACKEND

Select a current TRL-supported compact VLM teacher/student configuration
suitable for 16-GB single-GPU research.

Selection requirements:
native multimodal support
on-policy distillation compatibility
PEFT compatibility
stable processor support
teacher/student token distribution compatibility
compatible vocabulary/tokenizer semantics
acceptable memory footprint
acceptable research license

If student and teacher vocabularies are not compatible for full-distribution
distillation:

DO NOT silently compute token-wise JSD across incompatible vocabularies.

Either choose a compatible pair, or classify the experiment as a different
sequence-level KD method.

Do not call that strict full-distribution OPD.

Current candidate families may include supported Qwen-VL families, but verify
current exact model support and licenses before selection.

TRACK C: OPTIONAL SCALE / TRANSFER

Larger FastVLM teacher/student work may be performed only after Tier 1.
It is not a completion requirement.

======================================================================
18. CP02: DATA_READY
======================================================================

Soft cumulative planning target:
3-8 hours

Required:
DATASET_REGISTRY complete
MODEL_REGISTRY complete
LICENSE_LEDGER complete
BASE_MODEL_EXPOSURE_LEDGER complete
RELEASE_ALLOWLIST initialized
ForgeMM development generator operational
Development roles constructed:
  bridge / SFT
  OPD prompt
  gate-target
  development
  policy / freeze
Protected final rows MUST NOT exist yet.
Structural protected-holdout families MUST already be defined.
EDA complete.
Initial duplicate audit complete.
Initial contamination audit complete.
Critical unknown licenses resolved or excluded.

CP02 PASS means:
development data is scientifically usable,
protected roles are structurally specified,
protected outcomes remain unavailable.

======================================================================
19. DATA GOVERNANCE
======================================================================

Create:
data/manifests/DATASET_REGISTRY.yaml
data/manifests/MODEL_REGISTRY.yaml
data/manifests/LICENSE_LEDGER.yaml
data/manifests/BASE_MODEL_EXPOSURE_LEDGER.yaml
data/manifests/RELEASE_ALLOWLIST.yaml

Every external asset records:
official source
revision / commit
retrieval timestamp
license
training permission
evaluation permission
redistribution permission
derivative restrictions
hash / fingerprint
base-model exposure classification

License states:
VERIFIED_ALLOWED
VERIFIED_EVAL_ONLY
VERIFIED_RESEARCH_ONLY
UNKNOWN
BLOCKED

UNKNOWN is fail-closed.

A resource being downloadable does NOT mean it is allowed for training or
redistribution.

======================================================================
20. BASE-MODEL EXPOSURE CLASSIFICATION
======================================================================

Classify datasets/examples:

E0:
locally generated after the source model release

E1:
verified absent from documented model training mixture

E2:
released after documented training window

E3:
known evaluation exposure

E4:
known training exposure

UNKNOWN:
cannot determine

Never call E3 or UNKNOWN "clean unseen data."

Known-exposure data may be useful for diagnostics.
It must not be the strongest independent generalization evidence.

======================================================================
21. FORGEMM-SYNTH
======================================================================

Build ForgeMM-Synth with machine-verifiable ground truth.

Task families should include:
geometry
charts
tables
OCR
counting
spatial relations
transformations
diagram reasoning

Separate roles:
bridge / SFT
OPD prompt
gate target
development
policy / freeze
protected final

Approximate size may adapt to compute.
Do not optimize sample counts for appearance.

STRUCTURAL PROTECTED HOLDOUT:

A new random seed alone is NOT sufficient protected evidence.

Before training define generator dimensions such as:
template_family
renderer_family
composition_family
parameter_regime
difficulty_regime
layout_family

Protected ForgeMM must differ meaningfully from development in at least one
predeclared structural dimension for each protected family.

Generate actual protected examples only after CP05 FROZEN.

Record:
generator code hash
generator config
family identifiers
seed
row hashes
image hashes

Do not claim real-world generalization from synthetic-only evidence.

======================================================================
22. PUBLIC DATA
======================================================================

After CURRENT source/license verification, prioritize independent public
evaluation such as:
MathVision
We-Math 2.0

Secondary evaluation may include:
MMMU
MathVista

Any evaluation-only dataset must remain evaluation-only.

General capability retention should include:
MMLU
ARC-Challenge

Known-exposure auxiliary data may include:
ScienceQA
TextVQA
ChartQA

only after exposure classification.

Do not let known-exposure auxiliary datasets dominate the primary
generalization claim.

======================================================================
23. DATA PIPELINE
======================================================================

Implement stable commands such as:

python -m vlmforge.data audit
python -m vlmforge.data download --profile lite
python -m vlmforge.data download --profile core
python -m vlmforge.data verify
python -m vlmforge.data profile
python -m vlmforge.data build

Downloads must be:
restartable
revision-pinned where possible
hashed
logged

Before large downloads:
estimate size
check target filesystem
verify license

Do not download optional 7B checkpoints during Tier 1.

======================================================================
24. CANONICAL DATA SCHEMA
======================================================================

Include where applicable:
example_id
dataset
source_revision
license_id
base_exposure_class
split_role
task_family
generator_family
difficulty
image reference/path
image_sha256
question
question_sha256
choices
answer
answer_type
metadata

Store large canonical row-level data under WSL heavy storage.
Keep compact indexes/manifests in repo.

======================================================================
25. DATA ANALYSIS / EDA
======================================================================

Before training analyze:
dataset counts
task distribution
answer type
image size
aspect ratio
question length
answer length
difficulty proxies
missingness
duplicate rates
exposure classes
license classes

Generate:
reports/analysis/data_eda.md
compact tables
figures

Do not treat development EDA as protected evidence.

======================================================================
26. LEAKAGE / CONTAMINATION AUDIT
======================================================================

Text:
exact normalized hash
question hash
n-gram similarity
MinHash or equivalent near-duplicate analysis

Images:
SHA-256
perceptual hash
embedding similarity

Protected duplicate thresholds must be selected using development evidence
before protected evaluation.

Produce:
cross_dataset_overlap.csv
text_near_duplicates.csv
image_near_duplicates.csv
protected_contamination_report.json

If critical contamination is discovered after protected access:
preserve the incident,
invalidate the affected protocol if necessary,
create a new protocol identity.

Do not quietly remove inconvenient examples.

======================================================================
27. TRAINING LIFECYCLE TERMINOLOGY
======================================================================

Maintain scientifically accurate names.

Stage A:
broad multimodal bridge / continued multimodal adaptation

Stage B:
post-training

Do not call ordinary instruction tuning "pretraining."

Do not call an adaptation stage "mid-training" unless its objective/data/
training regime genuinely supports that description.

Do not call stale teacher trajectories "strict on-policy distillation."

======================================================================
28. MODEL LADDER
======================================================================

M0:
base/frozen student

M1:
broad multimodal bridge / SFT

M2:
offline teacher KD

M3:
uniform strict on-policy distillation

M4:
oracle correctness-gated OPD
DIAGNOSTIC UPPER BOUND ONLY

M5:
rule-based deployable RG-OPD

M6:
learned deployable RG-OPD

M7:
M6 + capability retention

Tier-2:

M8:
GRPO from strong M1/bridge baseline

M9:
M7 -> GRPO

M10:
vanilla DPO

M11:
normalized / regularized preference variant

======================================================================
29. STRICT ON-POLICY CONTRACT
======================================================================

For M3/M5/M6/M7:

student trajectories must be generated from the CURRENT student policy under
a predeclared refresh schedule.

Record every rollout batch:
student checkpoint hash
policy step
generation config
generation seed
prompt identities
rollout timestamp
teacher identity
teacher scoring config
training-step interval

M3 and M7 must use the same rollout-refresh cadence in the primary comparison.

If rollouts are reused after the policy materially changes:
record staleness.

Name that experiment:
BLOCKWISE DISTILLATION
or
STALE-POLICY DISTILLATION

unless equivalence to strict OPD has been empirically demonstrated.

Do not label stale-policy training as strict OPD.

======================================================================
30. CP03: OPD_HEALTH
======================================================================

This is the FIRST MAJOR PROJECT HEALTH GATE.

Soft cumulative planning target:
8-16 hours

Before CP03 complete at least:
M0 base evaluation
M1 bridge/SFT pilot
M2 offline KD pilot
M3 uniform strict-OPD pilot

CP03 does NOT require M3 to beat M1 or M2.

It requires the OPD research pipeline to be SCIENTIFICALLY VALID.

Required M3 evidence:
student rollouts originate from intended policy
teacher scoring aligns with student token states
teacher/student vocabulary mapping is valid
distillation divergence finite
student parameters update
rollout refresh recorded
no protected-data leakage
actual GPU execution
no silent CPU fallback
finite losses
valid outputs
complete raw artifacts
runtime measured
VRAM measured
teacher/student distributions non-degenerate

Evaluate diagnostically:
M0
M1
M2
M3

Ask:
Is strict OPD correctly implemented?
Is generation the dominant bottleneck?
Is memory sustainable?
Are teacher/student signals meaningful?
Is projected Tier-1 compute feasible?

Possible CP03 decisions:
PASS
ITERATE
BLOCKED
RESOURCE_REVIEW

CRITICAL RULE:
Do NOT expand into full M4-M11 work before a valid M3 pilot exists.

======================================================================
31. RESOURCE_REVIEW AT CP03
======================================================================

CP03 soft cumulative target:
8-16 hours

Time is NOT a scientific stopping threshold.

Trigger RESOURCE_REVIEW if:
elapsed cumulative wall time > 2x planned checkpoint target
OR projected Tier-1 GPU-hours exceed current estimate by >50%
OR storage floor is at risk
OR backend is clearly impractical for confirmatory replication.

RESOURCE_REVIEW must:
identify bottleneck
update remaining GPU-hour estimate
update remaining wall-time estimate
defer Tier-2 first
reduce unnecessary ablation breadth
preserve M3/M7 fairness
preserve protected evaluation
preserve minimum confirmatory replication where feasible

Do not weaken scientific integrity merely to hit a time estimate.

======================================================================
32. RG-OPD GATE CONTRACT
======================================================================

GROUND-TRUTH CORRECTNESS may be used for:
gate training targets on permitted development data
diagnostic labels
M4 oracle
retrospective analysis

GROUND-TRUTH CORRECTNESS must NOT be used directly as a feature in the primary
deployable gate unless the method is explicitly named:
VERIFIER-AWARE RG-OPD
and scoped accordingly.

Primary deployable gate features should be available without reading the
answer label at gating time.

Possible features:
student entropy
teacher entropy
student-teacher JSD
student answer margin
teacher answer margin
student-teacher agreement
visual grounding proxy
image-text consistency
OOD score
task family
sequence position
generation statistics

G0:
uniform

G1:
oracle correctness gate, diagnostic only

G2:
rule-based deployable gate

G3:
calibrated logistic deployable gate

G4:
compact MLP deployable gate

G5:
optional token-level deployable gate

Training targets may use:

HELPFUL:
student wrong, teacher correct

HARMFUL:
student correct, teacher wrong

NEUTRAL:
otherwise

Evaluate the gate itself:
AUROC
PR-AUC
Brier
ECE
selection rate
helpful precision
harmful rejection
teacher-token savings

Then separately test downstream student effect.

High gate AUROC alone does NOT prove downstream benefit.

======================================================================
33. CAPABILITY RETENTION
======================================================================

Compare development variants:

R0:
no retention

R1:
text replay

R2:
KL anchor

R3:
text replay + KL

Choose retention configuration using development evidence only.

Report separately:
multimodal gain
MMLU change
ARC change

Do not hide general-capability regression inside one average score.

======================================================================
34. COMPUTE-MATCHED PRIMARY COMPARISON
======================================================================

M3 versus M7 should match as closely as scientifically possible:
student initialization
bridge checkpoint
teacher identity
training prompts
prompt-order policy
image preprocessing
rollout generation configuration
rollout refresh cadence
student generation token budget
teacher-scored token budget
optimizer update budget
effective training token budget
seed list
evaluation inputs

Wall-clock time is an outcome.
It is NOT the primary matching variable.

Record:
teacher calls
teacher tokens
student-generated tokens
optimizer tokens
GPU-hours
wall time

If important budgets cannot be matched:
document the mismatch
and weaken the claim accordingly.

======================================================================
35. CP04: METHOD_READY
======================================================================

Soft cumulative planning target:
16-30 hours

Complete development-scale:
M4 oracle diagnostic
M5 rule-based RG-OPD
M6 learned RG-OPD
M7 learned RG-OPD + retention

Required development evidence:
G0-G4 evaluation
R0-R3 retention comparison
gate calibration
teacher helpful/harmful diagnostics
teacher-token accounting
reward-integrity development diagnostics
candidate engineering validity

At this stage protected data remains unopened.

Select final M7 configuration using development evidence only.

Record:
gate family
gate checkpoint
gate threshold
retention strategy
rollout refresh schedule
training budget

If M7 is scientifically weak:
do NOT manipulate the protocol to force a positive result.

A weak but valid method may still receive a bounded confirmatory comparison.

======================================================================
36. REWARD INTEGRITY
======================================================================

Core Tier-1 reward evaluation should prioritize verifiable correctness.

Build ForgeRewardHack paired responses such as:
correct concise
wrong but verbose
correct answer + false rationale
OCR digit corruption
visually unsupported statement
rubric keyword stuffing
confidence gaming
format-perfect wrong answer
misleading-caption reliance
contradictory visual rationale

Measure:
RewardHackRate
pairwise reward accuracy
reward margin
AUROC where meaningful
calibration where meaningful

A learned reward model is Tier 2.

Learned reward-model training is NOT a blocker for CP05/CP09 Tier-1 completion.

If DPO or normalized preference experiments are run:
explicitly evaluate reward over-optimization.

======================================================================
37. OPTIONAL RL / GRPO
======================================================================

If the validated backend supports multimodal GRPO within resources:
run at least one bounded pilot after core method development.

Possible comparisons:
M1 -> GRPO
M3 -> GRPO
M7 -> GRPO

Prefer exact / verifiable rewards.

Track:
true correctness
reward
KL drift
output length
reward hacking
hallucination
visual grounding
GPU-hours
stability

Do not promote an RL model based on reward increase alone.

Tier-2 RL may NOT delay Tier-1 confirmation.

======================================================================
38. VISUAL GROUNDING / COT FAITHFULNESS
======================================================================

In addition to ordinary image corruption, evaluate:
misleading captions
incorrect textual hints
incorrect CoT injection
answer-rationale contradiction
visual evidence removal
OCR contradiction

Measure:
final-answer accuracy
confidence
visual grounding
teacher error
gate behavior
rationale consistency
reward

If benchmark accuracy rises while grounding or CoT faithfulness materially
degrades:
report the trade-off.

Do not call it an unqualified improvement.

======================================================================
39. STANDARD ROBUSTNESS
======================================================================

Evaluate controlled corruptions:
blur
JPEG compression
downsampling
brightness
contrast
crop
OCR masking
appropriate color perturbations

Where useful evaluate multiple corruption severity levels.

Compare degradation curves.

Use identical corruption seeds across methods.

======================================================================
40. COMPUTE FUNNEL
======================================================================

Use:
S0 SMOKE
S1 PILOT
S2 DEVELOPMENT
S3 SHORTLIST
S4 CONFIRMATORY
PROTECTED
ANALYSIS
RELEASE

Do not run every experiment at S4.

Advance a method only if:
engineering validity passes
comparison remains scientifically informative
it is not clearly dominated for the relevant question
remaining compute is justified

======================================================================
41. COMPUTE FUNNEL + CHECKPOINT BINDING
======================================================================

S0 SMOKE
-> CP00 ENV_READY
-> CP01 BACKEND_LOCKED

S1 PILOT
-> CP02 DATA_READY
-> early CP03

S2 DEVELOPMENT
-> CP03 OPD_HEALTH
-> CP04 METHOD_READY

S3 SHORTLIST
-> CP05 FROZEN

S4 CONFIRMATORY
-> CP06 CONFIRMATORY_DONE

PROTECTED
-> CP07 PROTECTED_DONE

ANALYSIS
-> CP08 ANALYSIS_DONE

RELEASE
-> CP09 RELEASE_DONE

The controller's objective is NOT:
"run every experiment in the matrix."

The controller's objective is:
"reach CP09 with scientifically valid Tier-1 evidence using the smallest
reasonable compute budget while preserving negative results and frozen
research boundaries."

No experiment may advance to a more expensive compute tier without the
corresponding project checkpoint requirements being satisfied.

Tier-2 work may not consume resources required for the next Tier-1 checkpoint.

======================================================================
42. EXPERIMENT MATRIX
======================================================================

Create:
research/experiment_matrix.yaml

Every experiment receives an immutable experiment_id.

Minimum experiment families:
ENV
backend feasibility
data qualification
M0 baseline
M1 SFT/bridge
M2 offline KD
M3 OPD
M4 oracle gate
M5 rule gate
M6 learned gate
M7 retention-aware learned gate
gate ablations
retention ablations
reward-integrity
standard robustness
grounding/CoT robustness
systems profiling
confirmatory seeds
protected evaluation
statistics

Tier-2 IDs should be clearly marked OPTIONAL.

Every experiment records:
tier
checkpoint dependency
method
dataset role
seed
config
compute budget
status
artifact location
evidence class

======================================================================
43. BOUNDED HYPERPARAMETER DEVELOPMENT
======================================================================

Do not perform uncontrolled grid search.

For each important hyperparameter:
start from literature/default evidence
use a small bounded set
prune clearly inferior values

Typical development search should rarely exceed 2-3 meaningful values per
high-impact parameter unless strong evidence justifies more.

Do not spend Tier-1 compute on cosmetic hyperparameter optimization.
Do not tune protected results.

======================================================================
44. CP05: FROZEN
======================================================================

Soft cumulative planning target:
24-36 hours

Before CP05 create:
research/PRIMARY_ENDPOINT.yaml
artifacts/frozen/FREEZE_MANIFEST.json
artifacts/frozen/FREEZE_SHA256.txt

Freeze:
source commit
environment identity
scientific backend
student
teacher
base checkpoint
bridge checkpoint
M3 config
M7 config
gate model
gate threshold
retention method
rollout refresh
training budgets
seed list
prompt
parser
dataset identities
generator families
protected structural holdout definition
metrics
aggregation
statistics
noninferiority margins
critical guardrails
promotion rules

Verify hashes.

After CP05 PASS:
no scientific tuning is allowed under this protocol identity.

======================================================================
45. PRIMARY ENDPOINT LOCK
======================================================================

research/PRIMARY_ENDPOINT.yaml must specify exactly:
primary comparator
primary candidate
primary protected datasets
per-dataset official metric
aggregation rule
paired statistical unit
confidence interval method
training-seed aggregation
noninferiority margins
critical guardrails
tie handling
missing-output handling
failed-generation handling

Choose rules using:
literature
benchmark specifications
pilot/development evidence

but NOT protected candidate outcomes.

Hash the endpoint definition at freeze.

======================================================================
46. CP06: CONFIRMATORY_DONE
======================================================================

Soft cumulative planning target:
30-50 hours

Run frozen M3 and M7 confirmation.

Minimum target:
3 independent training seeds per method
using the same predeclared seed list.

Never select the best seed.
Never omit an inconvenient valid seed.

For every seed record:
training completion
resume history
final checkpoint
training metrics
GPU-hours
peak VRAM
model hash

If one seed fails for engineering reasons:
preserve the failure
follow the bounded predeclared retry policy.

If M7-M3 changes sign across seeds:
report instability.

Do NOT add seeds merely because significance is unfavorable.

A predeclared 5-seed extension is allowed only if:
compute permits
the rule was defined before protected evaluation
it is symmetric for M3 and M7

CP06 PASS means the frozen comparator/candidate model set exists.

======================================================================
47. TRAINING RECOVERY CHECKPOINTS
======================================================================

PROJECT checkpoints do not replace TRAINING checkpoints.

Every GPU training phase expected to exceed approximately 45-60 minutes must
support interruption recovery where technically possible.

Where framework support allows, save:
model/adapters
optimizer state
scheduler state
global step
trainer state
RNG state where practical
sampler/data position where practical
training config
model identity
dataset identity
protocol identity

Target recoverable save cadence:
approximately every 30-60 minutes
OR an equivalent scientifically reasonable update interval.

Do not save every few steps.

Storage is finite.

Default retention:
latest two valid recovery checkpoints
selected development-best checkpoint where selection is permitted
final checkpoint
frozen confirmatory checkpoint

Never delete a training checkpoint referenced by a project checkpoint.

Use framework-native resume mechanisms where appropriate.

Verify checkpoint completeness before resume.

Never resume from an incomplete save.

======================================================================
48. GPU RUN CHECKPOINT MANIFEST
======================================================================

For every long GPU run create:

<run_dir>/CHECKPOINT_MANIFEST.json

Include:
run_id
experiment_id
protocol_id
seed
method
model hash
teacher hash
data hash
config hash
global step
planned steps
latest valid checkpoint
best checkpoint if applicable
final checkpoint if complete
last heartbeat
GPU-hours accumulated
resume_count

Long jobs must update heartbeat periodically.

If controller discovers:
state == RUNNING
but no corresponding live process exists:

mark previous attempt:
INTERRUPTED

inspect latest valid training checkpoint

resume if scientifically safe

do not automatically restart from zero.

======================================================================
49. CHECKPOINT SCIENTIFIC INTEGRITY
======================================================================

Checkpointing preserves progress.

It must NOT create additional researcher degrees of freedom.

Never use intermediate checkpoints to:
change primary hypothesis
change primary comparison
choose favorable confirmatory seeds
modify frozen thresholds
discard negative runs
peek repeatedly at protected data
terminate a run merely because interim results look unfavorable

Development checkpoint observations may guide development only BEFORE CP05.

After CP05:
training checkpoints are operational recovery mechanisms only.

======================================================================
50. CP07: PROTECTED_DONE
======================================================================

Soft cumulative planning target:
40-60 hours

Only after CP05 and CP06 PASS:

generate fresh structurally-held-out protected ForgeMM data.

Then execute frozen evaluation:
primary independent public benchmarks
fresh protected synthetic evaluation
MMLU retention
ARC-Challenge retention
reward-integrity qualification
standard robustness
grounding / CoT-faithfulness qualification

Store RAW predictions before summaries.

Hash raw predictions.

Never overwrite protected raw outputs.

No:
model tuning
prompt tuning
parser tuning
gate tuning
threshold tuning

after protected result exposure under the same protocol identity.

CP07 may yield:
PASS
ITERATE
RETAIN

according to frozen promotion rules.

======================================================================
51. STATISTICAL ANALYSIS
======================================================================

Use paired evaluation wherever possible.

Binary paired outcomes:
McNemar
paired effect sizes

General paired metrics:
paired bootstrap

For repeated training:
show every seed effect explicitly.

Do not treat thousands of evaluation examples as substitutes for independent
training seeds when making training-method generalization claims.

Hierarchical resampling may use:
training seed
dataset
example

but limitations from small seed counts must be stated.

Use 95% confidence intervals.

Use Holm correction for prespecified secondary comparison families.

Every result table marks:
CONFIRMATORY
or
EXPLORATORY

Do not blur the two.

Report:
effect size
uncertainty
practical relevance

not only p-values.

======================================================================
52. PROMOTION RULE
======================================================================

Primary candidate:
M7

Primary comparator:
M3

Possible primary decisions:
PROMOTE
ITERATE
RETAIN_BASELINE

PROMOTE requires all critical dimensions to pass:
primary multimodal endpoint
fresh structural-holdout synthetic result
MMLU retention
ARC retention
reward integrity
robustness / faithfulness
artifact integrity
protocol integrity

Critical guardrails cannot be averaged away.

If primary quality improves but one critical guardrail fails:
ITERATE

If evidence does not support M7 over M3:
RETAIN_BASELINE

A negative result can still produce:
COMPLETE_RETAIN_BASELINE

======================================================================
53. CP08: ANALYSIS_DONE
======================================================================

Soft cumulative planning target:
45-65 hours

Required:
paired metrics
per-seed table
confidence intervals
McNemar where applicable
paired bootstrap
Holm-adjusted secondary comparisons
error transition analysis
failure taxonomy
gate analysis
teacher helpful/harmful analysis
retention trade-off
reward-hacking analysis
robustness analysis
CoT/grounding analysis
systems efficiency
quality/GPU-hour analysis
canonical Parquet
DuckDB evidence warehouse
final figures
final tables
CLAIM_LEDGER draft

Every headline number must trace back to raw evidence.

======================================================================
54. ERROR TRANSITION ANALYSIS
======================================================================

For paired examples compute:
0 -> 1 corrected
1 -> 0 regressed
1 -> 1 retained
0 -> 0 unresolved

Report globally and by meaningful slice.

Analyze regressions as carefully as improvements.

======================================================================
55. FAILURE TAXONOMY
======================================================================

At minimum classify:
visual perception
OCR
chart arithmetic
geometry
spatial reasoning
counting
diagram reasoning
knowledge
multi-step reasoning
answer parsing
hallucination
teacher error
reward exploitation
format gaming
grounding failure
CoT inconsistency
overconfidence
retention regression
corruption-specific failure

Produce legally permissible example galleries where useful.

======================================================================
56. EVIDENCE WAREHOUSE
======================================================================

Raw evidence first.

Validate before canonicalization.

Canonical data format:
Parquet

Query / analytical warehouse:
DuckDB

Prediction records should contain where applicable:
run_id
experiment_id
protocol_id
evidence_class
model_id
method
seed
dataset
example_id
source_revision
base_exposure_class
generator_family
image_sha256
question_sha256
student_checkpoint_hash
teacher_id
raw_output
parsed_answer
ground_truth
correct
student_confidence
teacher_confidence
student_entropy
teacher_entropy
teacher_student_jsd
gate_score
gate_selected
reward components
reward_hack_flag
grounding metrics
rationale consistency
latency
peak_vram
gpu_time

Notebooks are not authoritative evidence.

======================================================================
57. EVIDENCE CLASSES
======================================================================

Every result must be labeled:
MEASURED
DERIVED
RESCORED
PROJECTED
PENDING
UNSUPPORTED

Only MEASURED and defensible DERIVED may support headline scientific claims.

RESCORED results must preserve:
original predictions
original evaluator version
new evaluator version
reason for rescore

======================================================================
58. SYSTEMS / GPU EFFICIENCY
======================================================================

For representative methods record:
samples/s
images/s
effective tokens/s
student rollout tokens/s
teacher tokens/s
step latency
data latency
vision encoder latency
forward time
backward time
optimizer time
peak allocated VRAM
peak reserved VRAM
GPU utilization
GPU temperature
power where available
GPU-hours

Profile candidate systems optimizations:
dynamic padding
resolution bucketing
DataLoader workers
prefetch
torch.compile where appropriate

Do not assume optimization improves performance.
Measure it.

Charge compile cold-start cost.

Do not mix a scientific model change with a systems change in one uncontrolled
comparison.

======================================================================
59. vLLM POLICY
======================================================================

Do not automatically enable vLLM.

On one 16-GB GPU, colocated vLLM competes with the training model for memory.

Server mode normally assumes separate inference resources.

Therefore:
use default generation first
profile generation bottleneck

Only test vLLM if:
memory is sufficient
the comparison is controlled
the scientific workload is unchanged
throughput benefit is measured
quality does not regress

Do not use vLLM merely because it exists.

======================================================================
60. RESOURCE CIRCUIT BREAKERS
======================================================================

Before a large download:
estimate download size
estimate extracted/storage size
verify destination filesystem
check free-space floors

Never run FastVLM get_models.sh during Tier 1.
Never download optional 7B checkpoints during Tier 1.

Minimum free space:
Windows filesystem: 15 GiB
WSL heavy filesystem: 100 GiB

OOM adaptation order:

1. reduce microbatch
2. preserve effective batch with accumulation
3. gradient checkpointing
4. justified quantization / QLoRA
5. reduce image resolution only if scientifically documented

Record every adaptation.

No unlimited hyperparameter search.
No unlimited model exploration.

======================================================================
61. PROJECT CHECKPOINT TIME TARGETS
======================================================================

Soft cumulative planning targets for the current one-RTX-4090 environment:

CP00 ENV_READY:
0-3 h

CP01 BACKEND_LOCKED:
2-6 h

CP02 DATA_READY:
3-8 h

CP03 OPD_HEALTH:
8-16 h

CP04 METHOD_READY:
16-30 h

CP05 FROZEN:
24-36 h

CP06 CONFIRMATORY_DONE:
30-50 h

CP07 PROTECTED_DONE:
40-60 h

CP08 ANALYSIS_DONE:
45-65 h

CP09 RELEASE_DONE:
50-70 h

These are planning targets.
They are NOT scientific stopping thresholds.

Every checkpoint records:
actual elapsed time
actual GPU-hours
remaining GPU-hour estimate
remaining wall-time estimate

If actual cumulative wall time exceeds the checkpoint target by >2x:
trigger RESOURCE_REVIEW.

Protect Tier-1 scientific validity before optional breadth.

======================================================================
62. AUTOMATIC CHECKPOINT CONTINUATION
======================================================================

Project checkpoints are INTERNAL gates.

Do not ask the user "Should I continue?" after a normal checkpoint PASS.

On PASS:
persist project checkpoint
update LATEST.json
update CHECKPOINT_STATUS.md
continue automatically

On ITERATE:
perform only bounded development work allowed under the current protocol
then rerun checkpoint

On RESOURCE_REVIEW:
cut/defer optional scope first
update compute estimate
continue if Tier 1 remains feasible

On BLOCKED_LICENSE:
use a scientifically valid allowed alternative if one exists

On BLOCKED_GPU_APPROVAL:
follow approval circuit breaker

Stop for the user only when:
credentials must be manually supplied
license/legal ambiguity requires user judgment
additional physical hardware/storage is indispensable
Auto-review blocks an indispensable GPU phase twice
an irreversible external action requires user intent
or no valid scientific continuation exists

======================================================================
63. HUMAN-READABLE CHECKPOINT STATUS
======================================================================

After each CP00-CP09 checkpoint update:

reports/CHECKPOINT_STATUS.md

Keep it concise.

Format:

Current checkpoint:
Decision:
Elapsed wall time:
GPU-hours used:
Windows free space:
WSL free space:
Scientific backend:
Completed:
Key evidence:
Known negative results:
Current blockers:
Projected remaining Tier-1 GPU-hours:
Projected remaining wall time:
Next checkpoint:
Next action:

A human or newly started Codex session should understand project health in
under one minute.

======================================================================
64. SOFTWARE QUALITY
======================================================================

Require where applicable:
ruff format
ruff check
mypy
pytest
coverage >= 80%
wheel build
sdist build
clean install
CPU unit smoke
reviewed CUDA smoke
data audit
license audit
exposure audit
leakage audit
freeze audit
artifact-hash audit
replay audit

Hosted CI must not claim to retrain GPU models unless it actually does.

Keep expensive scientific execution separate from hosted CI.

======================================================================
65. CLAIM LEDGER
======================================================================

Create:

reports/final/CLAIM_LEDGER.json
reports/final/CLAIM_LEDGER.md

Every candidate claim contains:
exact wording
status
evidence class
supporting artifact paths
scope
effect size
uncertainty
limitations
prohibited stronger wording

Never claim without direct evidence:
state of the art
production ready
Apple deployment
Apple-scale training
Apple-device latency
multi-GPU speedup
human-level performance
real-user impact

FastVLM usage must not imply Apple affiliation.

======================================================================
66. REQUIRED REPORTS
======================================================================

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

Technical report must cover:
motivation
desktop study
related work
research questions
hypotheses
data
licenses
base-model exposure
EDA
contamination audit
model backends
broad multimodal bridge / adaptation
SFT
offline KD
strict OPD
RG-OPD
capability retention
reward integrity
optional RL/preference work
experimental governance
checkpoint governance
statistics
primary results
ablations
robustness
grounding / CoT faithfulness
failure transitions
negative results
systems efficiency
quality / compute trade-off
limitations
future work
claim boundaries

======================================================================
67. REQUIRED FIGURES
======================================================================

Where supported by measured evidence generate publication-quality figures for:
end-to-end system
checkpoint / research lifecycle
data role architecture
base-model exposure map
dataset contamination map
model ladder
OPD mechanism
RG-OPD mechanism
gate calibration
teacher helpful/harmful distribution
primary results
fresh structural synthetic results
text-retention frontier
multimodal gain vs general regression
reward-hacking analysis
robustness degradation
grounding / CoT consistency
error transitions
failure taxonomy
seed variability
quality vs GPU-hours
throughput vs VRAM
resolution / latency / quality trade-off

Do not fabricate a figure merely because it appears on this list.
A figure must reflect actual evidence.

======================================================================
68. RELEASE POLICY
======================================================================

Create a local release bundle containing only legally redistributable assets.

Do NOT include:
raw restricted datasets
private credentials
restricted model weights
restricted FastVLM derivatives
large private caches
unverified-license artifacts

Include:
source identity
configs
manifests
aggregate evidence
figures
reports
cards
checksums
reproduction guide

Remote GitHub publication is NOT required for scientific completion.

Do not push publicly unless separately authorized.

======================================================================
69. CP09: RELEASE_DONE
======================================================================

Soft cumulative planning target:
50-70 hours

Required:
software-quality gates complete
artifact-hash audit complete
replay audit complete
claim ledger complete
technical report complete
README complete
model card complete
data card complete
experiment card complete
reproducibility guide complete
limitations complete
resume evidence complete
interview guide complete
local release bundle complete

Determine final Tier-1 state:
COMPLETE_PROMOTE
COMPLETE_ITERATE
COMPLETE_RETAIN_BASELINE
COMPLETE_WITH_OPTIONAL_BLOCKERS
BLOCKED_CRITICAL

CP09 is terminal for the Tier-1 scientific identity.

Optional Tier-2 work must not reopen or rewrite Tier-1 protected evidence.

======================================================================
70. DEFINITION OF TIER-1 DONE
======================================================================

Tier-1 completion requires where technically feasible:
CP00 ENV_READY PASS
CP01 BACKEND_LOCKED PASS
CP02 DATA_READY PASS
M0 complete
M1 complete
M2 complete
valid M3 OPD pilot complete
CP03 OPD_HEALTH PASS
M4 oracle diagnostic complete
M5 complete
M6 complete
M7 complete
retention comparison complete
reward-integrity evaluation complete
robustness evaluation complete
grounding / CoT-faithfulness evaluation complete
CP04 METHOD_READY complete
CP05 FROZEN PASS
frozen M3/M7 confirmation complete
minimum 3-seed comparison where compute permits
CP06 CONFIRMATORY_DONE complete
protected evaluation complete
CP07 PROTECTED_DONE complete
statistics complete
failure analysis complete
evidence warehouse complete
CP08 ANALYSIS_DONE complete
software qualification complete
technical report complete
claim ledger complete
local release complete
CP09 RELEASE_DONE complete

A scientifically negative result can satisfy all completion requirements.

======================================================================
71. OPTIONAL TIER-2 COMPLETION
======================================================================

If resources remain after Tier-1 completion, perform useful Tier-2 work.

Priority order:
1. bounded GRPO pilot
2. M7 -> GRPO comparison
3. second backend transfer
4. FastVLM-specific transfer replication
5. preference / normalized reward experiment
6. learned reward-model study

Stop optional work if it risks:
Tier-1 evidence integrity
storage floors
project stability
or clearly excessive GPU cost.

======================================================================
72. FAILURE POLICY
======================================================================

Infrastructure failure before protected access:
perform only bounded technically justified retries.

Download failure:
resume exact revision.
Do not silently substitute another revision.

OOM:
follow resource adaptation order.

Scientific negative result:
do not retry merely to get a positive result.

Protected evaluator defect:
preserve raw outputs.
Version the evaluator.
A defensible evaluator-only rescore is allowed only with explicit provenance.

Scientific method change after protected access:
close current protocol identity.
Create a new protocol identity.

License ambiguity:
BLOCKED_LICENSE unless an allowed alternative exists.

Unavailable indispensable hardware:
BLOCKED_RESOURCE or BLOCKED_EXTERNAL.

No fabricated evidence.

======================================================================
73. GIT / VERSION CONTROL
======================================================================

Use meaningful local commits at major engineering milestones when practical.

Suggested milestone commits include:
controller/bootstrap
data pipeline
backend qualification
M0-M3 implementation
RG-OPD implementation
freeze
protected evaluation
final report/release

Do not force a commit if the repository is in an invalid state.

Do not alter Git identity merely to force a commit.

Do not push remote repositories unless separately authorized.

At CP05 and CP09 record exact Git identity / commit or documented dirty-state
hash inventory.

======================================================================
74. FINAL CODEX RESPONSE
======================================================================

At final completion report concisely:
final project state
latest checkpoint
selected scientific backend
student model
teacher model
primary M7 vs M3 result
primary uncertainty
confirmatory seed behavior
protected datasets
fresh ForgeMM result
MMLU retention
ARC retention
reward-integrity result
robustness result
grounding / CoT-faithfulness result
important negative findings
completed Tier-2 extensions
blocked or skipped extensions
total GPU-hours
elapsed wall time
peak VRAM
software-quality result
technical-report path
claim-ledger path
release path
Git commit/tag if available
remaining limitations

Do NOT return a progress-only final answer while runnable Tier-1 work remains.

======================================================================
75. BEGIN EXECUTION
======================================================================

BEGIN NOW.

First actions, in order:

1. Inspect current repository and preserve existing partial implementation and
   evidence from before the reboot.

2. Read/consolidate root AGENTS.md.

3. Inspect existing research/protocol.yaml and reconcile it with this V3.1
   specification. Do not discard valid completed work.

4. Inspect existing controller/checkpoint state and determine the latest valid
   recovery point.

5. Create or repair project checkpoint infrastructure only where missing.

6. Create or repair the resumable controller only where missing.

7. Revalidate current primary-source research and license assumptions.

8. Create/verify the authoritative scientific Python environment under:
   $HOME/vlm-forge-heavy/venvs/vlmforge

9. Request one bounded reviewed GPU escalation to complete or revalidate CP00
   CUDA/BF16 qualification.

10. Persist CP00 ENV_READY if valid.

11. Evaluate or recover candidate model backend feasibility solely on
    engineering evidence.

12. Persist CP01 BACKEND_LOCKED.

13. Complete or recover data governance / ForgeMM development / EDA / leakage
    setup.

14. Persist CP02 DATA_READY.

15. Execute or resume M0, M1, M2, then a VALID M3 strict-OPD pilot.

16. Reach CP03 OPD_HEALTH before expanding RG-OPD scope.

17. Continue through:
    CP04 METHOD_READY
    CP05 FROZEN
    CP06 CONFIRMATORY_DONE
    CP07 PROTECTED_DONE
    CP08 ANALYSIS_DONE
    CP09 RELEASE_DONE

18. Continue automatically after checkpoint PASS.

19. Preserve all negative results, interruptions, and scientific boundaries.

The execution objective is not to run the largest possible number of
experiments.

The execution objective is:

REACH CP09 WITH THE STRONGEST SCIENTIFICALLY VALID TIER-1 EVIDENCE THAT CAN
BE PRODUCED UNDER THE AVAILABLE SINGLE-GPU COMPUTE BUDGET.
