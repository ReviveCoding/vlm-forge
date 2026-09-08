# VLM-Forge 3.3 authoritative execution specification

This is a new scientific protocol, owned by branch `v3.3-followup`, following
the closed V3.1 and V3.2 studies. The full user execution instruction is binding.
V3.2 is archived at `0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4`.
Historical evidence, protocols, claims, protected outputs and Git history are immutable.

## Objective and hypotheses

Determine whether directly observed counterfactual held-out training utility is
heterogeneous (H1), more faithful than proxy predictors (H2), stable across two
predeclared update magnitudes (H3), actionable by an oracle (H4), predictable on
group-disjoint data (H5), useful under total-budget matching (H6), useful for
student-only teacher-query efficiency (H7), and compatible with capability
retention (H8). Negative results are valid completion; winning is not the objective.

M3 is NEW uniform strict OPD. M18 is a development-only direct-utility oracle.
M19 is a learned teacher-informed direct-utility gate; M20 adds retention.
M21 is a student-only pre-query gate. Historical protected M3 is not a comparator.

## Checkpoint spine and stopping rules

| Gate | Requirement |
|---|---|
| V33-CP00 HISTORICAL_ARCHIVE_VALID | Tags, archival commit, terminal state, CP09, report and ledger hashes, release checksum replay, worktree identity |
| V33-CP01 BACKEND_EVAL_REQUALIFIED | Multimodal processor/inference, compatible vocabularies, aligned full-distribution KD/JSD/KL, LoRA/QLoRA update and reload, current-policy rollout, VRAM; conditional option-likelihood evaluator |
| V33-CP02 DIRECT_UTILITY_TARGET_VALID | At least 300 valid labels; 75 materially positive and 75 harmful labels; scale Spearman >= .50 and sign agreement >= .65; finite, leak-free, immutable replay |
| V33-CP03 ORACLE_UTILITY_PILOT_VALID | Practical downstream development benefit and no critical retention/integrity regression |
| V33-CP04 DEPLOYABLE_GATE_VALID | Held-out predictive validity AND downstream replication of a meaningful fraction of oracle benefit |
| V33-CP05 LONG_HORIZON_READY | Valid M3/M20, selected horizon and retention, stochastic diversity, resource estimate, no protected access |
| V33-CP06 FROZEN | Complete source/environment/model/data/method/evaluation/statistics/budget freeze |
| V33-CP07 CONFIRMATORY_DONE | All frozen new M3/M20 seeds complete/classified, compute and seed audit, raw hash replay |
| V33-CP08 PROTECTED_DONE | Frozen protected evaluation and critical guardrails |
| V33-CP09 ANALYSIS_RELEASE_DONE | Analysis, claim ledger, report/cards/reproducibility/limitations/resume/interview/README, software/integrity audits, local release, archival commit/tag |

PASS checkpoints are persisted atomically per immutable attempt; LATEST and human
status are updated, and execution continues automatically. Scientific failure at
CP02, CP03, or CP04 prohibits downstream expansion and leads to CP09 negative
analysis. Unrun experiments are UNSUPPORTED, never zero or measured negatives.
Operational defects are preserved and repaired without changing scientific settings.
Stop for an indispensable external blocker, two denials of the same reviewed GPU
phase, unresolved applicable license permission, missing hardware/storage, or a
scientifically required fail-closed terminal result.

## Data, direct utility and prediction

New ForgeMM ownership, seeds, role IDs and hashes span geometry, charts, tables,
OCR, counting, spatial relations, transformations and diagram reasoning. Planned
development sizes: bridge 4000, OPD 2000, candidates 1000, utility labels 384
(256/64/64 gate train/calibration/test), long-horizon 1000. Resource reviews may
reduce optional breadth before weakening primary science. Data-generation semantic
errors must be corrected before any outcome measurement and recorded.

Before labels, freeze candidate-to-neighborhood mappings (8-16 held-out examples),
stratified by task/difficulty/template, excluding self, same template instance,
exact/near image duplicates, answer-equivalent duplicates and protected data.
Use a fixed NEW student base adapter and cloned adapter state for every candidate.
Primary utility is mean answer CE(theta) minus mean answer CE(theta after one KD
update) on the frozen neighborhood, NEVER same-example improvement. Measure both
eta_small and eta_reference; the latter is primary. Fix both before labels.
Retain losses, update norm, KD loss, entropy/JSD/agreement, calibration and
correctness deltas where feasible. Baselines: entropy, JSD, diagnostic teacher
correctness, historical gradient alignment; influence and reducible-holdout-loss
signals where feasible. None may replace directly measured truth.

Oracle policies (maximum three) are harmful-drop, clipped-positive soft weighting,
and top-utility selection. Match initialization, teacher, candidate pool/order
policy, current-policy rollout cadence, updates, teacher budget where possible,
seed and development endpoint. Predeclare practical benefit before running.
Only then fit at most linear/logistic, forest/boosted trees and small MLP gates.
Ground truth/correctness/observed utility are prohibited deployable input features.
Report Spearman, MAE/RMSE, sign, harmful rejection, true utility quartiles and bins.

## Development, freeze and confirmatory evaluation

Compare retention none/text replay/KL/replay+KL on development; select before
freeze. Assess horizons 32,64,128,256 sequentially under a predeclared plateau rule,
never by the horizon where M20 wins. Study A compares new M3/M20 under total
budget matching; Study B compares M3/M21 under teacher calls or tokens. Keep claims
separate and include mining/gate/retention overheads in total compute accounting.

Before CP06 write PRIMARY_ENDPOINT.yaml with metrics, aggregation, paired units,
seed aggregation, 95% CI, missing/failure treatment, noninferiority and promotion.
Freeze 3 genuine seeds minimum (5 only if resource estimate permits), source,
environment, backend revisions, methods, utility/mappings/etas, gate/threshold,
retention, rollout cadence, horizon, seed list, budgets, data/protected families,
evaluators/parsers/statistics/guardrails. No tuning after CP06.

Protected V3.3 rows are generated/accessed ONLY AFTER CP07 PASS (the strongest
user restriction supersedes earlier CP05/CP06 minima). Store immutable hashed raw
predictions before summaries. Evaluate licensed MathVision/testmini, fresh 384-512
ForgeMM structural rows, MMLU, ARC-Challenge, reward integrity, corruptions, visual
grounding/CoT interventions and artifact/protocol integrity. No dropping negative
seeds or adding seeds based on significance. Promote M20 only with efficacy AND
critical guardrails; otherwise retain M3 or iterate under a new protocol identity.

## Runtime and evidence

Authoritative repo: `/mnt/c/Users/bjw-0/Downloads/vlm-forge`.
Set VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy; all new heavy outputs live in
its v3.3 namespace. Windows free >=15 GiB; heavy free >=100 GiB. Only physical
cuda:0; all heavy CUDA through reviewed bootstrap/vlmforge-gpu-run.sh, one owner,
no CPU fallback or global sandbox bypass. Record command, time, exit, utilization,
VRAM, temperature, model/data/config identities and raw evidence. Qwen3-VL 2B/4B
uses project qualification, not an unsupported TRL official-support claim.

Model/code/data licenses are separate. UNKNOWN assets cannot be used. Local-only
release excludes credentials, protected/restricted raw data, weights, caches and
heavy checkpoints. Canonical row evidence uses Parquet and DuckDB; all records
carry protocol identity. Evidence classes: MEASURED, DERIVED, RESCORED, PROJECTED,
PENDING, UNSUPPORTED. Only measured/defensible derived evidence supports headlines.

Utility evidence is append-only with candidate/neighborhood/hash, base adapter,
perturbation/eta, pre/post losses, utility, update norm, KD/features/time/protocol.
Long runs save recovery state. After shutdown inspect processes, mark interrupted
attempts, preserve partial evidence, verify prefix/order/hash; resume only tested
deterministic recovery or rerun incomplete phase from the same frozen base.

Run applicable Ruff format/check, strict V3.3 Mypy, pytest, build/clean install,
CUDA smoke, license/data/exposure/leakage/freeze/hash/release audits. Hosted CI
never implies GPU retraining. No push/publication without separate authorization.

Terminal states: COMPLETE_PROMOTE_M20, COMPLETE_RETAIN_M3,
COMPLETE_ITERATE_NEW_PROTOCOL, COMPLETE_WITH_OPTIONAL_BLOCKERS, BLOCKED_CRITICAL.
No unsupported SOTA, production, Apple/deployment/latency, general safety or
multi-GPU claims. Final reporting must state what was actually measured and what
was prohibited or remains unsupported.
