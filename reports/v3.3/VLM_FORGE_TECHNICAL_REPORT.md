# VLM-Forge 3.3 technical report

V3.3 concludes COMPLETE_ITERATE_NEW_PROTOCOL at V33-CP02. The supported
result concerns directly measured held-out counterfactual utility under this
fixed bridge state, candidate distribution, neighborhood mapping and perturbation.
It does not establish long-horizon efficacy of M20 or teacher efficiency of M21.

Protocol: `f96fd90d6ac148503072428080e51e8868959836f2680058e17b0256c17d85c3`. V3.1 and V3.2 remain closed and immutable.
V3.3 has its own branch, protocol files, data roles, raw/canonical namespace and
local release. No V3.3 protected rows were generated or accessed.

## Direct-utility result

All 384 planned candidates were measured at both predeclared
adapter L2 update magnitudes, 0.01 and 0.02. The primary target is the mean
held-out answer-CE decrease at 0.02, not same-example post-update improvement.
Cross-scale Spearman is 0.486959; sign agreement
is 0.677083. There are
177 materially positive and 188
materially harmful cases under the 0.001-nat threshold.

The predeclared requirements were >=300 valid labels, >=75 positive and >=75
harmful cases, Spearman >=0.50, sign agreement >=0.65, finite evidence, zero
leakage/protected access and exact mapping/raw replay. Failed utility checks:
scale_spearman. The hard-gate decision is preserved;
thresholds, etas and labels were not changed in response to the outcome.

The point estimate missed the threshold by 0.013041. The descriptive 2000-resample
candidate-bootstrap interval is [0.401388, 0.567016]; shared neighborhoods limit
its interpretation. This hard-gate outcome is not a statistical proof that a
population correlation is below 0.50, or that direct utility is universally
unstable. It is insufficient stability under this predeclared operational rule.

`artifacts/v3.3/analysis/FINAL_STATISTICS.json` retains per-task reliability,
baseline predictor correlations, scale magnitudes/update norms and descriptive
resampling. The resampling interval is not confirmatory: neighborhoods overlap.

## Neighborhood and numerical interpretation

Nine thousand new synthetic rows have unique semantic and image identities.
The 384 eight-example mappings were fixed before CUDA utility measurement and
independently replayed. Strict near-image exclusions prevented same-task neighbors
for many candidates. Before labels, a deterministic cross-family fallback was
declared without weakening exclusions. There are 947 distinct held-out neighbors,
with maximum reuse 11; 232 candidates have no same-task neighbor. The target is
therefore stratified held-out transfer utility, not guaranteed within-task utility.

The new bridge contains 64 SFT updates from the 4000-row bridge pool. Student
base arithmetic is BF16, adapters FP32, teacher NF4. Both perturbations start
from the exact same cloned adapter. Candidate seeds, raw aligned logits, losses,
features, actual update norms and restoration identities are preserved. The
low-precision execution and one-base-state scope limit generalization.

## Oracle, learned gate and downstream boundary

UNSUPPORTED: prohibited after CP02 failed.

The causal oracle gate precedes learned prediction. Neither good proxy ranking
nor apparently learnable labels can authorize a downstream bypass. Unrun learned
gate, retention, horizon, confirmatory, robustness and protected studies are
UNSUPPORTED/scientifically inapplicable, not measured zeros. No historical M3
protected outcome is substituted for a new V3.3 comparator.

## Compute, engineering and recovery

Recorded wrapper wall-clock GPU reservation, including bridge/load/host overhead and separate
qualification/recovery diagnostics, is
3.7069 hours. The compute ledger
reports individual phase durations and telemetry, including failed engineering
attempts. These are mining costs, not a measured quality/compute frontier between
M3 and M20. Teacher-efficiency Study B was not run.

CP01 requalified pinned model manifests, LoRA/QLoRA, multimodal current-policy
generation, full-distribution KD alignment, reload and the parser-independent
conditional-option-likelihood evaluator. Its initial QLoRA inference-target
exception was retained and repaired before science. The data-mapping feasibility
failure was also retained before mapping freeze. The exact generation source is
archived. Final software results are recorded in SOFTWARE_QUALITY_FINAL.json.
The earlier SOFTWARE_QUALITY.json is retained as preliminary evidence: its
extension-only package audit missed the default source archive's overly broad
historical-artifact scope. PACKAGE_EXPOSURE_CORRECTION.json marks those packages
invalid for release. Packaging now uses an explicit source/test/metadata/license
allowlist and verifies license inclusion. The missing root license text and
failed initial release construction are separately recorded; neither altered
scientific settings or historical files. No preliminary package was published.

Utility records are append-only, fsynced and hash-chained. Completed-chunk recovery
and CPU-thread equivalence diagnostics have separate raw namespaces. Project
checkpoints are immutable, atomically written attempts distinct from training
recovery states. Final integrity replay verifies historical evidence, frozen
source, mappings, canonical data and raw labels/logits.

## Claim and release boundary

The claim ledger and model/data/experiment cards state evidence classes and
limitations. This is a local-only release with source, reports and hashes;
weights, restricted/protected raw data, caches and heavy checkpoints are excluded.
No remote push/publication, deployment, SOTA, Apple, multi-GPU or general safety
claim is made. Negative science is the recorded result, not an incomplete attempt
to make direct-utility gating win.
