# VLM-Forge 3.3 Advanced Analysis Supplement master specification

Protocol ID: `69600cd6a17c7de1d98112ce9d89e04f1633926494b0672de5f279e596877e20`  
Source: annotated tag `vlm-forge-v3.3.0`, commit
`e893572f694e95c582606a1bc414bf38b4fb5f6a`  
Analysis seed: `33034001`

This identity supersedes preserved implementation attempt
`e99602717cd0de23c2facc48939c7649e129514857cc2f5bc6176eea362a8132`, which
failed closed before AS-CP03 because empty task-transfer cells were omitted
instead of represented with zero counts and undefined effects. No historical
or scientific source evidence was changed.

It also supersedes preserved attempt
`f15b144c79ece40301ab9a4dfdacf99d082f41051e8f8b61e0391b554dc3c0e5`, which
failed closed before AS-CP04 when a correctly undefined diagnostic could not
be serialized under the strict nonfinite-JSON policy. Undefined diagnostics
are represented as JSON `null` in this identity; their canonical table values
remain missing. No scientific setting or result was changed.

A third preserved attempt,
`a5af47205df6aad0d77c8497f874b82a2f3bc7e6ffa9c226de6eb902d3e99683`,
completed AS-CP04 but was not released because extended review found incomplete
evidence-class metadata, a misleading nonzero-overlap count label, and omitted
cluster-SE comparison and archived-bootstrap/MAD diagnostics. These were
reporting and implementation completeness issues, not changes to analysis
settings or scientific evidence.

V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed
because the predeclared cross-scale Spearman was approximately 0.48696 versus
a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and
does not revise or re-authorize V3.3.

This document is authoritative for a CPU-only, read-only analysis of existing
V3.3 direct-utility evidence. It is not V3.4 and cannot change V3.3 thresholds,
evidence, checkpoints, reports, claims, or authorization. It cannot run model
inference, training, KD, OPD, an oracle, a learned V3.3 gate, or protected work.

All outputs are `POSTHOC_DERIVED`, `POSTHOC_EXPLORATORY_MODEL`, or
`POSTHOC_SENSITIVITY`. Candidate resampling is descriptive. Pair regressions use
two-way candidate/neighbor clustered covariance. Core explanatory tests use Holm
correction; exploratory discovery uses Benjamini-Hochberg. Low-N rules are N>=20
for full uncertainty, 10--19 for `LOW_N`, and below 10 for distribution only.

The canonical reconstruction is exactly 384 candidate rows and 6,144
candidate-neighbor-scale rows. The material threshold remains 0.001. Rank one is
the largest utility. Curvature uses the two observed scales only and is not a
continuous response-function estimate. Gate split and layout are structurally
confounded and must not be interpreted independently or causally.

The checkpoint spine is AS-CP00 through AS-CP05. Each checkpoint is local to the
supplement and immutable. The heavy namespace is
`/home/bjw-0/vlm-forge-heavy/v3.3-analysis-supplement/<protocol-id>/`.
The release is local only and excludes raw logits, models, images, protected or
restricted raw data, caches, and credentials. No remote push is authorized.
