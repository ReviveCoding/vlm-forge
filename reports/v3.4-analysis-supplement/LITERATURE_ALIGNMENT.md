# Literature Alignment

VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4.

## Internal findings

VLM-Forge’s archived evidence separates strong adjacent-eta ordering inside a fixed state
from weak transport of candidate rankings across independently trained states. Coarse sign
agreement is stronger than continuous concordance, and candidate × state variation is
materially larger than the state main effect. These are internal post-hoc findings.

## External context

Apple’s July 2026 paper, [Unmasking On-Policy Distillation: Where It Helps, Where It Hurts,
and Why](https://machinelearning.apple.com/research/unmasking-on-policy-distillation),
reports that guidance quality depends on rollout correctness, student capacity, task, and
context, with no universal best configuration. That independently motivates conditioned
diagnostics. VLM-Forge does not reproduce Apple’s per-token ideal-gradient method and has no
Apple affiliation; the alignment is conceptual.

The [SciPy Kendall tau documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html)
defines tau-b as tie-aware ordinal correspondence. The supplement uses tau-b pairwise and a
separately unit-tested, tie-corrected Kendall W for joint three-state concordance.

The [statsmodels MixedLM documentation](https://www.statsmodels.org/stable/mixed_linear.html)
describes variance components and notes limits on crossed structures. Balanced ANOVA is
therefore primary; MixedLM is robustness evidence with convergence/boundary behavior
reported fail-closed.

The [scikit-learn permutation-importance documentation](https://scikit-learn.org/stable/modules/permutation_importance.html)
allows held-out evaluation, while its guidance warns that importance from a poor model is
not meaningful. Held-out importance is therefore computed only after a frozen replication
performance criterion is exceeded.

## Claim boundary

The literature supports the rationale for state-, task-, and trajectory-conditioned
hypotheses. It does not rescue V34-CP05, establish causality, or authorize V3.5 execution.
