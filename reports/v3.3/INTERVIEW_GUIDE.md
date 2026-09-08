# V3.3 interview guide

Start with the measured terminal result in the technical report, including a
negative result when a required gate fails. Do not describe planned M20 or M21
experiments as completed work.

The design progression is the defensible contribution: V3.1 showed that a gate
ranking can look good without a downstream benefit; V3.2 showed that fitting a
gradient proxy does not establish causal one-step validity. V3.3 measures held-out
counterfactual utility directly, checks its reliability, then requires an oracle
to help before fitting a deployable predictor.

Be prepared to explain why candidate and neighborhood are disjoint; why the
base state and two update magnitudes are fixed before labels; why numerical
stability is a scientific gate; why perfect labels still need an oracle causal
test; and why total-budget efficacy differs from teacher-budget efficiency.

Operational evidence includes immutable protocol/checkpoint attempts, exact
model and data identities, protected access gates, raw-label/logit hashes,
reviewed single-GPU telemetry, candidate-boundary recovery checks and a local-only
release. State the shared-neighborhood, cross-family-transfer, BF16/NF4 and
single-backend limitations explicitly.
