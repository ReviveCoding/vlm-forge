# V3.3 limitations

One compact model pair, one physical laptop GPU, synthetic development tasks,
one bridge state and two bounded one-step adapter perturbations limit external
validity. The student base is BF16 and the teacher NF4; FP32 adapter parameters
do not eliminate low-precision forward/gradient noise. Stability is measured
empirically rather than assumed.

The neighborhood exclusions are strict. Most candidates consequently evaluate
cross-task transfer without a same-task neighbor. The target is precisely the
declared stratified neighborhood loss change; it must not be described as
uniformly within-task local utility. Shared neighbors also limit independence.
Layout-disjoint gate groups retain common underlying task operations.

Greedy short-answer current-policy rollouts and answer-token CE do not represent
long-form reasoning, human preferences or broad real-world capability. Teacher
correctness is a bounded exact-short-answer diagnostic. Fixture evaluator
qualification is not an absolute MMLU/ARC benchmark result.

Fixed-base utility may drift after many training updates. The oracle gate is
therefore mandatory, and even its success would not establish a deployable gate.
Utility mining and diagnostic teacher queries add compute. No teacher savings
claim is justified without Study B; no efficacy claim is justified without new
frozen M3/M20 confirmatory outcomes and critical guardrails.

When a scientific gate fails, unrun downstream gate, retention, robustness,
confirmatory and protected studies are scientifically inapplicable/UNSUPPORTED.
They are not measured zeros or additional negative experiments. No historical
protected M3 result can fill those missing comparators.

The release excludes weights, heavy raw data, logits and checkpoints. Unit tests
and software audits provide bounded engineering evidence, not full GPU-pipeline
coverage. Actual interruptions require the retained raw recovery evidence;
unit tests alone do not establish arbitrary mid-update restart equivalence.
