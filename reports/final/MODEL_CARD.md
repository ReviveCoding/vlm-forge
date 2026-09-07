# Model card: VLM-Forge M3 and M7 research adapters

## Models

- Base student: Qwen/Qwen3-VL-2B-Instruct, revision `89644892e4d85e24eaac8bacfd4f463576704203`.
- Teacher: Qwen/Qwen3-VL-4B-Instruct, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, loaded NF4 for training/scoring.
- M3: uniform strict full-distribution on-policy distillation LoRA.
- M7: learned deployable G3-gated strict OPD LoRA plus inline R1 text replay at weight 0.1.

## Intended use

Research-only reproduction and diagnosis of compute-bounded distillation. The adapters are not production-ready, not safety-qualified, and are not included in the release bundle.

## Evaluation

M7 did not improve the frozen endpoint: −0.0078125 accuracy, 95% CI [−0.03125, +0.01302]. M3 is retained. MMLU/ARC formatting failures prevent a capability-retention claim. See the technical report for robustness and reward-integrity diagnostics.

## Risks

High rates of verbose incorrect outputs, weak MathVision performance, unvalidated general capability, synthetic-data dependence, and no human safety evaluation. Downstream users must obey the upstream model license and independently validate intended uses.
