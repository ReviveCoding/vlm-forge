# Claim ledger

Final decision: **RETAIN_BASELINE**. Protocol: `cde8636f132443086eb856ccb29a791a7cd0db30f997d97cee11337af2d4c52e`.

| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| M7 did not improve the frozen primary point estimate over M3. | Supported | Derived point effect −0.0078125; RESCORED CI [−0.03125, +0.01302] | One compact backend, 16 steps/seed, two bounded datasets |
| M7 used 16.3% fewer teacher-scored tokens. | Supported with qualification | Derived from 108 vs 129 tokens | Added 1,056 replay input tokens and more GPU time |
| Strict token-aligned OPD was technically feasible. | Supported | Measured CUDA, token-state, update, and rollout evidence | Engineering feasibility, not efficacy or production readiness |
| G3 ranked sparse HELPFUL targets well but did not improve quality. | Supported | AUROC 0.9627; PR-AUC 0.8625; negative primary effect | Five HELPFUL targets only |
| M7 preserved MMLU/ARC capability. | **Unsupported** | Both methods scored 0 | Frozen answer-format failure prevents interpretation |
| M7 met relative robustness/grounding margins on the diagnostic subset. | Supported with qualification | Worst differences −0.03125 and 0.0 | 32 synthetic examples, one seed |

Prohibited stronger wording includes state-of-the-art, production-ready, Apple deployment or affiliation, Apple-device latency, Apple-scale training, multi-GPU speedup, human-level performance, and real-user impact.
