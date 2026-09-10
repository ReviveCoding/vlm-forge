# Apple Role 200641998-2459 Evidence Map

Official role checked 2026-09-09/10: [https://jobs.apple.com/en-us/details/200641998-2459/aiml-machine-learning-researcher-foundation-models](https://jobs.apple.com/en-us/details/200641998-2459/aiml-machine-learning-researcher-foundation-models), New York City. The posting emphasizes
foundation-model pre-/mid-training, Apple-silicon optimization, reward modeling/alignment, VLMs,
image/video generation, data pipelines, evaluation suites, Python, and a deep-learning toolkit.

| role_requirement | support | evidence_or_gap |
| --- | --- | --- |
| multimodal/VLM adaptation | STRONGLY_SUPPORTED | Qwen3-VL 2B/4B teacher-student study |
| post-training/distillation methodology | STRONGLY_SUPPORTED | Measured adapter updates and sequence-level KD workflow |
| experimental design and reliability | STRONGLY_SUPPORTED | Preregistered gates, replay, block uncertainty |
| evaluation pipelines and failure analysis | STRONGLY_SUPPORTED | CP04 PASS retained alongside CP05 FAIL |
| Python/PyTorch implementation | STRONGLY_SUPPORTED | Repository implementation and tests |
| alignment-like reliability | PARTIALLY_SUPPORTED | Reliability methods transfer conceptually; no RL alignment result |
| pretraining or true mid-training | NOT_SUPPORTED | No measured VLM-Forge evidence |
| reward-model training or large-scale RL | NOT_SUPPORTED | No measured VLM-Forge evidence |
| Apple-silicon optimization | NOT_SUPPORTED | No measured VLM-Forge evidence |
| image/video generation training | NOT_SUPPORTED | No measured VLM-Forge evidence |
| product deployment | NOT_SUPPORTED | No measured VLM-Forge evidence |

## Exact gap closed

The project now supports an interview-defensible account of multimodal post-training methodology,
teacher-student sequence-level distillation, controlled experimentation, reliability gates,
evaluation infrastructure, uncertainty, and transparent failure analysis. It directly strengthens
the VLM/evaluation/Python-PyTorch portions of the role.

## Remaining gaps

VLM-Forge does not demonstrate foundation-model pretraining, true mid-training, reward-model
training, large-scale RL, Apple-silicon optimization, image/video generation training, publication
record, or product deployment. Those gaps must be filled by independent evidence, not wording.
