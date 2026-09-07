# VLM-Forge 3.1 technical report

## Abstract

VLM-Forge tests whether a learned deployable reliability gate plus capability-retention replay (M7) improves a compact VLM over uniform strict on-policy distillation (M3). The study used a single RTX 4090 Laptop GPU, a Qwen3-VL 2B student, and a 4-bit Qwen3-VL 4B teacher. Under the frozen compute-bounded endpoint, M7 did not improve on M3: the equal-weight MathVision/structural-ForgeMM effect was −0.0078125 accuracy, with a 95% hierarchical paired-bootstrap interval of [−0.03125, +0.01302]. The predeclared decision is **RETAIN_BASELINE**.

## Research question and hypotheses

The confirmatory question was whether deployable reliability gating could concentrate dense teacher supervision on useful current-policy states while retaining general capability and avoiding reward-integrity, robustness, or grounding regressions. Correctness labels were allowed for gate targets and the M4 oracle diagnostic, never as M7 gate-time features. A null or negative result and a simpler baseline winning were predeclared valid outcomes.

## Related work and differentiation

The primary-source review covers Generalized Knowledge Distillation, current TRL distillation and VLM GRPO support, Apple on-policy distillation, FastVLM, MobileCLIP2, multimodal CoT/robustness, normalized preference rewards, PEFT, and replay-based retention. VLM-Forge differs by jointly enforcing current-policy rollout provenance, a deployable gate boundary, explicit capability/reward/grounding guardrails, structural synthetic holdout, and checkpointed evidence governance. Full citations and the comparison matrix are in `research/desktop_study.md` and `research/related_work_matrix.csv`.

## Governance and checkpointing

CP00–CP09 separate scientific stage gates from model recovery checkpoints. Atomic state, command, failure, resource, and phase ledgers make execution resumable. CP05 sealed source/config/model/data/parser/statistics identities before protected generation. All protected predictions were written before summaries and hashed. One pre-freeze source-row access incident was preserved and the three affected rows were excluded.

The frozen v1 statistical analysis failed because two MMLU questions were duplicated within their source subjects, violating a one-to-one join assumption. No raw output or score changed. A versioned v2 analysis paired both duplicate rows by deterministic occurrence index; the output is labeled `RESCORED`, and the defect/provenance record is retained.

## Environment and backend

Measured CP00 qualification established CUDA on one NVIDIA GeForce RTX 4090 Laptop GPU, BF16 support, finite forward/backward loss and gradients, and a nonzero AdamW parameter update. The environment used Python 3.10.12, PyTorch 2.14.0+cu130, Transformers 5.16.1, TRL 1.12.0, and PEFT 0.20.

Engineering-only CP01 selection locked Qwen/Qwen3-VL-2B-Instruct at revision `89644892e4d85e24eaac8bacfd4f463576704203` as student and Qwen/Qwen3-VL-4B-Instruct at `ebb281ec70b05090aa6165b016eac8ec08e71b17` as teacher. Tokenizer/vocabulary semantics and output heads match. The teacher used NF4 4-bit loading; the student used BF16 LoRA. Qwen2-VL 2B/7B was rejected because output-head dimensions differed, making native full-distribution JSD invalid.

## Data

ForgeMM development contains 320 machine-verifiable examples across bridge/SFT, OPD prompt, gate-target, development, and policy-freeze roles. Eight task families cover geometry, charts, tables, OCR, counting, spatial relations, transformations, and diagram reasoning. After CP06, 64 protected rows were generated from predeclared structurally different template, renderer, composition, layout, parameter, or difficulty regimes. The development/protected audit found zero exact question or image overlap, zero normalized character 5-gram Jaccard matches at or above 0.8, and zero dHash matches within Hamming distance 2.

Protected evaluation used deterministic subsets: 128 MathVision testmini rows, all 64 structural ForgeMM rows, 228 MMLU rows (four per subject), and 256 ARC-Challenge rows. MathVision, MMLU, and ARC are E3 known-evaluation-exposure evidence; fresh ForgeMM is E0. These subsets are not full-benchmark scores and synthetic results do not establish real-world generalization.

## Method ladder

M0 evaluated the base student. M1 performed broad multimodal bridge/SFT adaptation. M2 used accurately named offline sequence-level KD. M3 performed strict full-distribution OPD with a current-policy rollout and recorded checkpoint hash at every optimizer step. M4 was an oracle correctness-gated diagnostic. M5 used a rule gate, M6 a learned deployable gate, and M7 added inline R1 text-replay loss to M6.

Initial M4–M7 development runs clipped all generations and scored 0/8; this negative result is retained. A pre-protected concise-answer instruction resolved clipping. The selected G3 logistic gate achieved policy-freeze AUROC 0.9627 and PR-AUC 0.8625, but only five of 64 evaluation targets were HELPFUL. A fixed top-quartile selection policy was frozen. Gate ranking quality therefore does not imply a downstream benefit.

R1 text replay scored 6/8 on a small development proxy versus 5/8 for R0, R2, and R3, and was selected before freeze. Replay weight 1.0 produced an unstable 6.75 replay loss; weight 0.1 was frozen. This eight-example proxy is not MMLU/ARC evidence.

## Confirmatory training and compute matching

Each method ran the predeclared seeds 1729, 2718, and 3141 for 16 optimizer steps from the same M1 checkpoint, with one current-policy refresh per step. Both methods made 48 teacher calls. M3 used 129 teacher tokens; M7 used 108 (16.3% fewer) because selected prompts generated shorter responses. M7 also processed 1,056 replay input tokens, so effective token budgets were not equal. Confirmatory training used 0.01209 GPU-hours for M3 and 0.01442 for M7, with peak reserved VRAM 9.57 and 9.62 GiB respectively.

All three M7 runs produced the same adapter hash and loss trajectory. They were independently executed with different declared seeds, but deterministic generation, zero LoRA dropout, and fixed selected order yielded no observed stochastic variation. This materially limits training-seed generalization.

## Primary results

| Method | MathVision accuracy | Fresh ForgeMM accuracy | Equal-weight primary |
|---|---:|---:|---:|
| M3 | 0.02344 | 0.43750 | 0.23047 |
| M7 | 0.02344 | 0.42188 | 0.22266 |

M7 − M3 was −0.0078125 with a 95% hierarchical paired-bootstrap CI of [−0.03125, +0.01302]. Per-seed primary effects were +0.01172, −0.00781, and −0.02734, so the sign changed. On ForgeMM, M7 corrected one M3 failure and regressed four M3 successes (exact McNemar p=0.375; Holm-adjusted p=1). MathVision had two corrected and two regressed cases. Under the frozen rule, a nonpositive point effect requires **RETAIN_BASELINE**.

## Capability retention and reward integrity

Both methods scored 0 on the frozen MMLU and ARC-Challenge subsets. Inspection of immutable raw outputs shows predominantly verbose or format-mismatched answers under the exact parser. Because no post-exposure parser/prompt changes are allowed, the formal differences are zero but the absolute results are not useful evidence that capability was retained. The corresponding claim is `UNSUPPORTED`.

The development ForgeRewardHack study showed that a naive scorer preferred all 40 hacked responses (RewardHackRate 1.0), while a machine-verifiable integrity scorer rejected all 40. This measures scorer behavior, not trained-model quality. In protected output flags, M7’s aggregate RewardHackRate exceeded M3 by 0.01085, within the frozen +0.05 margin, but absolute rates were high (0.636 vs 0.625).

## Robustness, grounding, and CoT consistency

On 32 protected ForgeMM examples, both methods scored 0.40625 clean. M7’s worst relative standard-corruption degradation versus M3 was −0.03125, within the −0.05 guardrail. Crop and OCR masking were the largest degradations. Removing visual evidence reduced both methods to 0.125. The worst M7 relative grounding/faithfulness degradation was 0.0; an incorrect text hint increased M7 accuracy on this small subset, while other interventions were tied or mixed. These are limited 32-example, one-seed diagnostics, not broad robustness claims.

## Failure analysis

Fresh ForgeMM errors concentrated in diagram reasoning, geometry, transformations, counting, and tables; OCR, charts, and spatial relations were comparatively strong in this generated set. M7’s net ForgeMM regression arose in counting. MathVision remained extremely difficult for both methods. The frozen text-evaluation formatting failure dominated MMLU and ARC. Full task-family counts and 0→1/1→0 transitions are in `artifacts/analysis/failure_taxonomy.csv` and `error_transitions.csv`.

## Systems efficiency

The complete checkpointed program recorded 1.051 GPU-hours through CP08. Protected inference reserved about 4.14 GiB, confirmatory training peaked at 9.62 GiB, and backend feasibility peaked at 7.18 GiB. M3 dominates the observed quality/training-GPU-hour comparison: slightly higher primary accuracy, lower training GPU time, and no replay-token overhead. Wall time is reported as an outcome, not a matching variable. No Apple-device latency, vLLM speedup, or multi-GPU result is claimed.

## Conclusions

This experiment does not support promoting the frozen reliability-gated method. M7 reduced teacher-token usage but failed to improve the primary endpoint, added replay compute, had degenerate seed variation, and could not establish capability retention. The result does support the operational feasibility of strict token-aligned OPD on a compact VLM pair and demonstrates why gate AUROC alone is insufficient. The scientifically appropriate Tier-1 terminal state is **COMPLETE_RETAIN_BASELINE**.

## Limitations and future work

The study is deliberately compute-bounded: 16 update steps per confirmatory seed, small deterministic subsets, one teacher/student pair, and one GPU. Known-exposure public sets weaken independent-generalization claims. The exact-answer prompting/parser failed for text tasks. Gate targets were sparse. M7 seeds were deterministic. Robustness used one training seed. Future protocols should freeze a validated constrained-decoding or multiple-choice scoring method, introduce genuine stochastic seed variation, expand gate-target diversity, match teacher and effective token budgets exactly, and replicate on a second backend. These changes require a new protocol identity; they cannot revise this result.
