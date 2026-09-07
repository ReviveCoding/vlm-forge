# Desktop study

Status: current primary-source pass performed 2026-09-07. Backend and dataset records remain fail-closed until exact revisions and licenses are captured in the registries.

## Distillation and framework feasibility

Agarwal et al.'s [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) addresses train/inference distribution mismatch by scoring student-generated sequences with a teacher and permits generalized divergence objectives. This is the conceptual basis for strict OPD, but VLM-Forge additionally requires current-policy provenance for every rollout and labels stale reuse as blockwise distillation.

Apple's 2026 [Unmasking On-Policy Distillation](https://machinelearning.apple.com/research/unmasking-on-policy-distillation) reports heterogeneity across tokens, questions, teachers, tasks, and student capacities, and finds no universally optimal distillation context. This motivates the gate hypothesis without proving that a deployable gate improves a trained student.

The current official [TRL DistillationTrainer documentation](https://huggingface.co/docs/trl/distillation_trainer) describes stable on-policy full-distribution distillation, chunked generalized JSD, PEFT integration, and VLM inputs; Qwen2-VL and Qwen2.5-VL are explicitly listed as tested. It also documents that colocated vLLM competes for memory and that server mode expects separate resources. VLM-Forge therefore starts with Transformers generation on the single 16-GB GPU.

The official [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer) supports multimodal data and lists Qwen2-VL among tested families. This makes a bounded Tier-2 pilot plausible only after Tier 1 and only if measured memory permits it.

PEFT's official [LoRA guide](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/lora.md) documents low-rank adapters and QLoRA-style all-linear targeting. The project will establish target-module correctness, save/reload equality, and peak VRAM in CP01 rather than treating nominal support as proof.

## Apple and efficient multimodal models

Apple's official [FastVLM repository](https://github.com/apple/ml-fastVLM) provides 0.5B, 1.5B, and 7B stages and distinguishes the code license from `LICENSE_MODEL`. The latter permits research use and research derivatives but excludes commercial product use. FastVLM is therefore `VERIFIED_RESEARCH_ONLY` and excluded from redistributable release weights. Its bespoke LLaVA backend and lack of demonstrated compatibility with current stable DistillationTrainer make it a transfer track, not the provisional reference backend. The repository's bulk `get_models.sh` is prohibited; any later transfer would retrieve exact assets only.

The [Apple Intelligence Foundation Language Models 2025 report](https://machinelearning.apple.com/research/apple-foundation-models-tech-report-2025) emphasizes a roughly 3B on-device model, multimodal training, quantization-aware deployment, SFT and RL, and separate capability/responsibility evaluation. It provides systems and evaluation context, not downloadable weights suitable for this study.

Apple's [third-generation foundation model overview](https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models) is relevant current context but likewise does not provide a reproducible open backend for this program.

FastVLM's efficient visual tokenization builds on the MobileCLIP line. The applicable lesson is to measure vision-encoder latency, resolution, tokens, and quality jointly rather than infer end-device latency from desktop CUDA measurements.

Apple's [MobileCLIP2](https://machinelearning.apple.com/research/mobileclip2) extends multimodal reinforced training with stronger teacher ensembles and caption generators, and reports that temperature tuning and diverse synthetic captions matter. It supports the broader premise that teacher utility is heterogeneous, but its contrastive image-text setting is not evidence for autoregressive RG-OPD.

## Reliability, retention, and reward integrity

Apple's 2026 [VLM robustness and CoT consistency study](https://machinelearning.apple.com/research/robustness-chain-thought-consistency) reports that misleading captions and incorrect CoT can expose grounding and faithfulness failures, including an accuracy-faithfulness trade-off after RL. VLM-Forge therefore keeps correctness, visual grounding, contextual robustness, and rationale consistency as separate guardrails.

Capability retention is treated as a multi-objective constraint, not folded into the multimodal mean. Development compares text replay and KL anchoring, while protected reporting keeps MMLU and ARC-Challenge changes separate.

Reward integrity is evaluated with machine-verifiable paired constructions before any optional learned reward model or RL work. A reward increase alone cannot promote a model.

Apple's [multimodal CoT post-training study](https://machinelearning.apple.com/research/chain-of-thought) uses a two-stage recipe—synthetic rationales followed by outcome-based preference optimization—and finds improvements in reasoning and direct-answer generalization. VLM-Forge uses this as motivation for explicit rationale evaluation, while avoiding the assumption that a correct final answer makes a rationale faithful.

Apple's [Normalized Rewards for Preference Learning](https://machinelearning.apple.com/research/normalized-rewards) attributes part of DPO-style over-optimization to partition-function mismatch and adds length-normalized probability regularization. It motivates M10/M11 and reward-overoptimization diagnostics in Tier 2, not a Tier-1 dependency.

Recent primary continual-finetuning work such as [On-Policy Replay](https://arxiv.org/abs/2605.29495) reports that replay can sharply reduce forgetting and that on-policy replay data can matter more than filtering for apparent response quality. This supports testing replay and KL anchoring separately and together; no retention method is selected before measured development evidence.

## Backend implication

The provisional first feasibility candidate is same-family Qwen2-VL: 2B student and 7B teacher, using LoRA/quantization only as measured memory requires. This is not locked until CP01 demonstrates identical tokenizer/vocabulary semantics, multimodal preprocessing, aligned token-state scoring, generation, update, adapter replay, deterministic evaluation, and sustainable 16-GB peak VRAM. SmolVLM2 is a compact fallback if and only if it passes the same strict full-distribution checks. No outcome benchmark is consulted to choose between them.

## Evidence boundary

This study establishes motivation and engineering priors. It does not establish that RG-OPD works, that FastVLM transfers, that any model is clean from evaluation exposure, or that a training run fits the target GPU. Those claims remain pending measured artifacts.
