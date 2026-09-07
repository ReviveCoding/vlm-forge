# Limitations

- Confirmatory training was 16 optimizer steps per seed on one compact Qwen3-VL pair and one physical GPU.
- The three M7 seed configurations produced identical adapters and outcomes; there is no observed M7 between-seed variation.
- M3 and M7 matched optimizer steps and teacher calls, not teacher tokens or total effective tokens. M7 added replay tokens.
- The frozen exact-answer contract produced 0 accuracy on both MMLU and ARC-Challenge. Formal noninferiority differences are zero, but capability retention is not demonstrated.
- MathVision, MMLU, and ARC are E3 known-evaluation-exposure evidence. Only ForgeMM is fresh E0 synthetic evidence.
- MathVision and retention evaluations use deterministic subsets, not full official benchmarks.
- Synthetic ForgeMM cannot establish real-world generalization.
- Gate labels were sparse; five of 64 policy-freeze examples were HELPFUL.
- Robustness and grounding use 32 ForgeMM examples and seed 1729 only.
- Reward-hack flags are heuristic. The separate 40-pair study evaluates scorers, not model safety.
- A versioned post-protected statistical repair was necessary for duplicate MMLU source rows; no prediction or score changed, but formal intervals are labeled RESCORED.
- No human evaluation, Apple-device latency, production assessment, multi-GPU scaling, GRPO, DPO, learned reward model, or FastVLM transfer was completed in Tier 1.
