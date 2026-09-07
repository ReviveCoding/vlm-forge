# M8 bounded GRPO pilot

Status: measured negative engineering result. This Tier-2 run has optional protocol identity `0668baf3f68795c94e6d06c59b9022d331527567e9391ef68025d06cbe59b2f7`; it does not reopen or modify the closed Tier-1 protocol.

The pilot initialized Qwen3-VL 2B from the M1 adapter, used two ForgeMM development examples, generated two completions for one sampled prompt, and attempted one GRPO optimizer step with exact machine-verifiable correctness reward. It ran through the reviewed GPU wrapper on `cuda:0`, without vLLM or protected data.

Both rollouts produced `C` for ground truth `C`, so reward mean was 1.0 and within-group reward standard deviation was 0. The measured loss and gradient norm were zero, the trainable-parameter hash did not change, and the saved adapter equals the initialization. The pilot therefore demonstrates that the installed TRL/Qwen3-VL/PEFT path can execute, but it does **not** demonstrate RL learning or improvement. Expanding or changing the reward/prompt set merely to obtain a nonzero update was not justified after observing this negative bounded result.

Trainer time was 2.617 seconds (0.000727 GPU-hours); the full wrapper phase lasted 15 seconds. Peak reserved VRAM was 4.04 GiB. Raw result, recovery manifest, telemetry, and their hashes are indexed in `artifacts/optional/M8_GRPO_PILOT.json`.
