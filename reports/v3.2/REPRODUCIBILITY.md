# VLM-Forge 3.2 reproducibility

Set `VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy` and use the recorded V3.2 protocol identity. Heavy CUDA work must run through `bootstrap/vlmforge-gpu-run.sh`; CPU fallback is prohibited.

Authoritative inputs are `research/v3.2/protocol.yaml`, `EVAL_CONTRACT.yaml`, `UTILITY_TARGET.yaml`, `GATE_CONTRACT.yaml`, and the corresponding `configs/v3.2` files. CP04 raw evidence is `v3.2/evidence/<protocol>/utility/gradient_utility.jsonl` in the heavy root. Verify its SHA256 is `b7028ffb5b8798004e318e11b505b2a765c24a3e89d5da6e45a29da323fae949` before rescoring.

The interrupted seven-row attempt is intentionally excluded from analysis and retained under `utility/interrupted_attempts/`. Re-execution is not required to reproduce reported metrics; use the immutable raw evidence and frozen contracts. Do not run M13 under this identity.
