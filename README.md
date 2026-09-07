# VLM-Forge 3.1

VLM-Forge is an evidence-first study of reliability-gated on-policy distillation (RG-OPD) for compact vision-language models. The frozen Tier-1 comparison is uniform strict OPD (M3) versus learned deployable RG-OPD with text replay (M7).

## Result

Tier-1 concludes **COMPLETE_RETAIN_BASELINE**. On the frozen equal-weight MathVision/structural-ForgeMM endpoint, M7 − M3 was **−0.0078125** accuracy (95% hierarchical bootstrap CI **[−0.03125, +0.01302]**). Seed effects were +0.01172, −0.00781, and −0.02734. M7 used 16.3% fewer teacher-scored tokens, but added replay tokens, used more training GPU time, and did not improve quality.

MMLU and ARC-Challenge were both 0 for both methods under the frozen exact parser because outputs were predominantly verbose/format-mismatched. Those results are retained as negative evidence and do not support a capability-retention claim. No post-protected prompt or parser tuning was performed.

## Reproduce and inspect

The authoritative repository is this directory. Large models, datasets, checkpoints, raw predictions, and the DuckDB warehouse live under `VLMFORGE_HEAVY_ROOT` (normally `/home/bjw-0/vlm-forge-heavy`).

```bash
export VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy
source "$VLMFORGE_HEAVY_ROOT/venvs/vlmforge/bin/activate"
python -m vlmforge.controller run-all --resume
pytest
```

GPU commands must use reviewed escalation through `bootstrap/vlmforge-gpu-run.sh`. Protected artifacts are immutable and protocol-bound. See [the technical report](reports/final/VLM_FORGE_TECHNICAL_REPORT.md), [reproducibility guide](reports/final/REPRODUCIBILITY.md), and [claim ledger](reports/final/CLAIM_LEDGER.md).

## Evidence layout

- `research/`: protocol, endpoint, experiment matrix, hypotheses, and primary-source study.
- `artifacts/checkpoints/`: immutable CP00–CP09 project checkpoints.
- `artifacts/analysis/`: aggregate statistics, transitions, guardrails, and compute tables.
- `reports/figures/`: figures backed by measured or defensibly derived evidence.
- `reports/final/`: report, cards, limitations, resume evidence, and claim ledger.
- Heavy root: model snapshots, generated data, adapters, raw predictions, canonical Parquet, and DuckDB.

Historical bootstrap and sandbox artifacts are intentionally preserved. No remote publication or model-weight redistribution is performed.
