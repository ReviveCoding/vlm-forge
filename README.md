# VLM-Forge 3.4

V3.4 is a new task-local, multi-scale, state-conditioned empirical distillation
utility protocol on `v3.4-followup`. It concludes
**COMPLETE_ITERATE_NEW_PROTOCOL** at the frozen CP05 cross-state replication
gate. CP04 passed on all 2,304 development measurements, but the complete 768-cell
sealed replication failed three cross-state requirements: median cross-state
Spearman was 0.289858 (required at least 0.50), the minimum was 0.070604
(required at least 0.20), and regime-label agreement was 0.50 (required at least
0.60).

Oracle actionability, learned UC-OPD, long-horizon and confirmatory training, and
protected/public evaluation were therefore prohibited. They are unsupported, not
measured zeros. No V3.4 protected data was generated or accessed, and no gate,
eta, neighborhood, bridge state, cohort, threshold, statistic, or sign definition
was changed after observing results.

See the [V3.4 technical report](reports/v3.4/VLM_FORGE_V3_4_TECHNICAL_REPORT.md),
[claim ledger](reports/v3.4/CLAIM_LEDGER.md), and
[checkpoint status](reports/v3.4/CHECKPOINT_STATUS.md). The
[V3.4 execution specification](VLMFORGE_CODEX_MASTER_V3_4.md) is authoritative.

## V3.3 archived result

V3.3 is a new direct-counterfactual-held-out-utility protocol on `v3.3-followup`.
It tests utility stability, then an oracle's downstream benefit, before allowing
learned gating or confirmatory training. Negative results are valid completion.

## V3.3 result

V3.3 concludes **COMPLETE_ITERATE_NEW_PROTOCOL** at CP02. All 384 planned
counterfactual utility labels were measured. Cross-scale Spearman was **0.48696**,
below the predeclared **0.50** minimum; sign agreement was 0.67708, with 177
materially positive and 188 materially harmful cases. The stability gate did not
pass, so oracle and learned-gate training were prohibited. This is not evidence
of M20 efficacy or teacher efficiency. No V3.3 protected data was generated or
accessed, and the threshold was not relaxed after seeing the result.

See the [V3.3 technical report](reports/v3.3/VLM_FORGE_TECHNICAL_REPORT.md) and
[claim ledger](reports/v3.3/CLAIM_LEDGER.md). The neighborhood and low-precision
execution limitations are part of the result; this does not establish universal
instability of direct training utility.

The [V3.3 execution specification](VLMFORGE_CODEX_MASTER_V3_3.md) is authoritative.
See [current checkpoint status](reports/v3.3/CHECKPOINT_STATUS.md),
[resource review](reports/v3.3/RESOURCE_REVIEW.md), and
[engineering decisions](reports/v3.3/ENGINEERING_DECISIONS.md).
All V3.3 heavy evidence is isolated under `/home/bjw-0/vlm-forge-heavy/v3.3/`.
Protected V3.3 rows may be generated only after V33-CP07 PASS.

V3.1 and V3.2 are closed historical studies. Their local tags, protocol files,
reports, claim ledgers and scientific evidence remain immutable.

VLM-Forge 3.2 is a negative-but-valid follow-up to the immutable V3.1 baseline. V3.1 remains archived at local tag `vlm-forge-v3.1.0`; its scientific results are unchanged.

## V3.2 result

V3.2 concludes **COMPLETE_ITERATE_NEW_PROTOCOL** at its CP04 hard gate. The parser-independent multiple-choice likelihood contract passed, the gradient-utility distribution was informative, and the teacher-informed G-U3 gate fit held-out gradient alignment. However, gradient alignment did not predict the matched one-step KD effect: Spearman was −0.0326, sign agreement 0.4688, and the harmful false-positive rate 0.5789. Full M13 was therefore prohibited, and no V3.2 protected examples were generated or accessed.

See the [V3.2 technical report](reports/v3.2/VLM_FORGE_TECHNICAL_REPORT.md), [claim ledger](reports/v3.2/CLAIM_LEDGER.md), and [checkpoint status](reports/v3.2/CHECKPOINT_STATUS.md).

## V3.1 archived result

VLM-Forge is an evidence-first study of reliability-gated on-policy distillation (RG-OPD) for compact vision-language models. The frozen Tier-1 comparison is uniform strict OPD (M3) versus learned deployable RG-OPD with text replay (M7).

Tier-1 concludes **COMPLETE_RETAIN_BASELINE**. On the frozen equal-weight MathVision/structural-ForgeMM endpoint, M7 − M3 was **−0.0078125** accuracy (95% hierarchical bootstrap CI **[−0.03125, +0.01302]**). Seed effects were +0.01172, −0.00781, and −0.02734. M7 used 16.3% fewer teacher-scored tokens, but added replay tokens, used more training GPU time, and did not improve quality.

MMLU and ARC-Challenge were both 0 for both methods under the frozen exact parser because outputs were predominantly verbose/format-mismatched. Those results are retained as negative evidence and do not support a capability-retention claim. No post-protected prompt or parser tuning was performed.

## Reproduce and inspect

The authoritative repository is this directory. Large models, datasets, checkpoints, raw predictions, and the DuckDB warehouse live under `VLMFORGE_HEAVY_ROOT` (normally `/home/bjw-0/vlm-forge-heavy`).

```bash
export VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy
source "$VLMFORGE_HEAVY_ROOT/venvs/vlmforge/bin/activate"
pytest
```

The historical `vlmforge.controller` runs the archived protocol and is not a V3.3
resume entrypoint. V3.3 phase commands and immutable recovery requirements are
documented in its execution specification and reports. Do not rerun a completed
phase over an existing evidence namespace.

GPU commands must use reviewed escalation through `bootstrap/vlmforge-gpu-run.sh`. Protected artifacts are immutable and protocol-bound. The archived V3.1 materials remain in `reports/final/`.

## Evidence layout

- `research/`: protocol, endpoint, experiment matrix, hypotheses, and primary-source study.
- `artifacts/checkpoints/`: immutable CP00–CP09 project checkpoints.
- `artifacts/analysis/`: aggregate statistics, transitions, guardrails, and compute tables.
- `reports/figures/`: figures backed by measured or defensibly derived evidence.
- `reports/final/`: report, cards, limitations, resume evidence, and claim ledger.
- Heavy root: model snapshots, generated data, adapters, raw predictions, canonical Parquet, and DuckDB.

Historical bootstrap and sandbox artifacts are intentionally preserved. No remote publication or model-weight redistribution is performed.
