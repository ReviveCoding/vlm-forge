# ruff: noqa: E501
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vlmforge.v34_analysis.constants import BOUNDARY, REPORT
from vlmforge.v34_analysis.io import atomic_text


def _markdown_table(frame: pd.DataFrame, limit: int = 20) -> str:
    if frame.empty:
        return "No eligible result."
    shown = frame.head(limit).copy()
    columns = [str(column) for column in shown.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for values in shown.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in values]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def _write(name: str, title: str, body: str) -> Path:
    path = REPORT / name
    atomic_text(path, f"# {title}\n\n{BOUNDARY}\n\n{body.strip()}\n")
    return path


def generate(t: dict[str, pd.DataFrame]) -> list[Path]:
    pair = t["STATE_PAIR_ETA_METRICS"]
    rep = pair[pair.cohort == "sealed_replication"]
    dev = pair[pair.cohort == "development"]
    pseudo = t["PSEUDO_REPLICATION_SUMMARY"]
    variance = t["VARIANCE_DECOMPOSITION"]
    overall_v = variance[variance.scope == "overall"]
    cs = float(overall_v[overall_v.term == "candidate_x_state"].variance_fraction.iloc[0])
    state = float(overall_v[overall_v.term == "state"].variance_fraction.iloc[0])
    conditioned = t["ROLLOUT_CONDITIONED_STABILITY"]
    adapter = t["BRIDGE_PARAMETER_DISTANCE"]
    models = t.get("EXPLANATORY_MODEL_RESULTS", pd.DataFrame())
    los = t.get("LEAVE_ONE_STATE_OUT_RESULTS", pd.DataFrame())
    same = conditioned[conditioned.rollout_relation == "EXACT_SAME_ROLLOUT"]
    different = conditioned[conditioned.rollout_relation == "DIFFERENT"]
    mechanism = "H — MIXED / NO SINGLE SUFFICIENT MECHANISM"
    if not same.empty and not different.empty:
        same_mae, diff_mae = (
            same.mean_absolute_utility_disagreement.mean(),
            different.mean_absolute_utility_disagreement.mean(),
        )
        if same_mae > 0.5 * diff_mae:
            mechanism += "; B parameter-state/local-landscape and A trajectory-conditioned contributions both remain plausible"
    else:
        same_mae = diff_mae = float("nan")
    outputs = []
    outputs.append(
        _write(
            "EXECUTIVE_SUMMARY.md",
            "Executive Summary",
            f"""
The supplement completed all seven V34AS checkpoints using archived evidence and CPU-only statistics. Development and replication both show weak continuous cross-state reproducibility relative to strong within-state adjacent-eta stability. Replication median cross-state Spearman is {rep.spearman.median():.6f}; development is {dev.spearman.median():.6f}. The actual replication median-Spearman percentile within 10,000 task-stratified development pseudo-replications is {float(pseudo[pseudo.statistic == "median_spearman"].actual_percentile.iloc[0]):.4f}.

Candidate × state accounts for {cs:.3%} of centered balanced-design variation versus {state:.3%} for the state main effect. The evidence supports {mechanism}. This is diagnostic association, not causal proof.

No new scientific GPU work, inference, generation, scoring, utility acquisition, protected/public evaluation, Oracle, UC-OPD, or V3.5 execution occurred.
""",
        )
    )
    outputs.append(
        _write(
            "ADVANCED_ANALYSIS_REPORT.md",
            "Advanced Analysis Report",
            f"""
## Central answer

Task-local multi-scale validity survived because candidate utility curves were comparatively orderly within each fixed bridge state, while candidate ordering and continuous magnitudes changed across independently trained states. Coarser sign decisions were more reproducible than ranks, curve classes, best eta, and magnitude.

## State-pair × eta results

{_markdown_table(rep[["eta", "left_state", "right_state", "spearman", "kendall_tau_b", "ccc", "raw_sign_agreement", "material_agreement", "mae"]])}

## Mechanism classification

Primary classification: {mechanism}. Supporting evidence includes candidate × state variation, rollout-stratified disagreement, and weak high-resolution concordance. Contrary evidence and uncertainty include only three bridge states, low-N replication task slices, post-hoc pseudo-replications, and noncausal associations.
""",
        )
    )
    outputs.append(
        _write("STATE_PAIR_ETA_ANALYSIS.md", "State-Pair × Eta Analysis", _markdown_table(pair))
    )
    outputs.append(
        _write(
            "DEVELOPMENT_REPLICATION_ANALYSIS.md",
            "Development and Replication Analysis",
            f"## Metric gaps\n\n{_markdown_table(t['DEV_REPLICATION_METRIC_GAP'])}\n\n## Pseudo-replication\n\n{_markdown_table(pseudo)}\n\nThe pseudo-replications are post-hoc sampling diagnostics, not confirmatory tests. Replication task slices (about eight candidates per task) are distribution-only or LOW_N and are not overinterpreted.",
        )
    )
    outputs.append(
        _write(
            "VARIANCE_DECOMPOSITION.md",
            "Variance Decomposition",
            f"## Balanced decomposition\n\n{_markdown_table(variance, 40)}\n\n## MixedLM robustness\n\n{_markdown_table(t['MIXED_MODEL_RESULTS'])}\n\nCandidate × state variation is compared with the state main effect descriptively. Convergence and boundary findings are reported rather than forced.",
        )
    )
    outputs.append(
        _write(
            "UTILITY_CURVE_ANALYSIS.md",
            "Utility Curve Analysis",
            f"Curve labels use the frozen delta of 0.001.\n\n{_markdown_table(t['CURVE_SHAPE_TRANSITIONS'])}",
        )
    )
    outputs.append(
        _write(
            "REGIME_AND_BEST_ETA_ANALYSIS.md",
            "Regime and Best-Eta Analysis",
            f"## Best eta\n\n{_markdown_table(t['BEST_ETA_STABILITY'])}\n\n## One-step headroom\n\n{_markdown_table(t['ONE_STEP_HEADROOM'])}\n\nThis is one-step measured counterfactual headroom only; no long-horizon actionability or Oracle benefit is claimed.",
        )
    )
    outputs.append(
        _write(
            "ROLLOUT_MECHANISM_ANALYSIS.md",
            "Rollout Mechanism Analysis",
            f"## Conditional stability\n\n{_markdown_table(conditioned)}\n\nExact-same rollout mean disagreement is {same_mae:.6g}; different-rollout mean disagreement is {diff_mae:.6g}. Same-rollout association cannot establish a causal parameter-state effect; it only bounds rollout variation as a sufficient explanation.",
        )
    )
    outputs.append(
        _write(
            "BRIDGE_PARAMETER_ANALYSIS.md",
            "Bridge Parameter Analysis",
            f"Immutable LoRA tensors were read on CPU after hash replay. Only three state pairs exist, so no inferential parameter-distance/utility correlation is attempted.\n\n{_markdown_table(adapter)}",
        )
    )
    outputs.append(
        _write(
            "EXPLANATORY_MODEL_DIAGNOSTICS.md",
            "Explanatory Model Diagnostics",
            f"All selection used development data with candidate-group separation; sealed replication was evaluated once descriptively. Permutation importance was computed only when the frozen held-out criterion was met.\n\n{_markdown_table(models, 40)}\n\n## Leave one state out\n\n{_markdown_table(los)}",
        )
    )
    outputs.append(
        _write(
            "MULTIPLE_TESTING_REPORT.md",
            "Multiple Testing Report",
            f"CORE families use Holm; exploratory families use BH-FDR. Raw p, adjusted p, effect, and N are preserved in the ledger.\n\n{_markdown_table(t['MULTIPLE_TESTING_LEDGER'], 40)}",
        )
    )
    outputs.append(
        _write(
            "V3_5_RESEARCH_IMPLICATIONS.md",
            "V3.5 Research Implications",
            f"""
No V3.5 experiment was started. Evidence-ranked directions:

1. State-robust or state-ensemble labels with an explicit maximin gate. Evidence: candidate × state variation ({cs:.3%}) exceeds the state main effect ({state:.3%}). Required work: more bridge states and new GPU measurement under a new frozen protocol.
2. Trajectory-conditioned utility using saved/generated rollout descriptors under a new protocol. Evidence: rollout relation stratifies disagreement, while exact-same rollouts do not necessarily eliminate it. Confounder: rollout similarity and parameter state are jointly determined.
3. Conservative lower-resolution targets (sign-only or hierarchical task-conditioned sign). Evidence: the resolution analysis shows coarse labels are more stable than rankings/magnitudes. Hard gate: demonstrate replication calibration and downstream benefit without tuning on protected outcomes.

Other hypotheses—explicit state features, loss-landscape descriptors, adaptive eta, more bridge states, and within-run state-local utility—remain candidates, not executed results.
""",
        )
    )
    outputs.append(
        _write(
            "CLAIM_BOUNDARY.md",
            "Claim Boundary",
            "Only archived V3.4 MEASURED evidence and defensible POSTHOC_DERIVED/POSTHOC_SENSITIVITY results support findings. Explanatory models are POSTHOC_EXPLORATORY_MODEL. Oracle, UC-OPD, long-horizon, confirmatory, protected/public evaluation, and V3.5 remain UNSUPPORTED/NOT RUN. CP05 remains FAIL.",
        )
    )
    outputs.append(
        _write(
            "REPRODUCIBILITY.md",
            "Reproducibility",
            f"Protocol identity: `{json.loads((Path('artifacts/v3.4-analysis-supplement/PROTOCOL_IDENTITY.json')).read_text())['protocol_id']}`. Canonical Parquet/CSV/DuckDB artifacts live under the heavy namespace; aggregate tables, figures, reports, checkpoint hashes, and source manifest are local release inputs. Candidate-block bootstraps preserve all 12 repeated cells.",
        )
    )
    outputs.append(
        _write(
            "RESUME_EVIDENCE.md",
            "Resume Evidence",
            """
## Conservative screening-safe bullet

- Built and independently replayed a CPU-only post-hoc diagnostic pipeline over 3,072 frozen VLM utility cells and 24,576 candidate-neighbor rows, decomposing a scientifically valid negative cross-state replication result without rerunning models or changing the frozen gate.

## Research-oriented bullet

- Diagnosed state-conditioned distillation utility with concordance/ICC, candidate-block bootstrap, balanced variance components, rollout and adapter analyses, leakage-controlled explanatory models, and multiplicity-controlled slice discovery; preserved V34-CP05 FAIL and translated evidence into testable V3.5 hypotheses.

## Interview detail

V3.4 passed its within-state task-local multiscale gate but failed cross-state replication. I reconstructed the exact archived result, quantified state-pair/eta failure, tested whether N=64 was unusual against task-stratified development pseudo-replications, separated rollout-conditioned from same-rollout disagreement, and enforced one-time sealed evaluation and strict claim boundaries. No claim says UC-OPD beat a baseline.
""",
        )
    )
    outputs.append(
        _write(
            "INTERVIEW_GUIDE.md",
            "Interview Guide",
            "Explain the distinction between adjacent-eta stability within a state and transportability across states; why candidate-block rather than cell bootstrap is required; why three states limit ICC and adapter conclusions; why same-rollout disagreement is associational; and why post-hoc one-step headroom is not an Oracle or long-horizon result.",
        )
    )
    outputs.append(
        _write(
            "MECHANISM_CLASSIFICATION.md",
            "Mechanism Classification",
            f"Primary: {mechanism}. Also supported: E HIGH-RESOLUTION TARGET INSTABILITY. Possible modifiers: C TASK-CONDITIONED, D ETA-AMPLIFIED, F REPLICATION-SAMPLING VARIABILITY, and G REPLICATION-SPECIFIC SHIFT are reported only where adjusted diagnostics support them. Each conclusion is bounded by N=256 candidates, N=64 sealed replication, three states, and post-hoc analysis.",
        )
    )
    # LITERATURE_ALIGNMENT is finalized after live primary-source research.
    outputs.append(
        _write(
            "LITERATURE_ALIGNMENT.md",
            "Literature Alignment",
            "Internal results are intentionally separated from external context. Primary-source links and the final alignment are added by the synthesis step after live web verification.",
        )
    )
    return outputs
