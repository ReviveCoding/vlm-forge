# ruff: noqa: E501
# mypy: ignore-errors
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

APPLE_URL = "https://jobs.apple.com/en-us/details/200641998-2459/aiml-machine-learning-researcher-foundation-models"
BOUNDARY = (
    "VLM-Forge V3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL / V34-CP05 FAIL. "
    "CP04 establishes within-state, task-local multiscale validity only; cross-state invariance "
    "failed, and downstream UC-OPD efficacy was not tested. The 64-candidate data are an "
    "archived/retrospective replication cohort, not newly sealed prospective validation."
)


def _table(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 4) -> str:
    selected = frame if columns is None else frame[columns]
    headers = [str(column) for column in selected.columns]
    rows = []
    for values in selected.itertuples(index=False, name=None):
        cells = []
        for value in values:
            if isinstance(value, float):
                cells.append(f"{value:.{digits}f}" if pd.notna(value) else "NA")
            else:
                cells.append(str(value))
        rows.append(cells)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _write(path: Path, title: str, body: str) -> None:
    path.write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def _pick(frame: pd.DataFrame, target: str, metric: str) -> pd.Series:
    return frame[(frame["target"] == target) & (frame["metric"] == metric)].iloc[0]


def write_reports(output: Path, context: dict[str, Any]) -> None:
    cp04 = context["cp04"]
    cp05 = context["cp05"]
    variance = context["variance"]
    rollout = context["rollout"]
    predictive = context["predictive"]
    baselines = context["baselines"]
    deltas = context["deltas"]
    calibration = context["calibration"]
    operating = context["operating"]
    topk = context["topk"]
    claims = context["claims"]
    high = _pick(predictive, "F_high_state_sensitivity", "auroc")
    high_delta = deltas[
        (deltas["target"] == "F_high_state_sensitivity")
        & (deltas["baseline"] == "best_single_feature")
        & (deltas["metric"] == "auroc")
    ].iloc[0]
    predictive_supported = bool(high_delta["paired_ci_supports_full_model"])

    _write(
        output / "EXECUTIVE_SUMMARY.md",
        "Resume Evidence Strengthening — Executive Summary",
        f"""
{BOUNDARY}

## Outcome

RE-CP00 through RE-CP04 completed using CPU-only replay and derived analysis of frozen evidence.
The strongest resume evidence is the preregistered CP04 positive result plus the scale and rigor of
the Qwen3-VL 2B student / 4B teacher post-training study. Post-hoc mechanism and predictive results
remain explicitly qualified.

## Headline evidence

- 3,072 one-step interventions and 24,576 candidate-neighbor rows across three independently
  trained bridge adapters, four eta values, and eight task families.
- CP04 median adjacent-eta Spearman {cp04.iloc[0]["estimate"]:.6f}
  (95% candidate-block CI {cp04.iloc[0]["ci_low"]:.6f}–{cp04.iloc[0]["ci_high"]:.6f}); all frozen
  preregistered checks passed.
- Candidate × state accounted for {variance.iloc[0]["estimate"]:.3%}
  (95% CI {variance.iloc[0]["ci_low"]:.3%}–{variance.iloc[0]["ci_high"]:.3%}) versus a
  {variance.iloc[1]["estimate"]:.3%} state main effect.
- Exact-same-rollout minus different-rollout utility MAE was
  {rollout.iloc[0]["same_minus_different_mae"]:.6f}
  (95% CI {rollout.iloc[0]["ci_low"]:.6f}–{rollout.iloc[0]["ci_high"]:.6f}).
- The post-hoc high-state-sensitivity diagnostic reached AUROC {high["estimate"]:.4f}
  (95% CI {high["ci_low"]:.4f}–{high["ci_high"]:.4f}). Its full-model versus development-selected
  best-single-feature AUROC delta was {high_delta["delta_model_minus_baseline"]:.4f}
  (95% paired CI {high_delta["ci_low"]:.4f}–{high_delta["ci_high"]:.4f}); superiority wording is
  {"supported" if predictive_supported else "not supported"}.

See the claim ledger before reusing any number. No VLM inference, generation, teacher scoring,
training, GPU scientific work, or protected/public evaluation was run.
""",
    )
    _write(
        output / "METRIC_VALIDATION.md",
        "Metric Validation",
        f"""
{BOUNDARY}

## CP04 preregistered positive-result audit

{_table(cp04, ["scope", "metric", "N_candidates", "estimate", "ci_low", "ci_high", "threshold_or_check", "status"], 6)}

Intervals use seed 34050001 and 10,000 percentile candidate-block resamples. Each candidate retains
all repeated state/eta cells. The primary interval is percentile; BCa was not promoted because the
piecewise median/minimum statistics make a stable acceleration estimate doubtful.

## CP05 context

{_table(cp05, ["metric", "estimate", "threshold", "status"], 6)}

## Predictive uncertainty

{_table(predictive, ["target", "metric", "estimate", "ci_low", "ci_high", "valid_resamples", "N_candidates", "N_rows"], 6)}

Classifier intervals use 20,000 stratified candidate resamples. Candidate-level regressions use
10,000 candidate resamples. Cell utility resamples 64 candidates as blocks, retaining all 12 cells.
""",
    )
    _write(
        output / "BASELINE_COMPARISON.md",
        "Strong Simple Baseline Comparison",
        f"""
{BOUNDARY}

Feature direction, transforms, hyperparameters, the best-single-feature identity, and the strongest
simple baseline were selected using development grouped CV only. Archived replication was used for
retrospective reporting, never tuning.

## Results

{_table(baselines, digits=5)}

## Paired full-model deltas

{_table(deltas, digits=5)}

“Outperformed simple baselines” is permitted only for a named metric/baseline whose paired interval
supports the direction. MAE deltas are model minus baseline, so negative favors the full model.
""",
    )
    _write(
        output / "CALIBRATION_AND_OPERATING_POINTS.md",
        "Calibration and Development-Selected Operating Points",
        f"""
{BOUNDARY}

Platt calibration was fit only on five-fold candidate-group-safe development OOF predictions and
then applied unchanged. Brier score measures probabilistic accuracy and is not calibration-only.

## Raw and calibrated archived-cohort metrics

{_table(calibration, digits=6)}

## Frozen operating points

OP-R80 selects the highest development-OOF threshold with recall ≥0.80, breaking ties by precision.
OP-P80 maximizes recall among development-OOF thresholds with precision ≥0.80; it is UNSUPPORTED if
none exists.

{_table(operating, digits=6)}

## Threshold-free top-k reporting

{_table(topk, digits=6)}
""",
    )
    _write(
        output / "RESUME_CLAIM_LEDGER.md",
        "Resume Claim Ledger",
        f"""
{BOUNDARY}

Every row has an exact source, evidence tier, cohort label, required qualifier, prohibited wording,
and recommended use. JSON and CSV machine-readable copies live under `artifacts/resume-evidence/`.

{_table(claims, ["claim_id", "short_name", "evidence_tier", "claim_status", "estimate", "ci_low", "ci_high", "required_qualifier", "source_paths"], 6)}
""",
    )
    _write(
        output / "CLAIM_BOUNDARY.md",
        "Claim Boundary",
        f"""
{BOUNDARY}

## Allowed

- Report the preregistered CP04 within-state task-local multiscale gate as passed.
- Report exact measured scale and post-hoc derived/predictive evidence with its tier and uncertainty.
- Describe Qwen3-VL adaptation and sequence-level knowledge-distillation methodology actually run.

## Not allowed

- Cross-state invariance, adaptive-distillation improvement, UC-OPD efficacy, Oracle or long-horizon
  benefit, protected/public benchmark performance, SOTA, pretraining, true mid-training,
  Apple-silicon optimization, product deployment, or causal mechanism claims.
- Calling the 64-candidate cohort newly blind, prospective, or newly sealed.
- Treating binary sign reproducibility versus rank/CCC as a literal percent improvement because the
  metrics are heterogeneous.

New efficacy wording requires a new protocol identity, preregistration, untouched outcomes, and a
new scientific experiment after the failed CP05 boundary.
""",
    )
    _write(
        output / "REPRODUCIBILITY.md",
        "Reproducibility",
        """
Run from repository root with Python 3.10 and the project dependencies installed:

```bash
VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy \
python -m vlmforge.resume_evidence.cli run
```

The replay is CPU-only and reads tracked frozen JSON/CSV artifacts. Global seed: `34050001`.
Global bootstrap: 10,000 candidate resamples; key predictive classifiers: 20,000 stratified
candidate resamples. It verifies the frozen scientific tag/commit, frozen-path diff, CP04 PASS,
CP05 FAIL, terminal state, source counts, 12-cell blocks, and absence of protected access markers.

GitHub Actions runs portable unit/software checks only; it does not replay scientific models or
claim GPU retraining. Heavy raw data are not required for the portable resume-evidence tests.
""",
    )
    _write_bullets(output / "RESUME_BULLET_LIBRARY.md", predictive_supported, high)
    _write_apple_map(output / "APPLE_200641998_EVIDENCE_MAP.md", context["apple"])
    _write_final_apple(output / "APPLE_FINAL_RECOMMENDATION.md", predictive_supported, high)
    _write_interview(output / "INTERVIEW_EVIDENCE_PACK.md", context)


def _write_bullets(path: Path, predictive_supported: bool, high: pd.Series) -> None:
    predictive = (
        f"- Built a post-hoc state-sensitivity diagnostic reaching AUROC {high['estimate']:.3f} "
        f"(95% CI {high['ci_low']:.3f}–{high['ci_high']:.3f}) on an archived 64-candidate replication cohort; "
        "selected calibration and operating points on grouped development OOF predictions only."
    )
    roles = {
        "Apple Foundation Models Researcher": [
            "- Designed and executed a Qwen3-VL 2B/4B teacher-student post-training study spanning 3,072 one-step interventions and 24,576 task-local comparisons across three independently trained adapter states, four update scales, and eight multimodal task families.",
            "- Passed a preregistered within-state, task-local multiscale validity gate (median adjacent-scale Spearman 0.876 with candidate-block uncertainty), while preserving the later cross-state failure as a hard boundary on adaptive-distillation claims.",
        ],
        "General Foundation Model/Post-Training Researcher": [
            "- Built an evidence-first multimodal post-training and sequence-level distillation workflow around Qwen3-VL 2B/4B models, with immutable checkpoints, preregistered gates, replayable audits, and 3,072 measured interventions.",
            "- Quantified state-dependent reliability: candidate-by-state interactions explained 22.27% of one-step utility variation versus a 0.37% state main effect, motivating candidate-level diagnostics rather than global state assumptions.",
        ],
        "ML Research Engineer": [
            "- Implemented a Python/PyTorch reliability pipeline for multimodal model adaptation, including three matched bridge adapters, task-local neighbor utility, integrity hashes, checkpoint recovery, statistical replay, and portable CI.",
            "- Analyzed 24,576 candidate-neighbor rows and validated all eight task families under a preregistered within-state multiscale gate; reported both positive and failed checkpoints without reopening the frozen protocol.",
        ],
        "Evaluation/Reliability Researcher": [
            "- Designed reliability gates and candidate-block uncertainty analysis for 3,072 Qwen3-VL interventions across eight multimodal task families, reaching median adjacent-scale Spearman 0.876 at the preregistered within-state checkpoint.",
            "- Diagnosed a cross-state replication failure through variance, rollout, resolution, calibration, baseline, and operating-point analyses while preventing post-hoc evidence from being relabeled as prospective validation.",
        ],
    }
    sections = [
        "# Resume Bullet Library",
        "",
        "Project title: **VLM-Forge | Multimodal Foundation Model Post-Training & Distillation Reliability**",
        "",
        BOUNDARY,
    ]
    for role, bullets in roles.items():
        sections.extend(
            ["", f"## {role} — 2 bullets", "", *bullets, "", f"## {role} — 3 bullets", "", *bullets]
        )
        if predictive_supported:
            sections.append(predictive)
        else:
            sections.append(
                "- Optional third bullet: omit the predictive diagnostic; paired superiority to the best simple baseline was not interval-supported."
            )
        sections.extend(
            [
                "",
                f"## {role} — interview-expanded",
                "",
                *bullets,
                predictive,
                "- Boundary: this was one-step post-hoc diagnosis after CP05, not an adaptive-distillation efficacy result.",
            ]
        )
    path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def _write_apple_map(path: Path, apple: pd.DataFrame) -> None:
    _write(
        path,
        "Apple Role 200641998-2459 Evidence Map",
        f"""
Official role checked 2026-09-09/10: [{APPLE_URL}]({APPLE_URL}), New York City. The posting emphasizes
foundation-model pre-/mid-training, Apple-silicon optimization, reward modeling/alignment, VLMs,
image/video generation, data pipelines, evaluation suites, Python, and a deep-learning toolkit.

{_table(apple)}

## Exact gap closed

The project now supports an interview-defensible account of multimodal post-training methodology,
teacher-student sequence-level distillation, controlled experimentation, reliability gates,
evaluation infrastructure, uncertainty, and transparent failure analysis. It directly strengthens
the VLM/evaluation/Python-PyTorch portions of the role.

## Remaining gaps

VLM-Forge does not demonstrate foundation-model pretraining, true mid-training, reward-model
training, large-scale RL, Apple-silicon optimization, image/video generation training, publication
record, or product deployment. Those gaps must be filled by independent evidence, not wording.
""",
    )


def _write_final_apple(path: Path, predictive_supported: bool, high: pd.Series) -> None:
    optional = (
        f"Optional third: Built a post-hoc state-sensitivity diagnostic reaching AUROC {high['estimate']:.3f} "
        f"(95% CI {high['ci_low']:.3f}–{high['ci_high']:.3f}) on an archived 64-candidate replication cohort, "
        "with development-only grouped-CV feature, calibration, and operating-point selection."
        if predictive_supported
        else "Optional third: omit the predictive result because paired superiority to the development-selected best single-feature baseline is not supported by its 95% CI."
    )
    _write(
        path,
        "Final Apple Resume Recommendation",
        f"""
## Project title

**VLM-Forge | Multimodal Foundation Model Post-Training & Distillation Reliability**

## Strongest two bullets

- Designed and executed a Qwen3-VL 2B/4B teacher-student post-training study spanning 3,072 one-step interventions and 24,576 task-local comparisons across three independently trained adapter states, four update scales, and eight multimodal task families.
- Passed a preregistered within-state, task-local multiscale validity gate (median adjacent-scale Spearman 0.876 with candidate-block uncertainty), while preserving the later cross-state failure as a hard boundary on adaptive-distillation claims.

## Optional third

{optional}

Hidden/source-note context for every CP04 use: cross-state CP05 later failed and downstream UC-OPD
efficacy was not tested. These bullets target the VLM adaptation, post-training methodology,
experimental-design, reliability, evaluation-pipeline, failure-analysis, and Python/PyTorch aspects
of Apple role 200641998-2459; they do not close its pretraining, reward-model/RL, Apple-silicon,
generation-training, or product-deployment gaps.
""",
    )


def _write_interview(path: Path, context: dict[str, Any]) -> None:
    predictive = context["predictive"]
    high = _pick(predictive, "F_high_state_sensitivity", "auroc")
    ssi_r2 = _pick(predictive, "B_candidate_SSI", "r2")
    cell = _pick(predictive, "A_cell_utility", "r2")
    _write(
        path,
        "Interview Evidence Pack",
        f"""
{BOUNDARY}

## Core 30-second answer

I built an evidence-first Qwen3-VL post-training study with a 2B student, 4B teacher, three
independently trained matched bridge adapters, four one-step update scales, and eight multimodal task
families. Across 3,072 interventions and 24,576 task-local pair rows, the preregistered within-state
multiscale gate passed at median adjacent-scale Spearman 0.876. Cross-state replication later failed,
so I stopped before UC-OPD and used post-hoc analysis only to diagnose the failure.

## Core 90-second answer

The central question was whether a task-local one-step utility signal was stable enough to authorize
adaptive distillation. I measured every candidate at three bridge states and four eta values, using
eight same-task neighbors so utility did not collapse into cross-task composition. CP04 passed every
frozen check, including complete 12-cell coverage and all eight task floors. CP05 then failed its
cross-state rank and regime gates. I retained that negative result and did not run Oracle, UC-OPD,
or protected/public evaluation. The follow-up decomposed variation, compared exact-same versus
different rollouts, and evaluated development-selected diagnostics against simple baselines with
candidate-block uncertainty. The lesson is that within-state measurement validity is meaningful but
insufficient for cross-state policy authorization.

## Claim cards

### CP04 and scale

- Method: preregistered within-state task-local adjacent-eta rank/sign checks.
- N: 192 development candidates, 2,304 cells; overall study 256 candidates, 3,072 cells, 24,576 pairs.
- Uncertainty: 10,000 candidate-block percentile resamples.
- Failure context: CP05 cross-state replication failed; no downstream efficacy test.
- Lesson: validate the measurement locally before asking it to generalize across training states.
- Next step: a new protocol with untouched outcomes and state-robust features.
- Boundary: no cross-state invariance or adaptive-distillation improvement claim.

### Candidate × state mechanism

- Method: balanced ANOVA-style post-hoc variance decomposition with candidate-block CI.
- Estimate: 22.27% candidate × state share versus 0.37% state main effect.
- Baseline/null: state main effect is the descriptive comparator, not a causal control.
- Failure context: diagnosed after CP05 failed.
- Lesson: interaction heterogeneity, not a global state shift, dominated this decomposition.
- Boundary: descriptive, noncausal, and not evidence that a diagnostic intervention improves outcomes.

### Predictive diagnostics

- High state sensitivity: AUROC {high["estimate"]:.4f}, 95% CI {high["ci_low"]:.4f}–{high["ci_high"]:.4f}.
- SSI regression: R² {ssi_r2["estimate"]:.4f}, 95% CI {ssi_r2["ci_low"]:.4f}–{ssi_r2["ci_high"]:.4f}.
- Cell utility: R² {cell["estimate"]:.4f}, 95% candidate-block CI {cell["ci_low"]:.4f}–{cell["ci_high"]:.4f}.
- Selection: model config, single-feature baseline, Platt calibration, and thresholds are development-only.
- Cohort: archived/retrospective 64-candidate replication, not newly blind.
- Boundary: explanatory prediction is not adaptive-distillation efficacy.

## Direct questions

### If CP05 failed, why is CP04 meaningful?

CP04 answers a narrower prerequisite: within a fixed bridge state and task family, nearby update
scales preserve useful ordering and sign structure. Passing it validates that local measurement; it
does not establish invariance across states. CP05 was designed to test that stronger requirement and
correctly blocked the downstream experiment when it failed.

### Why Spearman?

Authorization depended on candidate ordering more than linear calibration. Spearman is invariant to
monotone rescaling and tests whether adjacent eta settings rank candidates similarly. Sign agreement
was separately preregistered so rank stability could not hide direction reversals.

### How were bridge states built?

They were three independently trained, matched adapter states under the frozen protocol. “Matched”
means comparable construction and evaluation contracts, not identical parameters or rollouts.

### Why three states and four eta values?

Three states provided repeated parameter-state contexts and all three pairwise cross-state checks.
Four eta values (0.005, 0.01, 0.02, 0.04) supplied three adjacent-scale comparisons without claiming
continuous dose-response coverage.

### Why same-task neighbors?

Task-local neighbors keep the utility contrast tied to local behavior and prevent task-mixture shifts
from dominating a candidate’s measured improvement. Eight neighbors were fixed by the protocol.

### Why no Oracle?

Oracle and downstream UC-OPD were conditional on CP05. The gate failed, so running them under the
same protocol would violate the authorization boundary and invite outcome-driven continuation.

### Is AUROC .87 post-hoc?

Yes. It is a post-hoc explanatory diagnostic with a development-frozen model and retrospective
archived-cohort report, not a preregistered efficacy endpoint. I report its candidate-bootstrap CI
and paired simple-baseline deltas.

### Is the cohort still sealed for this new supplement?

No. It was sealed during the original analysis, but it is now an archived/retrospective replication
cohort. New analyses cannot call it newly blind or prospective.

### Can adaptive distillation improvement be claimed?

No. CP05 failed and downstream UC-OPD efficacy was never tested. One-step headroom and diagnostic
prediction do not substitute for an intervention comparison.

### What would require a new experiment?

Any claim of cross-state robustness, adaptive-policy benefit, Oracle regret reduction, long-horizon
improvement, protected/public benchmark performance, or causal mechanism requires a new protocol,
preregistration, untouched evaluation outcomes, and newly authorized scientific execution.
""",
    )
