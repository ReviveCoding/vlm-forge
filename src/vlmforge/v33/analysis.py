from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmforge.io import atomic_write_text, canonical_sha256, sha256_file
from vlmforge.v33.control import ART, HEAVY, REPORT, heavy, identity, now, read, write_once
from vlmforge.v33.integrity import replay


def compute_ledger() -> dict[str, Any]:
    wrapper_jobs: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] = {}
    ending = False
    for line in (HEAVY / "logs/gpu-owner.log").read_text().splitlines():
        if line == "GPU JOB START":
            current = {}
            ending = False
        elif line == "GPU JOB END":
            ending = True
        elif line.startswith("time=") and current is not None:
            current["end" if ending else "start"] = line.split("=", 1)[1]
        elif line.startswith("command="):
            current["command"] = line.split("=", 1)[1]
        elif line.startswith("telemetry="):
            current["telemetry"] = line.split("=", 1)[1]
        elif line.startswith("exit_code=") and "telemetry" in current:
            current["exit_status"] = int(line.split("=", 1)[1])
            current["wall_seconds"] = (
                datetime.fromisoformat(current["end"]) - datetime.fromisoformat(current["start"])
            ).total_seconds()
            wrapper_jobs[current["telemetry"]] = dict(current)
    phases = []
    for start_path in sorted((heavy() / "phases").glob("*/START.json")):
        start = read(start_path)
        end_path = start_path.parent / "END.json"
        end = read(end_path) if end_path.exists() else {}
        telemetry = Path(start["telemetry"])
        frame = pd.read_csv(telemetry, skipinitialspace=True)
        phases.append(
            {
                "phase": start_path.parent.name,
                "status": end.get("status", "INTERRUPTED"),
                "elapsed_seconds": end.get("elapsed_seconds"),
                "wrapper_wall_seconds": wrapper_jobs[str(telemetry)]["wall_seconds"],
                "start_sha256": sha256_file(start_path),
                "end_sha256": sha256_file(end_path) if end_path.exists() else None,
                "telemetry_sha256": sha256_file(telemetry),
                "peak_memory_mib": int(frame.memory_used_mib.max()),
                "maximum_temperature_c": float(frame.temperature_c.max()),
                "mean_sampled_gpu_utilization_percent": float(frame.utilization_gpu_percent.mean()),
            }
        )
    qualification = []
    for path in sorted((heavy() / "qualification").glob("attempt_*/START.json")):
        start = read(path)
        end_path = path.parent / "END.json"
        failed = path.parent / "FAILURE.json"
        end = read(end_path) if end_path.exists() else read(failed)
        elapsed = (
            datetime.fromisoformat(end["timestamp"]) - datetime.fromisoformat(start["timestamp"])
        ).total_seconds()
        qualification.append(
            {
                "attempt": path.parent.name,
                "elapsed_seconds": elapsed,
                "status": end.get("status", "FAILED"),
                "telemetry_sha256": sha256_file(Path(start["telemetry"])),
            }
        )
    record = read(ART / "utility/PROCESS_RECOVERY_QUALIFICATION.json")
    recovery_seconds = sum(r["elapsed_seconds"] for r in record["results"].values())
    utility_seconds = sum(float(p["elapsed_seconds"] or 0) for p in phases)
    qualification_seconds = sum(float(p["elapsed_seconds"]) for p in qualification)
    selected_telemetry = [
        str(read(p)["telemetry"]) for p in sorted((heavy() / "phases").glob("*/START.json"))
    ]
    selected_telemetry += [
        str(read(p)["telemetry"])
        for p in sorted((heavy() / "qualification").glob("attempt_*/START.json"))
    ]
    selected_telemetry.append(record["telemetry"])
    selected_jobs = [wrapper_jobs[path] for path in selected_telemetry]
    wrapper_total = sum(job["wall_seconds"] for job in selected_jobs)
    return {
        **identity(),
        "evidence_class": "DERIVED",
        "utility_phase_records": phases,
        "qualification_attempts": qualification,
        "utility_including_bridge_and_load_wall_gpu_hours": utility_seconds / 3600,
        "backend_qualification_wall_gpu_hours": qualification_seconds / 3600,
        "separate_candidate_replay_wall_gpu_hours": recovery_seconds / 3600,
        "total_recorded_gpu_phase_hours": (
            utility_seconds + qualification_seconds + recovery_seconds
        )
        / 3600,
        "total_wrapper_wall_gpu_hours": wrapper_total / 3600,
        "wrapper_command_records": selected_jobs,
        "wrapper_command_records_identity": canonical_sha256(selected_jobs),
        "clock_accounting_note": "Both monotonic subphase elapsed time and wrapper UTC wall "
        "duration are retained; they can differ with host/VM clock adjustment or suspension. "
        "Use wrapper wall duration for reserved-GPU accounting and do not conflate it with "
        "utilization-integrated active GPU time.",
        "accounting_scope": "elapsed owned GPU phases including model load and host overhead; "
        "not utilization-integrated GPU execution time; wrapper acquisition overhead excluded",
        "study_A_total_budget_matched_efficacy": "UNSUPPORTED_NOT_RUN",
        "study_B_teacher_budget_efficiency": "UNSUPPORTED_NOT_RUN",
        "teacher_efficiency_claim_allowed": False,
    }


def main() -> None:
    utility = read(ART / "utility/QUALIFICATION.json")
    failure_gate = "V33-CP02" if utility["decision"] != "PASS" else None
    for gate, path in [
        ("V33-CP03", ART / "oracle/QUALIFICATION.json"),
        ("V33-CP04", ART / "gate/QUALIFICATION.json"),
    ]:
        if path.exists() and read(path)["decision"] != "PASS":
            failure_gate = gate
    if failure_gate is None:
        raise RuntimeError("Negative terminalization requires an actually failed scientific gate")
    audit = replay()
    if audit["status"] != "PASS":
        raise RuntimeError(f"Integrity failure is not scientific negative evidence: {audit}")
    raw = heavy() / "utility/direct_utility.jsonl"
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    frame = pd.DataFrame(
        [
            {
                "candidate_id": r["candidate_id"],
                "task_family": r["features"]["task_family"],
                "gate_split": r["gate_split"],
                "small": r["scales"]["eta_small"]["u_local"],
                "reference": r["scales"]["eta_reference"]["u_local"],
                "same_task_neighbors": r["scales"]["eta_reference"]["same_task_neighbors"],
            }
            for r in records
        ]
    )
    summaries = {}
    for family, group in frame.groupby("task_family"):
        corr = float(group.small.corr(group.reference, method="spearman"))
        summaries[str(family)] = {
            "count": len(group),
            "mean": float(group.reference.mean()),
            "std": float(group.reference.std()),
            "material_positive": int((group.reference >= 0.001).sum()),
            "material_harmful": int((group.reference <= -0.001).sum()),
            "scale_spearman": corr if math.isfinite(corr) else None,
            "scale_sign_agreement": float(
                (np.sign(group.small) == np.sign(group.reference)).mean()
            ),
        }
    rng = np.random.default_rng(330339)
    correlations = []
    for _ in range(2000):
        sample = frame.iloc[rng.integers(0, len(frame), len(frame))]
        correlation = float(sample.small.corr(sample.reference, method="spearman"))
        if math.isfinite(correlation):
            correlations.append(correlation)
    ci = np.quantile(correlations, [0.025, 0.975]).tolist() if correlations else None
    result = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "terminal_state": "COMPLETE_ITERATE_NEW_PROTOCOL",
        "failed_scientific_gate": failure_gate,
        "utility": utility,
        "per_task_reliability": summaries,
        "descriptive_candidate_bootstrap_95_interval": ci,
        "bootstrap_requested": 2000,
        "bootstrap_nondegenerate": len(correlations),
        "interval_limitations": "descriptive candidate resampling, shared neighborhoods "
        "violate independence; not a confirmatory efficacy confidence interval",
        "raw_utility_sha256": sha256_file(raw),
        "compute": compute_ledger(),
        "protected_data_generated_or_accessed": False,
        "downstream_confirmatory_efficacy": "UNSUPPORTED_NOT_RUN",
        "teacher_efficiency": "UNSUPPORTED_NOT_RUN",
    }
    write_once(ART / "analysis/FINAL_STATISTICS.json", result)
    write_once(ART / "analysis/INTEGRITY_AUDITS.json", audit)
    write_once(ART / "analysis/COMPUTE_FAIRNESS.json", result["compute"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = REPORT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for family, group in frame.groupby("task_family"):
        axes[0].scatter(group.small, group.reference, s=12, alpha=0.6, label=str(family))
    axes[0].axhline(0, color="gray", linewidth=0.7)
    axes[0].axvline(0, color="gray", linewidth=0.7)
    axes[0].set(
        xlabel="Held-out utility: eta = 0.01",
        ylabel="Held-out utility: eta = 0.02",
        title="All 384 measured candidates",
    )
    axes[0].set_xscale("symlog", linthresh=0.001)
    axes[0].set_yscale("symlog", linthresh=0.001)
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].hist(frame.reference, bins=40, color="steelblue")
    axes[1].axvline(-0.001, color="darkred", linestyle="--", label="Material thresholds")
    axes[1].axvline(0.001, color="darkgreen", linestyle="--")
    axes[1].set(
        xlabel="Primary held-out utility (nats per answer token)",
        ylabel="Candidates",
        title="Primary utility distribution",
    )
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "direct_utility_reliability.png", dpi=180)
    plt.close(fig)
    failed = [name for name, passed in utility["checks"].items() if not passed]
    oracle = (
        "UNSUPPORTED: prohibited after CP02 failed."
        if failure_gate == "V33-CP02"
        else "See the measured oracle qualification artifact; no confirmatory inference follows."
    )
    ledger: list[dict[str, Any]] = [
        {
            "claim": "Pinned backend and option-likelihood evaluator requalified.",
            "evidence_class": "MEASURED",
            "status": "SUPPORTED_ON_BOUNDED_ENGINEERING_FIXTURES",
        },
        {
            "claim": "Direct held-out utility met every predeclared validity criterion.",
            "evidence_class": "DERIVED",
            "status": "SUPPORTED" if utility["decision"] == "PASS" else "NOT_SUPPORTED",
            "failed_checks": failed,
        },
        {
            "claim": "Oracle direct utility improves downstream development training.",
            "evidence_class": "UNSUPPORTED" if failure_gate == "V33-CP02" else "MEASURED",
            "status": oracle,
        },
        {
            "claim": "M20 improves frozen new M3 with retention and integrity guardrails.",
            "evidence_class": "UNSUPPORTED",
            "status": "NOT_RUN_NOT_CLAIMED",
        },
        {
            "claim": "M21 saves teacher budget at matched quality.",
            "evidence_class": "UNSUPPORTED",
            "status": "STUDY_B_NOT_RUN_NOT_CLAIMED",
        },
    ]
    write_once(REPORT / "CLAIM_LEDGER.json", {**identity(), "claims": ledger})
    atomic_write_text(
        REPORT / "CLAIM_LEDGER.md",
        "# VLM-Forge 3.3 claim ledger\n\nTerminal state: COMPLETE_ITERATE_NEW_PROTOCOL.\n\n"
        + "\n\n".join(
            f"- {item['claim']} **{item['status']}** ({item['evidence_class']})." for item in ledger
        )
        + "\n\nNo SOTA, production, deployment, Apple, latency, multi-GPU "
        "or general safety claim.\n",
    )
    report = f"""# VLM-Forge 3.3 technical report

V3.3 concludes COMPLETE_ITERATE_NEW_PROTOCOL at {failure_gate}. The supported
result concerns directly measured held-out counterfactual utility under this
fixed bridge state, candidate distribution, neighborhood mapping and perturbation.
It does not establish long-horizon efficacy of M20 or teacher efficiency of M21.

Protocol: `{identity()["protocol_id"]}`. V3.1 and V3.2 remain closed and immutable.
V3.3 has its own branch, protocol files, data roles, raw/canonical namespace and
local release. No V3.3 protected rows were generated or accessed.

## Direct-utility result

All {utility["labels"]} planned candidates were measured at both predeclared
adapter L2 update magnitudes, 0.01 and 0.02. The primary target is the mean
held-out answer-CE decrease at 0.02, not same-example post-update improvement.
Cross-scale Spearman is {utility["spearman_between_scales"]:.6f}; sign agreement
is {utility["sign_agreement_between_scales"]:.6f}. There are
{utility["material_positive"]} materially positive and {utility["material_harmful"]}
materially harmful cases under the 0.001-nat threshold.

The predeclared requirements were >=300 valid labels, >=75 positive and >=75
harmful cases, Spearman >=0.50, sign agreement >=0.65, finite evidence, zero
leakage/protected access and exact mapping/raw replay. Failed utility checks:
{", ".join(failed) if failed else "none"}. The hard-gate decision is preserved;
thresholds, etas and labels were not changed in response to the outcome.

`artifacts/v3.3/analysis/FINAL_STATISTICS.json` retains per-task reliability,
baseline predictor correlations, scale magnitudes/update norms and descriptive
resampling. The resampling interval is not confirmatory: neighborhoods overlap.

## Neighborhood and numerical interpretation

Nine thousand new synthetic rows have unique semantic and image identities.
The 384 eight-example mappings were fixed before CUDA utility measurement and
independently replayed. Strict near-image exclusions prevented same-task neighbors
for many candidates. Before labels, a deterministic cross-family fallback was
declared without weakening exclusions. There are 947 distinct held-out neighbors,
with maximum reuse 11; 232 candidates have no same-task neighbor. The target is
therefore stratified held-out transfer utility, not guaranteed within-task utility.

The new bridge contains 64 SFT updates from the 4000-row bridge pool. Student
base arithmetic is BF16, adapters FP32, teacher NF4. Both perturbations start
from the exact same cloned adapter. Candidate seeds, raw aligned logits, losses,
features, actual update norms and restoration identities are preserved. The
low-precision execution and one-base-state scope limit generalization.

## Oracle, learned gate and downstream boundary

{oracle}

The causal oracle gate precedes learned prediction. Neither good proxy ranking
nor apparently learnable labels can authorize a downstream bypass. Unrun learned
gate, retention, horizon, confirmatory, robustness and protected studies are
UNSUPPORTED/scientifically inapplicable, not measured zeros. No historical M3
protected outcome is substituted for a new V3.3 comparator.

## Compute, engineering and recovery

Recorded wrapper wall-clock GPU reservation, including bridge/load/host overhead and separate
qualification/recovery diagnostics, is
{result["compute"]["total_wrapper_wall_gpu_hours"]:.4f} hours. The compute ledger
reports individual phase durations and telemetry, including failed engineering
attempts. These are mining costs, not a measured quality/compute frontier between
M3 and M20. Teacher-efficiency Study B was not run.

CP01 requalified pinned model manifests, LoRA/QLoRA, multimodal current-policy
generation, full-distribution KD alignment, reload and the parser-independent
conditional-option-likelihood evaluator. Its initial QLoRA inference-target
exception was retained and repaired before science. The data-mapping feasibility
failure was also retained before mapping freeze. The exact generation source is
archived. Final software results are recorded in SOFTWARE_QUALITY.json.

Utility records are append-only, fsynced and hash-chained. Completed-chunk recovery
and CPU-thread equivalence diagnostics have separate raw namespaces. Project
checkpoints are immutable, atomically written attempts distinct from training
recovery states. Final integrity replay verifies historical evidence, frozen
source, mappings, canonical data and raw labels/logits.

## Claim and release boundary

The claim ledger and model/data/experiment cards state evidence classes and
limitations. This is a local-only release with source, reports and hashes;
weights, restricted/protected raw data, caches and heavy checkpoints are excluded.
No remote push/publication, deployment, SOTA, Apple, multi-GPU or general safety
claim is made. Negative science is the recorded result, not an incomplete attempt
to make direct-utility gating win.
"""
    atomic_write_text(REPORT / "VLM_FORGE_TECHNICAL_REPORT.md", report)
    from vlmforge.v33.seal import prepare_analysis_outputs

    prepare_analysis_outputs()
    print(
        json.dumps(
            {
                "terminal_state": result["terminal_state"],
                "failed_gate": failure_gate,
                "failed_utility_checks": failed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
