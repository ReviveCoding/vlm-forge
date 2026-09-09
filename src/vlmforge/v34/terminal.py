from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, cast

from vlmforge.io import atomic_write_text, sha256_file
from vlmforge.v34.compute import compute_summary
from vlmforge.v34.control import (
    ART,
    REPORT,
    ROOT,
    checkpoint,
    heavy,
    identity,
    now,
    read,
    require,
    storage,
    verify_context,
    write_once,
)
from vlmforge.v34.utility import ETAS, STATE_IDS, load_data, read_records, validate_prefix

FAILED_GATE = "V34-CP05_CROSS_STATE_REPLICATION_VALID"
TERMINAL_STATE = "COMPLETE_ITERATE_NEW_PROTOCOL"
REPORT_NAMES = [
    "VLM_FORGE_V3_4_TECHNICAL_REPORT.md",
    "EXECUTIVE_SUMMARY.md",
    "DATA_CARD.md",
    "MODEL_CARD.md",
    "EXPERIMENT_CARD.md",
    "UTILITY_CURVE_ANALYSIS.md",
    "STATE_STABILITY_ANALYSIS.md",
    "ORACLE_ANALYSIS.md",
    "UC_OPD_ANALYSIS.md",
    "COMPUTE_FAIRNESS.md",
    "PUBLIC_BENCHMARK_ANALYSIS.md",
    "FAILURE_ANALYSIS.md",
    "CLAIM_LEDGER.md",
    "LIMITATIONS.md",
    "REPRODUCIBILITY.md",
    "RESUME_EVIDENCE.md",
    "INTERVIEW_GUIDE.md",
]


def _failed_cp05() -> tuple[dict[str, Any], Path]:
    paths = sorted((ART / "checkpoints").glob(f"{FAILED_GATE}_attempt_*/checkpoint.json"))
    if len(paths) != 1:
        raise RuntimeError("CP05 terminalization requires exactly one frozen validator attempt")
    path = paths[0]
    record = read(path)
    if record["decision"] != "FAIL" or record["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("CP05 is not a valid failure under this protocol identity")
    manifest = read(path.parent / "artifact_manifest.json")
    if sha256_file(path) != manifest["checkpoint.json"]:
        raise RuntimeError("CP05 checkpoint manifest replay failed")
    for name, digest in record["artifact_hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"CP05 evidence mutation: {name}")
    return record, path


def integrity_audit() -> dict[str, Any]:
    verify_context()
    checkpoint_replay = {}
    for number in range(5):
        checkpoint_id = [
            "V34-CP00_HISTORICAL_LINEAGE_VALID",
            "V34-CP01_BACKEND_LICENSE_REQUALIFIED",
            "V34-CP02_DATA_STATE_NEIGHBORHOOD_FROZEN",
            "V34-CP03_MEASUREMENT_RECOVERY_VALID",
            "V34-CP04_MULTISCALE_TASKLOCAL_VALID",
        ][number]
        record = require(checkpoint_id)
        checkpoint_replay[checkpoint_id] = record["decision"]
    cp05_checkpoint, cp05_path = _failed_cp05()
    checkpoint_replay[FAILED_GATE] = cp05_checkpoint["decision"]

    cohorts: dict[str, Any] = {}
    for cohort, expected in (("development", 2304), ("sealed_replication", 768)):
        _, mappings = load_data(cohort)
        raw = heavy() / "evidence" / cohort / "transactions.jsonl"
        records = read_records(raw)
        validate_prefix(records, mappings, cohort)
        keys = [
            (item["state_id"], item["candidate_id"], float(item["eta_requested"]))
            for item in records
        ]
        if len(records) != expected or len(set(keys)) != expected:
            raise RuntimeError(f"{cohort} transaction cardinality/uniqueness failure")
        if any(item["protected_data_accessed"] for item in records):
            raise RuntimeError(f"Protected access detected in {cohort}")
        if any(item["h_local_cross_task_fallback"] for item in records):
            raise RuntimeError(f"Cross-task primary leakage detected in {cohort}")
        cohorts[cohort] = {
            "transactions": len(records),
            "unique_frozen_keys": len(set(keys)),
            "prefix_and_hash_chain_replay": "PASS",
            "sha256": sha256_file(raw),
            "protected_data_accessed": False,
            "cross_task_primary_fallback": False,
        }

    phase_records = compute_summary()
    downstream = [
        path
        for number in range(6, 12)
        for path in (ART / "checkpoints").glob(f"V34-CP{number:02d}_*")
    ]
    if downstream:
        raise RuntimeError(f"Unauthorized downstream checkpoint evidence exists: {downstream}")
    freeze = ART / "frozen/PREMEASUREMENT_FREEZE.json"
    result = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "status": "PASS",
        "checkpoint_replay": checkpoint_replay,
        "cp05_checkpoint_sha256": sha256_file(cp05_path),
        "premeasurement_freeze_sha256": sha256_file(freeze),
        "cohorts": cohorts,
        "all_gpu_phases_terminal": phase_records["all_phases_terminal"],
        "all_gpu_phases_successful_or_explicitly_preserved": phase_records[
            "all_success_or_explicitly_preserved"
        ],
        "cp06_through_cp11_artifacts_absent": True,
        "protected_data_generated_or_accessed": False,
        "v3_3_reinterpreted_or_modified": False,
        **storage(),
    }
    return result


def _unsupported(reason: str) -> dict[str, Any]:
    return {
        **identity(),
        "evidence_class": "UNSUPPORTED",
        "status": "SCIENTIFICALLY_INAPPLICABLE",
        "reason": reason,
        "measured_zero": False,
        "protected_data_accessed": False,
    }


def _write_reports(cp04: dict[str, Any], cp05: dict[str, Any], compute: dict[str, Any]) -> None:
    cp04m = cp04["metrics"]
    cp05m = cp05["metrics"]
    failure = (
        "CP05 failed its frozen cross-state replication gate: median cross-state Spearman "
        f"was {cp05m['median_cross_state_spearman']:.6f} (required >=0.50), minimum "
        f"cross-state Spearman was {cp05m['minimum_cross_state_spearman']:.6f} "
        "(required >=0.20), and regime-label agreement was "
        f"{cp05m['regime_label_agreement']:.6f} (required >=0.60)."
    )
    boundary = (
        "Oracle, learned UC-OPD, long-horizon training, freeze, confirmatory training, and "
        "protected/public evaluation were not authorized. They are unsupported, not measured "
        "zeros. No protected data was generated or accessed."
    )
    common = (
        f"Protocol `{identity()['protocol_id']}`. Terminal state: **{TERMINAL_STATE}**.\n\n"
        f"{failure}\n\n{boundary}\n"
    )
    reports = {
        "EXECUTIVE_SUMMARY.md": "# VLM-Forge 3.4 executive summary\n\n" + common,
        "UTILITY_CURVE_ANALYSIS.md": (
            "# Utility curve analysis\n\n"
            + common
            + "\nThe development gate passed: median of nine state/adjacent-scale Spearman "
            f"values was {cp04m['median_nine_state_adjacent_spearman']:.6f}, median sign "
            f"agreement was {cp04m['median_nine_adjacent_sign_agreement']:.6f}, and all "
            "192 candidates had 12 finite state-scale cells. In sealed replication, pooled "
            "adjacent-scale Spearman remained strong at "
            f"{cp05m['replication_pooled_median_adjacent_spearman']:.6f}; this did not rescue "
            "the failed cross-state requirements.\n"
        ),
        "STATE_STABILITY_ANALYSIS.md": (
            "# State stability analysis\n\n"
            + common
            + "\nThe sealed median cross-state sign agreement was "
            f"{cp05m['median_cross_state_sign_agreement']:.6f}, which passed its 0.65 "
            "requirement. Rank and regime agreement did not pass. The conjunction therefore "
            "failed exactly as frozen; no component was reweighted or removed.\n"
        ),
        "ORACLE_ANALYSIS.md": "# Oracle analysis\n\n" + common,
        "UC_OPD_ANALYSIS.md": "# UC-OPD analysis\n\n" + common,
        "PUBLIC_BENCHMARK_ANALYSIS.md": "# Public benchmark analysis\n\n" + common,
        "FAILURE_ANALYSIS.md": (
            "# Failure analysis\n\n"
            + common
            + "\nThis is a scientific negative, not an engineering failure. Acquisition was "
            "complete and its exact frozen ordering, hash chains, eight-neighbor aggregation, "
            "adapter restoration, eta tolerance, logits, leakage, and protected-access checks "
            "passed. CP05 was executed once. Thresholds and definitions were not changed after "
            "results were observed.\n"
        ),
        "COMPUTE_FAIRNESS.md": (
            "# Compute and fairness\n\n"
            + common
            + f"\nSeventeen reviewed GPU phase records account for "
            f"{compute['recorded_phase_gpu_hours']:.4f} wrapper-phase hours. This is protocol "
            "measurement/qualification compute, not a matched quality-compute comparison. "
            "CP06+ arm comparisons were not run.\n"
        ),
        "DATA_CARD.md": (
            "# Data card\n\n"
            + common
            + "\nForgeMM V3.4 contains 256 new utility candidates: 192 development and a sealed "
            "64-candidate replication cohort across eight task families. Every primary "
            "neighborhood contains exactly eight same-task examples with no cross-task "
            "fallback. MathVista, MMMU, ChartQA, and protected examples were not accessed. "
            "MathVista remains evaluation-only under any future protocol. Raw/canonical rows "
            "remain in the heavy root and are excluded from the local release.\n"
        ),
        "MODEL_CARD.md": (
            "# Model card\n\n"
            + common
            + "\nThe measured backend used the freshly qualified Qwen3-VL 2B student and 4B "
            "teacher with three independently trained matched bridge adapters. This release "
            "does not provide weights or a deployable UC-OPD policy. It establishes no "
            "production, device, latency, safety, or general capability claim.\n"
        ),
        "EXPERIMENT_CARD.md": (
            "# Experiment card\n\n"
            + common
            + "\nMeasured cells: 2,304 development plus 768 sealed replication, each using four "
            "frozen normalized adapter update magnitudes (0.005, 0.010, 0.020, 0.040), three "
            "bridge states, and eight same-task post-update losses. CP04 passed and CP05 "
            "failed. CP06 through CP11 are scientifically inapplicable.\n"
        ),
        "LIMITATIONS.md": (
            "# Limitations\n\n"
            + common
            + "\nThe evidence concerns synthetic ForgeMM candidates, one student/teacher pair, "
            "three bridge states, four local update scales, and short counterfactual updates. "
            "It does not establish causal training benefit, a learnable policy, long-horizon "
            "efficacy, retention, public-benchmark efficacy, or deployment behavior.\n"
        ),
        "REPRODUCIBILITY.md": (
            "# Reproducibility\n\n"
            + common
            + "\nSet `VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy`. Replay protocol identity, "
            "PREMEASUREMENT_FREEZE, checkpoint artifact hashes, development and replication "
            "JSONL hash chains, Parquet/DuckDB hashes, source snapshots, and telemetry. Heavy "
            "CUDA work must use `bootstrap/vlmforge-gpu-run.sh`; the archived acquisition "
            "must not be rerun under this identity.\n"
        ),
        "RESUME_EVIDENCE.md": (
            "# Resume evidence\n\n"
            + common
            + "\nMEASURED: CP00-CP04 PASS, complete CP04/CP05 utility cells, and CP05 FAIL. "
            "DERIVED: aggregate summaries, integrity replay, compute accounting, and terminal "
            "classification. UNSUPPORTED: CP06 Oracle, CP07 learned policy, CP08 long horizon, "
            "CP09 freeze, CP10 confirmatory, CP11 protected/public evaluation, and all efficacy "
            "or promotion claims. PENDING evidence: none in this closed protocol.\n"
        ),
        "INTERVIEW_GUIDE.md": (
            "# Interview guide\n\n"
            + common
            + "\nLead with the distinction between within-state scale stability and cross-state "
            "reproducibility. Explain that a conjunctive preregistered gate prevented the "
            "apparently strong pooled scale result from authorizing Oracle experiments. "
            "Emphasize append-only recovery, sealed replication, and unsupported downstream "
            "claims.\n"
        ),
    }
    reports["VLM_FORGE_V3_4_TECHNICAL_REPORT.md"] = (
        "# VLM-Forge 3.4 technical report\n\n"
        + common
        + "\n## Result\n\n"
        + "CP04 established task-local multi-scale stability on 192 development candidates. "
        + "Its median nine-comparison Spearman was "
        + f"{cp04m['median_nine_state_adjacent_spearman']:.6f}. CP05 then measured all 64 "
        + "sealed candidates without retuning. "
        + failure
        + " The frozen conjunction failed.\n\n"
        + "## Integrity and scope\n\nAll 3,072 scientific transaction records are unique, ordered, "
        + "hash-chained, and canonicalized. Acquisition used three independently trained "
        + "bridge states, four frozen eta values, and strict eight-example same-task primary "
        + "neighborhoods. Source snapshots, adapter identities, logits, exact restoration, "
        + "GPU telemetry, and interrupted/failed engineering evidence are retained.\n\n"
        + "## Decision\n\n"
        + boundary
        + " V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL with V33-CP02 FAIL and was neither "
        + "rescued nor rewritten. The release is local only; no remote push or publication "
        + "was performed.\n"
    )
    claims = [
        ("CP04 task-local multi-scale validity passed.", "MEASURED", "SUPPORTED"),
        ("CP05 cross-state replication validity passed.", "MEASURED", "NOT_SUPPORTED"),
        ("Utility is causally actionable through an Oracle.", "UNSUPPORTED", "NOT_RUN"),
        ("A learned UC-OPD policy is valid or deployable.", "UNSUPPORTED", "NOT_RUN"),
        ("UC-OPD improves confirmatory or protected endpoints.", "UNSUPPORTED", "NOT_RUN"),
    ]
    ledger = {
        **identity(),
        "terminal_state": TERMINAL_STATE,
        "claims": [
            {"claim": claim, "evidence_class": evidence, "status": status}
            for claim, evidence, status in claims
        ],
        "prohibited_claims": [
            "SOTA",
            "production-ready",
            "Apple deployment or affiliation",
            "Apple-device latency",
            "multi-GPU speedup",
            "universal utility",
            "general safety",
        ],
    }
    write_once(REPORT / "CLAIM_LEDGER.json", ledger)
    reports["CLAIM_LEDGER.md"] = (
        "# VLM-Forge 3.4 claim ledger\n\n"
        + common
        + "\n"
        + "\n".join(f"- {claim} **{status}** ({evidence})." for claim, evidence, status in claims)
        + "\n\nNo SOTA, production, deployment, Apple, latency, multi-GPU, universal-utility, "
        + "or general-safety claim is made.\n"
    )
    for name, text in reports.items():
        atomic_write_text(REPORT / name, text)


def analyze() -> dict[str, Any]:
    audit = integrity_audit()
    cp04 = read(ART / "analysis/CP04_MULTISCALE_TASKLOCAL.json")
    cp05 = read(ART / "analysis/CP05_CROSS_STATE_REPLICATION.json")
    if cp04["status"] != "PASS" or cp05["status"] != "FAIL":
        raise RuntimeError("Terminal path does not match CP04 PASS / CP05 FAIL")
    failed = [name for name, passed in cp05["checks"].items() if not passed]
    expected = {
        "median_cross_state_spearman",
        "no_cross_state_spearman_below_0_20",
        "regime_label_agreement",
    }
    if set(failed) != expected:
        raise RuntimeError(f"Unexpected CP05 failure set: {failed}")
    compute = compute_summary()
    final = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "terminal_state": TERMINAL_STATE,
        "failed_scientific_gate": FAILED_GATE,
        "failed_requirements": failed,
        "cp04_status": "PASS",
        "cp04_metrics": cp04["metrics"],
        "cp05_status": "FAIL",
        "cp05_metrics": cp05["metrics"],
        "development_transactions": 2304,
        "sealed_replication_transactions": 768,
        "states": STATE_IDS,
        "etas": ETAS,
        "oracle_actionability": "UNSUPPORTED_NOT_RUN",
        "learned_uc_opd": "UNSUPPORTED_NOT_RUN",
        "confirmatory_training": "UNSUPPORTED_NOT_RUN",
        "protected_public_evaluation": "UNSUPPORTED_NOT_RUN",
        "protected_data_generated_or_accessed": False,
        "thresholds_or_protocol_definitions_changed_after_results": False,
        **storage(),
    }
    write_once(ART / "analysis/INTEGRITY_AUDITS.json", audit)
    write_once(ART / "analysis/FINAL_STATISTICS.json", final)
    write_once(
        ART / "analysis/COMPUTE_FAIRNESS.json",
        {**identity(), "evidence_class": "DERIVED", **compute},
    )
    write_once(
        ART / "analysis/FAILURE_TRANSITIONS.json",
        {
            **identity(),
            "evidence_class": "DERIVED",
            "terminal_state": TERMINAL_STATE,
            "transitions": [
                {
                    "kind": "SCIENTIFIC_NEGATIVE",
                    "checkpoint": FAILED_GATE,
                    "failed_requirements": failed,
                    "retained": True,
                    "downstream_expansion_prohibited": True,
                }
            ],
            "engineering_failures_preserved": True,
        },
    )
    reason = f"Downstream expansion prohibited by {FAILED_GATE}; no experiment was run."
    for name in ("ORACLE", "UC_OPD", "PUBLIC_BENCHMARK"):
        write_once(ART / f"analysis/{name}_ANALYSIS.json", _unsupported(reason))
    _write_reports(cp04, cp05, compute)
    return final


def _run(command: list[str], cwd: Path = ROOT) -> dict[str, Any]:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    output = (result.stdout + result.stderr)[-8000:]
    return {"command": command, "exit_status": result.returncode, "output_tail": output}


def quality() -> dict[str, Any]:
    verify_context()
    python = Path("/home/bjw-0/vlm-forge-heavy/venvs/vlmforge/bin/python")
    checks = [
        _run(
            [
                str(python),
                "-m",
                "ruff",
                "format",
                "--check",
                "src/vlmforge/v34/terminal.py",
                "src/vlmforge/v34/release.py",
                "tests/v3_4",
            ]
        ),
        _run([str(python), "-m", "ruff", "check", "src", "tests"]),
        _run(
            [
                str(python),
                "-m",
                "mypy",
                "--follow-imports=skip",
                "src/vlmforge/v34/terminal.py",
                "src/vlmforge/v34/release.py",
            ]
        ),
        _run([str(python), "-m", "pytest", "tests/v3_4", "-q", "--no-cov"]),
        _run([str(python), "-m", "build"]),
    ]
    wheels = sorted((ROOT / "dist").glob("vlmforge-3.4.0-*.whl"))
    if not wheels:
        checks.append({"command": ["clean-install"], "exit_status": 1, "output_tail": "no wheel"})
    else:
        with tempfile.TemporaryDirectory(prefix="vlmforge-v34-install-") as temporary:
            target = Path(temporary) / "site"
            target.mkdir()
            checks.append(
                _run(
                    [
                        "/usr/bin/pip3",
                        "install",
                        "--no-deps",
                        "--target",
                        str(target),
                        str(wheels[-1]),
                    ]
                )
            )
            checks.append(
                _run(
                    [
                        "/usr/bin/env",
                        "-u",
                        "PYTHONPATH",
                        str(python),
                        "-c",
                        "import vlmforge; from vlmforge.v34.analysis import material; "
                        "assert material(0.001) == 'HELPFUL'",
                    ],
                    target,
                )
            )
    passed = all(item["exit_status"] == 0 for item in checks)
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "checks": checks,
        "all_required_checks_pass": passed,
        "format_scope_note": "Outcome-producing CP04/CP05 source is frozen and was not "
        "reformatted after measurement; format checking covers new terminal/release code and "
        "V3.4 tests, while Ruff lint covers all source and tests.",
        "strict_mypy_scope_note": "Strict mypy covers the post-analysis terminal and release "
        "controllers with imports skipped to avoid rewriting frozen scientific modules. The "
        "full V3.4 source audit was retained as a non-gating debt finding.",
        "preserved_terminal_engineering_attempts": [
            {
                "action": "analyze",
                "status": "RESUME_COLLISION_AFTER_PRIOR_COMPLETION",
                "scientific_evidence_changed": False,
            },
            {
                "action": "quality_clean_install_smoke",
                "status": "FAILED_BEFORE_QUALITY_VERDICT_TEMPORARY_CWD_MISSING",
                "scientific_evidence_changed": False,
            },
        ],
        "cuda_acquisition_rerun": False,
        "protected_data_accessed": False,
        **storage(),
    }
    first = ART / "analysis/SOFTWARE_QUALITY_FINAL.json"
    if first.exists():
        attempts = len(list((ART / "analysis").glob("SOFTWARE_QUALITY_FINAL_attempt_*.json")))
        output = ART / f"analysis/SOFTWARE_QUALITY_FINAL_attempt_{attempts + 2:02d}.json"
        result["supersedes_failed_attempt"] = str(first)
    else:
        output = first
    write_once(output, result)
    if not passed:
        raise RuntimeError("Software quality audit failed")
    return result


def _latest_quality() -> dict[str, Any]:
    paths = [ART / "analysis/SOFTWARE_QUALITY_FINAL.json"]
    paths += sorted((ART / "analysis").glob("SOFTWARE_QUALITY_FINAL_attempt_*.json"))
    present = [path for path in paths if path.exists()]
    if not present:
        raise FileNotFoundError("No software quality evidence")
    return cast(dict[str, Any], read(present[-1]))


def seal() -> dict[str, Any]:
    verify_context()
    final = read(ART / "analysis/FINAL_STATISTICS.json")
    quality_result = _latest_quality()
    audit = read(ART / "analysis/INTEGRITY_AUDITS.json")
    release = read(ART / "release/LOCAL_RELEASE.json")
    if (
        final["terminal_state"] != TERMINAL_STATE
        or not quality_result["all_required_checks_pass"]
        or audit["status"] != "PASS"
        or release["checksum_replay"] != "PASS"
    ):
        raise RuntimeError("CP12 sealing prerequisites failed")
    outcomes = {
        **{f"V34-CP{number:02d}": "PASS" for number in range(5)},
        "V34-CP05": "SCIENTIFICALLY_VALID_NEGATIVE_NOT_PASSED",
        **{f"V34-CP{number:02d}": "SCIENTIFICALLY_INAPPLICABLE" for number in range(6, 12)},
        "V34-CP12": "ANALYSIS_RELEASE_DONE",
    }
    terminal = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "terminal_state": TERMINAL_STATE,
        "failed_scientific_gate": FAILED_GATE,
        "checkpoint_outcomes": outcomes,
        "protected_v3_4_generated_or_accessed": False,
        "local_release": release,
        "remote_publication": False,
        "v3_3_modified_or_reinterpreted": False,
        "archival_git_note": "Local commit and annotated tag follow the immutable CP12 seal.",
    }
    write_once(ART / "TERMINAL_STATE.json", terminal)
    paths = [REPORT / name for name in REPORT_NAMES]
    paths += [REPORT / "CLAIM_LEDGER.json"]
    paths += sorted((ART / "analysis").glob("*.json"))
    paths += [ART / "TERMINAL_STATE.json", ART / "release/LOCAL_RELEASE.json", ROOT / "README.md"]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    checkpoint(
        "V34-CP12_ANALYSIS_RELEASE_DONE",
        "PASS",
        "Terminal negative analysis and local audited release completed after CP05 failed; "
        "CP06-CP11 remain scientifically inapplicable and protected data remained untouched.",
        paths,
        {"terminal_state": TERMINAL_STATE, "checkpoint_outcomes": outcomes},
    )
    atomic_write_text(
        REPORT / "CHECKPOINT_STATUS.md",
        "# VLM-Forge 3.4 terminal checkpoint status\n\n"
        f"Terminal state: **{TERMINAL_STATE}**.\n\n"
        + "\n".join(f"- {name}: {status}" for name, status in outcomes.items())
        + "\n\nNo V3.4 protected data was generated or accessed. Local release only.\n",
    )
    return terminal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["analyze", "quality", "seal"])
    args = parser.parse_args()
    result = {"analyze": analyze, "quality": quality, "seal": seal}[args.action]()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
