from __future__ import annotations

import json
from typing import Any

from vlmforge.io import atomic_write_text, sha256_file
from vlmforge.v33.control import (
    ART,
    REPORT,
    ROOT,
    checkpoint,
    heavy,
    identity,
    now,
    read,
    write_once,
)


def prepare_analysis_outputs() -> None:
    statistics = read(ART / "analysis/FINAL_STATISTICS.json")
    failure = statistics["failed_scientific_gate"]
    downstream: dict[str, Any] = {}
    for name, path in [
        ("oracle", ART / "oracle/QUALIFICATION.json"),
        ("gate", ART / "gate/QUALIFICATION.json"),
    ]:
        downstream[name] = (
            read(path)
            if path.exists()
            else {
                "evidence_class": "UNSUPPORTED",
                "status": "SCIENTIFICALLY_INAPPLICABLE",
                "reason": f"Downstream expansion prohibited by {failure}; no experiment run.",
            }
        )
        write_once(
            ART / f"analysis/{name.upper()}_ANALYSIS.json", {**identity(), **downstream[name]}
        )
    for name in ["RETENTION", "ROBUSTNESS", "QUALITY_COMPUTE_FRONTIER"]:
        write_once(
            ART / f"analysis/{name}.json",
            {
                **identity(),
                "evidence_class": "UNSUPPORTED",
                "status": "SCIENTIFICALLY_INAPPLICABLE",
                "reason": f"{failure} failed before full M20.",
                "measured_zero": False,
                "historical_comparator_substitution": False,
                "integrity_evidence": "INTEGRITY_AUDITS.json",
                "mining_compute_evidence": "COMPUTE_FAIRNESS.json",
            },
        )
    failures: list[dict[str, Any]] = []
    for path in sorted(heavy().glob("qualification/attempt_*/FAILURE.json")):
        failures.append({"kind": "ENGINEERING", "record": str(path), "sha256": sha256_file(path)})
    for path in sorted(heavy().glob("phases/*/END.json")):
        record = read(path)
        if record["status"] != "COMPLETE":
            failures.append(
                {"kind": "OPERATIONAL", "record": str(path), "sha256": sha256_file(path)}
            )
    failures.append(
        {
            "kind": "PREMEASUREMENT_DATA_MAPPING_FEASIBILITY",
            "record": "artifacts/v3.3/data/BUILD_FAILURE_attempt_01.json",
            "thresholds_or_utility_labels_changed": False,
        }
    )
    failures.append(
        {
            "kind": "SCIENTIFIC_NEGATIVE",
            "checkpoint": failure,
            "retained": True,
            "downstream_expansion_prohibited": True,
        }
    )
    write_once(
        ART / "analysis/FAILURE_TRANSITIONS.json",
        {
            **identity(),
            "evidence_class": "DERIVED",
            "transitions": failures,
            "terminal_state": statistics["terminal_state"],
        },
    )


def main() -> None:
    statistics = read(ART / "analysis/FINAL_STATISTICS.json")
    quality = read(ART / "analysis/SOFTWARE_QUALITY_FINAL.json")
    integrity = read(ART / "analysis/INTEGRITY_AUDITS.json")
    release = read(ART / "release/LOCAL_RELEASE.json")
    if (
        not quality["all_required_checks_pass"]
        or integrity["status"] != "PASS"
        or release["checksum_replay"] != "PASS"
    ):
        raise RuntimeError("Terminal sealing requires all mandatory release checks")
    failure = statistics["failed_scientific_gate"]
    outcomes = {"V33-CP00": "PASS", "V33-CP01": "PASS"}
    failed_number = int(failure[-2:])
    for number in range(2, 9):
        outcomes[f"V33-CP{number:02d}"] = (
            "PASS"
            if number < failed_number
            else "SCIENTIFICALLY_VALID_NEGATIVE_NOT_PASSED"
            if number == failed_number
            else "SCIENTIFICALLY_INAPPLICABLE"
        )
    outcomes["V33-CP09"] = "ANALYSIS_RELEASE_DONE"
    terminal = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "terminal_state": statistics["terminal_state"],
        "checkpoint_outcomes": outcomes,
        "failed_scientific_gate": failure,
        "protected_v33_generated_or_accessed": False,
        "local_release": release,
        "remote_publication": False,
        "historical_studies_modified": False,
        "archival_git_note": "Local commit/tag are applied after this immutable control seal.",
    }
    write_once(ART / "TERMINAL_STATE.json", terminal)
    report_names = [
        "VLM_FORGE_TECHNICAL_REPORT.md",
        "CLAIM_LEDGER.md",
        "CLAIM_LEDGER.json",
        "MODEL_CARD.md",
        "DATA_CARD.md",
        "EXPERIMENT_CARD.md",
        "REPRODUCIBILITY.md",
        "LIMITATIONS.md",
        "RESUME_EVIDENCE.md",
        "INTERVIEW_GUIDE.md",
    ]
    paths = [REPORT / name for name in report_names]
    paths += sorted((ART / "analysis").glob("*.json"))
    paths += [ART / "TERMINAL_STATE.json", ART / "release/LOCAL_RELEASE.json", ROOT / "README.md"]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint(
        "V33-CP09_ANALYSIS_RELEASE_DONE",
        "PASS",
        f"Terminal negative analysis and local audited release complete after {failure}. "
        "Unrun downstream experiments remain unsupported; protected data untouched.",
        paths,
        {"terminal_state": statistics["terminal_state"], "checkpoint_outcomes": outcomes},
    )
    atomic_write_text(
        REPORT / "CHECKPOINT_STATUS.md",
        "# VLM-Forge 3.3 terminal checkpoint status\n\n"
        + f"Terminal state: **{statistics['terminal_state']}**.\n\n"
        + "\n".join(f"- {name}: {status}" for name, status in outcomes.items())
        + "\n\nNo V3.3 protected data was generated or accessed. Local release only.\n",
    )
    print(json.dumps(terminal, indent=2))


if __name__ == "__main__":
    main()
