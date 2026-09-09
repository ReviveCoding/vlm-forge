from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vlmforge.io import sha256_file
from vlmforge.v34.control import ART, ROOT, checkpoint, heavy, identity, now, read, write_once


def main() -> None:
    attempt = ART / "checkpoints/V34-CP01_BACKEND_LICENSE_REQUALIFIED_attempt_01"
    original = read(attempt / "checkpoint.json")
    telemetry_name = next(name for name in original["artifact_hashes"] if "gpu-telemetry" in name)
    telemetry = Path(telemetry_name)
    expected = str(original["artifact_hashes"][telemetry_name])
    actual = sha256_file(telemetry)
    if expected == actual:
        raise RuntimeError("Expected finalized telemetry to expose attempt-01 ordering defect")
    summary = ART / "qualification/BACKEND_LICENSE_REQUALIFIED.json"
    result: dict[str, Any] = json.loads(summary.read_text())
    if result["status"] != "PASS" or result["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("CP01 measured qualification is not reusable")
    raw_attempt = sorted((heavy() / "qualification").glob("gpu_attempt_*"))[-1]
    end = read(raw_attempt / "END.json")
    if end["status"] != "PASS" or end["exit_status"] != 0:
        raise RuntimeError("GPU attempt did not complete successfully")
    invalid = ART / "qualification/CP01_CHECKPOINT_ATTEMPT_01_INVALID.json"
    write_once(
        invalid,
        {
            **identity(),
            "evidence_class": "MEASURED",
            "timestamp": now(),
            "status": "INVALID_TRANSACTION_ORDERING",
            "invalid_checkpoint": str(attempt),
            "reason": "Checkpoint hashed telemetry before the GPU wrapper appended final samples.",
            "telemetry": str(telemetry),
            "expected_premature_sha256": expected,
            "finalized_sha256": actual,
            "scientific_measurements_changed": False,
            "gpu_rerun_performed": False,
            "invalid_evidence_retained": True,
        },
    )
    checkpoint(
        "V34-CP01_BACKEND_LICENSE_REQUALIFIED",
        "PASS",
        "CP01 independently passed. Attempt 01 is retained as transaction-order invalid "
        "because it hashed active telemetry; attempt 02 hashes the finalized wrapper output "
        "and unchanged measured qualification without a GPU rerun.",
        [
            summary,
            ROOT / "configs/v3.4/backend.yaml",
            ROOT / "data/manifests/v3.4/MODEL_BACKEND_LICENSE_LEDGER.yaml",
            telemetry,
            raw_attempt / "START.json",
            raw_attempt / "END.json",
            invalid,
        ],
        {"rescored_or_remeasured": False, "invalid_prior_attempt_retained": True},
    )


if __name__ == "__main__":
    main()
