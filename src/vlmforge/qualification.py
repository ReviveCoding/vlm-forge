from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root


def audit() -> dict[str, Any]:
    root = repo_root()
    checkpoint_errors: list[str] = []
    checkpoint_dirs = sorted((root / "artifacts/checkpoints").glob("CP*_attempt_*"))
    for directory in checkpoint_dirs:
        manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest.items():
            path = directory / relative
            if not path.exists() or sha256_file(path) != expected:
                checkpoint_errors.append(str(path))

    freeze = json.loads(
        (root / "artifacts/frozen/FREEZE_MANIFEST.json").read_text(encoding="utf-8")
    )
    freeze_errors = [
        relative
        for relative, expected in freeze["artifact_hashes"].items()
        if not (root / relative).exists() or sha256_file(root / relative) != expected
    ]

    protocol_id = freeze["protocol_id"]
    protected_root = heavy_root() / "protected" / protocol_id
    raw_errors: list[str] = []
    raw_files: list[Path] = []
    for method in ["M3", "M7"]:
        for seed in [1729, 2718, 3141]:
            directory = protected_root / f"{method}-{seed}"
            raw = directory / "raw_predictions.jsonl"
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            raw_files.append(raw)
            if sha256_file(raw) != result["raw_predictions_sha256"]:
                raw_errors.append(str(raw))
        directory = protected_root / f"robustness-{method}-1729"
        raw = directory / "raw_predictions.jsonl"
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        raw_files.append(raw)
        if sha256_file(raw) != result["raw_predictions_sha256"]:
            raw_errors.append(str(raw))

    recovery_errors: list[str] = []
    recovery_paths = sorted((heavy_root() / "runs").glob("*/CHECKPOINT_MANIFEST.json"))
    for path in recovery_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        final = record.get("final_checkpoint")
        final_missing = int(record.get("planned_steps", 0)) > 0 and (
            not final or not Path(final).exists()
        )
        if record.get("state") != "COMPLETE" or final_missing:
            recovery_errors.append(str(path))

    license_ledger = yaml.safe_load(
        (root / "data/manifests/LICENSE_LEDGER.yaml").read_text(encoding="utf-8")
    )
    unknown = [record for record in license_ledger["records"] if record["state"] == "UNKNOWN"]
    unknown_fail_closed = all(
        record["training"] is False
        and record["evaluation"] is False
        and record["redistribution"] is False
        and "excluded" in record["notes"].lower()
        for record in unknown
    )
    exposure = yaml.safe_load(
        (root / "data/manifests/BASE_MODEL_EXPOSURE_LEDGER.yaml").read_text(encoding="utf-8")
    )
    valid_classes = set(exposure["classes"])
    invalid_clean_labels = [
        record["dataset_id"]
        for record in exposure["records"]
        if record["class"] not in valid_classes
    ]
    claim_text = (root / "reports/final/CLAIM_LEDGER.json").read_text(encoding="utf-8").lower()
    for wording in ["are clean unseen", "is clean unseen"]:
        if wording in claim_text:
            invalid_clean_labels.append(f"claim:{wording}")
    result = {
        "evidence_class": "MEASURED",
        "checkpoint_directories": len(checkpoint_dirs),
        "checkpoint_hash_errors": checkpoint_errors,
        "freeze_files": len(freeze["artifact_hashes"]),
        "freeze_hash_errors": freeze_errors,
        "protected_raw_files": len(raw_files),
        "protected_raw_hash_errors": raw_errors,
        "training_recovery_manifests": len(recovery_paths),
        "training_recovery_errors": recovery_errors,
        "unknown_license_assets": [record["asset"] for record in unknown],
        "unknown_licenses_fail_closed": unknown_fail_closed,
        "invalid_clean_exposure_labels": invalid_clean_labels,
        "artifact_hash_audit_pass": not checkpoint_errors and not freeze_errors and not raw_errors,
        "replay_audit_pass": not recovery_errors,
        "license_audit_pass": unknown_fail_closed,
        "exposure_audit_pass": not invalid_clean_labels,
    }
    output = root / "artifacts/qualification/integrity_audits.json"
    atomic_write_json(output, result)
    return result


def main() -> int:
    print(json.dumps(audit(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
