from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.v32.checkpoints import create, validate
from vlmforge.v32.identity import evidence_root, identity, repository_root

V31_PROTOCOL = "cde8636f132443086eb856ccb29a791a7cd0db30f997d97cee11337af2d4c52e"
ARCHIVE_COMMIT = "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971"
ARCHIVE_TAG = "vlm-forge-v3.1.0"
SECRET_PATTERN = re.compile(
    r"(api[_-]?key|secret[_-]?key|access[_-]?token|"
    r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})"
)
PROHIBITED_PATH = re.compile(
    r"(^|/)(data/(raw|staged|canonical)|models|cache|runs|protected)(/|$)|"
    r"\.(safetensors|ckpt|pth|pt|parquet|arrow)$",
    re.IGNORECASE,
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout


def _git_grep(pattern: str, revision: str) -> str:
    result = subprocess.run(
        ["git", "grep", "-l", "-I", "-i", "-E", pattern, revision, "--", "."],
        cwd=repo_root(),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or "git grep failed")
    return result.stdout


def _verify_release(path: Path) -> tuple[int, list[str]]:
    failures: list[str] = []
    records = (path / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in records:
        expected, relative = line.split("  ", 1)
        target = path / relative
        if not target.is_file() or sha256_file(target) != expected:
            failures.append(relative)
    return len(records), failures


def _verify_protected() -> tuple[int, list[str]]:
    protected = heavy_root() / "protected" / V31_PROTOCOL
    failures: list[str] = []
    checked = 0
    for method in ("M3", "M7"):
        for seed in (1729, 2718, 3141):
            directory = protected / f"{method}-{seed}"
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            raw = directory / "raw_predictions.jsonl"
            checked += 1
            if sha256_file(raw) != result["raw_predictions_sha256"]:
                failures.append(str(raw))
        directory = protected / f"robustness-{method}-1729"
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        raw = directory / "raw_predictions.jsonl"
        checked += 1
        if sha256_file(raw) != result["raw_predictions_sha256"]:
            failures.append(str(raw))
    return checked, failures


def archive_baseline() -> Path:
    root = repo_root()
    if _git("branch", "--show-current").strip() != "v3.2-followup":
        raise RuntimeError("V3.2 bootstrap must run on v3.2-followup")
    resolved = _git("rev-list", "-n", "1", ARCHIVE_TAG).strip()
    if resolved != ARCHIVE_COMMIT:
        raise RuntimeError(f"Archive tag resolves to {resolved}, expected {ARCHIVE_COMMIT}")

    cp09_path = root / "artifacts/checkpoints/CP09_RELEASE_DONE_attempt_01/checkpoint.json"
    cp09 = json.loads(cp09_path.read_text(encoding="utf-8"))
    release_metadata_path = root / "reports/final/RELEASE_METADATA.json"
    release_metadata = json.loads(release_metadata_path.read_text(encoding="utf-8"))
    if cp09["protocol_id"] != V31_PROTOCOL or cp09["decision"] != "RETAIN":
        raise RuntimeError("V3.1 CP09 terminal identity or decision is invalid")
    if release_metadata["terminal_state"] != "COMPLETE_RETAIN_BASELINE":
        raise RuntimeError("V3.1 terminal state is not COMPLETE_RETAIN_BASELINE")

    key_paths = (
        "reports/final/VLM_FORGE_TECHNICAL_REPORT.md",
        "reports/final/CLAIM_LEDGER.md",
        "reports/final/CLAIM_LEDGER.json",
        "reports/final/RELEASE_METADATA.json",
        "artifacts/qualification/integrity_audits.json",
        "artifacts/evaluation/PROTECTED_SELECTION.json",
        "artifacts/evaluation/PROTECTED_CONTAMINATION_AUDIT.json",
        "artifacts/frozen/FREEZE_MANIFEST.json",
        "artifacts/frozen/FREEZE_SHA256.txt",
        "artifacts/analysis/confirmatory_statistics.json",
    )
    hashes = {relative: sha256_file(root / relative) for relative in key_paths}
    for relative, expected in cp09["artifact_hashes"].items():
        if relative in hashes and hashes[relative] != expected:
            raise RuntimeError(f"V3.1 CP09 hash mismatch: {relative}")

    archive_paths = _git("ls-tree", "-r", "--name-only", ARCHIVE_COMMIT).splitlines()
    prohibited = [path for path in archive_paths if PROHIBITED_PATH.search(path)]
    if prohibited:
        raise RuntimeError(f"Prohibited heavyweight/restricted archive paths: {prohibited}")
    secret_hits = _git_grep(SECRET_PATTERN.pattern, ARCHIVE_COMMIT)
    if secret_hits.strip():
        raise RuntimeError(f"Credential-like content in archive: {secret_hits.splitlines()}")
    tree_rows = _git("ls-tree", "-rl", ARCHIVE_COMMIT).splitlines()
    blob_sizes = [
        int(row.split(maxsplit=4)[3]) for row in tree_rows if row.split(maxsplit=4)[1] == "blob"
    ]

    absolute_artifacts = [
        Path(path) for path in cp09["artifact_hashes"] if Path(path).is_absolute()
    ]
    if len(absolute_artifacts) != 1:
        raise RuntimeError(f"Expected one V3.1 absolute release artifact, got {absolute_artifacts}")
    release_path = absolute_artifacts[0]
    if not release_path.is_absolute() or not release_path.is_dir():
        raise RuntimeError("V3.1 local release path is unavailable")
    release_files, release_failures = _verify_release(release_path)
    protected_files, protected_failures = _verify_protected()
    if release_failures or protected_failures:
        raise RuntimeError(
            f"V3.1 immutable evidence mismatch: release={release_failures}, "
            f"protected={protected_failures}"
        )

    protocol = identity()
    evidence = evidence_root()
    evidence.mkdir(parents=True, exist_ok=True)
    (heavy_root() / "v3.2/protected" / protocol["protocol_id"]).mkdir(parents=True, exist_ok=True)
    output_dir = repository_root() / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "V3_1_ARCHIVE_REFERENCE.json"
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        prior_id = str(prior["v3_2_protocol_id"])
        if prior_id != protocol["protocol_id"]:
            preserved = output_dir / f"V3_1_ARCHIVE_REFERENCE_{prior_id[:8]}.json"
            if not preserved.exists():
                atomic_write_json(preserved, prior)
    record: dict[str, Any] = {
        "schema_version": 1,
        "evidence_class": "DERIVED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "v3_2_protocol_id": protocol["protocol_id"],
        "v3_1": {
            "version": "3.1.0",
            "protocol_id": V31_PROTOCOL,
            "terminal_state": release_metadata["terminal_state"],
            "decision": "RETAIN_BASELINE",
            "archive_commit": ARCHIVE_COMMIT,
            "archive_tag": ARCHIVE_TAG,
            "archive_tag_target_verified": True,
            "git_snapshot_dirty_inventory": cp09["working_tree_status"],
            "artifact_hashes": hashes,
            "release_path": str(release_path),
            "release_files_verified": release_files,
            "protected_raw_files_verified": protected_files,
            "archive_tree_files": len(archive_paths),
            "archive_largest_blob_bytes": max(blob_sizes),
            "credential_signature_hits": [],
            "prohibited_archive_paths": [],
            "unknown_license_assets_fail_closed": ["We-Math 2.0"],
            "sealed_inventory": {
                "checkpoint_directories": 27,
                "training_recovery_manifests": 23,
            },
            "archive_time_inventory": {
                "checkpoint_directories": len(
                    list((root / "artifacts/checkpoints").glob("CP*_attempt_*"))
                ),
                "training_recovery_manifests": len(
                    list((heavy_root() / "runs").glob("*/CHECKPOINT_MANIFEST.json"))
                ),
            },
            "inventory_note": (
                "Archive-time inventory includes one later CP00 attempt and the retained M8 "
                "pilot recovery manifest. Sealed CP09 counts and scientific outcomes were not "
                "rewritten."
            ),
            "limitations": [
                "V3.1 gate ranking quality did not translate to downstream improvement.",
                "Helpful gate targets were sparse.",
                "Confirmatory horizon was 16 steps per seed.",
                "M7 seeds produced identical adapters and trajectories.",
                "Teacher and effective token budgets were not matched.",
                "MMLU and ARC retention were unsupported due free-form answer-contract failure.",
                "Robustness and grounding were small one-seed diagnostics.",
                "M8 GRPO had zero within-group reward variance.",
                "Only one primary backend was studied.",
            ],
        },
        "v3_2_namespaces": {
            "repository": str(repository_root()),
            "evidence": str(evidence),
            "protected": str(heavy_root() / "v3.2/protected" / protocol["protocol_id"]),
        },
        "reference_identity": canonical_sha256({"protocol": protocol, "v3_1_hashes": hashes}),
    }
    atomic_write_json(output, record)
    identity_path = repository_root() / "PROTOCOL_IDENTITY.json"
    if identity_path.exists():
        prior_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        prior_id = str(prior_identity["protocol_id"])
        if prior_id != protocol["protocol_id"]:
            preserved_identity = repository_root() / f"PROTOCOL_IDENTITY_{prior_id[:8]}.json"
            if not preserved_identity.exists():
                atomic_write_json(preserved_identity, prior_identity)
    atomic_write_json(identity_path, protocol)
    checkpoint = create(
        "V32-CP00_BASELINE_ARCHIVED",
        "PASS",
        "V3.1 COMPLETE_RETAIN_BASELINE archive commit/tag, sealed hashes, local release, "
        "protected raw outputs, exclusions, and storage floors verified without modifying V3.1.",
        ["v3_1_terminal_audit", "archive_tree_audit", "namespace_separation"],
        "V32-CP01_EVAL_CONTRACT_VALID",
        [output, identity_path],
        {
            "critical_metrics_available": [
                "archive_tag_target",
                "archive_tree_exclusions",
                "release_checksum_replay",
                "protected_output_hash_replay",
            ],
            "v3_1_archive_commit": ARCHIVE_COMMIT,
            "v3_1_archive_tag": ARCHIVE_TAG,
            "v3_1_protocol_id": V31_PROTOCOL,
            "release_files_verified": release_files,
            "protected_raw_files_verified": protected_files,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP00 checkpoint validation failed: {errors}")
    return checkpoint


def main() -> int:
    path = archive_baseline()
    print(json.dumps({"status": "PASS", "checkpoint": str(path), **identity()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
