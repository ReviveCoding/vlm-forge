"""Read-only replay audits for V3.3 and its immutable historical boundary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vlmforge.io import sha256_file
from vlmforge.v33.control import ARCHIVE, ART, ROOT, git, heavy, identity, now, read, storage
from vlmforge.v33.utility import validate_prefix


def replay() -> dict[str, Any]:
    failures = []
    historical = read(
        ROOT / "artifacts/v3.2/checkpoints/"
        "V32-CP09_ANALYSIS_RELEASE_DONE_attempt_01/checkpoint.json"
    )
    for name, digest in historical["artifact_hashes"].items():
        if sha256_file(ROOT / name) != digest:
            failures.append(f"historical:{name}")
    if git("rev-parse", "vlm-forge-v3.2.0^{}") != ARCHIVE:
        failures.append("v32_tag")
    historical_diff = git(
        "diff",
        ARCHIVE,
        "--",
        "artifacts/v3.2",
        "reports/v3.2",
        "research/v3.2",
        "configs/v3.2",
        "data/manifests/v3.2",
        "src/vlmforge/v32",
        "VLMFORGE_CODEX_MASTER_V3_2.md",
        "artifacts/frozen",
        "reports/final",
    )
    if historical_diff:
        failures.append("historical_tracked_bytes_modified")
    checkpoints = list((ART / "checkpoints").glob("*_attempt_*/checkpoint.json"))
    for path in checkpoints:
        record = read(path)
        for name, digest in record["artifact_hashes"].items():
            if sha256_file(Path(name)) != digest:
                failures.append(f"checkpoint_reference:{name}")
        for name, digest in read(path.parent / "artifact_manifest.json").items():
            if sha256_file(path.parent / name) != digest:
                failures.append(f"checkpoint_bytes:{name}")
    freeze = read(ART / "utility/PREMEASUREMENT_FREEZE.json")
    for name, digest in freeze["hashes"].items():
        if sha256_file(Path(name)) != digest:
            failures.append(f"premeasurement_freeze:{name}")
    data = read(ART / "data/DEVELOPMENT.json")
    directory = Path(data["path"])
    for name, key in [
        ("rows.parquet", "rows_sha256"),
        ("canonical.duckdb", "canonical_duckdb_sha256"),
        ("NEIGHBORHOODS.json", "neighborhoods_sha256"),
    ]:
        if sha256_file(directory / name) != data[key]:
            failures.append(f"canonical_data:{name}")
    mapping = read(directory / "NEIGHBORHOODS.json")["mappings"]
    raw = heavy() / "utility/direct_utility.jsonl"
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    base = read(heavy() / "runs/bridge/result.json")
    validate_prefix(records, mapping, base["adapter_hash"], identity()["protocol_id"])
    for record in records:
        if sha256_file(Path(record["logits_path"])) != record["logits_sha256"]:
            failures.append(f"logits:{record['candidate_id']}")
    if (heavy() / "protected").exists():
        failures.append("protected_namespace_exists_before_authorization")
    return {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "PASS" if not failures else "FAILED",
        "failures": failures,
        "historical_artifact_hashes_replayed": len(historical["artifact_hashes"]),
        "project_checkpoints_replayed": len(checkpoints),
        "utility_records_replayed": len(records),
        "raw_utility_sha256": sha256_file(raw),
        "frozen_bytes_replayed": len(freeze["hashes"]),
        "protected_data_accessed": False,
        **storage(),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
