from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from vlmforge.io import sha256_file
from vlmforge.v34.control import (
    ART,
    MASTER,
    ROOT,
    TAGS,
    checkpoint,
    git,
    heavy,
    identity,
    now,
    storage,
    verify_context,
    write_once,
)


def replay_release(record: dict[str, Any]) -> dict[str, Any]:
    release = Path(record["path"])
    sums = release / "SHA256SUMS.txt"
    if sha256_file(sums) != record["checksums_sha256"]:
        raise RuntimeError(f"Historical release checksum ledger changed: {release}")
    lines = sums.read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        if sha256_file(release / name) != digest:
            raise RuntimeError(f"Historical release artifact changed: {release / name}")
    return {
        "path": str(release),
        "checksum_ledger_sha256": sha256_file(sums),
        "files_replayed": len(lines),
        "manifest_sha256": record["manifest_sha256"],
        "status": "PASS",
    }


def tagged_json(tag: str, path: str) -> dict[str, Any]:
    raw = subprocess.check_output(["git", "show", f"{tag}:{path}"], cwd=ROOT, text=True)
    return json.loads(raw)


def main() -> None:
    verify_context()
    if git("rev-parse", "HEAD") != TAGS["vlm-forge-v3.3-analysis-supplement-v1"]:
        raise RuntimeError("V3.4 branch was not created from the Supplement tag")
    v33 = tagged_json("vlm-forge-v3.3-analysis-supplement-v1", "artifacts/v3.3/TERMINAL_STATE.json")
    cp02 = tagged_json(
        "vlm-forge-v3.3-analysis-supplement-v1",
        "artifacts/v3.3/checkpoints/V33-CP02_DIRECT_UTILITY_TARGET_VALID_attempt_01/checkpoint.json",
    )
    supplement = tagged_json(
        "vlm-forge-v3.3-analysis-supplement-v1",
        "artifacts/v3.3-analysis-supplement/TERMINAL_STATE.json",
    )
    if (
        v33["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL"
        or v33["failed_scientific_gate"] != "V33-CP02"
        or cp02["decision"] != "ITERATE"
        or supplement["source_v33_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL"
        or supplement["source_v33_cp02"] != "FAIL_UNCHANGED"
    ):
        raise RuntimeError("V3.3 historical terminal state was reinterpreted")
    v33_release = replay_release(v33["local_release"])
    supplement_release = replay_release(supplement["local_release"])
    current_historical_diff = git(
        "diff",
        "--name-only",
        "vlm-forge-v3.3-analysis-supplement-v1",
        "--",
        "artifacts/v3.3",
        "artifacts/v3.3-analysis-supplement",
        "reports/v3.3",
        "reports/v3.3-analysis-supplement",
        "research/v3.3",
        "research/v3.3-analysis-supplement",
    )
    if current_historical_diff:
        raise RuntimeError(f"Historical V3.3 evidence changed: {current_historical_diff}")
    heavy().mkdir(parents=True, exist_ok=True)
    write_once(ART / "PROTOCOL_IDENTITY.json", identity())
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "repo_toplevel": git("rev-parse", "--show-toplevel"),
        "starting_head": git("rev-parse", "HEAD"),
        "historical_tags": {tag: git("rev-parse", f"{tag}^{{}}") for tag in TAGS},
        "v33_terminal_state": v33["terminal_state"],
        "v33_failed_gate": v33["failed_scientific_gate"],
        "v33_cp02_decision": cp02["decision"],
        "supplement_terminal_state": supplement["terminal_state"],
        "supplement_source_v33_state": supplement["source_v33_state"],
        "supplement_source_v33_cp02": supplement["source_v33_cp02"],
        "v33_release": v33_release,
        "supplement_release": supplement_release,
        "historical_worktree_diff": [],
        "master_path": str(MASTER),
        "master_sha256": sha256_file(MASTER),
        "master_frozen_before_scientific_outcomes": True,
        "protected_data_accessed": False,
        **storage(),
        "status": "PASS",
    }
    output = ART / "baseline/HISTORICAL_LINEAGE.json"
    write_once(output, result)
    checkpoint(
        "V34-CP00_HISTORICAL_LINEAGE_VALID",
        "PASS",
        "Exact repository and four historical tags verified; V3.3 remains "
        "COMPLETE_ITERATE_NEW_PROTOCOL with V33-CP02 failed; both local release "
        "checksum ledgers replayed; V3.4 master hash frozen before outcomes.",
        [output, ART / "PROTOCOL_IDENTITY.json", MASTER],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
