from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from vlmforge.v33_analysis.constants import ART, HEAVY, REPORT, RESEARCH, ROOT
from vlmforge.v33_analysis.io import (
    canonical_hash,
    identity,
    now,
    sha256_file,
    write_json,
    write_text,
)

ALLOW = [
    ROOT / "VLMFORGE_V3_3_ADVANCED_ANALYSIS_SUPPLEMENT_MASTER.md",
    ROOT / "src/vlmforge/v33_analysis",
    ROOT / "tests/v3_3_analysis_supplement",
    RESEARCH,
    ART,
    REPORT,
    ROOT / "artifacts/v3.3-analysis-supplement-attempt-01-failed/ATTEMPT_FAILURE.json",
    ROOT / "artifacts/v3.3-analysis-supplement-attempt-02-failed/ATTEMPT_FAILURE.json",
    ROOT / "artifacts/v3.3-analysis-supplement-attempt-03-failed/ATTEMPT_FAILURE.json",
]
DENY = {".safetensors", ".pt", ".pth", ".bin", ".duckdb", ".pyc", ".jpg", ".jpeg"}
SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16})\b")


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    lower = str(relative).lower()
    if (
        path.suffix.lower() in DENY
        or "__pycache__" in relative.parts
        or any(p.startswith(".env") for p in relative.parts)
    ):
        return False
    if any(
        x in lower
        for x in ["raw_logits", "/protected/", "development/images", "direct_utility.jsonl"]
    ):
        return False
    return not str(relative).startswith("artifacts/v3.3-analysis-supplement/release/")


def build() -> dict[str, Any]:
    quality = json.loads((ART / "SOFTWARE_QUALITY.json").read_text())
    review = json.loads((ART / "FINAL_SCIENTIFIC_REVIEW.json").read_text())
    if quality["status"] != "PASS" or review["status"] != "PASS":
        raise RuntimeError("Release requires quality and scientific review PASS")
    parent = HEAVY / "release"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / "vlm-forge-v3.3-analysis-supplement-v1"
    if target.exists():
        raise FileExistsError(target)
    temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    copied = []
    for root in ALLOW:
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for source in candidates:
            if not source.is_file() or not included(source):
                continue
            if source.is_symlink() or source.stat().st_size > 20 * 1024**2:
                raise RuntimeError(f"Unreviewed release file: {source}")
            relative = source.relative_to(ROOT)
            if source.suffix.lower() in {".py", ".md", ".json", ".yaml", ".csv", ".txt"}:
                content = source.read_text(errors="strict")
                if SECRET.search(content) or "BEGIN OPENSSH PRIVATE KEY" in content:
                    raise RuntimeError(f"Credential pattern: {relative}")
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(destination)
    hashes = {str(p.relative_to(temporary)): sha256_file(p) for p in copied}
    manifest = {
        **identity(),
        "timestamp": now(),
        "files": hashes,
        "payload_identity": canonical_hash(hashes),
        "local_only": True,
        "remote_publication": False,
        "raw_logits_included": False,
        "model_weights_included": False,
        "development_images_included": False,
        "protected_or_restricted_raw_data_included": False,
    }
    write_json(temporary / "RELEASE_MANIFEST.json", manifest)
    hashes["RELEASE_MANIFEST.json"] = sha256_file(temporary / "RELEASE_MANIFEST.json")
    write_text(
        temporary / "SHA256SUMS.txt",
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())),
    )
    for name, digest in hashes.items():
        if sha256_file(temporary / name) != digest:
            raise RuntimeError(f"Release replay failed: {name}")
    os.rename(temporary, target)
    result = {
        **identity(),
        "timestamp": now(),
        "status": "PASS",
        "path": str(target),
        "files": len(hashes) + 1,
        "manifest_sha256": sha256_file(target / "RELEASE_MANIFEST.json"),
        "checksums_sha256": sha256_file(target / "SHA256SUMS.txt"),
        "checksum_replay": "PASS",
        "exposure_audit": "PASS",
        "local_only": True,
        "remote_publication": False,
    }
    write_json(ART / "release/LOCAL_RELEASE.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
