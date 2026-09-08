from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.v33.control import ART, ROOT, heavy, identity, now, read, storage, write_once

ALLOW = [
    "AGENTS.md",
    "LICENSE",
    "VLMFORGE_CODEX_MASTER_V3_3.md",
    "README.md",
    "pyproject.toml",
    "src/vlmforge",
    "tests/v3_3",
    "configs/v3.3",
    "research/v3.3",
    "reports/v3.3",
    "artifacts/v3.3",
    "data/manifests/v3.3",
    "bootstrap/vlmforge-gpu-run.sh",
    "bootstrap/vlmforge-v33-run.sh",
]
DENY_SUFFIX = {
    ".safetensors",
    ".pt",
    ".pth",
    ".bin",
    ".parquet",
    ".arrow",
    ".duckdb",
    ".pyc",
    ".jpg",
    ".jpeg",
    ".zip",
    ".gz",
    ".tar",
}
SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16})\b")


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if "__pycache__" in relative.parts or path.suffix.lower() in DENY_SUFFIX:
        return False
    if path.suffix.lower() == ".png" and "reports/v3.3/figures/" not in str(relative):
        return False
    if any(part.startswith(".env") for part in relative.parts):
        return False
    return not str(relative).startswith("artifacts/v3.3/release/")


def build() -> dict[str, Any]:
    storage()
    terminal_analysis = read(ART / "analysis/FINAL_STATISTICS.json")
    quality = read(ART / "analysis/SOFTWARE_QUALITY_FINAL.json")
    integrity = read(ART / "analysis/INTEGRITY_AUDITS.json")
    if not quality["all_required_checks_pass"] or integrity["status"] != "PASS":
        raise RuntimeError("Release requires completed software and integrity audits")
    parent = heavy() / "releases"
    parent.mkdir(parents=True, exist_ok=True)
    attempt = len(list(parent.glob("vlmforge-3.3.0-attempt_*"))) + 1
    target = parent / f"vlmforge-3.3.0-attempt_{attempt:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    files = []
    for name in ALLOW:
        source = ROOT / name
        if not source.exists():
            raise FileNotFoundError(source)
        candidates = [source] if source.is_file() else list(source.rglob("*"))
        for path in candidates:
            if not path.is_file() or not included(path):
                continue
            if path.is_symlink() or path.stat().st_size > 5 * 1024**2:
                raise RuntimeError(f"Unreviewed release file: {path}")
            relative = path.relative_to(ROOT)
            if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".yaml", ".toml", ".sh"}:
                text = path.read_text()
                private_markers = [
                    "BEGIN " + "OPENSSH PRIVATE KEY",
                    "BEGIN " + "RSA PRIVATE KEY",
                    "BEGIN " + "EC PRIVATE KEY",
                ]
                if SECRET.search(text) or any(marker in text for marker in private_markers):
                    raise RuntimeError(f"Credential-pattern release exclusion: {relative}")
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            files.append(destination)
    hashes = {str(p.relative_to(temporary)): sha256_file(p) for p in sorted(files)}
    manifest = {
        **identity(),
        "version": "3.3.0",
        "timestamp": now(),
        "files": hashes,
        "payload_identity": canonical_sha256(hashes),
        "scientific_terminal_state": terminal_analysis["terminal_state"],
        "source_allowlist": ALLOW,
        "local_only": True,
        "weights_included": False,
        "protected_or_restricted_raw_data_included": False,
        "raw_utility_rows_or_logits_included": False,
        "development_fixture_scores_in_qualification_summary": True,
        "heavy_assets_required_for_reexecution": True,
        "control_sealing_note": "Final CP09 and release hash pointer are sealed after "
        "payload creation to avoid recursive checksum dependencies.",
    }
    atomic_write_json(temporary / "RELEASE_MANIFEST.json", manifest)
    hashes["RELEASE_MANIFEST.json"] = sha256_file(temporary / "RELEASE_MANIFEST.json")
    atomic_write_text(
        temporary / "SHA256SUMS.txt", "".join(f"{h}  {p}\n" for p, h in sorted(hashes.items()))
    )
    for name, digest in hashes.items():
        if sha256_file(temporary / name) != digest:
            raise RuntimeError("Release checksum replay failed")
    os.rename(temporary, target)
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "path": str(target),
        "files": len(hashes) + 1,
        "manifest_sha256": sha256_file(target / "RELEASE_MANIFEST.json"),
        "checksums_sha256": sha256_file(target / "SHA256SUMS.txt"),
        "checksum_replay": "PASS",
        "credential_exclusion": "PASS",
        "restricted_protected_weight_exclusion": "PASS",
        "local_only": True,
        "remote_publication": False,
    }
    write_once(ART / "release/LOCAL_RELEASE.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
