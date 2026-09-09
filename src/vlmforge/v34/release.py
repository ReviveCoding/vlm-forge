from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

from vlmforge.io import atomic_write_json, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.v34.control import ART, ROOT, heavy, identity, now, read, storage, write_once

ALLOW = [
    "AGENTS.md",
    "LICENSE",
    "VLMFORGE_CODEX_MASTER_V3_4.md",
    "README.md",
    "pyproject.toml",
    "src/vlmforge",
    "tests/v3_4",
    "configs/v3.4",
    "research/v3.4",
    "reports/v3.4",
    "artifacts/v3.4",
    "data/manifests/v3.4",
    "bootstrap/vlmforge-gpu-run.sh",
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
    if path.suffix.lower() == ".png":
        return False
    if any(part.startswith(".env") for part in relative.parts):
        return False
    return not str(relative).startswith("artifacts/v3.4/release/")


def latest_quality() -> dict[str, Any]:
    paths = [ART / "analysis/SOFTWARE_QUALITY_FINAL.json"]
    paths += sorted((ART / "analysis").glob("SOFTWARE_QUALITY_FINAL_attempt_*.json"))
    present = [path for path in paths if path.exists()]
    if not present:
        raise FileNotFoundError("No software quality evidence")
    return cast(dict[str, Any], read(present[-1]))


def build() -> dict[str, Any]:
    storage()
    final = read(ART / "analysis/FINAL_STATISTICS.json")
    quality = latest_quality()
    integrity = read(ART / "analysis/INTEGRITY_AUDITS.json")
    if not quality["all_required_checks_pass"] or integrity["status"] != "PASS":
        raise RuntimeError("Release requires completed software and integrity audits")
    if final["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL":
        raise RuntimeError("Unexpected terminal state")
    parent = heavy() / "releases"
    parent.mkdir(parents=True, exist_ok=True)
    attempt = len(list(parent.glob("vlmforge-3.4.0-attempt_*"))) + 1
    target = parent / f"vlmforge-3.4.0-attempt_{attempt:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    files = []
    for name in ALLOW:
        source = ROOT / name
        if not source.exists():
            if name == "AGENTS.md":
                continue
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
                private_key = re.search(r"-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----", text)
                if SECRET.search(text) or private_key:
                    raise RuntimeError(f"Credential-pattern release exclusion: {relative}")
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            files.append(destination)
    hashes = {str(path.relative_to(temporary)): sha256_file(path) for path in sorted(files)}
    manifest = {
        **identity(),
        "version": "3.4.0",
        "timestamp": now(),
        "files": hashes,
        "payload_identity": canonical_sha256(hashes),
        "scientific_terminal_state": final["terminal_state"],
        "failed_scientific_gate": final["failed_scientific_gate"],
        "source_allowlist": ALLOW,
        "local_only": True,
        "weights_included": False,
        "protected_or_public_raw_data_included": False,
        "raw_utility_rows_logits_or_canonical_tables_included": False,
        "heavy_assets_required_for_reexecution": True,
        "control_sealing_note": "CP12 and terminal pointers are sealed after payload creation "
        "to avoid recursive checksum dependencies.",
    }
    atomic_write_json(temporary / "RELEASE_MANIFEST.json", manifest)
    hashes["RELEASE_MANIFEST.json"] = sha256_file(temporary / "RELEASE_MANIFEST.json")
    atomic_write_text(
        temporary / "SHA256SUMS.txt",
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())),
    )
    for name, digest in hashes.items():
        if sha256_file(temporary / name) != digest:
            raise RuntimeError("Release checksum replay failed")
    os.rename(temporary, target)
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "path": str(target),
        "files": len(hashes) + 1,
        "manifest_sha256": sha256_file(target / "RELEASE_MANIFEST.json"),
        "checksums_sha256": sha256_file(target / "SHA256SUMS.txt"),
        "checksum_replay": "PASS",
        "credential_exclusion": "PASS",
        "public_protected_weight_raw_exclusion": "PASS",
        "local_only": True,
        "remote_publication": False,
        "preserved_failed_build_directories": [
            str(path) for path in sorted(parent.glob(".building-*"))
        ],
    }
    write_once(ART / "release/LOCAL_RELEASE.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
