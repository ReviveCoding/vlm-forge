from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    override = os.environ.get("VLMFORGE_REPO")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def heavy_root() -> Path:
    override = os.environ.get("VLMFORGE_HEAVY_ROOT")
    return Path(override) if override else Path.home() / "vlm-forge-heavy"
