"""Versioned analysis-only repair for duplicated protected example identities.

This module does not alter predictions, parsing, correctness, selections, or the
frozen analysis configuration. It pairs repeated source rows by deterministic
within-key occurrence order before invoking the frozen v1 analysis pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from vlmforge import analysis as v1
from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import repo_root


def _paired_frame_v2(frame: pd.DataFrame) -> pd.DataFrame:
    identity = ["seed", "dataset", "example_id"]
    columns = identity + ["correct", "reward_hack_flag", "task_family"]
    m3 = frame[frame.method == "M3"][columns].copy()
    m7 = frame[frame.method == "M7"][columns].copy()
    m3["source_occurrence"] = m3.groupby(identity, sort=False).cumcount()
    m7["source_occurrence"] = m7.groupby(identity, sort=False).cumcount()
    keys = identity + ["source_occurrence"]
    m3 = m3.rename(columns={"correct": "M3_correct", "reward_hack_flag": "M3_reward_hack"})
    m7 = m7.rename(
        columns={
            "correct": "M7_correct",
            "reward_hack_flag": "M7_reward_hack",
            "task_family": "M7_task_family",
        }
    )
    paired = m3.merge(m7, on=keys, how="inner", validate="one_to_one")
    if len(paired) != len(m3) or len(m7) != len(m3):
        raise RuntimeError("Protected predictions do not form complete occurrence-aware pairs")
    paired["effect"] = paired.M7_correct.astype(int) - paired.M3_correct.astype(int)
    paired["transition"] = (
        paired.M3_correct.astype(int).astype(str)
        + " -> "
        + paired.M7_correct.astype(int).astype(str)
    )
    return paired


def analyze(config_path: Path) -> dict[str, Any]:
    v1._paired_frame = _paired_frame_v2
    result = v1.analyze(config_path)
    defect_path = repo_root() / "artifacts/evaluation/ANALYSIS_EVALUATOR_DEFECT_001.json"
    result["evidence_class"] = "RESCORED"
    result["rescore_provenance"] = {
        "reason": "Two repeated MMLU question hashes made v1 one-to-one keys non-unique.",
        "score_changes": False,
        "prediction_changes": False,
        "row_disposition": "All duplicated source rows retained and paired by occurrence order.",
        "original_evaluator": "src/vlmforge/analysis.py",
        "original_evaluator_sha256": sha256_file(repo_root() / "src/vlmforge/analysis.py"),
        "new_evaluator": "src/vlmforge/analysis_v2.py",
        "new_evaluator_sha256": sha256_file(Path(__file__)),
        "defect_record": str(defect_path.relative_to(repo_root())),
        "defect_record_sha256": sha256_file(defect_path),
    }
    output = repo_root() / "artifacts/analysis/confirmatory_statistics.json"
    atomic_write_json(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
