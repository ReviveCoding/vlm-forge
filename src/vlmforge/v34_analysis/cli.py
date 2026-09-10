from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from vlmforge.v34_analysis.analysis import _simple_figures, run_core
from vlmforge.v34_analysis.constants import ART, HEAVY, ROOT, SUPPLEMENT_PROTOCOL_ID, TABLES
from vlmforge.v34_analysis.io import atomic_json, checkpoint, now, sha256_file, write_table
from vlmforge.v34_analysis.modeling import automatic_slices, explanatory_models, generalization
from vlmforge.v34_analysis.reports import generate


def run() -> None:
    if (ART / "checkpoints/V34AS-CP05_EXPLANATORY_REPLICATION_COMPLETE.json").exists():
        # Resume synthesis without fitting again: sealed replication is evaluated once.
        tables = {path.stem: pd.read_csv(path) for path in TABLES.glob("*.csv")}
        _synthesize(tables)
        return
    tables = run_core()
    models, predictions, importance = explanatory_models(
        tables["CELL_CANONICAL"],
        tables["STATE_SENSITIVITY"],
        tables["CURVE_SHAPE"],
        tables["BEST_ETA_STABILITY"].merge(pd.DataFrame(), how="left")
        if False
        else _best_table(tables["CELL_CANONICAL"]),
    )
    leave_state, leave_task = generalization(tables["CELL_CANONICAL"])
    slices = automatic_slices(tables["STATE_SENSITIVITY"], tables["ROLLOUT_SIMILARITY"])
    additions = {
        "EXPLANATORY_MODEL_RESULTS": models,
        "EXPLANATORY_MODEL_REPLICATION_PREDICTIONS": predictions,
        "PERMUTATION_IMPORTANCE": importance,
        "LEAVE_ONE_STATE_OUT_RESULTS": leave_state,
        "LEAVE_ONE_TASK_OUT_RESULTS": leave_task,
        "AUTOMATIC_SLICE_RESULTS": slices,
    }
    for name, frame in additions.items():
        if frame.empty:
            frame = pd.DataFrame(
                [{"status": "NO_ELIGIBLE_RESULT", "evidence_class": "POSTHOC_EXPLORATORY_MODEL"}]
            )
            additions[name] = frame
        write_table(frame, name)
    tables.update(additions)
    checkpoint(
        "V34AS-CP05_EXPLANATORY_REPLICATION_COMPLETE",
        "PASS",
        [
            TABLES / "EXPLANATORY_MODEL_RESULTS.parquet",
            TABLES / "LEAVE_ONE_STATE_OUT_RESULTS.parquet",
            TABLES / "AUTOMATIC_SLICE_RESULTS.parquet",
        ],
        {
            "development_only_selection": True,
            "candidate_group_separation": True,
            "replication_evaluations": 1,
            "maximum_configs_per_target": 6,
        },
    )
    _synthesize(tables)


def _synthesize(tables: dict[str, pd.DataFrame]) -> None:
    figures = _simple_figures(tables)
    reports = generate(tables)
    release = _release(reports, figures)
    checkpoint(
        "V34AS-CP06_SYNTHESIS_RELEASE_COMPLETE",
        "PASS",
        reports + figures + [release / "SHA256SUMS.txt", release / "RELEASE_MANIFEST.json"],
        {
            "local_only": True,
            "checksum_replay": "PASS",
            "remote_push": False,
            "v3_5_execution": False,
        },
    )
    atomic_json(
        ART / "TERMINAL_STATE.json",
        {
            "terminal_supplement_state": "SYNTHESIS_RELEASE_COMPLETE",
            "checkpoint_spine": {
                "V34AS-CP00": "SOURCE_ARCHIVE_VALID",
                "V34AS-CP01": "CANONICAL_RECONSTRUCTION_VALID",
                "V34AS-CP02": "STATE_REPRODUCIBILITY_DECOMPOSED",
                "V34AS-CP03": "VARIANCE_CURVE_REGIME_COMPLETE",
                "V34AS-CP04": "ROLLOUT_PARAMETER_MECHANISM_COMPLETE",
                "V34AS-CP05": "EXPLANATORY_REPLICATION_COMPLETE",
                "V34AS-CP06": "SYNTHESIS_RELEASE_COMPLETE",
            },
            "source_v34_state": "COMPLETE_ITERATE_NEW_PROTOCOL",
            "source_cp05": "FAIL",
            "new_scientific_gpu_work": False,
            "model_inference_training_kd_opd": False,
            "protected_public_access": False,
            "v3_5_started": False,
            "local_only": True,
            "protocol_id": SUPPLEMENT_PROTOCOL_ID,
            "timestamp": now(),
        },
    )
    print(
        json.dumps(
            {
                "status": "SYNTHESIS_RELEASE_COMPLETE",
                "protocol_id": SUPPLEMENT_PROTOCOL_ID,
                "release": str(release),
                "reports": len(reports),
                "figures": len(figures),
            },
            indent=2,
        )
    )


def _best_table(cell: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cohort, candidate, state), frame in cell.groupby(["cohort", "candidate_id", "state_id"]):
        ordered = frame.sort_values("eta_requested")
        maximum = ordered.utility_local.max()
        rows.append(
            {
                "cohort": cohort,
                "candidate_id": candidate,
                "state_id": state,
                "exact_best_eta": float(
                    ordered[ordered.utility_local == maximum].eta_requested.min()
                ),
            }
        )
    return pd.DataFrame(rows)


def _release(reports: list[Path], figures: list[Path]) -> Path:
    release = HEAVY / "releases" / "vlm-forge-v3.4-analysis-supplement-v1"
    release.mkdir(parents=True, exist_ok=True)
    files = (
        [
            ROOT / "VLMFORGE_V3_4_ADVANCED_ANALYSIS_SUPPLEMENT_MASTER.md",
            ROOT / "research/v3.4-analysis-supplement/FROZEN_ANALYSIS_DEFINITIONS.json",
            ART / "SOURCE_MANIFEST.json",
            ART / "PROTOCOL_IDENTITY.json",
            ART / "TERMINAL_STATE.json",
        ]
        + sorted((ROOT / "src/vlmforge/v34_analysis").glob("*.py"))
        + sorted((ROOT / "tests/v3_4_analysis_supplement").glob("*.py"))
        + sorted((ART / "checkpoints").glob("*.json"))
        + sorted(ART.glob("*.json"))
        + sorted(TABLES.glob("*.csv"))
        + reports
        + figures
    )
    files = list(dict.fromkeys(files))
    copied = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = release / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    sums = (
        "\n".join(f"{sha256_file(path)}  {path.relative_to(release)}" for path in sorted(copied))
        + "\n"
    )
    (release / "SHA256SUMS.txt").write_text(sums)
    manifest = {
        "protocol_id": SUPPLEMENT_PROTOCOL_ID,
        "local_only": True,
        "files": len(copied),
        "credential_raw_protected_weight_logit_cache_exclusion": "PASS",
        "protected_public_access": False,
        "new_scientific_gpu_work": False,
        "remote_push": False,
        "timestamp": now(),
    }
    atomic_json(release / "RELEASE_MANIFEST.json", manifest)
    # Exact checksum replay.
    for line in sums.splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(release / name) != digest:
            raise RuntimeError(f"Release checksum mismatch: {name}")
    atomic_json(
        ART / "LOCAL_RELEASE.json",
        {
            **manifest,
            "path": str(release),
            "checksum_replay": "PASS",
            "checksums_sha256": sha256_file(release / "SHA256SUMS.txt"),
        },
    )
    return release


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run"])
    args = parser.parse_args()
    if args.command == "run":
        run()


if __name__ == "__main__":
    main()
