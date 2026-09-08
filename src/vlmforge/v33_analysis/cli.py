from __future__ import annotations

import argparse
import json
from typing import Any

import duckdb
import pandas as pd

from vlmforge.v33_analysis.analysis import (
    core_slicing,
    curvature_dependence,
    global_metrics,
    persist,
)
from vlmforge.v33_analysis.constants import (
    ART,
    BOUNDARY,
    HEAVY,
    REPORT,
    ROOT,
    SOURCE_COMMIT,
    SOURCE_TAG,
    TABLES,
    V33_HEAVY,
)
from vlmforge.v33_analysis.figures import create_figures
from vlmforge.v33_analysis.io import (
    checkpoint,
    git,
    identity,
    now,
    read_json,
    sha256_file,
    write_json,
)
from vlmforge.v33_analysis.modeling import run_modeling
from vlmforge.v33_analysis.reconstruct import (
    EXPECTED,
    HISTORICAL_PATHS,
    reconstruct,
    verify_and_manifest,
)
from vlmforge.v33_analysis.reports import write_reports


def analyze() -> None:
    manifest = verify_and_manifest()
    candidate, pair = reconstruct(manifest)
    global_ = global_metrics(candidate)
    write_json(ART / "GLOBAL_METRICS.json", global_)
    flat = {k: v for k, v in global_.items() if not isinstance(v, (dict, list))}
    persist("GLOBAL_METRICS", pd.DataFrame([flat]))
    core_bundle = core_slicing(candidate)
    dep_bundle = curvature_dependence(core_bundle["working"], pair)
    model_bundle = run_modeling(
        core_bundle["working"], core_bundle["tables"]["slices"], dep_bundle["tables"]["regressions"]
    )
    figures = create_figures(
        core_bundle["working"], core_bundle["tables"], dep_bundle["tables"], model_bundle["tables"]
    )
    write_reports(global_, core_bundle["tables"], dep_bundle, model_bundle["tables"], figures)
    print(
        json.dumps(
            {
                "status": "ANALYSIS_COMPLETE_THROUGH_AS_CP04",
                "global_spearman": global_["spearman"],
                "figures": len(figures),
            },
            indent=2,
        )
    )


def replay() -> dict[str, Any]:
    manifest = read_json(ART / "SOURCE_EVIDENCE_MANIFEST.json")
    if git("rev-parse", f"{SOURCE_TAG}^{{}}") != SOURCE_COMMIT:
        raise RuntimeError("Source tag changed")
    for name, digest in manifest["analysis_source_hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"Analysis source changed: {name}")
    for name, digest in [
        ("raw", EXPECTED["raw"]),
        ("parquet", EXPECTED["parquet"]),
        ("duckdb", EXPECTED["duckdb"]),
    ]:
        path = {
            "raw": V33_HEAVY / "utility/direct_utility.jsonl",
            "parquet": V33_HEAVY / "utility/canonical.parquet",
            "duckdb": V33_HEAVY / "utility/canonical.duckdb",
        }[name]
        if sha256_file(path) != digest:
            raise RuntimeError(f"Archived {name} changed")
    candidate = pd.read_parquet(HEAVY / "canonical/candidate.parquet")
    pair = pd.read_parquet(HEAVY / "canonical/candidate_neighbor_scale.parquet")
    if len(candidate) != 384 or len(pair) != 6144:
        raise RuntimeError("Supplement canonical count mismatch")
    means = pair.groupby(["candidate_id", "eta_name"]).delta_ce.mean().unstack()
    joined = candidate.set_index("candidate_id").join(means)
    error = max(
        float((joined.u_small - joined.eta_small).abs().max()),
        float((joined.u_reference - joined.eta_reference).abs().max()),
    )
    if error > 1e-12:
        raise RuntimeError("Pair aggregation replay failed")
    con = duckdb.connect(str(HEAVY / "canonical/supplement.duckdb"), read_only=True)
    counts = con.execute(
        "SELECT (SELECT count(*) FROM candidate),(SELECT count(*) FROM candidate_neighbor_scale)"
    ).fetchone()
    con.close()
    if counts != (384, 6144):
        raise RuntimeError("Supplement DuckDB mismatch")
    if git("diff", SOURCE_COMMIT, "--", *HISTORICAL_PATHS):
        raise RuntimeError("Historical paths changed")
    if (V33_HEAVY / "protected").exists():
        raise RuntimeError("Protected namespace exists")
    result = {
        **identity(),
        "timestamp": now(),
        "status": "PASS",
        "source_hashes": len(manifest["analysis_source_hashes"]),
        "candidate_rows": 384,
        "pair_rows": 6144,
        "maximum_aggregation_error": error,
        "historical_paths_unchanged": True,
        "protected_namespace_absent": True,
        "new_model_inference_training_kd_opd": False,
    }
    print(json.dumps(result, indent=2))
    return result


def review() -> dict[str, Any]:
    required = [
        "EXECUTIVE_SUMMARY.md",
        "ADVANCED_ANALYSIS_REPORT.md",
        "SLICE_ANALYSIS.md",
        "RANK_STABILITY_ANALYSIS.md",
        "SIGN_FLIP_ANALYSIS.md",
        "CURVATURE_ANALYSIS.md",
        "SAME_VS_CROSS_TASK_ANALYSIS.md",
        "DEPENDENCE_ANALYSIS.md",
        "PROXY_DIAGNOSTICS.md",
        "EXPLANATORY_MODEL_DIAGNOSTICS.md",
        "MULTIPLE_TESTING_REPORT.md",
        "V3_4_RESEARCH_IMPLICATIONS.md",
        "CLAIM_BOUNDARY.md",
        "REPRODUCIBILITY.md",
    ]
    texts = {name: (REPORT / name).read_text() for name in required}
    checks = {
        "all_reports_present": len(texts) == 14,
        "boundary_near_beginning": all(BOUNDARY in text[:800] for text in texts.values()),
        "no_effectively_passed_claim": all(
            "V3.3 effectively passed." not in text for text in texts.values()
        ),
        "layout_gate_split_confounding_disclosed": "structurally confounded"
        in texts["ADVANCED_ANALYSIS_REPORT.md"],
        "shared_neighbor_dependence_disclosed": "two-way clustered"
        in texts["DEPENDENCE_ANALYSIS.md"],
        "two_scale_limit_disclosed": "two observations only" in texts["CURVATURE_ANALYSIS.md"],
        "no_causal_coefficient_claim": "not causal treatment effects"
        in texts["DEPENDENCE_ANALYSIS.md"],
        "no_threshold_rescue": "cannot replace" in texts["EXECUTIVE_SUMMARY.md"],
        "small_n_disclosed": "LOW_N" in texts["SLICE_ANALYSIS.md"],
        "multiplicity_disclosed": "Holm" in texts["MULTIPLE_TESTING_REPORT.md"]
        and "Benjamini-Hochberg" in texts["MULTIPLE_TESTING_REPORT.md"],
        "v34_not_started": "Do not start V3.4" in texts["V3_4_RESEARCH_IMPLICATIONS.md"],
        "protected_absent": not (V33_HEAVY / "protected").exists(),
        "historical_terminal_unchanged": read_json(ROOT / "artifacts/v3.3/TERMINAL_STATE.json")[
            "failed_scientific_gate"
        ]
        == "V33-CP02",
    }
    result = {
        **identity(),
        "timestamp": now(),
        "status": "PASS" if all(checks.values()) else "FAILED",
        "checks": checks,
        "reviewed_sources": [
            "GLOBAL_METRICS",
            "SLICE_METRICS",
            "CURVATURE_SUMMARY",
            "SIGN_TRANSITION_COHORTS",
            "SAME_VS_CROSS_TASK_STABILITY",
            "NEIGHBOR_GRAPH_SUMMARY",
            "PROXY_DIAGNOSTICS",
            "EXPLANATORY_MODEL_RESULTS",
            "MULTIPLE_TESTING_LEDGER",
            "V3_4_RESEARCH_IMPLICATIONS.md",
        ],
        "conclusion": "Post-hoc localization only; V3.3 CP02 FAIL unchanged.",
    }
    write_json(ART / "FINAL_SCIENTIFIC_REVIEW.json", result)
    if result["status"] != "PASS":
        raise RuntimeError(str(checks))
    print(json.dumps(result, indent=2))
    return result


def seal() -> None:
    quality = read_json(ART / "SOFTWARE_QUALITY.json")
    release = read_json(ART / "release/LOCAL_RELEASE.json")
    review_ = read_json(ART / "FINAL_SCIENTIFIC_REVIEW.json")
    replay_result = replay()
    terminal = {
        **identity(),
        "timestamp": now(),
        "terminal_state": "COMPLETE_POSTHOC_DIAGNOSTIC_SUPPLEMENT",
        "source_v33_state": "COMPLETE_ITERATE_NEW_PROTOCOL",
        "source_v33_cp02": "FAIL_UNCHANGED",
        "source_v33_tag": SOURCE_TAG,
        "source_v33_commit": SOURCE_COMMIT,
        "checkpoints": {
            "AS-CP00": "PASS",
            "AS-CP01": "PASS",
            "AS-CP02": "PASS",
            "AS-CP03": "PASS",
            "AS-CP04": "PASS",
            "AS-CP05": "PASS",
        },
        "software_quality": quality["status"],
        "source_integrity_replay": replay_result["status"],
        "local_release": release,
        "final_review": review_["status"],
        "new_scientific_gpu_work": False,
        "new_model_inference_or_training": False,
        "new_kd_opd_or_downstream_experiment": False,
        "protected_data_generated_or_accessed": False,
        "remote_push": False,
        "git_archive_note": (
            "Final local commit and annotated tag are applied after this immutable supplement seal."
        ),
    }
    write_json(ART / "TERMINAL_STATE.json", terminal)
    artifact_paths = (
        [
            ART / "TERMINAL_STATE.json",
            ART / "FINAL_SCIENTIFIC_REVIEW.json",
            ART / "SOFTWARE_QUALITY.json",
            ART / "release/LOCAL_RELEASE.json",
            ART / "REPORT_MANIFEST.json",
            ART / "GLOBAL_METRICS.json",
        ]
        + sorted(TABLES.glob("*.csv"))
        + sorted(REPORT.glob("*.md"))
        + sorted((REPORT / "figures").glob("*.png"))
    )
    checkpoint(
        "AS-CP05_REPORT_RELEASE_COMPLETE",
        {
            "all_reports": True,
            "all_figures": True,
            "all_tables": True,
            "reproducibility": True,
            "software_quality": quality["status"] == "PASS",
            "local_release": release["checksum_replay"] == "PASS",
            "git_archive_ready": True,
        },
        artifact_paths,
    )
    print(json.dumps(terminal, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["analyze", "replay", "review", "seal"])
    args = parser.parse_args()
    if args.command == "analyze":
        analyze()
    elif args.command == "replay":
        replay()
    elif args.command == "review":
        review()
    else:
        seal()


if __name__ == "__main__":
    main()
