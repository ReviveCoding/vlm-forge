from __future__ import annotations

import pandas as pd

from vlmforge.resume_evidence import SCIENTIFIC_COMMIT, SCIENTIFIC_TAG
from vlmforge.resume_evidence.claim_audit import validate_claim, validate_claims
from vlmforge.resume_evidence.io import (
    git,
    load_sources,
    repository_root,
    validate_source_counts,
    verify_frozen_science,
)


def test_frozen_tag_and_scientific_evidence_immutability() -> None:
    audit = verify_frozen_science()
    assert git("rev-parse", f"{SCIENTIFIC_TAG}^{{}}") == SCIENTIFIC_COMMIT
    assert audit["frozen_evidence_paths_diff"] == "CLEAN"
    assert audit["cp04_status"] == "PASS"
    assert audit["cp05_status"] == "FAIL"
    assert audit["terminal_state"] == "COMPLETE_ITERATE_NEW_PROTOCOL"


def test_portable_source_counts_and_candidate_blocks() -> None:
    counts = validate_source_counts(load_sources())
    assert counts["total_interventions"] == 3072
    assert counts["total_pair_rows"] == 24576
    assert counts["replication_candidates"] == 64
    assert counts["replication_cohort_label"] == "archived/retrospective replication cohort"


def test_generated_cp04_exact_reconstruction_and_iterations() -> None:
    root = repository_root()
    result = pd.read_csv(root / "artifacts/resume-evidence/tables/CP04_RESUME_METRICS.csv")
    overall = result[result["scope"] == "overall"].set_index("metric")
    assert overall.loc["median nine adjacent-eta Spearman", "estimate"] == 0.875768046550742
    assert overall.loc["minimum pooled adjacent-eta Spearman", "estimate"] == 0.7724694195363323
    assert overall.loc["median adjacent-eta sign agreement", "estimate"] == 0.890625
    assert (result["bootstrap_iterations"] == 10_000).all()
    assert (result["status"] == "PASS").all()


def test_predictive_valid_resamples_and_frozen_estimates() -> None:
    path = repository_root() / "artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv"
    frame = pd.read_csv(path)
    classifier = frame[frame["target"].isin(["E_best_eta_instability", "F_high_state_sensitivity"])]
    regression = frame[~frame.index.isin(classifier.index)]
    assert (classifier["valid_resamples"] == 20_000).all()
    assert (regression["valid_resamples"] == 10_000).all()
    lookup = frame.set_index(["target", "metric"])["estimate"]
    assert lookup["F_high_state_sensitivity", "auroc"] == 0.8690058479532163
    assert lookup["E_best_eta_instability", "auroc"] == 0.8253253253253253
    assert lookup["B_candidate_SSI", "r2"] == 0.4817943044725993
    assert lookup["A_cell_utility", "r2"] == 0.3404417744951219


def test_development_only_selection_calibration_and_thresholds() -> None:
    root = repository_root()
    baseline = pd.read_csv(root / "artifacts/resume-evidence/tables/SIMPLE_BASELINE_RESULTS.csv")
    calibration = pd.read_csv(root / "artifacts/resume-evidence/tables/CALIBRATION_RESULTS.csv")
    operating = pd.read_csv(root / "artifacts/resume-evidence/tables/OPERATING_POINT_RESULTS.csv")
    assert baseline["development_selected_best_single_feature"].notna().all()
    assert set(calibration["calibrator_fit_cohort"]) == {"none", "development OOF only"}
    assert set(operating["selection_cohort"]) == {"development OOF only"}
    reported = operating[operating["status"] == "REPORTED"]
    assert set(reported["reporting_cohort"]) == {"archived/retrospective replication cohort"}


def test_claim_tiers_sources_and_prohibited_wording() -> None:
    root = repository_root()
    claims = pd.read_json(root / "artifacts/resume-evidence/RESUME_CLAIM_AUDIT.json")
    validate_claims(claims.to_dict(orient="records"))
    assert claims["source_paths"].str.len().gt(0).all()
    indexed = claims.set_index("claim_id")
    assert indexed.loc["A1", "N_candidates"] == 256
    assert indexed.loc["A1", "N_cells"] == 3072
    assert indexed.loc["B1", "N_candidates"] == 256
    assert indexed.loc["B1", "N_cells"] == 3072
    assert set(claims["claim_status"]) <= {
        "RESUME_STRONG",
        "RESUME_WITH_QUALIFIER",
        "INTERVIEW_ONLY",
        "DO_NOT_USE",
    }

    bad = claims.iloc[0].to_dict()
    bad["candidate_wording"] = "This proved adaptive efficacy."
    try:
        validate_claim(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Prohibited wording was accepted")


def test_no_cuda_or_model_runtime_in_resume_namespace() -> None:
    namespace = repository_root() / "src/vlmforge/resume_evidence"
    source = "\n".join(path.read_text(encoding="utf-8") for path in namespace.glob("*.py")).lower()
    forbidden = ("import torch", "transformers", ".cuda(", "vlmforge.backend", "generate(")
    assert not any(token in source for token in forbidden)


def test_all_required_outputs_exist() -> None:
    root = repository_root()
    required_tables = {
        "SOURCE_REPLAY.csv",
        "CP04_RESUME_METRICS.csv",
        "CP05_CONTEXT.csv",
        "VARIANCE_CI.csv",
        "ROLLOUT_COMPARISON_CI.csv",
        "PREDICTIVE_METRICS_CI.csv",
        "SIMPLE_BASELINE_RESULTS.csv",
        "PAIRED_MODEL_BASELINE_DELTAS.csv",
        "CALIBRATION_RESULTS.csv",
        "OPERATING_POINT_RESULTS.csv",
        "TOPK_CAPTURE_RESULTS.csv",
        "RESUME_CLAIM_AUDIT.csv",
        "APPLE_EVIDENCE_MAP_DATA.csv",
    }
    required_reports = {
        "EXECUTIVE_SUMMARY.md",
        "METRIC_VALIDATION.md",
        "BASELINE_COMPARISON.md",
        "CALIBRATION_AND_OPERATING_POINTS.md",
        "RESUME_CLAIM_LEDGER.md",
        "RESUME_BULLET_LIBRARY.md",
        "APPLE_200641998_EVIDENCE_MAP.md",
        "APPLE_FINAL_RECOMMENDATION.md",
        "INTERVIEW_EVIDENCE_PACK.md",
        "CLAIM_BOUNDARY.md",
        "REPRODUCIBILITY.md",
    }
    assert required_tables <= {
        path.name for path in (root / "artifacts/resume-evidence/tables").glob("*")
    }
    assert required_reports <= {path.name for path in (root / "reports/resume-evidence").glob("*")}
    assert len(list((root / "artifacts/resume-evidence/figures").glob("*.png"))) == 9
