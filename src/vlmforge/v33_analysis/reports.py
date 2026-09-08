# ruff: noqa: E501

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from vlmforge.v33_analysis.constants import ART, BOUNDARY, REPORT
from vlmforge.v33_analysis.io import identity, now, write_json, write_text


def _intro(title: str, evidence: str = "POSTHOC_DERIVED") -> str:
    return (
        f"# {title}\n\nEvidence class: `{evidence}`.\n\n{BOUNDARY}\n\n"
        "Source manifest: `artifacts/v3.3-analysis-supplement/"
        "SOURCE_EVIDENCE_MANIFEST.json`.\n\n"
    )


def _fmt(value: Any, digits: int = 4) -> str:
    return (
        "NA"
        if value is None or (isinstance(value, float) and not np.isfinite(value))
        else f"{value:.{digits}f}"
        if isinstance(value, float)
        else str(value)
    )


def mechanism_classification(
    global_: dict[str, Any], core: dict[str, pd.DataFrame], dependence: dict[str, pd.DataFrame]
) -> dict[str, Any]:
    task = core["slices"][core["slices"].dimension == "task_family"].dropna(subset=["spearman"])
    zero = core["slices"][(core["slices"].dimension == "same_task_zero_vs_yes")].set_index("value")
    material = (
        core["material"].iloc[(core["material"].threshold - 0.005).abs().argsort()[:1]].iloc[0]
    )
    curvature_rho = dependence.get("curvature_association")
    graph = dependence["graph"]
    selected: list[str] = []
    evidence: list[dict[str, Any]] = []
    if task.spearman.max() - task.spearman.min() >= 0.25:
        selected.append("B_SLICE_CONCENTRATED_INSTABILITY")
        evidence.append(
            {
                "mechanism": "B",
                "support": f"task rho range {task.spearman.min():.3f} to {task.spearman.max():.3f}",
                "contrary": "every task contains both utility signs",
                "n": "48 per task",
                "uncertainty": "descriptive 5000-resample intervals",
            }
        )
    if (
        len(zero) == 2
        and abs(float(zero.loc["zero"].spearman) - float(zero.loc["at_least_one"].spearman)) >= 0.10
    ):
        selected.append("C_NEIGHBORHOOD_COMPOSITION_INSTABILITY")
        evidence.append(
            {
                "mechanism": "C",
                "support": f"zero vs >=1 same-task-neighbor rho {_fmt(float(zero.loc['zero'].spearman))} vs {_fmt(float(zero.loc['at_least_one'].spearman))}",
                "contrary": "neighborhood assignment is structurally linked to task and exclusions",
                "n": f"{int(zero.loc['zero'].n)} and {int(zero.loc['at_least_one'].n)}",
                "uncertainty": "nonrandom post-hoc comparison",
            }
        )
    if float(material.spearman) - float(global_["spearman"]) >= 0.10:
        selected.append("D_NEAR_ZERO_INSTABILITY")
        evidence.append(
            {
                "mechanism": "D",
                "support": f"rho at 0.005 exclusion {_fmt(float(material.spearman))} vs full {_fmt(global_['spearman'])}",
                "contrary": f"retains only {int(material.retained_n)} candidates and threshold is post-hoc",
                "n": int(material.retained_n),
                "uncertainty": "threshold curve, not gate replacement",
            }
        )
    if curvature_rho is not None and abs(curvature_rho) >= 0.20:
        selected.append("A_GLOBAL_NONLINEARITY")
        evidence.append(
            {
                "mechanism": "A",
                "support": f"absolute curvature versus rank shift rho {_fmt(curvature_rho)}",
                "contrary": "only two eta scales; curvature is a finite-difference diagnostic",
                "n": 384,
                "uncertainty": "continuous response not identified",
            }
        )
    se_ratio = graph["two_way_vs_conventional_se_ratio"]
    if se_ratio["material_median_change_25_percent"]:
        selected.append("F_SHARED_NEIGHBOR_DEPENDENCE")
        evidence.append(
            {
                "mechanism": "F",
                "support": f"median two-way/conventional SE ratio {_fmt(se_ratio['median'])}; {graph['unique_neighbor_nodes']} unique neighbors for {graph['edges']} edges",
                "contrary": "cluster adjustment does not identify bias or explain candidate-level ranks",
                "n": graph["edges"],
                "uncertainty": "two-way clustered pair inference used",
            }
        )
    if len(selected) != 1:
        selected.append("G_MIXED_NO_SINGLE_SIMPLE_MECHANISM")
    return {
        **identity(),
        "timestamp": now(),
        "selected": selected,
        "evidence": evidence,
        "claim_limit": "Localization is post-hoc and cannot revise CP02 or establish causal mechanisms.",
    }


def write_reports(
    global_: dict[str, Any],
    core: dict[str, pd.DataFrame],
    dependence_bundle: dict[str, Any],
    modeling: dict[str, pd.DataFrame],
    figure_hashes: dict[str, str],
) -> dict[str, Any]:
    REPORT.mkdir(parents=True, exist_ok=True)
    dependence = dependence_bundle["tables"]
    dependence["graph"] = dependence_bundle["summary"]["graph"]
    dependence["curvature_association"] = dependence_bundle["summary"]["global_curvature"][
        "spearman_abs_curvature_rank_shift"
    ]
    mechanisms = mechanism_classification(global_, core, dependence)
    write_json(ART / "MECHANISM_CLASSIFICATION.json", mechanisms)
    tasks = core["slices"][core["slices"].dimension == "task_family"].sort_values("spearman")
    difficulties = core["slices"][core["slices"].dimension == "difficulty"].sort_values("spearman")
    strongest_task = tasks.iloc[0]
    best_task = tasks.iloc[-1]
    strongest_diff = difficulties.iloc[0]
    best_diff = difficulties.iloc[-1]
    td = core["task_diff"].dropna(subset=["spearman"])
    td_low = td.loc[td.spearman.idxmin()]
    td_high = td.loc[td.spearman.idxmax()]
    trans = core["transitions"]
    ph = int(trans[(trans["from"] == "positive") & (trans["to"] == "harmful")]["count"].iloc[0])
    hp = int(trans[(trans["from"] == "harmful") & (trans["to"] == "positive")]["count"].iloc[0])
    material = core["material"]
    row005 = material.iloc[(material.threshold - 0.005).abs().argsort()[:1]].iloc[0]
    stability = dependence["stability"].set_index("component")
    leave = core["leave_slice"][core["leave_slice"].dimension == "task_family"]
    leave_max = leave.loc[leave.delta_from_full_rho.abs().idxmax()]
    proxy = modeling["proxies"][modeling["proxies"].dimension == "overall"].copy()
    proxy["abs_rho"] = proxy.spearman_u_reference.abs()
    proxy_best = proxy.loc[proxy.abs_rho.idxmax()]
    test = modeling["models"][
        (modeling["models"].split == "test_once") & (modeling["models"].selected)
    ]
    auto = modeling["automatic"][modeling["automatic"].test_evaluated_once].sort_values(
        "bh_fdr_adjusted_p", na_position="last"
    )
    ledger = modeling["ledger"]
    executive = (
        _intro("V3.3 Advanced Analysis Supplement — executive summary")
        + f"""The reconstructed global result is Spearman {_fmt(global_["spearman"], 6)}, Kendall tau-b {_fmt(global_["kendall_tau_b"], 6)}, and sign agreement {_fmt(global_["sign_agreement"], 6)} across 384 candidates. The point estimate missed the frozen threshold by approximately 0.01304. The strongest low-stability task is {strongest_task.value} (rho {_fmt(strongest_task.spearman)}, N={int(strongest_task.n)}); the highest is {best_task.value} (rho {_fmt(best_task.spearman)}, N={int(best_task.n)}).

The evidence supports a mixed mechanism classification: {", ".join(mechanisms["selected"])}. This is localization, not a revised gate. There were {ph} positive-to-harmful and {hp} harmful-to-positive material transitions. At the post-hoc 0.005 exclusion threshold, rho is {_fmt(float(row005.spearman))} with N={int(row005.retained_n)}; this curve is sensitivity analysis and cannot replace the 0.001 definition or 0.50 gate.

No new scientific GPU work, model inference, training, KD, OPD, oracle, learned V3.3 gate, downstream method, or protected-data operation occurred.
"""
    )
    write_text(REPORT / "EXECUTIVE_SUMMARY.md", executive)
    advanced = (
        _intro("V3.3 Advanced Analysis Supplement — advanced analysis report")
        + f"""## Reconstruction

Raw JSONL, archived Parquet and archived DuckDB are exactly equal for all 384 ordered candidates. The supplement reconstructs 384 candidate rows and 6,144 candidate-neighbor-scale rows; pair means reproduce every stored utility to <=1e-12. All 9,000 development image hashes, 384 mappings, 13 frozen-source hashes, three historical tags, and the V3.3 local release replayed.

## Global result

	Spearman={_fmt(global_["spearman"], 8)}, Kendall tau-b={_fmt(global_["kendall_tau_b"], 8)}, Pearson magnitude diagnostic={_fmt(global_["pearson_magnitude_diagnostic"], 8)}, sign agreement={_fmt(global_["sign_agreement"], 8)}. Material states at eta 0.02 are 177 positive, 188 harmful, and 19 neutral. The archived 2,000-resample candidate interval is [{_fmt(global_["archived_candidate_bootstrap_95_interval"][0])}, {_fmt(global_["archived_candidate_bootstrap_95_interval"][1])}]. The new task-stratified 5,000-resample descriptive interval is [{_fmt(global_["task_stratified_bootstrap_95_interval"][0])}, {_fmt(global_["task_stratified_bootstrap_95_interval"][1])}]; permutation p={_fmt(global_["permutation_two_sided_p"])}. None is confirmatory for CP02.

## Mechanism review

{json.dumps(mechanisms, indent=2)}

Gate split and layout are structurally confounded. Shared neighborhoods invalidate naive candidate-independence assumptions for pair outcomes; two-way clustered regression is therefore primary for pair coefficients. Only two eta scales exist, so curvature is an algebraic finite-difference diagnostic, not a fitted response function. See the focused reports and machine-readable ledger for complete favorable, unfavorable, low-N, and multiplicity-adjusted results.

MAD robust scores, untrimmed, 1/99-percent winsorized, and extreme-case-excluded sensitivity results are retained. No outlier was removed from the primary reconstruction.
"""
    )
    write_text(REPORT / "ADVANCED_ANALYSIS_REPORT.md", advanced)
    write_text(
        REPORT / "SLICE_ANALYSIS.md",
        _intro("Slice analysis")
        + f"""Task rho ranges from {strongest_task.value}={_fmt(strongest_task.spearman)} to {best_task.value}={_fmt(best_task.spearman)} (N=48 each). Difficulty ranges from {strongest_diff.value}={_fmt(strongest_diff.spearman)} to {best_diff.value}={_fmt(best_diff.spearman)}. Task x difficulty spans {td_low.task_family}/{td_low.difficulty}={_fmt(td_low.spearman)} to {td_high.task_family}/{td_high.difficulty}={_fmt(td_high.spearman)}; cells have N={int(td_low.n)} and are `LOW_N`, so they are descriptive. Layout and gate split are not independently interpretable because the archive confounds them. Every slice, transition, and 5,000-resample eligible interval is retained in `SLICE_METRICS.csv` and `TASK_DIFFICULTY_METRICS.csv`.
""",
    )
    write_text(
        REPORT / "RANK_STABILITY_ANALYSIS.md",
        _intro("Rank stability analysis")
        + f"""Top/bottom selection was evaluated at every pre-specified fraction (5, 10, 20, 25, 33, 50 percent). No fraction was selected as a replacement gate. The largest task-removal influence is removing {leave_max.removed_slice}: rho becomes {_fmt(leave_max.rho_without_slice)}, delta {_fmt(leave_max.delta_from_full_rho)}. Exact leave-one-candidate-out values and all top-20 rank/influence cases are retained. The frozen aggregate CP02 gate remains failed. Leave-one-slice-out and leave-one-candidate-out analyses are post-hoc localization diagnostics, not revised gates.
""",
    )
    write_text(
        REPORT / "SIGN_FLIP_ANALYSIS.md",
        _intro("Sign-transition analysis")
        + f"""At frozen material threshold 0.001, positive-to-harmful count is {ph} and harmful-to-positive count is {hp}; these cohorts remain separate. Cohort task/difficulty distributions, correctness rates, numeric means, and standardized effects versus all other candidates are in `SIGN_TRANSITION_COHORTS.csv`. Strict zero-crossing sign flips used as explanatory-model target C are distinct from material-state transitions.
""",
    )
    write_text(
        REPORT / "CURVATURE_ANALYSIS.md",
        _intro("Finite-difference curvature analysis")
        + f"""The two-scale residual u(0.02)-2u(0.01) has mean {_fmt(dependence_bundle["summary"]["global_curvature"]["mean_residual"], 6)} and median absolute value {_fmt(dependence_bundle["summary"]["global_curvature"]["median_abs_residual"], 6)}. Its absolute value associates with absolute rank shift at Spearman {_fmt(dependence_bundle["summary"]["global_curvature"]["spearman_abs_curvature_rank_shift"])}. These values diagnose departure from linear scaling between two observations only. They do not identify a continuous utility-response function or a causal mechanism.
""",
    )
    write_text(
        REPORT / "SAME_VS_CROSS_TASK_ANALYSIS.md",
        _intro("Same-task versus cross-task transfer")
        + f"""Same-task components exist for {int(stability.loc["same_task"].candidate_n)} candidates and have rho {_fmt(float(stability.loc["same_task"].spearman))}, Kendall {_fmt(float(stability.loc["same_task"].kendall_tau_b))}, sign agreement {_fmt(float(stability.loc["same_task"].sign_agreement))}. Cross-task components exist for {int(stability.loc["cross_task"].candidate_n)} candidates and have rho {_fmt(float(stability.loc["cross_task"].spearman))}, Kendall {_fmt(float(stability.loc["cross_task"].kendall_tau_b))}, sign agreement {_fmt(float(stability.loc["cross_task"].sign_agreement))}. No same-task value is imputed for the 232 zero-same-task candidates. Candidate-task x neighbor-task and difficulty transfer matrices retain pair counts and both eta responses.
""",
    )
    graph = dependence_bundle["summary"]["graph"]
    write_text(
        REPORT / "DEPENDENCE_ANALYSIS.md",
        _intro("Shared-neighbor dependence analysis")
        + f"""The bipartite graph has {graph["candidate_nodes"]} candidate nodes, {graph["unique_neighbor_nodes"]} neighbor nodes, {graph["edges"]} edges, maximum neighbor reuse {graph["maximum_reuse"]}, and {graph["connected_components"]} connected components with largest size {graph["component_sizes"][0]}. Component bootstrap informative: {graph["component_bootstrap_informative"]} ({graph["component_bootstrap_reason"]}). All {graph["candidate_pair_count"]} candidate-pair Jaccards are retained: {graph["overlapping_candidate_pairs"]} have nonzero overlap and {graph["zero_overlap_candidate_pairs"]} have zero overlap. The median two-way-clustered/conventional SE ratio is {_fmt(graph["two_way_vs_conventional_se_ratio"]["median"])}, with range [{_fmt(graph["two_way_vs_conventional_se_ratio"]["minimum"])}, {_fmt(graph["two_way_vs_conventional_se_ratio"]["maximum"])}] across {graph["two_way_vs_conventional_se_ratio"]["terms"]} terms. Pair regressions use candidate and neighbor two-way clustered covariance; coefficients are explanatory, not causal treatment effects.
""",
    )
    write_text(
        REPORT / "PROXY_DIAGNOSTICS.md",
        _intro("Proxy diagnostics")
        + f"""The largest absolute overall Spearman with reference utility is {proxy_best.proxy}: {_fmt(proxy_best.spearman_u_reference)} (N=384). All raw-orientation harmful AUROC/AUPRC, median-threshold diagnostics, curvature associations, rank-shift associations, and task/difficulty/neighborhood/correctness slices are reported. Direct utility remains the scientific truth target; no proxy replaces it.
""",
    )
    model_lines = "\n".join(
        f"- {r.target}: selected {r.model}; "
        + (
            f"RMSE {_fmt(r.rmse)}, R2 {_fmt(r.r2)}, rho {_fmt(r.spearman)}"
            if r.kind == "regression"
            else f"AUROC {_fmt(r.auroc)}, AUPRC {_fmt(r.auprc)}, balanced accuracy {_fmt(r.balanced_accuracy)}"
        )
        + f"; above-null criterion={r.meaningfully_above_null}."
        for _, r in test.iterrows()
    )
    surviving_auto = auto[auto.test_evaluated_once & (auto.bh_fdr_adjusted_p <= 0.05)]
    auto_line = (
        "No automatically discovered rule survived as an adjusted test association."
        if surviving_auto.empty
        else f"Lowest adjusted surviving rule: {surviving_auto.iloc[0].rule}, target {surviving_auto.iloc[0].target}, test N={surviving_auto.iloc[0].test_n}, BH p={_fmt(surviving_auto.iloc[0].bh_fdr_adjusted_p)}."
    )
    write_text(
        REPORT / "EXPLANATORY_MODEL_DIAGNOSTICS.md",
        _intro("Post-hoc explanatory-model diagnostics", "POSTHOC_EXPLORATORY_MODEL")
        + f"""Models use the archived 256/64/64 split. Three bounded families were fit on train, selected once on calibration, and only the selected model was evaluated on test. They are not deployable V3.3 gates and cannot be used for V3.3 training.

{model_lines}

Permutation importance is emitted only for the pre-specified above-null rule. Feature correlations, shared neighborhoods, fixed-base labels, and layout/split confounding prevent causal or deployment interpretation. {auto_line} Automatic rules use depth <=2 (within the maximum 3), no identifiers or answers, and are exploratory.
""",
    )
    write_text(
        REPORT / "MULTIPLE_TESTING_REPORT.md",
        _intro("Multiple-testing report")
        + f"""The core explanatory family uses Holm adjustment; exploratory proxy and automatic-slice tests use Benjamini-Hochberg FDR. The ledger contains {len(ledger)} tests and {int(ledger.reject_adjusted_0_05.sum())} adjusted rejections at 0.05. Raw p, adjusted p, effect size, and N are retained. No post-hoc significance establishes that original V3.3 CP02 should have passed.
""",
    )
    proposals = [
        (
            "A. Three or more predeclared eta scales",
            "two-scale curvature and rank shifts",
            "utility rank stability follows a reproducible response shape",
            "same candidates at >=3 fixed eta values across states",
            "high: repeated held-out scoring",
            "extra scales may add numerical and multiple-testing noise",
            "predeclare monotonicity/shape reliability and cross-state rank thresholds",
        ),
        (
            "B. Curvature-aware utility",
            "finite-difference residuals",
            "utility plus local curvature predicts multi-step actionability",
            "three-plus scales and downstream development-only oracle labels",
            "high",
            "curvature at one base state may be stale",
            "fail unless curvature is reproducible and an oracle beats uniform training",
        ),
        (
            "C. Same-task-local neighborhoods",
            "232 candidates lacked same-task neighbors",
            "within-task consequence is more stable than heterogeneous transfer",
            "new templates/images sufficient for strict same-task disjoint neighborhoods",
            "medium-high",
            "task locality may sacrifice global transfer relevance",
            "require coverage, leak audits, and better cross-scale stability before oracle",
        ),
        (
            "D. Multiple neighborhood ensembles",
            "shared-neighbor reuse and neighborhood variance",
            "ensemble utility reduces mapping-specific noise",
            "multiple independently frozen disjoint H_i sets",
            "high",
            "ensembles may average away real heterogeneous transfer",
            "predeclare between-ensemble ICC and sign-consistency gates",
        ),
        (
            "E. Multiple bridge states",
            "one archived fixed state",
            "utility stability is state conditional",
            "several independently trained frozen bridge states",
            "high",
            "state and data-order effects confound utility",
            "require cross-state rank/sign reproducibility",
        ),
        (
            "F. Multi-step empirical utility",
            "one-step labels may not predict sequence effects",
            "bounded multi-step consequence is more actionable",
            "fixed update sequences and disjoint endpoints",
            "very high",
            "credit assignment and compute matching",
            "oracle must improve a predeclared downstream endpoint",
        ),
        (
            "G. State-conditional utility",
            "slice heterogeneity",
            "task/state features explain stable regimes",
            "multiple states and balanced task strata",
            "high",
            "post-hoc regime discovery overfits",
            "group-disjoint preregistered replication",
        ),
        (
            "H. Influence-integrated utility",
            "weak archived proxy associations",
            "influence structure complements direct consequence",
            "per-example gradients/influence approximations and direct labels",
            "high",
            "approximation error and tokenizer/model specificity",
            "must add held-out predictive value without replacing direct truth",
        ),
        (
            "I. Correctness/disagreement stratification",
            "teacher state and JSD diagnostics",
            "teacher state identifies nonlinear regimes",
            "balanced correctness/disagreement strata",
            "medium",
            "diagnostic correctness uses answer labels and is not deployable",
            "strata fixed before labels; stability replicated in every required stratum",
        ),
        (
            "J. Hierarchical task-aware modeling",
            "task and task x difficulty variation",
            "partial pooling separates task signal from noise",
            "larger group-balanced utility dataset",
            "medium",
            "hierarchical shrinkage can conceal failures",
            "minimum per-group reliability plus global out-of-group validation",
        ),
    ]
    implications = (
        _intro("V3.4 research implications")
        + "Do not start V3.4 from this document. Priority recommendations are A, C, and E because they directly address two-scale identification, missing same-task locality, and single-state external validity; they are chosen for diagnostic coverage, not for their chance of reversing V3.3.\n\n"
        + "\n\n".join(
            f"## {name}\n\n- Supplement evidence: {evidence}.\n- Scientific hypothesis: {hypothesis}.\n- Required data: {data}.\n- Required GPU compute: {gpu}.\n- Main confounder: {confounder}.\n- Recommended fail-closed gate: {gate}."
            for name, evidence, hypothesis, data, gpu, confounder, gate in proposals
        )
        + "\n"
    )
    write_text(REPORT / "V3_4_RESEARCH_IMPLICATIONS.md", implications)
    write_text(
        REPORT / "CLAIM_BOUNDARY.md",
        _intro("Claim boundary")
        + "The point estimate missed the frozen threshold by approximately 0.01304. V3.3 did not effectively pass. All supplement inference is post-hoc. No threshold, eta, label, neighborhood, V3.3 report, claim ledger, checkpoint, model state, or protected artifact was changed. Oracle M18, learned V3.3 gates, M19, M20, M21, and all downstream/protected stages remain unrun and unauthorized. Associations are not causal effects; models are explanatory diagnostics, not deployable gates.\n",
    )
    write_text(
        REPORT / "REPRODUCIBILITY.md",
        _intro("Supplement reproducibility")
        + """Run `/home/bjw-0/vlm-forge-heavy/venvs/vlmforge/bin/python -m vlmforge.v33_analysis.cli analyze` only in a fresh supplement namespace after source verification. Seed is 33034001; package versions and license hashes are in the source manifest. Authoritative candidate and pair Parquet/DuckDB live under the supplement heavy namespace; aggregate CSV tables, reports, source, tests, and figure hashes enter the local release. Source V3.3 evidence is read-only. No raw logits are loaded. Token decoding uses archived IDs and tokenizer only, with no model forward pass. Checkpoints AS-CP00--AS-CP05 are supplement-only. Three preserved, unreleased implementation/review attempts are recorded under `artifacts/v3.3-analysis-supplement-attempt-0{1,2,3}-failed/ATTEMPT_FAILURE.json`; they produced no released scientific conclusion and were superseded by fresh protocol identities and full replays.
""",
    )
    report_files = sorted(REPORT.glob("*.md"))
    result = {
        **identity(),
        "timestamp": now(),
        "reports": {p.name: str(p) for p in report_files},
        "figures": figure_hashes,
        "mechanism_classification": mechanisms,
    }
    write_json(ART / "REPORT_MANIFEST.json", result)
    return result
