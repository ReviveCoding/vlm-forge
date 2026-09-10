# mypy: disable-error-code=import-untyped
from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vlmforge.v34_analysis.metrics import safe_spearman

NUMERIC = [
    "eta_requested",
    "student_entropy",
    "teacher_entropy",
    "student_margin",
    "teacher_margin",
    "student_teacher_jsd",
    "kd_loss",
    "gradient_norm",
    "completion_length",
]
CATEGORICAL = ["task_family", "difficulty"]


def _pipeline(family: str, classification: bool, columns: list[str]) -> Pipeline:
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL + ["state_id"] if c in columns]
    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
    )
    if classification:
        estimator: Any = (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=34034001)
            if family == "linear"
            else GradientBoostingClassifier(random_state=34034001, max_depth=2, n_estimators=100)
            if family == "boosting"
            else RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=34034001,
                n_jobs=1,
            )
        )
    else:
        estimator = (
            Ridge(alpha=10.0)
            if family == "linear"
            else GradientBoostingRegressor(
                random_state=34034001, max_depth=2, n_estimators=100, loss="huber"
            )
            if family == "boosting"
            else RandomForestRegressor(
                n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=34034001, n_jobs=1
            )
        )
    return Pipeline([("features", transformer), ("model", estimator)])


def _metrics(
    y: npt.NDArray[np.float64], pred: npt.NDArray[np.float64], classification: bool
) -> dict[str, float | None]:
    if classification:
        label = (pred >= 0.5).astype(int)
        return {
            "auroc": float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else None,
            "auprc": float(average_precision_score(y, pred)) if len(np.unique(y)) == 2 else None,
            "balanced_accuracy": float(balanced_accuracy_score(y, label)),
            "precision": float(precision_score(y, label, zero_division=0)),
            "recall": float(recall_score(y, label, zero_division=0)),
            "f1": float(f1_score(y, label, zero_division=0)),
        }
    rho, _ = safe_spearman(y, pred)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "spearman": rho,
    }


def build_targets(
    cell: pd.DataFrame, sensitivity: pd.DataFrame, curves: pd.DataFrame, best: pd.DataFrame
) -> dict[str, tuple[pd.DataFrame, str, bool]]:
    base = cell.copy()
    targets: dict[str, tuple[pd.DataFrame, str, bool]] = {
        "A_cell_utility": (base, "utility_local", False)
    }
    candidate_features = cell.groupby(
        ["cohort", "candidate_id", "task_family", "difficulty"], as_index=False
    ).agg(**{feature: (feature, "mean") for feature in NUMERIC if feature != "eta_requested"})
    sens = sensitivity.copy()
    cut = float(sens[sens.cohort == "development"].ssi_mean_range.quantile(0.75))
    sens["high_sensitivity"] = (sens.ssi_mean_range >= cut).astype(int)
    candidate = candidate_features.merge(
        sens, on=["cohort", "candidate_id", "task_family", "difficulty"]
    )
    candidate["material_sign_disagreement"] = (candidate.material_disagreement_rate > 0).astype(int)
    targets["B_candidate_SSI"] = (candidate, "ssi_mean_range", False)
    targets["C_material_disagreement"] = (candidate, "material_sign_disagreement", True)
    # Regime disagreement and best-eta instability are reconstructed from per-state labels.
    curve_group = (
        curves.groupby(["cohort", "candidate_id"])
        .curve_shape.nunique()
        .rename("regime_disagreement")
        .reset_index()
    )
    curve_group["regime_disagreement"] = (curve_group.regime_disagreement > 1).astype(int)
    best_group = (
        best.groupby(["cohort", "candidate_id"])
        .exact_best_eta.nunique()
        .rename("best_eta_instability")
        .reset_index()
    )
    best_group["best_eta_instability"] = (best_group.best_eta_instability > 1).astype(int)
    candidate = candidate.merge(curve_group, on=["cohort", "candidate_id"]).merge(
        best_group, on=["cohort", "candidate_id"]
    )
    targets["D_regime_disagreement"] = (candidate, "regime_disagreement", True)
    targets["E_best_eta_instability"] = (candidate, "best_eta_instability", True)
    targets["F_high_state_sensitivity"] = (candidate, "high_sensitivity", True)
    return targets


def explanatory_models(
    cell: pd.DataFrame, sensitivity: pd.DataFrame, curves: pd.DataFrame, best: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    importances: list[dict[str, Any]] = []
    targets = build_targets(cell, sensitivity, curves, best)
    for target_name, (frame, target, classification) in targets.items():
        dev, rep = (
            frame[frame.cohort == "development"].copy(),
            frame[frame.cohort == "sealed_replication"].copy(),
        )
        for conditioned in (False, True):
            columns = [
                c
                for c in CATEGORICAL + NUMERIC + (["state_id"] if conditioned else [])
                if c in frame
            ]
            if not columns:
                continue
            for family in ("linear", "boosting", "random_forest"):
                model = _pipeline(family, classification, columns)
                groups = dev.candidate_id.to_numpy()
                folds = GroupKFold(n_splits=5)
                cv_pred = np.zeros(len(dev), dtype=float)
                for train, test in folds.split(dev, dev[target], groups):
                    model.fit(dev.iloc[train][columns], dev.iloc[train][target])
                    cv_pred[test] = (
                        model.predict_proba(dev.iloc[test][columns])[:, 1]
                        if classification
                        else model.predict(dev.iloc[test][columns])
                    )
                cv_metrics = _metrics(dev[target].to_numpy(), cv_pred, classification)
                model.fit(dev[columns], dev[target])
                rep_pred = (
                    model.predict_proba(rep[columns])[:, 1]
                    if classification
                    else model.predict(rep[columns])
                )
                rep_metrics = _metrics(rep[target].to_numpy(), rep_pred, classification)
                null = float(dev[target].mean())
                null_pred = np.repeat(null, len(rep))
                null_metrics = _metrics(rep[target].to_numpy(), null_pred, classification)
                primary_name = "auroc" if classification else "r2"
                primary = rep_metrics[primary_name]
                beats_null = bool(
                    primary is not None and (primary > 0.55 if classification else primary > 0)
                )
                results.append(
                    {
                        "target": target_name,
                        "family": family,
                        "state_conditioned": conditioned,
                        "configs_for_target": 6,
                        "development_grouped_cv": True,
                        "replication_evaluations": 1,
                        "development_metrics": str(cv_metrics),
                        "replication_metrics": str(rep_metrics),
                        "null_metrics": str(null_metrics),
                        "replication_primary_metric_name": primary_name,
                        "replication_primary_metric": primary,
                        "beats_frozen_null_criterion": beats_null,
                        "n_development": len(dev),
                        "n_replication": len(rep),
                        "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                    }
                )
                predictions.extend(
                    {
                        "target": target_name,
                        "family": family,
                        "state_conditioned": conditioned,
                        "candidate_id": cid,
                        "observed": obs,
                        "prediction": prediction,
                        "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                    }
                    for cid, obs, prediction in zip(
                        rep.candidate_id, rep[target], rep_pred, strict=True
                    )
                )
                if beats_null:
                    scoring = "roc_auc" if classification else "neg_mean_absolute_error"
                    pi = permutation_importance(
                        model,
                        rep[columns],
                        rep[target],
                        n_repeats=20,
                        random_state=34034001,
                        scoring=scoring,
                    )
                    for feature, mean, sd in zip(
                        columns, pi.importances_mean, pi.importances_std, strict=True
                    ):
                        importances.append(
                            {
                                "target": target_name,
                                "family": family,
                                "state_conditioned": conditioned,
                                "feature": feature,
                                "importance_mean": mean,
                                "importance_sd": sd,
                                "held_out_replication": True,
                                "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                            }
                        )
    return pd.DataFrame(results), pd.DataFrame(predictions), pd.DataFrame(importances)


def generalization(cell: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = CATEGORICAL + NUMERIC
    dev = cell[cell.cohort == "development"].copy()
    state_rows = []
    for held in sorted(dev.state_id.unique()):
        train, test = dev[dev.state_id != held], dev[dev.state_id == held]
        for family in ("linear", "boosting"):
            model = _pipeline(family, False, columns)
            model.fit(train[columns], train.utility_local)
            pred = model.predict(test[columns])
            metric = _metrics(test.utility_local.to_numpy(), pred, False)
            state_rows.append(
                {
                    "held_out_state": held,
                    "family": family,
                    "n_train": len(train),
                    "n_test": len(test),
                    "primary_metric": metric["spearman"],
                    **metric,
                    "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                }
            )
    task_rows = []
    for held in sorted(dev.task_family.unique()):
        train, test = dev[dev.task_family != held], dev[dev.task_family == held]
        for family in ("linear", "boosting"):
            model = _pipeline(family, False, columns)
            model.fit(train[columns], train.utility_local)
            pred = model.predict(test[columns])
            metric = _metrics(test.utility_local.to_numpy(), pred, False)
            task_rows.append(
                {
                    "held_out_task": held,
                    "family": family,
                    "n_train": len(train),
                    "n_test": len(test),
                    "primary_metric": metric["spearman"],
                    **metric,
                    "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                }
            )
    return pd.DataFrame(state_rows), pd.DataFrame(task_rows)


def automatic_slices(sensitivity: pd.DataFrame, rollout: pd.DataFrame) -> pd.DataFrame:
    frame = rollout.merge(
        sensitivity[["cohort", "candidate_id", "difficulty", "sensitivity_quartile"]],
        on=["cohort", "candidate_id"],
        how="left",
    )
    frame["sign_disagreement"] = (frame.curve_sign_agreement < 1).astype(int)
    frame["large_utility_disagreement"] = (
        frame.curve_utility_mae
        >= frame[frame.cohort == "development"].curve_utility_mae.quantile(0.75)
    ).astype(int)
    targets = ("sign_disagreement", "large_utility_disagreement")
    features = (
        "task_family",
        "difficulty",
        "left_state",
        "right_state",
        "rollout_relation",
        "sensitivity_quartile",
    )
    rows = []
    dev, rep = frame[frame.cohort == "development"], frame[frame.cohort == "sealed_replication"]
    for target in targets:
        candidates = []
        base = float(dev[target].mean())
        for feature in features:
            for value, group in dev.groupby(feature):
                if len(group) < 24:
                    continue
                test = stats.binomtest(
                    int(group[target].sum()), len(group), base if 0 < base < 1 else 0.5
                )
                candidates.append(
                    (
                        abs(float(group[target].mean()) - base),
                        feature,
                        value,
                        len(group),
                        float(group[target].mean()),
                        float(test.pvalue),
                    )
                )
        for rank, item in enumerate(sorted(candidates, reverse=True)[:10], 1):
            effect, feature, value, n, rate, p = item
            rg = rep[rep[feature] == value]
            rows.append(
                {
                    "target": target,
                    "rule_rank": rank,
                    "rule_depth": 1,
                    "feature": feature,
                    "value": str(value),
                    "development_n": n,
                    "development_rate": rate,
                    "development_base_rate": base,
                    "effect": effect,
                    "raw_p": p,
                    "replication_n": len(rg),
                    "replication_rate": float(rg[target].mean()) if len(rg) else None,
                    "evidence_class": "POSTHOC_EXPLORATORY_MODEL",
                }
            )
    result = pd.DataFrame(rows)
    if len(result):
        from vlmforge.v34_analysis.metrics import adjust_pvalues

        result["bh_fdr"] = adjust_pvalues(result.raw_p.tolist(), "fdr_bh")
    return result
