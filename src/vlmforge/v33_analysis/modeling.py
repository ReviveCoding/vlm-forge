# mypy: disable-error-code=import-untyped

from __future__ import annotations

import itertools
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vlmforge.v33_analysis.analysis import persist
from vlmforge.v33_analysis.constants import ART, MATERIAL, SEED
from vlmforge.v33_analysis.io import checkpoint, identity, now, write_json
from vlmforge.v33_analysis.metrics import adjust_pvalues, safe_kendall, safe_spearman

NUMERIC_FEATURES = [
    "student_entropy",
    "student_teacher_jsd",
    "completion_length",
    "kd_loss",
    "kd_gradient_norm",
    "ground_truth_loss",
    "gradient_alignment",
    "same_task_neighbor_count",
    "mean_neighbor_reuse",
    "max_neighbor_reuse",
]
CATEGORICAL_FEATURES = ["task_family", "difficulty", "teacher_correct_diagnostic"]
PROXIES = [
    "student_entropy",
    "student_teacher_jsd",
    "gradient_alignment",
    "ground_truth_loss",
    "teacher_correct_diagnostic",
    "completion_length",
    "kd_loss",
    "kd_gradient_norm",
]


def _binary_metrics(y: pd.Series, score: npt.NDArray[np.float64]) -> dict[str, Any]:
    yv = y.astype(int).to_numpy()
    if len(np.unique(yv)) < 2:
        return {
            x: None for x in ["auroc", "auprc", "balanced_accuracy", "precision", "recall", "f1"]
        }
    auc = float(roc_auc_score(yv, score))
    oriented = score if auc >= 0.5 else -score
    prediction = oriented >= np.median(oriented)
    return {
        "auroc": auc,
        "auprc": float(average_precision_score(yv, score)),
        "orientation_for_threshold_metrics": "raw" if auc >= 0.5 else "negated",
        "balanced_accuracy": float(balanced_accuracy_score(yv, prediction)),
        "precision": float(precision_score(yv, prediction, zero_division=0)),
        "recall": float(recall_score(yv, prediction, zero_division=0)),
        "f1": float(f1_score(yv, prediction, zero_division=0)),
        "prevalence": float(yv.mean()),
        "threshold_rule": "oriented_global_median_posthoc_diagnostic",
    }


def proxy_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    high_curvature = frame.curvature_residual.abs() >= frame.curvature_residual.abs().quantile(0.75)
    targets = {
        "material_harmful": frame.u_reference <= -MATERIAL,
        "sign_flip": frame.sign_flip,
        "high_curvature": high_curvature,
    }
    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", frame)]
    for dimension in [
        "task_family",
        "difficulty",
        "same_task_neighbor_count",
        "teacher_correct_diagnostic",
    ]:
        groups.extend((dimension, str(value), group) for value, group in frame.groupby(dimension))
    for dimension, value, group in groups:
        for proxy in PROXIES:
            x = group[proxy].astype(float)
            base = {
                "dimension": dimension,
                "value": value,
                "proxy": proxy,
                "n": len(group),
                "spearman_u_reference": safe_spearman(x, group.u_reference)[0],
                "spearman_u_reference_raw_p": safe_spearman(x, group.u_reference)[1],
                "kendall_u_reference": safe_kendall(x, group.u_reference)[0],
                "association_curvature_spearman": safe_spearman(x, group.curvature_residual)[0],
                "association_absolute_rank_shift_spearman": safe_spearman(
                    x, group.absolute_rank_shift
                )[0],
            }
            for target_name, full_y in targets.items():
                metrics = _binary_metrics(
                    full_y.loc[group.index],
                    cast(npt.NDArray[np.float64], x.to_numpy(dtype=np.float64)),
                )
                for key, metric in metrics.items():
                    base[f"{target_name}_{key}"] = metric
            rows.append(base)
    return pd.DataFrame(rows)


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _regression_metrics(
    y: pd.Series, prediction: npt.NDArray[np.float64]
) -> dict[str, float | None]:
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(mean_squared_error(y, prediction) ** 0.5),
        "r2": float(r2_score(y, prediction)),
        "spearman": safe_spearman(y, prediction)[0],
    }


def _classification_metrics(
    y: pd.Series, probability: npt.NDArray[np.float64]
) -> dict[str, float | None]:
    prediction = probability >= 0.5
    if y.nunique() < 2:
        return {
            x: None for x in ["auroc", "auprc", "balanced_accuracy", "precision", "recall", "f1"]
        }
    return {
        "auroc": float(roc_auc_score(y, probability)),
        "auprc": float(average_precision_score(y, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
    }


def explanatory_models(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[frame.gate_split == "train"]
    calibration = frame[frame.gate_split == "calibration"]
    test = frame[frame.gate_split == "test"]
    if (len(train), len(calibration), len(test)) != (256, 64, 64):
        raise RuntimeError("Archived split identity mismatch")
    targets: dict[str, tuple[str, pd.Series]] = {
        "A_u_reference": ("regression", frame.u_reference),
        "B_material_harmful": ("classification", frame.u_reference <= -MATERIAL),
        "C_sign_flip": ("classification", frame.sign_flip),
        "D_absolute_rank_instability": ("regression", frame.absolute_rank_shift),
    }
    results: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for target_name, (kind, target) in targets.items():
        models: dict[str, Any]
        if kind == "regression":
            models = {
                "ridge": Ridge(alpha=1.0),
                "random_forest": RandomForestRegressor(
                    n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=SEED, n_jobs=8
                ),
                "small_mlp": MLPRegressor(
                    hidden_layer_sizes=(32,), alpha=0.1, max_iter=500, random_state=SEED
                ),
            }
        else:
            models = {
                "logistic": LogisticRegression(
                    C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED
                ),
                "random_forest": RandomForestClassifier(
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=8,
                ),
                "small_mlp": MLPClassifier(
                    hidden_layer_sizes=(32,), alpha=0.1, max_iter=500, random_state=SEED
                ),
            }
        fitted: dict[str, Pipeline] = {}
        cal_scores: dict[str, float] = {}
        for name, model in models.items():
            pipeline = Pipeline([("preprocess", _preprocessor()), ("model", model)])
            pipeline.fit(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES], target.loc[train.index])
            fitted[name] = pipeline
            if kind == "regression":
                prediction = pipeline.predict(calibration[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
                metrics = _regression_metrics(target.loc[calibration.index], prediction)
                calibration_rmse = metrics["rmse"]
                if calibration_rmse is None:
                    raise ValueError("Calibration RMSE is undefined")
                cal_scores[name] = -float(calibration_rmse)
            else:
                prediction = pipeline.predict_proba(
                    calibration[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
                )[:, 1]
                metrics = _classification_metrics(target.loc[calibration.index], prediction)
                cal_scores[name] = float(metrics["auprc"] or -1)
            results.append(
                {
                    "target": target_name,
                    "kind": kind,
                    "model": name,
                    "split": "calibration",
                    "selected": False,
                    **metrics,
                }
            )
        selected = max(cal_scores, key=lambda name: cal_scores[name])
        for record in results:
            if record["target"] == target_name and record["model"] == selected:
                record["selected"] = True
        model = fitted[selected]
        y_test = target.loc[test.index]
        if kind == "regression":
            prediction = model.predict(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
            metrics = _regression_metrics(y_test, prediction)
            null_prediction = np.repeat(target.loc[train.index].mean(), len(test))
            null = _regression_metrics(y_test, null_prediction)
            model_rmse, null_rmse = metrics["rmse"], null["rmse"]
            if model_rmse is None or null_rmse is None:
                raise ValueError("Test RMSE is undefined")
            meaningful = float(model_rmse) < 0.95 * float(null_rmse)
            scoring = "neg_root_mean_squared_error"
        else:
            prediction = model.predict_proba(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
            metrics = _classification_metrics(y_test, prediction)
            prevalence = float(target.loc[train.index].mean())
            null = _classification_metrics(y_test, np.repeat(prevalence, len(test)))
            meaningful = float(metrics["auprc"] or 0) > float(y_test.mean()) + 0.05
            scoring = "average_precision"
        results.append(
            {
                "target": target_name,
                "kind": kind,
                "model": selected,
                "split": "test_once",
                "selected": True,
                "meaningfully_above_null": meaningful,
                **metrics,
            }
        )
        for candidate_id, observed, predicted in zip(
            test.candidate_id, y_test, prediction, strict=True
        ):
            prediction_rows.append(
                {
                    "candidate_id": candidate_id,
                    "target": target_name,
                    "kind": kind,
                    "selected_model": selected,
                    "observed": float(observed),
                    "prediction": float(predicted),
                    "test_once": True,
                    "meaningfully_above_null": meaningful,
                }
            )
        results.append(
            {
                "target": target_name,
                "kind": kind,
                "model": "null_train_mean_or_prevalence",
                "split": "test_once",
                "selected": False,
                **null,
            }
        )
        if meaningful:
            imp = permutation_importance(
                model,
                test[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
                y_test,
                n_repeats=100,
                random_state=SEED,
                scoring=scoring,
                n_jobs=8,
            )
            for feature, mean, sd in zip(
                NUMERIC_FEATURES + CATEGORICAL_FEATURES,
                imp.importances_mean,
                imp.importances_std,
                strict=True,
            ):
                importance_rows.append(
                    {
                        "target": target_name,
                        "selected_model": selected,
                        "feature": feature,
                        "importance_mean": float(mean),
                        "importance_std": float(sd),
                        "test_n": len(test),
                    }
                )
    return (
        pd.DataFrame(results),
        pd.DataFrame(importance_rows),
        pd.DataFrame(prediction_rows),
    )


def _conditions(frame: pd.DataFrame) -> dict[str, list[Any]]:
    return {
        "task_family": sorted(frame.task_family.unique()),
        "difficulty": sorted(frame.difficulty.unique()),
        "same_task_neighbor_count": sorted(frame.same_task_neighbor_count.unique()),
        "teacher_correct_diagnostic": [False, True],
        "student_rollout_correct_diagnostic": [False, True],
        "jsd_bin": sorted(frame.jsd_bin.unique()),
        "entropy_bin": sorted(frame.entropy_bin.unique()),
        "gt_loss_bin": sorted(frame.gt_loss_bin.unique()),
        "gradient_alignment_bin": sorted(frame.gradient_alignment_bin.unique()),
        "completion_length_bin": sorted(frame.completion_length_bin.unique()),
    }


def automatic_slices(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    for source, target in [
        ("student_teacher_jsd", "jsd_bin"),
        ("student_entropy", "entropy_bin"),
        ("ground_truth_loss", "gt_loss_bin"),
        ("gradient_alignment", "gradient_alignment_bin"),
        ("completion_length", "completion_length_bin"),
    ]:
        data[target] = pd.qcut(data[source], 4, duplicates="drop").astype(str)
    instability_cut = float(data.absolute_rank_shift.quantile(0.75))
    curvature_cut = float(data.curvature_residual.abs().quantile(0.75))
    targets = {
        "low_rank_stability": data.absolute_rank_shift >= instability_cut,
        "sign_flip": data.sign_flip,
        "material_harmful": data.u_reference <= -MATERIAL,
        "high_curvature": data.curvature_residual.abs() >= curvature_cut,
    }
    train, cal, test = [data[data.gate_split == x] for x in ["train", "calibration", "test"]]
    levels = _conditions(data)
    rules: list[tuple[tuple[str, Any], ...]] = [
        ((k, v),) for k, values in levels.items() for v in values
    ]
    for a, b in itertools.combinations(levels, 2):
        rules.extend(((a, va), (b, vb)) for va in levels[a] for vb in levels[b])
    records: list[dict[str, Any]] = []
    for target_name, y in targets.items():
        candidates = []
        train_base = float(y.loc[train.index].mean())
        for rule in rules:
            mask = pd.Series(True, index=data.index)
            for key, value in rule:
                mask &= data[key] == value
            if int(mask.sum()) < 20 or int(mask.loc[train.index].sum()) < 10:
                continue
            train_rate = float(y[mask & (data.gate_split == "train")].mean())
            candidates.append((abs(train_rate - train_base), rule, mask, train_rate - train_base))
        candidates.sort(key=lambda x: (-x[0], str(x[1])))
        screened = 0
        for _, rule, mask, direction in candidates[:20]:
            cal_mask = mask & (data.gate_split == "calibration")
            if cal_mask.sum() < 3:
                continue
            cal_rate = float(y[cal_mask].mean())
            cal_base = float(y.loc[cal.index].mean())
            if (cal_rate - cal_base) * direction <= 0:
                continue
            selected = screened < 5
            screened += 1
            test_mask = mask & (data.gate_split == "test")
            table = [
                [int((y & test_mask).sum()), int((~y & test_mask).sum())],
                [
                    int((y & ~test_mask & (data.gate_split == "test")).sum()),
                    int((~y & ~test_mask & (data.gate_split == "test")).sum()),
                ],
            ]
            p = float(stats.fisher_exact(table).pvalue) if selected and test_mask.sum() else None
            records.append(
                {
                    "target": target_name,
                    "rule": " AND ".join(f"{k}={v}" for k, v in rule),
                    "depth": len(rule),
                    "full_n": int(mask.sum()),
                    "train_n": int(mask.loc[train.index].sum()),
                    "train_rate": float(y[mask & (data.gate_split == "train")].mean()),
                    "calibration_n": int(cal_mask.sum()),
                    "calibration_rate": cal_rate,
                    "selected_after_calibration": selected,
                    "test_evaluated_once": selected,
                    "test_n": int(test_mask.sum()) if selected else None,
                    "test_rate": float(y[test_mask].mean())
                    if selected and test_mask.sum()
                    else None,
                    "test_baseline_rate": float(y.loc[test.index].mean()) if selected else None,
                    "test_raw_p": p,
                }
            )
            if screened >= 5:
                break
    result = pd.DataFrame(records)
    valid = result.test_raw_p.notna()
    result.loc[valid, "bh_fdr_adjusted_p"] = adjust_pvalues(
        result.loc[valid, "test_raw_p"].astype(float).tolist(), "fdr_bh"
    )
    return result


def multiple_testing(
    slices: pd.DataFrame, regressions: pd.DataFrame, proxies: pd.DataFrame, automatic: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    core_dimensions = {
        "task_family",
        "difficulty",
        "same_task_neighbor_count",
        "same_task_zero_vs_yes",
        "same_task_four_vs_less",
        "teacher_correct_diagnostic",
    }
    for _, r in slices[
        slices.dimension.isin(core_dimensions) & slices.spearman_raw_p.notna()
    ].iterrows():
        rows.append(
            {
                "family": "CORE_EXPLANATORY",
                "source": "slice_spearman",
                "test": r["slice"],
                "raw_p": float(r.spearman_raw_p),
                "effect_size": r.spearman,
                "n": int(r.n),
            }
        )
    for _, r in regressions[regressions.raw_p.notna()].iterrows():
        rows.append(
            {
                "family": "CORE_EXPLANATORY",
                "source": "pair_regression",
                "test": f"{r.model}:{r.term}",
                "raw_p": float(r.raw_p),
                "effect_size": r.effect_size_standardized_delta_ce,
                "n": int(r.n),
            }
        )
    for _, r in proxies[
        (proxies.dimension == "overall") & proxies.spearman_u_reference_raw_p.notna()
    ].iterrows():
        rows.append(
            {
                "family": "EXPLORATORY_DISCOVERY",
                "source": "proxy_association",
                "test": r.proxy,
                "raw_p": float(r.spearman_u_reference_raw_p),
                "effect_size": r.spearman_u_reference,
                "n": int(r.n),
            }
        )
    for _, r in automatic[automatic.test_raw_p.notna()].iterrows():
        rows.append(
            {
                "family": "EXPLORATORY_DISCOVERY",
                "source": "automatic_slice",
                "test": f"{r.target}:{r.rule}",
                "raw_p": float(r.test_raw_p),
                "effect_size": float(r.test_rate - r.test_baseline_rate),
                "n": int(r.test_n),
            }
        )
    ledger = pd.DataFrame(rows)
    ledger["adjustment"] = None
    ledger["adjusted_p"] = np.nan
    for family, method in [("CORE_EXPLANATORY", "holm"), ("EXPLORATORY_DISCOVERY", "fdr_bh")]:
        mask = ledger.family == family
        ledger.loc[mask, "adjustment"] = "Holm" if method == "holm" else "Benjamini-Hochberg FDR"
        ledger.loc[mask, "adjusted_p"] = adjust_pvalues(ledger.loc[mask, "raw_p"].tolist(), method)
    ledger["reject_adjusted_0_05"] = ledger.adjusted_p <= 0.05
    ledger["original_cp02_revision_allowed"] = False
    return ledger


def run_modeling(
    frame: pd.DataFrame, slices: pd.DataFrame, regressions: pd.DataFrame
) -> dict[str, Any]:
    proxies = proxy_diagnostics(frame)
    models, importance, predictions = explanatory_models(frame)
    automatic = automatic_slices(frame)
    ledger = multiple_testing(slices, regressions, proxies, automatic)
    records = {
        "PROXY_DIAGNOSTICS": persist("PROXY_DIAGNOSTICS", proxies),
        "EXPLANATORY_MODEL_RESULTS": persist(
            "EXPLANATORY_MODEL_RESULTS", models, "POSTHOC_EXPLORATORY_MODEL"
        ),
        "EXPLANATORY_MODEL_PERMUTATION_IMPORTANCE": persist(
            "EXPLANATORY_MODEL_PERMUTATION_IMPORTANCE",
            importance,
            "POSTHOC_EXPLORATORY_MODEL",
        ),
        "EXPLANATORY_MODEL_TEST_PREDICTIONS": persist(
            "EXPLANATORY_MODEL_TEST_PREDICTIONS",
            predictions,
            "POSTHOC_EXPLORATORY_MODEL",
        ),
        "AUTOMATIC_SLICE_RESULTS": persist(
            "AUTOMATIC_SLICE_RESULTS", automatic, "POSTHOC_EXPLORATORY_MODEL"
        ),
        "MULTIPLE_TESTING_LEDGER": persist(
            "MULTIPLE_TESTING_LEDGER", ledger, "POSTHOC_EXPLORATORY_MODEL"
        ),
    }
    summary = {
        **identity("POSTHOC_EXPLORATORY_MODEL"),
        "timestamp": now(),
        "tables": records,
        "test_results": models[models.split == "test_once"].to_dict("records"),
        "automatic_tested_rules": int(automatic.test_evaluated_once.sum()),
        "adjusted_rejections": ledger[ledger.reject_adjusted_0_05].to_dict("records"),
    }
    path = ART / "PROXY_EXPLANATORY_SUMMARY.json"
    write_json(path, summary)
    checkpoint(
        "AS-CP04_PROXY_EXPLANATORY_COMPLETE",
        {
            "proxy_diagnostics": True,
            "bounded_models": True,
            "automatic_slice_discovery": True,
            "multiple_testing_ledger": True,
        },
        [path, *[__import__("pathlib").Path(x["csv"]) for x in records.values()]],
    )
    return {
        "summary": summary,
        "tables": {
            "proxies": proxies,
            "models": models,
            "importance": importance,
            "predictions": predictions,
            "automatic": automatic,
            "ledger": ledger,
        },
    }
