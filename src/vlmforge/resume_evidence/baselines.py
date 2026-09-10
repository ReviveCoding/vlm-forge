# ruff: noqa: E731
# mypy: ignore-errors
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vlmforge.v34_analysis.modeling import NUMERIC, _pipeline, build_targets

FEATURES = {
    "jsd_only": "student_teacher_jsd",
    "kd_loss_only": "kd_loss",
    "gradient_norm_only": "gradient_norm",
    "student_margin_only": "student_margin",
    "entropy_only": "student_entropy",
    "completion_length_only": "completion_length",
}


@dataclass
class PredictionBundle:
    target: str
    classification: bool
    dev_y: np.ndarray
    rep_y: np.ndarray
    dev_ids: np.ndarray
    rep_ids: np.ndarray
    dev_predictions: dict[str, np.ndarray]
    rep_predictions: dict[str, np.ndarray]
    selected_single_feature: str


def _best_table(cell: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, frame in cell.groupby(["cohort", "candidate_id", "state_id"]):
        cohort, candidate, state = keys
        winner = frame.loc[frame["utility_local"].idxmax()]
        rows.append(
            {
                "cohort": cohort,
                "candidate_id": candidate,
                "state_id": state,
                "exact_best_eta": float(winner["eta_requested"]),
            }
        )
    return pd.DataFrame(rows)


def target_frames(
    cell: pd.DataFrame, sensitivity: pd.DataFrame, curves: pd.DataFrame
) -> dict[str, tuple[pd.DataFrame, str, bool]]:
    return build_targets(cell, sensitivity, curves, _best_table(cell))


def _simple_pipeline(columns: list[str], classification: bool) -> Pipeline:
    numeric = [column for column in columns if column not in {"task_family", "difficulty"}]
    categorical = [column for column in columns if column in {"task_family", "difficulty"}]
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
    estimator = (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=34_050_001)
        if classification
        else Ridge(alpha=10.0)
    )
    return Pipeline([("features", transformer), ("model", estimator)])


def _predict(
    model: Pipeline, frame: pd.DataFrame, columns: list[str], classification: bool
) -> np.ndarray:
    if classification:
        return model.predict_proba(frame[columns])[:, 1].astype(float)
    return model.predict(frame[columns]).astype(float)


def _oof(
    model_factory: Any,
    dev: pd.DataFrame,
    columns: list[str],
    target: str,
    classification: bool,
) -> np.ndarray:
    output = np.zeros(len(dev), dtype=float)
    folds = GroupKFold(n_splits=5)
    groups = dev["candidate_id"].to_numpy()
    for train, test in folds.split(dev, dev[target], groups):
        model = model_factory()
        model.fit(dev.iloc[train][columns], dev.iloc[train][target])
        output[test] = _predict(model, dev.iloc[test], columns, classification)
    return output


def _score(y: np.ndarray, prediction: np.ndarray, classification: bool) -> float:
    return float(roc_auc_score(y, prediction)) if classification else float(r2_score(y, prediction))


def build_prediction_bundle(
    target_name: str,
    frame: pd.DataFrame,
    target: str,
    classification: bool,
    full_family: str,
    state_conditioned: bool,
) -> PredictionBundle:
    dev = frame[frame["cohort"] == "development"].reset_index(drop=True)
    rep = frame[frame["cohort"] == "sealed_replication"].reset_index(drop=True)
    full_columns = [
        column
        for column in ["task_family", "difficulty", *NUMERIC, "state_id"]
        if column in frame.columns and (state_conditioned or column != "state_id")
    ]
    full_factory = lambda: _pipeline(full_family, classification, full_columns)
    dev_predictions = {"full_model": _oof(full_factory, dev, full_columns, target, classification)}
    full_model = full_factory()
    full_model.fit(dev[full_columns], dev[target])
    rep_predictions = {"full_model": _predict(full_model, rep, full_columns, classification)}

    constant = float(dev[target].mean())
    dev_predictions["constant_or_development_mean"] = np.full(len(dev), constant)
    rep_predictions["constant_or_development_mean"] = np.full(len(rep), constant)

    structured = [column for column in ["task_family", "difficulty"] if column in frame]
    if target_name == "A_cell_utility":
        structured.append("eta_requested")
    structured_factory = lambda: _simple_pipeline(structured, classification)
    dev_predictions["task_difficulty_structured"] = _oof(
        structured_factory, dev, structured, target, classification
    )
    structured_model = structured_factory()
    structured_model.fit(dev[structured], dev[target])
    rep_predictions["task_difficulty_structured"] = _predict(
        structured_model, rep, structured, classification
    )

    available = {name: column for name, column in FEATURES.items() if column in frame}
    single_scores: dict[str, float] = {}
    for name, column in available.items():
        factory = lambda column=column: _simple_pipeline([column], classification)
        dev_prediction = _oof(factory, dev, [column], target, classification)
        model = factory()
        model.fit(dev[[column]], dev[target])
        dev_predictions[name] = dev_prediction
        rep_predictions[name] = _predict(model, rep, [column], classification)
        single_scores[name] = _score(dev[target].to_numpy(), dev_prediction, classification)
    selected = max(single_scores, key=single_scores.get)
    dev_predictions["best_single_feature"] = dev_predictions[selected]
    rep_predictions["best_single_feature"] = rep_predictions[selected]
    return PredictionBundle(
        target=target_name,
        classification=classification,
        dev_y=dev[target].to_numpy(dtype=float),
        rep_y=rep[target].to_numpy(dtype=float),
        dev_ids=dev["candidate_id"].to_numpy(dtype=str),
        rep_ids=rep["candidate_id"].to_numpy(dtype=str),
        dev_predictions=dev_predictions,
        rep_predictions=rep_predictions,
        selected_single_feature=selected,
    )


def all_bundles(
    cell: pd.DataFrame,
    sensitivity: pd.DataFrame,
    curves: pd.DataFrame,
    frozen_predictions: pd.DataFrame,
) -> dict[str, PredictionBundle]:
    targets = target_frames(cell, sensitivity, curves)
    specifications = {
        "A_cell_utility": ("random_forest", True),
        "B_candidate_SSI": ("boosting", False),
        "E_best_eta_instability": ("boosting", False),
        "F_high_state_sensitivity": ("random_forest", False),
    }
    output = {}
    for name, (family, conditioned) in specifications.items():
        frame, target, classification = targets[name]
        bundle = build_prediction_bundle(name, frame, target, classification, family, conditioned)
        archived = frozen_predictions[
            (frozen_predictions["target"] == name)
            & (frozen_predictions["family"] == family)
            & (frozen_predictions["state_conditioned"].astype(bool) == conditioned)
        ].reset_index(drop=True)
        if len(archived) != len(bundle.rep_y):
            raise RuntimeError(f"Frozen prediction row count mismatch for {name}")
        if not np.array_equal(
            archived["candidate_id"].to_numpy(dtype=str), bundle.rep_ids
        ) or not np.allclose(archived["observed"].to_numpy(dtype=float), bundle.rep_y):
            raise RuntimeError(f"Frozen prediction identity mismatch for {name}")
        bundle.rep_predictions["full_model"] = archived["prediction"].to_numpy(dtype=float)
        output[name] = bundle
    return output
