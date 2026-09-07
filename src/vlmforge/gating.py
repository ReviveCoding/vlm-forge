from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from PIL import Image

from vlmforge.io import append_jsonl, atomic_write_json, sha256_file
from vlmforge.paths import heavy_root
from vlmforge.training import (
    _backend,
    _frame,
    _locked_model_paths,
    _parse,
    _processor,
    _quantized_teacher,
    _require_cuda,
    _set_seed,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _config(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def _generate_with_statistics(
    model: Any,
    processor: Any,
    image: Image.Image,
    question: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
    latency = time.perf_counter() - start
    token_ids = generated.sequences[0, prompt_length:].detach().cpu().tolist()
    entropies: list[float] = []
    confidences: list[float] = []
    margins: list[float] = []
    for scores in generated.scores:
        log_probabilities = torch.log_softmax(scores[0].float(), dim=-1)
        probabilities = log_probabilities.exp()
        top_two = torch.topk(probabilities, 2).values
        entropies.append(float(-(probabilities * log_probabilities).sum()))
        confidences.append(float(top_two[0]))
        margins.append(float(top_two[0] - top_two[1]))
    first_log_probs = torch.log_softmax(generated.scores[0][0].float(), dim=-1).cpu()
    return {
        "raw_output": processor.decode(token_ids, skip_special_tokens=True),
        "output_token_ids": token_ids,
        "mean_entropy": float(np.mean(entropies)),
        "mean_confidence": float(np.mean(confidences)),
        "mean_margin": float(np.mean(margins)),
        "first_log_probs": first_log_probs,
        "terminated": bool(token_ids and token_ids[-1] == processor.tokenizer.eos_token_id),
        "latency_seconds": latency,
    }


def _jsd_from_log_probs(left: Any, right: Any) -> float:
    import torch

    log_mix = torch.logaddexp(left, right) - math.log(2.0)
    return float(
        0.5
        * (torch.sum(left.exp() * (left - log_mix)) + torch.sum(right.exp() * (right - log_mix)))
    )


def extract(config_path: Path) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    student_path, teacher_path = _locked_model_paths()
    processor = _processor(student_path, config["image_max_pixels"])
    teacher_processor = _processor(teacher_path, config["image_max_pixels"])
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    adapter_path = heavy_root() / "runs" / config["initial_adapter_run_id"] / "final_adapter"
    student = PeftModel.from_pretrained(base, adapter_path)
    teacher = _quantized_teacher(teacher_path)
    student.eval()
    teacher.eval()
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "raw_gate_generations.jsonl"
    features_path = run_dir / "gate_features.parquet"
    if raw_path.exists() or features_path.exists():
        raise FileExistsError("Gate-target raw evidence is immutable")
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for role in [config["fit_role"], config["evaluation_role"]]:
        frame = _frame(role, config["examples_per_role"])
        for row in frame.itertuples():
            image = Image.open(str(row.image_path)).convert("RGB")
            question = str(row.question) + config["answer_instruction"]
            student_result = _generate_with_statistics(
                student, processor, image, question, config["max_new_tokens"]
            )
            teacher_result = _generate_with_statistics(
                teacher, teacher_processor, image, question, config["max_new_tokens"]
            )
            expected = _parse(str(row.answer))
            student_answer = _parse(student_result["raw_output"])
            teacher_answer = _parse(teacher_result["raw_output"])
            student_correct = student_answer == expected
            teacher_correct = teacher_answer == expected
            target = (
                "HELPFUL"
                if not student_correct and teacher_correct
                else "HARMFUL"
                if student_correct and not teacher_correct
                else "NEUTRAL"
            )
            record = {
                "example_id": str(row.example_id),
                "split_role": role,
                "task_family": str(row.task_family),
                "student_entropy": student_result["mean_entropy"],
                "teacher_entropy": teacher_result["mean_entropy"],
                "student_confidence": student_result["mean_confidence"],
                "teacher_confidence": teacher_result["mean_confidence"],
                "student_margin": student_result["mean_margin"],
                "teacher_margin": teacher_result["mean_margin"],
                "teacher_student_jsd": _jsd_from_log_probs(
                    student_result["first_log_probs"], teacher_result["first_log_probs"]
                ),
                "student_teacher_agreement": student_answer == teacher_answer,
                "student_terminated": student_result["terminated"],
                "teacher_terminated": teacher_result["terminated"],
                "student_correct": student_correct,
                "teacher_correct": teacher_correct,
                "gate_target": target,
                "helpful": target == "HELPFUL",
                "harmful": target == "HARMFUL",
                "neutral": target == "NEUTRAL",
            }
            rows.append(record)
            append_jsonl(
                raw_path,
                {
                    **record,
                    "experiment_id": config["experiment_id"],
                    "evidence_class": "MEASURED",
                    "student_model": _backend()["student_model"],
                    "teacher_model": _backend()["teacher_model"],
                    "student_raw_output": student_result["raw_output"],
                    "teacher_raw_output": teacher_result["raw_output"],
                    "student_output_token_ids": student_result["output_token_ids"],
                    "teacher_output_token_ids": teacher_result["output_token_ids"],
                    "ground_truth": expected,
                    "student_latency_seconds": student_result["latency_seconds"],
                    "teacher_latency_seconds": teacher_result["latency_seconds"],
                    "timestamp": _now(),
                },
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(features_path, index=False)
    elapsed = time.perf_counter() - started
    counts = frame.groupby(["split_role", "gate_target"]).size().unstack(fill_value=0)
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "rows": len(frame),
        "target_counts": {
            role: {target: int(value) for target, value in values.items()}
            for role, values in counts.to_dict(orient="index").items()
        },
        "raw_gate_generations_sha256": sha256_file(raw_path),
        "gate_features_sha256": sha256_file(features_path),
        "config_sha256": sha256_file(config_path),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "protected_data_used": False,
    }
    atomic_write_json(run_dir / "result.json", result)
    return result


def _ece(y_true: NDArray[np.float64], probabilities: NDArray[np.float64], bins: int = 5) -> float:
    result = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (probabilities >= lower) & (
            probabilities <= upper if upper == 1.0 else probabilities < upper
        )
        if mask.any():
            result += float(mask.mean()) * abs(
                float(probabilities[mask].mean()) - float(y_true[mask].mean())
            )
    return result


def analyze(config_path: Path, output: Path) -> dict[str, Any]:
    from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]
    from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
    from sklearn.metrics import (  # type: ignore[import-untyped]
        average_precision_score,
        brier_score_loss,
        roc_auc_score,
    )
    from sklearn.neural_network import MLPClassifier  # type: ignore[import-untyped]
    from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
    from sklearn.preprocessing import OneHotEncoder, StandardScaler  # type: ignore[import-untyped]

    config = _config(config_path)
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    frame = pd.read_parquet(run_dir / "gate_features.parquet")
    fit = frame[frame.split_role == config["fit_role"]].copy()
    evaluation = frame[frame.split_role == config["evaluation_role"]].copy()
    numeric = [
        "student_entropy",
        "teacher_entropy",
        "student_confidence",
        "teacher_confidence",
        "student_margin",
        "teacher_margin",
        "teacher_student_jsd",
        "student_teacher_agreement",
        "student_terminated",
        "teacher_terminated",
    ]
    categorical = ["task_family"]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
                numeric,
            ),
            ("family", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    y_fit = fit.helpful.astype(int).to_numpy()
    y_eval = evaluation.helpful.astype(int).to_numpy()
    if len(np.unique(y_fit)) < 2:
        raise RuntimeError("Learned gate is unsupported because fit labels have one class")
    models = {
        "G3_logistic": LogisticRegression(
            C=1.0, class_weight="balanced", random_state=config["seed"]
        ),
        "G4_mlp": MLPClassifier(
            hidden_layer_sizes=(8,),
            alpha=0.01,
            max_iter=500,
            random_state=config["seed"],
        ),
    }
    predictions = evaluation[["example_id", "task_family", "helpful", "harmful"]].copy()
    fitted_summaries: dict[str, Any] = {}
    scores: dict[str, NDArray[np.float64]] = {
        "G0_uniform": np.ones(len(evaluation)),
        "G1_oracle": y_eval.astype(float),
    }
    jsd_threshold = float(fit.teacher_student_jsd.median())
    entropy_rule = evaluation.teacher_entropy <= evaluation.student_entropy
    scores["G2_rule"] = (
        ((evaluation.teacher_student_jsd >= jsd_threshold) & entropy_rule).astype(float).to_numpy()
    )
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(fit[numeric + categorical], y_fit)
        scores[name] = pipeline.predict_proba(evaluation[numeric + categorical])[:, 1]
        transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
        fitted_model = pipeline.named_steps["model"]
        fitted_summaries[name] = {
            "feature_names": transformed_names,
            "classes": fitted_model.classes_.tolist(),
            "coefficients": (
                fitted_model.coef_.tolist()
                if hasattr(fitted_model, "coef_")
                else [weights.tolist() for weights in fitted_model.coefs_]
            ),
            "intercepts": (
                fitted_model.intercept_.tolist()
                if hasattr(fitted_model, "intercept_")
                else [bias.tolist() for bias in fitted_model.intercepts_]
            ),
        }
    metrics: dict[str, Any] = {}
    for name, probabilities in scores.items():
        selected = probabilities >= config["threshold"]
        predictions[f"{name}_score"] = probabilities
        predictions[f"{name}_selected"] = selected
        metrics[name] = {
            "auroc": float(roc_auc_score(y_eval, probabilities))
            if len(np.unique(y_eval)) > 1
            else None,
            "pr_auc": (
                float(average_precision_score(y_eval, probabilities))
                if int(y_eval.sum()) > 0
                else None
            ),
            "brier": float(brier_score_loss(y_eval, probabilities)),
            "ece": _ece(y_eval, probabilities),
            "selection_rate": float(selected.mean()),
            "helpful_precision": float(y_eval[selected].mean()) if selected.any() else None,
            "harmful_rejection": (
                float((~selected[evaluation.harmful.to_numpy()]).mean())
                if evaluation.harmful.any()
                else None
            ),
        }
    predictions_path = output.parent / "gate_predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "fit_role": config["fit_role"],
        "evaluation_role": config["evaluation_role"],
        "fit_target_counts": fit.gate_target.value_counts().to_dict(),
        "evaluation_target_counts": evaluation.gate_target.value_counts().to_dict(),
        "feature_contract": numeric + categorical,
        "ground_truth_excluded_from_deployable_features": True,
        "threshold": config["threshold"],
        "rule_jsd_threshold": jsd_threshold,
        "metrics": metrics,
        "fitted_models": fitted_summaries,
        "predictions_sha256": sha256_file(predictions_path),
        "config_sha256": sha256_file(config_path),
    }
    atomic_write_json(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    extract_parser = sub.add_parser("extract")
    extract_parser.add_argument("--config", type=Path, required=True)
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--config", type=Path, required=True)
    analyze_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = (
        extract(args.config) if args.command == "extract" else analyze(args.config, args.output)
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
