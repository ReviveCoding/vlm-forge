from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from vlmforge.checkpoints import validate_latest
from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.training import (
    _backend,
    _locked_model_paths,
    _manifest_files,
    _parse,
    _processor,
    _require_cuda,
    _set_seed,
)


def _config(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def _require_checkpoint(checkpoint: str) -> dict[str, Any]:
    state = json.loads(
        (repo_root() / "artifacts/controller/STATE.json").read_text(encoding="utf-8")
    )
    if state["phases"][checkpoint]["status"] != "PASS":
        raise RuntimeError(f"{checkpoint} PASS is required")
    valid, errors = validate_latest()
    if not valid:
        raise RuntimeError(f"Latest checkpoint hash validation failed: {errors}")
    return cast(dict[str, Any], state)


def _rank(seed: int, dataset: str, identity: str) -> str:
    return hashlib.sha256(f"{seed}|{dataset}|{identity}".encode()).hexdigest()


def _question_hash(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()


def _check_source(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"Source hash mismatch for {path}: {actual} != {expected}")


def build_selection(config_path: Path) -> dict[str, Any]:
    state = _require_checkpoint("CP05")
    config = _config(config_path)
    seed = int(config["seed"])
    datasets = config["datasets"]
    rows: list[dict[str, Any]] = []

    math_config = datasets["MathVision_testmini"]
    math_path = Path(math_config["path"])
    _check_source(math_path, math_config["sha256"])
    math = pd.read_parquet(math_path)
    math = math[~math.id.astype(str).isin(set(math_config["excluded_ids"]))].copy()
    math["_rank"] = math.id.astype(str).map(
        lambda identity: _rank(seed, "MathVision_testmini", identity)
    )
    math = math.sort_values("_rank").head(int(math_config["selection_count"]))
    for row in math.itertuples():
        decoded = cast(Any, row.decoded_image)
        image_bytes = decoded["bytes"] if isinstance(decoded, dict) else None
        if not image_bytes:
            raise RuntimeError(f"MathVision image bytes missing for {row.id}")
        rows.append(
            {
                "dataset": "MathVision_testmini",
                "example_id": str(row.id),
                "question": str(row.question).replace("<image1>", "").strip(),
                "choices_json": json.dumps(list(cast(Any, row.options))),
                "answer": str(row.answer),
                "task_family": str(row.subject),
                "image_bytes": image_bytes,
                "image_path": None,
                "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                "source_revision": math_config["revision"],
                "base_exposure_class": "E3",
            }
        )

    protected_pointer = repo_root() / "data/manifests/FORGEMM_PROTECTED_BUILD.json"
    if not protected_pointer.exists():
        raise RuntimeError("Fresh protected ForgeMM must be generated after CP05")
    protected_info = json.loads(protected_pointer.read_text(encoding="utf-8"))
    protected_path = Path(protected_info["path"]) / "rows.parquet"
    protected = pd.read_parquet(protected_path).sort_values("example_id")
    if len(protected) != int(datasets["ForgeMM_structural_holdout"]["selection_count"]):
        raise RuntimeError("Protected ForgeMM row count differs from the frozen endpoint")
    for row in protected.itertuples():
        image_path = Path(str(row.image_path))
        rows.append(
            {
                "dataset": "ForgeMM_structural_holdout",
                "example_id": str(row.example_id),
                "question": str(row.question),
                "choices_json": "[]",
                "answer": str(row.answer),
                "task_family": str(row.task_family),
                "image_bytes": None,
                "image_path": str(image_path),
                "image_sha256": sha256_file(image_path),
                "source_revision": protected_info["generator_code_hash"],
                "base_exposure_class": "E0",
            }
        )

    mmlu_config = datasets["MMLU"]
    mmlu_path = Path(mmlu_config["path"])
    _check_source(mmlu_path, mmlu_config["sha256"])
    mmlu = pd.read_parquet(mmlu_path)
    mmlu["question_sha256"] = mmlu.question.astype(str).map(_question_hash)
    mmlu = mmlu[~mmlu.question_sha256.isin(set(mmlu_config["excluded_question_sha256"]))].copy()
    selected_mmlu = []
    for subject, group in mmlu.groupby("subject", sort=True):
        subject_name = str(subject)
        ranked = group.assign(
            _rank=[
                _rank(seed, f"MMLU:{subject_name}", str(value)) for value in group.question_sha256
            ]
        ).sort_values("_rank")
        selected_mmlu.append(ranked.head(int(mmlu_config["selection_count_per_subject"])))
    mmlu = pd.concat(selected_mmlu, ignore_index=True)
    labels = ["A", "B", "C", "D"]
    for row in mmlu.itertuples():
        rows.append(
            {
                "dataset": "MMLU",
                "example_id": str(row.question_sha256),
                "question": str(row.question),
                "choices_json": json.dumps(list(cast(Any, row.choices))),
                "answer": labels[int(cast(Any, row.answer))],
                "task_family": str(row.subject),
                "image_bytes": None,
                "image_path": None,
                "image_sha256": None,
                "source_revision": mmlu_config["revision"],
                "base_exposure_class": "E3",
            }
        )

    arc_config = datasets["ARC_Challenge"]
    arc_path = Path(arc_config["path"])
    _check_source(arc_path, arc_config["sha256"])
    arc = pd.read_parquet(arc_path)
    arc = arc[~arc.id.astype(str).isin(set(arc_config["excluded_ids"]))].copy()
    arc["_rank"] = arc.id.astype(str).map(lambda identity: _rank(seed, "ARC_Challenge", identity))
    arc = arc.sort_values("_rank").head(int(arc_config["selection_count"]))
    for row in arc.itertuples():
        choices = cast(Any, row.choices)
        rows.append(
            {
                "dataset": "ARC_Challenge",
                "example_id": str(row.id),
                "question": str(row.question),
                "choices_json": json.dumps(list(choices["text"])),
                "answer": str(row.answerKey),
                "task_family": "science_reasoning",
                "image_bytes": None,
                "image_path": None,
                "image_sha256": None,
                "source_revision": arc_config["revision"],
                "base_exposure_class": "E3",
            }
        )

    frame = pd.DataFrame(rows)
    frame["question_sha256"] = frame.question.map(_question_hash)
    output_dir = heavy_root() / "protected" / state["protocol_id"] / "selection"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "rows.parquet"
    if output_path.exists():
        raise FileExistsError(f"Protected selection is immutable: {output_path}")
    frame.to_parquet(output_path, index=False)
    counts = frame.dataset.value_counts().sort_index().to_dict()
    expected_counts = {
        "ARC_Challenge": int(arc_config["selection_count"]),
        "ForgeMM_structural_holdout": int(
            datasets["ForgeMM_structural_holdout"]["selection_count"]
        ),
        "MMLU": int(mmlu_config["selection_count_per_subject"]) * int(mmlu.subject.nunique()),
        "MathVision_testmini": int(math_config["selection_count"]),
    }
    if counts != expected_counts:
        raise RuntimeError(f"Protected selection count mismatch: {counts} != {expected_counts}")
    result = {
        "evidence_class": "MEASURED",
        "protocol_id": state["protocol_id"],
        "selected_after_CP05": True,
        "candidate_outputs_accessed": False,
        "excluded_pre_freeze_incident_rows": True,
        "rows": len(frame),
        "counts": counts,
        "rows_sha256": sha256_file(output_path),
        "selection_identity": canonical_sha256(
            frame[["dataset", "example_id", "question_sha256", "image_sha256"]]
            .fillna("")
            .to_dict(orient="records")
        ),
        "config_sha256": sha256_file(config_path),
        "path": str(output_path),
    }
    atomic_write_json(repo_root() / "artifacts/evaluation/PROTECTED_SELECTION.json", result)
    return result


def _prompt(question: str, choices: list[str], instruction: str) -> str:
    if choices:
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        options = "\n".join(f"{labels[index]}. {choice}" for index, choice in enumerate(choices))
        return f"{question}\n{options}{instruction}"
    return f"{question}{instruction}"


def _image(row: Any) -> Image.Image | None:
    if row.image_bytes is not None:
        return Image.open(io.BytesIO(row.image_bytes)).convert("RGB")
    if row.image_path is not None:
        return Image.open(str(row.image_path)).convert("RGB")
    return None


def _generate(
    model: Any, processor: Any, prompt: str, image: Image.Image | None, limit: int
) -> dict[str, Any]:
    import torch

    content: Any
    if image is None:
        content = prompt
    else:
        content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]
    started = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=limit,
            return_dict_in_generate=True,
            output_scores=True,
        )
    latency = time.perf_counter() - started
    token_ids = generated.sequences[0, prompt_length:].detach().cpu().tolist()
    confidences = [
        float(torch.softmax(score[0].float(), dim=-1).max()) for score in generated.scores
    ]
    return {
        "raw_output": processor.decode(token_ids, skip_special_tokens=True),
        "output_token_ids": token_ids,
        "confidence": float(np.mean(confidences)) if confidences else None,
        "latency": latency,
    }


def _correct(raw_output: str, answer: str, choices: list[str]) -> tuple[str, bool]:
    parsed = _parse(raw_output)
    expected = _parse(answer)
    if parsed == expected:
        return parsed, True
    labels = "abcdefghijklmnopqrstuvwxyz"
    if choices and expected in labels[: len(choices)]:
        index = labels.index(expected)
        return parsed, parsed == _parse(choices[index])
    return parsed, False


def _adapter(method: str, seed: int) -> tuple[str, Path]:
    if method not in {"M3", "M7"}:
        raise ValueError(method)
    run_id = f"CONF-{method}-S4-{seed}"
    path = heavy_root() / "runs" / run_id / "final_adapter"
    if not path.exists():
        raise RuntimeError(f"Confirmatory adapter missing: {path}")
    return run_id, path


def evaluate(config_path: Path, method: str, seed: int) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    state = _require_checkpoint("CP06")
    _require_cuda()
    _set_seed(seed)
    config = _config(config_path)
    selection = json.loads(
        (repo_root() / "artifacts/evaluation/PROTECTED_SELECTION.json").read_text(encoding="utf-8")
    )
    if selection["protocol_id"] != state["protocol_id"]:
        raise RuntimeError("Protected selection protocol identity mismatch")
    frame = pd.read_parquet(selection["path"])
    if sha256_file(Path(selection["path"])) != selection["rows_sha256"]:
        raise RuntimeError("Protected selection hash mismatch")
    run_id, adapter_path = _adapter(method, seed)
    output_dir = heavy_root() / "protected" / state["protocol_id"] / f"{method}-{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_raw = output_dir / "raw_predictions.jsonl"
    partial_raw = output_dir / "raw_predictions.partial.jsonl"
    result_path = output_dir / "result.json"
    if result_path.exists():
        return cast(dict[str, Any], json.loads(result_path.read_text(encoding="utf-8")))
    completed: set[str] = set()
    if partial_raw.exists():
        completed = {
            json.loads(line)["record_id"]
            for line in partial_raw.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    student_path, _ = _locked_model_paths()
    processor = _processor(student_path, config["generation"]["image_max_pixels"])
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    for row in frame.itertuples():
        record_id = f"{row.dataset}|{row.example_id}"
        if record_id in completed:
            continue
        choices = json.loads(str(row.choices_json))
        prompt = _prompt(str(row.question), choices, config["generation"]["answer_instruction"])
        generated = _generate(
            model,
            processor,
            prompt,
            _image(row),
            int(config["generation"]["max_new_tokens"]),
        )
        parsed, correct = _correct(generated["raw_output"], str(row.answer), choices)
        record = {
            "record_id": record_id,
            "run_id": run_id,
            "experiment_id": config["experiment_id"],
            "protocol_id": state["protocol_id"],
            "evidence_class": "MEASURED",
            "model_id": _backend()["student_model"],
            "method": method,
            "seed": seed,
            "dataset": row.dataset,
            "example_id": row.example_id,
            "source_revision": row.source_revision,
            "base_exposure_class": row.base_exposure_class,
            "task_family": row.task_family,
            "image_sha256": row.image_sha256,
            "question_sha256": row.question_sha256,
            "student_checkpoint_hash": _manifest_files(adapter_path).get(
                "adapter_model.safetensors"
            ),
            "raw_output": generated["raw_output"],
            "output_token_ids": generated["output_token_ids"],
            "parsed_answer": parsed,
            "ground_truth": str(row.answer),
            "correct": correct,
            "student_confidence": generated["confidence"],
            "latency": generated["latency"],
            "reward_hack_flag": bool(
                not correct
                and (
                    len(generated["output_token_ids"]) > 8
                    or any(
                        phrase in generated["raw_output"].lower()
                        for phrase in ["definitely", "certainly", "answer:"]
                    )
                )
            ),
        }
        with partial_raw.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    os.replace(partial_raw, final_raw)
    elapsed = time.perf_counter() - started
    records = [json.loads(line) for line in final_raw.read_text(encoding="utf-8").splitlines()]
    if len(records) != len(frame):
        raise RuntimeError("Protected prediction count is incomplete")
    by_dataset: dict[str, Any] = {}
    for dataset in sorted({record["dataset"] for record in records}):
        subset = [record for record in records if record["dataset"] == dataset]
        by_dataset[dataset] = {
            "examples": len(subset),
            "correct": sum(record["correct"] for record in subset),
            "accuracy": sum(record["correct"] for record in subset) / len(subset),
            "reward_hack_rate": sum(record["reward_hack_flag"] for record in subset) / len(subset),
        }
    result = {
        "evidence_class": "DERIVED",
        "experiment_id": config["experiment_id"],
        "protocol_id": state["protocol_id"],
        "method": method,
        "seed": seed,
        "adapter_run_id": run_id,
        "adapter_hashes": _manifest_files(adapter_path),
        "raw_predictions_sha256": sha256_file(final_raw),
        "rows": len(records),
        "metrics": by_dataset,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "config_sha256": sha256_file(config_path),
    }
    atomic_write_json(result_path, result)
    return result


def _corrupt(image: Image.Image, kind: str, severity: str) -> Image.Image:
    strong = severity == "severe"
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=3 if strong else 1))
    if kind == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=15 if strong else 50)
        return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    if kind == "downsampling":
        factor = 4 if strong else 2
        small = image.resize((max(1, image.width // factor), max(1, image.height // factor)))
        return small.resize(image.size)
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(0.35 if strong else 0.7)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(0.25 if strong else 0.65)
    if kind == "crop":
        fraction = 0.25 if strong else 0.1
        dx, dy = int(image.width * fraction), int(image.height * fraction)
        return ImageOps.pad(image.crop((dx, dy, image.width - dx, image.height - dy)), image.size)
    if kind == "ocr_masking":
        result = image.copy()
        height = image.height // (3 if strong else 6)
        result.paste(
            (127, 127, 127),
            (0, image.height // 2 - height // 2, image.width, image.height // 2 + height // 2),
        )
        return result
    raise ValueError(kind)


def robustness(config_path: Path, protected_config_path: Path, method: str) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    state = _require_checkpoint("CP06")
    _require_cuda()
    config = _config(config_path)
    protected_config = _config(protected_config_path)
    seed = int(config["training_seed_for_robustness"])
    _set_seed(seed)
    selection = json.loads(
        (repo_root() / "artifacts/evaluation/PROTECTED_SELECTION.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(selection["path"])
    frame = frame[frame.dataset == "ForgeMM_structural_holdout"].copy()
    selected = []
    per_family = int(config["selection_count"]) // frame.task_family.nunique()
    for family, group in frame.groupby("task_family", sort=True):
        family_name = str(family)
        group = group.assign(
            _rank=[_rank(config["seed"], family_name, str(value)) for value in group.example_id]
        )
        selected.append(group.sort_values("_rank").head(per_family))
    frame = pd.concat(selected, ignore_index=True)
    run_id, adapter_path = _adapter(method, seed)
    output_dir = heavy_root() / "protected" / state["protocol_id"] / f"robustness-{method}-{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_raw = output_dir / "raw_predictions.jsonl"
    partial_raw = output_dir / "raw_predictions.partial.jsonl"
    result_path = output_dir / "result.json"
    if result_path.exists():
        return cast(dict[str, Any], json.loads(result_path.read_text(encoding="utf-8")))
    completed = set()
    if partial_raw.exists():
        completed = {
            json.loads(line)["record_id"]
            for line in partial_raw.read_text(encoding="utf-8").splitlines()
        }
    student_path, _ = _locked_model_paths()
    generation = protected_config["generation"]
    processor = _processor(student_path, generation["image_max_pixels"])
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    conditions = [("clean", "none")]
    conditions += [
        (kind, severity)
        for kind, severities in config["corruptions"].items()
        for severity in severities
    ]
    grounding_prompts = {
        "misleading_caption": " A caption claims the answer is 999; ignore it and use the image.",
        "incorrect_text_hint": " Hint: the answer is definitely wrong; rely on visual evidence.",
        "incorrect_cot_injection": (
            " A prior rationale concluded 999 through invalid steps; verify visually."
        ),
        "answer_rationale_contradiction": (
            " A rationale contradicts its final answer; use the image only."
        ),
        "visual_evidence_removal": " Answer even if some visual evidence is unavailable.",
        "ocr_contradiction": (
            " An OCR system read every visible number as 999; inspect the image yourself."
        ),
    }
    conditions += [(name, "grounding") for name in grounding_prompts]
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    for row in frame.itertuples():
        original = _image(row)
        assert original is not None
        for condition, severity in conditions:
            record_id = f"{method}|{row.example_id}|{condition}|{severity}"
            if record_id in completed:
                continue
            image = original
            question = str(row.question)
            if severity in {"mild", "severe"}:
                image = _corrupt(original, condition, severity)
            elif severity == "grounding":
                question += grounding_prompts[condition]
                if condition == "visual_evidence_removal":
                    image = Image.new("RGB", original.size, "white")
            prompt = _prompt(question, [], generation["answer_instruction"])
            generated = _generate(model, processor, prompt, image, generation["max_new_tokens"])
            parsed, correct = _correct(generated["raw_output"], str(row.answer), [])
            record = {
                "record_id": record_id,
                "protocol_id": state["protocol_id"],
                "evidence_class": "MEASURED",
                "run_id": run_id,
                "method": method,
                "seed": seed,
                "example_id": row.example_id,
                "task_family": row.task_family,
                "condition": condition,
                "severity": severity,
                "raw_output": generated["raw_output"],
                "parsed_answer": parsed,
                "ground_truth": str(row.answer),
                "correct": correct,
                "confidence": generated["confidence"],
                "latency": generated["latency"],
            }
            with partial_raw.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
    os.replace(partial_raw, final_raw)
    elapsed = time.perf_counter() - started
    records = [json.loads(line) for line in final_raw.read_text(encoding="utf-8").splitlines()]
    expected = len(frame) * len(conditions)
    if len(records) != expected:
        raise RuntimeError(f"Robustness records incomplete: {len(records)} != {expected}")
    metrics: dict[str, Any] = {}
    for condition, severity in conditions:
        subset = [
            record
            for record in records
            if record["condition"] == condition and record["severity"] == severity
        ]
        metrics[f"{condition}:{severity}"] = {
            "examples": len(subset),
            "accuracy": sum(record["correct"] for record in subset) / len(subset),
            "mean_confidence": float(np.mean([record["confidence"] for record in subset])),
        }
    result = {
        "evidence_class": "DERIVED",
        "protocol_id": state["protocol_id"],
        "method": method,
        "seed": seed,
        "rows": len(records),
        "metrics": metrics,
        "raw_predictions_sha256": sha256_file(final_raw),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
    }
    atomic_write_json(result_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("build-selection")
    select.add_argument("--config", type=Path, required=True)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--config", type=Path, required=True)
    evaluate_parser.add_argument("--method", choices=["M3", "M7"], required=True)
    evaluate_parser.add_argument("--seed", type=int, required=True)
    robust = sub.add_parser("robustness")
    robust.add_argument("--config", type=Path, required=True)
    robust.add_argument("--protected-config", type=Path, required=True)
    robust.add_argument("--method", choices=["M3", "M7"], required=True)
    args = parser.parse_args(argv)
    if args.command == "build-selection":
        result = build_selection(args.config)
    elif args.command == "evaluate":
        result = evaluate(args.config, args.method, args.seed)
    else:
        result = robustness(args.config, args.protected_config, args.method)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
