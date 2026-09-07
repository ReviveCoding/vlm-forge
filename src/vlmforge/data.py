from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root

FAMILIES = [
    "geometry",
    "charts",
    "tables",
    "ocr",
    "counting",
    "spatial_relations",
    "transformations",
    "diagram_reasoning",
]


def _font(size: int = 22) -> Any:
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _base() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (384, 384), "white")
    return image, ImageDraw.Draw(image)


def _make_example(
    family: str, rng: random.Random
) -> tuple[Image.Image, str, str, str, dict[str, Any]]:
    image, draw = _base()
    font = _font()
    answer_type = "integer"
    metadata: dict[str, Any] = {}
    if family == "geometry":
        width, height = rng.randint(2, 9), rng.randint(2, 9)
        draw.rectangle((80, 100, 300, 270), outline="navy", width=5)
        draw.text((175, 280), f"{width}", fill="black", font=font)
        draw.text((40, 175), f"{height}", fill="black", font=font)
        question, answer = "What is the area of the shown rectangle?", str(width * height)
        metadata = {"width": width, "height": height, "operation": "area"}
    elif family == "charts":
        labels = ["A", "B", "C"]
        chart_values = rng.sample(range(2, 10), 3)
        for i, (label, value) in enumerate(zip(labels, chart_values, strict=True)):
            x = 65 + i * 100
            draw.rectangle((x, 320 - value * 24, x + 50, 320), fill=(60, 110 + i * 30, 180))
            draw.text((x + 15, 330), label, fill="black", font=font)
        question, answer = (
            "Which category has the tallest bar?",
            labels[chart_values.index(max(chart_values))],
        )
        answer_type = "label"
        metadata = {"labels": labels, "values": chart_values, "operation": "argmax"}
    elif family == "tables":
        table_values = [[rng.randint(10, 99) for _ in range(3)] for _ in range(3)]
        rows, cols = ["R1", "R2", "R3"], ["C1", "C2", "C3"]
        for i in range(5):
            draw.line((55, 60 + i * 65, 340, 60 + i * 65), fill="black", width=2)
            draw.line((55 + i * 70, 60, 55 + i * 70, 320), fill="black", width=2)
        for j, col in enumerate(cols):
            draw.text((135 + j * 70, 78), col, fill="black", font=font)
        for i, row in enumerate(rows):
            draw.text((70, 140 + i * 65), row, fill="black", font=font)
            for j, value in enumerate(table_values[i]):
                draw.text((135 + j * 70, 140 + i * 65), str(value), fill="black", font=font)
        row_i, col_i = rng.randrange(3), rng.randrange(3)
        question = f"What value is at row {rows[row_i]} and column {cols[col_i]}?"
        answer = str(table_values[row_i][col_i])
        metadata = {
            "values": table_values,
            "target_row": rows[row_i],
            "target_col": cols[col_i],
        }
    elif family == "ocr":
        code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
        draw.rounded_rectangle((45, 125, 340, 250), radius=16, outline="gray", width=4)
        draw.text((85, 165), code, fill="black", font=_font(38))
        question, answer = "Read the six-character code in the image.", code
        answer_type = "string"
        metadata = {"code": code}
    elif family == "counting":
        count = rng.randint(3, 12)
        for i in range(count):
            x = 45 + (i % 4) * 85 + rng.randint(-5, 5)
            y = 55 + (i // 4) * 90 + rng.randint(-5, 5)
            draw.ellipse((x, y, x + 42, y + 42), fill="tomato", outline="black")
        question, answer = "How many red circles are shown?", str(count)
        metadata = {"count": count, "object": "red_circle"}
    elif family == "spatial_relations":
        swap = rng.choice([False, True])
        left, right = (
            ("blue square", "green circle") if not swap else ("green circle", "blue square")
        )
        if left == "blue square":
            draw.rectangle((60, 145, 150, 235), fill="royalblue")
            draw.ellipse((235, 145, 325, 235), fill="seagreen")
        else:
            draw.ellipse((60, 145, 150, 235), fill="seagreen")
            draw.rectangle((235, 145, 325, 235), fill="royalblue")
        question, answer = "Which object is leftmost?", left
        answer_type = "label"
        metadata = {"left": left, "right": right}
    elif family == "transformations":
        direction = rng.choice(["up", "right", "down", "left"])
        order = ["up", "right", "down", "left"]
        final = order[(order.index(direction) + 1) % 4]
        center = (192, 190)
        endpoints = {"up": (192, 80), "right": (302, 190), "down": (192, 300), "left": (82, 190)}
        draw.line((center, endpoints[direction]), fill="purple", width=12)
        draw.ellipse((177, 175, 207, 205), fill="purple")
        draw.text((80, 330), f"Arrow starts {direction}", fill="black", font=font)
        question = "After rotating the arrow 90 degrees clockwise, which direction does it point?"
        answer = final
        answer_type = "label"
        metadata = {"initial": direction, "rotation": 90, "final": final}
    elif family == "diagram_reasoning":
        nodes = rng.randint(3, 6)
        positions = [(55 + i * 55, 190 + (i % 2) * 35) for i in range(nodes)]
        for i in range(nodes - 1):
            draw.line((positions[i], positions[i + 1]), fill="black", width=4)
        for i, (x, y) in enumerate(positions):
            draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill="gold", outline="black")
            draw.text((x - 7, y - 12), chr(65 + i), fill="black", font=_font(16))
        question, answer = "How many nodes are in the connected path?", str(nodes)
        metadata = {"nodes": nodes, "edges": nodes - 1}
    else:
        raise ValueError(family)
    return image, question, answer, answer_type, metadata


def _make_protected_example(
    family: str, rng: random.Random
) -> tuple[Image.Image, str, str, str, dict[str, Any]]:
    """Render predeclared structural holdouts without reusing development templates."""
    image, draw = _base()
    font = _font()
    answer_type = "integer"
    if family == "geometry":
        dimensions = [(rng.randint(2, 8), rng.randint(2, 8)) for _ in range(2)]
        draw.rectangle((25, 85, 175, 255), outline="navy", width=5)
        draw.rectangle((210, 110, 360, 280), outline="darkgreen", width=5)
        for x, y, (width, height) in [(65, 270, dimensions[0]), (250, 295, dimensions[1])]:
            draw.text((x, y), f"{width} x {height}", fill="black", font=font)
        answer = str(sum(width * height for width, height in dimensions))
        question = "What is the combined area of the two separate rectangles?"
        metadata = {"dimensions": dimensions, "operation": "sum_of_areas"}
    elif family == "charts":
        image = Image.new("RGB", (384, 384), "#20242b")
        draw = ImageDraw.Draw(image)
        labels = ["P", "Q", "R"]
        values = rng.sample(range(3, 13), 3)
        for index, (label, value) in enumerate(zip(labels, values, strict=True)):
            y = 75 + index * 90
            draw.text((25, y + 8), label, fill="white", font=font)
            draw.rectangle((70, y, 70 + value * 20, y + 42), fill="#5cc8ff")
        question = "Which label has the shortest horizontal bar?"
        answer = labels[values.index(min(values))]
        answer_type = "label"
        metadata = {"labels": labels, "values": values, "operation": "argmin"}
    elif family == "tables":
        keys = ["K", "L", "M"]
        columns = ["C1", "C2", "C3"]
        mapping = dict(zip(keys, rng.sample(columns, 3), strict=True))
        values = {column: rng.randint(100, 999) for column in columns}
        for index, key in enumerate(keys):
            draw.text((45, 80 + index * 55), f"{key} -> {mapping[key]}", fill="black", font=font)
        for index, column in enumerate(columns):
            draw.text((210, 80 + index * 55), f"{column}: {values[column]}", fill="navy", font=font)
        target = rng.choice(keys)
        question = f"Follow the mapping for {target}. What number does its column contain?"
        answer = str(values[mapping[target]])
        metadata = {"mapping": mapping, "values": values, "target": target}
    elif family == "ocr":
        item_names = ["BOLT", "CLIP", "TAPE"]
        prices = [rng.randint(10, 99) for _ in item_names]
        draw.rectangle((50, 35, 335, 345), fill="#eee8d5", outline="gray", width=3)
        draw.text((125, 60), "RECEIPT", fill="black", font=_font(26))
        for index, (item, price) in enumerate(zip(item_names, prices, strict=True)):
            draw.text((80, 125 + index * 60), f"{item} .... {price}", fill="#242424", font=font)
        for _ in range(20):
            x, y = rng.randrange(55, 330), rng.randrange(40, 340)
            draw.point((x, y), fill="#888888")
        target_index = rng.randrange(len(item_names))
        question = f"What two-digit price is printed for {item_names[target_index]}?"
        answer = str(prices[target_index])
        metadata = {"items": item_names, "prices": prices, "target": target_index}
    elif family == "counting":
        groups = [rng.randint(2, 5), rng.randint(2, 5)]
        colors = ["tomato", "royalblue"]
        for group_index, count in enumerate(groups):
            x_offset = 35 + group_index * 185
            for index in range(count):
                x = x_offset + (index % 2) * 65
                y = 80 + (index // 2) * 70
                draw.ellipse((x, y, x + 42, y + 42), fill=colors[group_index], outline="black")
            draw.rectangle((x_offset + 25, 205, x_offset + 110, 230), fill="lightgray")
        question = "How many circles are present across both partially occluded groups?"
        answer = str(sum(groups))
        metadata = {"group_counts": groups, "occluder": "horizontal_strip"}
    elif family == "spatial_relations":
        labels = rng.sample(["star", "moon", "sun"], 3)
        for index, label in enumerate(labels):
            x = 45 + index * 120
            draw.rectangle((x, 130, x + 85, 235), outline="purple", width=4)
            draw.text((x + 12, 170), label, fill="black", font=_font(18))
        draw.text((45, 275), f"{labels[0]} < {labels[1]} < {labels[2]}", fill="navy", font=font)
        question = "Following the left-to-right relational chain, which object is rightmost?"
        answer = labels[2]
        answer_type = "label"
        metadata = {"ordered_chain": labels}
    elif family == "transformations":
        initial = rng.choice(["up", "right", "down", "left"])
        first, second = rng.choice([90, 180]), rng.choice([90, 180])
        order = ["up", "right", "down", "left"]
        final = order[(order.index(initial) + (first + second) // 90) % 4]
        center = (192, 150)
        endpoints = {
            "up": (192, 55),
            "right": (287, 150),
            "down": (192, 245),
            "left": (97, 150),
        }
        draw.line((center, endpoints[initial]), fill="purple", width=12)
        draw.text((45, 285), f"Rotate clockwise {first}°, then {second}°", fill="black", font=font)
        question = "After both clockwise rotations, which direction does the arrow point?"
        answer = final
        answer_type = "label"
        metadata = {"initial": initial, "rotations": [first, second], "final": final}
    elif family == "diagram_reasoning":
        positions = {"A": (55, 190), "B": (170, 115), "C": (170, 265), "D": (325, 190)}
        edges = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
        for source, target in edges:
            draw.line((*positions[source], *positions[target]), fill="black", width=4)
        for label, (x, y) in positions.items():
            draw.ellipse((x - 22, y - 22, x + 22, y + 22), fill="gold", outline="black")
            draw.text((x - 8, y - 14), label, fill="black", font=font)
        question = "How many distinct directed paths lead from A to D in the layered diagram?"
        answer = "2"
        metadata = {"nodes": list(positions), "edges": edges, "path_count": 2}
    else:
        raise ValueError(family)
    return image, question, answer, answer_type, metadata


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _ngrams(text: str, n: int = 3) -> set[str]:
    words = _normal(text).split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def _dhash(path: Path) -> str:
    image = Image.open(path).convert("L").resize((9, 8))
    pixels = list(image.getdata())
    bits: list[bool] = []
    for row in range(8):
        offset = row * 9
        bits.extend(pixels[offset + col] > pixels[offset + col + 1] for col in range(8))
    return f"{sum((1 << i) for i, bit in enumerate(bits) if bit):016x}"


def protected_unlocked() -> bool:
    latest = repo_root() / "artifacts/checkpoints/LATEST.json"
    if not latest.exists():
        return False
    payload = json.loads(latest.read_text(encoding="utf-8"))
    return (
        payload["checkpoint_id"] >= "CP05"
        and payload["decision"] == "PASS"
        and (repo_root() / "artifacts/frozen/FREEZE_MANIFEST.json").exists()
    )


def build(profile: str) -> Path:
    if profile == "protected" and not protected_unlocked():
        raise RuntimeError("Protected generation is locked until CP05 PASS and a freeze manifest")
    config_path = repo_root() / "configs/data/forgemm_development.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protected = profile == "protected"
    seed = config["protected_definition"]["seed"] if protected else config["seed"]
    roles = ["protected_final"] if protected else config["roles"]
    count = config["examples_per_family_per_role"]
    version = canonical_sha256(config)[:16]
    out = heavy_root() / "data/forgemm" / version / profile
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for role in roles:
        for family in FAMILIES:
            for index in range(count):
                generator = _make_protected_example if protected else _make_example
                image, question, answer, answer_type, metadata = generator(family, rng)
                example_id = f"forgemm-{profile}-{role}-{family}-{index:04d}"
                image_path = image_dir / f"{example_id}.png"
                image.save(image_path, format="PNG", optimize=True)
                rows.append(
                    {
                        "example_id": example_id,
                        "dataset": "forgemm_synth",
                        "source_revision": version,
                        "license_id": "forgemm-code-data",
                        "base_exposure_class": "E0",
                        "split_role": role,
                        "task_family": family,
                        "generator_family": (
                            config["protected_definition"]["per_family_structural_difference"][
                                family
                            ]["template_family"]
                            if protected
                            else "direct_v1"
                        ),
                        "difficulty": "structural_holdout" if protected else "development",
                        "image_path": str(image_path),
                        "image_sha256": sha256_file(image_path),
                        "question": question,
                        "question_sha256": hashlib.sha256(_normal(question).encode()).hexdigest(),
                        "choices": None,
                        "answer": answer,
                        "answer_type": answer_type,
                        "metadata": json.dumps(metadata, sort_keys=True),
                        "seed": seed,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "rows.parquet", index=False)
    frame.drop(columns=["metadata"]).to_csv(out / "index.csv", index=False)
    manifest = {
        "dataset_id": "forgemm_synth",
        "profile": profile,
        "seed": seed,
        "generator_config_hash": sha256_file(config_path),
        "generator_code_hash": sha256_file(Path(__file__)),
        "row_count": len(frame),
        "row_file_hash": sha256_file(out / "rows.parquet"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protected": protected,
    }
    atomic_write_json(out / "MANIFEST.json", manifest)
    atomic_write_json(
        repo_root() / "data/manifests" / f"FORGEMM_{profile.upper()}_BUILD.json",
        {**manifest, "path": str(out)},
    )
    return out


def audit() -> dict[str, Any]:
    pointer = repo_root() / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json"
    if not pointer.exists():
        raise RuntimeError("Build development data first")
    out = Path(json.loads(pointer.read_text(encoding="utf-8"))["path"])
    frame = pd.read_parquet(out / "rows.parquet")
    exact_q = frame[frame.duplicated("question_sha256", keep=False)]
    exact_i = frame[frame.duplicated("image_sha256", keep=False)]
    text_rows: list[dict[str, Any]] = []
    for i, (_, left) in enumerate(frame.iterrows()):
        left_ng = _ngrams(str(left.question))
        for j in range(i + 1, len(frame)):
            right = frame.iloc[j]
            if left.split_role == right.split_role:
                continue
            right_ng = _ngrams(str(right.question))
            union = left_ng | right_ng
            similarity = len(left_ng & right_ng) / len(union) if union else 1.0
            if similarity >= 0.8:
                text_rows.append(
                    {
                        "left_id": left.example_id,
                        "right_id": right.example_id,
                        "similarity": similarity,
                        "reason": "template_overlap",
                    }
                )
    phashes = [
        (str(row.example_id), _dhash(Path(str(row.image_path)))) for row in frame.itertuples()
    ]
    image_rows: list[dict[str, Any]] = []
    for i, (left_id, left_hash) in enumerate(phashes):
        for right_id, right_hash in phashes[i + 1 :]:
            distance = (int(left_hash, 16) ^ int(right_hash, 16)).bit_count()
            if distance <= 2:
                image_rows.append(
                    {"left_id": left_id, "right_id": right_id, "dhash_distance": distance}
                )
    report_dir = repo_root() / "reports/analysis"
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(text_rows, columns=["left_id", "right_id", "similarity", "reason"]).to_csv(
        report_dir / "text_near_duplicates.csv", index=False
    )
    pd.DataFrame(image_rows, columns=["left_id", "right_id", "dhash_distance"]).to_csv(
        report_dir / "image_near_duplicates.csv", index=False
    )
    pd.DataFrame(
        [
            {"kind": "question_exact_rows", "count": len(exact_q)},
            {"kind": "image_exact_rows", "count": len(exact_i)},
            {"kind": "text_near_pairs", "count": len(text_rows)},
            {"kind": "image_near_pairs", "count": len(image_rows)},
        ]
    ).to_csv(report_dir / "cross_dataset_overlap.csv", index=False)
    result = {
        "evidence_class": "MEASURED",
        "rows": len(frame),
        "exact_question_rows": len(exact_q),
        "exact_image_rows": len(exact_i),
        "text_near_pairs": len(text_rows),
        "image_near_pairs": len(image_rows),
        "protected_rows_present": bool((frame.split_role == "protected_final").any()),
        "thresholds": {"text_ngram_jaccard": 0.8, "image_dhash_distance": 2},
    }
    atomic_write_json(
        report_dir / "protected_contamination_report.json",
        {**result, "status": "NOT_APPLICABLE_BEFORE_PROTECTED"},
    )
    return result


def profile_data() -> dict[str, Any]:
    pointer = repo_root() / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json"
    build_info = json.loads(pointer.read_text(encoding="utf-8"))
    frame = pd.read_parquet(Path(build_info["path"]) / "rows.parquet")
    sizes = [Image.open(path).size for path in frame.image_path]
    summary = {
        "rows": len(frame),
        "roles": dict(Counter(frame.split_role)),
        "task_families": dict(Counter(frame.task_family)),
        "answer_types": dict(Counter(frame.answer_type)),
        "exposure_classes": dict(Counter(frame.base_exposure_class)),
        "question_length_words": frame.question.str.split().str.len().describe().to_dict(),
        "answer_length_chars": frame.answer.astype(str).str.len().describe().to_dict(),
        "image_width": dict(Counter(width for width, _ in sizes)),
        "image_height": dict(Counter(height for _, height in sizes)),
        "missing": frame.isna().sum().to_dict(),
    }
    report = repo_root() / "reports/analysis/data_eda.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "# ForgeMM development EDA\n\n"
        "Evidence class: MEASURED. Protected data was not generated or accessed.\n\n"
        f"Rows: {len(frame)}\n\nRoles: `{json.dumps(summary['roles'], sort_keys=True)}`\n\n"
        f"Task families: `{json.dumps(summary['task_families'], sort_keys=True)}`\n\n"
        f"Answer types: `{json.dumps(summary['answer_types'], sort_keys=True)}`\n\n"
        "All current images are fixed 384×384 synthetic renders. Template repetition is "
        "intentional for development but is audited across roles; protected families predeclare "
        "structural shifts rather than seed-only shifts.\n",
        encoding="utf-8",
    )
    atomic_write_json(repo_root() / "reports/analysis/data_profile.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlmforge.data")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument(
        "--profile", choices=["development", "protected"], default="development"
    )
    sub.add_parser("audit")
    sub.add_parser("profile")
    sub.add_parser("verify")
    download = sub.add_parser("download")
    download.add_argument("--profile", choices=["lite", "core"], required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build(args.profile))
    elif args.command in {"audit", "verify"}:
        print(json.dumps(audit(), indent=2))
    elif args.command == "profile":
        print(json.dumps(profile_data(), indent=2))
    elif args.command == "download":
        raise RuntimeError(
            "External datasets remain fail-closed until CP02 license pins are verified"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
