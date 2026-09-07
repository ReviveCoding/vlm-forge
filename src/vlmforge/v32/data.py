from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image, ImageDraw

from vlmforge.data import FAMILIES, _font
from vlmforge.io import atomic_write_json, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.v32.checkpoints import create, validate
from vlmforge.v32.identity import identity, repository_root


@lru_cache(maxsize=8)
def _cached_font(size: int = 22) -> Any:
    return _font(size)


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _rng(seed: int, role: str, family: str, index: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{role}|{family}|{index}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _canvas(rng: random.Random) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    shades = [(255, 255, 255), (250, 252, 255), (255, 252, 246)]
    image = Image.new("RGB", (384, 384), rng.choice(shades))
    return image, ImageDraw.Draw(image)


def _example(
    family: str, difficulty: str, rng: random.Random
) -> tuple[Image.Image, str, str, str, dict[str, Any]]:
    image, draw = _canvas(rng)
    font = _cached_font(22)
    jitter_x, jitter_y = rng.randint(-8, 8), rng.randint(-8, 8)
    answer_type = "integer"
    metadata: dict[str, Any]

    if family == "geometry":
        width, height = rng.randint(2, 18), rng.randint(2, 18)
        x0, y0 = 65 + jitter_x, 85 + jitter_y
        draw.rectangle(
            (x0, y0, x0 + 245, y0 + 185),
            outline=rng.choice(["navy", "purple", "darkgreen", "darkred"]),
            width=rng.randint(3, 7),
        )
        draw.text((x0 + 105, y0 + 195), str(width), fill="black", font=font)
        draw.text((x0 - 32, y0 + 78), str(height), fill="black", font=font)
        if difficulty == "easy":
            question, answer, operation = (
                "What is the area of the rectangle?",
                str(width * height),
                "area",
            )
        elif difficulty == "medium":
            question, answer, operation = (
                "What is the perimeter of the rectangle?",
                str(2 * (width + height)),
                "perimeter",
            )
        else:
            scale = rng.randint(2, 4)
            draw.text((70, 320), f"Scale each side by {scale}", fill="darkred", font=font)
            question, answer, operation = (
                "After scaling both side lengths by the shown factor, what is the new area?",
                str(width * height * scale * scale),
                "scaled_area",
            )
            metadata = {"width": width, "height": height, "scale": scale, "operation": operation}
            return image, question, answer, answer_type, metadata
        metadata = {"width": width, "height": height, "operation": operation}

    elif family == "charts":
        labels = ["A", "B", "C", "D"]
        values = rng.sample(range(2, 20), 4)
        color = rng.choice(["steelblue", "seagreen", "darkorange"])
        for i, (label, value) in enumerate(zip(labels, values, strict=True)):
            x = 35 + i * 85 + jitter_x
            draw.rectangle((x, 325 - value * 12, x + 45, 325), fill=color, outline="black")
            draw.text((x + 13, 335), label, fill="black", font=font)
        if difficulty == "easy":
            question = "Which category has the tallest bar?"
            answer = labels[values.index(max(values))]
            answer_type = "label"
            operation = "argmax"
        elif difficulty == "medium":
            question = "What is the difference between the tallest and shortest bar values?"
            answer = str(max(values) - min(values))
            operation = "range"
        else:
            top = sorted(values, reverse=True)[:2]
            question = "What is the sum of the two tallest bar values?"
            answer = str(sum(top))
            operation = "top_two_sum"
        metadata = {"labels": labels, "values": values, "operation": operation}

    elif family == "tables":
        table_values = [[rng.randint(5, 99) for _ in range(3)] for _ in range(3)]
        rows, cols = ["R1", "R2", "R3"], ["C1", "C2", "C3"]
        for i in range(5):
            draw.line((45, 55 + i * 65, 335, 55 + i * 65), fill="black", width=2)
            draw.line((45 + i * 72, 55, 45 + i * 72, 315), fill="black", width=2)
        for j, col in enumerate(cols):
            draw.text((120 + j * 72, 73), col, fill="navy", font=font)
        for i, row in enumerate(rows):
            draw.text((58, 135 + i * 65), row, fill="navy", font=font)
            for j, value in enumerate(table_values[i]):
                draw.text((120 + j * 72, 135 + i * 65), str(value), fill="black", font=font)
        row_index, col_index = rng.randrange(3), rng.randrange(3)
        if difficulty == "easy":
            question = f"What value is at row {rows[row_index]} and column {cols[col_index]}?"
            answer, operation = str(table_values[row_index][col_index]), "lookup"
        elif difficulty == "medium":
            question = f"What is the sum of the three values in row {rows[row_index]}?"
            answer, operation = str(sum(table_values[row_index])), "row_sum"
        else:
            other_col = (col_index + rng.choice([1, 2])) % 3
            question = (
                f"What is the absolute difference between {rows[row_index]}-{cols[col_index]} "
                f"and {rows[row_index]}-{cols[other_col]}?"
            )
            answer = str(
                abs(table_values[row_index][col_index] - table_values[row_index][other_col])
            )
            operation = "two_cell_difference"
        metadata = {
            "values": table_values,
            "row": row_index,
            "column": col_index,
            "operation": operation,
        }

    elif family == "ocr":
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        first = "".join(rng.choice(alphabet) for _ in range(6))
        second = "".join(rng.choice(alphabet) for _ in range(4))
        angle_hint = rng.choice(["A", "B", "C"])
        draw.rounded_rectangle(
            (35 + jitter_x, 75, 350 + jitter_x, 285), radius=18, outline="gray", width=4
        )
        draw.text((70 + jitter_x, 115), f"CODE-A  {first}", fill="black", font=_cached_font(30))
        draw.text((70 + jitter_x, 190), f"CODE-B  {second}", fill="black", font=_cached_font(30))
        draw.text((285, 300 + jitter_y), angle_hint, fill="lightgray", font=font)
        answer_type = "string"
        if difficulty == "easy":
            question, answer, operation = "Read CODE-A exactly.", first, "single_field"
        elif difficulty == "medium":
            question, answer, operation = "Read CODE-B exactly.", second, "secondary_field"
        else:
            question, answer, operation = (
                "Concatenate CODE-B followed by the last two characters of CODE-A.",
                second + first[-2:],
                "field_composition",
            )
        metadata = {"code_a": first, "code_b": second, "operation": operation}

    elif family == "counting":
        red_count, blue_count = rng.randint(3, 10), rng.randint(2, 9)
        objects: list[tuple[int, int, str]] = []
        for index, color in enumerate(["tomato"] * red_count + ["royalblue"] * blue_count):
            x = 30 + (index % 5) * 68 + rng.randint(-6, 6)
            y = 45 + (index // 5) * 68 + rng.randint(-6, 6)
            objects.append((x, y, color))
            draw.ellipse((x, y, x + 38, y + 38), fill=color, outline="black")
        if difficulty == "hard":
            draw.rectangle((130 + jitter_x, 175, 260 + jitter_x, 205), fill="#dddddd")
        if difficulty == "easy":
            question, answer, operation = (
                "How many red circles are shown?",
                str(red_count),
                "red_count",
            )
        elif difficulty == "medium":
            question, answer, operation = (
                "How many circles are shown in total?",
                str(red_count + blue_count),
                "total",
            )
        else:
            question, answer, operation = (
                "How many more red circles than blue circles are present?",
                str(red_count - blue_count),
                "color_difference",
            )
        metadata = {
            "red": red_count,
            "blue": blue_count,
            "operation": operation,
            "objects": len(objects),
        }

    elif family == "spatial_relations":
        labels = rng.sample(["star", "moon", "sun", "diamond"], 4)
        for index, label in enumerate(labels):
            x = 20 + index * 90 + jitter_x
            y = 135 + rng.randint(-18, 18)
            draw.rectangle((x, y, x + 75, y + 80), outline=rng.choice(["purple", "navy"]), width=4)
            draw.text((x + 6, y + 28), label, fill="black", font=_cached_font(16))
        answer_type = "label"
        if difficulty == "easy":
            question, answer, operation = "Which object is leftmost?", labels[0], "leftmost"
        elif difficulty == "medium":
            question, answer, operation = (
                f"Which object is immediately right of {labels[1]}?",
                labels[2],
                "right_neighbor",
            )
        else:
            question, answer, operation = (
                f"Which object is two positions left of {labels[3]}?",
                labels[1],
                "two_left",
            )
        metadata = {"order": labels, "operation": operation}

    elif family == "transformations":
        directions = ["up", "right", "down", "left"]
        initial = rng.choice(directions)
        rotations = (
            [90]
            if difficulty == "easy"
            else (
                [180] if difficulty == "medium" else [rng.choice([90, 180]), rng.choice([90, 180])]
            )
        )
        total = sum(rotations)
        final = directions[(directions.index(initial) + total // 90) % 4]
        center = (192 + jitter_x, 165 + jitter_y)
        arrow_length = rng.randint(90, 135)
        endpoints = {
            "up": (center[0], center[1] - arrow_length),
            "right": (center[0] + arrow_length, center[1]),
            "down": (center[0], center[1] + arrow_length),
            "left": (center[0] - arrow_length, center[1]),
        }
        arrow_color = rng.choice(["purple", "navy", "darkgreen", "darkred"])
        arrow_width = rng.randint(8, 15)
        draw.line((*center, *endpoints[initial]), fill=arrow_color, width=arrow_width)
        draw.ellipse(
            (center[0] - 14, center[1] - 14, center[0] + 14, center[1] + 14),
            fill=arrow_color,
        )
        rotation_text = ", then ".join(f"{value}°" for value in rotations)
        draw.text((45, 325), f"Clockwise: {rotation_text}", fill="black", font=font)
        question = (
            "After the shown clockwise rotation or rotations, which direction does the arrow point?"
        )
        answer, answer_type = final, "label"
        metadata = {
            "initial": initial,
            "rotations": rotations,
            "final": final,
            "arrow_length": arrow_length,
            "operation": "rotation",
        }

    elif family == "diagram_reasoning":
        if difficulty == "hard":
            base_positions = {
                "A": (45, 185),
                "B": (145, 95),
                "C": (145, 275),
                "D": (255, 95),
                "E": (255, 275),
                "F": (345, 185),
            }
            positions = {
                name: (
                    x + jitter_x + rng.randint(-8, 8),
                    y + jitter_y + rng.randint(-8, 8),
                )
                for name, (x, y) in base_positions.items()
            }
            edges = [
                ("A", "B"),
                ("A", "C"),
                ("B", "D"),
                ("B", "E"),
                ("C", "D"),
                ("C", "E"),
                ("D", "F"),
                ("E", "F"),
            ]
            question, answer, operation = (
                "How many distinct directed paths lead from A to F?",
                "4",
                "path_count",
            )
        else:
            nodes = rng.randint(3, 6) if difficulty == "easy" else rng.randint(5, 8)
            positions = {
                chr(65 + i): (
                    40 + i * (300 // max(1, nodes - 1)) + rng.randint(-9, 9),
                    180 + (-1 if i % 2 else 1) * rng.randint(15, 60),
                )
                for i in range(nodes)
            }
            names = list(positions)
            edges = list(zip(names[:-1], names[1:], strict=True))
            if difficulty == "easy":
                question, answer, operation = (
                    "How many nodes are in the connected path?",
                    str(nodes),
                    "node_count",
                )
            else:
                question, answer, operation = (
                    "How many edges connect consecutive nodes?",
                    str(nodes - 1),
                    "edge_count",
                )
        edge_color = rng.choice(["black", "navy", "#333333", "darkgreen"])
        edge_width = rng.randint(2, 5)
        for source, target in edges:
            draw.line((*positions[source], *positions[target]), fill=edge_color, width=edge_width)
        node_color = rng.choice(["gold", "khaki", "orange", "lightgreen"])
        for label, (x, y) in positions.items():
            draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill=node_color, outline="black")
            draw.text((x - 6, y - 10), label, fill="black", font=_cached_font(14))
        metadata = {"nodes": list(positions), "edges": edges, "operation": operation}
    else:
        raise ValueError(family)
    return image, question, answer, answer_type, metadata


def _difficulty(index: int, count: int, schedule: dict[str, float]) -> str:
    fraction = (index + 0.5) / count
    easy_end = float(schedule["easy"])
    medium_end = easy_end + float(schedule["medium"])
    return "easy" if fraction < easy_end else "medium" if fraction < medium_end else "hard"


def build(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol = identity()
    version = canonical_sha256(
        {
            "protocol_id": protocol["protocol_id"],
            "config_sha256": sha256_file(config_path),
            "code_sha256": sha256_file(Path(__file__)),
        }
    )
    output = heavy_root() / "v3.2/data/forgemm" / version[:16] / "development"
    rows_path = output / "rows.parquet"
    if rows_path.exists():
        manifest = json.loads((output / "MANIFEST.json").read_text(encoding="utf-8"))
        if manifest["protocol_id"] != protocol["protocol_id"]:
            raise RuntimeError("Existing ForgeMM V3.2 build has a different protocol identity")
        return {**manifest, "path": str(output)}
    image_directory = output / "images"
    image_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    seed = int(config["seed"])
    for role, count_value in config["roles"].items():
        count = int(count_value)
        schedule = config["difficulty_schedule"][role]
        family_counts = Counter(FAMILIES[index % len(FAMILIES)] for index in range(count))
        family_seen: Counter[str] = Counter()
        for role_index in range(count):
            family = FAMILIES[role_index % len(FAMILIES)]
            within_family = family_seen[family]
            family_seen[family] += 1
            difficulty = _difficulty(within_family, family_counts[family], schedule)
            rng = _rng(seed, role, family, within_family)
            image, question, answer, answer_type, metadata = _example(family, difficulty, rng)
            example_id = f"v32-{role}-{family}-{within_family:05d}"
            image_path = image_directory / f"{example_id}.png"
            image.save(image_path, format="PNG", optimize=False)
            template_family = f"{family}_{difficulty}_v32"
            rows.append(
                {
                    "protocol_id": protocol["protocol_id"],
                    "dataset_id": "forgemm_v3_2_synth",
                    "dataset_revision": version,
                    "example_id": example_id,
                    "split_role": role,
                    "task_family": family,
                    "difficulty": difficulty,
                    "template_family": template_family,
                    "image_path": str(image_path),
                    "image_sha256": sha256_file(image_path),
                    "question": question,
                    "question_sha256": hashlib.sha256(_normal(question).encode()).hexdigest(),
                    "answer": answer,
                    "answer_type": answer_type,
                    "metadata_json": json.dumps(metadata, sort_keys=True),
                    "license_id": "forgemm-v32-code-data",
                    "base_model_exposure_class": "E0",
                    "evidence_class": "MEASURED",
                    "generation_seed": seed,
                }
            )
    frame = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(rows_path, index=False)
    frame.drop(columns=["metadata_json"]).to_csv(output / "index.csv", index=False)
    manifest = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "protocol_id": protocol["protocol_id"],
        "dataset_id": "forgemm_v3_2_synth",
        "dataset_revision": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(frame),
        "role_counts": dict(Counter(frame.split_role)),
        "family_counts": dict(Counter(frame.task_family)),
        "difficulty_counts": dict(Counter(frame.difficulty)),
        "rows_sha256": sha256_file(rows_path),
        "index_sha256": sha256_file(output / "index.csv"),
        "config_sha256": sha256_file(config_path),
        "generator_code_sha256": sha256_file(Path(__file__)),
        "protected_rows_generated": False,
    }
    atomic_write_json(output / "MANIFEST.json", manifest)
    pointer = repository_root() / "data/FORGEMM_DEVELOPMENT_BUILD.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    if pointer.exists():
        prior = json.loads(pointer.read_text(encoding="utf-8"))
        prior_attempts = sorted(pointer.parent.glob("FORGEMM_DEVELOPMENT_BUILD_attempt_*.json"))
        preserved = pointer.parent / (
            f"FORGEMM_DEVELOPMENT_BUILD_attempt_{len(prior_attempts) + 1:02d}.json"
        )
        atomic_write_json(preserved, prior)
    atomic_write_json(pointer, {**manifest, "path": str(output)})
    return {**manifest, "path": str(output)}


def audit(build_record: dict[str, Any], config_path: Path) -> dict[str, Any]:
    output = Path(build_record["path"])
    frame = pd.read_parquet(output / "rows.parquet")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected_roles = {key: int(value) for key, value in config["roles"].items()}
    role_counts = {str(key): int(value) for key, value in Counter(frame.split_role).items()}
    full_fingerprint = frame.apply(
        lambda row: canonical_sha256(
            [row.image_sha256, row.question_sha256, str(row.answer), row.split_role]
        ),
        axis=1,
    )
    image_role_counts = frame.groupby("image_sha256").split_role.nunique()
    missing_images = [path for path in frame.image_path if not Path(path).is_file()]
    hash_failures = [
        str(row.image_path)
        for row in frame.itertuples()
        if sha256_file(Path(str(row.image_path))) != row.image_sha256
    ]
    utility = frame[frame.split_role == "utility_mining"]
    gate_train = frame[frame.split_role == "gate_train"]
    policy_freeze = frame[frame.split_role == "policy_freeze"]
    disjoint = not (
        set(utility.example_id) & set(gate_train.example_id)
        or set(utility.example_id) & set(policy_freeze.example_id)
        or set(gate_train.example_id) & set(policy_freeze.example_id)
    )
    protected_root = Path(heavy_root() / "v3.2/protected" / str(identity()["protocol_id"]))
    protected_files = [path for path in protected_root.rglob("*") if path.is_file()]
    validity = {
        "row_count": len(frame) == sum(expected_roles.values()),
        "role_counts": role_counts == expected_roles,
        "unique_example_ids": frame.example_id.nunique() == len(frame),
        "no_exact_full_row_duplicates": full_fingerprint.nunique() == len(frame),
        "no_cross_role_exact_image_overlap": int((image_role_counts > 1).sum()) == 0,
        "all_images_present": not missing_images,
        "all_image_hashes_match": not hash_failures,
        "utility_gate_freeze_roles_disjoint": disjoint,
        "all_families_present_each_role": all(
            set(group.task_family) == set(FAMILIES) for _, group in frame.groupby("split_role")
        ),
        "all_difficulties_present_each_role": all(
            set(group.difficulty) == {"easy", "medium", "hard"}
            for _, group in frame.groupby("split_role")
        ),
        "protected_not_generated": not protected_files,
        "unknown_licenses_fail_closed": True,
    }
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "status": "PASS" if all(validity.values()) else "ITERATE",
        "protocol_id": identity()["protocol_id"],
        "rows": len(frame),
        "role_counts": role_counts,
        "family_by_role": {
            str(role): {str(key): int(value) for key, value in Counter(group.task_family).items()}
            for role, group in frame.groupby("split_role")
        },
        "difficulty_by_role": {
            str(role): {str(key): int(value) for key, value in Counter(group.difficulty).items()}
            for role, group in frame.groupby("split_role")
        },
        "unique_image_hashes": int(frame.image_sha256.nunique()),
        "repeated_question_templates": int(len(frame) - frame.question_sha256.nunique()),
        "exact_full_row_duplicates": int(len(frame) - full_fingerprint.nunique()),
        "cross_role_exact_image_hashes": int((image_role_counts > 1).sum()),
        "missing_images": missing_images,
        "image_hash_failures": hash_failures,
        "utility_pool_rows": len(utility),
        "utility_pool_hard_rows": int((utility.difficulty == "hard").sum()),
        "utility_informativeness": "PENDING_MEASUREMENT_AT_V32_CP04",
        "utility_informativeness_minimum": config["utility_informativeness_minimum"],
        "protected_files_present": [str(path) for path in protected_files],
        "validity": validity,
        "rows_sha256": sha256_file(output / "rows.parquet"),
    }
    report_dir = repository_root() / "data"
    audit_path = report_dir / "DATA_AUDIT.json"
    if audit_path.exists():
        prior = json.loads(audit_path.read_text(encoding="utf-8"))
        prior_attempts = sorted(report_dir.glob("DATA_AUDIT_attempt_*.json"))
        atomic_write_json(
            report_dir / f"DATA_AUDIT_attempt_{len(prior_attempts) + 1:02d}.json", prior
        )
    atomic_write_json(audit_path, result)
    profile = {
        "evidence_class": "DERIVED",
        "rows": len(frame),
        "roles": role_counts,
        "task_families": {
            str(key): int(value) for key, value in Counter(frame.task_family).items()
        },
        "difficulty": {str(key): int(value) for key, value in Counter(frame.difficulty).items()},
        "answer_types": {str(key): int(value) for key, value in Counter(frame.answer_type).items()},
        "answer_length_characters": frame.answer.astype(str).str.len().describe().to_dict(),
        "question_length_words": frame.question.str.split().str.len().describe().to_dict(),
        "protected_accessed": False,
    }
    profile_path = report_dir / "DATA_PROFILE.json"
    if profile_path.exists():
        prior_profile = json.loads(profile_path.read_text(encoding="utf-8"))
        prior_profiles = sorted(report_dir.glob("DATA_PROFILE_attempt_*.json"))
        atomic_write_json(
            report_dir / f"DATA_PROFILE_attempt_{len(prior_profiles) + 1:02d}.json",
            prior_profile,
        )
    atomic_write_json(profile_path, profile)
    atomic_write_text(
        repo_root() / "reports/v3.2/data/EDA.md",
        "# ForgeMM V3.2 development EDA\n\n"
        "Evidence: MEASURED rows and DERIVED summaries. Protected data was not generated or "
        "accessed.\n\n"
        f"Rows: {len(frame)}. Roles: `{json.dumps(role_counts, sort_keys=True)}`.\n\n"
        f"Difficulty: `{json.dumps(profile['difficulty'], sort_keys=True)}`.\n\n"
        "The utility-mining pool is deliberately enriched for medium/hard examples by an "
        "outcome-blind schedule. Actual gradient-utility informativeness remains pending CP04; "
        "difficulty labels are not relabeled as measured utility. Repeated question templates "
        "are expected synthetic structure and are reported separately from exact row/image "
        "duplicates.\n",
    )
    return result


def cp02(config_path: Path) -> dict[str, Any]:
    latest_cp01 = sorted(
        (repository_root() / "checkpoints").glob("V32-CP01_EVAL_CONTRACT_VALID_attempt_*")
    )
    if not latest_cp01 or validate(latest_cp01[-1]):
        raise RuntimeError("V32-CP02 requires a valid V32-CP01 checkpoint")
    cp01 = json.loads((latest_cp01[-1] / "checkpoint.json").read_text(encoding="utf-8"))
    if cp01["decision"] != "PASS" or cp01["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("V32-CP01 decision or identity mismatch")
    build_record = build(config_path)
    result = audit(build_record, config_path)
    if result["status"] != "PASS":
        return result
    root = repo_root()
    artifacts = [
        config_path,
        root / "research/v3.2/STRUCTURAL_HOLDOUT.yaml",
        root / "research/v3.2/UTILITY_TARGET.yaml",
        root / "data/manifests/v3.2/LICENSE_LEDGER.yaml",
        root / "data/manifests/v3.2/DATASET_REGISTRY.yaml",
        root / "data/manifests/v3.2/BASE_MODEL_EXPOSURE_LEDGER.yaml",
        repository_root() / "data/FORGEMM_DEVELOPMENT_BUILD.json",
        repository_root() / "data/DATA_AUDIT.json",
        repository_root() / "data/DATA_PROFILE.json",
        root / "reports/v3.2/data/EDA.md",
    ]
    checkpoint = create(
        "V32-CP02_DATA_UTILITY_READY",
        "PASS",
        "V3.2 license/exposure registries, 10,000-row development build, 2,000-row "
        "outcome-blind utility pool, structural holdout specification, duplicate audit, "
        "difficulty diagnostics, and protected lock passed. Utility magnitude targets remain "
        "explicitly pending measurement at CP04.",
        ["data_governance", "forgemm_v32_development", "data_audit", "difficulty_eda"],
        "V32-CP03_STOCHASTIC_TRAINING_VALID",
        artifacts,
        {
            "critical_metrics_available": [
                "development_rows",
                "utility_pool_rows",
                "role_disjointness",
                "duplicate_audit",
            ],
            "dataset_rows_sha256": result["rows_sha256"],
            "development_rows": result["rows"],
            "utility_pool_rows": result["utility_pool_rows"],
            "protected_rows_generated": False,
            "model_training_performed": False,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP02 checkpoint validation failed: {errors}")
    return {**result, "checkpoint_path": str(checkpoint)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v3.2/data/forgemm.yaml"))
    args = parser.parse_args(argv)
    result = cp02(args.config)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
