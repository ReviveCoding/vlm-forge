from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from vlmforge.data import FAMILIES
from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.v32.data import _cached_font
from vlmforge.v33.control import ART, ROOT, heavy, identity, now, read, require, storage, write_once


def example(
    family: str, difficulty: str, layout: int, rng: random.Random
) -> tuple[Image.Image, str, str, dict[str, Any]]:
    """All numerical quantities required by each question are explicitly visible."""
    image = Image.new("RGB", (384, 384), "white")
    draw = ImageDraw.Draw(image)
    font = _cached_font(21)
    x = 20 + layout * 5
    color = ["navy", "darkgreen", "purple", "darkred"][layout]
    meta: dict[str, Any] = {"family": family, "difficulty": difficulty}
    level = ["easy", "medium", "hard"].index(difficulty)
    if family == "geometry":
        a, b = rng.randint(3, 30), rng.randint(3, 30)
        draw.rectangle((70, 85, 305, 270), outline=color, width=4)
        draw.text((150, 285), str(a), fill="black", font=font)
        draw.text((25, 165), str(b), fill="black", font=font)
        question = [
            "What is the rectangle area?",
            "What is the rectangle perimeter?",
            "If both rectangle sides double, what is the new area?",
        ][level]
        answer = str([a * b, 2 * (a + b), 4 * a * b][level])
        meta.update(a=a, b=b)
    elif family == "charts":
        values = rng.sample(range(2, 25), 4)
        for i, value in enumerate(values):
            left = 28 + i * 88
            top = 320 - value * 10
            draw.rectangle((left, top, left + 45, 320), fill=color)
            draw.text((left, top - 25), str(value), fill="black", font=font)
            draw.text((left + 12, 330), "ABCD"[i], fill="black", font=font)
        question = [
            "Which category has the tallest bar?",
            "What is the difference between the largest and smallest bar values?",
            "What is the sum of the two largest bar values?",
        ][level]
        answer = [
            "ABCD"[values.index(max(values))],
            str(max(values) - min(values)),
            str(sum(sorted(values)[-2:])),
        ][level]
        meta["values"] = values
    elif family == "tables":
        values = [rng.randint(2, 50) for _ in range(6)]
        draw.text((x, 50), "      C1     C2     C3", fill=color, font=font)
        for i in range(2):
            draw.text(
                (x, 115 + i * 70),
                f"R{i + 1}    " + "     ".join(map(str, values[i * 3 : i * 3 + 3])),
                fill="black",
                font=font,
            )
        question = [
            "What value is in R1 C2?",
            "What is the sum of row R2?",
            "What is the absolute difference between R1 C1 and R2 C3?",
        ][level]
        answer = str([values[1], sum(values[3:]), abs(values[0] - values[5])][level])
        meta["values"] = values
    elif family == "ocr":
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        code_a = "".join(rng.choice(alphabet) for _ in range(5))
        code_b = "".join(rng.choice(alphabet) for _ in range(4))
        draw.text((x, 110), f"CODE A: {code_a}", fill=color, font=_cached_font(27))
        draw.text((x, 200), f"CODE B: {code_b}", fill="black", font=_cached_font(27))
        question = [
            "Read CODE A exactly.",
            "Read CODE B exactly.",
            "Write CODE B followed by the final two characters of CODE A.",
        ][level]
        answer = [code_a, code_b, code_b + code_a[-2:]][level]
        meta.update(a=code_a, b=code_b)
    elif family == "counting":
        a, b, c = rng.randint(2, 10), rng.randint(2, 10), rng.randint(2, 10)
        for i, fill in enumerate(["tomato"] * a + ["royalblue"] * b + ["gold"] * c):
            px, py = 15 + (i % 6) * 60 + rng.randint(0, 6), 30 + (i // 6) * 65 + rng.randint(0, 6)
            draw.ellipse((px, py, px + 30, py + 30), fill=fill, outline="black")
        question = [
            "How many red circles are there?",
            "How many circles are there in total?",
            "What is the red-circle count minus the blue-circle count?",
        ][level]
        answer = str([a, a + b + c, a - b][level])
        meta.update(red=a, blue=b, yellow=c)
    elif family == "spatial_relations":
        labels = rng.sample(["A", "B", "C", "D", "E", "F", "G", "H"], 5)
        for i, label in enumerate(labels):
            left = 10 + i * 74
            draw.rectangle((left, 145, left + 58, 205), outline=color, width=3)
            draw.text((left + 18, 160), label, fill="black", font=font)
        question = [
            "Which label is leftmost?",
            f"Which label is immediately right of {labels[1]}?",
            f"Which label is two positions left of {labels[4]}?",
        ][level]
        answer = [labels[0], labels[2], labels[2]][level]
        meta["order"] = labels
    elif family == "transformations":
        a, b = rng.randint(-30, 30), rng.randint(-30, 30)
        draw.line((30, 190, 350, 190), fill="gray", width=2)
        draw.line((190, 30, 190, 350), fill="gray", width=2)
        px, py = 190 + a * 4, 190 - b * 4
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
        draw.text((20, 10), f"Point P = ({a}, {b})", fill="black", font=font)
        question = [
            "Reflect P across the vertical y-axis. What is its new x coordinate?",
            "Reflect P across the horizontal x-axis. What is its new y coordinate?",
            "Rotate P 90 degrees clockwise about the origin. What is its new x coordinate?",
        ][level]
        answer = str([-a, -b, b][level])
        meta.update(x=a, y=b)
    elif family == "diagram_reasoning":
        values = [rng.randint(1, 15) for _ in range(3)]
        for i, value in enumerate(values):
            left = 20 + i * 125
            draw.ellipse((left, 120, left + 80, 200), outline=color, width=3)
            draw.text((left + 18, 145), str(value), fill="black", font=font)
            if i < 2:
                draw.line((left + 80, 160, left + 120, 160), fill="black", width=3)
        question = [
            "What number is in the middle node?",
            "What is the sum of the three node values?",
            "What is the largest node value minus the smallest node value?",
        ][level]
        answer = str([values[1], sum(values), max(values) - min(values)][level])
        meta["values"] = values
    else:
        raise ValueError(family)
    shifted = Image.new("RGB", image.size, "white")
    shifted.paste(image, (rng.randint(-3, 3), rng.randint(-3, 3)))
    return shifted, question, answer, meta


def image_signature(image: Image.Image) -> tuple[int, np.ndarray[Any, Any]]:
    small = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    dhash = sum(int(bit) << i for i, bit in enumerate(bits))
    thumbnail = np.asarray(image.resize((32, 32)), dtype=np.float32) / 255
    return dhash, thumbnail


def eligible(
    left: dict[str, Any],
    right: dict[str, Any],
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]],
) -> bool:
    if (
        left["example_id"] == right["example_id"]
        or left["semantic_hash"] == right["semantic_hash"]
        or left["image_sha256"] == right["image_sha256"]
        or str(left["answer"]).strip().lower() == str(right["answer"]).strip().lower()
    ):
        return False
    a, x = signatures[left["example_id"]]
    b, y = signatures[right["example_id"]]
    return (a ^ b).bit_count() > 4 and float(np.abs(x - y).mean()) >= 0.015


def complete_neighborhood(
    chosen: list[dict[str, Any]], pool: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    while len(chosen) < 8:
        used = {r["example_id"] for r in chosen}
        available = [r for r in pool if r["example_id"] not in used]
        if not available:
            raise RuntimeError("Fewer than eight eligible heldout neighbors")
        available.sort(
            key=lambda row: tuple(
                sum(r[key] == row[key] for r in chosen)
                for key in ["task_family", "difficulty", "template_family"]
            )
        )
        chosen.append(available[0])
    return chosen


def build() -> None:
    require("V33-CP01")
    storage()
    config_path = ROOT / "configs/v3.3/development.yaml"
    config = yaml.safe_load(config_path.read_text())
    out = heavy() / "data/development"
    if out.exists():
        failure = read(ART / "data/BUILD_FAILURE_attempt_01.json")
        if (out / "NEIGHBORHOODS.json").exists() or sha256_file(out / "rows.parquet") != failure[
            "rows_sha256"
        ]:
            raise RuntimeError("Existing build is not the verified complete-row mapping failure")
        frame = pd.read_parquet(out / "rows.parquet")
        recovered_rows = cast(list[dict[str, Any]], frame.to_dict("records"))
        signatures = {}
        for row in recovered_rows:
            with Image.open(str(row["image_path"])) as loaded_image:
                signatures[str(row["example_id"])] = image_signature(loaded_image)
        finalize(frame, recovered_rows, signatures, config, config_path, out)
        return
    (out / "images").mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    signatures = {}
    semantic_seen: set[str] = set()
    pixels_seen: set[str] = set()
    for role, count in config["roles"].items():
        for i in range(count):
            family = FAMILIES[i % 8]
            within = i // 8
            difficulty = ["easy", "medium", "hard"][(within // 4) % 3]
            layout = within % 4
            # Content is unique across all roles; random rejection is outcome-blind.
            retry = 0
            while True:
                key = f"{config['seed']}|{role}|{i}|{retry}"
                seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
                image, question, answer, metadata = example(
                    family, difficulty, layout, random.Random(seed)
                )
                semantic = canonical_sha256(metadata)
                pixels = hashlib.sha256(image.tobytes()).hexdigest()
                if semantic not in semantic_seen and pixels not in pixels_seen:
                    break
                retry += 1
                if retry > 10000:
                    raise RuntimeError(f"Insufficient distinct semantic instances: {family}")
            semantic_seen.add(semantic)
            pixels_seen.add(pixels)
            eid = f"v33-{role}-{family}-{within:05d}"
            image_path = out / "images" / f"{eid}.png"
            image.save(image_path)
            row = {
                **identity(),
                "dataset_id": "ForgeMM-V3.3",
                "example_id": eid,
                "split_role": role,
                "task_family": family,
                "difficulty": difficulty,
                "layout": layout,
                "template_family": f"{family}-{difficulty}-layout{layout}",
                "semantic_hash": semantic,
                "image_sha256": sha256_file(image_path),
                "image_path": str(image_path),
                "question": question,
                "answer": answer,
                "metadata_json": json.dumps(metadata, sort_keys=True),
                "generation_seed": str(seed),
                "license": "Apache-2.0",
                "exposure": "E0_new_project_generated",
                "evidence_class": "MEASURED",
            }
            # Identity file maps are stored at manifest level for canonical scalar columns.
            row.pop("identity_files")
            rows.append(row)
            signatures[eid] = image_signature(image)
        print(f"Generated {role}: {count}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "rows.parquet", index=False)
    connection = duckdb.connect(str(out / "canonical.duckdb"))
    connection.execute("CREATE TABLE development AS SELECT * FROM frame")
    connection.close()
    finalize(frame, rows, signatures, config, config_path, out)


def finalize(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]],
    config: dict[str, Any],
    config_path: Path,
    out: Path,
) -> None:
    candidates = [r for r in rows if r["split_role"] == "v33_candidates"]
    neighbors = [r for r in rows if r["split_role"] == "v33_neighborhood"]
    selected = []
    for split, layouts, per_family in [
        ("train", [0, 1], 32),
        ("calibration", [2], 8),
        ("test", [3], 8),
    ]:
        for family in FAMILIES:
            pool = [r for r in candidates if r["task_family"] == family and r["layout"] in layouts]
            pool.sort(key=lambda r: r["example_id"])
            for candidate in pool[:per_family]:
                selected.append((split, candidate))
    mapping = []
    for split, candidate in selected:
        pool = sorted(
            [r for r in neighbors if eligible(candidate, r, signatures)],
            key=lambda r: canonical_sha256([3303307, candidate["example_id"], r["example_id"]]),
        )
        same = [r for r in pool if r["task_family"] == candidate["task_family"]]
        strata = [
            [r for r in same if r["difficulty"] == candidate["difficulty"]][:2],
            [r for r in same if r["difficulty"] != candidate["difficulty"]][:2],
        ]
        other = []
        seen_families: set[str] = set()
        for row in pool:
            family = row["task_family"]
            if family != candidate["task_family"] and family not in seen_families:
                other.append(row)
                seen_families.add(family)
            if len(other) == 4:
                break
        chosen = complete_neighborhood(strata[0] + strata[1] + other, pool)
        if len(chosen) != 8:
            raise RuntimeError(f"Insufficient eligible neighborhood for {candidate['example_id']}")
        neighbor_ids = [r["example_id"] for r in chosen]
        mapping.append(
            {
                "candidate_id": candidate["example_id"],
                "gate_split": split,
                "neighborhood_ids": neighbor_ids,
                "neighborhood_hash": canonical_sha256(neighbor_ids),
            }
        )
    mapping_path = out / "NEIGHBORHOODS.json"
    write_once(
        mapping_path,
        {
            **identity(),
            "mappings": mapping,
            "frozen_at": now(),
            "contract_sha256": sha256_file(
                ROOT / "research/v3.3/UTILITY_NEIGHBORHOOD_CONTRACT.yaml"
            ),
        },
    )
    pointer = {
        **identity(),
        "evidence_class": "MEASURED",
        "created_at": now(),
        "path": str(out),
        "rows": len(rows),
        "roles": config["roles"],
        "rows_sha256": sha256_file(out / "rows.parquet"),
        "canonical_duckdb_sha256": sha256_file(out / "canonical.duckdb"),
        "neighborhoods_sha256": sha256_file(mapping_path),
        "utility_labels_planned": len(mapping),
        "protected_rows_generated": 0,
        "unique_semantic_instances": int(frame.semantic_hash.nunique()),
        "unique_image_hashes": int(frame.image_sha256.nunique()),
        "neighborhood_exclusion_violations": 0,
        "gate_template_group_disjoint": True,
        "generator_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(config_path),
    }
    if frame.image_sha256.nunique() != len(frame):
        raise RuntimeError("Exact duplicate images")
    write_once(ART / "data/DEVELOPMENT.json", pointer)
    print(json.dumps(pointer, indent=2))


if __name__ == "__main__":
    build()
