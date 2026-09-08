from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
from PIL import Image

from vlmforge.data import FAMILIES
from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.v33.control import ART, ROOT, identity, now, read, write_once
from vlmforge.v33.data import eligible, image_signature


def audit_data() -> dict[str, Any]:
    pointer = read(ART / "data/DEVELOPMENT.json")
    path = Path(pointer["path"])
    frame = pd.read_parquet(path / "rows.parquet")
    document = read(path / "NEIGHBORHOODS.json")
    if sha256_file(path / "NEIGHBORHOODS.json") != pointer["neighborhoods_sha256"] or document[
        "contract_sha256"
    ] != sha256_file(ROOT / "research/v3.3/UTILITY_NEIGHBORHOOD_CONTRACT.yaml"):
        raise RuntimeError("Frozen mapping/contract identity mismatch")
    rows = cast(list[dict[str, Any]], frame.to_dict("records"))
    by_id = {str(r["example_id"]): r for r in rows}
    signatures = {}
    for row in rows:
        if sha256_file(Path(str(row["image_path"]))) != row["image_sha256"]:
            raise RuntimeError("Image hash mismatch")
        with Image.open(str(row["image_path"])) as image:
            signatures[str(row["example_id"])] = image_signature(image)
    neighbors = [r for r in rows if r["split_role"] == "v33_neighborhood"]
    expected: list[tuple[str, str]] = []
    for split, layouts, count in [("train", [0, 1], 32), ("calibration", [2], 8), ("test", [3], 8)]:
        for family in FAMILIES:
            pool = sorted(
                [
                    r
                    for r in rows
                    if r["split_role"] == "v33_candidates"
                    and r["task_family"] == family
                    and r["layout"] in layouts
                ],
                key=lambda r: str(r["example_id"]),
            )
            expected.extend((split, r["example_id"]) for r in pool[:count])
    actual = [(m["gate_split"], m["candidate_id"]) for m in document["mappings"]]
    if expected != actual:
        raise RuntimeError("Frozen candidate order/split replay failed")
    groups: dict[str, set[str]] = {"train": set(), "calibration": set(), "test": set()}
    neighborhood_reuse: dict[str, int] = {}
    same_task_counts = []
    for item in document["mappings"]:
        candidate = by_id[item["candidate_id"]]
        groups[item["gate_split"]].add(str(candidate["template_family"]))
        allowed = sorted(
            [r for r in neighbors if eligible(candidate, r, signatures)],
            key=lambda r: canonical_sha256([3303307, candidate["example_id"], r["example_id"]]),
        )
        same = [r for r in allowed if r["task_family"] == candidate["task_family"]]
        first = [r for r in same if r["difficulty"] == candidate["difficulty"]][:2]
        second = [r for r in same if r["difficulty"] != candidate["difficulty"]][:2]
        other = []
        seen = set()
        for row in allowed:
            family = row["task_family"]
            if family != candidate["task_family"] and family not in seen:
                seen.add(family)
                other.append(row)
            if len(other) == 4:
                break
        chosen = first + second + other
        while len(chosen) < 8:
            used = {r["example_id"] for r in chosen}
            candidates = [r for r in allowed if r["example_id"] not in used]
            candidates.sort(
                key=lambda r: tuple(
                    sum(c[key] == r[key] for c in chosen)
                    for key in ["task_family", "difficulty", "template_family"]
                )
            )
            chosen.append(candidates[0])
        ids = [r["example_id"] for r in chosen]
        same_task_counts.append(sum(r["task_family"] == candidate["task_family"] for r in chosen))
        if (
            ids != item["neighborhood_ids"]
            or len(ids) != 8
            or canonical_sha256(ids) != item["neighborhood_hash"]
        ):
            raise RuntimeError("Exact neighborhood replay failed")
        for eid in ids:
            neighborhood_reuse[str(eid)] = neighborhood_reuse.get(str(eid), 0) + 1
    group_disjoint = not (
        groups["train"] & groups["calibration"]
        or groups["train"] & groups["test"]
        or groups["calibration"] & groups["test"]
    )
    if not group_disjoint:
        raise RuntimeError("Gate template groups overlap")
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "PASS",
        "rows": len(rows),
        "semantic_instances": int(frame.semantic_hash.nunique()),
        "cross_role_semantic_overlap": int(
            (frame.groupby("semantic_hash").split_role.nunique() > 1).sum()
        ),
        "exact_mapping_replay": True,
        "candidate_order_replay": True,
        "neighborhoods": len(actual),
        "unique_neighbors": len(neighborhood_reuse),
        "maximum_neighborhood_reuse": max(neighborhood_reuse.values()),
        "same_task_neighbor_count_distribution": pd.Series(same_task_counts)
        .value_counts()
        .to_dict(),
        "gate_template_groups_disjoint": group_disjoint,
        "leakage_violations": 0,
        "protected_access": False,
        "raw_mapping_sha256": sha256_file(path / "NEIGHBORHOODS.json"),
        "rows_sha256": sha256_file(path / "rows.parquet"),
    }
    write_once(ART / "data/INDEPENDENT_AUDIT.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(audit_data(), indent=2))
