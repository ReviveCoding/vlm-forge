from __future__ import annotations

import json
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vlmforge.io import sha256_file
from vlmforge.v34.control import (
    ART,
    ROOT,
    heavy,
    identity,
    now,
    require,
    storage,
    verify_context,
    write_once,
)
from vlmforge.v34.utility import ETAS, STATE_IDS, read_records


def eta_statistics(frame: pd.DataFrame) -> list[dict[str, Any]]:
    statistics = []
    prior_harmful_rate: float | None = None
    for eta in ETAS:
        selected = frame[frame.eta_requested == eta]
        pivot = selected.pivot(
            index="candidate_id", columns="state_id", values="utility_local"
        )
        agreements = [
            float(np.mean(np.sign(pivot[left]) == np.sign(pivot[right])))
            for left, right in combinations(STATE_IDS, 2)
        ]
        harmful_rate = float((selected.utility_local <= -0.001).mean())
        statistics.append(
            {
                "eta": eta,
                "pooled_mean_utility": float(selected.utility_local.mean()),
                "pooled_median_utility": float(selected.utility_local.median()),
                "pooled_harmful_rate": harmful_rate,
                "next_smaller_eta_harmful_rate": prior_harmful_rate,
                "pooled_cross_state_sign_agreement": float(np.mean(agreements)),
            }
        )
        prior_harmful_rate = harmful_rate
    return statistics


def select_global_eta(
    frame: pd.DataFrame, harmful_rate_tolerance: float
) -> tuple[float, list[dict[str, Any]]]:
    statistics = eta_statistics(frame)
    for item in statistics:
        prior = item["next_smaller_eta_harmful_rate"]
        item["qualifies"] = bool(
            item["pooled_mean_utility"] > 0
            and (prior is None or item["pooled_harmful_rate"] - prior <= harmful_rate_tolerance)
            and item["pooled_cross_state_sign_agreement"] >= 0.65
        )
    qualified = [item for item in statistics if item["qualifies"]]
    if not qualified:
        return ETAS[0], statistics
    selected = sorted(
        qualified,
        key=lambda item: (-item["pooled_median_utility"], item["eta"]),
    )[0]
    return float(selected["eta"]), statistics


def main() -> None:
    verify_context()
    require("V34-CP05_CROSS_STATE_REPLICATION_VALID")
    contract_path = ROOT / "research/v3.4/ORACLE_ENDPOINT.yaml"
    contract = yaml.safe_load(contract_path.read_text())
    raw = heavy() / "evidence/development/transactions.jsonl"
    records = read_records(raw)
    if len(records) != 2304:
        raise RuntimeError("Global eta selection requires all 2304 development cells")
    frame = pd.DataFrame(records)
    tolerance = float(contract["global_eta_harmful_rate_tolerance"])
    selected, statistics = select_global_eta(frame, tolerance)
    qualified = [item for item in statistics if item["qualifies"]]
    result = {
        **identity(),
        "evidence_class": "DERIVED",
        "timestamp": now(),
        "selected_eta": selected,
        "no_stable_positive_eta_qualified": not qualified,
        "selection_cohort": "development_only",
        "replication_used_for_selection": False,
        "harmful_rate_tolerance": tolerance,
        "statistics": statistics,
        "development_transactions_sha256": sha256_file(raw),
        "cp04_analysis_sha256": sha256_file(
            ART / "analysis/CP04_MULTISCALE_TASKLOCAL.json"
        ),
        "contract_sha256": sha256_file(contract_path),
        "protected_data_accessed": False,
        **storage(),
    }
    output = ART / "frozen/GLOBAL_ETA.json"
    write_once(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
