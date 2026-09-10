from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/mnt/c/Users/bjw-0/Downloads/vlm-forge")
HEAVY_ROOT = Path("/home/bjw-0/vlm-forge-heavy")
SOURCE_TAG = "vlm-forge-v3.4.0"
SOURCE_COMMIT = "e5e006dcefa4ecf84038b2435b5ef01d5976d59c"
SOURCE_PROTOCOL_ID = "7b0d39700c99d1c0f39b7a3d2111ab1abb7f04c0a780ca7bff90e6a7aed90ece"
BRANCH = "v3.4-analysis-supplement"
FINAL_TAG = "vlm-forge-v3.4-analysis-supplement-v1"
MASTER = ROOT / "VLMFORGE_V3_4_ADVANCED_ANALYSIS_SUPPLEMENT_MASTER.md"
MASTER_SHA256 = hashlib.sha256(MASTER.read_bytes()).hexdigest()
_identity = {
    "branch": BRANCH,
    "master_sha256": MASTER_SHA256,
    "source_commit": SOURCE_COMMIT,
    "source_protocol_id": SOURCE_PROTOCOL_ID,
    "source_tag": SOURCE_TAG,
}
SUPPLEMENT_PROTOCOL_ID = hashlib.sha256(
    json.dumps(_identity, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
V34_HEAVY = HEAVY_ROOT / "v3.4" / SOURCE_PROTOCOL_ID
HEAVY = HEAVY_ROOT / "v3.4-analysis-supplement" / SUPPLEMENT_PROTOCOL_ID
ART = ROOT / "artifacts/v3.4-analysis-supplement"
REPORT = ROOT / "reports/v3.4-analysis-supplement"
RESEARCH = ROOT / "research/v3.4-analysis-supplement"
TABLES = ART / "tables"
FIGURES = REPORT / "figures"
CHECKPOINTS = ART / "checkpoints"
ETAS = (0.005, 0.010, 0.020, 0.040)
STATES = ("S1", "S2", "S3")
STATE_PAIRS = (("S1", "S2"), ("S1", "S3"), ("S2", "S3"))
MATERIAL = 0.001
DELTA_CURVE = 0.001
GLOBAL_BOOTSTRAP_SEED = 34034001
PSEUDO_REPLICATION_SEED = 34034002
SLICE_BOOTSTRAP_SEED = 34034003
BOUNDARY = (
    "VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen "
    "cross-state replication gate. This Advanced Analysis Supplement is post-hoc "
    "diagnostic work and does not revise, reopen, or re-authorize V3.4."
)
EVIDENCE_CLASSES = (
    "POSTHOC_DERIVED",
    "POSTHOC_SENSITIVITY",
    "POSTHOC_EXPLORATORY_MODEL",
)
HISTORICAL_TAGS = {
    "vlm-forge-v3.1.0": "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971",
    "vlm-forge-v3.2.0": "0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4",
    "vlm-forge-v3.3.0": "e893572f694e95c582606a1bc414bf38b4fb5f6a",
    "vlm-forge-v3.3-analysis-supplement-v1": "26b6cc5071b303c35d280a7290f471b1c2146f15",
    SOURCE_TAG: SOURCE_COMMIT,
}
