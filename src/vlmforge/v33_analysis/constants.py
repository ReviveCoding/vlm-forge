from __future__ import annotations

from pathlib import Path

ROOT = Path("/mnt/c/Users/bjw-0/Downloads/vlm-forge")
SOURCE_COMMIT = "e893572f694e95c582606a1bc414bf38b4fb5f6a"
SOURCE_TAG = "vlm-forge-v3.3.0"
SOURCE_PROTOCOL_ID = "f96fd90d6ac148503072428080e51e8868959836f2680058e17b0256c17d85c3"
PROTOCOL_ID = "69600cd6a17c7de1d98112ce9d89e04f1633926494b0672de5f279e596877e20"
SEED = 33034001
MATERIAL = 0.001
V33_HEAVY = Path("/home/bjw-0/vlm-forge-heavy/v3.3") / SOURCE_PROTOCOL_ID
HEAVY = Path("/home/bjw-0/vlm-forge-heavy/v3.3-analysis-supplement") / PROTOCOL_ID
ART = ROOT / "artifacts/v3.3-analysis-supplement"
REPORT = ROOT / "reports/v3.3-analysis-supplement"
RESEARCH = ROOT / "research/v3.3-analysis-supplement"
TABLES = ART / "tables"
FIGURES = REPORT / "figures"
BOUNDARY = (
    "V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed "
    "because the predeclared cross-scale Spearman was approximately 0.48696 versus "
    "a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and "
    "does not revise or re-authorize V3.3."
)
EVIDENCE_CLASSES = {
    "POSTHOC_DERIVED",
    "POSTHOC_EXPLORATORY_MODEL",
    "POSTHOC_SENSITIVITY",
}
