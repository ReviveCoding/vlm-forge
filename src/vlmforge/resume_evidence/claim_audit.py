from __future__ import annotations

from typing import Any

ALLOWED_TIERS = {
    "TIER_A_PREDECLARED_MEASURED",
    "TIER_B_POSTHOC_DERIVED",
    "TIER_C_POSTHOC_PREDICTIVE",
    "TIER_D_INTERVIEW_ONLY",
    "PROHIBITED",
}
ALLOWED_STATUS = {
    "RESUME_STRONG",
    "RESUME_WITH_QUALIFIER",
    "INTERVIEW_ONLY",
    "DO_NOT_USE",
}
PROHIBITED_PHRASES = (
    "prospective validation",
    "proved",
    "caused",
    "guaranteed",
    "state-of-the-art",
    "apple-scale",
    "apple silicon",
)


def validate_claim(claim: dict[str, Any]) -> None:
    if claim.get("evidence_tier") not in ALLOWED_TIERS:
        raise ValueError("Invalid evidence tier")
    if claim.get("claim_status") not in ALLOWED_STATUS:
        raise ValueError("Invalid claim status")
    if not claim.get("source_paths"):
        raise ValueError("Every claim requires an exact source")
    wording = str(claim.get("candidate_wording", "")).lower()
    if any(phrase in wording for phrase in PROHIBITED_PHRASES):
        raise ValueError("Prohibited claim wording")
    if claim.get("cohort") == "sealed_replication":
        raise ValueError("New reporting must use the archived/retrospective cohort label")


def validate_claims(claims: list[dict[str, Any]]) -> None:
    for claim in claims:
        validate_claim(claim)
