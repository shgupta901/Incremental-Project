"""Look up an authoritative claim record from the synthetic claims file."""

import json

from knowledgehub.config.settings import DATA_DIR
from knowledgehub.schemas.tools import ClaimDetailsRequest


def get_claim_details(claim_id: str) -> dict:
    """Read a submitted application first, then fall back to the sample claim set."""
    request = ClaimDetailsRequest(claim_id=claim_id)
    from knowledgehub.services.review_service import application_claim

    application = application_claim(request.claim_id)
    if application:
        return {"ok": True, "claim": application}

    claims = json.loads((DATA_DIR / "synthetic_db/claims.json").read_text(encoding="utf-8"))

    for claim in claims:
        if claim["claim_id"] == request.claim_id:
            fields = [
                "claim_id", "policy_number", "incident_date", "claim_status",
                "severity", "evidence_present", "evidence_missing",
                "vehicle_type", "damage_type", "reported_description", "estimated_damage_amount",
            ]
            return {"ok": True, "claim": {field: claim[field] for field in fields}}

    return {"ok": False, "error_code": "CLAIM_NOT_FOUND"}
