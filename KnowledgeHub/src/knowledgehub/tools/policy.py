"""Apply the training coverage decision table without asking Gemini to decide."""

import json
from datetime import date

from knowledgehub.config.settings import DATA_DIR
from knowledgehub.schemas.tools import PolicyCoverageRequest


def lookup_policy_coverage(policy_number: str, incident_date: str, damage_type: str) -> dict:
    request = PolicyCoverageRequest(
        policy_number=policy_number, incident_date=incident_date, damage_type=damage_type
    )
    policies = json.loads((DATA_DIR / "synthetic_db/policies.json").read_text(encoding="utf-8"))
    rules_data = json.loads((DATA_DIR / "synthetic_db/coverage_rules.json").read_text(encoding="utf-8"))
    rules = {row["rule_id"]: row for row in rules_data["rules"]}
    policy = next((row for row in policies if row["policy_number"] == request.policy_number), None)
    if policy is None:
        return {"ok": False, "error_code": "POLICY_NOT_FOUND"}

    incident = request.incident_date
    effective = date.fromisoformat(policy["effective_date"])
    expiry = date.fromisoformat(policy["expiry_date"])
    cancelled = date.fromisoformat(policy["cancelled_effective_date"]) if policy["cancelled_effective_date"] else None
    active = effective <= incident <= expiry and (cancelled is None or incident < cancelled)
    result = "needs_review"
    rule_ids = []
    clauses = []
    reasons = []

    if incident < effective or incident > expiry:
        result = "not_covered"
        rule_ids.append("PERIOD-001")
        clauses.append("POL-006 §1")
        reasons.append("Incident is outside the recorded policy period.")
    elif cancelled is not None and incident >= cancelled:
        result = "not_covered"
        rule_ids.append("CANCEL-001")
        clauses.append("POL-006 §3")
        reasons.append("Policy was cancelled on or before the incident date.")
    elif policy["policy_type"] == "third_party_only" and request.damage_type != "third_party_liability":
        result = "not_covered"
        rule_ids.append("TP-OWN-001")
        clauses.append("POL-002 §2")
        reasons.append("Third-party-only wording does not cover damage to the insured vehicle.")
    elif request.damage_type == "engine_failure":
        result = "not_covered"
        rule_ids.append("WEAR-001")
        clauses.append("POL-001 §5")
        reasons.append("Standalone mechanical breakdown is excluded in the sample rules.")
    elif request.damage_type == "theft":
        rule_ids.append("THEFT-001")
        clauses.extend(["POL-001 §3", "POL-004 §1"])
        reasons.append("Theft requires evidence and investigation.")
    elif request.damage_type == "fire_damage":
        rule_ids.append("FIRE-001")
        clauses.extend(["POL-001 §3", "POL-004 §2"])
        reasons.append("Fire cause and supporting evidence require investigation.")
    elif policy["policy_type"] == "comprehensive" and request.damage_type in {
        "front_bumper", "rear_bumper", "front_fender", "rear_door", "side_mirror", "windscreen"
    }:
        result = "covered"
        rule_ids.append("OD-ACC-001")
        clauses.extend(["POL-001 §2", "POL-003 §2"])
        reasons.append("Potential accidental own-damage cover; inspection and exclusions review are required.")
    else:
        reasons.append("The training rules do not determine this combination; human review is required.")

    if rule_ids:
        reasons = [rules[rule_id]["reason"] for rule_id in rule_ids]

    return {
        "ok": True,
        "policy_number": request.policy_number,
        "policy_type": policy["policy_type"],
        "document_id": policy["document_id"],
        "incident_date": incident.isoformat(),
        "policy_active_on_date": active,
        "coverage_result": result,
        "applicable_clause_ids": clauses,
        "exclusions_checked": (["POL-001 §5: wear and tear, mechanical breakdown"]
                              if policy["policy_type"] == "comprehensive" else []),
        "rule_ids": rule_ids,
        "explanation": " ".join(reasons),
        "assessment": "Preliminary training result only; a human reviewer must decide.",
    }
