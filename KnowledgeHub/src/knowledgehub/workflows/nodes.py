from langgraph.types import interrupt

from knowledgehub.agents.llm import append_trace, mark_completed
from knowledgehub.tools.claims import get_claim_details
from knowledgehub.tools.policy import lookup_policy_coverage
from knowledgehub.tools.estimates import calculate_repair_estimate
from knowledgehub.tools.knowledge import search_knowledge


def load_claim(state):
    completed = mark_completed(state, "load_claim")
    if state.get("claim"):
        return {
            "status": "loaded",
            "completed_agents": completed,
            "agent_trace": append_trace(
                state,
                "load_claim",
                f"Claim {state['claim_id']} already loaded.",
                mode="deterministic_service",
                instruction=state.get("supervisor_instruction"),
            ),
        }
    result = get_claim_details(state["claim_id"])
    if not result["ok"]:
        return {
            "status": "claim_not_found",
            "completed_agents": completed,
            "agent_trace": append_trace(
                state,
                "load_claim",
                f"Claim {state['claim_id']} not found.",
                mode="deterministic_service",
                instruction=state.get("supervisor_instruction"),
            ),
        }
    return {
        "claim": result["claim"],
        "status": "loaded",
        "completed_agents": completed,
        "agent_trace": append_trace(
            state,
            "load_claim",
            f"Loaded claim {state['claim_id']} ({result['claim']['damage_type']}).",
            mode="deterministic_service",
            instruction=state.get("supervisor_instruction"),
        ),
    }


def check_policy(state):
    claim = state["claim"]
    result = lookup_policy_coverage(claim["policy_number"], claim["incident_date"], claim["damage_type"])
    if not result["ok"]:
        raise ValueError(result["error_code"])
    return {"policy": result}


def retrieve_evidence(state):
    claim = state["claim"]
    clauses = " ".join(state["policy"]["applicable_clause_ids"])
    policy = search_knowledge(clauses, ["policy"], 3)
    evidence = search_knowledge(claim["damage_type"] + " required evidence and inspection",
                                ["sop"], 2)
    if not policy or not evidence:
        raise ValueError("Index the policy and SOP documents first.")
    return {"passages": policy + evidence}


def calculate_estimate(state):
    claim = state["claim"]
    result = calculate_repair_estimate(claim["damage_type"], claim["vehicle_type"], claim["severity"])
    total = result.get("total") if result.get("ok") else "unavailable"
    return {
        "estimate": result,
        "completed_agents": mark_completed(state, "calculate_estimate"),
        "agent_trace": append_trace(
            state,
            "calculate_estimate",
            f"Calculated deterministic estimate: {total} {result.get('currency', '')}".strip(),
            mode="deterministic_service",
            instruction=state.get("supervisor_instruction"),
        ),
    }


def prepare_assessment(state):
    claim = state["claim"]
    policy = state["policy"]
    passages = state["passages"]
    status = "ready_for_human_review"
    if claim["evidence_missing"]:
        status = "needs_information"
    elif not policy["policy_active_on_date"] or policy["coverage_result"] == "not_covered":
        status = "needs_review"

    report = {
        "recommendation": status,
        "policy": {
            "clauses": policy["applicable_clause_ids"],
            "coverage": policy["coverage_result"],
            "reason": policy["explanation"],
            "citations": [row["chunk_id"] for row in passages if row["source_type"] == "policy"],
        },
        "evidence": {
            "present": claim["evidence_present"],
            "missing": claim["evidence_missing"],
            "next_step": "Request missing evidence" if claim["evidence_missing"] else "Review the case",
            "citations": [row["chunk_id"] for row in passages if row["source_type"] == "sop"],
        },
        "estimate": state["estimate"],
        "summary": claim["reported_description"],
        "uncertainty": "The reviewer must verify evidence and policy conditions.",
    }
    return {"report": report, "status": status}


def human_review(state):
    decision = interrupt(state["report"])
    statuses = {"approve": "approved_for_progression", "reject": "recommendation_rejected",
                "override": "recommendation_modified", "request_more_information": "needs_information"}
    return {"decision": decision, "status": statuses[decision["action"]]}
