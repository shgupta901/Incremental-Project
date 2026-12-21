"""Policy specialist agent for deterministic rule lookup and cited clause analysis."""

from __future__ import annotations

from pydantic import BaseModel, Field

from knowledgehub.agents.llm import (
    append_trace,
    mark_completed,
    run_structured_agent,
    run_tool_request_loop,
)
from knowledgehub.tools.executor import execute_tool_request

POLICY_TOOL_SCHEMAS = [
    {
        "name": "lookup_policy_coverage",
        "description": "Look up deterministic policy coverage rules for a claim.",
        "parameters": {
            "type": "object",
            "properties": {
                "policy_number": {"type": "string"},
                "incident_date": {"type": "string"},
                "damage_type": {"type": "string"},
            },
            "required": ["policy_number", "incident_date", "damage_type"],
        },
    },
    {
        "name": "search_knowledge",
        "description": "Search indexed policy passages for relevant clauses.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source_types": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
]


class PolicyFindings(BaseModel):
    coverage_summary: str
    applicable_clauses: list[str]
    exclusions_checked: list[str]
    conflicts_or_risks: list[str] = Field(default_factory=list)
    uncertainty: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)


def policy_specialist_node(state: dict) -> dict:
    """Evaluate policy coverage rules and synthesize grounded policy findings."""
    claim = state["claim"]
    tool_calls, _ = run_tool_request_loop(
        "You are the Policy Specialist. Request lookup_policy_coverage and search_knowledge tools; app code will execute them.",
        f"Claim {claim['claim_id']}: policy={claim['policy_number']}, incident_date={claim['incident_date']}, damage_type={claim['damage_type']}.",
        POLICY_TOOL_SCHEMAS,
    )
    policy_result = next(
        (c["result"] for c in tool_calls if c["tool"] == "lookup_policy_coverage" and c["result"].get("ok")),
        None,
    )
    if policy_result is None:
        policy_result = execute_tool_request(
            "lookup_policy_coverage",
            {
                "policy_number": claim["policy_number"],
                "incident_date": claim["incident_date"],
                "damage_type": claim["damage_type"],
            },
        )
    if not policy_result.get("ok"):
        raise ValueError(policy_result.get("error_code", "POLICY_LOOKUP_FAILED"))

    clause_query = " ".join(policy_result["applicable_clause_ids"]) or claim["damage_type"]
    search_result = next(
        (c["result"] for c in tool_calls if c["tool"] == "search_knowledge" and c["result"].get("passages")),
        None,
    )
    if search_result is None:
        search_result = execute_tool_request(
            "search_knowledge",
            {"query": clause_query, "source_types": ["policy"], "top_k": 3},
        )
    policy_passages = search_result.get("passages", []) if search_result.get("ok") else []
    if not policy_passages:
        raise ValueError(search_result.get("error_code") or "Index the policy and SOP documents first.")

    valid_ids = {row["chunk_id"] for row in policy_passages}
    llm_findings, mode = run_structured_agent(
        PolicyFindings,
        "You are the Policy Specialist agent. Interpret only the provided claim facts, deterministic "
        "policy result, and retrieved policy passages. Return applicable clauses, exclusions, "
        "conflicts, uncertainty, and chunk_id citations present in the passages. "
        "Does not calculate estimates or approve/settle claims.",
        "Task from supervisor: {instruction}\nClaim: {claim}\nPolicy tool output: {policy}\nPolicy passages: {passages}",
        {
            "instruction": state.get("supervisor_instruction") or "Analyze policy coverage.",
            "claim": {k: claim[k] for k in ("claim_id", "policy_number", "incident_date", "damage_type")},
            "policy": policy_result,
            "passages": policy_passages,
        },
    )

    default_uncertainty = (
        "Human reviewer must confirm policy terms, endorsements, and exclusions before any decision."
    )
    if llm_findings is not None:
        cited = [cid for cid in dict.fromkeys(llm_findings.cited_chunk_ids) if cid in valid_ids]
        findings = {
            "coverage_summary": llm_findings.coverage_summary,
            "applicable_clauses": llm_findings.applicable_clauses or policy_result["applicable_clause_ids"],
            "exclusions_checked": llm_findings.exclusions_checked or policy_result["exclusions_checked"],
            "conflicts_or_risks": llm_findings.conflicts_or_risks,
            "uncertainty": llm_findings.uncertainty.strip() or default_uncertainty,
            "cited_chunk_ids": cited or [row["chunk_id"] for row in policy_passages],
            "mode": mode,
        }
    else:
        risks = []
        if not policy_result["policy_active_on_date"]:
            risks.append("Policy inactive on incident date.")
        if policy_result["coverage_result"] == "not_covered":
            risks.append("Coverage rule returned not_covered.")
        findings = {
            "coverage_summary": policy_result["explanation"],
            "applicable_clauses": policy_result["applicable_clause_ids"],
            "exclusions_checked": policy_result["exclusions_checked"],
            "conflicts_or_risks": risks,
            "uncertainty": default_uncertainty,
            "cited_chunk_ids": [row["chunk_id"] for row in policy_passages],
            "mode": mode,
        }

    existing_passages = list(state.get("passages") or [])
    existing_ids = {row["chunk_id"] for row in existing_passages}
    merged_passages = existing_passages + [p for p in policy_passages if p["chunk_id"] not in existing_ids]

    return {
        "policy": policy_result,
        "passages": merged_passages,
        "policy_findings": findings,
        "completed_agents": mark_completed(state, "policy_specialist"),
        "agent_trace": append_trace(
            state,
            "policy_specialist",
            f"Coverage={policy_result['coverage_result']}; clauses={', '.join(policy_result['applicable_clause_ids']) or 'none'}",
            mode=mode,
            instruction=state.get("supervisor_instruction"),
        ),
    }
