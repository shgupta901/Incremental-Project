"""Evidence specialist agent for SOP verification and documentation checks."""

from __future__ import annotations

from pydantic import BaseModel, Field

from knowledgehub.agents.llm import (
    append_trace,
    mark_completed,
    run_structured_agent,
    run_tool_request_loop,
)
from knowledgehub.tools.executor import execute_tool_request

EVIDENCE_TOOL_SCHEMAS = [
    {
        "name": "search_knowledge",
        "description": "Search indexed SOP passages for required evidence and inspection steps.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source_types": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    }
]


class EvidenceFindings(BaseModel):
    evidence_summary: str
    required_items: list[str] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    inspection_notes: str
    next_step: str
    cited_chunk_ids: list[str] = Field(default_factory=list)


def evidence_specialist_node(state: dict) -> dict:
    """Verify claim evidence against retrieved SOP guidance."""
    claim = state["claim"]
    query = f"{claim['damage_type']} required evidence and inspection"
    tool_calls, _ = run_tool_request_loop(
        "You are the Evidence Specialist. Request search_knowledge for SOP guidance; app code will execute it.",
        f"Look up SOP evidence requirements for {claim['damage_type']}.",
        EVIDENCE_TOOL_SCHEMAS,
    )
    search_result = next(
        (c["result"] for c in tool_calls if c["tool"] == "search_knowledge" and c["result"].get("passages")),
        None,
    )
    if search_result is None:
        search_result = execute_tool_request(
            "search_knowledge",
            {"query": query, "source_types": ["sop"], "top_k": 2},
        )
    sop_passages = search_result.get("passages", []) if search_result.get("ok") else []
    if not sop_passages:
        raise ValueError(search_result.get("error_code") or "Index the policy and SOP documents first.")

    valid_ids = {row["chunk_id"] for row in sop_passages}
    present = list(claim.get("evidence_present") or [])
    missing = list(claim.get("evidence_missing") or [])

    llm_findings, mode = run_structured_agent(
        EvidenceFindings,
        "You are the Evidence Specialist agent. Assess claim evidence strictly from the claim record "
        "and retrieved SOP passages. Cite only chunk_ids present in the passages. "
        "Never decide policy coverage or settle claims.",
        "Task from supervisor: {instruction}\nClaim damage: {damage}\nEvidence present: {present}\n"
        "Evidence missing: {missing}\nSOP passages: {passages}",
        {
            "instruction": state.get("supervisor_instruction") or "Audit claim evidence against SOPs.",
            "damage": {"damage_type": claim["damage_type"], "severity": claim["severity"]},
            "present": present,
            "missing": missing,
            "passages": sop_passages,
        },
    )

    default_next = "Request missing evidence" if missing else "Review the case"
    if llm_findings is not None:
        cited = [cid for cid in dict.fromkeys(llm_findings.cited_chunk_ids) if cid in valid_ids]
        findings = {
            "evidence_summary": llm_findings.evidence_summary,
            "required_items": llm_findings.required_items or (present + missing),
            "missing_items": missing,
            "inspection_notes": llm_findings.inspection_notes,
            "next_step": llm_findings.next_step or default_next,
            "cited_chunk_ids": cited or [row["chunk_id"] for row in sop_passages],
            "mode": mode,
        }
    else:
        findings = {
            "evidence_summary": (
                f"Missing {len(missing)} required item(s): {', '.join(missing)}."
                if missing
                else "All recorded evidence items are present for initial review."
            ),
            "required_items": present + missing,
            "missing_items": missing,
            "inspection_notes": "Verify attached evidence against SOP checklist during human review.",
            "next_step": default_next,
            "cited_chunk_ids": [row["chunk_id"] for row in sop_passages],
            "mode": mode,
        }

    existing_passages = list(state.get("passages") or [])
    existing_ids = {row["chunk_id"] for row in existing_passages}
    merged_passages = existing_passages + [p for p in sop_passages if p["chunk_id"] not in existing_ids]

    return {
        "passages": merged_passages,
        "evidence_findings": findings,
        "completed_agents": mark_completed(state, "evidence_specialist"),
        "agent_trace": append_trace(
            state,
            "evidence_specialist",
            f"Present={len(present)}, missing={len(missing)}; next='{findings['next_step']}'",
            mode=mode,
            instruction=state.get("supervisor_instruction"),
        ),
    }
