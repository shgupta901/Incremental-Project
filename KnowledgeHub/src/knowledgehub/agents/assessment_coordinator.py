"""Assessment coordinator agent that merges specialist outputs into a preliminary report."""

from __future__ import annotations

from pydantic import BaseModel

from knowledgehub.agents.llm import append_trace, mark_completed, run_structured_agent


class CoordinatorNarrative(BaseModel):
    executive_summary: str
    uncertainty_note: str


def assessment_coordinator_node(state: dict) -> dict:
    """Synthesize authoritative tool outputs and specialist findings for human review."""
    claim = state["claim"]
    policy = state["policy"]
    passages = state.get("passages") or []
    policy_findings = state.get("policy_findings") or {}
    evidence_findings = state.get("evidence_findings") or {}

    status = "ready_for_human_review"
    if claim["evidence_missing"]:
        status = "needs_information"
    elif not policy["policy_active_on_date"] or policy["coverage_result"] == "not_covered":
        status = "needs_review"

    narrative, mode = run_structured_agent(
        CoordinatorNarrative,
        "You are the Assessment Coordinator agent. Combine the specialist findings and tool facts "
        "into a concise preliminary executive summary and uncertainty note for the human reviewer. "
        "Never alter numbers, coverage statuses, or missing evidence lists, and never approve settlement.",
        "Task from supervisor: {instruction}\nRecommendation status: {status}\nClaim summary: {description}\n"
        "Policy findings: {policy_findings}\nEvidence findings: {evidence_findings}\nEstimate: {estimate}",
        {
            "instruction": state.get("supervisor_instruction") or "Prepare preliminary assessment report.",
            "status": status,
            "description": claim["reported_description"],
            "policy_findings": policy_findings,
            "evidence_findings": evidence_findings,
            "estimate": state["estimate"],
        },
    )

    summary_text = narrative.executive_summary if narrative is not None else claim["reported_description"]
    uncertainty_text = (
        narrative.uncertainty_note
        if narrative is not None
        else policy_findings.get("uncertainty") or "The reviewer must verify evidence and policy conditions."
    )

    trace = append_trace(
        state,
        "assessment_coordinator",
        f"Prepared preliminary report with recommendation={status}",
        mode=mode,
        instruction=state.get("supervisor_instruction"),
    )

    report = {
        "recommendation": status,
        "policy": {
            "clauses": policy_findings.get("applicable_clauses", policy["applicable_clause_ids"]),
            "coverage": policy["coverage_result"],
            "reason": policy_findings.get("coverage_summary", policy["explanation"]),
            "exclusions_checked": policy_findings.get("exclusions_checked", policy.get("exclusions_checked", [])),
            "conflicts_or_risks": policy_findings.get("conflicts_or_risks", []),
            "uncertainty": policy_findings.get("uncertainty", ""),
            "citations": policy_findings.get(
                "cited_chunk_ids",
                [row["chunk_id"] for row in passages if row["source_type"] == "policy"],
            ),
        },
        "evidence": {
            "present": claim["evidence_present"],
            "missing": claim["evidence_missing"],
            "next_step": evidence_findings.get(
                "next_step",
                "Request missing evidence" if claim["evidence_missing"] else "Review the case",
            ),
            "inspection_notes": evidence_findings.get("inspection_notes", ""),
            "summary": evidence_findings.get("evidence_summary", ""),
            "citations": evidence_findings.get(
                "cited_chunk_ids",
                [row["chunk_id"] for row in passages if row["source_type"] == "sop"],
            ),
        },
        "estimate": state["estimate"],
        "summary": summary_text,
        "uncertainty": uncertainty_text,
        "specialist_findings": {
            "policy_specialist": policy_findings,
            "evidence_specialist": evidence_findings,
        },
        "orchestration_trace": trace,
    }

    return {
        "report": report,
        "status": status,
        "completed_agents": mark_completed(state, "assessment_coordinator"),
        "agent_trace": trace,
    }
