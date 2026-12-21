"""Supervisor agent that dispatches specialists and deterministic services."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from knowledgehub.agents.llm import append_trace, run_structured_agent

MAX_SUPERVISOR_STEPS = 10

STEP_ORDER = (
    "load_claim",
    "policy_specialist",
    "evidence_specialist",
    "calculate_estimate",
    "assessment_coordinator",
)

DEFAULT_INSTRUCTIONS = {
    "load_claim": "Load authoritative claim record using the deterministic claim lookup service.",
    "policy_specialist": "Analyze policy coverage, clauses, exclusions, conflicts, and uncertainty from policy passages.",
    "evidence_specialist": "Audit present and missing evidence items against SOP inspection requirements.",
    "calculate_estimate": "Compute the indicative repair estimate using the deterministic rate-card calculator service.",
    "assessment_coordinator": "Combine specialist outputs and deterministic tool results into the preliminary report.",
    "end": "Preliminary workflow complete or claim unavailable; stop dispatching steps.",
}


class SupervisorDecision(BaseModel):
    next_step: Literal[
        "load_claim",
        "policy_specialist",
        "evidence_specialist",
        "calculate_estimate",
        "assessment_coordinator",
        "end",
    ]
    task_instruction: str = Field(min_length=5, max_length=240)


def _deterministic_next(state: dict) -> str:
    if state.get("status") == "claim_not_found":
        return "end"
    completed = set(state.get("completed_agents") or [])
    for step in STEP_ORDER:
        if step not in completed:
            return step
    return "end"


def _is_valid_dispatch(candidate: str, state: dict) -> bool:
    completed = set(state.get("completed_agents") or [])
    if state.get("status") == "claim_not_found":
        return candidate == "end"
    if candidate == "end":
        return all(step in completed for step in STEP_ORDER)
    if candidate in completed:
        return False
    if candidate != "load_claim" and "load_claim" not in completed:
        return False
    if candidate == "assessment_coordinator" and not {
        "policy_specialist",
        "evidence_specialist",
        "calculate_estimate",
    }.issubset(completed):
        return False
    return True


def supervisor_node(state: dict) -> dict:
    """Choose which specialist agent or deterministic service should run next."""
    steps = int(state.get("supervisor_steps") or 0) + 1
    fallback_next = _deterministic_next(state)

    if steps > MAX_SUPERVISOR_STEPS or fallback_next == "end":
        instruction = DEFAULT_INSTRUCTIONS["end"]
        return {
            "next_agent": "end",
            "supervisor_instruction": instruction,
            "supervisor_steps": steps,
            "agent_trace": append_trace(
                state,
                "supervisor",
                f"Stopping dispatch ({state.get('status', 'complete')}).",
                mode="deterministic",
                instruction=instruction,
            ),
        }

    completed = list(state.get("completed_agents") or [])
    pending = [step for step in STEP_ORDER if step not in completed]
    claim = state.get("claim") or {}
    context = {
        "claim_id": state.get("claim_id"),
        "claim_loaded": bool(claim),
        "damage_type": claim.get("damage_type"),
        "evidence_missing": claim.get("evidence_missing", []),
        "completed_steps": completed,
        "pending_steps": pending,
        "policy_coverage": (state.get("policy") or {}).get("coverage_result"),
        "estimate_ready": bool(state.get("estimate")),
        "report_ready": bool(state.get("report")),
    }

    plan, mode = run_structured_agent(
        SupervisorDecision,
        "You are the KnowledgeHub Supervisor agent. Read trusted workflow state and choose which "
        "specialist agent (policy_specialist, evidence_specialist, assessment_coordinator) or "
        "deterministic service (load_claim, calculate_estimate) should run next. "
        "Always run load_claim first; run policy_specialist, evidence_specialist, and calculate_estimate "
        "before assessment_coordinator; never repeat completed steps; never invent claim facts.",
        "Current workflow state: {context}\nPending steps: {pending}\nChoose next_step and write a concise task_instruction.",
        {"context": context, "pending": pending},
    )

    if plan is not None and _is_valid_dispatch(plan.next_step, state):
        next_step = plan.next_step
        instruction = plan.task_instruction.strip()
    else:
        next_step = fallback_next
        instruction = DEFAULT_INSTRUCTIONS[next_step]
        mode = "deterministic_fallback" if plan is not None else mode

    return {
        "next_agent": next_step,
        "supervisor_instruction": instruction,
        "supervisor_steps": steps,
        "agent_trace": append_trace(
            state,
            "supervisor",
            f"Dispatched {next_step}",
            mode=mode,
            instruction=instruction,
        ),
    }
