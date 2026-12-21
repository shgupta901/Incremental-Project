from typing_extensions import TypedDict


class ClaimState(TypedDict, total=False):
    claim_id: str
    claim: dict
    policy: dict
    passages: list
    estimate: dict
    policy_findings: dict
    evidence_findings: dict
    report: dict
    status: str
    decision: dict
    next_agent: str
    supervisor_instruction: str
    supervisor_steps: int
    completed_agents: list[str]
    agent_trace: list[dict]
