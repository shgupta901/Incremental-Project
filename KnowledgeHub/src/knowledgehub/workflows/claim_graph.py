from langgraph.graph import END, START, StateGraph

from knowledgehub.agents.assessment_coordinator import assessment_coordinator_node
from knowledgehub.agents.evidence_specialist import evidence_specialist_node
from knowledgehub.agents.policy_specialist import policy_specialist_node
from knowledgehub.agents.supervisor import supervisor_node
from knowledgehub.workflows import nodes
from knowledgehub.workflows.state import ClaimState


def route_from_supervisor(state: ClaimState) -> str:
    return state.get("next_agent", "end")


def build_graph(saver):
    graph = StateGraph(ClaimState)
    # Four LLM-backed agents: Supervisor, Policy Specialist, Evidence Specialist, Assessment Coordinator
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("policy_specialist", policy_specialist_node)
    graph.add_node("evidence_specialist", evidence_specialist_node)
    graph.add_node("assessment_coordinator", assessment_coordinator_node)

    # Deterministic services & human-review interrupt
    graph.add_node("load_claim", nodes.load_claim)
    graph.add_node("calculate_estimate", nodes.calculate_estimate)
    graph.add_node("human_review", nodes.human_review)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "load_claim": "load_claim",
            "policy_specialist": "policy_specialist",
            "evidence_specialist": "evidence_specialist",
            "calculate_estimate": "calculate_estimate",
            "assessment_coordinator": "assessment_coordinator",
            "end": END,
        },
    )
    graph.add_edge("load_claim", "supervisor")
    graph.add_edge("policy_specialist", "supervisor")
    graph.add_edge("evidence_specialist", "supervisor")
    graph.add_edge("calculate_estimate", "supervisor")
    graph.add_edge("assessment_coordinator", "human_review")
    graph.add_edge("human_review", END)
    return graph.compile(checkpointer=saver)
