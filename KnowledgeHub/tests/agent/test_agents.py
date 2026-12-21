from types import SimpleNamespace

from langgraph.checkpoint.memory import MemorySaver

from knowledgehub.agents import llm as agent_llm
from knowledgehub.config import settings
from knowledgehub.workflows.claim_graph import build_graph


def test_supervisor_routing_and_specialist_workflow(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "SEARCH_MODE", "bm25")
    monkeypatch.setattr("knowledgehub.tools.knowledge.SEARCH_MODE", "bm25")

    graph = build_graph(MemorySaver())

    res_1004 = graph.invoke({"claim_id": "CLM-1004"}, {"configurable": {"thread_id": "t-1004"}})
    assert res_1004["policy"]["coverage_result"] == "covered"
    assert res_1004["status"] == "needs_information"  # CLM-1004 has police_report_if_required missing
    assert "__interrupt__" in res_1004
    assert [step["agent"] for step in res_1004["agent_trace"] if step["agent"] != "supervisor"] == [
        "load_claim",
        "policy_specialist",
        "evidence_specialist",
        "calculate_estimate",
        "assessment_coordinator",
    ]

    res_1007 = graph.invoke({"claim_id": "CLM-1007"}, {"configurable": {"thread_id": "t-1007"}})
    assert res_1007["policy"]["coverage_result"] == "not_covered"
    assert res_1007["status"] == "needs_review"

    res_1009 = graph.invoke({"claim_id": "CLM-1009"}, {"configurable": {"thread_id": "t-1009"}})
    assert res_1009["status"] == "needs_information"
    assert res_1009["evidence_findings"]["missing_items"] == ["diagnostic_report"]


def test_agent_requests_tools_app_executes_them(monkeypatch):
    class FakeToolModel:
        def __init__(self):
            self.turn = 0

        def bind_tools(self, _schemas):
            return self

        def invoke(self, _messages, **_kw):
            self.turn += 1
            if self.turn == 1:
                return SimpleNamespace(
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "lookup_policy_coverage",
                            "args": {
                                "policy_number": "POLICY-5004",
                                "incident_date": "2026-10-18",
                                "damage_type": "front_bumper",
                            },
                        }
                    ]
                )
            return SimpleNamespace(tool_calls=[])

    monkeypatch.setattr(agent_llm, "open_chat", lambda: FakeToolModel())
    executed, mode = agent_llm.run_tool_request_loop(
        "system",
        "human",
        [{"name": "lookup_policy_coverage", "description": "test", "parameters": {"type": "object"}}],
    )
    assert mode == "gemini"
    assert len(executed) == 1
    assert executed[0]["tool"] == "lookup_policy_coverage"
    assert executed[0]["result"]["coverage_result"] == "covered"
