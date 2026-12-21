from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from knowledgehub.agents import assessment_coordinator, policy_specialist
from knowledgehub.api.main import app
from knowledgehub.api.routes import knowledge as knowledge_route
from knowledgehub.config import settings
from knowledgehub.retrieval.context import search_filters
from knowledgehub.services import review_service


def test_greetings_small_talk_and_non_greeting_query(monkeypatch):
    def _fail(*_a, **_kw):
        raise AssertionError("Retrieval or Gemini must not be called for small talk")

    monkeypatch.setattr(knowledge_route, "retrieve", _fail)
    monkeypatch.setattr(knowledge_route, "open_chat", _fail)

    client = TestClient(app)
    for greeting in ["hi", "Hello!", "thanks", "help"]:
        resp = client.post(
            "/knowledge/query",
            headers={"X-User-Role": "claimant"},
            json={"question": greeting, "mode": "bm25"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["small_talk"] is True
        assert body["retrieved_chunks"] == []
        assert body["answer"] == knowledge_route.GREETING_REPLY

    # "hi, what is the deductible" must NOT be treated as small talk
    resp_real = client.post(
        "/knowledge/query",
        headers={"X-User-Role": "claimant"},
        json={"question": "hi, what is the deductible", "mode": "bm25", "passages_only": True},
    )
    # _fail raises AssertionError or returns passages when retrieve is not called; here _fail proves retrieve WAS attempted
    assert resp_real.status_code == 503


def test_coverage_result_comes_only_from_lookup_policy_coverage(monkeypatch):
    monkeypatch.setattr(settings, "SEARCH_MODE", "bm25")
    monkeypatch.setattr("knowledgehub.tools.knowledge.SEARCH_MODE", "bm25")

    # Simulate Gemini returning misleading text claiming not_covered
    fake_policy_findings = SimpleNamespace(
        coverage_summary="LLM thinks this is not_covered.",
        applicable_clauses=["POL-001 §2"],
        exclusions_checked=[],
        conflicts_or_risks=[],
        uncertainty="Verify.",
        cited_chunk_ids=[],
    )
    monkeypatch.setattr(
        policy_specialist,
        "run_tool_request_loop",
        lambda *_a, **_kw: ([], "deterministic_fallback"),
    )
    monkeypatch.setattr(
        policy_specialist,
        "run_structured_agent",
        lambda *_a, **_kw: (fake_policy_findings, "gemini"),
    )
    monkeypatch.setattr(
        assessment_coordinator,
        "run_structured_agent",
        lambda *_a, **_kw: (SimpleNamespace(executive_summary="Summary", uncertainty_note="Note"), "gemini"),
    )

    state = {
        "claim": {
            "claim_id": "CLM-1004",
            "policy_number": "POLICY-5004",
            "incident_date": "2026-10-18",
            "damage_type": "front_bumper",
            "severity": "moderate",
            "reported_description": "Front bumper collision",
            "evidence_present": ["front_photo"],
            "evidence_missing": ["police_report_if_required"],
        },
        "estimate": {"ok": True, "total": 29500.0},
    }
    pol_out = policy_specialist.policy_specialist_node(state)
    assert pol_out["policy"]["coverage_result"] == "covered"

    coord_out = assessment_coordinator.assessment_coordinator_node({**state, **pol_out})
    assert coord_out["report"]["policy"]["coverage"] == "covered"


def test_role_rules_for_historical_claims_evidence_and_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(review_service, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(settings, "SEARCH_MODE", "bm25")
    monkeypatch.setattr("knowledgehub.tools.knowledge.SEARCH_MODE", "bm25")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    client = TestClient(app)

    # claimant & viewer cannot access historical_claim
    for restricted_role in ("claimant", "viewer"):
        resp = client.post(
            "/knowledge/query",
            headers={"X-User-Role": restricted_role},
            json={"question": "past claim", "source_types": ["historical_claim"], "mode": "bm25", "passages_only": True},
        )
        assert resp.status_code == 403
        assert "historical_claim" not in search_filters(role=restricted_role)["source_type"]["$in"]

    # adjuster, reviewer & admin CAN access historical_claim
    for allowed_role in ("adjuster", "reviewer", "admin"):
        resp = client.post(
            "/knowledge/query",
            headers={"X-User-Role": allowed_role},
            json={"question": "past claim", "source_types": ["historical_claim"], "mode": "bm25", "passages_only": True},
        )
        assert resp.status_code == 200
        assert "historical_claim" in search_filters(role=allowed_role)["source_type"]["$in"]

    # Only reviewer & admin can record a decision
    for non_reviewer in ("claimant", "viewer", "adjuster"):
        dec = client.post(
            "/reviews/some-id/decision",
            headers={"X-User-Role": non_reviewer},
            json={"action": "approve", "reviewer_name": "Test", "reason": "ok"},
        )
        assert dec.status_code == 403

    for decider in ("reviewer", "admin"):
        dec = client.post(
            "/reviews/nonexistent-id/decision",
            headers={"X-User-Role": decider},
            json={"action": "approve", "reviewer_name": "Test", "reason": "ok"},
        )
        assert dec.status_code == 404  # Passed RBAC, reached review lookup

    # Evidence endpoints enforce role check
    assert client.get("/claims/CLM-1004/evidence", headers={"X-User-Role": "unknown_role"}).status_code == 403
    assert client.get("/claims/CLM-1004/evidence", headers={"X-User-Role": "claimant"}).status_code == 200
