import pytest
from fastapi.testclient import TestClient

from knowledgehub.api.main import app
from knowledgehub.config import settings
from knowledgehub.services import review_service
from knowledgehub.workflows.state import ClaimState


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(review_service, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(settings, "SEARCH_MODE", "bm25")
    monkeypatch.setattr("knowledgehub.tools.knowledge.SEARCH_MODE", "bm25")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    return tmp_path


def _prepare_pending_review(claim_id: str, key: str) -> str:
    prelim = review_service.generate_preliminary_assessment(claim_id, key)
    assert prelim["ok"] is True
    submitted = review_service.submit_review_run(prelim["review_id"])
    assert submitted["review_id"] == prelim["review_id"]
    return prelim["review_id"]


def test_checkpointing_pause_and_resume_approve_override_request_more_info(isolated_storage):
    r_approve = _prepare_pending_review("CLM-1004", "k-approve")
    out_approve = review_service.decide(r_approve, {"action": "approve", "reason": "Verified"}, "rev1")
    assert out_approve["status"] == "approved_for_progression"

    r_override = _prepare_pending_review("CLM-1007", "k-override")
    out_override = review_service.decide(
        r_override,
        {"action": "override", "reason": "Manual exception", "override_coverage": "covered"},
        "rev1",
    )
    assert out_override["status"] == "recommendation_modified"

    r_info = _prepare_pending_review("CLM-1009", "k-info")
    out_info = review_service.decide(
        r_info,
        {"action": "request_more_information", "reason": "Need diagnostic report"},
        "rev1",
    )
    assert out_info["status"] == "needs_information"


def test_audit_trail_records_workflow_and_decision_events(isolated_storage):
    review_id = _prepare_pending_review("CLM-1004", "k-audit")
    review_service.decide(review_id, {"action": "approve", "reason": "All good"}, "auditor")
    cases = review_service.review_cases()
    case = next(c for c in cases if c["review_id"] == review_id)
    events = [e["event"] for e in case["audit"]]
    assert "claim_loaded" in events
    assert "assessment_prepared" in events
    assert "review_required" in events
    assert "completed" in events


def test_rbac_blocks_unauthorized_roles_and_allows_authorized(isolated_storage):
    client = TestClient(app)

    # Claimant cannot access historical_claim in knowledge query
    resp = client.post(
        "/knowledge/query",
        headers={"X-User-Role": "claimant"},
        json={"question": "test", "source_types": ["historical_claim"], "mode": "bm25", "passages_only": True},
    )
    assert resp.status_code == 403

    # Claimant cannot view pending reviews or submit decisions
    assert client.get("/reviews/pending", headers={"X-User-Role": "claimant"}).status_code == 403
    assert (
        client.post(
            "/reviews/fake-id/decision",
            headers={"X-User-Role": "claimant"},
            json={"action": "approve", "reviewer_name": "X", "reason": "test"},
        ).status_code
        == 403
    )

    # Reviewer can generate assessment, submit, and record override decision
    assess = client.post("/claims/CLM-1004/preliminary-assessment", headers={"X-User-Role": "reviewer"})
    assert assess.status_code == 200
    review_id = assess.json()["review_id"]
    assert client.post(f"/reviews/{review_id}/submit", headers={"X-User-Role": "reviewer"}).status_code == 200
    dec = client.post(
        f"/reviews/{review_id}/decision",
        headers={"X-User-Role": "reviewer"},
        json={"action": "override", "reviewer_name": "Lead", "reason": "Override approved"},
    )
    assert dec.status_code == 200
    assert dec.json()["status"] == "recommendation_modified"


def test_session_memory_separate_from_workflow_state():
    from knowledgehub.api.routes.knowledge import histories

    assert "chat_messages" not in ClaimState.__annotations__
    assert "session_id" not in ClaimState.__annotations__
    assert isinstance(histories, dict)
