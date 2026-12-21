from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Path
from pydantic import BaseModel, Field

from knowledgehub.api.auth import require_roles
from knowledgehub.services.review_service import (
    decide, delete_review_case, generated_reports, generate_preliminary_assessment, pending_reviews,
    review_cases, submit_review_run,
)

router = APIRouter()
ClaimId = Annotated[str, Path(pattern=r"^CLM-\d{4}$")]
_adjuster_or_reviewer = Depends(require_roles("adjuster", "reviewer", "admin"))
_reviewer_only = Depends(require_roles("reviewer", "admin"))


class Decision(BaseModel):
    action: Literal["approve", "reject", "override", "request_more_information"]
    reviewer_name: str = Field(default="Reviewer", min_length=1, max_length=100)
    reason: str = Field(default="", max_length=1000)
    override_coverage: str | None = Field(default=None, max_length=100)
    requested_items: list[str] = Field(default_factory=list)


@router.post("/claims/{claim_id}/preliminary-assessment", dependencies=[_adjuster_or_reviewer])
def assessment(claim_id: ClaimId, idempotency_key: str | None = Header(None, max_length=150)):
    result = generate_preliminary_assessment(claim_id, idempotency_key or uuid4().hex)
    if not result["ok"]:
        status_code = 404 if result["error_code"] == "CLAIM_NOT_FOUND" else 503
        raise HTTPException(status_code, result["error_code"])
    return result


@router.post("/reviews/{review_id}/decision", dependencies=[_reviewer_only])
def review(review_id: str, request: Decision):
    if not request.reason.strip():
        raise HTTPException(422, "Add reviewer remarks before recording the decision.")
    try:
        return decide(review_id, request.model_dump(exclude={"reviewer_name"}), request.reviewer_name)
    except KeyError:
        raise HTTPException(404, "Review not found.")
    except ValueError:
        raise HTTPException(409, "Review is not pending.")


@router.get("/reviews/pending", dependencies=[_reviewer_only])
def pending():
    return pending_reviews()


@router.get("/reviews/cases", dependencies=[_reviewer_only])
def cases():
    return review_cases()


@router.get("/reviews/generated-reports", dependencies=[_adjuster_or_reviewer])
def reports():
    return generated_reports()


@router.post("/reviews/{review_id}/submit", dependencies=[_adjuster_or_reviewer])
def submit_saved_report(review_id: str):
    try:
        result = submit_review_run(review_id)
    except KeyError:
        raise HTTPException(404, "Generated report not found.")
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    if result.get("event") == "failed":
        raise HTTPException(503, result)
    return result


@router.delete("/reviews/{review_id}", dependencies=[_reviewer_only])
def delete_case(review_id: str):
    try:
        delete_review_case(review_id)
    except KeyError:
        raise HTTPException(404, "Review case not found.")
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return {"deleted": True, "review_id": review_id}
