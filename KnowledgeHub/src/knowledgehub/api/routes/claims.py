"""Expose claim lookup and evidence endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from knowledgehub.api.auth import require_roles
from knowledgehub.services.review_service import (
    application_evidence, evidence_file_path,
)
from knowledgehub.tools.claims import get_claim_details

router = APIRouter()
_read_claim_role = Depends(require_roles("claimant", "adjuster", "reviewer", "admin"))


@router.get("/claims/{claim_id}", dependencies=[_read_claim_role])
def claim_details(claim_id: str):
    result = get_claim_details(claim_id)
    if not result["ok"]:
        raise HTTPException(404, "Claim not found.")
    return result["claim"]


@router.get("/claims/{claim_id}/evidence", dependencies=[_read_claim_role])
def list_evidence(claim_id: str):
    attachments = application_evidence(claim_id)
    if attachments is None:
        return []
    return [{"filename": item["filename"], "download_url": f"/claims/{claim_id}/evidence/{index}"}
            for index, item in enumerate(attachments)]


@router.get("/claims/{claim_id}/evidence/{index}", dependencies=[_read_claim_role])
def download_evidence(claim_id: str, index: int):
    try:
        path, filename = evidence_file_path(claim_id, index)
    except KeyError:
        raise HTTPException(404, "Evidence file not found.")
    return FileResponse(path, filename=filename)
