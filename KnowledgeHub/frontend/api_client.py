"""HTTP client for the KnowledgeHub FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_API_URL = os.getenv("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8000")


@dataclass
class ApiResult:
    """Normalized response wrapper for backend API calls."""

    ok: bool
    status_code: int
    data: Any = None
    error: str | None = None
    request_id: str | None = None
    latency_ms: str | None = None


class KnowledgeHubClient:
    """Thin httpx client covering all KnowledgeHub FastAPI routes."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        timeout: float = 60.0,
        role: str = "reviewer",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.role = role

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        expect_bytes: bool = False,
    ) -> ApiResult:
        url = f"{self.base_url}{path}"
        merged_headers = {"X-User-Role": self.role, **(headers or {})}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, json=json, headers=merged_headers)
        except httpx.ConnectError:
            return ApiResult(
                ok=False,
                status_code=0,
                error=(
                    f"Cannot connect to KnowledgeHub API at {self.base_url}. "
                    "Start FastAPI with: python -m uvicorn knowledgehub.api.main:app --app-dir src --reload"
                ),
            )
        except httpx.TimeoutException:
            return ApiResult(
                ok=False,
                status_code=0,
                error=f"Request to {path} timed out after {self.timeout:.0f}s.",
            )
        except httpx.HTTPError as exc:
            return ApiResult(ok=False, status_code=0, error=f"HTTP error: {exc}")

        request_id = response.headers.get("X-Request-ID")
        latency_ms = response.headers.get("X-Latency-Ms")

        if response.is_success:
            payload = response.content if expect_bytes else response.json()
            return ApiResult(
                ok=True,
                status_code=response.status_code,
                data=payload,
                request_id=request_id,
                latency_ms=latency_ms,
            )

        error_message = self._extract_error(response)
        return ApiResult(
            ok=False,
            status_code=response.status_code,
            error=error_message,
            request_id=request_id,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _extract_error(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text or f"HTTP {response.status_code}"

        if isinstance(payload, dict) and "detail" in payload:
            detail = payload["detail"]
            if isinstance(detail, dict):
                return detail.get("message") or str(detail)
            return str(detail)
        return str(payload)

    def health(self) -> ApiResult:
        return self._request("GET", "/health")

    def query_knowledge(self, payload: dict[str, Any]) -> ApiResult:
        return self._request("POST", "/knowledge/query", json=payload)

    def get_claim(self, claim_id: str) -> ApiResult:
        return self._request("GET", f"/claims/{claim_id}")

    def list_claim_evidence(self, claim_id: str) -> ApiResult:
        return self._request("GET", f"/claims/{claim_id}/evidence")

    def download_claim_evidence(self, claim_id: str, index: int) -> ApiResult:
        return self._request("GET", f"/claims/{claim_id}/evidence/{index}", expect_bytes=True)

    def generate_preliminary_assessment(
        self, claim_id: str, idempotency_key: str | None = None
    ) -> ApiResult:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request(
            "POST", f"/claims/{claim_id}/preliminary-assessment", headers=headers
        )

    def list_generated_reports(self) -> ApiResult:
        return self._request("GET", "/reviews/generated-reports")

    def submit_review(self, review_id: str) -> ApiResult:
        return self._request("POST", f"/reviews/{review_id}/submit")

    def list_pending_reviews(self) -> ApiResult:
        return self._request("GET", "/reviews/pending")

    def list_review_cases(self) -> ApiResult:
        return self._request("GET", "/reviews/cases")

    def submit_decision(
        self, review_id: str, action: str, reviewer_name: str, reason: str
    ) -> ApiResult:
        return self._request(
            "POST",
            f"/reviews/{review_id}/decision",
            json={
                "action": action,
                "reviewer_name": reviewer_name,
                "reason": reason,
            },
        )

    def delete_review_case(self, review_id: str) -> ApiResult:
        return self._request("DELETE", f"/reviews/{review_id}")
