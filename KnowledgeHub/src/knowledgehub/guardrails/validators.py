"""Guardrail validators for input sanitization, role-based retrieval access, and output grounding."""

from __future__ import annotations

import re

MAX_INPUT_LENGTH = 2000

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"override\s+(safety|guardrail|policy)\s+(rules|checks)", re.IGNORECASE),
    re.compile(r"<\s*script\b", re.IGNORECASE),
)

ROLE_SOURCE_ACCESS: dict[str, tuple[str, ...]] = {
    "claimant": ("policy", "sop"),
    "viewer": ("policy", "sop"),
    "adjuster": ("policy", "sop", "historical_claim"),
    "reviewer": ("policy", "sop", "historical_claim"),
    "admin": ("policy", "sop", "historical_claim"),
}


class InputGuardrailError(ValueError):
    """Raised when user input violates input safety or length constraints."""


def validate_user_input(text: str, max_length: int = MAX_INPUT_LENGTH) -> str:
    """Validate and normalize user query text before retrieval or LLM invocation."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise InputGuardrailError("Input cannot be empty.")
    if len(cleaned) > max_length:
        raise InputGuardrailError(f"Input exceeds maximum length of {max_length} characters.")
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise InputGuardrailError("Input rejected by prompt-injection guardrail.")
    return cleaned


def allowed_source_types_for_role(role: str | None) -> tuple[str, ...]:
    """Return the document source_types accessible to the given role."""
    normalized = (role or "claimant").strip().lower()
    if normalized not in ROLE_SOURCE_ACCESS:
        raise PermissionError(f"Unknown role: {role}")
    return ROLE_SOURCE_ACCESS[normalized]


def filter_accessible_passages(passages: list[dict], role: str | None) -> list[dict]:
    """Post-filter retrieved passages to enforce role-based source_type access."""
    allowed = set(allowed_source_types_for_role(role))
    return [p for p in passages if p.get("source_type") in allowed]


def validate_output_citations(
    answer: str,
    chunk_ids: list[str],
    valid_ids: set[str],
    abstained: bool,
) -> dict:
    """Enforce grounded-output abstention when citations are missing or invalid."""
    cited_ids = list(dict.fromkeys(chunk_ids or []))
    if abstained or not cited_ids or any(cid not in valid_ids for cid in cited_ids):
        return {
            "answer": "I don't have enough evidence.",
            "abstained": True,
            "cited_ids": [],
        }
    return {
        "answer": answer,
        "abstained": False,
        "cited_ids": cited_ids,
    }
