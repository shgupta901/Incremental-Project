"""Application-side tool execution with validation, structured logging, and failure handling."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

from pydantic import ValidationError

from knowledgehub.observability.tracing import log_tool_call
from knowledgehub.tools.claims import get_claim_details
from knowledgehub.tools.estimates import calculate_repair_estimate
from knowledgehub.tools.knowledge import search_knowledge
from knowledgehub.tools.policy import lookup_policy_coverage


def _run_search_knowledge(query: str, source_types: list[str] | None = None, top_k: int = 5) -> dict:
    passages = search_knowledge(query, source_types=source_types, top_k=top_k)
    return {"ok": True, "passages": passages}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_claim_details": get_claim_details,
    "lookup_policy_coverage": lookup_policy_coverage,
    "calculate_repair_estimate": calculate_repair_estimate,
    "search_knowledge": _run_search_knowledge,
}


def execute_tool_request(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a requested tool inside application code with validation and failure handling."""
    started = perf_counter()
    handler = TOOL_REGISTRY.get(tool_name)
    if handler is None:
        duration_ms = (perf_counter() - started) * 1000
        log_tool_call(tool_name, arguments, "error", duration_ms, error_code="UNKNOWN_TOOL")
        return {"ok": False, "error_code": "UNKNOWN_TOOL", "message": f"Tool '{tool_name}' is not allowed."}

    try:
        result = handler(**arguments)
    except ValidationError as error:
        duration_ms = (perf_counter() - started) * 1000
        log_tool_call(tool_name, arguments, "error", duration_ms, error_code="INVALID_TOOL_ARGUMENTS")
        return {"ok": False, "error_code": "INVALID_TOOL_ARGUMENTS", "message": str(error)}
    except Exception as error:
        duration_ms = (perf_counter() - started) * 1000
        log_tool_call(tool_name, arguments, "error", duration_ms, error_code="TOOL_EXECUTION_FAILED")
        return {"ok": False, "error_code": "TOOL_EXECUTION_FAILED", "message": str(error)}

    duration_ms = (perf_counter() - started) * 1000
    status = "ok" if result.get("ok", True) else "error"
    log_tool_call(tool_name, arguments, status, duration_ms, error_code=result.get("error_code"))
    return result
