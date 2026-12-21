"""LangChain callback handler for LLM and tool lifecycle observability."""

from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger("knowledgehub.callbacks")


class KnowledgeHubCallbackHandler(BaseCallbackHandler):
    """Record LLM and tool start/end/error events without leaking secrets."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self._starts: dict[str, float] = {}

    def _record(self, event_type: str, run_id: Any, **details: Any) -> None:
        entry = {"event": event_type, "run_id": str(run_id), **details}
        self.events.append(entry)
        log.info(json.dumps(entry, default=str, sort_keys=True))

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any, **kwargs: Any) -> None:
        self._starts[str(run_id)] = perf_counter()
        self._record("llm_start", run_id, prompt_count=len(prompts))

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        started = self._starts.pop(str(run_id), perf_counter())
        self._record("llm_end", run_id, duration_ms=round((perf_counter() - started) * 1000, 2))

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        started = self._starts.pop(str(run_id), perf_counter())
        self._record(
            "llm_error",
            run_id,
            error_type=type(error).__name__,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: Any, **kwargs: Any) -> None:
        self._starts[str(run_id)] = perf_counter()
        self._record("tool_start", run_id, tool_name=(serialized or {}).get("name", "unknown"))

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        started = self._starts.pop(str(run_id), perf_counter())
        self._record("tool_end", run_id, duration_ms=round((perf_counter() - started) * 1000, 2))

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        started = self._starts.pop(str(run_id), perf_counter())
        self._record(
            "tool_error",
            run_id,
            error_type=type(error).__name__,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
