"""Shared structured-LLM invocation and trace helpers for KnowledgeHub agents."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
import json
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from knowledgehub.observability.callbacks import KnowledgeHubCallbackHandler
from knowledgehub.services.rag_service import PROVIDER_ERRORS, open_chat
from knowledgehub.services.retry import invoke
from knowledgehub.tools.executor import execute_tool_request

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("uvicorn.error")


def run_structured_agent(
    schema: type[T],
    system_prompt: str,
    human_prompt: str,
    variables: dict[str, Any],
    *,
    callbacks: list[Any] | None = None,
) -> tuple[T | None, str]:
    """Invoke Gemini with a typed Pydantic schema, falling back cleanly if unavailable."""
    handler_list = callbacks if callbacks is not None else [KnowledgeHubCallbackHandler()]
    try:
        model = open_chat()
        prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", human_prompt)])
        chain = prompt | model.with_structured_output(schema)
        result = invoke(chain.invoke, variables, config={"callbacks": handler_list})
        return result, "gemini"
    except (ValueError, *PROVIDER_ERRORS) as error:
        log.info("Agent fallback to deterministic mode (%s)", type(error).__name__)
        return None, "deterministic_fallback"


def run_tool_request_loop(
    system_prompt: str,
    human_prompt: str,
    tool_schemas: list[dict[str, Any]],
    *,
    max_rounds: int = 3,
    callbacks: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Let an LLM request tools via tool_calls while application code executes them."""
    handler_list = callbacks if callbacks is not None else [KnowledgeHubCallbackHandler()]
    executed: list[dict[str, Any]] = []
    try:
        model = open_chat().bind_tools(tool_schemas)
        messages: list[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        for _ in range(max_rounds):
            reply = invoke(model.invoke, messages, config={"callbacks": handler_list})
            messages.append(reply)
            tool_calls = getattr(reply, "tool_calls", None) or []
            if not tool_calls:
                break
            for call in tool_calls:
                name = call["name"]
                args = call.get("args") or {}
                output = execute_tool_request(name, args)
                executed.append({"tool": name, "args": args, "result": output})
                messages.append(ToolMessage(content=json.dumps(output), tool_call_id=call["id"]))
        return executed, "gemini"
    except (ValueError, *PROVIDER_ERRORS) as error:
        log.info("Tool-request loop fallback to deterministic mode (%s)", type(error).__name__)
        return executed, "deterministic_fallback"


def append_trace(
    state: dict[str, Any],
    agent: str,
    summary: str,
    *,
    mode: str = "deterministic",
    instruction: str | None = None,
) -> list[dict[str, Any]]:
    """Return an updated copy of the agent execution trace."""
    trace = list(state.get("agent_trace") or [])
    entry: dict[str, Any] = {
        "step": len(trace) + 1,
        "agent": agent,
        "mode": mode,
        "summary": summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if instruction:
        entry["instruction"] = instruction
    trace.append(entry)
    return trace


def mark_completed(state: dict[str, Any], agent: str) -> list[str]:
    """Return an updated deduplicated list of completed worker agents."""
    completed = list(state.get("completed_agents") or [])
    if agent not in completed:
        completed.append(agent)
    return completed
