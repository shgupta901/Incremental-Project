"""Unauthenticated local demo endpoints for AI-assisted document search."""

from collections import defaultdict, deque
import re
from datetime import date
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from knowledgehub.api.auth import get_current_role
from knowledgehub.guardrails.validators import InputGuardrailError, validate_user_input
from knowledgehub.ingestion.indexer import open_vector_store
from knowledgehub.retrieval.context import search_filters, standalone_question
from knowledgehub.retrieval.retriever import retrieve
from knowledgehub.services.rag_service import PROVIDER_ERRORS, ask, open_chat

from knowledgehub.config.settings import CANDIDATES, TOP_K, SEARCH_MODE

router = APIRouter()
SMALL_TALK = re.compile(
    r"^\s*(hi+|hello+|hey+|hola|namaste|thanks|thank you|thx|help|"
    r"good\s+(morning|afternoon|evening))\W*$", re.IGNORECASE)
GREETING_REPLY = (
    "Hi! I can help you with motor insurance policies, claim SOPs and past claim summaries. "
    "Try asking: 'What is the deductible on a comprehensive policy?' or "
    "'Which photos are needed for a front bumper claim?'")

histories = defaultdict(lambda: deque(maxlen=6))
history_lock = Lock()


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source_types: list[Literal["policy", "sop", "historical_claim"]] | None = None
    passages_only: bool = False
    filename: str | None = None
    page: int | None = Field(None, ge=1)
    department: str | None = None
    effective_date: date | None = None
    version: str | None = None
    top_k: int = Field(default=TOP_K, ge=1, le=CANDIDATES)
    session_id: str | None = None
    mode: Literal["dense", "bm25", "hybrid"] = SEARCH_MODE


@router.post("/conversation")
@router.post("/knowledge/query")
def query(request: Query, role: str = Depends(get_current_role)):
    try:
        clean_question = validate_user_input(request.question)
    except InputGuardrailError as error:
        raise HTTPException(422, str(error)) from error

    session_id = request.session_id or uuid4().hex
    if SMALL_TALK.match(clean_question):
        return {"answer": GREETING_REPLY, "abstained": False, "citations": [],
                "retrieved_chunks": [], "rankings": [], "small_talk": True,
                "session_id": session_id}
    try:
        filters = search_filters(
            source_types=request.source_types,
            department=request.department,
            effective_date=request.effective_date,
            version=request.version,
            filename=request.filename,
            page=request.page,
            role=role,
        )
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error

    index = None if request.mode == "bm25" else open_vector_store()
    if request.passages_only:
        docs, _ = retrieve(index, clean_question, request.mode, top_k=request.top_k, filters=filters)
        return {"retrieved_chunks": [{"chunk_id": doc.id, "text": doc.page_content, **doc.metadata}
                                    for doc in docs]}
    history_key = session_id
    with history_lock:
        history = list(histories.get(history_key, ()))

    model = open_chat()
    try:
        rewritten = standalone_question(model, history, clean_question)
    except PROVIDER_ERRORS:
        rewritten = clean_question
    result = ask(
        index, model, clean_question,
        mode=request.mode,
        top_k=request.top_k,
        filters=filters,
        standalone=rewritten,
        role=role,
    )

    if not result.get('generation_unavailable'):
        with history_lock:
            histories[history_key].append({"question": rewritten, "answer": result["answer"][:1500]})
    return {
        **result,
        "session_id": session_id,
        "applied_filters": filters,
        "rewritten_query": rewritten,
    }
