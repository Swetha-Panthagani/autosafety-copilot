"""Chat endpoints.

POST /chat                      ask a question (SSE stream or JSON)
GET  /conversations/{session}   the stored turns of a session
POST /feedback                  thumbs up / down on one answer
"""

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sse_starlette import EventSourceResponse, ServerSentEvent

from app.db.mongo import CONVERSATIONS, FEEDBACK
from app.deps import DbDep
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation,
    FeedbackRequest,
    FeedbackResponse,
    Turn,
    Usage,
)
from app.services.chat import ChatEngine
from app.services.events import (
    ChatEvent,
    CitationsEvent,
    DoneEvent,
    ErrorEvent,
    MetaEvent,
    TokenEvent,
    event_payload,
)

router = APIRouter(tags=["chat"])


def get_chat_engine(request: Request) -> ChatEngine:
    engine: ChatEngine = request.app.state.chat_engine
    return engine


ChatEngineDep = Annotated[ChatEngine, Depends(get_chat_engine)]


async def enforce_rate_limit(request: Request, response: Response) -> None:
    """Per-client sliding-window limit. The client is the X-User-Id header if sent,
    otherwise the caller's IP address."""
    limiter = request.app.state.rate_limiter
    client_id = request.headers.get("x-user-id") or (
        request.client.host if request.client else "anonymous"
    )
    result = await limiter.hit(client_id)
    if not result.allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            headers={"Retry-After": str(result.retry_after_seconds)},
        )
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)


async def _collect(events: AsyncIterator[ChatEvent]) -> ChatResponse:
    turn_id = session_id = ""
    parts: list[str] = []
    citations: list[Citation] = []
    done: DoneEvent | None = None
    async for ev in events:
        if isinstance(ev, MetaEvent):
            turn_id, session_id = ev.turn_id, ev.session_id
        elif isinstance(ev, TokenEvent):
            parts.append(ev.text)
        elif isinstance(ev, CitationsEvent):
            citations = ev.citations
        elif isinstance(ev, DoneEvent):
            done = ev
        elif isinstance(ev, ErrorEvent):
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, ev.message)
    assert done is not None
    return ChatResponse(
        turn_id=turn_id,
        session_id=session_id,
        answer="".join(parts),
        citations=citations,
        cached=done.cached,
        latency_ms=done.latency_ms,
        usage=Usage(input_tokens=done.input_tokens, output_tokens=done.output_tokens),
        route=done.route,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={200: {"content": {"text/event-stream": {}}}, 429: {"description": "Rate limited"}},
    dependencies=[Depends(enforce_rate_limit)],
)
async def chat(body: ChatRequest, engine: ChatEngineDep) -> ChatResponse | EventSourceResponse:
    events = engine.answer(body.question, body.session_id, use_cache=body.use_cache)
    if not body.stream:
        return await _collect(events)

    async def sse() -> AsyncIterator[ServerSentEvent]:
        async for ev in events:
            yield ServerSentEvent(event=ev.event, data=json.dumps(event_payload(ev)))

    return EventSourceResponse(sse())


@router.get("/conversations/{session_id}", response_model=list[Turn])
async def get_conversation(session_id: str, db: DbDep) -> list[Turn]:
    cursor = db[CONVERSATIONS].find({"session_id": session_id}).sort("created_at", 1)
    turns = [
        Turn(turn_id=doc["_id"], **{k: v for k, v in doc.items() if k in Turn.model_fields})
        async for doc in cursor
    ]
    if not turns:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    return turns


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def feedback(body: FeedbackRequest, db: DbDep) -> FeedbackResponse:
    result = await db[CONVERSATIONS].update_one(
        {"_id": body.turn_id}, {"$set": {"feedback": body.rating}}
    )
    if result.matched_count == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Turn not found")
    feedback_id = uuid.uuid4().hex
    await db[FEEDBACK].insert_one(
        {
            "_id": feedback_id,
            "turn_id": body.turn_id,
            "rating": body.rating,
            "comment": body.comment,
            "created_at": datetime.now(UTC),
        }
    )
    return FeedbackResponse(id=feedback_id, turn_id=body.turn_id, rating=body.rating)
