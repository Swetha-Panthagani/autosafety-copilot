"""M3 chat engine: retrieve -> prompt -> stream the answer -> map citations -> store.

This is the "simple RAG" version: one retrieval and one LLM call per question.
"""

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from app.config import Settings
from app.db.mongo import CONVERSATIONS, Database
from app.llm.base import LLMError, LLMProvider, LLMUsage
from app.rag.context import extract_citations, format_context
from app.rag.prompts import ANSWER_SYSTEM, NO_SOURCES_ANSWER, build_user_message
from app.retrieval.search import Retriever
from app.schemas.chat import Citation
from app.services.events import (
    ChatEvent,
    CitationsEvent,
    DoneEvent,
    ErrorEvent,
    MetaEvent,
    StatusEvent,
    TokenEvent,
)


class ChatEngine:
    def __init__(
        self, db: Database, retriever: Retriever, llm: LLMProvider, settings: Settings
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    async def answer(self, question: str, session_id: str | None) -> AsyncIterator[ChatEvent]:
        started = time.perf_counter()
        turn_id = uuid.uuid4().hex
        session_id = session_id or uuid.uuid4().hex
        yield MetaEvent(turn_id=turn_id, session_id=session_id)

        yield StatusEvent("retrieving")
        chunks = await self.retriever.search(question)

        answer_parts: list[str] = []
        usage = LLMUsage()
        error: str | None = None
        if not chunks:
            answer_parts.append(NO_SOURCES_ANSWER)
            yield TokenEvent(NO_SOURCES_ANSWER)
        else:
            yield StatusEvent("answering", f"{len(chunks)} sources")
            user_msg = build_user_message(question, format_context(chunks))
            try:
                async for item in self.llm.stream(
                    ANSWER_SYSTEM, [{"role": "user", "content": user_msg}]
                ):
                    if isinstance(item, LLMUsage):
                        usage = item
                    else:
                        answer_parts.append(item)
                        yield TokenEvent(item)
            except LLMError as exc:
                error = str(exc)

        answer = "".join(answer_parts)
        citations = extract_citations(answer, chunks)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        await self._store_turn(
            turn_id=turn_id,
            session_id=session_id,
            question=question,
            answer=answer,
            citations=citations,
            chunk_ids=[c.chunk_id for c in chunks],
            usage=usage,
            latency_ms=latency_ms,
            error=error,
        )
        if error:
            yield ErrorEvent(error)
            return
        yield CitationsEvent(citations)
        yield DoneEvent(latency_ms, usage.input_tokens, usage.output_tokens, cached=False)

    async def _store_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        question: str,
        answer: str,
        citations: list[Citation],
        chunk_ids: list[str],
        usage: LLMUsage,
        latency_ms: float,
        error: str | None,
        cached: bool = False,
        route: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        # One document per turn (not one ever-growing array per session): no 16 MB
        # document limit to hit, and turns are cheap to query and index.
        await self.db[CONVERSATIONS].insert_one(
            {
                "_id": turn_id,
                "session_id": session_id,
                "question": question,
                "answer": answer,
                "citations": [c.model_dump() for c in citations],
                "chunk_ids": chunk_ids,
                "provider": self.llm.name,
                "model": self.llm.model,
                "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
                "latency_ms": latency_ms,
                "cached": cached,
                "route": route,
                "status": "error" if error else "ok",
                "error": error,
                "feedback": None,
                "created_at": datetime.now(UTC),
                **(extra or {}),
            }
        )
