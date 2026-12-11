"""Chat engines.

`ChatEngine.answer()` is the entry point for every question:

    meta event -> load session memory (Redis) -> answer-cache fast path -> generate

`generate()` is where the two engines differ:
- ChatEngine (CHAT_MODE=simple): one retrieval + one streamed LLM call (M3).
- AgentChatEngine (CHAT_MODE=agents, default): the LangGraph agent graph (M5),
  in app/agents/engine.py.

Both store every turn in MongoDB and update memory and cache the same way.
"""

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.config import Settings
from app.db.mongo import CONVERSATIONS, Database
from app.llm.base import ChatMessage, LLMError, LLMProvider, LLMUsage
from app.rag.context import extract_citations, format_context
from app.rag.prompts import ANSWER_SYSTEM, NO_SOURCES_ANSWER, build_user_message
from app.retrieval.search import Retriever
from app.schemas.chat import Citation
from app.services.cache import AnswerCache, CachedAnswer
from app.services.events import (
    ChatEvent,
    CitationsEvent,
    DoneEvent,
    ErrorEvent,
    MetaEvent,
    StatusEvent,
    TokenEvent,
)
from app.services.memory import SessionMemory


@dataclass
class TurnResult:
    """What a generate() run produced; filled in as the run progresses."""

    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    error: str | None = None
    cached: bool = False
    route: str | None = None
    # The question the answer was really computed for (follow-ups get rewritten).
    standalone_question: str | None = None
    verified: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ChatEngine:
    def __init__(
        self,
        db: Database,
        retriever: Retriever,
        llm: LLMProvider,
        settings: Settings,
        cache: AnswerCache | None = None,
        memory: SessionMemory | None = None,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.cache = cache
        self.memory = memory

    async def answer(
        self, question: str, session_id: str | None, use_cache: bool = True
    ) -> AsyncIterator[ChatEvent]:
        started = time.perf_counter()
        turn_id = uuid.uuid4().hex
        session_id = session_id or uuid.uuid4().hex
        yield MetaEvent(turn_id=turn_id, session_id=session_id)

        history = await self.memory.history(session_id) if self.memory else []
        result = TurnResult()

        hit = None
        if self.cache and use_cache and not history:
            hit = await self.cache.get(question)
        if hit is not None:
            # Fast path: a standalone question answered before. No retrieval, no LLM.
            yield StatusEvent("cache_hit")
            result = TurnResult(
                answer=hit.answer,
                citations=hit.citations,
                chunk_ids=[c.chunk_id for c in hit.citations],
                cached=True,
                route=hit.route,
            )
            yield TokenEvent(hit.answer)
        else:
            async for ev in self.generate(question, history, result, use_cache):
                yield ev

        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        await self._store_turn(turn_id, session_id, question, result, latency_ms)
        if result.error:
            yield ErrorEvent(result.error)
            return
        if self.memory:
            await self.memory.append(session_id, question, result.answer)
        await self._update_cache(question, history, result)
        yield CitationsEvent(result.citations)
        yield DoneEvent(
            latency_ms,
            result.usage.input_tokens,
            result.usage.output_tokens,
            cached=result.cached,
            route=result.route,
        )

    async def generate(
        self,
        question: str,
        history: list[ChatMessage],
        result: TurnResult,
        use_cache: bool = True,
    ) -> AsyncIterator[ChatEvent]:
        """Simple RAG: retrieve, then stream one LLM answer."""
        yield StatusEvent("retrieving")
        chunks = await self.retriever.search(question)
        result.chunk_ids = [c.chunk_id for c in chunks]
        if not chunks:
            result.answer = NO_SOURCES_ANSWER
            yield TokenEvent(NO_SOURCES_ANSWER)
            return

        yield StatusEvent("answering", f"{len(chunks)} sources")
        user_msg = build_user_message(question, format_context(chunks))
        parts: list[str] = []
        try:
            async for item in self.llm.stream(
                ANSWER_SYSTEM, [*history, {"role": "user", "content": user_msg}]
            ):
                if isinstance(item, LLMUsage):
                    result.usage = item
                else:
                    parts.append(item)
                    yield TokenEvent(item)
        except LLMError as exc:
            result.error = str(exc)
        result.answer = "".join(parts)
        result.citations = extract_citations(result.answer, chunks)

    async def _update_cache(
        self, question: str, history: list[ChatMessage], result: TurnResult
    ) -> None:
        # Cache only grounded answers (they cite something and were not flagged),
        # keyed by standalone questions only (see services/cache.py).
        if self.cache is None or result.cached or not result.citations:
            return
        if result.verified is False:
            return
        value = CachedAnswer(result.answer, result.citations, result.route)
        if not history:
            await self.cache.set(question, value)
        if result.standalone_question and result.standalone_question != question:
            await self.cache.set(result.standalone_question, value)

    async def _store_turn(
        self,
        turn_id: str,
        session_id: str,
        question: str,
        result: TurnResult,
        latency_ms: float,
    ) -> None:
        # One document per turn (not one ever-growing array per session): no 16 MB
        # document limit to hit, and turns are cheap to query and index.
        await self.db[CONVERSATIONS].insert_one(
            {
                "_id": turn_id,
                "session_id": session_id,
                "question": question,
                "standalone_question": result.standalone_question,
                "answer": result.answer,
                "citations": [c.model_dump() for c in result.citations],
                "chunk_ids": result.chunk_ids,
                "provider": self.llm.name,
                "model": self.llm.model,
                "usage": {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                },
                "latency_ms": latency_ms,
                "cached": result.cached,
                "route": result.route,
                "verified": result.verified,
                "status": "error" if result.error else "ok",
                "error": result.error,
                "feedback": None,
                "created_at": datetime.now(UTC),
                **result.extra,
            }
        )
