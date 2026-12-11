"""Chat engine that answers with the LangGraph agent graph.

The graph runs to completion before the answer is shown: the citation checker
must see the whole answer before it can approve it. While it runs, the client
gets a `status` event per agent step (route chosen, sources found, check
result, retry), then the verified answer is streamed in small pieces.
"""

from collections.abc import AsyncIterator
from typing import Any

from app.agents.graph import build_graph
from app.agents.state import AgentState
from app.config import Settings
from app.db.mongo import Database
from app.llm.base import ChatMessage, LLMError, LLMProvider
from app.retrieval.search import Retriever
from app.services.cache import AnswerCache
from app.services.chat import ChatEngine, TurnResult
from app.services.events import ChatEvent, StatusEvent, TokenEvent
from app.services.memory import SessionMemory

WORDS_PER_TOKEN_EVENT = 4


def _status(node: str, update: dict[str, Any]) -> StatusEvent:
    if node == "router":
        return StatusEvent("routed", update.get("route"))
    if node == "cache_check":
        return StatusEvent("cache_hit" if update.get("cached") else "cache_miss")
    if node == "retriever":
        return StatusEvent("retrieved", f"{len(update.get('chunks', []))} sources")
    if node == "answerer":
        return StatusEvent("answered", f"attempt {update.get('attempts')}")
    if node == "citation_checker":
        if update.get("verified"):
            return StatusEvent("citations_verified")
        return StatusEvent("citations_rejected", "; ".join(update.get("problems", []))[:300])
    return StatusEvent(node)


class AgentChatEngine(ChatEngine):
    def __init__(
        self,
        db: Database,
        retriever: Retriever,
        llm: LLMProvider,
        settings: Settings,
        cache: AnswerCache | None = None,
        memory: SessionMemory | None = None,
    ) -> None:
        super().__init__(db, retriever, llm, settings, cache, memory)
        self.graph = build_graph(llm, retriever, cache)

    async def generate(
        self,
        question: str,
        history: list[ChatMessage],
        result: TurnResult,
        use_cache: bool = True,
    ) -> AsyncIterator[ChatEvent]:
        state: AgentState = {"question": question, "history": history, "allow_cache": use_cache}
        final: dict[str, Any] = {}
        try:
            async for update in self.graph.astream(state, stream_mode="updates"):
                for node, out in update.items():
                    out = out or {}
                    # Token counts are additive across nodes; everything else is last-write.
                    result.usage.input_tokens += out.pop("input_tokens", 0)
                    result.usage.output_tokens += out.pop("output_tokens", 0)
                    final.update(out)
                    yield _status(node, out)
        except LLMError as exc:
            result.error = str(exc)
            return

        result.answer = final.get("answer", "")
        result.citations = final.get("citations", [])
        result.chunk_ids = [c.chunk_id for c in final.get("chunks", [])]
        result.route = final.get("route")
        result.standalone_question = final.get("standalone_question")
        result.cached = bool(final.get("cached"))
        result.verified = final.get("verified")
        result.extra = {"attempts": final.get("attempts", 0)}

        words = result.answer.split(" ")
        for i in range(0, len(words), WORDS_PER_TOKEN_EVENT):
            piece = " ".join(words[i : i + WORDS_PER_TOKEN_EVENT])
            yield TokenEvent(piece if i == 0 else " " + piece)
