"""The LangGraph agent graph.

    START -> router --off_topic--> refuse ------------------------------> END
                    \\--> cache_check --hit--> END
                                     \\--> retriever -> answerer -> citation_checker
                                                          ^              |
                                                          |--retry (1x)--|
                                                                         \\--> finalize -> END

- router: classifies the question and rewrites follow-ups into a standalone question.
- cache_check: looks up the standalone question in the Redis answer cache.
- retriever: hybrid search, narrowed to a regulation the question names.
- answerer: writes the cited answer (rewrites it on retry).
- citation_checker: deterministic label checks + LLM judge; retries once on failure.
- finalize: maps citations to sources, adds a note if still unverified.
"""

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.answerer import make_answerer
from app.agents.citation_checker import make_citation_checker
from app.agents.prompts import OFF_TOPIC_ANSWER, UNVERIFIED_NOTE
from app.agents.retriever import make_retriever
from app.agents.router import make_router
from app.agents.state import AgentState
from app.llm.base import LLMProvider
from app.rag.context import extract_citations
from app.retrieval.search import Retriever
from app.services.cache import AnswerCache

MAX_ATTEMPTS = 2  # first answer + one retry


async def refuse(state: AgentState) -> dict[str, Any]:
    return {"answer": OFF_TOPIC_ANSWER, "citations": [], "verified": True}


async def finalize(state: AgentState) -> dict[str, Any]:
    answer = state.get("answer", "")
    citations = extract_citations(answer, state.get("chunks", []))
    if not state.get("verified", False) and citations:
        answer += UNVERIFIED_NOTE
    return {"answer": answer, "citations": citations}


def after_router(state: AgentState) -> str:
    return "refuse" if state.get("route") == "off_topic" else "cache_check"


def after_cache(state: AgentState) -> str:
    return "hit" if state.get("cached") else "miss"


def after_check(state: AgentState) -> str:
    if state.get("verified") or not state.get("problems"):
        return "done"
    return "retry" if state.get("attempts", 0) < MAX_ATTEMPTS else "done"


def build_graph(
    llm: LLMProvider, retriever: Retriever, cache: AnswerCache | None = None
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    async def cache_check(state: AgentState) -> dict[str, Any]:
        if cache is None or not state.get("allow_cache", True):
            return {"cached": False}
        hit = await cache.get(state.get("standalone_question") or state["question"])
        if hit is None:
            return {"cached": False}
        return {"cached": True, "answer": hit.answer, "citations": hit.citations, "verified": True}

    graph = StateGraph(AgentState)
    graph.add_node("router", make_router(llm))
    graph.add_node("refuse", refuse)
    graph.add_node("cache_check", cache_check)
    graph.add_node("retriever", make_retriever(retriever))
    graph.add_node("answerer", make_answerer(llm))
    graph.add_node("citation_checker", make_citation_checker(llm))
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", after_router, {"refuse": "refuse", "cache_check": "cache_check"}
    )
    graph.add_edge("refuse", END)
    graph.add_conditional_edges("cache_check", after_cache, {"hit": END, "miss": "retriever"})
    graph.add_edge("retriever", "answerer")
    graph.add_edge("answerer", "citation_checker")
    graph.add_conditional_edges(
        "citation_checker", after_check, {"retry": "answerer", "done": "finalize"}
    )
    graph.add_edge("finalize", END)
    return graph.compile()
