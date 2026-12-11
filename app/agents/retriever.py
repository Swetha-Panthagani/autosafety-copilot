"""Retriever agent: hybrid search, narrowed to a named regulation when the question names one."""

import re
from typing import Any

from app.agents.router import Node
from app.agents.state import AgentState
from app.retrieval.search import Retriever

# "R155", "UN R 156", "Regulation No. 157", "FMVSS 127" -> source ids in the catalogue.
_NAMED_SOURCES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:R|Regulation\s+No\.?)\s?-?155\b", re.I), "unece-r155"),
    (re.compile(r"\b(?:R|Regulation\s+No\.?)\s?-?156\b", re.I), "unece-r156"),
    (re.compile(r"\b(?:R|Regulation\s+No\.?)\s?-?157\b", re.I), "unece-r157"),
    (re.compile(r"\bFMVSS\s*(?:No\.?\s*)?127\b", re.I), "fmvss-127-aeb"),
]


def named_sources(question: str) -> list[str]:
    return [source for pattern, source in _NAMED_SOURCES if pattern.search(question)]


def make_retriever(retriever: Retriever) -> Node:
    async def retrieve(state: AgentState) -> dict[str, Any]:
        query = state.get("standalone_question") or state["question"]
        sources = named_sources(query)
        chunks = []
        if sources:
            chunks = await retriever.search(query, source_ids=sources)
        if not chunks:  # nothing named, or the named source is not ingested
            chunks = await retriever.search(query)
        return {"chunks": chunks}

    return retrieve
