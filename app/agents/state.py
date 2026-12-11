"""Shared state that flows through the LangGraph agent graph."""

import operator
from typing import Annotated, TypedDict

from app.llm.base import ChatMessage
from app.retrieval.search import RetrievedChunk
from app.schemas.chat import Citation


class AgentState(TypedDict, total=False):
    # Inputs
    question: str
    history: list[ChatMessage]
    allow_cache: bool

    # Router
    route: str
    standalone_question: str

    # Retriever
    chunks: list[RetrievedChunk]

    # Answerer / citation checker
    answer: str
    attempts: int
    problems: list[str]
    verified: bool

    # Output
    citations: list[Citation]
    cached: bool

    # Token usage summed across every LLM call (operator.add is the reducer).
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
