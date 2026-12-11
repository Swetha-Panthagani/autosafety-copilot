"""Answerer agent: writes a cited answer from the retrieved chunks.

On a retry it gets the citation checker's complaints and rewrites the answer.
"""

from typing import Any

from app.agents.prompts import retry_feedback
from app.agents.router import Node
from app.agents.state import AgentState
from app.llm.base import ChatMessage, LLMProvider
from app.rag.context import format_context
from app.rag.prompts import ANSWER_SYSTEM, NO_SOURCES_ANSWER, build_user_message


def make_answerer(llm: LLMProvider) -> Node:
    async def answer(state: AgentState) -> dict[str, Any]:
        chunks = state.get("chunks", [])
        attempts = state.get("attempts", 0) + 1
        if not chunks:
            return {"answer": NO_SOURCES_ANSWER, "attempts": attempts}

        question = state.get("standalone_question") or state["question"]
        messages: list[ChatMessage] = [
            *state.get("history", []),
            {"role": "user", "content": build_user_message(question, format_context(chunks))},
        ]
        if state.get("problems"):
            # Show the model its previous draft and what was wrong with it.
            messages.append({"role": "assistant", "content": state.get("answer", "")})
            messages.append({"role": "user", "content": retry_feedback(state["problems"])})

        resp = await llm.complete(ANSWER_SYSTEM, messages)
        return {
            "answer": resp.text.strip(),
            "attempts": attempts,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }

    return answer
