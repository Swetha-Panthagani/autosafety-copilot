"""Router agent: classifies the question and rewrites follow-ups into standalone questions."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from app.agents.parsing import parse_json_object
from app.agents.prompts import ROUTER_SYSTEM, ROUTES, router_user_message
from app.agents.state import AgentState
from app.llm.base import ChatMessage, LLMError, LLMProvider

log = logging.getLogger(__name__)

Node = Callable[[AgentState], Awaitable[dict[str, Any]]]


def history_as_text(history: list[ChatMessage], max_chars: int = 400) -> str:
    lines = []
    for msg in history:
        who = "User" if msg["role"] == "user" else "Assistant"
        text = msg["content"]
        lines.append(f"{who}: {text[:max_chars]}{'...' if len(text) > max_chars else ''}")
    return "\n".join(lines)


def make_router(llm: LLMProvider) -> Node:
    async def router(state: AgentState) -> dict[str, Any]:
        question = state["question"]
        prompt = router_user_message(question, history_as_text(state.get("history", [])))
        try:
            resp = await llm.complete(ROUTER_SYSTEM, [{"role": "user", "content": prompt}], 300)
        except LLMError as exc:
            # The router is an optimisation; if it fails, treat the question as a lookup.
            log.warning("router failed, defaulting to regulation_lookup: %s", exc)
            return {"route": "regulation_lookup", "standalone_question": question}

        data = parse_json_object(resp.text) or {}
        route = data.get("route")
        standalone = data.get("standalone_question")
        return {
            "route": route if route in ROUTES else "regulation_lookup",
            "standalone_question": standalone.strip()
            if isinstance(standalone, str) and standalone.strip()
            else question,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }

    return router
