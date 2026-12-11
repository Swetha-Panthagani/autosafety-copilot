"""A deterministic, offline stand-in for a real LLM, used by tests and CI.

It never calls the network. In answer mode it copies the start of the first
source it is given and cites it with that source's label, which is enough to
test the whole pipeline (retrieval -> prompt -> streaming -> citations -> storage).
As the router it sends questions containing obviously unrelated words off-topic;
as the citation checker it approves everything. Tests can pass their own responder.
"""

import json
import re
from collections.abc import AsyncIterator, Callable

from app.llm.base import ChatMessage, LLMResponse, LLMUsage

LABEL_LINE = re.compile(r"^(\[[a-z0-9][a-z0-9\-]*, p\. \d+\])", re.MULTILINE)

Responder = Callable[[str, list[ChatMessage]], str]


OFF_TOPIC_WORDS = ("recipe", "weather", "football", "cricket", "movie", "poem")


def default_responder(system: str, messages: list[ChatMessage]) -> str:
    last = messages[-1]["content"]
    if system.startswith("TASK: ROUTE"):
        question = last.rsplit("New question:", 1)[-1].strip()
        off_topic = any(word in question.lower() for word in OFF_TOPIC_WORDS)
        route = "off_topic" if off_topic else "regulation_lookup"
        return json.dumps({"route": route, "standalone_question": question})
    if system.startswith("TASK: VERIFY"):
        return json.dumps({"supported": True, "unsupported_claims": []})
    # On a retry the last message is the checker's feedback, so look back for the sources.
    prompt = next((m["content"] for m in reversed(messages) if LABEL_LINE.search(m["content"])), "")
    match = LABEL_LINE.search(prompt)
    if match is None:
        return "I could not find this in the provided sources."
    label = match.group(1)
    # The source text starts on the line after the label line.
    body = prompt[match.end() :].split("\n", 2)
    text = body[2] if len(body) > 2 else ""
    snippet = " ".join(text.split()[:30])
    return f"According to the sources, {snippet} {label}."


class FakeLLM:
    name = "fake"

    def __init__(self, responder: Responder = default_responder, model: str = "fake-1") -> None:
        self.model = model
        self.responder = responder
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def _usage(self, system: str, messages: list[ChatMessage], text: str) -> LLMUsage:
        prompt_words = len(system.split()) + sum(len(m["content"].split()) for m in messages)
        return LLMUsage(input_tokens=prompt_words, output_tokens=len(text.split()))

    async def complete(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> LLMResponse:
        self.calls.append((system, list(messages)))
        text = self.responder(system, messages)
        return LLMResponse(text=text, model=self.model, usage=self._usage(system, messages, text))

    async def stream(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> AsyncIterator[str | LLMUsage]:
        self.calls.append((system, list(messages)))
        text = self.responder(system, messages)
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word if i == 0 else " " + word
        yield self._usage(system, messages, text)
