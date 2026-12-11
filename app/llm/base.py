"""Provider-neutral LLM interface.

Every provider (Claude, Gemini, the fake test model) implements the same two
methods, so the RAG chain and the agents never import a vendor SDK directly.
Switching provider is a config change: LLM_PROVIDER=anthropic|gemini|fake.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "LLMUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)


class LLMError(RuntimeError):
    """Raised for provider failures the caller should report to the user."""


class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> LLMResponse:
        """Return the whole reply at once."""
        ...

    def stream(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> AsyncIterator[str | LLMUsage]:
        """Yield text deltas as they arrive, then one final LLMUsage."""
        ...
