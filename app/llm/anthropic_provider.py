"""Claude via the official Anthropic Python SDK (async client).

- Default model: claude-opus-5-5. Thinking on this model is adaptive and always
  on, so the request sets no `thinking` field; depth is controlled with
  `output_config.effort` (ANTHROPIC_EFFORT, default "medium").
- Server-side refusal fallbacks are enabled (`fallbacks="default"`), so a
  policy decline is retried on a fallback model inside the same call.
- Replies can contain thinking blocks; only `text` blocks are returned.
"""

from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.llm.base import ChatMessage, LLMError, LLMResponse, LLMUsage

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self, model: str, effort: str, max_tokens: int, api_key: str | None = None
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # With api_key=None the SDK resolves ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    def _params(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "system": system,
            "messages": list(messages),
            "output_config": {"effort": self.effort},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def complete(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> LLMResponse:
        try:
            # Streaming under the hood avoids HTTP timeouts on long replies.
            async with self._client.beta.messages.stream(
                **self._params(system, messages, max_tokens)
            ) as stream:
                message = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(f"Claude API error: {exc}") from exc
        if message.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        text = "".join(block.text for block in message.content if block.type == "text")
        usage = LLMUsage(message.usage.input_tokens, message.usage.output_tokens)
        return LLMResponse(text=text, model=message.model, usage=usage)

    async def stream(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> AsyncIterator[str | LLMUsage]:
        try:
            async with self._client.beta.messages.stream(
                **self._params(system, messages, max_tokens)
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                message = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(f"Claude API error: {exc}") from exc
        if message.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        yield LLMUsage(message.usage.input_tokens, message.usage.output_tokens)
