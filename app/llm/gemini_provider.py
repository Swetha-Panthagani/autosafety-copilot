"""Gemini via the google-genai SDK (async API). Useful because of its free tier.

GEMINI_MODEL defaults to the `gemini-flash-latest` alias; pin a specific model
id in production so behaviour does not change underneath you.
"""

from collections.abc import AsyncIterator

from google import genai
from google.genai import errors, types

from app.llm.base import ChatMessage, LLMError, LLMResponse, LLMUsage


def _contents(messages: list[ChatMessage]) -> list[types.Content]:
    # Gemini calls the assistant role "model".
    return [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]


def _usage(meta: types.GenerateContentResponseUsageMetadata | None) -> LLMUsage:
    if meta is None:
        return LLMUsage()
    return LLMUsage(meta.prompt_token_count or 0, meta.candidates_token_count or 0)


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, max_tokens: int, api_key: str | None = None) -> None:
        self.model = model
        self.max_tokens = max_tokens
        # With api_key=None the SDK reads GEMINI_API_KEY / GOOGLE_API_KEY.
        self._client = genai.Client(api_key=api_key)

    def _config(self, system: str, max_tokens: int | None) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens or self.max_tokens
        )

    async def complete(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> LLMResponse:
        try:
            resp = await self._client.aio.models.generate_content(
                model=self.model,
                contents=_contents(messages),
                config=self._config(system, max_tokens),
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini API error: {exc}") from exc
        return LLMResponse(
            text=resp.text or "", model=self.model, usage=_usage(resp.usage_metadata)
        )

    async def stream(
        self, system: str, messages: list[ChatMessage], max_tokens: int | None = None
    ) -> AsyncIterator[str | LLMUsage]:
        usage = LLMUsage()
        try:
            async for chunk in await self._client.aio.models.generate_content_stream(
                model=self.model,
                contents=_contents(messages),
                config=self._config(system, max_tokens),
            ):
                if chunk.text:
                    yield chunk.text
                if chunk.usage_metadata is not None:
                    usage = _usage(chunk.usage_metadata)
        except errors.APIError as exc:
            raise LLMError(f"Gemini API error: {exc}") from exc
        yield usage
