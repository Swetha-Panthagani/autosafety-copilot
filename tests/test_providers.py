"""Provider tests against mocked HTTP transports: no network, no API key."""

import json
from pathlib import Path

import anthropic
import httpx2
import pytest

from app.config import Settings
from app.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from app.llm.base import LLMError, LLMUsage
from app.llm.factory import create_llm
from app.llm.fake import FakeLLM
from app.llm.gemini_provider import GeminiProvider


def _sse(events: list[tuple[str, dict[str, object]]]) -> bytes:
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


def _claude_stream(text_parts: list[str], stop_reason: str = "end_turn") -> bytes:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 42, "output_tokens": 1},
    }
    events: list[tuple[str, dict[str, object]]] = [
        ("message_start", {"type": "message_start", "message": message}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]
    for part in text_parts:
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": part},
                },
            )
        )
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return _sse(events)


def _claude(handler: httpx2.MockTransport) -> AnthropicProvider:
    provider = AnthropicProvider("claude-opus-5-5", "medium", 1000, api_key="test-key")
    provider._client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=handler),
    )
    return provider


async def test_claude_stream_and_request_shape() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta")
        return httpx2.Response(
            200,
            content=_claude_stream(["Hello ", "world [r, p. 1]"]),
            headers={"content-type": "text/event-stream"},
        )

    provider = _claude(httpx2.MockTransport(handler))
    items = [x async for x in provider.stream("sys", [{"role": "user", "content": "hi"}])]
    assert items[:-1] == ["Hello ", "world [r, p. 1]"]
    assert items[-1] == LLMUsage(42, 7)

    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "claude-opus-5-5" and body["system"] == "sys"
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default" and "thinking" not in body
    assert FALLBACK_BETA in str(seen["beta"])

    resp = await provider.complete("sys", [{"role": "user", "content": "hi"}])
    assert resp.text == "Hello world [r, p. 1]" and resp.usage.output_tokens == 7


async def test_claude_refusal_and_http_errors() -> None:
    refusal = httpx2.MockTransport(
        lambda r: httpx2.Response(
            200,
            content=_claude_stream([], stop_reason="refusal"),
            headers={"content-type": "text/event-stream"},
        )
    )
    with pytest.raises(LLMError, match="declined"):
        await _claude(refusal).complete("s", [{"role": "user", "content": "x"}])

    error = httpx2.MockTransport(
        lambda r: httpx2.Response(
            401,
            json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}},
        )
    )
    with pytest.raises(LLMError, match="Claude API error"):
        await _claude(error).complete("s", [{"role": "user", "content": "x"}])


def test_factory_selects_provider() -> None:
    assert isinstance(create_llm(Settings(llm_provider="fake")), FakeLLM)
    claude = create_llm(Settings(llm_provider="anthropic", anthropic_api_key="k"))
    assert isinstance(claude, AnthropicProvider) and claude.model == "claude-opus-5-5"
    gemini = create_llm(Settings(llm_provider="gemini", gemini_api_key="k"))
    assert isinstance(gemini, GeminiProvider)


def test_gemini_message_mapping() -> None:
    from app.llm.gemini_provider import _contents, _usage

    contents = _contents([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    assert [c.role for c in contents] == ["user", "model"]
    assert _usage(None) == LLMUsage()


async def test_worker_ingests_a_document(tmp_path: Path, settings: Settings) -> None:
    from redis.asyncio import Redis

    from app.db.mongo import DOCUMENTS
    from app.ingestion.pipeline import register_document
    from app.services.cache import CORPUS_VERSION_KEY
    from worker import tasks

    note = tmp_path / "note.md"
    note.write_text("# Note\n\nA safe state is an operating mode without unreasonable risk.")
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    ctx: dict[str, object] = {"redis": redis}
    await tasks.startup(ctx)
    try:
        doc_id = await register_document(ctx["db"], path=note, title="Note")  # type: ignore[arg-type]
        result = await tasks.ingest_document(ctx, doc_id)
        assert result == {"doc_id": doc_id, "chunks": 1}
        doc = await ctx["db"][DOCUMENTS].find_one({"_id": doc_id})  # type: ignore[index]
        assert doc["status"] == "ready"
        assert await redis.get(CORPUS_VERSION_KEY) == "1"
        await ctx["mongo"].drop_database(settings.mongo_db)  # type: ignore[attr-defined]
    finally:
        await tasks.shutdown(ctx)
        await redis.aclose()


async def test_enqueue_creates_arq_job(settings: Settings) -> None:
    from app.jobs import create_job_pool, enqueue_ingestion

    pool = await create_job_pool(settings)
    await enqueue_ingestion(pool, "doc-123")
    assert await pool.exists("arq:job:ingest:doc-123")
    await pool.aclose()
