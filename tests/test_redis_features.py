from pathlib import Path

import pytest
from httpx import AsyncClient
from redis.asyncio import Redis

from app.llm.base import ChatMessage
from app.llm.fake import FakeLLM
from app.rag.prompts import ANSWER_SYSTEM
from app.services.cache import normalise_question
from app.services.rate_limit import RateLimiter
from tests.conftest import ClientFactory
from tests.helpers import REG_PAGES, upload_and_wait


def _app(client: AsyncClient):  # type: ignore[no-untyped-def]
    return client._transport.app  # type: ignore[attr-defined]


def _fake(client: AsyncClient) -> FakeLLM:
    llm = _app(client).state.chat_engine.llm
    assert isinstance(llm, FakeLLM)
    return llm


def _answerer_messages(client: AsyncClient) -> list[ChatMessage]:
    """Messages of the most recent answer-writing LLM call (not router/checker)."""
    calls = [msgs for system, msgs in _fake(client).calls if system == ANSWER_SYSTEM]
    return calls[-1]


def test_normalise_question() -> None:
    assert normalise_question("  What is  R155?? ") == normalise_question("what is r155")


async def test_repeat_question_is_served_from_cache(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    q = {"question": "What must the CSMS cover?", "stream": False}
    first = (await client.post("/chat", json=q)).json()
    calls_after_first = len(_fake(client).calls)
    second = (await client.post("/chat", json=q)).json()  # new session, same question
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"]
    assert second["citations"] == first["citations"]
    assert len(_fake(client).calls) == calls_after_first  # no LLM call at all


async def test_new_document_invalidates_cache(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    q = {"question": "What must the CSMS cover?", "stream": False}
    await client.post("/chat", json=q)
    await upload_and_wait(client, tmp_path / "second", REG_PAGES[:1])  # corpus changes
    again = (await client.post("/chat", json=q)).json()
    assert again["cached"] is False


async def test_follow_up_uses_history_and_skips_cache(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    first = (
        await client.post("/chat", json={"question": "What must the CSMS cover?", "stream": False})
    ).json()
    sid = first["session_id"]
    follow = {"question": "Who has to demonstrate it?", "session_id": sid, "stream": False}
    second = (await client.post("/chat", json=follow)).json()
    assert second["cached"] is False
    messages = _answerer_messages(client)
    assert messages[0] == {"role": "user", "content": "What must the CSMS cover?"}
    assert messages[1]["role"] == "assistant" and messages[1]["content"] == first["answer"]


async def test_memory_reloads_from_mongo(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    first = (await client.post("/chat", json={"question": "lane keeping", "stream": False})).json()
    sid = first["session_id"]
    redis: Redis = _app(client).state.redis
    await redis.delete(f"session:{sid}:turns")  # simulate expiry
    await client.post(
        "/chat", json={"question": "and the driver?", "session_id": sid, "stream": False}
    )
    messages = _answerer_messages(client)
    assert messages[0]["content"] == "lane keeping"
    assert await redis.llen(f"session:{sid}:turns") == 2


async def test_memory_keeps_last_n_turns(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    sid = "keep-n"
    for i in range(8):
        await client.post(
            "/chat", json={"question": f"lane keeping {i}", "session_id": sid, "stream": False}
        )
    redis: Redis = _app(client).state.redis
    assert await redis.llen(f"session:{sid}:turns") == 6


async def test_rate_limit(monkeypatch: pytest.MonkeyPatch, make_client: ClientFactory) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    async with make_client() as client:
        body = {"question": "anything", "stream": False}
        codes = [(await client.post("/chat", json=body)).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        blocked = await client.post("/chat", json=body)
        assert int(blocked.headers["retry-after"]) >= 1
        # Limits are per client: another user is unaffected.
        other = await client.post("/chat", json=body, headers={"x-user-id": "someone-else"})
        assert other.status_code == 200


async def test_rate_limiter_fails_open() -> None:
    dead = Redis.from_url("redis://localhost:6390/0", socket_connect_timeout=0.2)
    result = await RateLimiter(dead, limit=1).hit("u")
    assert result.allowed
    await dead.aclose()
