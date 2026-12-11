"""Short-term conversation memory in Redis.

Each session keeps its last N question/answer pairs in a Redis list
(`session:<id>:turns`), trimmed on every write and expiring after inactivity.
MongoDB keeps the full history; if the Redis copy has expired, the recent turns
are reloaded from MongoDB and the Redis list is warmed again.
"""

import json
import logging

from pymongo import DESCENDING
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.db.mongo import CONVERSATIONS, Database
from app.llm.base import ChatMessage

log = logging.getLogger(__name__)


class SessionMemory:
    def __init__(self, redis: Redis, db: Database, max_turns: int, ttl_seconds: int) -> None:
        self.redis = redis
        self.db = db
        self.max_turns = max_turns
        self.ttl = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"session:{session_id}:turns"

    async def history(self, session_id: str) -> list[ChatMessage]:
        """The recent turns as alternating user/assistant messages, oldest first."""
        pairs: list[tuple[str, str]] = []
        try:
            raw: list[str] = await self.redis.lrange(self._key(session_id), 0, -1)  # type: ignore[misc]
            pairs = [(t["q"], t["a"]) for t in map(json.loads, raw)]
        except RedisError as exc:
            log.warning("memory read failed: %s", exc)
        if not pairs:
            pairs = await self._from_mongo(session_id)
            for q, a in pairs:  # warm Redis so the next turn is fast
                await self._push(session_id, q, a)
        messages: list[ChatMessage] = []
        for q, a in pairs:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        return messages

    async def append(self, session_id: str, question: str, answer: str) -> None:
        await self._push(session_id, question, answer)

    async def _push(self, session_id: str, question: str, answer: str) -> None:
        key = self._key(session_id)
        try:
            # MULTI/EXEC: push, trim to the last N turns and refresh the TTL atomically.
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.rpush(key, json.dumps({"q": question, "a": answer}))
                pipe.ltrim(key, -self.max_turns, -1)
                pipe.expire(key, self.ttl)
                await pipe.execute()
        except RedisError as exc:
            log.warning("memory write failed: %s", exc)

    async def _from_mongo(self, session_id: str) -> list[tuple[str, str]]:
        cursor = (
            self.db[CONVERSATIONS]
            .find(
                {"session_id": session_id, "status": "ok"},
                {"question": 1, "answer": 1, "standalone_question": 1},
            )
            .sort("created_at", DESCENDING)
            .limit(self.max_turns)
        )
        rows = [row async for row in cursor]
        return [(r["question"], r["answer"]) for r in reversed(rows)]
