"""Redis answer cache.

Key = sha256(prompt version | provider | model | corpus version | normalised question).

- PROMPT_VERSION changes when prompts change, so stale answers stop being served.
- The corpus version is bumped after every successful ingestion, so adding or
  re-ingesting a document invalidates every cached answer at once (no scan/delete).
- Entries expire after CACHE_TTL_SECONDS.

Only standalone questions are cached. A follow-up like "and what about R156?"
means different things in different conversations, so it must not be keyed on
its text alone (M5 rewrites follow-ups into standalone questions first).
"""

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.schemas.chat import Citation

log = logging.getLogger(__name__)

CORPUS_VERSION_KEY = "corpus:version"
_PUNCT_END = re.compile(r"[\s?.!]+$")


def normalise_question(question: str) -> str:
    return _PUNCT_END.sub("", " ".join(question.lower().split()))


@dataclass
class CachedAnswer:
    answer: str
    citations: list[Citation]
    route: str | None = None


class AnswerCache:
    def __init__(self, redis: Redis, ttl_seconds: int, namespace: str) -> None:
        self.redis = redis
        self.ttl = ttl_seconds
        self.namespace = namespace  # "<prompt version>|<provider>|<model>"

    async def _key(self, question: str) -> str:
        corpus = await self.redis.get(CORPUS_VERSION_KEY) or "0"
        raw = f"{self.namespace}|{corpus}|{normalise_question(question)}"
        return "answer:" + hashlib.sha256(raw.encode()).hexdigest()

    async def get(self, question: str) -> CachedAnswer | None:
        try:
            raw = await self.redis.get(await self._key(question))
        except RedisError as exc:  # fail open: a cache outage must not break chat
            log.warning("cache get failed: %s", exc)
            return None
        if raw is None:
            return None
        data: dict[str, Any] = json.loads(raw)
        return CachedAnswer(
            answer=data["answer"],
            citations=[Citation(**c) for c in data["citations"]],
            route=data.get("route"),
        )

    async def set(self, question: str, value: CachedAnswer) -> None:
        payload = json.dumps(
            {
                "answer": value.answer,
                "citations": [c.model_dump() for c in value.citations],
                "route": value.route,
            }
        )
        try:
            await self.redis.set(await self._key(question), payload, ex=self.ttl)
        except RedisError as exc:
            log.warning("cache set failed: %s", exc)


async def bump_corpus_version(redis: Redis) -> None:
    """Call after the indexed documents change: invalidates all cached answers."""
    try:
        await redis.incr(CORPUS_VERSION_KEY)
    except RedisError as exc:
        log.warning("could not bump corpus version: %s", exc)
