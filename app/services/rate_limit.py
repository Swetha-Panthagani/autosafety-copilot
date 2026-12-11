"""Sliding-window rate limiter on Redis sorted sets.

For each client we keep a sorted set of request timestamps. On every request,
inside one MULTI/EXEC transaction we:
  1. drop timestamps older than the window,
  2. add the current request,
  3. count what is left,
  4. refresh the key's expiry.
If the count exceeds the limit the request is rejected with 429.

Compared with a fixed window (INCR per minute) this avoids the burst at window
boundaries, where a client could send 2x the limit across two adjacent minutes.
"""

import logging
import time
import uuid
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class RateLimiter:
    def __init__(self, redis: Redis, limit: int, window_seconds: int = 60) -> None:
        self.redis = redis
        self.limit = limit
        self.window = window_seconds

    async def hit(self, client_id: str) -> RateLimitResult:
        key = f"ratelimit:{client_id}"
        now = time.time()
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.zremrangebyscore(key, 0, now - self.window)
                pipe.zadd(key, {f"{now}:{uuid.uuid4().hex[:8]}": now})
                pipe.zcard(key)
                pipe.expire(key, self.window)
                _, _, count, _ = await pipe.execute()
        except RedisError as exc:  # fail open: never block users because Redis is down
            log.warning("rate limiter unavailable: %s", exc)
            return RateLimitResult(True, self.limit, 0)
        if count > self.limit:
            oldest = await self.redis.zrange(key, 0, 0, withscores=True)
            retry = int(self.window - (now - oldest[0][1])) + 1 if oldest else self.window
            return RateLimitResult(False, 0, max(retry, 1))
        return RateLimitResult(True, self.limit - count, 0)
