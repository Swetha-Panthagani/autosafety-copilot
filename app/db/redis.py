"""Redis access using redis-py's asyncio client."""

from redis.asyncio import Redis


def create_redis_client(url: str) -> "Redis":
    # decode_responses=True returns str instead of bytes for every command.
    return Redis.from_url(url, decode_responses=True)


async def ping_redis(client: "Redis") -> bool:
    return bool(await client.ping())
