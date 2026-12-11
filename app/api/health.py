"""GET /health: checks that MongoDB and Redis both answer."""

import asyncio
from collections.abc import Awaitable

from fastapi import APIRouter, Request, Response, status

from app.config import get_settings
from app.db.mongo import ping_mongo
from app.db.redis import ping_redis
from app.schemas.health import DependencyStatus, HealthResponse

router = APIRouter(tags=["health"])


async def _check(probe: Awaitable[bool], limit_seconds: float) -> DependencyStatus:
    """Run one probe with a time limit. Any error or timeout counts as 'down'."""
    try:
        async with asyncio.timeout(limit_seconds):
            ok = await probe
    except Exception:
        return "down"
    return "ok" if ok else "down"


@router.get("/health", response_model=HealthResponse)
async def health(request: Request, response: Response) -> HealthResponse:
    timeout = get_settings().health_timeout_seconds
    # Both pings run concurrently, so the endpoint takes max(t_mongo, t_redis), not the sum.
    mongo_status, redis_status = await asyncio.gather(
        _check(ping_mongo(request.app.state.mongo), timeout),
        _check(ping_redis(request.app.state.redis), timeout),
    )
    healthy = mongo_status == "ok" and redis_status == "ok"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if healthy else "degraded", mongo=mongo_status, redis=redis_status
    )
