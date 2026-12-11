"""FastAPI application entry point.

The lifespan handler creates the MongoDB and Redis clients once at startup and
closes them at shutdown. Each client owns a connection pool, so creating one
per request would be slow and would leak connections.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import health
from app.config import get_settings
from app.db.mongo import create_mongo_client
from app.db.redis import create_redis_client


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.mongo = create_mongo_client(settings.mongo_uri)
    app.state.redis = create_redis_client(settings.redis_url)
    try:
        yield
    finally:
        await app.state.mongo.close()
        await app.state.redis.aclose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AutoSafety Copilot",
        description="Cited answers about public automotive safety and cybersecurity regulations.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    return app


app = create_app()
