"""FastAPI application entry point.

The lifespan handler creates every long-lived client once at startup and closes
it at shutdown: the MongoDB and Redis clients (each owns a connection pool),
the job-queue pool, and the embedding model (loading it takes seconds, so it
must not happen per request).
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import documents, health
from app.config import get_settings
from app.db.mongo import create_mongo_client, ensure_indexes, ensure_search_indexes, get_database
from app.db.redis import create_redis_client
from app.ingestion.embedder import create_embedder
from app.jobs import create_job_pool
from app.retrieval.search import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.mongo = create_mongo_client(settings.mongo_uri)
    app.state.db = get_database(app.state.mongo, settings.mongo_db)
    app.state.redis = create_redis_client(settings.redis_url)
    app.state.job_pool = None
    try:
        await ensure_indexes(app.state.db)
        atlas = await ensure_search_indexes(app.state.db, settings)
        app.state.embedder = create_embedder(settings)
        app.state.retriever = Retriever(app.state.db, app.state.embedder, settings, atlas)
        if settings.ingestion_mode == "queue":
            app.state.job_pool = await create_job_pool(settings)
        log.info("Startup complete (atlas_search=%s, embedder=%s)", atlas, settings.embedder)
        yield
    finally:
        if app.state.job_pool is not None:
            await app.state.job_pool.aclose()
        await app.state.mongo.close()
        await app.state.redis.aclose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AutoSafety Copilot",
        description="Cited answers about public automotive safety and cybersecurity regulations.",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(documents.router)
    return app


app = create_app()
