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

from app.agents.engine import AgentChatEngine
from app.api import chat, documents, health
from app.config import get_settings
from app.db.mongo import create_mongo_client, ensure_indexes, ensure_search_indexes, get_database
from app.db.redis import create_redis_client
from app.ingestion.embedder import create_embedder
from app.jobs import create_job_pool
from app.llm.factory import create_llm
from app.rag.prompts import PROMPT_VERSION
from app.retrieval.search import Retriever
from app.services.cache import AnswerCache
from app.services.chat import ChatEngine
from app.services.memory import SessionMemory
from app.services.rate_limit import RateLimiter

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
        app.state.llm = create_llm(settings)
        llm = app.state.llm
        cache = AnswerCache(
            app.state.redis,
            settings.cache_ttl_seconds,
            namespace=f"{PROMPT_VERSION}|{llm.name}|{llm.model}",
        )
        memory = SessionMemory(
            app.state.redis, app.state.db, settings.session_max_turns, settings.session_ttl_seconds
        )
        app.state.rate_limiter = RateLimiter(app.state.redis, settings.rate_limit_per_minute)
        engine_cls = AgentChatEngine if settings.chat_mode == "agents" else ChatEngine
        app.state.chat_engine = engine_cls(
            app.state.db, app.state.retriever, llm, settings, cache=cache, memory=memory
        )
        if settings.ingestion_mode == "queue":
            app.state.job_pool = await create_job_pool(settings)
        log.info(
            "Startup complete (atlas_search=%s, embedder=%s, llm=%s/%s)",
            atlas,
            settings.embedder,
            app.state.llm.name,
            app.state.llm.model,
        )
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
        version="0.5.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    return app


app = create_app()
