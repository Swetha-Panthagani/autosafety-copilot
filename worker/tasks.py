"""arq worker: runs ingestion jobs taken from the Redis queue.

Start it with:  arq worker.tasks.WorkerSettings
"""

import logging
from typing import Any, ClassVar

from arq.connections import RedisSettings

from app.config import get_settings
from app.db.mongo import create_mongo_client, ensure_indexes, ensure_search_indexes, get_database
from app.ingestion.embedder import create_embedder
from app.ingestion.pipeline import ingest_document as run_ingestion
from app.jobs import INGEST_JOB

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

Ctx = dict[str, Any]


async def startup(ctx: Ctx) -> None:
    settings = get_settings()
    ctx["settings"] = settings
    ctx["mongo"] = create_mongo_client(settings.mongo_uri)
    ctx["db"] = get_database(ctx["mongo"], settings.mongo_db)
    await ensure_indexes(ctx["db"])
    await ensure_search_indexes(ctx["db"], settings)
    ctx["embedder"] = create_embedder(settings)  # load the model once per worker


async def shutdown(ctx: Ctx) -> None:
    await ctx["mongo"].close()


async def ingest_document(ctx: Ctx, doc_id: str) -> dict[str, Any]:
    # arq puts its own Redis connection in ctx["redis"]; reuse it to bump the corpus version.
    n_chunks = await run_ingestion(
        ctx["db"], ctx["embedder"], ctx["settings"], doc_id, redis=ctx["redis"]
    )
    return {"doc_id": doc_id, "chunks": n_chunks}


ingest_document.__name__ = INGEST_JOB


class WorkerSettings:
    functions: ClassVar[list[Any]] = [ingest_document]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 2  # embedding is CPU-heavy; more parallel jobs would just contend
    job_timeout = 900
    max_tries = 3
    # Do not keep finished-job keys: the job id is "ingest:<doc_id>", and a kept
    # result would block re-ingesting the same document for an hour.
    keep_result = 0
