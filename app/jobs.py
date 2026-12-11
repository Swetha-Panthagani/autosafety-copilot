"""Job queue (arq on Redis) used to run ingestion outside the request cycle."""

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from app.config import Settings

INGEST_JOB = "ingest_document"


async def create_job_pool(settings: Settings) -> ArqRedis:
    return await create_pool(RedisSettings.from_dsn(settings.redis_url))


async def enqueue_ingestion(pool: ArqRedis, doc_id: str) -> None:
    # _job_id makes the enqueue idempotent: while a job for this document is
    # queued or running, a second enqueue is ignored.
    await pool.enqueue_job(INGEST_JOB, doc_id, _job_id=f"ingest:{doc_id}")
