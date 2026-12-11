"""FastAPI dependencies: hand request handlers the shared clients from app.state."""

from typing import Annotated

from arq.connections import ArqRedis
from fastapi import Depends, Request
from redis.asyncio import Redis

from app.config import Settings, get_settings
from app.db.mongo import Database
from app.ingestion.embedder import Embedder
from app.retrieval.search import Retriever


def get_db(request: Request) -> Database:
    db: Database = request.app.state.db
    return db


def get_redis(request: Request) -> Redis:
    redis: Redis = request.app.state.redis
    return redis


def get_job_pool(request: Request) -> ArqRedis | None:
    pool: ArqRedis | None = request.app.state.job_pool
    return pool


def get_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_retriever(request: Request) -> Retriever:
    retriever: Retriever = request.app.state.retriever
    return retriever


SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Database, Depends(get_db)]
RedisDep = Annotated[Redis, Depends(get_redis)]
JobPoolDep = Annotated[ArqRedis | None, Depends(get_job_pool)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
