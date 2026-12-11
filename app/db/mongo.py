"""MongoDB access using PyMongo's native async API.

Motor (the old async driver) was deprecated in May 2025 in favour of
`pymongo.AsyncMongoClient`, so this project uses the native client.

Collections
-----------
documents      one row per source file, with its ingestion status
chunks         text chunks with page/section metadata and an embedding vector
conversations  one row per chat turn (question, answer, citations, latency, tokens)
feedback       thumbs up/down on answers
"""

import logging
from typing import Any

from pymongo import ASCENDING, DESCENDING, TEXT, AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import CollectionInvalid, OperationFailure
from pymongo.operations import SearchIndexModel

from app.config import Settings

log = logging.getLogger(__name__)

MongoDoc = dict[str, Any]
Database = AsyncDatabase[MongoDoc]

DOCUMENTS = "documents"
CHUNKS = "chunks"
CONVERSATIONS = "conversations"
FEEDBACK = "feedback"


def create_mongo_client(uri: str) -> AsyncMongoClient[MongoDoc]:
    # The client holds a connection pool; create it once per process (in the lifespan).
    return AsyncMongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)


def get_database(client: AsyncMongoClient[MongoDoc], name: str) -> Database:
    return client[name]


async def ping_mongo(client: AsyncMongoClient[MongoDoc]) -> bool:
    await client.admin.command("ping")
    return True


async def ensure_indexes(db: Database) -> None:
    """Regular B-tree / text indexes. Safe to call on every startup (idempotent)."""
    await db[DOCUMENTS].create_index([("status", ASCENDING)])
    await db[DOCUMENTS].create_index([("source_id", ASCENDING)])
    await db[CHUNKS].create_index([("doc_id", ASCENDING), ("index", ASCENDING)])
    await db[CHUNKS].create_index([("source_id", ASCENDING)])
    # Classic full-text index: the keyword-search fallback when Atlas Search is absent.
    await db[CHUNKS].create_index(
        [("text", TEXT), ("section", TEXT), ("title", TEXT)],
        name="chunk_text_fallback",
        weights={"section": 3, "title": 2, "text": 1},
    )
    await db[CONVERSATIONS].create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
    await db[CONVERSATIONS].create_index([("created_at", DESCENDING)])
    await db[FEEDBACK].create_index([("turn_id", ASCENDING)])


async def ensure_search_indexes(db: Database, settings: Settings) -> bool:
    """Create the Atlas Vector Search and Atlas Search (full-text) indexes.

    Returns True when the server supports Atlas Search (Atlas or Atlas Local),
    False on plain MongoDB, in which case retrieval falls back to in-process
    cosine similarity plus the classic $text index.
    """
    if CHUNKS not in await db.list_collection_names():
        try:
            await db.create_collection(CHUNKS)
        except CollectionInvalid:
            pass  # the api and the worker start together; the other one created it first
    chunks = db[CHUNKS]
    try:
        cursor = await chunks.list_search_indexes()
        existing = {ix["name"] async for ix in cursor}
    except OperationFailure as exc:
        log.info("Atlas Search not available (%s); using fallback retrieval", exc.code)
        return False

    wanted: list[SearchIndexModel] = []
    if settings.vector_index_name not in existing:
        wanted.append(
            SearchIndexModel(
                name=settings.vector_index_name,
                type="vectorSearch",
                definition={
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": settings.embedding_dim,
                            "similarity": "cosine",
                        },
                        # Lets $vectorSearch pre-filter by source.
                        {"type": "filter", "path": "source_id"},
                    ]
                },
            )
        )
    if settings.text_index_name not in existing:
        wanted.append(
            SearchIndexModel(
                name=settings.text_index_name,
                type="search",
                definition={
                    "mappings": {
                        "dynamic": False,
                        "fields": {
                            "text": {"type": "string"},
                            "section": {"type": "string"},
                            "title": {"type": "string"},
                            "source_id": {"type": "token"},
                        },
                    }
                },
            )
        )
    if wanted:
        try:
            await chunks.create_search_indexes(wanted)
        except OperationFailure as exc:
            # The api and the worker both run this at startup. If the other process
            # created the indexes a moment earlier, Atlas rejects the duplicate names.
            if "duplicate index name" not in str(exc) and "already exists" not in str(exc):
                raise
            log.info("Search indexes were created concurrently by another process")
            return True
        log.info("Created search indexes: %s", [m.document["name"] for m in wanted])
    return True
