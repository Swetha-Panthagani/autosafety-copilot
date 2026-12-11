"""Ingestion pipeline: file -> pages -> chunks -> embeddings -> MongoDB.

The job is idempotent: re-running it for the same document deletes the old
chunks first, so a retried or repeated job never leaves duplicates.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from redis.asyncio import Redis

from app.config import Settings
from app.db.mongo import CHUNKS, DOCUMENTS, Database
from app.ingestion.chunker import Chunk, chunk_pages
from app.ingestion.embedder import Embedder
from app.ingestion.parser import parse_file
from app.services.cache import bump_corpus_version

log = logging.getLogger(__name__)

EMBED_BATCH = 64


def _now() -> datetime:
    return datetime.now(UTC)


async def register_document(
    db: Database,
    *,
    path: Path,
    title: str,
    source_id: str | None = None,
    kind: str = "upload",
    url: str | None = None,
) -> str:
    """Create (or reset) a `documents` row in status 'queued' and return its id.

    A catalogued source keeps one document id, so re-ingesting it replaces
    its chunks instead of adding a second copy.
    """
    now = _now()
    if source_id:
        existing = await db[DOCUMENTS].find_one({"source_id": source_id}, {"_id": 1})
        if existing:
            await db[DOCUMENTS].update_one(
                {"_id": existing["_id"]},
                {
                    "$set": {
                        "path": str(path),
                        "title": title,
                        "status": "queued",
                        "error": None,
                        "updated_at": now,
                    }
                },
            )
            return str(existing["_id"])
    doc_id = uuid.uuid4().hex
    await db[DOCUMENTS].insert_one(
        {
            "_id": doc_id,
            "source_id": source_id or f"upload-{doc_id[:8]}",
            "title": title,
            "kind": kind,
            "url": url,
            "path": str(path),
            "status": "queued",
            "error": None,
            "n_pages": None,
            "n_chunks": None,
            "created_at": now,
            "updated_at": now,
        }
    )
    return doc_id


def _embedding_input(title: str, chunk: Chunk) -> str:
    # A short header with the document title and section gives the embedding
    # context the raw chunk text often lacks ("the manufacturer shall...").
    header = f"{title} | {chunk.section}" if chunk.section else title
    return f"{header}\n{chunk.text}"


async def ingest_document(
    db: Database,
    embedder: Embedder,
    settings: Settings,
    doc_id: str,
    redis: Redis | None = None,
) -> int:
    """Parse, chunk, embed and store one document. Returns the number of chunks.

    With `redis`, the corpus version is bumped afterwards so cached answers that
    were computed without this document are no longer served."""
    doc = await db[DOCUMENTS].find_one({"_id": doc_id})
    if doc is None:
        raise LookupError(f"document {doc_id} not found")
    await db[DOCUMENTS].update_one(
        {"_id": doc_id}, {"$set": {"status": "processing", "updated_at": _now()}}
    )
    try:
        pages = await asyncio.to_thread(parse_file, Path(doc["path"]))
        if not pages:
            raise ValueError("no text could be extracted (is it a scanned PDF?)")
        chunks = chunk_pages(pages, settings.chunk_size_words, settings.chunk_overlap_words)

        vectors: list[list[float]] = []
        inputs = [_embedding_input(doc["title"], c) for c in chunks]
        for start in range(0, len(inputs), EMBED_BATCH):
            vectors.extend(await embedder.embed_documents(inputs[start : start + EMBED_BATCH]))

        rows: list[dict[str, Any]] = [
            {
                "_id": f"{doc_id}:{c.index:05d}",
                "doc_id": doc_id,
                "source_id": doc["source_id"],
                "title": doc["title"],
                "kind": doc.get("kind", "upload"),
                "index": c.index,
                "page": c.page,
                "page_end": c.page_end,
                "section": c.section,
                "text": c.text,
                "n_words": c.n_words,
                "embedding": vec,
            }
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        await db[CHUNKS].delete_many({"doc_id": doc_id})
        if rows:
            await db[CHUNKS].insert_many(rows)
        await db[DOCUMENTS].update_one(
            {"_id": doc_id},
            {
                "$set": {
                    "status": "ready",
                    "error": None,
                    "n_pages": len(pages),
                    "n_chunks": len(rows),
                    "updated_at": _now(),
                }
            },
        )
        if redis is not None:
            await bump_corpus_version(redis)
        log.info("Ingested %s: %d pages, %d chunks", doc["title"], len(pages), len(rows))
        return len(rows)
    except Exception as exc:
        await db[DOCUMENTS].update_one(
            {"_id": doc_id},
            {"$set": {"status": "failed", "error": str(exc)[:500], "updated_at": _now()}},
        )
        raise
