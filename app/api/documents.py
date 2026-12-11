"""Document ingestion endpoints.

POST /documents        upload a PDF/Markdown/text file; ingestion runs in the background
GET  /documents        list documents and their ingestion status
GET  /documents/{id}   status of one document (queued -> processing -> ready | failed)
GET  /search           inspect what retrieval returns for a query (debugging aid)
"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from redis.asyncio import Redis

from app.config import Settings
from app.db.mongo import DOCUMENTS, Database
from app.deps import DbDep, JobPoolDep, RetrieverDep, SettingsDep
from app.ingestion.embedder import Embedder
from app.ingestion.parser import SUPPORTED_SUFFIXES
from app.ingestion.pipeline import ingest_document, register_document
from app.jobs import enqueue_ingestion
from app.schemas.documents import DocumentOut, SearchHit, SearchResponse

log = logging.getLogger(__name__)
router = APIRouter(tags=["documents"])


def _to_out(doc: dict[str, Any]) -> DocumentOut:
    return DocumentOut(id=str(doc["_id"]), **{k: v for k, v in doc.items() if k != "_id"})


async def _run_inline(
    db: Database, embedder: Embedder, settings: Settings, doc_id: str, redis: Redis
) -> None:
    try:
        await ingest_document(db, embedder, settings, doc_id, redis)
    except Exception:
        log.exception("background ingestion failed for %s", doc_id)


@router.post("/documents", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    db: DbDep,
    settings: SettingsDep,
    job_pool: JobPoolDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File(description="PDF, Markdown or text file")],
    title: Annotated[str | None, Form()] = None,
) -> DocumentOut:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type {suffix!r}; use one of {sorted(SUPPORTED_SUFFIXES)}",
        )
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File too large")

    upload_dir = settings.data_dir / "uploads"
    path = upload_dir / f"{uuid.uuid4().hex}{suffix}"

    def _save() -> None:
        upload_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    await asyncio.to_thread(_save)  # file I/O off the event loop

    doc_id = await register_document(
        db, path=path, title=title or Path(file.filename or path.name).stem, kind="upload"
    )
    if settings.ingestion_mode == "queue" and job_pool is not None:
        await enqueue_ingestion(job_pool, doc_id)
    else:
        background.add_task(
            _run_inline, db, request.app.state.embedder, settings, doc_id, request.app.state.redis
        )

    doc = await db[DOCUMENTS].find_one({"_id": doc_id})
    assert doc is not None
    return _to_out(doc)


@router.get("/documents", response_model=list[DocumentOut])
async def list_documents(db: DbDep) -> list[DocumentOut]:
    cursor = db[DOCUMENTS].find({}).sort("created_at", 1)
    return [_to_out(doc) async for doc in cursor]


@router.get("/documents/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: str, db: DbDep) -> DocumentOut:
    doc = await db[DOCUMENTS].find_one({"_id": doc_id})
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return _to_out(doc)


@router.get("/search", response_model=SearchResponse)
async def search(
    retriever: RetrieverDep,
    q: Annotated[str, Query(min_length=2, max_length=500)],
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> SearchResponse:
    hits = await retriever.search(q, k=k)
    return SearchResponse(
        query=q,
        hits=[
            SearchHit(
                chunk_id=h.chunk_id,
                source_id=h.source_id,
                title=h.title,
                page=h.page,
                section=h.section,
                score=round(h.score, 5),
                text=h.text[:500],
            )
            for h in hits
        ],
    )
