from datetime import datetime
from typing import Literal

from pydantic import BaseModel

DocumentStatus = Literal["queued", "processing", "ready", "failed"]


class DocumentOut(BaseModel):
    id: str
    source_id: str
    title: str
    kind: str
    status: DocumentStatus
    n_pages: int | None = None
    n_chunks: int | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class SearchHit(BaseModel):
    chunk_id: str
    source_id: str
    title: str
    page: int
    section: str | None
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
