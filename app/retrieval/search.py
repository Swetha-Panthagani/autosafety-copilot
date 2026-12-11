"""Hybrid retrieval: vector search + keyword search, merged with Reciprocal Rank Fusion.

Why hybrid? Embeddings find paraphrases ("software over-the-air" ~ "OTA update"),
while keyword search nails exact identifiers ("R155", "7.2.2.2", "CSMS") that
embeddings often blur. RRF merges the two ranked lists without having to
calibrate their very different score scales.

On Atlas / Atlas Local the two searches use `$vectorSearch` and `$search`.
On plain MongoDB (e.g. CI) they fall back to in-process cosine similarity over
the stored vectors and the classic `$text` index.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from pymongo.errors import OperationFailure

from app.config import Settings
from app.db.mongo import CHUNKS, Database
from app.ingestion.embedder import Embedder

log = logging.getLogger(__name__)

RRF_K = 60  # standard constant from the RRF paper; dampens the weight of top ranks
_PROJECTION = {"embedding": 0}


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source_id: str
    title: str
    page: int
    page_end: int
    section: str | None
    text: str
    score: float

    @property
    def citation(self) -> str:
        """The label the answer uses to cite this chunk, e.g. [unece-r155, p. 12]."""
        return f"[{self.source_id}, p. {self.page}]"

    @classmethod
    def from_doc(cls, doc: dict[str, Any], score: float) -> "RetrievedChunk":
        return cls(
            chunk_id=str(doc["_id"]),
            doc_id=doc["doc_id"],
            source_id=doc["source_id"],
            title=doc["title"],
            page=doc["page"],
            page_end=doc.get("page_end", doc["page"]),
            section=doc.get("section"),
            text=doc["text"],
            score=score,
        )


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]], k: int = RRF_K
) -> list[tuple[dict[str, Any], float]]:
    """score(d) = sum over lists of 1 / (k + rank of d in that list)."""
    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = str(doc["_id"])
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs.setdefault(key, doc)
    order = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [(docs[key], scores[key]) for key in order]


class Retriever:
    def __init__(
        self, db: Database, embedder: Embedder, settings: Settings, atlas_search: bool
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.settings = settings
        self.atlas_search = atlas_search

    async def search(
        self, query: str, k: int | None = None, source_ids: list[str] | None = None
    ) -> list[RetrievedChunk]:
        k = k or self.settings.retrieval_top_k
        query_vector = await self.embedder.embed_query(query)
        # Both searches hit MongoDB independently, so run them concurrently.
        vector_hits, text_hits = await asyncio.gather(
            self._vector_search(query_vector, k * 2, source_ids),
            self._text_search(query, k * 2, source_ids),
        )
        fused = reciprocal_rank_fusion([vector_hits, text_hits])[:k]
        return [RetrievedChunk.from_doc(doc, score) for doc, score in fused]

    # ---- vector search -------------------------------------------------

    async def _vector_search(
        self, vector: list[float], limit: int, source_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        if self.atlas_search:
            try:
                hits = await self._atlas_vector(vector, limit, source_ids)
                if hits:
                    return hits
                # A freshly created index can take a few seconds to become queryable.
            except OperationFailure as exc:
                log.warning("$vectorSearch failed (%s); using fallback", exc)
        return await self._brute_force_vector(vector, limit, source_ids)

    async def _atlas_vector(
        self, vector: list[float], limit: int, source_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        stage: dict[str, Any] = {
            "index": self.settings.vector_index_name,
            "path": "embedding",
            "queryVector": vector,
            "numCandidates": max(limit * 20, 100),  # HNSW candidates; more = better recall
            "limit": limit,
        }
        if source_ids:
            stage["filter"] = {"source_id": {"$in": source_ids}}
        pipeline: list[dict[str, Any]] = [
            {"$vectorSearch": stage},
            {"$project": {**_PROJECTION, "score": {"$meta": "vectorSearchScore"}}},
        ]
        cursor = await self.db[CHUNKS].aggregate(pipeline)
        return [doc async for doc in cursor]

    async def _brute_force_vector(
        self, vector: list[float], limit: int, source_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        """Exact cosine similarity in NumPy. Fine for a few thousand chunks."""
        query_filter: dict[str, Any] = {"source_id": {"$in": source_ids}} if source_ids else {}
        rows = [row async for row in self.db[CHUNKS].find(query_filter, {"_id": 1, "embedding": 1})]
        if not rows:
            return []
        matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        sims = matrix @ np.asarray(vector, dtype=np.float32)  # vectors are L2-normalised
        top = np.argsort(-sims)[:limit]
        ids = [rows[i]["_id"] for i in top]
        by_id = {
            doc["_id"]: doc
            async for doc in self.db[CHUNKS].find({"_id": {"$in": ids}}, _PROJECTION)
        }
        return [by_id[i] for i in ids if i in by_id]

    # ---- keyword search ------------------------------------------------

    async def _text_search(
        self, query: str, limit: int, source_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        if self.atlas_search:
            try:
                hits = await self._atlas_text(query, limit, source_ids)
                if hits:
                    return hits
            except OperationFailure as exc:
                log.warning("$search failed (%s); using fallback", exc)
        query_filter: dict[str, Any] = {"$text": {"$search": query}}
        if source_ids:
            query_filter["source_id"] = {"$in": source_ids}
        cursor = (
            self.db[CHUNKS]
            .find(query_filter, {**_PROJECTION, "score": {"$meta": "textScore"}})
            .sort([("score", {"$meta": "textScore"})])
            .limit(limit)
        )
        return [doc async for doc in cursor]

    async def _atlas_text(
        self, query: str, limit: int, source_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        search: dict[str, Any] = {
            "index": self.settings.text_index_name,
            "compound": {
                "should": [
                    {"text": {"query": query, "path": "text"}},
                    {
                        "text": {
                            "query": query,
                            "path": ["section", "title"],
                            "score": {"boost": {"value": 2}},
                        }
                    },
                ],
                "minimumShouldMatch": 1,
            },
        }
        if source_ids:
            search["compound"]["filter"] = [{"in": {"path": "source_id", "value": source_ids}}]
        pipeline: list[dict[str, Any]] = [
            {"$search": search},
            {"$limit": limit},
            {"$project": {**_PROJECTION, "score": {"$meta": "searchScore"}}},
        ]
        cursor = await self.db[CHUNKS].aggregate(pipeline)
        return [doc async for doc in cursor]
