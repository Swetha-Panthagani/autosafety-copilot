import asyncio
from pathlib import Path

from httpx import AsyncClient

from app.config import Settings
from app.db.mongo import CHUNKS, DOCUMENTS, Database
from app.ingestion.embedder import HashEmbedder
from app.ingestion.parser import parse_file
from app.ingestion.pipeline import ingest_document, register_document
from app.retrieval.search import Retriever, reciprocal_rank_fusion
from tests.conftest import make_pdf

PAGES = [
    "Cyber security management system. The manufacturer shall demonstrate that its "
    "CSMS covers the development, production and post-production phases.",
    "Software update management. Updates delivered over the air shall be protected "
    "against manipulation and the vehicle shall remain safe during the update.",
    "Automated lane keeping. The system shall keep the vehicle within its lane and "
    "hand control back to the driver with a transition demand.",
]


def test_parse_pdf_pages(tmp_path: Path) -> None:
    pages = parse_file(make_pdf(tmp_path / "doc.pdf", PAGES))
    assert [p.number for p in pages] == [1, 2, 3]
    assert "transition demand" in pages[2].text


def test_hash_embedder_prefers_similar_text() -> None:
    emb = HashEmbedder(64)
    q = emb._embed("over the air software update")
    near = emb._embed("software update delivered over the air")
    far = emb._embed("lane keeping transition demand")
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_rrf_rewards_agreement() -> None:
    a = [{"_id": "x"}, {"_id": "y"}, {"_id": "z"}]
    b = [{"_id": "y"}, {"_id": "w"}]
    fused = [doc["_id"] for doc, _ in reciprocal_rank_fusion([a, b])]
    assert fused[0] == "y"  # ranked high in both lists


async def test_pipeline_and_retrieval(tmp_path: Path, db: Database, settings: Settings) -> None:
    path = make_pdf(tmp_path / "regs.pdf", PAGES)
    doc_id = await register_document(db, path=path, title="Test regs", source_id="test-regs")
    embedder = HashEmbedder(settings.embedding_dim)
    small = settings.model_copy(update={"chunk_size_words": 20, "chunk_overlap_words": 5})

    n = await ingest_document(db, embedder, small, doc_id)
    assert n == await db[CHUNKS].count_documents({"doc_id": doc_id}) > 0
    doc = await db[DOCUMENTS].find_one({"_id": doc_id})
    assert doc is not None and doc["status"] == "ready" and doc["n_pages"] == 3

    # Re-ingesting replaces chunks instead of duplicating them.
    assert await ingest_document(db, embedder, small, doc_id) == n
    assert await db[CHUNKS].count_documents({"doc_id": doc_id}) == n

    from app.db.mongo import ensure_indexes

    await ensure_indexes(db)
    retriever = Retriever(db, embedder, small, atlas_search=False)
    hits = await retriever.search("over the air software update manipulation", k=2)
    top = hits[0]
    assert "manipulation" in top.text
    assert top.citation == f"[test-regs, p. {top.page}]"


async def test_failed_ingestion_is_recorded(
    tmp_path: Path, db: Database, settings: Settings
) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   ")
    doc_id = await register_document(db, path=empty, title="Empty")
    try:
        await ingest_document(db, HashEmbedder(8), settings, doc_id)
    except ValueError:
        pass
    doc = await db[DOCUMENTS].find_one({"_id": doc_id})
    assert doc is not None and doc["status"] == "failed" and "no text" in doc["error"]


async def test_upload_api_flow(client: AsyncClient, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "upload.pdf", PAGES)
    resp = await client.post(
        "/documents",
        files={"file": ("regs.pdf", pdf.read_bytes(), "application/pdf")},
        data={"title": "Uploaded regs"},
    )
    assert resp.status_code == 202, resp.text
    doc_id = resp.json()["id"]

    for _ in range(50):
        status = (await client.get(f"/documents/{doc_id}")).json()["status"]
        if status in {"ready", "failed"}:
            break
        await asyncio.sleep(0.1)
    assert status == "ready"

    listed = (await client.get("/documents")).json()
    assert [d["id"] for d in listed] == [doc_id]

    hits = (await client.get("/search", params={"q": "transition demand lane"})).json()["hits"]
    assert hits and "transition demand" in hits[0]["text"]


async def test_upload_rejects_unsupported_type(client: AsyncClient) -> None:
    resp = await client.post(
        "/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}
    )
    assert resp.status_code == 415


async def test_unknown_document_404(client: AsyncClient) -> None:
    assert (await client.get("/documents/nope")).status_code == 404
