"""Register and ingest every downloaded source plus the notes in docs/knowledge/.

Usage:
  uv run python -m scripts.ingest_sources            # enqueue jobs for the arq worker
  uv run python -m scripts.ingest_sources --inline   # ingest right here, no worker needed
"""

import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.db.mongo import create_mongo_client, ensure_indexes, ensure_search_indexes, get_database
from app.db.redis import create_redis_client
from app.ingestion.embedder import create_embedder
from app.ingestion.pipeline import ingest_document, register_document
from app.ingestion.sources import SOURCES
from app.jobs import create_job_pool, enqueue_ingestion

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "docs" / "knowledge"


def _title_from_markdown(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("_", " ").title()


async def main(inline: bool) -> None:
    settings = get_settings()
    mongo = create_mongo_client(settings.mongo_uri)
    db = get_database(mongo, settings.mongo_db)
    await ensure_indexes(db)
    await ensure_search_indexes(db, settings)

    doc_ids: list[str] = []
    for source in SOURCES:
        path = settings.data_dir / "sources" / source.filename
        if not path.exists():
            print(f"missing   {source.id}: run scripts.download_sources first")
            continue
        doc_ids.append(
            await register_document(
                db,
                path=path,
                title=source.title,
                source_id=source.id,
                kind=source.kind,
                url=source.url,
            )
        )
    for note in sorted(KNOWLEDGE_DIR.glob("*.md")):
        doc_ids.append(
            await register_document(
                db,
                path=note,
                title=_title_from_markdown(note),
                source_id=f"notes-{note.stem.replace('_', '-')}",
                kind="notes",
            )
        )

    if inline:
        embedder = create_embedder(settings)
        redis = create_redis_client(settings.redis_url)
        for doc_id in doc_ids:
            n = await ingest_document(db, embedder, settings, doc_id, redis)
            print(f"ingested  {doc_id} ({n} chunks)")
        await redis.aclose()
    else:
        pool = await create_job_pool(settings)
        for doc_id in doc_ids:
            await enqueue_ingestion(pool, doc_id)
            print(f"queued    {doc_id}")
        await pool.aclose()
    await mongo.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inline", action="store_true", help="ingest without the worker")
    asyncio.run(main(parser.parse_args().inline))
