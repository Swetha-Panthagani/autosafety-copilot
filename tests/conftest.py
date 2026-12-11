import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from pymongo import AsyncMongoClient

from app.config import Settings, get_settings
from app.db.mongo import Database, MongoDoc

ClientFactory = Callable[[], AbstractAsyncContextManager[AsyncClient]]

BASE_MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
BASE_REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0").rsplit("/", 1)[0]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Every test gets its own Mongo database, Redis DB 15, a temp data dir,
    the deterministic hash embedder and in-process ingestion."""
    db_name = f"autosafety_test_{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("MONGO_URI", BASE_MONGO_URI)
    monkeypatch.setenv("MONGO_DB", db_name)
    monkeypatch.setenv("REDIS_URL", f"{BASE_REDIS_URL}/15")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setenv("INGESTION_MODE", "background")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()
    return db_name


@pytest.fixture(autouse=True)
async def clean_redis(isolated_env: str) -> AsyncIterator[None]:
    """Tests share Redis DB 15; start every test from an empty database."""
    from redis.asyncio import Redis

    redis = Redis.from_url(f"{BASE_REDIS_URL}/15")
    await redis.flushdb()
    yield
    await redis.aclose()


@pytest.fixture
def settings(isolated_env: str) -> Settings:
    return get_settings()


@pytest.fixture
async def db(isolated_env: str) -> AsyncIterator[Database]:
    client: AsyncMongoClient[MongoDoc] = AsyncMongoClient(BASE_MONGO_URI)
    yield client[isolated_env]
    await client.drop_database(isolated_env)
    await client.close()


@pytest.fixture
def make_client(db: Database) -> ClientFactory:
    """Build a fresh app (reading current env vars) and an HTTP client wired to it.

    The app's lifespan runs inside the context, so all clients exist.
    """

    @asynccontextmanager
    async def _factory() -> AsyncIterator[AsyncClient]:
        get_settings.cache_clear()
        from app.main import create_app

        app = create_app()
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as http:
                yield http
        get_settings.cache_clear()

    return _factory


@pytest.fixture
async def client(make_client: ClientFactory) -> AsyncIterator[AsyncClient]:
    async with make_client() as http:
        yield http


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a small text PDF, one string per page."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, text)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path
