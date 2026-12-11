from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_settings

ClientFactory = Callable[[], AbstractAsyncContextManager[AsyncClient]]


@pytest.fixture
def make_client() -> ClientFactory:
    """Build a fresh app (reading current env vars) and an HTTP client wired to it.

    The app's lifespan runs inside the context, so Mongo/Redis clients exist.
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
