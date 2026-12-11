import pytest
from httpx import AsyncClient

from tests.conftest import ClientFactory


async def test_health_ok(client: AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "mongo": "ok", "redis": "ok"}


async def test_health_reports_redis_down(
    monkeypatch: pytest.MonkeyPatch, make_client: ClientFactory
) -> None:
    # Point Redis at a port nothing listens on.
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6390/0")
    monkeypatch.setenv("HEALTH_TIMEOUT_SECONDS", "0.5")
    async with make_client() as http:
        resp = await http.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "degraded", "mongo": "ok", "redis": "down"}
