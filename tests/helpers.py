"""Shared test helpers."""

import asyncio
import json
from pathlib import Path
from typing import Any

from httpx import AsyncClient

from tests.conftest import make_pdf

REG_PAGES = [
    "Cyber security management system. The vehicle manufacturer shall demonstrate "
    "that its cyber security management system covers the development phase, the "
    "production phase and the post-production phase of the vehicle type.",
    "Software update management. Software updates delivered over the air shall be "
    "protected against manipulation and the vehicle shall remain safe during the update.",
    "Automated lane keeping. The system shall keep the vehicle within its lane and "
    "issue a transition demand to hand control back to the driver.",
]


async def upload_and_wait(client: AsyncClient, tmp_path: Path, pages: list[str] = REG_PAGES) -> str:
    pdf = make_pdf(tmp_path / "regs.pdf", pages)
    resp = await client.post(
        "/documents",
        files={"file": ("regs.pdf", pdf.read_bytes(), "application/pdf")},
        data={"title": "Test regulations"},
    )
    assert resp.status_code == 202, resp.text
    doc_id: str = resp.json()["id"]
    for _ in range(50):
        status = (await client.get(f"/documents/{doc_id}")).json()["status"]
        if status in {"ready", "failed"}:
            break
        await asyncio.sleep(0.1)
    assert status == "ready"
    return doc_id


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Turn a raw text/event-stream body into (event, data) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        name, data = "message", ""
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((name, json.loads(data)))
    return events
