from pathlib import Path

from httpx import AsyncClient

from app.llm.fake import FakeLLM, default_responder
from app.rag.context import extract_citations, format_context, unknown_citations
from app.retrieval.search import RetrievedChunk
from tests.helpers import parse_sse, upload_and_wait


def _chunk(source: str, page: int, text: str = "some text") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{source}:{page}",
        doc_id="d",
        source_id=source,
        title=f"Title {source}",
        page=page,
        page_end=page,
        section=None,
        text=text,
        score=1.0,
    )


def test_citation_mapping() -> None:
    chunks = [_chunk("unece-r155", 4), _chunk("unece-r156", 2)]
    answer = "A CSMS is required [unece-r155, p. 4]. Again [unece-r155, p. 4]. Bad [x-y, p. 9]."
    cites = extract_citations(answer, chunks)
    assert [c.label for c in cites] == ["[unece-r155, p. 4]"]
    assert cites[0].url and "eur-lex" in cites[0].url
    assert unknown_citations(answer, chunks) == ["[x-y, p. 9]"]


def test_fake_llm_cites_first_source() -> None:
    context = format_context([_chunk("unece-r155", 4, "The manufacturer shall run a CSMS.")])
    reply = default_responder("", [{"role": "user", "content": f"Sources:\n\n{context}\n\nQ"}])
    assert reply.endswith("[unece-r155, p. 4].")
    assert "manufacturer shall run a CSMS" in reply


async def test_chat_json(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    resp = await client.post(
        "/chat",
        json={"question": "What must a cyber security management system cover?", "stream": False},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["citations"], body
    assert body["citations"][0]["label"] in body["answer"]
    assert body["usage"]["output_tokens"] > 0

    turns = (await client.get(f"/conversations/{body['session_id']}")).json()
    assert turns[0]["turn_id"] == body["turn_id"]
    assert turns[0]["answer"] == body["answer"]


async def test_chat_sse_stream(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    resp = await client.post(
        "/chat", json={"question": "over the air software update", "session_id": "s-1"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "meta" and names[-1] == "done"
    assert "token" in names and "citations" in names
    answer = "".join(data["text"] for name, data in events if name == "token")
    assert answer.startswith("According to the sources")
    assert events[0][1]["session_id"] == "s-1"


async def test_chat_without_documents_says_so(client: AsyncClient) -> None:
    body = (await client.post("/chat", json={"question": "What is R155?", "stream": False})).json()
    assert "could not find" in body["answer"]
    assert body["citations"] == []


async def test_feedback(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    body = (await client.post("/chat", json={"question": "lane keeping", "stream": False})).json()
    resp = await client.post("/feedback", json={"turn_id": body["turn_id"], "rating": "up"})
    assert resp.status_code == 201
    turns = (await client.get(f"/conversations/{body['session_id']}")).json()
    assert turns[0]["feedback"] == "up"
    missing = await client.post("/feedback", json={"turn_id": "nope", "rating": "down"})
    assert missing.status_code == 404


async def test_llm_error_reported(client: AsyncClient, tmp_path: Path) -> None:
    from app.llm.base import LLMError

    await upload_and_wait(client, tmp_path)

    def boom(system: str, messages: object) -> str:
        raise LLMError("provider down")

    from app.agents.graph import build_graph

    engine = client._transport.app.state.chat_engine  # type: ignore[attr-defined]
    engine.llm = FakeLLM(boom)
    engine.graph = build_graph(engine.llm, engine.retriever, engine.cache)
    resp = await client.post("/chat", json={"question": "lane keeping", "stream": False})
    assert resp.status_code == 502
