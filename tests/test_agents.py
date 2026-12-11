import json
from pathlib import Path

from httpx import AsyncClient

from app.agents.graph import build_graph
from app.agents.parsing import parse_json_object
from app.agents.prompts import OFF_TOPIC_ANSWER, UNVERIFIED_NOTE
from app.agents.retriever import named_sources
from app.llm.base import ChatMessage
from app.llm.fake import FakeLLM, default_responder
from app.rag.prompts import ANSWER_SYSTEM
from tests.helpers import parse_sse, upload_and_wait


def _install(client: AsyncClient, llm: FakeLLM) -> None:
    """Swap the LLM used by the agent graph."""
    engine = client._transport.app.state.chat_engine  # type: ignore[attr-defined]
    engine.llm = llm
    engine.graph = build_graph(llm, engine.retriever, engine.cache)


async def _ask(client: AsyncClient, question: str, session_id: str | None = None) -> dict:  # type: ignore[type-arg]
    body: dict[str, object] = {"question": question, "stream": False}
    if session_id:
        body["session_id"] = session_id
    resp = await client.post("/chat", json=body)
    assert resp.status_code == 200, resp.text
    data: dict = resp.json()  # type: ignore[type-arg]
    return data


def test_parse_json_object() -> None:
    assert parse_json_object('Sure! ```json\n{"route": "sotif"}\n```') == {"route": "sotif"}
    assert parse_json_object("no json here") is None
    assert parse_json_object("{broken") is None


def test_named_sources() -> None:
    assert named_sources("What does UN R 155 require?") == ["unece-r155"]
    assert named_sources("Compare R156 and Regulation No. 157") == ["unece-r156", "unece-r157"]
    assert named_sources("FMVSS No. 127 test speeds") == ["fmvss-127-aeb"]
    assert named_sources("What is an ASIL?") == []


async def test_off_topic_is_refused(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    data = await _ask(client, "Give me a pasta recipe")
    assert data["answer"] == OFF_TOPIC_ANSWER
    assert data["citations"] == [] and data["route"] == "off_topic"


async def test_sse_shows_agent_steps(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    resp = await client.post("/chat", json={"question": "What must the CSMS cover?"})
    steps = [data["step"] for name, data in parse_sse(resp.text) if name == "status"]
    assert steps == [
        "routed",
        "cache_miss",
        "retrieved",
        "answered",
        "citations_verified",
        "finalize",
    ]


async def test_follow_up_is_rewritten(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)

    def responder(system: str, messages: list[ChatMessage]) -> str:
        if system.startswith("TASK: ROUTE") and "Conversation so far" in messages[-1]["content"]:
            standalone = "How must over the air software updates be protected?"
            return json.dumps({"route": "cybersecurity", "standalone_question": standalone})
        return default_responder(system, messages)

    llm = FakeLLM(responder)
    _install(client, llm)
    first = await _ask(client, "What must the CSMS cover?")
    second = await _ask(client, "and for updates?", first["session_id"])
    assert second["route"] == "cybersecurity"
    turns = (await client.get(f"/conversations/{first['session_id']}")).json()
    assert len(turns) == 2
    # The answerer got the rewritten question, not "and for updates?".
    answer_prompts = [m[-1]["content"] for s, m in llm.calls if s == ANSWER_SYSTEM]
    assert answer_prompts[-1].endswith("How must over the air software updates be protected?")


async def test_bad_citation_triggers_one_retry(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)
    answers = iter(["The CSMS covers everything [made-up-source, p. 9]."])

    def responder(system: str, messages: list[ChatMessage]) -> str:
        if system == ANSWER_SYSTEM:
            return next(answers, None) or default_responder(system, messages)
        return default_responder(system, messages)

    llm = FakeLLM(responder)
    _install(client, llm)
    resp = await client.post("/chat", json={"question": "What must the CSMS cover?"})
    events = parse_sse(resp.text)
    steps = [data["step"] for name, data in events if name == "status"]
    assert "citations_rejected" in steps and steps.count("answered") == 2
    done = next(data for name, data in events if name == "done")
    citations = next(data for name, data in events if name == "citations")["citations"]
    assert citations and citations[0]["source_id"].startswith("upload-")
    assert done["route"] == "regulation_lookup"
    # The retry prompt told the model what was wrong.
    retry_msgs = [m for s, m in llm.calls if s == ANSWER_SYSTEM][-1]
    assert "made-up-source" in retry_msgs[-1]["content"]


async def test_unverifiable_answer_is_flagged_and_not_cached(
    client: AsyncClient, tmp_path: Path
) -> None:
    await upload_and_wait(client, tmp_path)

    def responder(system: str, messages: list[ChatMessage]) -> str:
        if system.startswith("TASK: VERIFY"):
            return json.dumps({"supported": False, "unsupported_claims": ["everything"]})
        return default_responder(system, messages)

    _install(client, FakeLLM(responder))
    first = await _ask(client, "What must the CSMS cover?")
    assert first["answer"].endswith(UNVERIFIED_NOTE)
    second = await _ask(client, "What must the CSMS cover?")
    assert second["cached"] is False


async def test_router_garbage_falls_back(client: AsyncClient, tmp_path: Path) -> None:
    await upload_and_wait(client, tmp_path)

    def responder(system: str, messages: list[ChatMessage]) -> str:
        if system.startswith("TASK: ROUTE"):
            return "I think this is about cars!"
        return default_responder(system, messages)

    _install(client, FakeLLM(responder))
    data = await _ask(client, "What must the CSMS cover?")
    assert data["route"] == "regulation_lookup" and data["citations"]


async def test_simple_mode_still_works(monkeypatch, make_client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHAT_MODE", "simple")
    async with make_client() as client:
        await upload_and_wait(client, tmp_path)
        data = await _ask(client, "What must the CSMS cover?")
        assert data["citations"] and data["route"] is None
