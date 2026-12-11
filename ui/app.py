"""Streamlit chat UI for AutoSafety Copilot.

Run:  streamlit run ui/app.py   (set API_URL if the API is not on localhost:8000)

It talks to the FastAPI backend only over HTTP, like any other client:
POST /chat (SSE), POST /feedback, POST /documents, GET /documents.
"""

import os
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st
from sse import parse_sse_lines

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
STEP_LABELS = {
    "cache_hit": "Answer found in cache",
    "routed": "Question classified",
    "cache_miss": "Not cached yet",
    "retrieved": "Sources retrieved",
    "answered": "Answer drafted",
    "citations_verified": "Citations verified",
    "citations_rejected": "Citation problem found, rewriting",
    "retrieving": "Searching sources",
    "answering": "Writing answer",
}

st.set_page_config(page_title="AutoSafety Copilot", page_icon="🚗", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.messages = []  # [{"role", "content", "citations", "turn_id", "meta"}]


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            where = f"p. {c['page']}" + (f" · {c['section']}" if c.get("section") else "")
            title = f"[{c['title']}]({c['url']})" if c.get("url") else c["title"]
            st.markdown(f"**{c['label']}** {title}  \n{where}")


def send_feedback(turn_id: str, rating: str) -> None:
    try:
        httpx.post(f"{API_URL}/feedback", json={"turn_id": turn_id, "rating": rating}, timeout=10)
        st.toast("Thanks for the feedback")
    except httpx.HTTPError:
        st.toast("Could not send feedback")


def render_feedback(turn_id: str | None) -> None:
    if not turn_id:
        return
    up, down, _ = st.columns([1, 1, 12])
    up.button("👍", key=f"up-{turn_id}", on_click=send_feedback, args=(turn_id, "up"))
    down.button("👎", key=f"down-{turn_id}", on_click=send_feedback, args=(turn_id, "down"))


# ---- sidebar: documents and session -------------------------------------------------
with st.sidebar:
    st.title("AutoSafety Copilot")
    st.caption("Cited answers from public automotive safety and cybersecurity regulations.")
    if st.button("New conversation"):
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.rerun()

    st.subheader("Documents")
    uploaded = st.file_uploader("Add a PDF, Markdown or text file", type=["pdf", "md", "txt"])
    if uploaded is not None and st.button("Upload and index"):
        resp = httpx.post(
            f"{API_URL}/documents",
            files={"file": (uploaded.name, uploaded.getvalue())},
            timeout=120,
        )
        if resp.status_code == 202:
            st.success("Queued for indexing")
        else:
            st.error(resp.text)
    try:
        docs = httpx.get(f"{API_URL}/documents", timeout=10).json()
        for d in docs:
            icon = {"ready": "✅", "failed": "❌"}.get(d["status"], "⏳")
            st.markdown(
                f"{icon} {d['title']}  \n`{d['source_id']}` · {d.get('n_chunks') or 0} chunks"
            )
    except httpx.HTTPError:
        st.warning(f"API not reachable at {API_URL}")

# ---- conversation ----------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(msg.get("citations", []))
            if msg.get("meta"):
                st.caption(msg["meta"])
            render_feedback(msg.get("turn_id"))

question = st.chat_input("Ask about UN R155/R156/R157, FMVSS 127, NHTSA guidance, ASIL, SOTIF...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        state: dict[str, Any] = {"citations": [], "turn_id": None, "done": None, "error": None}
        status = st.status("Working...", expanded=False)

        def tokens() -> Iterator[str]:
            body = {"question": question, "session_id": st.session_state.session_id}
            with httpx.stream("POST", f"{API_URL}/chat", json=body, timeout=300) as resp:
                if resp.status_code != 200:
                    resp.read()
                    state["error"] = f"{resp.status_code}: {resp.text}"
                    return
                for event, data in parse_sse_lines(resp.iter_lines()):
                    if event == "meta":
                        state["turn_id"] = data["turn_id"]
                    elif event == "status":
                        label = STEP_LABELS.get(data["step"], data["step"])
                        status.write(label + (f" ({data['detail']})" if data.get("detail") else ""))
                    elif event == "token":
                        yield data["text"]
                    elif event == "citations":
                        state["citations"] = data["citations"]
                    elif event == "done":
                        state["done"] = data
                    elif event == "error":
                        state["error"] = data["message"]

        try:
            answer = st.write_stream(tokens())
        except httpx.HTTPError as exc:
            answer, state["error"] = "", str(exc)
        status.update(label="Done" if not state["error"] else "Failed", state="complete")

        if state["error"]:
            st.error(state["error"])
        render_citations(state["citations"])
        meta = ""
        if state["done"]:
            d = state["done"]
            meta = f"{d['latency_ms']:.0f} ms" + (" · cached" if d["cached"] else "")
            meta += f" · route: {d['route']}" if d.get("route") else ""
            st.caption(meta)
        render_feedback(state["turn_id"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer if isinstance(answer, str) else "",
            "citations": state["citations"],
            "turn_id": state["turn_id"],
            "meta": meta,
        }
    )
