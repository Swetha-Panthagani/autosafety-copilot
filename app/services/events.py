"""Events produced while answering a question.

The same event stream feeds both response styles: Server-Sent Events for a
live UI, and a single JSON body (the events collected) for scripts and evals.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

from app.schemas.chat import Citation


@dataclass
class MetaEvent:
    turn_id: str
    session_id: str
    event: str = field(default="meta", init=False)


@dataclass
class StatusEvent:
    """Progress of the pipeline (e.g. 'retrieving', 'checking citations')."""

    step: str
    detail: str | None = None
    event: str = field(default="status", init=False)


@dataclass
class TokenEvent:
    text: str
    event: str = field(default="token", init=False)


@dataclass
class CitationsEvent:
    citations: list[Citation]
    event: str = field(default="citations", init=False)


@dataclass
class DoneEvent:
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cached: bool
    route: str | None = None
    event: str = field(default="done", init=False)


@dataclass
class ErrorEvent:
    message: str
    event: str = field(default="error", init=False)


ChatEvent = MetaEvent | StatusEvent | TokenEvent | CitationsEvent | DoneEvent | ErrorEvent


def event_payload(ev: ChatEvent) -> dict[str, Any]:
    data = asdict(ev)
    data.pop("event")
    if isinstance(ev, CitationsEvent):
        data["citations"] = [c.model_dump() for c in ev.citations]
    return data
