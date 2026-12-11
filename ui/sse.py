"""Minimal Server-Sent Events client for the UI (kept separate so it can be unit-tested)."""

import json
from collections.abc import Iterable, Iterator
from typing import Any


def parse_sse_lines(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (event, data) pairs from the lines of a text/event-stream response."""
    event, data = "message", ""
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:  # a blank line ends one event
            if data:
                yield event, json.loads(data)
            event, data = "message", ""
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data += line[5:].strip()
    if data:
        yield event, json.loads(data)
