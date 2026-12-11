import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))

from sse import parse_sse_lines  # noqa: E402


def test_parse_sse_lines() -> None:
    lines = [
        "event: meta",
        'data: {"turn_id": "t1"}',
        "",
        "event: token",
        'data: {"text": "Hello"}',
        "\r",
        'data: {"text": "no event name"}',
    ]
    assert list(parse_sse_lines(lines)) == [
        ("meta", {"turn_id": "t1"}),
        ("token", {"text": "Hello"}),
        ("message", {"text": "no event name"}),
    ]
