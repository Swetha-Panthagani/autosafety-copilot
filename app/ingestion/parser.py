"""Turn source files into a list of pages of plain text.

PDF parsing is CPU-bound, so callers run it in a worker thread
(`asyncio.to_thread`) to keep the event loop free.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as a human would cite it
    text: str


_WS = re.compile(r"[ \t]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Normalise whitespace and re-join words hyphenated across line breaks."""
    text = text.replace("\r", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _WS.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def parse_pdf(path: Path) -> list[Page]:
    reader = PdfReader(path)
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(Page(number=i, text=text))
    return pages


def parse_text(path: Path) -> list[Page]:
    """Markdown / text files have no pages; treat the whole file as page 1."""
    text = clean_text(path.read_text(encoding="utf-8"))
    return [Page(number=1, text=text)] if text else []


def parse_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".md", ".txt"}:
        return parse_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")
