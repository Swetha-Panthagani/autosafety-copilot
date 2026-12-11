"""Split parsed pages into overlapping chunks that remember where they came from.

Each chunk keeps the page it starts on (and ends on) and the nearest section
heading, so answers can cite `[source, page]` and a reader can find the text.

Chunk size is measured in words rather than model tokens. That keeps the
chunker dependency-free and deterministic; ~600 words is about 800 tokens.
"""

import re
from dataclasses import dataclass

from app.ingestion.parser import Page

# Lines that look like headings in regulations: "5.1.1. Title", "Annex 3", "Part A",
# "Article 12", or a markdown heading.
_HEADING = re.compile(
    r"^(?:#{1,6}\s+.+|(?:\d+\.){1,5}\d*\s+[A-Z].{2,120}|Annex\s+\d+.*|Part\s+[A-Z0-9]+.*|"
    r"Article\s+\d+.*)$"
)


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page: int
    page_end: int
    section: str | None
    n_words: int


@dataclass(frozen=True)
class _Word:
    text: str
    page: int
    section: str | None


def _words_with_positions(pages: list[Page]) -> list[_Word]:
    words: list[_Word] = []
    section: str | None = None
    for page in pages:
        for line in page.text.split("\n"):
            stripped = line.strip()
            if _HEADING.match(stripped):
                section = stripped.lstrip("# ").strip()[:120]
            for token in stripped.split():
                words.append(_Word(token, page.number, section))
    return words


def chunk_pages(pages: list[Page], size: int = 600, overlap: int = 80) -> list[Chunk]:
    """Sliding window over all words: each chunk has `size` words and shares
    `overlap` words with the previous one, so a sentence cut at a boundary
    still appears whole in one of the two chunks."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = _words_with_positions(pages)
    chunks: list[Chunk] = []
    step = size - overlap
    start = 0
    while start < len(words):
        window = words[start : start + size]
        chunks.append(
            Chunk(
                index=len(chunks),
                text=" ".join(w.text for w in window),
                page=window[0].page,
                page_end=window[-1].page,
                # The heading in force where the chunk starts.
                section=window[0].section,
                n_words=len(window),
            )
        )
        if start + size >= len(words):
            break
        start += step
    return chunks
