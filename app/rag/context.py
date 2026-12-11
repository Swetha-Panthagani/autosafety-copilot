"""Format retrieved chunks for the prompt and map citations in the answer back to them."""

import re

from app.ingestion.sources import SOURCES_BY_ID
from app.retrieval.search import RetrievedChunk
from app.schemas.chat import Citation

CITATION = re.compile(r"\[([a-z0-9][a-z0-9\-]*), p\. (\d+)\]")


def format_context(chunks: list[RetrievedChunk]) -> str:
    """One block per chunk: the citation label line, a title line, then the text."""
    blocks = []
    for chunk in chunks:
        heading = chunk.title + (f" | {chunk.section}" if chunk.section else "")
        blocks.append(f"{chunk.citation}\n{heading}\n{chunk.text}")
    return "\n\n".join(blocks)


def extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Return the sources the answer actually cites, in order of first use.

    A label that matches no retrieved chunk is dropped (the citation checker
    in M5 treats that as a failure)."""
    by_label: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in chunks:
        by_label.setdefault((chunk.source_id, chunk.page), chunk)
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for source_id, page in CITATION.findall(answer):
        key = (source_id, int(page))
        if key in seen or key not in by_label:
            continue
        seen.add(key)
        chunk = by_label[key]
        source = SOURCES_BY_ID.get(source_id)
        citations.append(
            Citation(
                label=chunk.citation,
                source_id=source_id,
                title=chunk.title,
                page=chunk.page,
                section=chunk.section,
                chunk_id=chunk.chunk_id,
                url=source.url if source else None,
            )
        )
    return citations


def unknown_citations(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Labels in the answer that point at no retrieved chunk (hallucinated citations)."""
    known = {(c.source_id, c.page) for c in chunks}
    return [f"[{s}, p. {p}]" for s, p in CITATION.findall(answer) if (s, int(p)) not in known]
