import pytest

from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import Page, clean_text


def _pages(n_pages: int, words_per_page: int) -> list[Page]:
    return [
        Page(number=p, text=" ".join(f"p{p}w{i}" for i in range(words_per_page)))
        for p in range(1, n_pages + 1)
    ]


def test_chunks_overlap_and_cover_everything() -> None:
    chunks = chunk_pages(_pages(3, 100), size=120, overlap=20)
    assert [c.n_words for c in chunks] == [120, 120, 100]
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]  # 20-word overlap
    all_words = {w for c in chunks for w in c.text.split()}
    assert len(all_words) == 300


def test_chunk_remembers_pages() -> None:
    chunks = chunk_pages(_pages(3, 100), size=120, overlap=20)
    assert (chunks[0].page, chunks[0].page_end) == (1, 2)
    assert chunks[1].page == 2


def test_section_heading_detected() -> None:
    pages = [Page(1, "Intro text here.\n7.2.2.2. The vehicle manufacturer shall\nmore words")]
    pages.append(Page(2, "Annex 5 List of threats\nthreat words"))
    chunks = chunk_pages(pages, size=4, overlap=0)
    sections = [c.section for c in chunks]
    assert sections[0] is None
    assert "7.2.2.2. The vehicle manufacturer shall" in sections
    assert sections[-1] == "Annex 5 List of threats"


def test_invalid_sizes_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_pages([], size=10, overlap=10)


def test_clean_text_rejoins_hyphenation() -> None:
    assert clean_text("cyber-\nsecurity   management\n\n") == "cybersecurity management"
