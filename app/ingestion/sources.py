"""Catalogue of freely published source documents.

Only public, free-to-read documents are listed here. The PDFs themselves are
NOT committed to the repo: `scripts/download_sources.py` fetches them from the
official URLs into `data/sources/`.

ISO 26262, ISO 21448 (SOTIF) and ISO/SAE 21434 are paid, copyrighted standards,
so their text is never ingested. The bot explains those concepts only from the
original notes in `docs/knowledge/` and says when a question needs the standard.
"""

from dataclasses import dataclass
from typing import Literal

SourceKind = Literal["regulation", "guidance", "notes"]


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    kind: SourceKind
    url: str
    filename: str


SOURCES: tuple[Source, ...] = (
    # UN Regulations as published in the EU Official Journal (EUR-Lex, free, official).
    Source(
        id="unece-r155",
        title="UN Regulation No. 155 – Cyber security and cyber security management system",
        publisher="UNECE (published in the EU Official Journal)",
        kind="regulation",
        url="https://eur-lex.europa.eu/eli/reg/2021/387/oj/eng/pdf",
        filename="unece-r155.pdf",
    ),
    Source(
        id="unece-r156",
        title="UN Regulation No. 156 – Software update and software update management system",
        publisher="UNECE (published in the EU Official Journal)",
        kind="regulation",
        url="https://eur-lex.europa.eu/eli/reg/2021/388/oj/eng/pdf",
        filename="unece-r156.pdf",
    ),
    Source(
        id="unece-r157",
        title="UN Regulation No. 157 – Automated Lane Keeping Systems (ALKS)",
        publisher="UNECE (published in the EU Official Journal)",
        kind="regulation",
        url="https://eur-lex.europa.eu/eli/reg/2021/389/oj/eng/pdf",
        filename="unece-r157.pdf",
    ),
    Source(
        id="nhtsa-cyber-2022",
        title="Cybersecurity Best Practices for the Safety of Modern Vehicles (2022)",
        publisher="NHTSA",
        kind="guidance",
        url=(
            "https://www.nhtsa.gov/sites/nhtsa.gov/files/2022-09/"
            "cybersecurity-best-practices-safety-modern-vehicles-2022-pre-final-tag_0.pdf"
        ),
        filename="nhtsa-cyber-2022.pdf",
    ),
    Source(
        id="fmvss-127-aeb",
        title="FMVSS No. 127 – Automatic Emergency Braking Systems (Final Rule, 2024)",
        publisher="NHTSA / Federal Register",
        kind="regulation",
        url="https://www.govinfo.gov/content/pkg/FR-2024-05-09/pdf/2024-09054.pdf",
        filename="fmvss-127-aeb.pdf",
    ),
)

SOURCES_BY_ID: dict[str, Source] = {s.id: s for s in SOURCES}
