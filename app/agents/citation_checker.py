"""Citation checker agent: verifies that every citation points at text that supports the claim.

Two layers:
1. Deterministic checks (free, instant): every label must match a retrieved chunk,
   and a substantive answer must cite at least one source.
2. An LLM judge reads the cited sources and the answer and lists unsupported claims.

If either layer finds problems, the graph sends the answer back to the answerer
once with the list of problems.
"""

import logging
from typing import Any

from app.agents.parsing import parse_json_object
from app.agents.prompts import CHECKER_SYSTEM, checker_user_message
from app.agents.router import Node
from app.agents.state import AgentState
from app.llm.base import LLMError, LLMProvider
from app.rag.context import CITATION, format_context, unknown_citations
from app.rag.prompts import NO_SOURCES_ANSWER

log = logging.getLogger(__name__)


def make_citation_checker(llm: LLMProvider) -> Node:
    async def check(state: AgentState) -> dict[str, Any]:
        answer = state.get("answer", "")
        chunks = state.get("chunks", [])
        if not chunks or answer == NO_SOURCES_ANSWER:
            return {"verified": True, "problems": []}

        problems = [
            f"citation {label} does not match any source"
            for label in unknown_citations(answer, chunks)
        ]
        if not CITATION.search(answer) and "could not find" not in answer.lower():
            problems.append("the answer cites no sources")
        if problems:
            return {"verified": False, "problems": problems}

        # Only show the judge the chunks the answer actually cites.
        cited = {(s, int(p)) for s, p in CITATION.findall(answer)}
        cited_chunks = [c for c in chunks if (c.source_id, c.page) in cited] or chunks
        prompt = checker_user_message(format_context(cited_chunks), answer)
        try:
            resp = await llm.complete(CHECKER_SYSTEM, [{"role": "user", "content": prompt}], 1000)
        except LLMError as exc:
            log.warning("citation checker unavailable: %s", exc)
            return {"verified": False, "problems": []}  # unknown, but don't loop on it

        verdict = parse_json_object(resp.text) or {}
        claims = [str(c) for c in verdict.get("unsupported_claims", []) if c]
        supported = verdict.get("supported") is True and not claims
        return {
            "verified": supported,
            "problems": [f"not supported by the cited source: {c}" for c in claims],
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }

    return check
