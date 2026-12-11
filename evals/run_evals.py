"""Run the golden set against a running AutoSafety Copilot API and score the answers.

Usage:
  uv run python -m evals.run_evals                      # all 30 questions + LLM judge
  uv run python -m evals.run_evals --no-judge           # deterministic metrics only
  uv run python -m evals.run_evals --limit 5 --url http://localhost:8000

Deterministic metrics (no LLM needed):
  route_accuracy     router picked one of the expected routes
  refusal_accuracy   off-topic questions were refused (and on-topic ones were not)
  source_recall      the answer cites at least one of the expected sources
  citation_rate      on-topic answers that cite at least one source
  latency p50 / p95, tokens per answer

LLM-as-a-judge metrics (evals/judge_prompt.md), using the cited passages from MongoDB:
  faithfulness (1-5), citation_accuracy (0-1), correctness (1-5)

The judge uses the app's LLM settings; override with JUDGE_PROVIDER / JUDGE_MODEL.
Results are written to evals/results/ (JSON with every answer, plus a Markdown summary).
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from app.agents.parsing import parse_json_object
from app.agents.prompts import OFF_TOPIC_ANSWER
from app.config import get_settings
from app.db.mongo import CHUNKS, create_mongo_client, get_database
from app.llm.base import LLMError, LLMProvider
from app.llm.factory import create_llm

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_SET = EVAL_DIR / "golden_set.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
CONCURRENCY = 3


@dataclass
class ItemResult:
    id: str
    question: str
    answer: str = ""
    route: str | None = None
    cited_sources: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens: int = 0
    error: str | None = None
    route_ok: bool | None = None
    refusal_ok: bool | None = None
    source_hit: bool | None = None
    judge: dict[str, Any] | None = None


def load_golden_set(limit: int | None) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in GOLDEN_SET.read_text().splitlines() if line.strip()]
    return items[:limit] if limit else items


async def ask(client: httpx.AsyncClient, url: str, item: dict[str, Any]) -> ItemResult:
    result = ItemResult(id=item["id"], question=item["question"])
    started = time.perf_counter()
    try:
        resp = await client.post(
            f"{url}/chat",
            json={"question": item["question"], "stream": False, "use_cache": False},
            headers={"x-user-id": f"eval-{item['id']}"},  # own rate-limit bucket per item
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        result.error = str(exc)
        return result
    body = resp.json()
    result.latency_ms = (time.perf_counter() - started) * 1000
    result.answer = body["answer"]
    result.route = body.get("route")
    result.cited_sources = [c["source_id"] for c in body["citations"]]
    result.chunk_ids = [c["chunk_id"] for c in body["citations"]]
    result.tokens = body["usage"]["input_tokens"] + body["usage"]["output_tokens"]

    refused = result.route == "off_topic" or result.answer.strip() == OFF_TOPIC_ANSWER
    result.refusal_ok = refused == item["should_refuse"]
    if result.route is not None:  # simple mode has no router
        result.route_ok = result.route in item["expected_routes"]
    if not item["should_refuse"]:
        result.source_hit = bool(set(item["expected_sources"]) & set(result.cited_sources))
    return result


async def judge(
    llm: LLMProvider, item: dict[str, Any], result: ItemResult, passages: str
) -> dict[str, Any] | None:
    system = (EVAL_DIR / "judge_prompt.md").read_text()
    prompt = (
        f"QUESTION:\n{item['question']}\n\nREFERENCE:\n{item['reference']}\n\n"
        f"SOURCES:\n{passages or '(none cited)'}\n\nANSWER:\n{result.answer}"
    )
    try:
        resp = await llm.complete(system, [{"role": "user", "content": prompt}], 1000)
    except LLMError as exc:
        return {"error": str(exc)}
    return parse_json_object(resp.text)


async def cited_passages(db: Any, chunk_ids: list[str]) -> str:
    docs = {d["_id"]: d async for d in db[CHUNKS].find({"_id": {"$in": chunk_ids}})}
    return "\n\n".join(
        f"[{d['source_id']}, p. {d['page']}]\n{d['text']}"
        for cid in chunk_ids
        if (d := docs.get(cid))
    )


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def summarise(results: list[ItemResult], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if r.error is None]
    on_topic = [r for r in ok if not items[r.id]["should_refuse"]]
    latencies = sorted(r.latency_ms for r in ok)
    judged = [r.judge for r in ok if r.judge and "error" not in r.judge]

    def judged_mean(key: str) -> float | None:
        vals = [float(j[key]) for j in judged if isinstance(j.get(key), int | float)]
        return _mean(vals)

    def rate(values: list[bool | None]) -> float | None:
        vals = [v for v in values if v is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "questions": len(results),
        "errors": len(results) - len(ok),
        "route_accuracy": rate([r.route_ok for r in ok]),
        "refusal_accuracy": rate([r.refusal_ok for r in ok]),
        "source_recall": rate([r.source_hit for r in on_topic]),
        "citation_rate": rate([bool(r.cited_sources) for r in on_topic]),
        "latency_p50_ms": round(latencies[len(latencies) // 2]) if latencies else None,
        "latency_p95_ms": round(latencies[int(len(latencies) * 0.95) - 1]) if latencies else None,
        "avg_tokens": round(statistics.mean(r.tokens for r in ok)) if ok else None,
        "judged": len(judged),
        "faithfulness_1_5": judged_mean("faithfulness"),
        "citation_accuracy": judged_mean("citation_accuracy"),
        "correctness_1_5": judged_mean("correctness"),
    }


def to_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        f"# Eval results ({meta['timestamp']})",
        "",
        f"Answer model: `{meta['answer_model']}` · judge: `{meta['judge_model']}` · "
        f"questions: {summary['questions']}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    lines += [f"| {k} | {v if v is not None else 'n/a'} |" for k, v in summary.items()]
    return "\n".join(lines) + "\n"


async def main(url: str, limit: int | None, use_judge: bool) -> int:
    items = load_golden_set(limit)
    by_id = {i["id"]: i for i in items}
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async with httpx.AsyncClient(timeout=300) as client:
        health = await client.get(f"{url}/health")
        health.raise_for_status()

        async def run(item: dict[str, Any]) -> ItemResult:
            async with semaphore:
                r = await ask(client, url, item)
                print(f"{r.id:10} route={r.route!s:18} sources={r.cited_sources} {r.error or ''}")
                return r

        results = await asyncio.gather(*(run(i) for i in items))

    settings = get_settings()
    judge_model = "none"
    if use_judge:
        overrides: dict[str, Any] = {}
        if os.environ.get("JUDGE_PROVIDER"):
            overrides["llm_provider"] = os.environ["JUDGE_PROVIDER"]
        if os.environ.get("JUDGE_MODEL"):
            key = "gemini_model" if overrides.get("llm_provider") == "gemini" else "anthropic_model"
            overrides[key] = os.environ["JUDGE_MODEL"]
        judge_llm = create_llm(settings.model_copy(update=overrides))
        judge_model = f"{judge_llm.name}/{judge_llm.model}"
        mongo = create_mongo_client(settings.mongo_uri)
        db = get_database(mongo, settings.mongo_db)

        async def run_judge(r: ItemResult) -> None:
            if r.error or by_id[r.id]["should_refuse"]:
                return
            async with semaphore:
                r.judge = await judge(
                    judge_llm, by_id[r.id], r, await cited_passages(db, r.chunk_ids)
                )

        await asyncio.gather(*(run_judge(r) for r in results))
        await mongo.close()

    summary = summarise(results, by_id)
    meta = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "url": url,
        "answer_model": f"{settings.llm_provider}",
        "judge_model": judge_model,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (RESULTS_DIR / f"eval-{stamp}.json").write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "results": [r.__dict__ for r in results]},
            indent=2,
            default=str,
        )
    )
    markdown = to_markdown(summary, meta)
    (RESULTS_DIR / "latest.md").write_text(markdown)
    print("\n" + markdown)
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.url, args.limit, not args.no_judge)))
