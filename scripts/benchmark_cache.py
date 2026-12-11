"""Measure cold vs cached latency of POST /chat against a running API.

Usage:  uv run python -m scripts.benchmark_cache [--url http://localhost:8000] [--runs 5]

Each run asks a fresh variation of every question twice: the first call is a
cache miss (retrieval + LLM), the second is served from Redis. Prints medians.
Use the numbers in the README and on your resume.
"""

import argparse
import asyncio
import statistics
import time
import uuid

import httpx

QUESTIONS = [
    "What does UN Regulation 155 require for a cyber security management system?",
    "What must a software update management system ensure under UN R156?",
    "When must an ALKS issue a transition demand to the driver?",
]


async def _ask(client: httpx.AsyncClient, url: str, question: str) -> tuple[float, bool]:
    started = time.perf_counter()
    resp = await client.post(
        f"{url}/chat",
        json={"question": question, "stream": False},
        headers={"x-user-id": f"bench-{uuid.uuid4().hex[:6]}"},
    )
    resp.raise_for_status()
    return (time.perf_counter() - started) * 1000, bool(resp.json()["cached"])


async def main(url: str, runs: int) -> None:
    cold: list[float] = []
    warm: list[float] = []
    async with httpx.AsyncClient(timeout=300) as client:
        for run in range(runs):
            for q in QUESTIONS:
                # A run-specific suffix makes the first call a guaranteed cache miss.
                question = f"{q} (benchmark {run}-{uuid.uuid4().hex[:4]})"
                ms, cached = await _ask(client, url, question)
                assert not cached
                cold.append(ms)
                ms, cached = await _ask(client, url, question)
                if cached:
                    warm.append(ms)
    if not warm:
        print("No cache hits: answers without citations are not cached. Ingest sources first.")
        return
    print(f"cold (retrieval + LLM): median {statistics.median(cold):8.0f} ms  (n={len(cold)})")
    print(f"cached (Redis):         median {statistics.median(warm):8.1f} ms  (n={len(warm)})")
    print(f"speed-up:               {statistics.median(cold) / statistics.median(warm):8.0f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.url, args.runs))
