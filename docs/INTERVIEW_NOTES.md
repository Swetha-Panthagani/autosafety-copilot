# Interview notes

Questions an interviewer is likely to ask about this project, with short answers you can say in your own words. Read [ARCHITECTURE.md](ARCHITECTURE.md) and [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md) first, and run the project yourself at least once before an interview.

## The 30-second pitch

> AutoSafety Copilot answers questions about public automotive safety and cybersecurity regulations (UN R155, R156, R157, FMVSS 127, NHTSA guidance) with page-level citations. It is an async FastAPI service with a LangGraph pipeline: a router, a hybrid retriever over MongoDB Atlas Vector Search and Atlas Search, an answerer, and a citation checker that rejects answers whose citations don't hold up. Redis handles the answer cache, session memory, rate limiting and the ingestion queue. It runs with one `docker compose up`, has 46 tests at 94% coverage in CI, and a 30-question eval set with an LLM judge.

## Resume bullet (pick one)

- Built AutoSafety Copilot, an async FastAPI + LangGraph RAG service over automotive safety regulations, with MongoDB Atlas hybrid search (vector + BM25, RRF), a citation-verifying agent, Redis caching/session memory/rate limiting, arq ingestion workers, SSE streaming, Docker Compose and CI (46 tests, 94% coverage).
- Designed a 4-agent LangGraph pipeline (router, retriever, answerer, citation checker with a bounded retry) that only caches answers whose citations are verified; measured with a 30-question golden set and LLM-as-judge.

Add the cache latency and eval numbers once you have run them (see DEPLOY.md, step 6). Do not quote numbers you have not measured.

## Architecture and design

**Why MongoDB and not a dedicated vector database?**
The data is documents, chunks, conversations and feedback, which is a natural fit for a document store, and Atlas gives vector search and full-text search on the same collection. One system means no sync job between a primary database and a vector store, and a metadata filter (`source_id`) is applied inside the vector search instead of after it. At this scale (thousands of chunks) a dedicated vector DB adds operations work without a benefit.

**Why hybrid search?**
Regulation text is full of exact identifiers: clause numbers like "7.2.2.2", acronyms like CSMS or AEB. Embeddings blur those, keyword search nails them. Semantic search handles paraphrased questions. Reciprocal Rank Fusion merges the two lists by rank, so the two different score scales never have to be calibrated against each other.

**How does it work without Atlas?**
`ensure_search_indexes` returns False on plain MongoDB, and the retriever switches to NumPy cosine similarity and a `$text` index. CI uses plain `mongo:8` for speed, and the Atlas path was tested against Atlas Local.

**Why LangGraph instead of one prompt?**
Each step has its own job and its own failure handling: routing can fail safely to a default, the retriever can filter by the regulation the question names, and the checker can send an answer back once with specific problems. The graph makes the retry loop explicit and bounded (`MAX_ATTEMPTS = 2`), and each node emits a status event the UI shows. A `CHAT_MODE=simple` switch keeps the single-call version for comparison.

**How does the citation checker work?**
Two layers. Deterministic: every `[source, p. N]` label must match a retrieved chunk, and a substantive answer must cite something; this catches invented citations for free. Then an LLM judge reads the cited text and lists unsupported claims. Problems go back to the answerer once. If it still fails, the answer is shown with an "unverified" note and is not cached.

**Why stream after checking instead of streaming tokens as they are generated?**
An answer that fails the check must not already be on the user's screen. The UI still gets live progress through status events ("Searching regulations", "Checking citations"). The trade-off is a longer time to the first token; the simple mode streams tokens directly.

## Redis

**How do you invalidate the cache when documents change?**
The cache key includes a `corpus:version` counter that is incremented after every ingestion. Old keys simply stop matching and expire with their TTL. No `SCAN`/`DEL`, so invalidation is O(1). The key also includes the prompt version and model, so a prompt or model change never serves stale answers.

**Why not cache follow-up questions?**
"What about R156?" means different things in different conversations. The router rewrites follow-ups into standalone questions first, and the cache is keyed on that.

**How does the rate limiter work?**
A sliding window on a sorted set per client: remove entries older than 60 s, add the current timestamp, count, set expiry, all in one pipeline. Over the limit returns 429 with `Retry-After`. A fixed-window counter is simpler but allows double the limit at window edges.

**What happens if Redis goes down?**
Cache, memory and rate limiting fail open: chat keeps working, history is rebuilt from MongoDB, and `/health` shows Redis as down. Redis is an accelerator here, MongoDB is the source of truth. (Failing open on rate limiting is a choice; for a paid API you might fail closed.)

**Why arq for ingestion?**
Parsing and embedding a 100-page PDF takes far longer than an HTTP request should. Upload returns 202 with a document id, a worker does the work, and status is polled. arq is asyncio-native and uses the Redis we already run. The job id is `ingest:<doc_id>`, so duplicates are ignored, and the ingestion itself is idempotent (replace the document's chunks).

## Async Python

**Where does async actually help here?**
Every request waits on network I/O: MongoDB, Redis and the LLM API. Async lets one process serve many of those waits at once. Health checks ping Mongo and Redis concurrently with `asyncio.gather` under `asyncio.timeout`, and the retriever runs vector and keyword search concurrently.

**What about CPU-bound work?**
The embedding model is CPU-bound, so it runs in `asyncio.to_thread` and never blocks the event loop. PDF parsing happens in the worker, not the API.

**Why PyMongo's async client and not Motor?**
Motor was deprecated in May 2025 in favour of PyMongo's native async API (`AsyncMongoClient`), which is faster because it doesn't wrap a thread pool.

## LLM engineering

**How do you stop hallucination?**
Answers come only from retrieved chunks, every claim must carry a citation label, invented labels are caught deterministically, an LLM judge checks support, and if retrieval finds nothing the bot says so instead of answering. Off-topic questions are refused by the router.

**How do you evaluate it?**
A 30-question golden set with expected sources and key facts. Deterministic metrics (route accuracy, source recall, key-fact recall, refusal accuracy, latency p50/p95) plus an LLM judge for faithfulness and relevance using a fixed rubric. The judge model is configurable so it can differ from the answering model. A manual GitHub workflow runs it with a real key.

**How do you test without calling the LLM?**
A fake provider with the same interface returns valid JSON for router and checker prompts and cites the first source it sees. Tests run against real MongoDB and Redis but need no key. The Anthropic provider is tested with a mocked HTTP transport to check the exact request shape and refusal handling.

**Why support two providers?**
Cost and availability: Gemini has a free tier for demos, Claude is the default for quality. Both sit behind one `LLMProvider` protocol, so the graph never knows which one it uses.

## Licensing (a good question to bring up yourself)

ISO 26262, ISO 21448 and ISO/SAE 21434 are paid standards, so their text is not in the repo or the index. The bot explains those concepts from original notes and says when a question needs the standard itself. Only official free documents (UNECE regulations via EUR-Lex, NHTSA, the Federal Register) are downloaded at setup time and never committed.

## What you would do next (shows judgement)

- Rerank the fused results with a cross-encoder before answering.
- Semantic cache (embedding similarity) on top of the exact-match cache, with a high threshold.
- Per-user auth and quotas instead of IP-based rate limiting.
- OpenTelemetry tracing per graph node, and dashboards over the `conversations` collection (latency, cache hit rate, thumbs-down answers).
- Table-aware PDF parsing, since some regulation annexes are tables.

## Be honest about

- Which parts you wrote and which you reviewed. Read every module in CODE_WALKTHROUGH.md until you can explain it without notes.
- The numbers: quote only what you measured yourself.
