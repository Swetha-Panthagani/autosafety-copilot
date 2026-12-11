# Code walkthrough

Every module, in the order it is best read, with what it does and why it is written that way. Read [ARCHITECTURE.md](ARCHITECTURE.md) first for the big picture.

The project was built in seven milestones, one branch and pull request each. The PR column tells you where to look in the history to see a piece arrive on its own.

| Milestone | Branch | What it added |
|---|---|---|
| M1 | `feat/m1-skeleton` | FastAPI skeleton, config, Mongo + Redis clients, `/health`, Docker, CI |
| M2 | `feat/m2-ingestion` | PDF parsing, chunking, embeddings, arq worker, document APIs |
| M3 | `feat/m3-rag-chat` | Hybrid retrieval, LLM providers, cited answers, SSE streaming |
| M4 | `feat/m4-redis` | Answer cache, session memory, rate limiting, conversation history, feedback |
| M5 | `feat/m5-agents` | LangGraph router / retriever / answerer / citation checker |
| M6 | `feat/m6-evals` | Golden set, eval runner, LLM judge, eval workflow |
| M7 | `feat/m7-ship` | Streamlit UI, Render blueprint, README and these docs |

---

## 1. Configuration and app wiring

### `app/config.py`
One `Settings` class (pydantic-settings) holds every setting, read from environment variables or `.env`. Secrets are `SecretStr`, so they never show up in logs or `repr`. `get_settings()` is wrapped in `lru_cache` so settings are parsed once; tests call `get_settings.cache_clear()` after changing the environment.

### `app/main.py`
`create_app()` builds the FastAPI app and registers the three routers. The `lifespan` context manager reads `get_settings()` and creates every shared object (Mongo client, Redis, indexes, embedder, retriever, LLM, cache, memory, rate limiter, chat engine, arq pool) once at startup, and closes them at shutdown. Because settings are read inside the lifespan, a test can change environment variables, clear the settings cache and build a fresh app with its own database.

### `app/deps.py`
Tiny functions such as `get_db(request)` and `get_retriever(request)` that read objects off `request.app.state`. Routes depend on these, which keeps routes free of globals and easy to test.

### `app/db/mongo.py`
- `create_mongo_client` makes a PyMongo `AsyncMongoClient` (PyMongo's own async API; Motor is deprecated).
- `ensure_indexes` creates normal indexes and a `$text` index used when Atlas Search is not available.
- `ensure_search_indexes` creates the Atlas `vectorSearch` index (384-dim cosine, with `source_id` as a filter field) and a Lucene `search` index. It returns `False` on a non-Atlas server, and the app switches to fallbacks.
- `ping_mongo` is used by `/health`.

### `app/db/redis.py`
Creates the `redis.asyncio` client with `decode_responses=True`.

### `app/api/health.py`
`GET /health` pings MongoDB and Redis in parallel with `asyncio.gather`, each inside `asyncio.timeout`, so a hung dependency cannot hang the health check. Returns 200 when both are up and 503 otherwise, with per-dependency status and latency.

---

## 2. Ingestion (M2)

### `app/ingestion/sources.py`
The catalogue of public regulations: id, title, official URL, and kind. Keeping this in code (not in the database) means citations can always be mapped to a title and URL, and `scripts/download_sources.py` knows what to fetch. No paid ISO text is listed.

### `app/ingestion/parser.py`
`parse_pdf` uses pypdf to extract text page by page; `parse_text` handles Markdown notes as one "page". `clean_text` fixes hyphenated line breaks and repeated whitespace, which PDF extraction produces a lot of.

### `app/ingestion/chunker.py`
`chunk_pages` splits text into windows of 600 words with an 80-word overlap. Every word keeps the page it came from, so each chunk knows its `page` and `page_end` and can be cited precisely. It also detects the nearest section heading (for example "7.2.2 Requirements") and stores it as `section`. Word windows were chosen over a token splitter because they are model-independent and the page tracking stays simple.

### `app/ingestion/embedder.py`
An `Embedder` protocol with `embed_documents` and `embed_query`.
- `FastEmbedEmbedder` runs `BAAI/bge-small-en-v1.5` (384 dims) on CPU through ONNX. `query_embed` adds the instruction prefix BGE expects for queries; `passage_embed` is used for chunks. The model call is blocking, so it runs in `asyncio.to_thread` and never blocks the event loop.
- `HashEmbedder` hashes words into a 384-dim vector. It needs no download, which makes tests and CI fast and deterministic.

### `app/ingestion/pipeline.py`
- `register_document` creates a `documents` row with status `queued`. A catalogued source always reuses its existing document id, so re-ingesting replaces it instead of duplicating it.
- `ingest_document` sets status `processing`, parses, chunks, embeds in batches of 64 (the title and section are prepended to the embedding input for context), deletes the document's old chunks, inserts the new ones, sets status `ready`, and bumps `corpus:version` in Redis to invalidate the answer cache. Any exception sets status `failed` with the error.

### `app/jobs.py` and `worker/tasks.py`
`enqueue_ingestion` puts an `ingest_document` job on the arq queue with `_job_id=ingest:<doc_id>`, so the same document cannot be queued twice at once. `WorkerSettings` (in `worker/tasks.py`) opens its own Mongo client, Redis and embedder at worker startup, runs at most 2 jobs at a time, and keeps no results (`keep_result=0`) because the status lives in MongoDB.

### `app/api/documents.py`
- `POST /documents`: checks the file type and size, saves it, registers it, then queues it (or runs it as a background task when `INGESTION_MODE=background`), and returns **202 Accepted** with the document id.
- `GET /documents`, `GET /documents/{id}`: list and status.
- `GET /search?q=...`: raw hybrid search results, useful for debugging retrieval without an LLM.

---

## 3. Retrieval and answering (M3)

### `app/retrieval/search.py`
`Retriever.search(query, k, source_ids)` runs vector search and keyword search concurrently and fuses them with `reciprocal_rank_fusion` (k = 60). Each side has an Atlas implementation (`$vectorSearch`, `$search`) and a fallback (NumPy cosine over stored embeddings, `$text`). `RetrievedChunk.citation` produces the label `[source_id, p. N]` that the LLM must copy.

### `app/llm/base.py`
The provider-neutral types: `ChatMessage`, `LLMUsage`, `LLMResponse`, `LLMError`, and the `LLMProvider` protocol with `complete()` and `stream()`. `stream()` yields text pieces and then one final `LLMUsage`, so callers get token counts for streamed answers too.

### `app/llm/anthropic_provider.py`
Uses the official `anthropic` SDK with `claude-opus-5-5`. Points worth knowing:
- Effort is set with `output_config.effort` (default `medium`), and adaptive thinking is left on by default; the old `budget_tokens` parameter would be rejected by this model.
- `server-side-fallback-2026-07-01` beta with `fallbacks="default"`: if the model declines a request for safety reasons, the API retries on a fallback model server-side.
- Streaming uses `client.beta.messages.stream(...)` and `get_final_message()` for usage.
- `stop_reason == "refusal"` raises `LLMError` instead of returning an empty answer.

### `app/llm/gemini_provider.py`
Same protocol on the `google-genai` SDK (`client.aio.models.generate_content` and `generate_content_stream`), so the app can run on a free Gemini key. Messages are converted to Gemini `Content` objects (`assistant` becomes `model`).

### `app/llm/fake.py`
A deterministic LLM for tests and CI. It answers routing and checking prompts with valid JSON, and answers questions by citing the first source label it finds. No network, no key, same interface.

### `app/llm/factory.py`
`create_llm(settings)` picks the provider from `LLM_PROVIDER` and fails fast with a clear error if the key is missing.

### `app/rag/prompts.py`
`ANSWER_SYSTEM` tells the model to answer only from the numbered sources, cite every claim as `[source_id, p. N]`, say when the sources do not cover something, and never quote paid ISO text. `PROMPT_VERSION` is part of the cache key, so changing the prompt retires old cached answers.

### `app/rag/context.py`
`format_context` numbers the retrieved chunks with their labels. `extract_citations` finds labels in the answer and maps them back to chunks and catalogue titles/URLs. `unknown_citations` lists labels that do not match any retrieved chunk (hallucinated citations).

### `app/services/events.py`
Typed SSE events (`meta`, `status`, `token`, `citations`, `done`, `error`) so the stream format is defined in one place.

### `app/services/chat.py`
`ChatEngine` is the simple (single LLM call) engine and the base class for the agent engine. `answer()` is an async generator: it loads session memory, checks the cache, retrieves, streams the answer, stores the turn in MongoDB, appends to memory, and caches the answer. It yields events as it goes, so the route handler only has to forward them.

### `app/api/chat.py`
- `POST /chat` returns SSE (`EventSourceResponse` from sse-starlette) when `stream` is true, or collects the events into one JSON `ChatResponse` otherwise. The `enforce_rate_limit` dependency runs first.
- `GET /conversations/{session_id}` returns the stored turns.
- `POST /feedback` stores a thumbs-up/down for a turn.

---

## 4. Redis features (M4)

### `app/services/cache.py`
`AnswerCache` stores answers under `answer:<sha256(namespace | corpus version | normalised question)>`. The namespace is the prompt version, provider and model. Including the corpus version means that ingesting any document invalidates every cached answer in O(1), with no key scan. All Redis errors are logged and treated as a miss (fail open).

### `app/services/memory.py`
`SessionMemory` keeps the last N turns per session in a Redis list (`RPUSH` + `LTRIM` + `EXPIRE` in one `MULTI` transaction). If Redis is empty or down, it rebuilds the history from the `conversations` collection in MongoDB, which is the source of truth.

### `app/services/rate_limit.py`
Sliding-window limiter on a sorted set: remove timestamps older than 60 s, add the current one, count, and set expiry, all in one pipeline. Returns allowed / remaining / retry-after; the route turns a block into **429** with a `Retry-After` header. Fails open if Redis is down.

---

## 5. Agents (M5)

### `app/agents/state.py`
`AgentState`, the TypedDict that flows through the graph: question, history, route, standalone question, chunks, answer, citations, problems, attempts, verified, cached, usage.

### `app/agents/prompts.py` and `app/agents/parsing.py`
Router and checker prompts that ask for a small JSON object. `parse_json_object` pulls the first JSON object out of a reply even if the model wraps it in prose or a code fence.

### `app/agents/router.py`
Classifies the question into one of five routes and rewrites follow-ups ("what about R156?") into standalone questions using the last turns. If the call fails, it falls back to `regulation_lookup` with the original question, because routing is an optimisation, not a gate.

### `app/agents/retriever.py`
Calls `Retriever.search` with the standalone question. `named_sources` uses regexes to spot a named regulation ("R155", "FMVSS 127", "NHTSA cybersecurity") and restricts the search to that source, which removes a whole class of wrong-regulation answers.

### `app/agents/answerer.py`
Writes the cited answer. On a retry it also gets the checker's problem list and its previous answer, and is asked to fix exactly those problems.

### `app/agents/citation_checker.py`
Two layers. The deterministic layer checks that every label exists among the retrieved chunks and that a substantive answer cites at least one. The LLM layer reads the cited sources and lists claims they do not support. Problems send the answer back once; after that the answer is shown with an "unverified" note rather than hidden.

### `app/agents/graph.py`
Builds the LangGraph `StateGraph` with conditional edges (see the diagram at the top of the file and in ARCHITECTURE.md). `MAX_ATTEMPTS = 2` caps the retry loop.

### `app/agents/engine.py`
`AgentChatEngine` reuses `ChatEngine`'s storage, memory and caching but runs the graph with `astream(stream_mode="updates")`. Each finished node becomes a `status` event ("Routing question", "Searching regulations", "Checking citations"...), so the UI can show progress. The final answer is then sent as token events. Answers are streamed after checking, not during generation, because an answer that fails the check must not already be on the user's screen.

---

## 6. Evaluation (M6)

### `evals/golden_set.jsonl`
30 hand-written questions with the expected route, the source ids that should be cited, and key facts the answer must contain. Three are off-topic to test refusals.

### `evals/judge_prompt.md`
The rubric the LLM judge uses to score faithfulness and answer relevance from 1 to 5.

### `evals/run_evals.py`
Calls the running API for each question and measures: route accuracy, citation hit rate (did it cite an expected source), key-fact recall, refusal accuracy, p50/p95 latency, and (unless `--no-judge`) judge scores. Writes a JSON file and a `latest.md` table to `evals/results/`. The judge model is configurable with `JUDGE_PROVIDER` / `JUDGE_MODEL`.

### `.github/workflows/evals.yml`
A manually triggered workflow that runs the full eval with a real model using the `ANTHROPIC_API_KEY` repository secret and uploads the results.

---

## 7. UI and deployment (M7)

### `ui/app.py` and `ui/sse.py`
A Streamlit chat page. `sse.py` parses the API's SSE stream with httpx. The page shows progress from `status` events, streams tokens into the message, lists citations with links in an expander, and has thumbs-up/down buttons that call `/feedback`. The sidebar uploads PDFs and shows document status. The UI only talks to the API over HTTP, so it can be deployed or replaced on its own.

### `Dockerfile`, `ui/Dockerfile`, `docker-compose.yml`
The API image installs dependencies with `uv sync --frozen` (exact versions from `uv.lock`), runs as a non-root user, and listens on `$PORT` (default 8000) so the same image works on Render. Compose starts api, worker, ui, mongo (Atlas Local) and redis with health checks.

### `render.yaml`
A Render blueprint for the API and UI on the free plan, with ingestion in background mode. See [DEPLOY.md](DEPLOY.md).

---

## 8. Scripts

| Script | Purpose |
|---|---|
| `scripts/download_sources.py` | Downloads the public regulation PDFs into `data/sources/` |
| `scripts/ingest_sources.py` | Registers and ingests them plus the notes in `docs/knowledge/` (`--inline` runs in-process instead of queueing) |
| `scripts/benchmark_cache.py` | Asks the same questions twice and reports cold vs cached latency |

---

## 9. Tests

`tests/conftest.py` gives every test a unique Mongo database and Redis DB 15 (flushed), the hash embedder, the fake LLM and background ingestion, so the suite needs only MongoDB and Redis running and no API keys. `make_pdf` builds real PDFs with fpdf2 so the PDF path is exercised for real.

| File | Covers |
|---|---|
| `test_health.py` | health OK and degraded (503) |
| `test_chunker.py` | window sizes, overlap, page tracking, headings |
| `test_ingestion.py` | upload → ready, idempotent re-ingest, failure status, search |
| `test_chat.py` | JSON and SSE answers, citations, no-sources answer, conversation history, feedback |
| `test_redis_features.py` | cache hit/miss and invalidation, memory trimming and Mongo fallback, rate limit 429, fail-open when Redis is down |
| `test_agents.py` | routing, follow-up rewrite, off-topic refusal, source filtering, checker retry, unverified note, status events |
| `test_providers.py` | Anthropic request shape and refusal handling with a mocked HTTP transport, Gemini message conversion |
| `test_ui_sse.py` | the UI's SSE parser |
| `test_mongo_indexes.py` | search-index creation when the api and worker start at the same time |

CI runs ruff, the formatter check, mypy (strict) and pytest with an 80% coverage gate, then builds the Docker images, starts the whole stack, ingests a document and asks a question end to end.
