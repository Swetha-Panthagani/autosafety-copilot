# Architecture

This document explains how AutoSafety Copilot is put together: the services, the path a question takes, the agent graph, the data model in MongoDB, the keys in Redis, and what happens when something fails.

## Services

| Service | What it runs | Why it exists |
|---|---|---|
| `api` | FastAPI app (`app/main.py`) under uvicorn | Chat, document upload, search, health, conversation history |
| `worker` | arq worker (`worker/tasks.py`) | Parses, chunks and embeds uploaded PDFs off the request path |
| `ui` | Streamlit (`ui/app.py`) | A small chat client that talks to the API over HTTP/SSE |
| `mongo` | MongoDB Atlas Local 8.0 | Documents, chunks (with embeddings), conversations, feedback, plus `$vectorSearch` and `$search` indexes |
| `redis` | Redis 7 | Answer cache, session memory, rate limiting, job queue |

The `api` and `worker` share one image. Everything starts with `docker compose up`.

```mermaid
flowchart LR
    U[Streamlit UI / curl] -- HTTP + SSE --> A[FastAPI api]
    A -- enqueue ingest job --> R[(Redis)]
    W[arq worker] -- poll jobs --> R
    W -- chunks + embeddings --> M[(MongoDB Atlas Local)]
    A -- cache / memory / rate limit --> R
    A -- vector + text search, turns --> M
    A -- LLM calls --> L[Anthropic or Gemini API]
```

## Startup (lifespan)

`app/main.py` builds every long-lived object once, in the FastAPI lifespan, and stores it on `app.state`:

1. `AsyncMongoClient` (PyMongo's native async client) and the database handle.
2. Redis client (`redis.asyncio`).
3. `ensure_indexes` (normal indexes, including a `$text` index used as a fallback) and `ensure_search_indexes` (Atlas vector and full-text search indexes). If the server is not Atlas, the second call fails and the app records `atlas_search = False` and uses the fallbacks.
4. Embedder (`fastembed` BGE-small, or a hash embedder in tests and CI).
5. `Retriever`, LLM provider, `AnswerCache`, `SessionMemory`, `RateLimiter`.
6. The chat engine: `AgentChatEngine` (LangGraph, default) or `ChatEngine` (single-call RAG, `CHAT_MODE=simple`).
7. An arq pool when `INGESTION_MODE=queue`.

Routes get these through small dependency functions in `app/deps.py`, so tests can build an app with different settings and nothing is global.

## Ingestion path

```
POST /documents (PDF)  ->  save file, insert document {status: queued}  ->  202 Accepted
                         ->  enqueue arq job "ingest:<doc_id>"
worker: parse pages (pypdf) -> chunk (600 words, 80 overlap, keeps page + section heading)
        -> embed in batches of 64 -> replace this document's chunks -> status: ready
        -> bump corpus:version in Redis (invalidates the answer cache)
```

- The job id is `ingest:<doc_id>`, so double-clicking upload cannot queue the same document twice.
- `ingest_document` deletes the document's old chunks before inserting new ones, so a re-run is safe (idempotent).
- Status moves `queued -> processing -> ready | failed`, and the error message is stored on failure. `GET /documents/{id}` shows it.
- On hosts with no separate worker (the Render free plan), `INGESTION_MODE=background` runs the same function in a FastAPI background task.

The five public regulations are fetched with `scripts/download_sources.py` and loaded with `scripts/ingest_sources.py`, which also ingests the original notes in `docs/knowledge/`.

## Chat path

```
POST /chat {question, session_id, stream}
  1. rate limit (Redis sliding window, per X-User-Id or client IP)      -> 429 if over
  2. session memory: last 6 turns from Redis (falls back to MongoDB)
  3. agent graph (below) streams status events, then the answer
  4. store the turn in MongoDB (conversations), append to Redis memory
  5. cache the answer if it is cited and verified
```

With `stream: true` the response is Server-Sent Events: `meta`, `status` (one per graph node), `token`, `citations`, `done`, or `error`. With `stream: false` it is one JSON `ChatResponse`.

## Agent graph (LangGraph)

```mermaid
flowchart TD
    S([START]) --> R[router]
    R -- off_topic --> X[refuse] --> E([END])
    R -- any safety route --> C[cache_check]
    C -- hit --> E
    C -- miss --> RT[retriever] --> A[answerer] --> CC[citation_checker]
    CC -- problems, first attempt --> A
    CC -- ok, or second attempt --> F[finalize] --> E
```

| Node | Uses LLM? | What it does |
|---|---|---|
| `router` | yes (small JSON output) | Classifies the question (`functional_safety`, `sotif`, `cybersecurity`, `regulation_lookup`, `off_topic`) and rewrites a follow-up into a standalone question using the history. If the router call fails it defaults to `regulation_lookup` |
| `refuse` | no | Polite fixed answer for off-topic questions |
| `cache_check` | no | Looks up the standalone question in the Redis cache |
| `retriever` | no | Hybrid search; if the question names a regulation ("R155", "FMVSS 127"), the search is filtered to that source |
| `answerer` | yes | Writes the answer using only the numbered sources and cites them as `[source_id, p. N]`; on retry it receives the checker's problem list |
| `citation_checker` | yes + deterministic | First checks that every label exists in the retrieved chunks and that a substantive answer cites something; then an LLM judge lists unsupported claims |
| `finalize` | no | Turns labels into `Citation` objects and adds a note if the answer is still unverified |

The retry is capped at one (`MAX_ATTEMPTS = 2`), so a question costs three LLM calls normally (router, answer, check) and five in the worst case (one rewrite plus one re-check). Only verified answers are cached.

## Retrieval

`app/retrieval/search.py` runs two searches and merges them with Reciprocal Rank Fusion (`score = sum(1 / (60 + rank))`):

| Search | On Atlas (Local or cloud) | Fallback on plain MongoDB |
|---|---|---|
| Semantic | `$vectorSearch` on `chunks.embedding` (cosine, 384 dims), with a `source_id` filter | Load embeddings, cosine similarity with NumPy |
| Keyword | `$search` (Lucene) on `text`, `section`, `title` | `$text` index |

Keyword search matters here because regulation text is full of exact identifiers ("7.2.2.2", "CSMS", "AEB") that embeddings blur. RRF needs no score calibration between the two lists, which is why it was chosen over a weighted sum.

## Data model (MongoDB)

| Collection | Key fields | Indexes |
|---|---|---|
| `documents` | `_id`, `source_id`, `title`, `kind` (source/notes/upload), `url`, `path`, `status`, `error`, `n_pages`, `n_chunks`, timestamps | `status`, `source_id` |
| `chunks` | `_id` = `<doc_id>:<index>`, `doc_id`, `source_id`, `title`, `kind`, `index`, `page`, `page_end`, `section`, `text`, `n_words`, `embedding[384]` | `(doc_id, index)`, `source_id`, `$text` fallback, Atlas vector and full-text search indexes |
| `conversations` | one document per turn: `session_id`, `question`, `standalone_question`, `answer`, `citations`, `chunk_ids`, `provider`, `model`, `usage`, `latency_ms`, `cached`, `route`, `verified`, `status`, `error`, `feedback`, `created_at` | `(session_id, created_at)`, `created_at` |
| `feedback` | `turn_id`, `rating` (+1/-1), `comment`, `created_at` (the rating is also copied onto the turn) | `turn_id` |

One document per turn (rather than an array inside a session document) keeps writes as simple inserts, avoids the 16 MB document limit, and makes analytics queries (latency, cache hit rate, thumbs-down answers) plain aggregations.

## Redis keys

| Key | Type | TTL | Purpose |
|---|---|---|---|
| `answer:<sha256>` | string (JSON) | `CACHE_TTL_SECONDS` (1 day) | Cached answer and citations |
| `corpus:version` | integer | none | Part of every cache key; bumped after each ingestion |
| `session:<id>:turns` | list | `SESSION_TTL_SECONDS` | Last N question/answer pairs, trimmed with `LTRIM` |
| `ratelimit:<client>` | sorted set | 60 s | Timestamps of recent requests (sliding window) |
| `arq:*` | arq internals | | Job queue for ingestion |

The cache key is `sha256(prompt version | provider | model | corpus version | normalised question)`. Changing the prompt, the model or the corpus therefore misses the old entries without any delete or scan.

## Failure handling

| Failure | Behaviour |
|---|---|
| Redis down | Cache, memory and rate limit **fail open**: chat still works, memory is read from MongoDB, `/health` reports Redis as down |
| MongoDB down | `/health` returns 503; chat returns an error event |
| Not Atlas (no search indexes) | NumPy vector search + `$text` keyword search |
| LLM error or refusal | `LLMError`, sent as an SSE `error` event or HTTP 502; nothing is cached |
| Checker LLM fails | Deterministic checks still run; the answer is marked unverified rather than blocked |
| Bad or encrypted PDF | Document status `failed` with the error message |
| Same upload twice | Same job id, so arq ignores the duplicate |

## Configuration

All settings are environment variables read by `app/config.py` (pydantic-settings). `.env.example` lists them with defaults. The important switches:

- `LLM_PROVIDER`: `anthropic` (default, `claude-opus-5-5`), `gemini`, or `fake` (tests/CI).
- `EMBEDDER`: `fastembed` (default) or `hash` (tests/CI, no model download).
- `CHAT_MODE`: `agents` (LangGraph) or `simple` (one LLM call).
- `INGESTION_MODE`: `queue` (arq worker) or `background` (in-process).
