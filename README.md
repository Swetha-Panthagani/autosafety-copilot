# AutoSafety Copilot

**A multi-agent chatbot that answers questions about automotive safety and cybersecurity regulations, citing the exact document and page for every claim.**

[![CI](https://github.com/Swetha-Panthagani/autosafety-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Swetha-Panthagani/autosafety-copilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas%20Vector%20Search-47A248)
![Redis](https://img.shields.io/badge/Redis-cache%20%7C%20queue%20%7C%20rate%20limit-DC382D)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)

> **Demo:** _add the link and a 60-second GIF here after deploying (see [docs/DEPLOY.md](docs/DEPLOY.md))._

Ask *"What does UN R155 require for a cyber security management system?"* and get a short answer where every sentence ends with a citation like `[unece-r155, p. 4]`, linked to the official PDF. A citation-checker agent verifies each citation against the source text before the answer is shown.

---

## Highlights

- **Async FastAPI** backend with Server-Sent Events streaming, Pydantic v2 models and a lifespan-managed connection pool per dependency.
- **LangGraph multi-agent pipeline**: router (classifies and rewrites follow-ups) → retriever → answerer → **citation checker** with one automatic retry.
- **MongoDB** for documents, chunks, conversations and feedback, with **Atlas Vector Search + Atlas Search** for hybrid retrieval (Reciprocal Rank Fusion).
- **Redis** for four jobs: answer cache, session memory, sliding-window rate limiting, and the **arq** job queue for document ingestion.
- **Provider-neutral LLM layer**: Claude (default), Gemini, or an offline fake model for tests.
- **Quality**: 46 tests at 94% coverage, Ruff, mypy `--strict`, CI that boots the full Docker stack, and a 30-question golden set scored by an LLM-as-a-judge.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|POST /chat SSE| API
    subgraph API[FastAPI]
        RL[Rate limit] --> MEM[Session memory]
        MEM --> CACHE{Answer cache}
        CACHE -->|miss| GRAPH
        subgraph GRAPH[LangGraph agents]
            R[Router] --> RET[Retriever] --> A[Answerer] --> C[Citation checker]
            C -->|retry once| A
        end
    end
    CACHE -->|hit| UI
    RL & MEM & CACHE -.-> REDIS[(Redis)]
    RET -->|$vectorSearch + $search| MONGO[(MongoDB)]
    API -->|turns, feedback| MONGO
    A & R & C --> LLM[[Claude / Gemini]]
    UP[POST /documents] -->|arq job| REDIS --> W[Worker: parse, chunk, embed] --> MONGO
```

A question goes through: **rate limit → session memory → answer cache → router → retriever → answerer → citation checker → stream to client → store turn in MongoDB → cache the answer**. Full details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

You need Docker. On Windows, use Docker Desktop with PowerShell.

```bash
cp .env.example .env              # then set ANTHROPIC_API_KEY (or LLM_PROVIDER=gemini + GEMINI_API_KEY)
docker compose up --build -d      # api, worker, ui, MongoDB Atlas Local, Redis

# Download the public regulations and index them (runs on the worker)
docker compose exec api python -m scripts.download_sources
docker compose exec api python -m scripts.ingest_sources

open http://localhost:8501        # chat UI
open http://localhost:8000/docs   # interactive API docs
```

If an official site blocks the download script, save the PDF from your browser into the `app_data` volume path `data/sources/` with the filename the script prints, then run the ingest command again.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/chat` | Ask a question. Streams SSE events (`meta`, `status`, `token`, `citations`, `done`) or returns JSON with `"stream": false`. |
| `GET` | `/conversations/{session_id}` | All stored turns of a session. |
| `POST` | `/feedback` | Thumbs up/down on an answer (`turn_id`, `rating`). |
| `POST` | `/documents` | Upload a PDF/Markdown/text file; ingestion runs in the background (202). |
| `GET` | `/documents`, `/documents/{id}` | Ingestion status: `queued` → `processing` → `ready` / `failed`. |
| `GET` | `/search?q=` | Inspect what hybrid retrieval returns for a query. |
| `GET` | `/health` | Pings MongoDB and Redis concurrently; 503 if either is down. |

```bash
curl -N -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"question": "When must an ALKS issue a transition demand?"}'
```

## Results

Fill these in after running the benchmarks with a real model (commands below).

| Metric | Value | How it is measured |
| --- | --- | --- |
| Repeat-question latency (cold → cached) | _X s → Y ms_ | `python -m scripts.benchmark_cache` |
| Citation accuracy (LLM judge) | _Z_ | `python -m evals.run_evals` |
| Faithfulness (1–5, LLM judge) | _–_ | `python -m evals.run_evals` |
| Source recall | _–_ | expected source cited, deterministic |
| Router accuracy / refusal accuracy | _–_ | deterministic |
| Test coverage | 94% | `pytest --cov` (CI fails below 80%) |

## Design decisions

- **Why Redis for cache, memory, rate limit and queue?** One fast in-memory store covers four needs with the right data structures: strings with TTL (cache), capped lists (memory), sorted sets (sliding-window limiter) and arq's queue. Every Redis feature **fails open**: if Redis is down, chat still answers without cache or limits.
- **Cache invalidation without scanning keys.** The cache key includes a `corpus:version` counter that every ingestion bumps, plus the prompt version and model, so stale answers are never served and nothing has to be deleted.
- **Why a citation checker agent?** A RAG answer is only useful to a safety engineer if its citations are real. Cheap deterministic checks run first (every label must match a retrieved chunk), then an LLM judge reads the cited passages. A failed answer is retried once with the problems listed, and an answer that still fails is shown with a warning and never cached.
- **Hybrid retrieval with RRF.** Embeddings catch paraphrases; keyword search catches identifiers like `R155` or `7.2.2.2`. Reciprocal Rank Fusion merges both lists without calibrating scores. On plain MongoDB (CI) it falls back to NumPy cosine similarity and `$text`.
- **Follow-up questions.** The router rewrites "and what about R156?" into a standalone question, which is used for retrieval and as the cache key.
- **One MongoDB document per turn**, not a growing array per conversation: no 16 MB document limit, easy indexing by session and time.
- **PyMongo's native async client** instead of Motor, which was deprecated in May 2025.
- **Ingestion as an idempotent background job.** Uploads return 202 immediately; the worker replaces old chunks on re-runs, so retries never duplicate data.

More in [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md).

## Data and copyright

Only free, official documents are used: UN R155, R156 and R157 (as published on EUR-Lex), NHTSA's 2022 cybersecurity best practices, and the FMVSS No. 127 final rule. The PDFs are **downloaded at setup time, not committed**. ISO 26262, ISO 21448 (SOTIF) and ISO/SAE 21434 are paid standards, so their text is never used; the bot explains those concepts from original notes in [docs/knowledge/](docs/knowledge/) and says when a question needs the standard itself.

## Development

```bash
uv sync                                   # Python 3.13, installs dev tools
docker compose up -d mongo redis          # databases only
uv run uvicorn app.main:app --reload      # API on :8000
uv run arq worker.tasks.WorkerSettings    # worker (or set INGESTION_MODE=background)
uv run pytest --cov                       # tests use a fake LLM and hash embeddings
uv run ruff check . && uv run mypy app worker scripts evals
```

## Project structure

```
app/
  main.py            FastAPI app + lifespan (clients, indexes, engine)
  config.py          all settings (pydantic-settings, .env)
  api/               health, documents (+ /search), chat (+ conversations, feedback)
  agents/            LangGraph graph, router, retriever, answerer, citation checker
  services/          chat engines, Redis cache, session memory, rate limiter, SSE events
  retrieval/         hybrid search + Reciprocal Rank Fusion
  ingestion/         sources catalogue, PDF parser, chunker, embedder, pipeline
  llm/               provider interface, Claude, Gemini, fake
  rag/               prompts, context formatting, citation mapping
  db/                MongoDB (collections, indexes, Atlas Search indexes), Redis
worker/tasks.py      arq worker for ingestion jobs
evals/               golden set (30 questions), judge prompt, eval runner
scripts/             download sources, ingest, cache benchmark
ui/                  Streamlit chat UI
docs/                architecture, code walkthrough, deployment, interview notes, knowledge notes
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): request flow, agent graph, data model, Redis keys, failure handling.
- [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md): every module, what it does and why, in reading order.
- [docs/DEPLOY.md](docs/DEPLOY.md): free deployment on Render + MongoDB Atlas + Upstash Redis.
- [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md): likely interview questions and answers.
