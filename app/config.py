"""Application settings.

All configuration comes from environment variables (or a local `.env` file),
validated by Pydantic. Nothing else in the code reads `os.environ` directly.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"

    # MongoDB: main store for documents, chunks, conversations and feedback.
    mongo_uri: str = "mongodb://localhost:27017/?directConnection=true"
    mongo_db: str = "autosafety"

    # Redis: cache, session memory, rate limiting and the ingestion job queue.
    redis_url: str = "redis://localhost:6379/0"

    # Health checks give each dependency this long to answer before reporting it down.
    health_timeout_seconds: float = 2.0

    # Where downloaded sources and uploaded files live (shared by api and worker).
    data_dir: Path = Path("data")

    # Embeddings. "fastembed" runs a small local ONNX model (no API key, no GPU).
    # "hash" is a deterministic, dependency-free embedder used in tests and CI.
    embedder: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Chunking. ~600 words is roughly 800 tokens of regulation text.
    chunk_size_words: int = 600
    chunk_overlap_words: int = 80

    # Retrieval.
    retrieval_top_k: int = 6
    vector_index_name: str = "chunk_vector_index"
    text_index_name: str = "chunk_text_index"

    # LLM. "anthropic" (Claude) or "gemini" call hosted APIs; "fake" is a
    # deterministic offline model used by tests and CI.
    llm_provider: Literal["anthropic", "gemini", "fake"] = "anthropic"
    anthropic_api_key: SecretStr | None = None  # falls back to the SDK's own env lookup
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-flash-latest"
    llm_max_tokens: int = 16000

    # "agents" = LangGraph router/retriever/answerer/citation-checker graph (M5).
    # "simple" = one retrieval + one streamed LLM call (M3); useful as an eval baseline.
    chat_mode: Literal["agents", "simple"] = "agents"

    # Redis features.
    cache_ttl_seconds: int = 24 * 3600
    session_max_turns: int = 6
    session_ttl_seconds: int = 24 * 3600
    rate_limit_per_minute: int = 20

    # Ingestion jobs. "queue" sends jobs to the arq worker through Redis.
    # "background" runs them inside the API process (FastAPI BackgroundTasks):
    # handy for tests and for free hosting tiers that have no worker process.
    ingestion_mode: Literal["queue", "background"] = "queue"
    max_upload_mb: int = 50


@lru_cache
def get_settings() -> Settings:
    """Return one cached Settings instance (call `get_settings.cache_clear()` in tests)."""
    return Settings()
