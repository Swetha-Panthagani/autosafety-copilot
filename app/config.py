"""Application settings.

All configuration comes from environment variables (or a local `.env` file),
validated by Pydantic. Nothing else in the code reads `os.environ` directly.
"""

from functools import lru_cache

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


@lru_cache
def get_settings() -> Settings:
    """Return one cached Settings instance (call `get_settings.cache_clear()` in tests)."""
    return Settings()
