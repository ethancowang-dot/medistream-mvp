"""Application configuration using pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    LLM Provider Selection:
        Set LLM_PROVIDER=gemini  to use Google Gemini (free tier).
        Set LLM_PROVIDER=openai  to use OpenAI (pay-as-you-go).
    """

    # ── LLM Provider ─────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "gemini"] = "gemini"

    # OpenAI (keep for future use / production)
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Gemini (free tier — default)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "postgresql://medistream:medistream@localhost:5432/medistream"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_host: str = "localhost"
    chroma_port: int = 8100
    chroma_collection: str = "clinical_notes"

    # ── Phoenix Observability ─────────────────────────────────────────────────
    phoenix_port: int = 6006

    # ── App ───────────────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
