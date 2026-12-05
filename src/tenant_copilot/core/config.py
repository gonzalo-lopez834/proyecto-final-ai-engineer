"""Typed application settings, loaded from environment variables (and a local .env file).

Nothing environment-specific is hard-coded here: model names, keys and URLs come from the
environment, and a missing required value stops the application at startup with a clear error.
"""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, RedisDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR: Path = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime configuration. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # the .env may hold variables used by other components
    )

    # LLM (Google Gemini). Model names are required: no default is baked into the code.
    google_api_key: SecretStr
    model_name: str
    embedding_model: str

    # State and persistence
    redis_url: RedisDsn = Field(default=RedisDsn("redis://localhost:6379"))

    # Observability (LangSmith)
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "tenant-copilot"

    @model_validator(mode="after")
    def _require_langsmith_key_when_tracing(self) -> Self:
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once on first use."""
    return Settings()
