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

    # Primary LLM (Google Gemini). Model names are required: no default is baked into the code.
    google_api_key: SecretStr
    model_name: str
    embedding_model: str
    # Size of the stored vectors. The Redis index is created with this size, so changing it
    # means re-indexing. 1536 is a size recommended for gemini-embedding-001.
    embedding_dimensions: int = Field(default=1536, gt=0)

    # Fallback LLMs, tried in order when the primary fails: Mistral, then OpenRouter.
    # A fallback is enabled by setting its API key, and then it needs its model name too.
    mistral_api_key: SecretStr | None = None
    mistral_model_name: str | None = None
    openrouter_api_key: SecretStr | None = None
    openrouter_model_name: str | None = None

    # Provider SDKs retry 2-6 times by default, which delays the switch to the next fallback.
    llm_max_retries: int = Field(default=1, ge=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    # State and persistence
    redis_url: RedisDsn = Field(default=RedisDsn("redis://localhost:6379"))
    # Name of the RediSearch index holding the legal chunks (never hard-coded in the code).
    rag_index_name: str = Field(default="tenant_copilot_legal", min_length=1)
    corpus_dir: Path = ROOT_DIR / "data" / "corpus"  # the legal articles to index
    # Index the corpus when the API starts. Safe on every start: nothing is re-embedded unless
    # the articles or the embedding settings changed (see rag.ingest).
    ingest_on_startup: bool = True

    # Stop conditions that keep the supervisor from looping forever.
    max_supervisor_steps: int = Field(default=6, gt=0)  # routing decisions per run
    max_visits_per_agent: int = Field(default=2, gt=0)  # first pass plus one refinement
    recursion_limit: int = Field(default=30, gt=0)  # LangGraph hard ceiling (safety net)

    # Where approved reports are "published" (the simulated side effect of the approval flow).
    outbox_dir: Path = ROOT_DIR / "outbox"

    # Observability (LangSmith)
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "tenant-copilot"

    @model_validator(mode="after")
    def _require_model_name_for_each_enabled_fallback(self) -> Self:
        if self.mistral_api_key is not None and not self.mistral_model_name:
            raise ValueError("MISTRAL_MODEL_NAME is required when MISTRAL_API_KEY is set")
        if self.openrouter_api_key is not None and not self.openrouter_model_name:
            raise ValueError("OPENROUTER_MODEL_NAME is required when OPENROUTER_API_KEY is set")
        return self

    @model_validator(mode="after")
    def _require_langsmith_key_when_tracing(self) -> Self:
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once on first use."""
    return Settings()
