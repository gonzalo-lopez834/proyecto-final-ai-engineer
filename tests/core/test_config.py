"""Settings must come from the environment, fail fast, and never leak secrets."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from tenant_copilot.core.config import ROOT_DIR, Settings, get_settings

REQUIRED = {
    "GOOGLE_API_KEY": "test-google-key",
    "MODEL_NAME": "test-model",
    "EMBEDDING_MODEL": "test-embedding-model",
    "LANGSMITH_TRACING": "false",
}


OPTIONAL = (
    "REDIS_URL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "MISTRAL_API_KEY",
    "MISTRAL_MODEL_NAME",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL_NAME",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT_SECONDS",
    "EMBEDDING_DIMENSIONS",
    "RAG_INDEX_NAME",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start every test with none of the project variables set, and leave no cached settings."""
    for name in (*REQUIRED, *OPTIONAL):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def load(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    for name, value in {**REQUIRED, **overrides}.items():
        monkeypatch.setenv(name, value)
    # _env_file=None: tests must never depend on a developer's real .env
    return Settings(_env_file=None)


def test_reads_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch)

    assert settings.model_name == "test-model"
    assert settings.embedding_model == "test-embedding-model"
    assert settings.google_api_key.get_secret_value() == "test-google-key"


def test_model_name_has_no_hardcoded_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED.items():
        if name != "MODEL_NAME":
            monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match="model_name"):
        Settings(_env_file=None)


def test_missing_google_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED.items():
        if name != "GOOGLE_API_KEY":
            monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match="google_api_key"):
        Settings(_env_file=None)


def test_secrets_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch, LANGSMITH_TRACING="true", LANGSMITH_API_KEY="ls-secret-value")

    text = repr(settings) + str(settings) + settings.model_dump_json()
    assert "test-google-key" not in text
    assert "ls-secret-value" not in text


def test_redis_url_defaults_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch)

    assert str(settings.redis_url).startswith("redis://localhost:6379")


def test_rejects_a_non_redis_url(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="redis_url"):
        load(monkeypatch, REDIS_URL="http://not-redis:6379")


def test_tracing_enabled_requires_langsmith_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY"):
        load(monkeypatch, LANGSMITH_TRACING="true")


def test_tracing_disabled_needs_no_langsmith_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch, LANGSMITH_TRACING="false")

    assert settings.langsmith_tracing is False
    assert settings.langsmith_api_key is None


def test_fallback_providers_are_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch)

    assert settings.mistral_api_key is None
    assert settings.openrouter_api_key is None


def test_mistral_key_requires_a_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="MISTRAL_MODEL_NAME"):
        load(monkeypatch, MISTRAL_API_KEY="mistral-secret")


def test_openrouter_key_requires_a_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="OPENROUTER_MODEL_NAME"):
        load(monkeypatch, OPENROUTER_API_KEY="openrouter-secret")


def test_fallback_secrets_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(
        monkeypatch,
        MISTRAL_API_KEY="mistral-secret",
        MISTRAL_MODEL_NAME="m",
        OPENROUTER_API_KEY="openrouter-secret",
        OPENROUTER_MODEL_NAME="o",
    )

    text = repr(settings) + str(settings) + settings.model_dump_json()
    assert "mistral-secret" not in text
    assert "openrouter-secret" not in text


def test_llm_retries_are_small_by_default_so_fallbacks_kick_in_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load(monkeypatch).llm_max_retries == 1
    assert load(monkeypatch, LLM_MAX_RETRIES="0").llm_max_retries == 0


def test_llm_limits_reject_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="llm_max_retries"):
        load(monkeypatch, LLM_MAX_RETRIES="-1")
    with pytest.raises(ValidationError, match="llm_timeout_seconds"):
        load(monkeypatch, LLM_TIMEOUT_SECONDS="0")


def test_embedding_dimensions_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load(monkeypatch).embedding_dimensions == 1536
    assert load(monkeypatch, EMBEDDING_DIMENSIONS="768").embedding_dimensions == 768

    with pytest.raises(ValidationError, match="embedding_dimensions"):
        load(monkeypatch, EMBEDDING_DIMENSIONS="0")


def test_rag_index_name_comes_from_the_environment_with_a_safe_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load(monkeypatch).rag_index_name == "tenant_copilot_legal"
    assert load(monkeypatch, RAG_INDEX_NAME="other_index").rag_index_name == "other_index"

    with pytest.raises(ValidationError, match="rag_index_name"):
        load(monkeypatch, RAG_INDEX_NAME="")


def test_settings_are_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": None})

    assert get_settings() is get_settings()


def test_orchestration_limits_have_safe_defaults_and_can_be_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = load(monkeypatch)
    assert (defaults.max_supervisor_steps, defaults.max_visits_per_agent) == (6, 2)
    assert defaults.recursion_limit == 30

    custom = load(monkeypatch, MAX_SUPERVISOR_STEPS="4", RECURSION_LIMIT="20")
    assert (custom.max_supervisor_steps, custom.recursion_limit) == (4, 20)


@pytest.mark.parametrize("name", ["MAX_SUPERVISOR_STEPS", "MAX_VISITS_PER_AGENT", "RECURSION_LIMIT"])
def test_orchestration_limits_must_be_positive(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    with pytest.raises(ValidationError):
        load(monkeypatch, **{name: "0"})


def test_the_outbox_directory_is_configurable_with_a_project_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert load(monkeypatch).outbox_dir == ROOT_DIR / "outbox"

    assert load(monkeypatch, OUTBOX_DIR=str(tmp_path)).outbox_dir == tmp_path
