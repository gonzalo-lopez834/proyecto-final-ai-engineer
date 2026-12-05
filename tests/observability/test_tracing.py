"""Tracing is opt-in, always redacted, and every run can be found by its job id."""

import os
from typing import Any

import pytest
from langsmith import utils as langsmith_utils
from langchain_core.tracers.langchain import LangChainTracer

from tenant_copilot.core.config import Settings
from tenant_copilot.observability import tracing
from tenant_copilot.observability.redaction import redact_pii
from tenant_copilot.observability.tracing import build_tracer, run_config


class FakeClient:
    """Records how the LangSmith client is built; never touches the network."""

    instances: list["FakeClient"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        FakeClient.instances.append(self)

    def flush(self) -> None:
        pass


@pytest.fixture(autouse=True)
def fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClient.instances.clear()
    monkeypatch.setattr(tracing, "Client", FakeClient)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)


def settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "google_api_key": "g",
        "model_name": "m",
        "embedding_model": "e",
        "langsmith_project": "proj-test",
    }
    return Settings(_env_file=None, **(base | overrides))


def test_tracing_is_off_by_default() -> None:
    assert build_tracer(settings()) is None
    assert FakeClient.instances == []


def test_an_enabled_tracer_uses_the_configured_project() -> None:
    tracer = build_tracer(settings(langsmith_tracing=True, langsmith_api_key="ls-key"))

    assert isinstance(tracer, LangChainTracer)
    assert tracer.project_name == "proj-test"


def test_the_client_masks_personal_data_in_inputs_and_outputs() -> None:
    build_tracer(settings(langsmith_tracing=True, langsmith_api_key="ls-key"))

    (client,) = FakeClient.instances
    assert client.kwargs["hide_inputs"] is redact_pii
    assert client.kwargs["hide_outputs"] is redact_pii
    assert client.kwargs["api_key"] == "ls-key"


def test_run_config_identifies_the_run_by_job_id() -> None:
    config = run_config("job-123", tracer=None)

    assert config["run_name"] == "tenant-copilot-job"
    assert config["metadata"] == {"job_id": "job-123"}
    assert "tenant-copilot" in config["tags"]
    assert "callbacks" not in config


def test_run_config_attaches_the_tracer_when_there_is_one() -> None:
    tracer = build_tracer(settings(langsmith_tracing=True, langsmith_api_key="ls-key"))

    config = run_config("job-1", tracer=tracer)

    assert config["callbacks"] == [tracer]


@pytest.mark.parametrize("flag", ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"])
def test_a_global_tracing_flag_is_switched_off_because_its_client_would_not_redact(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    # docker compose's env_file turns every .env line into a real environment variable, so the
    # flag that enables our own tracer would also enable LangChain's unredacted default one.
    monkeypatch.setenv(flag, "true")

    build_tracer(settings(langsmith_tracing=True, langsmith_api_key="ls-key"))

    assert flag not in os.environ
    assert not langsmith_utils.tracing_is_enabled()


def test_the_global_flag_is_also_switched_off_when_our_tracing_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disabled = settings()  # built first: Settings itself reads the same variable
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    assert build_tracer(disabled) is None
    assert "LANGSMITH_TRACING" not in os.environ


def test_flush_sends_pending_traces() -> None:
    flushed: list[bool] = []

    class Flushable:
        def flush(self) -> None:
            flushed.append(True)

    class Tracer:
        client = Flushable()

    tracing.flush_traces(Tracer())  # type: ignore[arg-type]
    tracing.flush_traces(None)  # no tracer: nothing to do, must not fail

    assert flushed == [True]
