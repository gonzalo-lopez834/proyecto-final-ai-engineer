"""LangSmith tracing, built explicitly so nothing is ever sent without redaction.

Instead of the global `LANGSMITH_TRACING` switch (whose default client sends everything), the
app creates its own tracer with a client that masks personal data, and attaches it to each run
through the config. Tracing is opt-in via `Settings.langsmith_tracing`.
"""

import logging
import os
from typing import Any

from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client
from langsmith import utils as langsmith_utils

from tenant_copilot.core.config import Settings
from tenant_copilot.observability.redaction import redact_pii

logger = logging.getLogger(__name__)

# Environment switches that turn on LangChain's default, unredacted tracing client.
GLOBAL_TRACING_FLAGS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)
RUN_NAME = "tenant-copilot-job"
TAGS = ["tenant-copilot"]


def _switch_off_global_tracing() -> None:
    """Remove the flags that enable LangChain's own unredacted tracing.

    `LANGSMITH_TRACING` is also what enables our redacting tracer through `Settings`. With
    docker compose's `env_file` every `.env` line becomes a real environment variable, so the
    same flag would make LangChain send a second, unmasked copy of every trace. Settings has
    already been read by now, so removing the variables only affects LangChain.
    """
    removed = [flag for flag in GLOBAL_TRACING_FLAGS if os.environ.pop(flag, None) is not None]
    if removed:
        langsmith_utils.get_env_var.cache_clear()  # langsmith caches what it read from the env
        logger.info("Switched off global LangChain tracing (%s); using the redacting tracer.",
                    ", ".join(removed))


def build_tracer(settings: Settings) -> LangChainTracer | None:
    """The redacting tracer, or None when tracing is disabled."""
    _switch_off_global_tracing()
    if not settings.langsmith_tracing:
        return None
    assert settings.langsmith_api_key is not None  # guaranteed by Settings validation
    client = Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        hide_inputs=redact_pii,
        hide_outputs=redact_pii,
    )
    return LangChainTracer(project_name=settings.langsmith_project, client=client)


def run_config(job_id: str, tracer: LangChainTracer | None) -> dict[str, Any]:
    """Run metadata so each job's trace can be found by `job_id` in the dashboard."""
    config: dict[str, Any] = {
        "run_name": RUN_NAME,
        "tags": list(TAGS),
        "metadata": {"job_id": job_id},
    }
    if tracer is not None:
        config["callbacks"] = [tracer]
    return config


def flush_traces(tracer: LangChainTracer | None) -> None:
    """Block until pending traces are uploaded (LangSmith sends them from a background thread)."""
    if tracer is not None:
        tracer.client.flush()
