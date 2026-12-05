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

from tenant_copilot.core.config import Settings
from tenant_copilot.observability.redaction import redact_pii

logger = logging.getLogger(__name__)

RUN_NAME = "tenant-copilot-job"
TAGS = ["tenant-copilot"]


def build_tracer(settings: Settings) -> LangChainTracer | None:
    """The redacting tracer, or None when tracing is disabled."""
    if not settings.langsmith_tracing:
        return None
    if os.environ.get("LANGSMITH_TRACING", "").strip().lower() == "true":
        logger.warning(
            "LANGSMITH_TRACING=true is set in the environment: LangChain will also send "
            "UNREDACTED traces through its default client. Unset it and use Settings only."
        )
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
