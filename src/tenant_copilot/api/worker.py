"""Background execution of the graph, keeping the job state in Redis up to date.

Contract: whatever happens inside the graph, a job never stays in `RUNNING`. It ends in DONE,
REJECTED, FAILED or WAITING_APPROVAL, so clients polling `GET /tasks/{id}` always see progress
instead of waiting forever.
"""

import logging
from typing import Any

from langchain_core.tracers.langchain import LangChainTracer
from langgraph.types import Command

from tenant_copilot.graph.builder import initial_state
from tenant_copilot.observability.tracing import run_config
from tenant_copilot.persistence.jobs import JobStatus, JobStore

logger = logging.getLogger(__name__)

MAX_ERROR_CHARS = 500


class InvalidJobState(Exception):
    """The requested transition does not apply to the job's current status."""


class JobRunner:
    """Runs and resumes jobs on a compiled graph. Every failure ends up stored, never raised."""

    def __init__(
        self,
        graph: Any,
        store: JobStore,
        *,
        recursion_limit: int,
        tracer: LangChainTracer | None = None,
    ) -> None:
        self._graph = graph
        self._store = store
        self._recursion_limit = recursion_limit
        self._tracer = tracer

    def _config(self, job_id: str) -> dict[str, Any]:
        # The LangGraph thread id is the job id: it ties the checkpoints to the job.
        return {
            "configurable": {"thread_id": job_id},
            "recursion_limit": self._recursion_limit,
            **run_config(job_id, self._tracer),
        }

    async def run(self, job_id: str, task: str, contract_text: str = "") -> None:
        """Run a new task from the start. Never raises: failures are stored as FAILED."""
        await self._execute(job_id, initial_state(task, contract_text))

    async def claim_resume(self, job_id: str) -> None:
        """Check the job is waiting for approval and reserve the single resume.

        Raises:
            InvalidJobState: if the job is not waiting, or someone else already claimed it.
        """
        job = await self._store.get(job_id)
        if job is None or job.status is not JobStatus.WAITING_APPROVAL:
            raise InvalidJobState(f"Job {job_id} is not waiting for approval")
        if not await self._store.claim_resume(job_id):
            raise InvalidJobState(f"Job {job_id} was already approved or rejected")

    async def resume(self, job_id: str, approved: bool, *, claimed: bool = False) -> None:
        """Resume a paused job with the human decision.

        Pass `claimed=True` when the caller already ran `claim_resume` (the API does, so it can
        answer 409 synchronously before scheduling the background run).

        Raises:
            InvalidJobState: if the job is not waiting for approval.
        """
        if not claimed:
            await self.claim_resume(job_id)
        await self._execute(job_id, Command(resume={"approved": approved}))

    async def _execute(self, job_id: str, payload: Any) -> None:
        await self._store.update(job_id, status=JobStatus.RUNNING)
        try:
            result = await self._graph.ainvoke(payload, self._config(job_id))
            await self._record_outcome(job_id, result)
        except Exception as error:  # any failure must surface as FAILED, never a silent hang
            logger.exception("Job %s failed", job_id)
            message = f"{type(error).__name__}: {error}"[:MAX_ERROR_CHARS]
            await self._store.update(job_id, status=JobStatus.FAILED, error=message)

    async def _record_outcome(self, job_id: str, result: dict[str, Any]) -> None:
        if result.get("__interrupt__"):
            draft = result["__interrupt__"][0].value.get("report", "")
            await self._store.update(job_id, status=JobStatus.WAITING_APPROVAL, draft=draft)
        elif result.get("approved") is False:  # absent on non-critical runs, so those end DONE
            await self._store.update(
                job_id, status=JobStatus.REJECTED, result=result.get("final_answer", "")
            )
        else:
            await self._store.update(
                job_id,
                status=JobStatus.DONE,
                result=result.get("final_answer", ""),
                published_path=result.get("published_path") or None,
            )
