"""FastAPI app: enqueue tasks, poll their state, approve critical ones.

The endpoints never run the agent. They store a job in Redis, schedule the run as a background
asyncio task and answer immediately, so the event loop stays free for other requests.
"""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from tenant_copilot.api.runtime import open_runtime
from tenant_copilot.api.schemas import ApprovalRequest, HealthResponse, JobAccepted, TaskRequest
from tenant_copilot.api.worker import InvalidJobState, JobRunner
from tenant_copilot.core.config import get_settings
from tenant_copilot.persistence.jobs import Job, JobStatus, JobStore


def _spawn(app: FastAPI, coroutine: Coroutine[Any, Any, None]) -> None:
    """Run `coroutine` in the background, keeping a reference so it is not garbage-collected."""
    task = asyncio.create_task(coroutine)
    app.state.background.add(task)
    task.add_done_callback(app.state.background.discard)


def create_app(
    store: JobStore | None = None, graph: Any | None = None, recursion_limit: int | None = None
) -> FastAPI:
    """Build the app. Tests inject `store` and `graph`; production builds them at startup."""
    injected = store is not None and graph is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if injected:  # state was wired at construction time (see below)
            yield
            return
        settings = get_settings()
        async with open_runtime(settings) as runtime:
            app.state.store = runtime.store
            app.state.runner = JobRunner(
                runtime.graph,
                runtime.store,
                recursion_limit=settings.recursion_limit,
                tracer=runtime.tracer,
            )
            yield

    app = FastAPI(title="Tenant Copilot API", lifespan=lifespan)
    app.state.background = set()
    if injected:
        # httpx's ASGITransport does not run the lifespan, so wire the state right away too.
        assert store is not None
        app.state.store = store
        app.state.runner = JobRunner(graph, store, recursion_limit=recursion_limit or 30)

    @app.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/tasks", status_code=202)
    async def create_task(body: TaskRequest, request: Request) -> JobAccepted:
        state = request.app.state
        job_id = await state.store.create(body.task)
        _spawn(request.app, state.runner.run(job_id, body.task, body.contract_text))
        return JobAccepted(job_id=job_id, status=JobStatus.PENDING)

    @app.get("/tasks/{job_id}", response_model=Job, response_model_exclude_none=True)
    async def get_task(job_id: str, request: Request) -> Job:
        job = await request.app.state.store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/tasks/{job_id}/approve", status_code=202)
    async def approve_task(job_id: str, body: ApprovalRequest, request: Request) -> JobAccepted:
        state = request.app.state
        if await state.store.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        try:
            await state.runner.claim_resume(job_id)
        except InvalidJobState as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        _spawn(request.app, state.runner.resume(job_id, body.approved, claimed=True))
        return JobAccepted(job_id=job_id, status=JobStatus.RUNNING)

    return app


app = create_app()
