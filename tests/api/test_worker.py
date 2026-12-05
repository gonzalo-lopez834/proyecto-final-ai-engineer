"""Job lifecycle: every run ends in a terminal or waiting state, never stuck in RUNNING."""

from types import SimpleNamespace
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis

from tenant_copilot.api.worker import InvalidJobState, JobRunner
from tenant_copilot.persistence.jobs import JobStatus, JobStore


class FakeGraph:
    """Stands in for the compiled graph: returns a result or raises an error."""

    def __init__(self, result: dict[str, Any] | None = None, error: Exception | None = None):
        self.result, self.error = result, error
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.on_call = None

    async def ainvoke(self, payload: Any, config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((payload, config))
        if self.on_call:
            await self.on_call()
        if self.error:
            raise self.error
        return self.result or {}


@pytest.fixture
def store() -> JobStore:
    return JobStore(FakeAsyncRedis(decode_responses=True))


def runner(graph: FakeGraph, store: JobStore, recursion_limit: int = 30) -> JobRunner:
    return JobRunner(graph, store, recursion_limit=recursion_limit)


async def status_of(store: JobStore, job_id: str) -> JobStatus:
    job = await store.get(job_id)
    assert job is not None
    return job.status


async def test_a_successful_run_ends_done_with_the_answer(store: JobStore) -> None:
    job_id = await store.create("t")
    graph = FakeGraph(result={"final_answer": "the answer"})

    await runner(graph, store).run(job_id, "t")

    job = await store.get(job_id)
    assert job is not None
    assert (job.status, job.result) == (JobStatus.DONE, "the answer")


async def test_the_thread_id_is_the_job_id_and_limits_come_from_the_runner(
    store: JobStore,
) -> None:
    job_id = await store.create("t")
    graph = FakeGraph(result={"final_answer": "x"})

    await runner(graph, store, recursion_limit=12).run(job_id, "t")

    ((_, config),) = graph.calls
    assert config["configurable"]["thread_id"] == job_id
    assert config["recursion_limit"] == 12


async def test_the_graph_receives_the_task_and_the_contract(store: JobStore) -> None:
    job_id = await store.create("t")
    graph = FakeGraph(result={"final_answer": "x"})

    await runner(graph, store).run(job_id, "¿Es legal?", contract_text="CLÁUSULA PRIMERA")

    ((payload, _),) = graph.calls
    assert payload["task"] == "¿Es legal?"
    assert payload["contract_text"] == "CLÁUSULA PRIMERA"


async def test_the_job_is_running_while_the_graph_executes(store: JobStore) -> None:
    job_id = await store.create("t")
    graph = FakeGraph(result={"final_answer": "x"})
    seen: list[JobStatus] = []

    async def observe() -> None:
        seen.append(await status_of(store, job_id))

    graph.on_call = observe
    await runner(graph, store).run(job_id, "t")

    assert seen == [JobStatus.RUNNING]


async def test_an_interrupt_leaves_the_job_waiting_for_approval(store: JobStore) -> None:
    job_id = await store.create("t")
    pause = SimpleNamespace(value={"action": "publish_report", "report": "draft text"})

    await runner(FakeGraph(result={"__interrupt__": [pause]}), store).run(job_id, "t")

    job = await store.get(job_id)
    assert job is not None
    assert (job.status, job.draft) == (JobStatus.WAITING_APPROVAL, "draft text")


async def test_an_exception_marks_the_job_failed_and_is_not_raised(store: JobStore) -> None:
    job_id = await store.create("t")

    await runner(FakeGraph(error=RuntimeError("llm exploded")), store).run(job_id, "t")

    job = await store.get(job_id)
    assert job is not None
    assert job.status is JobStatus.FAILED
    assert job.error is not None and "llm exploded" in job.error


async def waiting_job(store: JobStore) -> str:
    job_id = await store.create("t")
    await store.update(job_id, status=JobStatus.WAITING_APPROVAL, draft="draft")
    return job_id


async def test_an_approved_resume_ends_done_with_the_published_path(store: JobStore) -> None:
    job_id = await waiting_job(store)
    graph = FakeGraph(
        result={"final_answer": "final", "approved": True, "published_path": "outbox/x.md"}
    )

    await runner(graph, store).resume(job_id, True)

    job = await store.get(job_id)
    assert job is not None
    assert (job.status, job.published_path) == (JobStatus.DONE, "outbox/x.md")
    ((payload, _),) = graph.calls
    assert payload.resume == {"approved": True}


async def test_a_rejected_resume_ends_rejected(store: JobStore) -> None:
    job_id = await waiting_job(store)
    graph = FakeGraph(result={"final_answer": "final", "approved": False})

    await runner(graph, store).resume(job_id, False)

    assert await status_of(store, job_id) is JobStatus.REJECTED


async def test_a_failure_while_resuming_marks_the_job_failed(store: JobStore) -> None:
    job_id = await waiting_job(store)

    await runner(FakeGraph(error=RuntimeError("redis down")), store).resume(job_id, True)

    job = await store.get(job_id)
    assert job is not None
    assert job.status is JobStatus.FAILED
    assert job.error is not None and "redis down" in job.error


@pytest.mark.parametrize("status", [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.DONE])
async def test_resume_requires_a_job_waiting_for_approval(
    store: JobStore, status: JobStatus
) -> None:
    job_id = await store.create("t")
    await store.update(job_id, status=status)
    graph = FakeGraph(result={})

    with pytest.raises(InvalidJobState):
        await runner(graph, store).resume(job_id, True)

    assert graph.calls == []


async def test_resuming_an_unknown_job_is_invalid(store: JobStore) -> None:
    with pytest.raises(InvalidJobState):
        await runner(FakeGraph(), store).resume("nope", True)


async def test_a_second_resume_of_the_same_job_is_refused(store: JobStore) -> None:
    job_id = await waiting_job(store)
    graph = FakeGraph(result={"final_answer": "f", "approved": True})
    job_runner = runner(graph, store)

    await job_runner.resume(job_id, True)
    await store.update(job_id, status=JobStatus.WAITING_APPROVAL)  # even if it looks paused again

    with pytest.raises(InvalidJobState, match="already"):
        await job_runner.resume(job_id, True)
    assert len(graph.calls) == 1


async def test_every_run_is_tagged_with_its_job_id_for_tracing(store: JobStore) -> None:
    job_id = await store.create("t")
    graph = FakeGraph(result={"final_answer": "x"})

    await runner(graph, store).run(job_id, "t")

    ((_, config),) = graph.calls
    assert config["metadata"] == {"job_id": job_id}
    assert config["run_name"] == "tenant-copilot-job"
    assert "callbacks" not in config  # tracing is off unless a tracer is configured


async def test_the_tracer_is_attached_to_runs_and_resumes(store: JobStore) -> None:
    marker = object()
    graph = FakeGraph(result={"final_answer": "x"})
    job_runner = JobRunner(graph, store, recursion_limit=30, tracer=marker)  # type: ignore[arg-type]
    job_id = await store.create("t")
    await job_runner.run(job_id, "t")
    await store.update(job_id, status=JobStatus.WAITING_APPROVAL)

    await job_runner.resume(job_id, True)

    assert [config["callbacks"] for _, config in graph.calls] == [[marker], [marker]]
