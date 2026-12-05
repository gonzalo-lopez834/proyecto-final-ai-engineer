"""HTTP contract of the API, using a fake graph and an in-memory Redis."""

import asyncio
from types import SimpleNamespace
from typing import Any

from fakeredis import FakeAsyncRedis
from httpx import ASGITransport, AsyncClient

from tenant_copilot.api.app import create_app
from tenant_copilot.persistence.jobs import JobStatus, JobStore


class ScriptedGraph:
    """Returns one scripted outcome per `ainvoke` call (a result dict or an exception)."""

    def __init__(self, *outcomes: dict[str, Any] | Exception) -> None:
        self.outcomes = list(outcomes)
        self.payloads: list[Any] = []
        self.gate: asyncio.Event | None = None  # when set, ainvoke waits for it

    async def ainvoke(self, payload: Any, config: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        if self.gate:
            await self.gate.wait()
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(graph: ScriptedGraph) -> AsyncClient:
    store = JobStore(FakeAsyncRedis(decode_responses=True))
    app = create_app(store=store, graph=graph, recursion_limit=30)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def wait_for(client: AsyncClient, job_id: str, status: JobStatus) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for _ in range(100):
        body = (await client.get(f"/tasks/{job_id}")).json()
        if body["status"] == status:
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(f"job never reached {status}; last body: {body}")


async def test_post_returns_a_job_id_and_the_job_completes() -> None:
    async with make_client(ScriptedGraph({"final_answer": "the answer"})) as client:
        response = await client.post("/tasks", json={"task": "revisar contrato"})

        assert response.status_code == 202
        assert response.json()["status"] == "PENDING"
        body = await wait_for(client, response.json()["job_id"], JobStatus.DONE)
        assert body["result"] == "the answer"
        assert body["task"] == "revisar contrato"


async def test_the_contract_text_reaches_the_graph() -> None:
    graph = ScriptedGraph({"final_answer": "x"})
    async with make_client(graph) as client:
        response = await client.post(
            "/tasks", json={"task": "¿Es legal?", "contract_text": "CLÁUSULA PRIMERA"}
        )
        await wait_for(client, response.json()["job_id"], JobStatus.DONE)

    assert graph.payloads[0]["contract_text"] == "CLÁUSULA PRIMERA"


async def test_post_does_not_wait_for_the_graph() -> None:
    graph = ScriptedGraph({"final_answer": "x"})
    graph.gate = asyncio.Event()  # the graph is blocked until we release it
    async with make_client(graph) as client:
        response = await asyncio.wait_for(client.post("/tasks", json={"task": "t"}), timeout=2)

        job_id = response.json()["job_id"]
        assert (await client.get(f"/tasks/{job_id}")).json()["status"] in {"PENDING", "RUNNING"}
        graph.gate.set()
        await wait_for(client, job_id, JobStatus.DONE)


async def test_invalid_requests_are_rejected_with_422() -> None:
    async with make_client(ScriptedGraph()) as client:
        for body in (
            {"task": "   "},
            {},
            {"task": "x" * 2001},
            {"task": "ok", "contract_text": "x" * 50_001},
            {"task": "ok", "unexpected": "field"},
            {"task": 123},
        ):
            assert (await client.post("/tasks", json=body)).status_code == 422, body


async def test_the_task_is_trimmed() -> None:
    async with make_client(ScriptedGraph({"final_answer": "x"})) as client:
        job_id = (await client.post("/tasks", json={"task": "  hola  "})).json()["job_id"]

        assert (await client.get(f"/tasks/{job_id}")).json()["task"] == "hola"


async def test_an_unknown_job_is_404() -> None:
    async with make_client(ScriptedGraph()) as client:
        assert (await client.get("/tasks/nope")).status_code == 404


async def test_a_graph_failure_is_visible_as_failed() -> None:
    async with make_client(ScriptedGraph(RuntimeError("boom"))) as client:
        job_id = (await client.post("/tasks", json={"task": "t"})).json()["job_id"]

        body = await wait_for(client, job_id, JobStatus.FAILED)

        assert "boom" in body["error"]


async def test_the_job_response_omits_fields_that_do_not_apply_yet() -> None:
    graph = ScriptedGraph({"final_answer": "x"})
    graph.gate = asyncio.Event()
    async with make_client(graph) as client:
        job_id = (await client.post("/tasks", json={"task": "t"})).json()["job_id"]

        body = (await client.get(f"/tasks/{job_id}")).json()

        assert "result" not in body and "error" not in body and "draft" not in body
        graph.gate.set()
        await wait_for(client, job_id, JobStatus.DONE)


async def test_a_critical_task_waits_then_completes_after_approval() -> None:
    pause = SimpleNamespace(value={"action": "publish_report", "report": "draft"})
    graph = ScriptedGraph(
        {"__interrupt__": [pause]},
        {"final_answer": "final", "approved": True, "published_path": "outbox/j.md"},
    )
    async with make_client(graph) as client:
        job_id = (await client.post("/tasks", json={"task": "publicá el informe"})).json()["job_id"]
        waiting = await wait_for(client, job_id, JobStatus.WAITING_APPROVAL)
        assert waiting["draft"] == "draft"

        response = await client.post(f"/tasks/{job_id}/approve", json={"approved": True})

        assert response.status_code == 202
        done = await wait_for(client, job_id, JobStatus.DONE)
        assert done["published_path"] == "outbox/j.md"


async def test_rejection_ends_rejected() -> None:
    pause = SimpleNamespace(value={"report": "draft"})
    graph = ScriptedGraph({"__interrupt__": [pause]}, {"final_answer": "f", "approved": False})
    async with make_client(graph) as client:
        job_id = (await client.post("/tasks", json={"task": "t"})).json()["job_id"]
        await wait_for(client, job_id, JobStatus.WAITING_APPROVAL)

        await client.post(f"/tasks/{job_id}/approve", json={"approved": False})

        await wait_for(client, job_id, JobStatus.REJECTED)


async def test_the_approval_body_must_be_a_boolean_decision() -> None:
    async with make_client(ScriptedGraph()) as client:
        assert (await client.post("/tasks/x/approve", json={})).status_code == 422
        assert (await client.post("/tasks/x/approve", json={"approved": "maybe"})).status_code == 422


async def test_approving_an_unknown_job_is_404() -> None:
    async with make_client(ScriptedGraph()) as client:
        assert (await client.post("/tasks/nope/approve", json={"approved": True})).status_code == 404


async def test_approving_a_job_that_is_not_waiting_is_409() -> None:
    async with make_client(ScriptedGraph({"final_answer": "x"})) as client:
        job_id = (await client.post("/tasks", json={"task": "t"})).json()["job_id"]
        await wait_for(client, job_id, JobStatus.DONE)

        response = await client.post(f"/tasks/{job_id}/approve", json={"approved": True})

        assert response.status_code == 409


async def test_a_double_approval_only_resumes_once() -> None:
    pause = SimpleNamespace(value={"report": "draft"})
    graph = ScriptedGraph({"__interrupt__": [pause]}, {"final_answer": "f", "approved": True})
    async with make_client(graph) as client:
        job_id = (await client.post("/tasks", json={"task": "t"})).json()["job_id"]
        await wait_for(client, job_id, JobStatus.WAITING_APPROVAL)

        responses = await asyncio.gather(
            client.post(f"/tasks/{job_id}/approve", json={"approved": True}),
            client.post(f"/tasks/{job_id}/approve", json={"approved": True}),
        )

        assert sorted(r.status_code for r in responses) == [202, 409]


async def test_health_answers_without_touching_the_graph() -> None:
    async with make_client(ScriptedGraph()) as client:
        response = await client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
