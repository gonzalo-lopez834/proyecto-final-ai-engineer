"""Pause/resume behaviour of the human-approval flow, without any LLM."""

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from tenant_copilot.graph.hitl import attach_hitl
from tenant_copilot.graph.state import OrchestratorState


def build(outbox_dir):
    """Minimal graph: a fake synthesizer followed by the real HITL nodes."""

    async def synthesizer(state: OrchestratorState) -> dict[str, Any]:
        return {"final_answer": f"report for: {state['task']}"}

    builder = StateGraph(OrchestratorState)
    builder.add_node("synthesizer", synthesizer)
    builder.add_edge(START, "synthesizer")
    attach_hitl(builder, after="synthesizer", outbox_dir=outbox_dir)
    return builder.compile(checkpointer=InMemorySaver())


def config(job_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": job_id}}


async def test_a_read_only_task_finishes_without_pausing(tmp_path) -> None:
    graph = build(tmp_path)

    result = await graph.ainvoke({"task": "Revisá el contrato"}, config("job-1"))

    assert "__interrupt__" not in result
    assert result["critical"] is False
    assert list(tmp_path.iterdir()) == []


async def test_a_critical_task_pauses_before_the_side_effect(tmp_path) -> None:
    graph = build(tmp_path)

    result = await graph.ainvoke({"task": "Revisá y publicá el informe"}, config("job-2"))

    (pause,) = result["__interrupt__"]
    assert pause.value["report"] == "report for: Revisá y publicá el informe"
    assert list(tmp_path.iterdir()) == []  # nothing published yet
    assert (await graph.aget_state(config("job-2"))).next == ("approval",)


async def test_approval_resumes_and_publishes(tmp_path) -> None:
    graph = build(tmp_path)
    await graph.ainvoke({"task": "Revisá y publicá el informe"}, config("job-3"))

    result = await graph.ainvoke(Command(resume={"approved": True}), config("job-3"))

    assert result["approved"] is True
    assert (tmp_path / "job-3.md").read_text(encoding="utf-8") == result["final_answer"]
    assert result["published_path"] == str(tmp_path / "job-3.md")


async def test_rejection_ends_the_run_without_publishing(tmp_path) -> None:
    graph = build(tmp_path)
    await graph.ainvoke({"task": "Revisá y publicá el informe"}, config("job-4"))

    result = await graph.ainvoke(Command(resume={"approved": False}), config("job-4"))

    assert result["approved"] is False
    assert "published_path" not in result
    assert list(tmp_path.iterdir()) == []


async def test_a_plain_boolean_decision_is_accepted_too(tmp_path) -> None:
    graph = build(tmp_path)
    await graph.ainvoke({"task": "Revisá y publicá el informe"}, config("job-5"))

    result = await graph.ainvoke(Command(resume=True), config("job-5"))

    assert result["approved"] is True


async def test_a_paused_run_survives_a_new_graph_instance_with_the_same_checkpointer(
    tmp_path,
) -> None:
    """The pause lives in the checkpointer, not in process memory."""
    saver = InMemorySaver()

    async def synthesizer(state: OrchestratorState) -> dict[str, Any]:
        return {"final_answer": "report"}

    def compiled() -> Any:
        builder = StateGraph(OrchestratorState)
        builder.add_node("synthesizer", synthesizer)
        builder.add_edge(START, "synthesizer")
        attach_hitl(builder, after="synthesizer", outbox_dir=tmp_path)
        return builder.compile(checkpointer=saver)

    await compiled().ainvoke({"task": "publicá el informe"}, config("job-6"))
    result = await compiled().ainvoke(Command(resume={"approved": True}), config("job-6"))

    assert (tmp_path / "job-6.md").read_text(encoding="utf-8") == "report"
    assert result["approved"] is True
