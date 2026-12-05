"""End-to-end topology of the orchestrator with a scripted LLM (no network, no API key)."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import Field

from tenant_copilot.core.llm import LLMStack
from tenant_copilot.domain.models import DISCLAIMER, LegalStatus
from tenant_copilot.graph.builder import build_graph, initial_state
from tenant_copilot.graph.routing import Limits, SupervisorDecision
from tenant_copilot.graph.supervisor import OUT_OF_SCOPE_ANSWER
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.retrieval import RetrievedChunk

LIMITS = Limits(max_steps=6, max_visits_per_agent=2)
FINDINGS = "- [ccyc_locacion:1198] CCyC art. 1198 (vigente): plazo mínimo de dos años"
CONFIG = {"recursion_limit": 30}


class ScriptedLLM(GenericFakeChatModel):
    """Replays scripted chat replies (agents, synthesizer) and supervisor decisions."""

    decisions: list[Any] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedLLM":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        queue = iter(self.decisions)
        return RunnableLambda(lambda _prompt: next(queue))


class FakeRetriever:
    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]:
        chunk = LegalChunk(
            id="ccyc_locacion:1198",
            corpus="ccyc_locacion",
            law="CCyC",
            article="1198",
            title="Artículo 1198",
            status=LegalStatus.IN_FORCE,
            status_detail="vigente",
            text="El plazo mínimo es de dos años.",
            source_url="https://example.org",
            retrieved_on=date(2026, 11, 21),
        )
        return [RetrievedChunk(chunk=chunk, score=1.0)]


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def decision(next_: str, instructions: str = "") -> SupervisorDecision:
    return SupervisorDecision(reasoning="because", next=next_, instructions=instructions)  # type: ignore[arg-type]


def researcher_turn() -> list[AIMessage]:
    return [
        tool_call("search_legal_corpus", {"query": "plazo del contrato"}, "r1"),
        AIMessage(content=FINDINGS),
    ]


def analyst_turn() -> list[AIMessage]:
    return [
        tool_call("calculate_rent_adjustment", {"rent": "100000", "variations": ["0.1"]}, "a1"),
        AIMessage(content="El alquiler ajustado es 110000.00"),
    ]


UNUSED_OUTBOX = Path("outbox-not-used-by-read-only-tests")


def make_graph(llm: ScriptedLLM, outbox_dir: Path = UNUSED_OUTBOX, checkpointer: Any = None):
    return build_graph(
        LLMStack(llm),
        FakeRetriever(),
        limits=LIMITS,
        outbox_dir=outbox_dir,
        checkpointer=checkpointer,
    )


def happy_llm() -> ScriptedLLM:
    return ScriptedLLM(
        messages=iter([*researcher_turn(), *analyst_turn(), AIMessage(content="FINAL")]),
        decisions=[decision("researcher", "find"), decision("analyst", "analyze"), decision("FINISH")],
    )


async def run(llm: ScriptedLLM) -> dict[str, Any]:
    return await make_graph(llm).ainvoke(initial_state("revisá este contrato"), config=CONFIG)


async def visited_nodes(llm: ScriptedLLM) -> list[str]:
    order: list[str] = []
    async for event in make_graph(llm).astream(initial_state("revisá este contrato"), config=CONFIG):
        order.extend(event.keys())
    return order


async def test_happy_path_research_then_analysis_then_finish() -> None:
    assert await visited_nodes(happy_llm()) == [
        "supervisor",
        "researcher",
        "supervisor",
        "analyst",
        "supervisor",
        "synthesizer",
        "gate",
    ]


async def test_the_run_ends_completed_with_attributed_contributions() -> None:
    state = await run(happy_llm())

    assert state["task_completed"] is True
    assert [c["agent"] for c in state["contributions"]] == ["researcher", "analyst"]
    assert state["contributions"][0]["output"] == FINDINGS
    assert state["step_count"] == 3


async def test_the_final_answer_always_ends_with_the_disclaimer() -> None:
    state = await run(happy_llm())

    assert state["final_answer"].startswith("FINAL")
    assert state["final_answer"].endswith(DISCLAIMER)


async def test_a_stubborn_supervisor_cannot_loop_forever() -> None:
    llm = ScriptedLLM(
        messages=iter(
            [*researcher_turn(), *researcher_turn(), *analyst_turn(), AIMessage(content="FINAL")]
        ),
        decisions=[decision("researcher", "again")] * 20,
    )

    state = await run(llm)

    assert state["task_completed"] is True
    assert state["step_count"] <= LIMITS.max_steps
    assert state["visits"]["researcher"] == 2


def early_finish_llm() -> ScriptedLLM:
    return ScriptedLLM(
        messages=iter([*researcher_turn(), *analyst_turn(), AIMessage(content="FINAL")]),
        decisions=[decision("researcher", "find"), decision("FINISH"), decision("FINISH")],
    )


async def test_an_early_finish_is_rejected_and_work_continues() -> None:
    state = await run(early_finish_llm())

    assert [c["agent"] for c in state["contributions"]] == ["researcher", "analyst"]
    assert state["task_completed"] is True


async def test_the_guardrail_reason_is_recorded_in_the_state() -> None:
    reasons: list[str] = []
    async for event in make_graph(early_finish_llm()).astream(
        initial_state("revisá este contrato"), config=CONFIG
    ):
        if "supervisor" in event:
            reasons.append(event["supervisor"]["supervisor_reasoning"])

    assert any("FINISH rejected" in reason for reason in reasons)


def test_the_initial_state_carries_the_task_and_the_contract() -> None:
    state = initial_state("¿Es legal?", contract_text="CLÁUSULA PRIMERA...")

    assert state["task"] == "¿Es legal?"
    assert state["contract_text"] == "CLÁUSULA PRIMERA..."
    assert state["messages"][0].content == "¿Es legal?"
    assert state["contributions"] == [] and state["step_count"] == 0


def test_the_initial_contract_text_defaults_to_empty() -> None:
    assert initial_state("hola")["contract_text"] == ""


def test_the_graph_can_be_drawn_for_the_readme() -> None:
    mermaid = make_graph(happy_llm()).get_graph().draw_mermaid()

    for node in ("supervisor", "researcher", "analyst", "synthesizer"):
        assert node in mermaid


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limits_are_rejected_before_building(limit: int) -> None:
    with pytest.raises(ValueError):
        Limits(max_steps=limit, max_visits_per_agent=1)


async def test_a_critical_task_pauses_after_the_synthesis_and_publishes_on_approval(
    tmp_path,
) -> None:
    graph = make_graph(happy_llm(), outbox_dir=tmp_path, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "job-9"}, **CONFIG}

    paused = await graph.ainvoke(initial_state("Revisá el contrato y publicá el informe"), config)

    (pause,) = paused["__interrupt__"]
    assert pause.value["report"].startswith("FINAL")
    assert list(tmp_path.iterdir()) == []

    done = await graph.ainvoke(Command(resume={"approved": True}), config)

    assert (tmp_path / "job-9.md").read_text(encoding="utf-8") == done["final_answer"]
    assert done["published_path"] == str(tmp_path / "job-9.md")


def llm_answering(final_text: str) -> ScriptedLLM:
    return ScriptedLLM(
        messages=iter([*researcher_turn(), *analyst_turn(), AIMessage(content=final_text)]),
        decisions=[decision("researcher", "find"), decision("analyst", "analyze"), decision("FINISH")],
    )


async def test_a_citation_of_a_retrieved_article_is_accepted() -> None:
    state = await run(llm_answering("El plazo es de dos años [ccyc_locacion:1198]."))

    assert state["source_ids"] == ["ccyc_locacion:1198"]
    assert state["unverified_citations"] == []
    assert "no figuran" not in state["final_answer"]


async def test_a_citation_of_an_article_never_retrieved_is_flagged_in_the_answer() -> None:
    state = await run(
        llm_answering("Plazo [ccyc_locacion:1198] y una multa [ley_inventada:999].")
    )

    assert state["unverified_citations"] == ["ley_inventada:999"]
    assert "no figuran" in state["final_answer"]
    assert "ley_inventada:999" in state["final_answer"]
    assert state["final_answer"].endswith(DISCLAIMER)


def refusing_llm() -> ScriptedLLM:
    # No chat replies are scripted: if any specialist or the synthesizer called the model,
    # the iterator would be exhausted and the run would fail.
    return ScriptedLLM(
        messages=iter([]),
        decisions=[
            SupervisorDecision(reasoning="not about rentals", next="FINISH", in_scope=False)
        ],
    )


async def test_an_out_of_scope_task_is_refused_without_calling_any_specialist() -> None:
    llm = refusing_llm()
    order: list[str] = []
    async for event in make_graph(llm).astream(
        initial_state("¿Cuál es la capital de Francia?"), config=CONFIG
    ):
        order.extend(event.keys())

    assert order == ["supervisor", "synthesizer", "gate"]


async def test_the_refusal_is_deterministic_and_carries_the_disclaimer() -> None:
    state = await make_graph(refusing_llm()).ainvoke(
        initial_state("¿Cuál es la capital de Francia?"), config=CONFIG
    )

    assert state["out_of_scope"] is True
    assert state["task_completed"] is True
    assert state["final_answer"] == f"{OUT_OF_SCOPE_ANSWER}\n\n{DISCLAIMER}"
    assert state["source_ids"] == []
