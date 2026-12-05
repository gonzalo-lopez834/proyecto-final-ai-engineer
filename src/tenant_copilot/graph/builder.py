"""Graph assembly: supervisor -> specialists -> supervisor ... -> synthesizer -> END."""

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from tenant_copilot.agents.analyst import build_analyst_node
from tenant_copilot.agents.researcher import build_research_node
from tenant_copilot.core.llm import LLMStack
from tenant_copilot.graph.hitl import attach_hitl
from tenant_copilot.graph.routing import Limits, SupervisorDecision
from tenant_copilot.graph.state import OrchestratorState
from tenant_copilot.graph.supervisor import (
    make_supervisor_node,
    make_synthesizer_node,
    route_from_supervisor,
)
from tenant_copilot.rag.qa import Retriever


def build_graph(
    stack: LLMStack,
    retriever: Retriever,
    *,
    limits: Limits,
    outbox_dir: Path,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Compile the orchestrator graph.

    Args:
        stack: the primary LLM plus its fallbacks, shared by every node.
        retriever: legal search used by the researcher's tool.
        limits: step and refinement budgets that bound the supervisor loop.
        outbox_dir: where an approved report is published.
        checkpointer: persists the state after every node, so a run survives restarts. Required
            for the human-approval pause: `interrupt` cannot resume without it.
    """
    builder = StateGraph(OrchestratorState)
    builder.add_node("supervisor", make_supervisor_node(stack.structured(SupervisorDecision), limits))
    builder.add_node("researcher", build_research_node(stack, retriever))
    builder.add_node("analyst", build_analyst_node(stack))
    builder.add_node("synthesizer", make_synthesizer_node(stack.chat()))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"researcher": "researcher", "analyst": "analyst", "synthesizer": "synthesizer"},
    )
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("analyst", "supervisor")
    # synthesizer -> gate -> [approval (interrupt) -> publish] -> END
    attach_hitl(builder, after="synthesizer", outbox_dir=outbox_dir)
    return builder.compile(checkpointer=checkpointer)


def initial_state(task: str, contract_text: str = "") -> dict[str, Any]:
    """Build the initial state for a user task, with the contract under review if any."""
    return {
        "task": task,
        "contract_text": contract_text,
        "messages": [HumanMessage(content=task)],
        "contributions": [],
        "visits": {},
        "source_ids": [],
        "step_count": 0,
        "out_of_scope": False,
        "task_completed": False,
        "final_answer": "",
    }
