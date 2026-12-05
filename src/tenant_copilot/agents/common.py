"""Helpers shared by the specialist agents."""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from tenant_copilot.graph.state import Contribution, OrchestratorState, SpecialistName

ContextBuilder = Callable[[OrchestratorState], str]
SourceCollector = Callable[[list[BaseMessage]], list[str]]
SpecialistNode = Callable[[OrchestratorState, RunnableConfig], Awaitable[dict[str, Any]]]
MAX_CONTEXT_CHARS = 6000


def clip(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    """Truncate `text` to `limit` characters, marking the cut."""
    return text if len(text) <= limit else text[:limit] + "\n[...truncated...]"


def make_specialist_node(
    name: SpecialistName,
    agent: CompiledStateGraph,
    build_context: ContextBuilder,
    collect_sources: SourceCollector | None = None,
) -> SpecialistNode:
    """Wrap a ReAct agent as an async graph node with an isolated context.

    The agent never sees the shared message history. It receives only the supervisor's
    instruction (falling back to the original task) plus the context produced by
    `build_context`. Its result is stored as a tagged `Contribution` so provenance is never lost.
    `collect_sources` lets a specialist report which sources its tools really returned.
    """

    async def node(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
        # `config` carries the trace context (callbacks, tags, metadata). It must be forwarded,
        # or the sub-agent's steps are traced as separate root runs.
        instruction = state.get("instructions") or state["task"]
        context = build_context(state)
        prompt = f"TASK FOR YOU:\n{instruction}"
        if context:
            prompt += f"\n\nCONTEXT YOU MAY USE:\n{context}"
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]}, config)
        output = result["messages"][-1].text.strip()
        contribution: Contribution = {
            "agent": name,
            "step": state.get("step_count", 0),
            "instruction": instruction,
            "output": output,
        }
        update: dict[str, Any] = {
            "contributions": [contribution],
            "messages": [AIMessage(content=output, name=name)],
        }
        if collect_sources is not None:
            update["source_ids"] = collect_sources(result["messages"])
        return update

    node.__name__ = f"{name}_node"
    return node
