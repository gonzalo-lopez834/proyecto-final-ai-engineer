"""Research specialist: finds the applicable legal articles in the indexed corpus."""

from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import ValidationError

from tenant_copilot.agents.common import SpecialistNode, clip, make_specialist_node
from tenant_copilot.core.llm import LLMStack
from tenant_copilot.graph.state import OrchestratorState, latest_contribution
from tenant_copilot.rag.qa import Retriever
from tenant_copilot.tools.legal_search import LegalSearchOutput, make_legal_search_tool

RESEARCH_PROMPT = """You are the Research Specialist of a team that reviews Argentine housing \
rental contracts against current regulation.

Your only job is to FIND the applicable legal articles with your search tool. You never \
interpret a contract, judge compliance or compute amounts: another specialist does that.

Rules:
- Always call search_legal_corpus before answering. Never answer from memory.
- Run one search per legal topic (e.g. duration, deposit, adjustment, early termination) to get \
balanced coverage.
- Report findings as a bullet list. Each bullet MUST include: the article id in square brackets \
(e.g. [ccyc_locacion:1198]), the law and article, its status (in_force, amended or repealed), \
and the relevant text copied verbatim from the tool result.
- Say explicitly when an article is repealed or amended: a repealed rule is not the current law.
- Report only what the tool returned. If a search finds nothing relevant, say so explicitly.
- Answer in the same language as the task."""


def researcher_context(state: OrchestratorState) -> str:
    """On a refinement pass the researcher sees only its own previous output."""
    previous = latest_contribution(state, "researcher")
    if previous is None:
        return ""
    return f"Your previous findings (improve them, do not repeat them):\n{clip(previous['output'])}"


def search_hit_ids(messages: list[BaseMessage]) -> list[str]:
    """Ids of the articles the search tool actually returned during this agent run."""
    ids: list[str] = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != "search_legal_corpus":
            continue
        try:
            output = LegalSearchOutput.model_validate_json(message.text)
        except ValidationError:
            continue
        ids.extend(hit.id for hit in output.hits)
    return list(dict.fromkeys(ids))


def build_research_agent(stack: LLMStack, retriever: Retriever) -> Any:
    """Create the ReAct research agent with its bounded toolset."""
    return create_agent(
        stack.primary,
        tools=[make_legal_search_tool(retriever)],
        system_prompt=RESEARCH_PROMPT,
        middleware=stack.fallback_middleware(),
        name="researcher",
    )


def build_research_node(stack: LLMStack, retriever: Retriever) -> SpecialistNode:
    """Return the `researcher` graph node."""
    return make_specialist_node(
        "researcher",
        build_research_agent(stack, retriever),
        researcher_context,
        collect_sources=search_hit_ids,
    )
