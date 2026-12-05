"""Supervisor routing: the LLM proposes, deterministic guardrails dispose.

An LLM cannot be trusted to respect stop conditions, so the rules that prevent an endless
supervisor loop live in plain code that is easy to test.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from tenant_copilot.graph.state import SPECIALISTS, NextNode


class SupervisorDecision(BaseModel):
    """Structured routing decision produced by the supervisor LLM."""

    reasoning: str = Field(description="Brief rubric-based justification of the decision.")
    next: Literal["researcher", "analyst", "FINISH"] = Field(
        description="Specialist that must act next, or FINISH when the rubric is satisfied."
    )
    instructions: str = Field(
        default="",
        description="Self-contained instruction for the chosen specialist. Empty on FINISH.",
    )
    in_scope: bool = Field(
        default=True,
        description=(
            "False only when the task has nothing to do with Argentine housing rentals or "
            "rental law (for example general trivia). Judge it on the first decision."
        ),
    )


@dataclass(frozen=True)
class Limits:
    """Orchestration budgets, supplied from configuration."""

    max_steps: int  # maximum supervisor decisions per run
    max_visits_per_agent: int  # first pass plus refinements

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.max_visits_per_agent <= 0:
            raise ValueError("max_visits_per_agent must be positive")


@dataclass(frozen=True)
class Routing:
    """Final routing after the deterministic guardrails have been applied."""

    next_agent: NextNode
    instructions: str
    note: str = ""
    out_of_scope: bool = False


def apply_guardrails(
    decision: SupervisorDecision,
    *,
    step_count: int,
    visits: dict[str, int],
    contributed: set[str],
    limits: Limits,
) -> Routing:
    """Enforce the stop conditions the LLM cannot be trusted to respect.

    - Scope: an out-of-scope verdict is honoured only on the first decision (nothing researched
      yet) and ends the run with a refusal; later in the run it is ignored.
    - Step budget: once `max_steps` decisions were taken, go straight to synthesis.
    - Both domains required: FINISH is rejected until researcher AND analyst contributed.
    - Dependency: the analyst never runs before the researcher produced something.
    - Refinement cap: a specialist is activated at most `max_visits_per_agent` times.
    """
    if not decision.in_scope and step_count == 0 and not contributed:
        return Routing("synthesizer", "", "task out of scope", out_of_scope=True)

    if step_count >= limits.max_steps:
        return Routing("synthesizer", "", f"step budget of {limits.max_steps} exhausted")

    requested: NextNode = "synthesizer" if decision.next == "FINISH" else decision.next
    instructions = decision.instructions
    note = ""

    def reroute(target: NextNode, why: str) -> None:
        nonlocal requested, instructions, note
        requested, instructions, note = target, "", why

    if requested == "synthesizer":
        missing = [agent for agent in SPECIALISTS if agent not in contributed]
        if missing:
            reroute(missing[0], f"FINISH rejected: no contribution from {missing[0]} yet")
    elif requested == "analyst" and "researcher" not in contributed:
        reroute("researcher", "analyst blocked: nothing to analyze yet")

    if requested != "synthesizer" and visits.get(requested, 0) >= limits.max_visits_per_agent:
        pending = [
            agent
            for agent in SPECIALISTS
            if agent not in contributed and visits.get(agent, 0) < limits.max_visits_per_agent
        ]
        if pending:
            reroute(pending[0], f"{requested} reached its refinement limit")
        else:
            reroute("synthesizer", f"{requested} reached its refinement limit")

    return Routing(requested, instructions, note)
