"""The supervisor's LLM proposes a route; deterministic guardrails decide the real one."""

import pytest
from pydantic import ValidationError

from tenant_copilot.graph.routing import Limits, SupervisorDecision, apply_guardrails
from tenant_copilot.graph.state import latest_contribution, merge_visits

LIMITS = Limits(max_steps=6, max_visits_per_agent=2)


def decide(next_: str, instructions: str = "do it") -> SupervisorDecision:
    return SupervisorDecision(reasoning="r", next=next_, instructions=instructions)  # type: ignore[arg-type]


def route(next_: str, *, step: int = 0, visits: dict[str, int] | None = None,
          contributed: set[str] | None = None, instructions: str = "do it"):
    return apply_guardrails(
        decide(next_, instructions),
        step_count=step,
        visits=visits or {},
        contributed=contributed or set(),
        limits=LIMITS,
    )


def test_a_normal_dispatch_keeps_the_instructions() -> None:
    routing = route("researcher")

    assert (routing.next_agent, routing.instructions, routing.note) == ("researcher", "do it", "")


def test_finish_is_rejected_until_both_specialists_contributed() -> None:
    routing = route("FINISH", step=1, visits={"researcher": 1}, contributed={"researcher"})

    assert routing.next_agent == "analyst"
    assert "FINISH rejected" in routing.note
    assert routing.instructions == ""


def test_finish_is_accepted_when_both_specialists_contributed() -> None:
    routing = route(
        "FINISH", step=2, visits={"researcher": 1, "analyst": 1}, contributed={"researcher", "analyst"}
    )

    assert routing.next_agent == "synthesizer"


def test_the_analyst_is_blocked_before_any_research() -> None:
    routing = route("analyst")

    assert routing.next_agent == "researcher"
    assert routing.instructions == ""
    assert "nothing to analyze" in routing.note


def test_the_step_budget_goes_straight_to_synthesis() -> None:
    routing = route("researcher", step=6)

    assert routing.next_agent == "synthesizer"
    assert "budget" in routing.note


def test_a_specialist_at_its_refinement_limit_is_not_activated_again() -> None:
    routing = route(
        "researcher",
        step=3,
        visits={"researcher": 2, "analyst": 1},
        contributed={"researcher", "analyst"},
    )

    assert routing.next_agent == "synthesizer"
    assert "refinement limit" in routing.note


def test_a_capped_specialist_hands_over_to_one_that_has_not_contributed() -> None:
    routing = route("researcher", step=2, visits={"researcher": 2}, contributed={"researcher"})

    assert routing.next_agent == "analyst"


def test_the_limits_come_from_the_caller_not_from_globals() -> None:
    tight = Limits(max_steps=1, max_visits_per_agent=1)

    routing = apply_guardrails(
        decide("researcher"), step_count=1, visits={}, contributed=set(), limits=tight
    )

    assert routing.next_agent == "synthesizer"


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        Limits(max_steps=0, max_visits_per_agent=1)
    with pytest.raises(ValueError, match="max_visits_per_agent"):
        Limits(max_steps=1, max_visits_per_agent=0)


def test_an_unknown_specialist_is_rejected_by_the_decision_schema() -> None:
    with pytest.raises(ValidationError):
        SupervisorDecision(reasoning="r", next="hacker", instructions="")  # type: ignore[arg-type]


# --- State helpers ----------------------------------------------------------------------------


def test_visit_counters_merge_and_the_newer_value_wins() -> None:
    assert merge_visits({"researcher": 1}, {"researcher": 2, "analyst": 1}) == {
        "researcher": 2,
        "analyst": 1,
    }
    assert merge_visits(None, None) == {}


def test_latest_contribution_returns_the_most_recent_of_that_agent() -> None:
    state = {
        "contributions": [
            {"agent": "researcher", "step": 1, "instruction": "a", "output": "first"},
            {"agent": "analyst", "step": 2, "instruction": "b", "output": "x"},
            {"agent": "researcher", "step": 3, "instruction": "c", "output": "second"},
        ]
    }

    assert latest_contribution(state, "researcher")["output"] == "second"  # type: ignore[arg-type]
    assert latest_contribution({"contributions": []}, "analyst") is None  # type: ignore[arg-type]


def out_of_scope(*, step: int = 0, contributed: set[str] | None = None):
    decision_ = SupervisorDecision(
        reasoning="r", next="FINISH", instructions="", in_scope=False
    )
    return apply_guardrails(
        decision_, step_count=step, visits={}, contributed=contributed or set(), limits=LIMITS
    )


def test_tasks_are_in_scope_by_default() -> None:
    assert decide("researcher").in_scope is True


def test_an_out_of_scope_first_decision_goes_straight_to_the_synthesizer() -> None:
    routing = out_of_scope()

    assert routing.next_agent == "synthesizer"
    assert routing.out_of_scope is True
    assert "out of scope" in routing.note


def test_the_scope_flag_is_ignored_once_work_has_started() -> None:
    routing = out_of_scope(step=1, contributed={"researcher"})

    assert routing.out_of_scope is False
    assert routing.next_agent == "analyst"  # the normal guardrails apply


def test_a_normal_decision_is_not_marked_out_of_scope() -> None:
    assert route("researcher").out_of_scope is False
