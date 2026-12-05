"""Retrieval quality metrics: Hit rate, Recall@k, Precision@k and MRR over a golden set."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tenant_copilot.core.config import ROOT_DIR
from tenant_copilot.rag.corpus import load_corpus
from tenant_copilot.rag.evaluation import GoldenCase, evaluate, load_golden_set, score_case

REAL_GOLDEN_SET = ROOT_DIR / "data" / "eval" / "golden_set.json"


def case(*relevant: str, question: str = "q") -> GoldenCase:
    return GoldenCase(question=question, relevant_ids=list(relevant))


# --- One case ---------------------------------------------------------------------------------


def test_a_first_place_hit_scores_perfectly_on_rank() -> None:
    result = score_case(case("a"), ["a", "x", "y"], k=3)

    assert result.hit is True
    assert result.reciprocal_rank == 1.0
    assert result.recall == 1.0
    assert result.precision == pytest.approx(1 / 3)


def test_several_relevant_chunks_are_counted_independently() -> None:
    result = score_case(case("a", "b"), ["x", "a", "y", "b", "z"], k=5)

    assert result.recall == 1.0
    assert result.precision == pytest.approx(2 / 5)
    assert result.reciprocal_rank == pytest.approx(1 / 2)  # first relevant is at rank 2


def test_partial_recall_when_only_some_relevant_chunks_are_found() -> None:
    result = score_case(case("a", "b"), ["a", "x", "y"], k=3)

    assert result.hit is True
    assert result.recall == 0.5


def test_results_beyond_k_are_ignored() -> None:
    result = score_case(case("a"), ["x", "y", "a"], k=2)

    assert result.hit is False
    assert result.recall == 0.0
    assert result.precision == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.retrieved_ids == ["x", "y"]


def test_a_case_needs_at_least_one_relevant_chunk() -> None:
    with pytest.raises(ValidationError, match="relevant_ids"):
        GoldenCase(question="q", relevant_ids=[])


# --- A whole golden set -----------------------------------------------------------------------


async def test_evaluate_averages_every_metric_over_the_cases() -> None:
    answers = {"first": ["a", "x"], "second": ["x", "y"]}

    async def search(question: str, k: int) -> list[str]:
        return answers[question]

    report = await evaluate(
        search, [case("a", question="first"), case("b", question="second")], k=2
    )

    assert report.k == 2
    assert report.hit_rate == 0.5
    assert report.recall == 0.5
    assert report.precision == pytest.approx(0.25)
    assert report.mrr == 0.5
    assert len(report.cases) == 2


async def test_evaluate_asks_the_search_for_exactly_k_results() -> None:
    seen: list[int] = []

    async def search(question: str, k: int) -> list[str]:
        seen.append(k)
        return []

    await evaluate(search, [case("a")], k=7)

    assert seen == [7]


async def test_an_empty_golden_set_is_an_error_not_a_perfect_score() -> None:
    async def search(question: str, k: int) -> list[str]:
        return []

    with pytest.raises(ValueError, match="golden set"):
        await evaluate(search, [], k=5)


# --- Loading ----------------------------------------------------------------------------------


def test_load_golden_set_reads_questions_and_relevant_ids(tmp_path: Path) -> None:
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps([{"question": "¿Cuánto dura?", "relevant_ids": ["a:1"]}]), encoding="utf-8"
    )

    assert load_golden_set(path) == [GoldenCase(question="¿Cuánto dura?", relevant_ids=["a:1"])]


def test_the_real_golden_set_only_points_at_chunks_that_exist() -> None:
    cases = load_golden_set(REAL_GOLDEN_SET)
    known_ids = {chunk.id for chunk in load_corpus(ROOT_DIR / "data" / "corpus")}

    assert len(cases) >= 20
    unknown = {rid for c in cases for rid in c.relevant_ids} - known_ids
    assert unknown == set()
    assert len({c.question for c in cases}) == len(cases)  # no duplicated questions
