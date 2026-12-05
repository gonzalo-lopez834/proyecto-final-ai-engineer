"""Measure retrieval quality against a golden set of questions with known relevant articles.

Without numbers, "the search works" is an opinion. With a golden set, a change to chunking,
embeddings or fusion is a measured improvement or a measured regression. A question can have
several relevant chunks (the same rule appears in the Código Civil and in the Ministry's plain
language guide), so metrics are defined over sets of relevant ids.
"""

from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path

from pydantic import Field, TypeAdapter, computed_field

from tenant_copilot.domain.models import DomainModel

# A search under test: question and k in, chunk ids out (best first).
SearchFn = Callable[[str, int], Awaitable[list[str]]]


class GoldenCase(DomainModel):
    question: str = Field(min_length=1)
    relevant_ids: list[str] = Field(min_length=1)


class CaseResult(DomainModel):
    question: str
    relevant_ids: list[str]
    retrieved_ids: list[str]
    hit: bool  # at least one relevant chunk is in the top k
    recall: float  # share of the relevant chunks found in the top k
    precision: float  # share of the top k that is relevant
    reciprocal_rank: float  # 1 / rank of the first relevant chunk (0 if none in the top k)


class EvaluationReport(DomainModel):
    k: int
    cases: list[CaseResult]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hit_rate(self) -> float:
        return _mean(1.0 if result.hit else 0.0 for result in self.cases)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def recall(self) -> float:
        return _mean(result.recall for result in self.cases)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def precision(self) -> float:
        return _mean(result.precision for result in self.cases)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mrr(self) -> float:
        """Mean reciprocal rank: how close to the top the first relevant chunk tends to be."""
        return _mean(result.reciprocal_rank for result in self.cases)


def score_case(case: GoldenCase, retrieved_ids: Sequence[str], k: int) -> CaseResult:
    """Score one question. Only the first k retrieved ids count."""
    top = list(retrieved_ids)[:k]
    relevant = set(case.relevant_ids)
    found = relevant & set(top)
    first_rank = next((rank for rank, chunk_id in enumerate(top, 1) if chunk_id in relevant), None)
    return CaseResult(
        question=case.question,
        relevant_ids=case.relevant_ids,
        retrieved_ids=top,
        hit=bool(found),
        recall=len(found) / len(relevant),
        precision=len(found) / k,
        reciprocal_rank=0.0 if first_rank is None else 1 / first_rank,
    )


async def evaluate(search: SearchFn, cases: Sequence[GoldenCase], k: int) -> EvaluationReport:
    """Run every question through `search` and aggregate the metrics."""
    if not cases:
        raise ValueError("the golden set must not be empty")
    results = [score_case(case, await search(case.question, k), k) for case in cases]
    return EvaluationReport(k=k, cases=results)


def load_golden_set(path: Path) -> list[GoldenCase]:
    return TypeAdapter(list[GoldenCase]).validate_json(path.read_text(encoding="utf-8"))


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
