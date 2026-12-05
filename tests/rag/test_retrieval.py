"""Hybrid retrieval: a vector ranking and a keyword ranking, fused by rank (no Redis needed)."""

from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.retrieval import HybridRetriever, reciprocal_rank_fusion


def chunk(chunk_id: str, **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": chunk_id,
        "corpus": "test",
        "law": "CCyC",
        "article": chunk_id,
        "title": f"Artículo {chunk_id}",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": f"text of {chunk_id}",
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


A, B, C, D = chunk("A"), chunk("B"), chunk("C"), chunk("D")


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("retrieval only embeds the question")

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0]


class FakeIndex:
    def __init__(self, vector_hits: list[LegalChunk], text_hits: list[LegalChunk]) -> None:
        self.vector_hits = vector_hits
        self.text_hits = text_hits
        self.vector_calls: list[tuple[Sequence[float], int]] = []
        self.text_calls: list[tuple[str, int]] = []

    async def vector_search(self, vector: Sequence[float], k: int) -> list[LegalChunk]:
        self.vector_calls.append((vector, k))
        return self.vector_hits

    async def text_search(self, query: str, k: int) -> list[LegalChunk]:
        self.text_calls.append((query, k))
        return self.text_hits


# --- Reciprocal rank fusion -------------------------------------------------------------------


def test_chunks_ranked_high_by_both_searches_come_first() -> None:
    # A and B are top-2 in both rankings (and tie, so id decides); C and D appear in only one.
    fused = reciprocal_rank_fusion([[A, B, C], [B, A, D]])

    assert [r.chunk.id for r in fused][:2] == ["A", "B"]
    assert {r.chunk.id for r in fused} == {"A", "B", "C", "D"}


def test_score_is_the_sum_of_reciprocal_ranks() -> None:
    fused = {r.chunk.id: r.score for r in reciprocal_rank_fusion([[A, B], [B]], k=60)}

    assert fused["A"] == pytest.approx(1 / 61)
    assert fused["B"] == pytest.approx(1 / 62 + 1 / 61)


def test_appearing_in_both_rankings_beats_ranking_first_in_only_one() -> None:
    fused = reciprocal_rank_fusion([[A, B], [C, B]])

    assert fused[0].chunk.id == "B"


def test_ties_are_broken_by_chunk_id_so_results_are_deterministic() -> None:
    fused = reciprocal_rank_fusion([[B], [A]])

    assert [r.chunk.id for r in fused] == ["A", "B"]


def test_fusing_nothing_gives_nothing() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# --- Hybrid retriever -------------------------------------------------------------------------


async def test_search_runs_both_searches_and_fuses_them() -> None:
    index = FakeIndex(vector_hits=[A, B], text_hits=[B, C])
    retriever = HybridRetriever(index, FakeEmbedder(), candidates=7)

    results = await retriever.search("plazo mínimo", k=3)

    assert results[0].chunk.id == "B"
    assert {r.chunk.id for r in results} == {"A", "B", "C"}
    assert index.vector_calls == [([1.0, 0.0], 7)]
    assert index.text_calls == [("plazo mínimo", 7)]


async def test_search_returns_at_most_k_results() -> None:
    index = FakeIndex(vector_hits=[A, B, C], text_hits=[D])
    retriever = HybridRetriever(index, FakeEmbedder())

    assert len(await retriever.search("x", k=2)) == 2


async def test_search_still_works_when_one_search_finds_nothing() -> None:
    index = FakeIndex(vector_hits=[A, B], text_hits=[])
    retriever = HybridRetriever(index, FakeEmbedder())

    results = await retriever.search("palabras que no aparecen", k=5)

    assert [r.chunk.id for r in results] == ["A", "B"]


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
async def test_a_blank_question_is_rejected_before_any_call(blank: str) -> None:
    embedder = FakeEmbedder()
    retriever = HybridRetriever(FakeIndex([A], [A]), embedder)

    with pytest.raises(ValueError, match="question"):
        await retriever.search(blank)

    assert embedder.queries == []


@pytest.mark.parametrize("k", [0, -1])
async def test_k_must_be_positive(k: int) -> None:
    with pytest.raises(ValueError, match="k"):
        await HybridRetriever(FakeIndex([A], [A]), FakeEmbedder()).search("x", k=k)
