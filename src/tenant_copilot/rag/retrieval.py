"""Hybrid retrieval: meaning (vector search) plus exact words (keyword search), fused by rank.

Vector search finds "how long does a lease last" even when the article says "plazo de la
locación"; keyword search finds "artículo 1198" exactly. Neither alone is enough for legal text,
so both run and their rankings are merged with Reciprocal Rank Fusion.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from tenant_copilot.domain.models import DomainModel
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.embeddings import Embedder

# Standard constant from the original RRF paper: damps the influence of very top ranks.
RRF_K = 60
# How many results each search contributes to the fusion. Measured on the golden set (k=5):
# 10 beat 20 (hit rate 1.00 vs 0.96) because deeper keyword matches mostly add noise.
DEFAULT_CANDIDATES = 10


class RetrievedChunk(DomainModel):
    """A chunk returned by retrieval, with its fused relevance score (higher is better)."""

    chunk: LegalChunk
    score: float


class ChunkIndex(Protocol):
    """The two searches the retriever needs; each returns chunks best-first."""

    async def vector_search(self, vector: Sequence[float], k: int) -> list[LegalChunk]: ...

    async def text_search(self, query: str, k: int) -> list[LegalChunk]: ...


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[LegalChunk]], *, k: int = RRF_K
) -> list[RetrievedChunk]:
    """Merge several best-first rankings into one.

    Each chunk scores the sum of 1 / (k + rank) over the rankings it appears in, so a chunk that
    both searches like beats one that only a single search ranks first. It uses ranks, not raw
    scores, because cosine similarity and BM25 are on incomparable scales. Ties are broken by id
    to keep results deterministic.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, LegalChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (k + rank)
            chunks.setdefault(chunk.id, chunk)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [RetrievedChunk(chunk=chunks[chunk_id], score=scores[chunk_id]) for chunk_id in ordered]


@dataclass(frozen=True)
class HybridRetriever:
    """Embeds the question, runs both searches concurrently and fuses the results."""

    index: ChunkIndex
    embedder: Embedder
    candidates: int = DEFAULT_CANDIDATES

    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError("question must not be blank")
        if k <= 0:
            raise ValueError("k must be positive")
        question = question.strip()

        vector = await self.embedder.embed_query(question)
        by_meaning, by_words = await asyncio.gather(
            self.index.vector_search(vector, self.candidates),
            self.index.text_search(question, self.candidates),
        )
        return reciprocal_rank_fusion([by_meaning, by_words])[:k]
