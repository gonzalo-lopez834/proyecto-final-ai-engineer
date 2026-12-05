"""Compare retrieval strategies on the golden set: vector only, keywords only, and hybrid.

Usage:  python scripts/evaluate_retrieval.py [--k 5]

Needs the corpus indexed first (python scripts/ingest_corpus.py).
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence

from tenant_copilot.core.config import ROOT_DIR, get_settings
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.embeddings import Embedder, build_embedder
from tenant_copilot.rag.evaluation import EvaluationReport, evaluate, load_golden_set
from tenant_copilot.rag.redis_index import RedisChunkIndex
from tenant_copilot.rag.retrieval import HybridRetriever

GOLDEN_SET = ROOT_DIR / "data" / "eval" / "golden_set.json"


class CachingEmbedder:
    """Remembers question vectors so each strategy does not pay for the same API call again."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._inner.embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = await self._inner.embed_query(text)
        return self._cache[text]


async def main(k: int) -> None:
    settings = get_settings()
    cases = load_golden_set(GOLDEN_SET)
    redis = create_redis(settings)
    try:
        index = RedisChunkIndex(
            redis, name=settings.rag_index_name, dimensions=settings.embedding_dimensions
        )
        if await index.count() == 0:
            sys.exit("The index is empty. Run: python scripts/ingest_corpus.py")
        embedder = CachingEmbedder(build_embedder(settings))
        hybrid = HybridRetriever(index, embedder)

        async def by_meaning(question: str, k: int) -> list[str]:
            vector = await embedder.embed_query(question)
            return [chunk.id for chunk in await index.vector_search(vector, k)]

        async def by_words(question: str, k: int) -> list[str]:
            return [chunk.id for chunk in await index.text_search(question, k)]

        async def by_both(question: str, k: int) -> list[str]:
            return [hit.chunk.id for hit in await hybrid.search(question, k)]

        reports = {
            "vector only": await evaluate(by_meaning, cases, k),
            "keywords only": await evaluate(by_words, cases, k),
            "hybrid (RRF)": await evaluate(by_both, cases, k),
        }
    finally:
        await redis.aclose()

    print(f"{len(cases)} questions, k={k}\n")
    print(f"{'strategy':<15} {'hit rate':>9} {'recall':>8} {'precision':>10} {'MRR':>6}")
    for name, report in reports.items():
        print(
            f"{name:<15} {report.hit_rate:>9.2f} {report.recall:>8.2f} "
            f"{report.precision:>10.2f} {report.mrr:>6.2f}"
        )
    print_misses("hybrid (RRF)", reports["hybrid (RRF)"])


def print_misses(name: str, report: EvaluationReport) -> None:
    misses = [result for result in report.cases if not result.hit]
    print(f"\n{name}: {len(misses)} question(s) with no relevant article in the top {report.k}")
    for result in misses:
        print(f"  - {result.question}\n      expected {result.relevant_ids}")
        print(f"      got      {result.retrieved_ids}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5, help="how many results to consider")
    asyncio.run(main(parser.parse_args().k))
