"""Ask a legal question against the indexed corpus: `python scripts/ask.py "¿...?"`."""

import asyncio
import sys

from tenant_copilot.core.config import get_settings
from tenant_copilot.core.llm import build_llm_stack
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.embeddings import build_embedder
from tenant_copilot.rag.qa import LLMAnswer, answer_question
from tenant_copilot.rag.redis_index import RedisChunkIndex
from tenant_copilot.rag.retrieval import HybridRetriever


async def main(questions: list[str]) -> None:
    settings = get_settings()
    redis = await create_redis(settings)
    try:
        index = RedisChunkIndex(
            redis, name=settings.rag_index_name, dimensions=settings.embedding_dimensions
        )
        retriever = HybridRetriever(index, build_embedder(settings))
        llm = build_llm_stack(settings).structured(LLMAnswer)
        for question in questions:
            result = await answer_question(question, retriever, llm)
            print(f"\nP: {question}\nR: {result.answer}")
            for citation in result.citations:
                print(f"   - {citation.law} {citation.article} [{citation.status}]")
            for warning in result.warnings:
                print(f"   ! {warning}")
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
