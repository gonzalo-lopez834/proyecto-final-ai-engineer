"""Load the legal corpus into the Redis index.

Usage:  python scripts/ingest_corpus.py [--force]

Safe to run repeatedly: if the corpus and embedding settings are unchanged it does nothing.
"""

import argparse
import asyncio
import sys

from tenant_copilot.core.config import ROOT_DIR, get_settings
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.corpus import load_corpus
from tenant_copilot.rag.embeddings import build_embedder
from tenant_copilot.rag.ingest import embedding_signature, ingest_corpus
from tenant_copilot.rag.redis_index import RedisChunkIndex


async def main(force: bool) -> None:
    settings = get_settings()
    chunks = load_corpus(ROOT_DIR / "data" / "corpus")
    redis = create_redis(settings)
    try:
        index = RedisChunkIndex(
            redis, name=settings.rag_index_name, dimensions=settings.embedding_dimensions
        )
        result = await ingest_corpus(
            index,
            build_embedder(settings),
            chunks,
            signature=embedding_signature(settings),
            force=force,
        )
    finally:
        await redis.aclose()

    action = "embedded and indexed" if result.embedded else "already up to date, nothing to do"
    print(f"{result.chunks} articles: {action} (index '{settings.rag_index_name}')")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-embed even if up to date")
    asyncio.run(main(parser.parse_args().force))
