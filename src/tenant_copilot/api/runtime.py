"""Production wiring: Redis connections, the graph checkpointer and the compiled graph.

Kept apart from the HTTP layer so the app can be tested with a fake graph and the real wiring
can be exercised on its own.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from langchain_core.tracers.langchain import LangChainTracer
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from redis.asyncio import Redis

from tenant_copilot.core.config import Settings
from tenant_copilot.core.llm import build_llm_stack
from tenant_copilot.graph.builder import build_graph
from tenant_copilot.graph.routing import Limits
from tenant_copilot.observability.tracing import build_tracer, flush_traces
from tenant_copilot.persistence.jobs import JobStore
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.embeddings import build_embedder
from tenant_copilot.rag.ingest import ensure_corpus_indexed
from tenant_copilot.rag.redis_index import RedisChunkIndex
from tenant_copilot.rag.retrieval import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Runtime:
    graph: Any
    store: JobStore
    tracer: LangChainTracer | None


@asynccontextmanager
async def open_runtime(settings: Settings) -> AsyncIterator[Runtime]:
    """Open every connection the app needs and close them on exit.

    The graph's checkpointer lives in Redis, so a paused or interrupted run survives a restart
    of the process: the job id is the checkpoint thread id.
    """
    redis_url = str(settings.redis_url)
    index_redis = await create_redis(settings)  # raw bytes: vectors are binary
    jobs_redis = Redis.from_url(redis_url, decode_responses=True)
    tracer = build_tracer(settings)
    try:
        async with AsyncRedisSaver.from_conn_string(redis_url) as saver:
            await saver.asetup()
            index = RedisChunkIndex(
                index_redis,
                name=settings.rag_index_name,
                dimensions=settings.embedding_dimensions,
            )
            embedder = build_embedder(settings)
            if settings.ingest_on_startup:
                result = await ensure_corpus_indexed(index, embedder, settings)
                logger.info(
                    "Corpus: %d articles, %s",
                    result.chunks,
                    "indexed now" if result.embedded else "already up to date",
                )
            graph = build_graph(
                build_llm_stack(settings),
                HybridRetriever(index, embedder),
                limits=Limits(settings.max_supervisor_steps, settings.max_visits_per_agent),
                outbox_dir=settings.outbox_dir,
                checkpointer=saver,
            )
            yield Runtime(graph=graph, store=JobStore(jobs_redis), tracer=tracer)
    finally:
        # Blocking upload: run it off the event loop so shutdown stays responsive.
        await asyncio.to_thread(flush_traces, tracer)
        await jobs_redis.aclose()
        await index_redis.aclose()
