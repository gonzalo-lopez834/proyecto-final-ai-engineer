"""MCP server: the legal search and the rent adjustment, usable from any MCP client.

The tools are the same ones the agents use, so they keep the same Pydantic validation: a bad
call is rejected before it reaches the retriever or the calculator. The retriever is opened once
when the server starts and is injected, so tests need neither Redis nor an API key.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from tenant_copilot.core.config import get_settings
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.embeddings import build_embedder
from tenant_copilot.rag.ingest import ensure_corpus_indexed
from tenant_copilot.rag.qa import Retriever
from tenant_copilot.rag.redis_index import RedisChunkIndex
from tenant_copilot.rag.retrieval import HybridRetriever
from tenant_copilot.tools.legal_search import LegalSearchOutput, make_legal_search_tool
from tenant_copilot.tools.rent_adjustment import calculate_rent_adjustment

INSTRUCTIONS = (
    "Tools for reviewing Argentine housing rental contracts. search_legal_corpus returns "
    "articles with their id and status (in_force, amended or repealed); cite the id and never "
    "present a repealed article as current law. calculate_rent_adjustment does the arithmetic "
    "exactly: use it instead of calculating by hand. This is orientation, not legal advice."
)

RetrieverOpener = Callable[[], AbstractAsyncContextManager[Retriever]]


@dataclass(frozen=True)
class AppContext:
    search: StructuredTool


@asynccontextmanager
async def open_production_retriever() -> AsyncIterator[Retriever]:
    """The hybrid retriever over Redis, configured from the environment like the API."""
    settings = get_settings()
    redis = await create_redis(settings)
    try:
        index = RedisChunkIndex(
            redis, name=settings.rag_index_name, dimensions=settings.embedding_dimensions
        )
        embedder = build_embedder(settings)
        if settings.ingest_on_startup:
            await ensure_corpus_indexed(index, embedder, settings)
        yield HybridRetriever(index, embedder)
    finally:
        await redis.aclose()


def create_server(open_retriever: RetrieverOpener = open_production_retriever) -> MCPServer:
    """Build the server; `open_retriever` is called once at start and closed on shutdown."""

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[AppContext]:
        async with open_retriever() as retriever:
            yield AppContext(search=make_legal_search_tool(retriever))

    mcp = MCPServer("tenant-copilot", instructions=INSTRUCTIONS, lifespan=lifespan)

    @mcp.tool()
    async def search_legal_corpus(
        query: str, ctx: Context[AppContext], k: int = 5
    ) -> LegalSearchOutput:
        """Search the indexed Argentine rental legislation (one query per topic, k from 1 to 10)."""
        raw = await ctx.request_context.lifespan_context.search.ainvoke({"query": query, "k": k})
        return LegalSearchOutput.model_validate_json(raw)

    @mcp.tool(name="calculate_rent_adjustment")
    async def rent_adjustment(
        rent: str,
        index_start: str | None = None,
        index_end: str | None = None,
        variations: list[str] | None = None,
    ) -> str:
        """Recompute a rent adjustment exactly. Give EITHER index_start and index_end OR variations.

        Amounts are decimal strings, e.g. rent "350000" and variations ["0.025", "0.03"].
        """
        arguments: dict[str, Any] = {"rent": rent}
        for name, value in (
            ("index_start", index_start),
            ("index_end", index_end),
            ("variations", variations),
        ):
            if value is not None:
                arguments[name] = value
        return str(await calculate_rent_adjustment.ainvoke(arguments))

    return mcp
