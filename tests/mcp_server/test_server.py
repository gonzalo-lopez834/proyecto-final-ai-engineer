"""The MCP server exposes the legal search and the rent adjustment to any MCP client.

Tests use the SDK's in-memory client, so the calls go through the real protocol layer without a
subprocess, a port, Redis or an API key.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date

from mcp import Client

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.mcp_server.server import create_server
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.qa import Retriever
from tenant_copilot.rag.retrieval import RetrievedChunk

ARTICLE = LegalChunk(
    id="ccyc_locacion:1198",
    corpus="ccyc_locacion",
    law="CCyC",
    article="1198",
    title="Artículo 1198",
    status=LegalStatus.AMENDED,
    status_detail="sustituido por el DNU 70/2023",
    text="El plazo de las locaciones será el que las partes hayan establecido.",
    source_url="https://example.org",
    retrieved_on=date(2026, 11, 21),
)


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]:
        self.calls.append((question, k))
        return [RetrievedChunk(chunk=ARTICLE, score=1.0)]


def server_with(retriever: Retriever):
    @asynccontextmanager
    async def open_retriever() -> AsyncIterator[Retriever]:
        yield retriever

    return create_server(open_retriever)


async def test_the_server_exposes_exactly_the_two_domain_tools() -> None:
    async with Client(server_with(FakeRetriever())) as client:
        tools = await client.list_tools()

    assert sorted(tool.name for tool in tools.tools) == [
        "calculate_rent_adjustment",
        "search_legal_corpus",
    ]


async def test_the_search_returns_validated_articles_with_their_status() -> None:
    retriever = FakeRetriever()
    async with Client(server_with(retriever)) as client:
        result = await client.call_tool("search_legal_corpus", {"query": "plazo", "k": 3})

    assert not result.is_error
    (hit,) = result.structured_content["hits"]  # type: ignore[index]
    assert hit["id"] == "ccyc_locacion:1198"
    assert hit["status"] == "amended"
    assert retriever.calls == [("plazo", 3)]


async def test_the_search_defaults_to_five_articles() -> None:
    retriever = FakeRetriever()
    async with Client(server_with(retriever)) as client:
        await client.call_tool("search_legal_corpus", {"query": "plazo"})

    assert retriever.calls == [("plazo", 5)]


async def test_an_invalid_search_is_rejected_before_it_reaches_the_retriever() -> None:
    retriever = FakeRetriever()
    async with Client(server_with(retriever)) as client:
        too_many = await client.call_tool("search_legal_corpus", {"query": "plazo", "k": 99})
        empty = await client.call_tool("search_legal_corpus", {"query": ""})

    assert too_many.is_error and empty.is_error
    assert retriever.calls == []


async def test_the_adjustment_is_computed_with_exact_decimals() -> None:
    async with Client(server_with(FakeRetriever())) as client:
        result = await client.call_tool(
            "calculate_rent_adjustment",
            {"rent": "350000", "index_start": "200", "index_end": "250"},
        )

    assert not result.is_error
    assert json.loads(result.content[0].text)["adjusted_rent"] == "437500.00"  # type: ignore[union-attr]


async def test_a_call_that_mixes_both_methods_is_rejected() -> None:
    async with Client(server_with(FakeRetriever())) as client:
        result = await client.call_tool(
            "calculate_rent_adjustment",
            {"rent": "100", "index_start": "1", "index_end": "2", "variations": ["0.1"]},
        )

    assert result.is_error


async def test_a_domain_error_is_returned_as_data_for_the_client_to_correct() -> None:
    async with Client(server_with(FakeRetriever())) as client:
        result = await client.call_tool(
            "calculate_rent_adjustment",
            {"rent": "100", "index_start": "0", "index_end": "5"},
        )

    assert not result.is_error
    assert "error" in json.loads(result.content[0].text)  # type: ignore[union-attr]
