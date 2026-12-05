"""The researcher's tool: legal search over the RAG index, with validated inputs and outputs."""

import json
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.retrieval import RetrievedChunk
from tenant_copilot.tools.legal_search import (
    LegalSearchInput,
    LegalSearchOutput,
    make_legal_search_tool,
)


def chunk(article: str, **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": f"ccyc_locacion:{article}",
        "corpus": "ccyc_locacion",
        "law": "CCyC",
        "article": article,
        "title": f"Artículo {article}",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": f"texto del artículo {article}",
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


class FakeRetriever:
    def __init__(self, chunks: list[LegalChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int]] = []

    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]:
        self.calls.append((question, k))
        return [RetrievedChunk(chunk=c, score=1.0) for c in self.chunks]


async def test_the_tool_returns_validated_hits_with_their_ids_and_status() -> None:
    tool = make_legal_search_tool(FakeRetriever([chunk("1198", status=LegalStatus.AMENDED)]))

    raw = await tool.ainvoke({"query": "plazo del contrato"})

    output = LegalSearchOutput.model_validate_json(raw)
    (hit,) = output.hits
    assert (hit.id, hit.law, hit.article, hit.status) == (
        "ccyc_locacion:1198",
        "CCyC",
        "1198",
        LegalStatus.AMENDED,
    )
    assert hit.text == "texto del artículo 1198"


async def test_the_tool_passes_the_query_and_k_to_the_retriever() -> None:
    retriever = FakeRetriever([])

    await make_legal_search_tool(retriever).ainvoke({"query": "depósito", "k": 3})

    assert retriever.calls == [("depósito", 3)]


async def test_k_defaults_to_five() -> None:
    retriever = FakeRetriever([])

    await make_legal_search_tool(retriever).ainvoke({"query": "depósito"})

    assert retriever.calls == [("depósito", 5)]


async def test_no_results_is_an_empty_list_not_an_error() -> None:
    raw = await make_legal_search_tool(FakeRetriever([])).ainvoke({"query": "nada"})

    assert json.loads(raw) == {"hits": []}


def test_the_tool_has_a_name_a_description_and_an_args_schema_the_llm_can_read() -> None:
    tool = make_legal_search_tool(FakeRetriever([]))

    assert tool.name == "search_legal_corpus"
    assert "legal" in tool.description.lower()
    assert tool.args_schema is LegalSearchInput
    assert set(tool.args) == {"query", "k"}


@pytest.mark.parametrize(
    "bad",
    [{"query": ""}, {"query": "  "}, {"query": "ok", "k": 0}, {"query": "ok", "k": 11}, {}],
)
def test_invalid_input_is_rejected_by_the_schema(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LegalSearchInput(**bad)


def test_unknown_input_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        LegalSearchInput(query="ok", sql="drop table")  # type: ignore[call-arg]
