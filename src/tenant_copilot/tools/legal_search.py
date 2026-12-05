"""Researcher tool: search the indexed Argentine rental legislation.

Input and output are Pydantic models, so a malformed call from the LLM is rejected before it
reaches the retriever, and what the LLM reads back is always well-formed JSON.
"""

from langchain_core.tools import StructuredTool
from pydantic import Field

from tenant_copilot.domain.models import DomainModel, LegalStatus
from tenant_copilot.rag.qa import Retriever
from tenant_copilot.rag.retrieval import RetrievedChunk


class LegalSearchInput(DomainModel):
    query: str = Field(
        min_length=1,
        description="What to look up, e.g. 'plazo mínimo del contrato' or 'depósito en garantía'.",
    )
    k: int = Field(default=5, ge=1, le=10, description="How many articles to return (1-10).")


class LegalSearchHit(DomainModel):
    id: str = Field(description="Stable id of the article; cite it to ground a claim.")
    law: str
    article: str | None
    title: str
    status: LegalStatus = Field(description="in_force, amended or repealed.")
    status_detail: str
    text: str
    source_url: str


class LegalSearchOutput(DomainModel):
    hits: list[LegalSearchHit]


def _to_hit(item: RetrievedChunk) -> LegalSearchHit:
    chunk = item.chunk
    return LegalSearchHit(
        id=chunk.id,
        law=chunk.law,
        article=chunk.article,
        title=chunk.title,
        status=chunk.status,
        status_detail=chunk.status_detail,
        text=chunk.text,
        source_url=chunk.source_url,
    )


def make_legal_search_tool(retriever: Retriever) -> StructuredTool:
    """Build the search tool around a retriever (injected, so tests and production differ)."""

    async def search_legal_corpus(query: str, k: int = 5) -> str:
        retrieved = await retriever.search(query, k)
        return LegalSearchOutput(hits=[_to_hit(item) for item in retrieved]).model_dump_json()

    return StructuredTool.from_function(
        coroutine=search_legal_corpus,
        name="search_legal_corpus",
        description=(
            "Search the legal corpus on Argentine housing rentals (Código Civil y Comercial, "
            "DNU 70/2023, Ley 27.551 and the Ministry's plain-language guide). Use one query "
            "per topic. Returns articles with id, law, article, status (in_force, amended or "
            "repealed) and text. Never state a rule that these results do not support."
        ),
        args_schema=LegalSearchInput,
    )
