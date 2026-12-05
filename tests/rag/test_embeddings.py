"""Embeddings: async only, batched, and computed from the article's identity plus its text."""

from collections.abc import Iterator, Sequence
from datetime import date
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from tenant_copilot.core.config import Settings
from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.embeddings import (
    BatchedEmbedder,
    build_embedder,
    chunk_embedding_text,
    embed_chunks,
)


class SpyEmbeddings(Embeddings):
    """Records async calls and fails if anything uses the synchronous path."""

    def __init__(self) -> None:
        self.document_batches: list[list[str]] = []
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("the synchronous path must never be used")

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("the synchronous path must never be used")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [[float(len(text)), 0.0] for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [float(len(text)), 1.0]


def make_chunk(**overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": "ccyc_locacion:1198",
        "corpus": "ccyc_locacion",
        "law": "CCyC",
        "article": "1198",
        "section": "Tiempo de la locación",
        "title": "Artículo 1198 — Plazo de la locación de inmueble",
        "status": LegalStatus.AMENDED,
        "status_detail": "vigente — sustituido",
        "text": "El contrato de locación de inmueble no tiene plazo mínimo legal.",
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GOOGLE_API_KEY", "MODEL_NAME", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS"):
        monkeypatch.delenv(name, raising=False)
    yield


# --- What text gets embedded ------------------------------------------------------------------


def test_embedding_text_starts_with_the_article_identity_then_the_body() -> None:
    text = chunk_embedding_text(make_chunk())

    assert text.startswith("CCyC — Artículo 1198 — Plazo de la locación de inmueble")
    assert "Tiempo de la locación" in text
    assert text.endswith("no tiene plazo mínimo legal.")


def test_embedding_text_skips_a_missing_section() -> None:
    text = chunk_embedding_text(make_chunk(section=None))

    assert "None" not in text
    assert text.count("\n\n") == 1


# --- Batching ---------------------------------------------------------------------------------


async def test_documents_are_embedded_in_batches_and_order_is_preserved() -> None:
    spy = SpyEmbeddings()
    embedder = BatchedEmbedder(spy, batch_size=2)

    vectors = await embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert [len(batch) for batch in spy.document_batches] == [2, 2, 1]
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


async def test_no_texts_means_no_calls() -> None:
    spy = SpyEmbeddings()

    assert await BatchedEmbedder(spy).embed_documents([]) == []
    assert spy.document_batches == []


async def test_a_query_is_embedded_on_its_own() -> None:
    spy = SpyEmbeddings()

    vector = await BatchedEmbedder(spy).embed_query("¿cuánto dura?")

    assert spy.queries == ["¿cuánto dura?"]
    assert vector == [float(len("¿cuánto dura?")), 1.0]


@pytest.mark.parametrize("size", [0, -3])
def test_batch_size_must_be_positive(size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        BatchedEmbedder(SpyEmbeddings(), batch_size=size)


# --- Embedding chunks and building from settings ----------------------------------------------


async def test_embed_chunks_returns_one_vector_per_chunk_from_the_composed_text() -> None:
    spy = SpyEmbeddings()
    chunks: Sequence[LegalChunk] = [make_chunk(), make_chunk(id="x:2", article="2", title="T2")]

    vectors = await embed_chunks(BatchedEmbedder(spy), chunks)

    assert len(vectors) == 2
    assert spy.document_batches == [[chunk_embedding_text(chunk) for chunk in chunks]]


def test_build_embedder_uses_the_configured_model_and_dimensions() -> None:
    settings = Settings(
        _env_file=None,
        google_api_key="g-key",
        model_name="gemini-test",
        embedding_model="embed-test",
        embedding_dimensions=256,
    )

    embedder = build_embedder(settings)

    assert isinstance(embedder, BatchedEmbedder)
    assert isinstance(embedder.embeddings, GoogleGenerativeAIEmbeddings)
    assert embedder.embeddings.model.endswith("embed-test")
    assert embedder.embeddings.output_dimensionality == 256
