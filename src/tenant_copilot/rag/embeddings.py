"""Turn legal chunks and user questions into vectors, asynchronously.

Everything here is async: the synchronous embedding methods of the provider SDK are never called,
so a request never blocks the event loop while waiting for the network.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from tenant_copilot.core.config import Settings
from tenant_copilot.rag.corpus import LegalChunk

DEFAULT_BATCH_SIZE = 50


class Embedder(Protocol):
    """What the rest of the RAG needs from an embedding provider."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class BatchedEmbedder:
    """Wraps any LangChain `Embeddings` and sends documents in bounded batches.

    Batching keeps each request under the provider's size limit and makes a large corpus a
    handful of calls instead of one call per article.
    """

    embeddings: Embeddings
    batch_size: int = DEFAULT_BATCH_SIZE

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(await self.embeddings.aembed_documents(batch))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return await self.embeddings.aembed_query(text)


def chunk_embedding_text(chunk: LegalChunk) -> str:
    """The text that represents a chunk in the vector space.

    The law, article title and section go in front of the body so that a question mentioning
    "plazo de la locación" or "artículo 1198" lands near the right article even when the body
    itself never repeats those words.
    """
    header = f"{chunk.law} — {chunk.title}"
    if chunk.section:
        header += f"\n{chunk.section}"
    return f"{header}\n\n{chunk.text}"


async def embed_chunks(embedder: Embedder, chunks: Sequence[LegalChunk]) -> list[list[float]]:
    """One vector per chunk, in the same order."""
    return await embedder.embed_documents([chunk_embedding_text(chunk) for chunk in chunks])


def build_embedder(settings: Settings) -> BatchedEmbedder:
    """Gemini embeddings configured from settings (model name and size are never hard-coded)."""
    return BatchedEmbedder(
        GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
            output_dimensionality=settings.embedding_dimensions,
        )
    )
