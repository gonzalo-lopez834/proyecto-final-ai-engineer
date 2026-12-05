"""Turn legal chunks and user questions into vectors, asynchronously.

Everything here is async: the synchronous embedding methods of the provider SDK are never called,
so a request never blocks the event loop while waiting for the network.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from tenant_copilot.core.config import Settings
from tenant_copilot.rag.corpus import LegalChunk

DEFAULT_BATCH_SIZE = 50
DEFAULT_MAX_RETRIES = 5
DEFAULT_WAIT_SECONDS = 15.0
MAX_WAIT_SECONDS = 60.0

T = TypeVar("T")
SleepFn = Callable[[float], Awaitable[None]]

# Providers say how long to wait, e.g. "Please retry in 15.09s".
_RETRY_IN = re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


class Embedder(Protocol):
    """What the rest of the RAG needs from an embedding provider."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class BatchedEmbedder:
    """Wraps any LangChain `Embeddings` and sends documents in bounded batches.

    Batching keeps each request under the provider's size limit and makes a large corpus a
    handful of network calls. It does NOT reduce quota use: free tiers count every text of a
    batch as a request (Gemini free: 100 per minute), so a rate-limit error is expected and is
    handled by waiting the time the provider suggests and trying again.
    """

    embeddings: Embeddings
    batch_size: int = DEFAULT_BATCH_SIZE
    max_retries: int = DEFAULT_MAX_RETRIES
    default_wait: float = DEFAULT_WAIT_SECONDS
    max_wait: float = MAX_WAIT_SECONDS
    sleep: SleepFn = asyncio.sleep  # injectable so tests never really wait

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if self.default_wait <= 0 or self.max_wait <= 0:
            raise ValueError("default_wait and max_wait must be positive")

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(await self._with_retries(lambda b=batch: self.embeddings.aembed_documents(b)))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return await self._with_retries(lambda: self.embeddings.aembed_query(text))

    async def _with_retries(self, call: Callable[[], Awaitable[T]]) -> T:
        """Run `call`; on a rate-limit error wait as long as the provider asks and retry."""
        for attempt in range(self.max_retries + 1):
            try:
                return await call()
            except Exception as error:  # noqa: BLE001 - classified below, re-raised if not ours
                wait = _suggested_wait(error, self.default_wait)
                if wait is None or attempt == self.max_retries:
                    raise
                await self.sleep(min(wait, self.max_wait))
        raise AssertionError("unreachable: the loop always returns or raises")


def _suggested_wait(error: BaseException, default: float) -> float | None:
    """Seconds to wait if `error` is a rate limit, or None if it is any other error."""
    text = " ".join(str(e) for e in _chain(error))
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text.upper():
        return None
    match = _RETRY_IN.search(text)
    # A small margin: retrying exactly at the suggested time can still be a hair too early.
    return float(match.group(1)) + 1.0 if match else default


def _chain(error: BaseException) -> list[BaseException]:
    """The error and its causes (SDK wrappers hide the original status in `__cause__`)."""
    errors: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in errors:
        errors.append(current)
        current = current.__cause__
    return errors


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
