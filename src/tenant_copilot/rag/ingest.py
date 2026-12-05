"""Load the legal corpus into the index, doing the (slow, quota-limited) embedding work only once.

Embedding the corpus costs API calls, so it must not run on every restart. A fingerprint of the
corpus plus the embedding settings is stored next to the index: if it matches and the documents
are all there, ingestion is skipped. If the articles, the embedding model or its size change,
the fingerprint changes and everything is rebuilt from scratch.
"""

import asyncio
import hashlib
import json
from collections.abc import Sequence
from typing import Protocol

from tenant_copilot.core.config import Settings
from tenant_copilot.domain.models import DomainModel
from tenant_copilot.rag.corpus import LegalChunk, load_corpus
from tenant_copilot.rag.embeddings import Embedder, embed_chunks


class IngestableIndex(Protocol):
    """What ingestion needs from an index (RedisChunkIndex provides it)."""

    async def create(self) -> None: ...

    async def reset(self) -> None: ...

    async def upsert(
        self, chunks: Sequence[LegalChunk], vectors: Sequence[Sequence[float]]
    ) -> None: ...

    async def count(self) -> int: ...

    async def get_fingerprint(self) -> str | None: ...

    async def set_fingerprint(self, value: str) -> None: ...


class IngestResult(DomainModel):
    chunks: int
    embedded: bool  # False when the index was already up to date and nothing was done


def embedding_signature(settings: Settings) -> str:
    """Identifies the embedding configuration: vectors from different ones are incompatible."""
    return f"{settings.embedding_model}:{settings.embedding_dimensions}"


def corpus_fingerprint(chunks: Sequence[LegalChunk], signature: str) -> str:
    """Stable hash of every chunk's content plus the embedding signature (order-independent)."""
    payload = [signature, *(chunk.model_dump_json() for chunk in sorted(chunks, key=_by_id))]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


async def ingest_corpus(
    index: IngestableIndex,
    embedder: Embedder,
    chunks: Sequence[LegalChunk],
    *,
    signature: str,
    force: bool = False,
) -> IngestResult:
    """Make the index hold exactly `chunks`. Skips the embedding calls if it already does."""
    await index.create()
    fingerprint = corpus_fingerprint(chunks, signature)
    up_to_date = (
        await index.get_fingerprint() == fingerprint and await index.count() == len(chunks)
    )
    if up_to_date and not force:
        return IngestResult(chunks=len(chunks), embedded=False)

    # Rebuild from scratch so articles removed from the corpus cannot linger in the index.
    await index.reset()
    await index.create()
    vectors = await embed_chunks(embedder, chunks)
    await index.upsert(chunks, vectors)
    # Written last: a crash or a failed embedding above leaves no fingerprint, so the next
    # run sees an unfinished ingestion and redoes it.
    await index.set_fingerprint(fingerprint)
    return IngestResult(chunks=len(chunks), embedded=True)


async def ensure_corpus_indexed(
    index: IngestableIndex, embedder: Embedder, settings: Settings
) -> IngestResult:
    """Index the configured corpus if it is not already up to date (used at API startup)."""
    chunks = await asyncio.to_thread(load_corpus, settings.corpus_dir)  # reads files: off-loop
    return await ingest_corpus(index, embedder, chunks, signature=embedding_signature(settings))


def _by_id(chunk: LegalChunk) -> str:
    return chunk.id
