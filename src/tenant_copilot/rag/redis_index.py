"""Redis implementation of the chunk index: vector search and keyword search in one place.

Redis 8 ships RediSearch, so the same hash holds both the article text (for BM25 keyword search
with Spanish stemming) and its embedding (for cosine-distance vector search). Everything uses
the async client, so no call blocks the event loop.
"""

import asyncio
import struct
import time
from collections.abc import Sequence
from datetime import date

from redis.asyncio import Redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.text_query import build_text_query

LANGUAGE = "spanish"  # stemming: "alquileres" matches "alquiler"
SEARCHABLE_TIMEOUT_SECONDS = 5.0
SEARCHABLE_POLL_SECONDS = 0.01
# Reads must stay complete for this long before the index is trusted. Measured against Redis 8
# (500 write rounds): 39% of them showed an incomplete read after the write, the last one up to
# 62 ms later and none after 100 ms. A fixed number of polls is not enough because the polling
# interval varies by platform (about 15 ms per sleep on Windows); a time window is.
SEARCHABLE_SETTLE_SECONDS = 0.15

_STORED_FIELDS = (
    "chunk_id",
    "corpus",
    "law",
    "article",
    "section",
    "topic",
    "title",
    "status",
    "status_detail",
    "text",
    "source_url",
    "retrieved_on",
)


class RedisChunkIndex:
    """A RediSearch index over legal chunks. The index name comes from configuration."""

    def __init__(self, redis: Redis, *, name: str, dimensions: int) -> None:
        if not name:
            raise ValueError("index name must not be empty")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._redis = redis
        self._name = name
        self._prefix = f"{name}:"
        # Not under the document prefix, so it can never be mistaken for an indexed chunk.
        self._fingerprint_key = f"meta:{name}:fingerprint"
        self._dimensions = dimensions

    # --- Lifecycle ----------------------------------------------------------------------------

    async def create(self) -> None:
        """Create the index if it does not exist yet (safe to call on every start)."""
        schema = (
            TextField("title", weight=2.0),  # an article's title matters more than its body
            TextField("section"),
            TextField("text"),
            TagField("status"),
            VectorField(
                "embedding",
                "FLAT",  # exact search: the corpus is ~100 articles, no need to approximate
                {
                    "TYPE": "FLOAT32",
                    "DIM": self._dimensions,
                    # Gemini vectors with fewer than 3072 dimensions are not normalized, and
                    # cosine distance is insensitive to that.
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(
            prefix=[self._prefix], index_type=IndexType.HASH, language=LANGUAGE
        )
        try:
            await self._redis.ft(self._name).create_index(schema, definition=definition)
        except ResponseError as error:
            if "already exists" not in str(error).lower():
                raise

    async def reset(self) -> None:
        """Drop the index with its documents and fingerprint (a missing index is not an error)."""
        try:
            await self._redis.ft(self._name).dropindex(delete_documents=True)
        except ResponseError as error:
            if not _is_missing_index(error):
                raise
        await self._redis.delete(self._fingerprint_key)

    async def count(self) -> int:
        info = await self._redis.ft(self._name).info()
        return int(info["num_docs"])

    async def get_fingerprint(self) -> str | None:
        """Hash of what was last ingested, or None if no ingestion ever completed."""
        value = await self._redis.get(self._fingerprint_key)
        return None if value is None else _text(value)

    async def set_fingerprint(self, value: str) -> None:
        await self._redis.set(self._fingerprint_key, value)

    # --- Writing ------------------------------------------------------------------------------

    async def upsert(
        self, chunks: Sequence[LegalChunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        """Insert or overwrite chunks by id, so re-running ingestion never duplicates them."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        for vector in vectors:
            if len(vector) != self._dimensions:
                raise ValueError(f"vectors must have {self._dimensions} dimensions")

        if not chunks:
            return
        async with self._redis.pipeline(transaction=False) as pipe:
            for chunk, vector in zip(chunks, vectors, strict=True):
                pipe.hset(f"{self._prefix}{chunk.id}", mapping=_to_hash(chunk, vector))
            await pipe.execute()
        await self._wait_until_searchable(probe=vectors[0], at_least=len(chunks))

    async def _wait_until_searchable(self, probe: Sequence[float], at_least: int) -> None:
        """Return only once the written documents can be found (read-your-writes).

        Redis 8 indexes in background worker threads, so a document can be stored but invisible
        to search for a few milliseconds. Without this, "ingestion finished" would be true
        while the index is still catching up, and the first questions could miss articles.
        """
        deadline = time.monotonic() + SEARCHABLE_TIMEOUT_SECONDS
        complete_since: float | None = None
        while True:
            expected = max(await self.count(), at_least)
            now = time.monotonic()
            if len(await self._nearest(probe, expected)) >= expected:
                # One complete read is not enough: while background workers are still indexing,
                # a later query can see fewer documents than an earlier one.
                complete_since = complete_since if complete_since is not None else now
                if now - complete_since >= SEARCHABLE_SETTLE_SECONDS:
                    return
            else:
                complete_since = None
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"index '{self._name}' did not become searchable within "
                    f"{SEARCHABLE_TIMEOUT_SECONDS:.0f}s"
                )
            await asyncio.sleep(SEARCHABLE_POLL_SECONDS)

    # --- Searching ----------------------------------------------------------------------------

    async def vector_search(self, vector: Sequence[float], k: int) -> list[LegalChunk]:
        """The k nearest chunks by cosine distance, best first."""
        if len(vector) != self._dimensions:
            raise ValueError(f"the query vector must have {self._dimensions} dimensions")
        return await self._nearest(vector, k)

    async def _nearest(self, vector: Sequence[float], k: int) -> list[LegalChunk]:
        query = (
            Query(f"*=>[KNN {k} @embedding $vec AS distance]")
            .sort_by("distance")
            .return_fields(*_STORED_FIELDS)
            .paging(0, k)
            .dialect(2)
        )
        result = await self._redis.ft(self._name).search(
            query, query_params={"vec": _pack(vector)}
        )
        return [_from_document(document) for document in result.docs]

    async def text_search(self, query: str, k: int) -> list[LegalChunk]:
        """The k best chunks by BM25 keyword match, best first. No meaningful words: no hits."""
        text_query = build_text_query(query)
        if text_query is None:
            return []
        search = (
            Query(text_query).language(LANGUAGE).return_fields(*_STORED_FIELDS).paging(0, k)
        )
        result = await self._redis.ft(self._name).search(search)
        return [_from_document(document) for document in result.docs]


def _pack(vector: Sequence[float]) -> bytes:
    """Little-endian float32 bytes, the format RediSearch expects for vectors."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _to_hash(chunk: LegalChunk, vector: Sequence[float]) -> dict[str, str | bytes]:
    return {
        "chunk_id": chunk.id,
        "corpus": chunk.corpus,
        "law": chunk.law,
        "article": chunk.article or "",
        "section": chunk.section or "",
        "topic": chunk.topic or "",
        "title": chunk.title,
        "status": chunk.status.value,
        "status_detail": chunk.status_detail,
        "text": chunk.text,
        "source_url": chunk.source_url,
        "retrieved_on": chunk.retrieved_on.isoformat(),
        "embedding": _pack(vector),
    }


def _from_document(document: object) -> LegalChunk:
    fields = {name: _text(getattr(document, name, "")) for name in _STORED_FIELDS}
    return LegalChunk(
        id=fields["chunk_id"],
        corpus=fields["corpus"],
        law=fields["law"],
        article=fields["article"] or None,
        section=fields["section"] or None,
        topic=fields["topic"] or None,
        title=fields["title"],
        status=LegalStatus(fields["status"]),
        status_detail=fields["status_detail"],
        text=fields["text"],
        source_url=fields["source_url"],
        retrieved_on=date.fromisoformat(fields["retrieved_on"]),
    )


def _text(value: object) -> str:
    """Redis returns bytes when the client does not decode responses (needed for vectors)."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _is_missing_index(error: ResponseError) -> bool:
    message = str(error).lower()
    return "unknown index" in message or "no such index" in message or "not found" in message
