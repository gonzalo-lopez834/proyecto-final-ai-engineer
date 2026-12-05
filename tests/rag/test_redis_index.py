"""Integration tests for the Redis index. They need a real Redis 8 and skip themselves without one.

Start one with:  docker run -d --name tenant-redis -p 127.0.0.1:6379:6379 redis:8
"""

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import date
from typing import Any
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.redis_index import RedisChunkIndex

pytestmark = pytest.mark.integration

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")
DIMENSIONS = 4


def make_chunk(article: str, title: str, text: str, **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": f"test:{article}",
        "corpus": "test",
        "law": "CCyC",
        "article": article,
        "section": "Sección de prueba",
        "title": f"Artículo {article} — {title}",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": text,
        "source_url": "https://example.org/code",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


PLAZO = make_chunk("1198", "Plazo de la locación", "El contrato de locación tiene plazo mínimo.")
DEPOSITO = make_chunk("1199", "Depósito en garantía", "El locatario puede entregar un depósito.")
PAGO = make_chunk("1200", "Pago del precio", "El alquiler se paga por mes adelantado.")
DEROGADO = make_chunk(
    "1201",
    "Derogado",
    "(sin texto: artículo derogado)",
    section=None,
    topic="Tema de prueba",
    status=LegalStatus.REPEALED,
    status_detail="derogado — Artículo derogado por art. 9 del Decreto Y",
)
CHUNKS = [PLAZO, DEPOSITO, PAGO, DEROGADO]
VECTORS = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


@pytest.fixture
async def index() -> AsyncIterator[RedisChunkIndex]:
    redis = Redis.from_url(REDIS_URL, decode_responses=False)
    try:
        await asyncio.wait_for(redis.ping(), timeout=2)
    except Exception:  # noqa: BLE001 - any connection problem means "no Redis here"
        await redis.aclose()
        pytest.skip(f"no Redis reachable at {REDIS_URL}")

    name = f"test_{uuid4().hex[:10]}"  # isolated index per test, never touches real data
    idx = RedisChunkIndex(redis, name=name, dimensions=DIMENSIONS)
    await idx.create()
    yield idx
    await idx.reset()
    await redis.aclose()


@pytest.fixture
async def filled(index: RedisChunkIndex) -> RedisChunkIndex:
    await index.upsert(CHUNKS, VECTORS)
    return index


# --- Writing ----------------------------------------------------------------------------------


async def test_upsert_stores_every_chunk(filled: RedisChunkIndex) -> None:
    assert await filled.count() == 4


async def test_upserting_the_same_chunks_again_does_not_duplicate(filled: RedisChunkIndex) -> None:
    await filled.upsert(CHUNKS, VECTORS)

    assert await filled.count() == 4


async def test_documents_are_searchable_as_soon_as_upsert_returns(index: RedisChunkIndex) -> None:
    # Redis 8 indexes in background worker threads, so a fresh write can be invisible for a few
    # milliseconds. Many rounds because the gap is rare: upsert must close it, not hope.
    for round_number in range(60):
        await index.reset()
        await index.create()
        await index.upsert(CHUNKS, VECTORS)

        hits = await index.vector_search([1.0, 0.0, 0.0, 0.0], k=50)

        assert len(hits) == 4, f"only {len(hits)} of 4 documents searchable (round {round_number})"


async def test_create_can_be_called_twice(index: RedisChunkIndex) -> None:
    await index.create()

    assert await index.count() == 0


async def test_reset_removes_the_documents_and_the_index(filled: RedisChunkIndex) -> None:
    await filled.reset()
    await filled.create()

    assert await filled.count() == 0


async def test_a_vector_of_the_wrong_size_is_rejected(index: RedisChunkIndex) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        await index.upsert([PLAZO], [[1.0, 0.0, 0.0]])


async def test_chunks_and_vectors_must_pair_up(index: RedisChunkIndex) -> None:
    with pytest.raises(ValueError, match="vectors"):
        await index.upsert(CHUNKS, VECTORS[:2])


async def test_the_fingerprint_is_stored_and_cleared_with_the_index(
    index: RedisChunkIndex,
) -> None:
    assert await index.get_fingerprint() is None

    await index.set_fingerprint("abc123")
    assert await index.get_fingerprint() == "abc123"

    await index.reset()
    await index.create()
    assert await index.get_fingerprint() is None


# --- Searching by meaning ---------------------------------------------------------------------


async def test_vector_search_returns_the_nearest_chunks_first(filled: RedisChunkIndex) -> None:
    hits = await filled.vector_search([1.0, 0.0, 0.0, 0.0], k=2)

    assert [chunk.id for chunk in hits] == [PLAZO.id, PAGO.id]


async def test_vector_search_asking_for_more_than_exists_returns_all(
    filled: RedisChunkIndex,
) -> None:
    assert len(await filled.vector_search([1.0, 0.0, 0.0, 0.0], k=50)) == 4


async def test_chunks_survive_the_round_trip_unchanged(filled: RedisChunkIndex) -> None:
    by_id = {c.id: c for c in await filled.vector_search([0.0, 0.0, 1.0, 0.0], k=4)}

    # includes the entry with no section, a topic and a repealed status
    assert by_id[PLAZO.id] == PLAZO
    assert by_id[DEROGADO.id] == DEROGADO


# --- Searching by words -----------------------------------------------------------------------


async def test_text_search_finds_an_article_by_its_number(filled: RedisChunkIndex) -> None:
    hits = await filled.text_search("artículo 1199", k=3)

    assert hits[0].id == DEPOSITO.id


async def test_text_search_matches_word_variants_through_spanish_stemming(
    filled: RedisChunkIndex,
) -> None:
    # the article says "alquiler"; the question says "alquileres"
    hits = await filled.text_search("alquileres", k=3)

    assert [chunk.id for chunk in hits] == [PAGO.id]


async def test_text_search_with_no_match_returns_nothing(filled: RedisChunkIndex) -> None:
    assert await filled.text_search("palabrainexistente", k=3) == []


async def test_text_search_with_only_filler_words_returns_nothing(filled: RedisChunkIndex) -> None:
    assert await filled.text_search("de la el", k=3) == []


async def test_hostile_question_text_cannot_break_the_search(filled: RedisChunkIndex) -> None:
    hits = await filled.text_search('@title:(a|b) -c ~x "quote" {y}', k=3)

    assert isinstance(hits, list)
