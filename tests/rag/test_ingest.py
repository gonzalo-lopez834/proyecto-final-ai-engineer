"""Ingestion embeds the corpus once, and skips the work when nothing changed."""

from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.ingest import corpus_fingerprint, ingest_corpus


def make_chunk(article: str, text: str = "body", **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": f"test:{article}",
        "corpus": "test",
        "law": "CCyC",
        "article": article,
        "title": f"Artículo {article}",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": text,
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


class FakeEmbedder:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding provider down")
        return [[float(len(text)), 0.0] for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        raise AssertionError("ingestion never embeds queries")


class FakeIndex:
    def __init__(self) -> None:
        self.docs: dict[str, LegalChunk] = {}
        self.fingerprint: str | None = None

    async def create(self) -> None:
        return None

    async def reset(self) -> None:
        self.docs.clear()
        self.fingerprint = None

    async def upsert(self, chunks: Sequence[LegalChunk], vectors: Sequence[Sequence[float]]) -> None:
        assert len(chunks) == len(vectors)
        self.docs.update({chunk.id: chunk for chunk in chunks})

    async def count(self) -> int:
        return len(self.docs)

    async def get_fingerprint(self) -> str | None:
        return self.fingerprint

    async def set_fingerprint(self, value: str) -> None:
        self.fingerprint = value


CHUNKS = [make_chunk("1"), make_chunk("2")]


# --- Fingerprint ------------------------------------------------------------------------------


def test_fingerprint_does_not_depend_on_chunk_order() -> None:
    assert corpus_fingerprint(CHUNKS, "m:8") == corpus_fingerprint(CHUNKS[::-1], "m:8")


def test_fingerprint_changes_when_text_or_embedding_settings_change() -> None:
    base = corpus_fingerprint(CHUNKS, "m:8")

    assert corpus_fingerprint([make_chunk("1", "other"), CHUNKS[1]], "m:8") != base
    assert corpus_fingerprint(CHUNKS, "other-model:8") != base
    assert corpus_fingerprint(CHUNKS, "m:16") != base


# --- Ingestion --------------------------------------------------------------------------------


async def test_a_fresh_index_gets_every_chunk_embedded_and_stored() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()

    result = await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    assert result.embedded is True
    assert result.chunks == 2
    assert set(index.docs) == {"test:1", "test:2"}
    assert index.fingerprint == corpus_fingerprint(CHUNKS, "m:8")


async def test_running_again_with_nothing_changed_skips_the_embedding_calls() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    result = await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    assert result.embedded is False
    assert embedder.calls == 1


async def test_a_changed_article_triggers_a_full_reindex() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    updated = [make_chunk("1", "new text"), CHUNKS[1]]
    result = await ingest_corpus(index, embedder, updated, signature="m:8")

    assert result.embedded is True
    assert index.docs["test:1"].text == "new text"


async def test_changing_the_embedding_model_or_size_triggers_a_reindex() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    assert (await ingest_corpus(index, embedder, CHUNKS, signature="m:16")).embedded is True


async def test_articles_removed_from_the_corpus_do_not_linger_in_the_index() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    await ingest_corpus(index, embedder, CHUNKS[:1], signature="m:8")

    assert set(index.docs) == {"test:1"}


async def test_documents_deleted_behind_our_back_are_restored() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")
    del index.docs["test:2"]

    result = await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    assert result.embedded is True
    assert set(index.docs) == {"test:1", "test:2"}


async def test_force_reindexes_even_when_nothing_changed() -> None:
    index, embedder = FakeIndex(), FakeEmbedder()
    await ingest_corpus(index, embedder, CHUNKS, signature="m:8")

    assert (await ingest_corpus(index, embedder, CHUNKS, signature="m:8", force=True)).embedded


async def test_a_failed_embedding_leaves_no_fingerprint_so_the_next_run_retries() -> None:
    index = FakeIndex()

    with pytest.raises(RuntimeError, match="provider down"):
        await ingest_corpus(index, FakeEmbedder(fail=True), CHUNKS, signature="m:8")
    assert index.fingerprint is None

    result = await ingest_corpus(index, FakeEmbedder(), CHUNKS, signature="m:8")
    assert result.embedded is True


# --- Startup ingestion ------------------------------------------------------------------------


def make_settings(**overrides: Any):
    from tenant_copilot.core.config import Settings

    base: dict[str, Any] = {
        "google_api_key": "g",
        "model_name": "m",
        "embedding_model": "e",
    }
    return Settings(_env_file=None, **(base | overrides))


async def test_startup_ingestion_loads_the_configured_corpus_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from tenant_copilot.rag import ingest as ingest_module
    from tenant_copilot.rag.ingest import ensure_corpus_indexed

    loaded: list[Any] = []

    def fake_load(directory: Any) -> list[LegalChunk]:
        loaded.append(directory)
        return [make_chunk("1"), make_chunk("2")]

    monkeypatch.setattr(ingest_module, "load_corpus", fake_load)
    settings = make_settings(corpus_dir=tmp_path)
    index, embedder = FakeIndex(), FakeEmbedder()

    first = await ensure_corpus_indexed(index, embedder, settings)
    second = await ensure_corpus_indexed(index, embedder, settings)

    assert loaded == [tmp_path, tmp_path]
    assert (first.chunks, first.embedded) == (2, True)
    assert second.embedded is False  # the restart did no embedding work
    assert embedder.calls == 1


def test_startup_ingestion_is_on_by_default_and_the_corpus_dir_is_configurable(tmp_path) -> None:
    from tenant_copilot.core.config import ROOT_DIR

    defaults = make_settings()

    assert defaults.ingest_on_startup is True
    assert defaults.corpus_dir == ROOT_DIR / "data" / "corpus"
    assert make_settings(ingest_on_startup=False, corpus_dir=tmp_path).corpus_dir == tmp_path
