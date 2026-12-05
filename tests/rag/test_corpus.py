"""The corpus is split by legal article, keeping each article's metadata and currency."""

from datetime import date
from pathlib import Path

import pytest

from tenant_copilot.core.config import ROOT_DIR
from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk, load_corpus, parse_corpus_document

SAMPLE = """---
corpus: sample_code
norma: Sample Code
fuente: https://example.org/code
fecha_consulta: 2026-11-21
---

## Artículo 10 — First rule
- norma: SC
- articulo: 10
- seccion: General provisions
- estado: vigente

The first rule text.

Second paragraph.

## Artículo 11 — Amended rule
- norma: SC
- articulo: 11
- estado: vigente — Artículo sustituido por art. 5 de la Ley X

Amended text.

## Artículo 12 — Gone
- norma: SC
- articulo: 12
- estado: derogado — Artículo derogado por art. 9 del Decreto Y

(sin texto: artículo derogado)
"""

SIMPLE = """---
corpus: sample_guide
norma: Sample guide
fuente: https://example.org/guide
fecha_consulta: 2026-11-21
---

## Guía — Pago de alquiler
- norma: Guía simple
- tema: Pago de alquiler
- estado: vigente según la página a la fecha de consulta

El pago se hace por mes adelantado.
"""


def by_id(chunks: list[LegalChunk]) -> dict[str, LegalChunk]:
    return {chunk.id: chunk for chunk in chunks}


# --- Parsing one document ---------------------------------------------------------------------


def test_each_article_becomes_one_chunk() -> None:
    chunks = parse_corpus_document(SAMPLE)

    assert [chunk.article for chunk in chunks] == ["10", "11", "12"]


def test_chunk_keeps_text_and_metadata() -> None:
    chunk = by_id(parse_corpus_document(SAMPLE))["sample_code:10"]

    assert chunk.law == "SC"
    assert chunk.section == "General provisions"
    assert chunk.title == "Artículo 10 — First rule"
    assert chunk.text == "The first rule text.\n\nSecond paragraph."
    assert chunk.source_url == "https://example.org/code"
    assert chunk.retrieved_on == date(2026, 11, 21)


def test_status_is_derived_from_the_estado_line() -> None:
    chunks = by_id(parse_corpus_document(SAMPLE))

    assert chunks["sample_code:10"].status is LegalStatus.IN_FORCE
    assert chunks["sample_code:11"].status is LegalStatus.AMENDED
    assert chunks["sample_code:12"].status is LegalStatus.REPEALED


def test_the_original_estado_text_is_kept_for_citing() -> None:
    chunk = by_id(parse_corpus_document(SAMPLE))["sample_code:12"]

    assert "art. 9 del Decreto Y" in chunk.status_detail


def test_repealed_articles_are_kept_with_their_marker_text() -> None:
    chunk = by_id(parse_corpus_document(SAMPLE))["sample_code:12"]

    assert chunk.text == "(sin texto: artículo derogado)"


def test_entries_without_an_article_number_use_their_topic() -> None:
    chunk = parse_corpus_document(SIMPLE)[0]

    assert chunk.article is None
    assert chunk.topic == "Pago de alquiler"
    assert chunk.id == "sample_guide:pago-de-alquiler"
    assert chunk.status is LegalStatus.IN_FORCE


@pytest.mark.parametrize("missing", ["corpus", "norma", "fuente", "fecha_consulta"])
def test_front_matter_must_have_the_required_keys(missing: str) -> None:
    broken = "\n".join(line for line in SAMPLE.splitlines() if not line.startswith(f"{missing}:"))

    with pytest.raises(ValueError, match=missing):
        parse_corpus_document(broken)


def test_an_entry_without_estado_is_rejected() -> None:
    broken = SAMPLE.replace("- estado: vigente\n", "", 1)

    with pytest.raises(ValueError, match="estado"):
        parse_corpus_document(broken)


def test_an_unknown_estado_is_rejected_instead_of_guessed() -> None:
    broken = SAMPLE.replace("- estado: vigente\n", "- estado: quizás\n", 1)

    with pytest.raises(ValueError, match="estado"):
        parse_corpus_document(broken)


# --- Loading a directory ----------------------------------------------------------------------


def test_load_corpus_reads_every_document_but_ignores_sources_notes(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "b.md").write_text(SIMPLE, encoding="utf-8")
    (tmp_path / "SOURCES.md").write_text("## Not a legal document\n- x: y\n", encoding="utf-8")

    chunks = load_corpus(tmp_path)

    assert len(chunks) == 4


def test_load_corpus_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "copy.md").write_text(SAMPLE, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(tmp_path)


# --- The real corpus --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_chunks() -> list[LegalChunk]:
    return load_corpus(ROOT_DIR / "data" / "corpus")


def test_real_corpus_has_one_chunk_per_entry(real_chunks: list[LegalChunk]) -> None:
    # 42 CCyC locación + 5 CCyC general contracts + 15 DNU 70/2023 + 24 Ley 27.551 + 11 guide
    assert len(real_chunks) == 97


def test_real_corpus_knows_which_articles_are_repealed_or_amended(
    real_chunks: list[LegalChunk],
) -> None:
    chunks = by_id(real_chunks)

    assert chunks["ccyc_locacion:1202"].status is LegalStatus.REPEALED
    assert chunks["ccyc_locacion:1198"].status is LegalStatus.AMENDED
    assert chunks["ccyc_locacion:1187"].status is LegalStatus.IN_FORCE


def test_real_corpus_marks_the_whole_original_ley_27551_as_repealed(
    real_chunks: list[LegalChunk],
) -> None:
    statuses = {c.status for c in real_chunks if c.corpus == "ley_27551_original"}

    assert statuses == {LegalStatus.REPEALED}
