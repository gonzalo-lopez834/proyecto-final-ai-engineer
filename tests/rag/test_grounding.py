"""Grounding: citations are built from retrieved chunks, never from text the LLM wrote."""

from datetime import date
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.grounding import (
    build_messages,
    chunk_to_citation,
    format_context,
    status_warnings,
)
from tenant_copilot.rag.retrieval import RetrievedChunk


def chunk(chunk_id: str = "ccyc_locacion:1198", **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": chunk_id,
        "corpus": "ccyc_locacion",
        "law": "CCyC",
        "article": "1198",
        "title": "Artículo 1198 — Plazo de la locación de inmueble",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": "El plazo será el que las partes hayan establecido.",
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


def retrieved(*chunks: LegalChunk) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunk=c, score=1.0) for c in chunks]


# --- Citations --------------------------------------------------------------------------------


def test_a_citation_carries_the_law_article_status_and_chunk_id() -> None:
    citation = chunk_to_citation(chunk(status=LegalStatus.AMENDED))

    assert (citation.law, citation.article) == ("CCyC", "1198")
    assert citation.status is LegalStatus.AMENDED
    assert citation.chunk_id == "ccyc_locacion:1198"


def test_entries_without_an_article_number_are_cited_by_topic_then_title() -> None:
    by_topic = chunk("guide:plazos", article=None, topic="Plazos", title="Ley simple — Plazos")
    by_title = chunk("guide:x", article=None, topic=None, title="Ley simple — Otra cosa")

    assert chunk_to_citation(by_topic).article == "Plazos"
    assert chunk_to_citation(by_title).article == "Ley simple — Otra cosa"


# --- Context given to the LLM -----------------------------------------------------------------


def test_context_lists_each_article_with_its_id_status_and_text() -> None:
    text = format_context(
        retrieved(
            chunk(),
            chunk("ccyc_locacion:1202", article="1202", status=LegalStatus.REPEALED, text="(sin texto)"),
        )
    )

    assert "[ccyc_locacion:1198]" in text
    assert "[ccyc_locacion:1202]" in text
    assert "El plazo será el que las partes hayan establecido." in text
    assert "vigente" in text
    assert "derogado" in text


def test_the_status_label_tells_the_llm_about_amended_articles() -> None:
    assert "sustituido" in format_context(retrieved(chunk(status=LegalStatus.AMENDED)))


# --- Warnings ---------------------------------------------------------------------------------


def test_citing_a_repealed_article_produces_a_warning() -> None:
    repealed = chunk_to_citation(
        chunk("ccyc_locacion:1202", article="1202", status=LegalStatus.REPEALED)
    )

    warnings = status_warnings([repealed])

    assert len(warnings) == 1
    assert "1202" in warnings[0] and "derogado" in warnings[0]


def test_citing_an_amended_article_produces_a_warning() -> None:
    warnings = status_warnings([chunk_to_citation(chunk(status=LegalStatus.AMENDED))])

    assert len(warnings) == 1
    assert "1198" in warnings[0] and "modificado" in warnings[0]


def test_articles_in_force_produce_no_warning_and_duplicates_collapse() -> None:
    in_force = chunk_to_citation(chunk())
    amended = chunk_to_citation(chunk(status=LegalStatus.AMENDED))

    assert status_warnings([in_force]) == []
    assert len(status_warnings([amended, amended])) == 1


# --- Messages ---------------------------------------------------------------------------------


def test_messages_are_a_system_prompt_then_the_question_with_its_context() -> None:
    messages = build_messages("¿Cuánto dura el contrato?", retrieved(chunk()))

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[-1], HumanMessage)
    human = str(messages[-1].content)
    assert "¿Cuánto dura el contrato?" in human
    assert "[ccyc_locacion:1198]" in human


def test_the_system_prompt_forbids_answering_beyond_the_given_articles() -> None:
    system = str(build_messages("q", retrieved(chunk()))[0].content).lower()

    assert "únicamente" in system or "solo" in system
    assert "can_answer" in system
