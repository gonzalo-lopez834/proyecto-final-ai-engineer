"""Turning a free-form question into a safe RediSearch keyword query."""

import pytest

from tenant_copilot.rag.text_query import build_text_query, query_tokens


def test_questions_lose_punctuation_and_filler_words() -> None:
    assert query_tokens("¿Cuánto dura el contrato de alquiler?") == ["dura", "contrato", "alquiler"]


def test_accents_are_kept_and_everything_is_lowercase() -> None:
    assert query_tokens("Locación DEL Inmueble") == ["locación", "inmueble"]


def test_article_numbers_are_kept() -> None:
    assert query_tokens("art. 1198 (CCyC)") == ["art", "1198", "ccyc"]


@pytest.mark.parametrize("hostile", ["@title:(a|b) -c", "foo* ~bar {x} [y]", 'quote" \\ back'])
def test_search_syntax_characters_never_reach_the_query(hostile: str) -> None:
    query = build_text_query(hostile) or ""

    for forbidden in ('"', "~", "*", "{", "}", "[", "]", "\\", "-"):
        assert forbidden not in query.split(":", 1)[-1]


def test_the_query_ors_the_tokens_over_the_searchable_fields() -> None:
    assert build_text_query("plazo del contrato") == "@title|section|text:(plazo|contrato)"


@pytest.mark.parametrize("empty", ["", "   ", "de la el", "¿?!"])
def test_a_question_with_no_meaningful_words_gives_no_query(empty: str) -> None:
    assert build_text_query(empty) is None
