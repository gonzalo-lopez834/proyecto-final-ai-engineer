"""Question answering: grounded in retrieved articles, with "No lo sé" when they do not answer."""

from datetime import date
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from tenant_copilot.domain.models import LegalStatus
from tenant_copilot.rag.corpus import LegalChunk
from tenant_copilot.rag.qa import NOT_KNOWN_ANSWER, LLMAnswer, answer_question
from tenant_copilot.rag.retrieval import RetrievedChunk


def chunk(article: str, **overrides: Any) -> LegalChunk:
    data: dict[str, Any] = {
        "id": f"ccyc_locacion:{article}",
        "corpus": "ccyc_locacion",
        "law": "CCyC",
        "article": article,
        "title": f"Artículo {article}",
        "status": LegalStatus.IN_FORCE,
        "status_detail": "vigente",
        "text": f"texto del artículo {article}",
        "source_url": "https://example.org",
        "retrieved_on": date(2026, 11, 21),
    } | overrides
    return LegalChunk(**data)


class FakeRetriever:
    def __init__(self, chunks: list[LegalChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int]] = []

    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]:
        self.calls.append((question, k))
        return [RetrievedChunk(chunk=c, score=1.0) for c in self.chunks]


class FakeLLM:
    def __init__(self, answer: LLMAnswer | Exception) -> None:
        self.answer = answer
        self.calls: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: list[BaseMessage]) -> LLMAnswer:
        self.calls.append(messages)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


A, B, REPEALED = chunk("1198"), chunk("1199"), chunk(
    "1202", status=LegalStatus.REPEALED, status_detail="derogado — por el DNU 70/2023"
)


def ok(text: str, *ids: str) -> LLMAnswer:
    return LLMAnswer(can_answer=True, answer=text, used_ids=list(ids))


# --- LLM output contract ----------------------------------------------------------------------


def test_an_answerable_llm_output_needs_text_and_sources() -> None:
    with pytest.raises(ValidationError, match="answer"):
        LLMAnswer(can_answer=True, answer="", used_ids=["a"])
    with pytest.raises(ValidationError, match="used_ids"):
        LLMAnswer(can_answer=True, answer="algo", used_ids=[])


def test_a_refusal_needs_neither_text_nor_sources() -> None:
    assert LLMAnswer(can_answer=False, answer="", used_ids=[]).can_answer is False


# --- Answering --------------------------------------------------------------------------------


async def test_the_answer_is_cited_from_the_retrieved_chunks() -> None:
    result = await answer_question(
        "¿Cuánto dura?", FakeRetriever([A, B]), FakeLLM(ok("Dura lo que pacten.", A.id))
    )

    assert result.answerable is True
    assert result.answer == "Dura lo que pacten."
    assert [(c.law, c.article, c.chunk_id) for c in result.citations] == [("CCyC", "1198", A.id)]
    assert result.warnings == []
    assert result.corpus_cutoff == date(2026, 11, 21)


async def test_citations_follow_the_llm_order_without_duplicates() -> None:
    result = await answer_question(
        "q", FakeRetriever([A, B]), FakeLLM(ok("texto", B.id, A.id, B.id))
    )

    assert [c.chunk_id for c in result.citations] == [B.id, A.id]


async def test_an_id_the_llm_invented_is_dropped_not_cited() -> None:
    result = await answer_question(
        "q", FakeRetriever([A]), FakeLLM(ok("texto", "made:up", A.id))
    )

    assert [c.chunk_id for c in result.citations] == [A.id]


async def test_an_answer_with_no_valid_source_is_not_trusted() -> None:
    result = await answer_question("q", FakeRetriever([A]), FakeLLM(ok("texto", "made:up")))

    assert result.answerable is False
    assert result.answer == NOT_KNOWN_ANSWER
    assert result.citations == []


async def test_when_the_llm_says_it_cannot_answer_the_reply_is_no_lo_se() -> None:
    llm = FakeLLM(LLMAnswer(can_answer=False, answer="", used_ids=[]))

    result = await answer_question("¿capital de Francia?", FakeRetriever([A]), llm)

    assert result.answerable is False
    assert result.answer == NOT_KNOWN_ANSWER
    assert result.citations == []


async def test_nothing_retrieved_means_no_lo_se_without_calling_the_llm() -> None:
    llm = FakeLLM(ok("no debería usarse", A.id))

    result = await answer_question("q", FakeRetriever([]), llm)

    assert result.answerable is False
    assert llm.calls == []


async def test_citing_a_repealed_article_adds_a_visible_warning() -> None:
    result = await answer_question(
        "q", FakeRetriever([REPEALED]), FakeLLM(ok("Estaba regulado así.", REPEALED.id))
    )

    assert result.answerable is True
    assert any("derogado" in warning for warning in result.warnings)


async def test_the_llm_receives_the_question_and_the_retrieved_articles() -> None:
    llm = FakeLLM(ok("texto", A.id))

    await answer_question("¿Cuánto dura?", FakeRetriever([A, B]), llm, k=2)

    human = str(llm.calls[0][-1].content)
    assert "¿Cuánto dura?" in human
    assert A.id in human and B.id in human


async def test_the_retriever_is_asked_for_k_results() -> None:
    retriever = FakeRetriever([A])

    await answer_question("q", retriever, FakeLLM(ok("t", A.id)), k=3)

    assert retriever.calls == [("q", 3)]


async def test_a_blank_question_is_rejected_before_any_call() -> None:
    retriever = FakeRetriever([A])

    with pytest.raises(ValueError, match="question"):
        await answer_question("   ", retriever, FakeLLM(ok("t", A.id)))

    assert retriever.calls == []


async def test_llm_failures_are_not_swallowed() -> None:
    with pytest.raises(RuntimeError, match="provider down"):
        await answer_question("q", FakeRetriever([A]), FakeLLM(RuntimeError("provider down")))
