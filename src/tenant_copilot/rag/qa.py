"""Question answering over the legal corpus: grounded, cited, and honest about what it doesn't know."""

from typing import Protocol

from langchain_core.messages import BaseMessage
from pydantic import Field, model_validator

from tenant_copilot.domain.models import Citation, DomainModel, GroundedAnswer
from tenant_copilot.rag.grounding import build_messages, chunk_to_citation, status_warnings
from tenant_copilot.rag.retrieval import RetrievedChunk

NOT_KNOWN_ANSWER = (
    "No lo sé: no encontré en la normativa indexada información que responda esta pregunta."
)


class LLMAnswer(DomainModel):
    """What the LLM must return. It names its sources by id; it never writes citations."""

    can_answer: bool = Field(description="False when the provided articles do not answer it.")
    answer: str = Field(default="", description="The answer in Spanish; empty if can_answer=false.")
    used_ids: list[str] = Field(
        default_factory=list, description="Ids of the provided articles the answer relies on."
    )

    @model_validator(mode="after")
    def _answerable_needs_text_and_sources(self) -> "LLMAnswer":
        if self.can_answer and not self.answer:
            raise ValueError("answer must not be empty when can_answer is true")
        if self.can_answer and not self.used_ids:
            raise ValueError("used_ids must not be empty when can_answer is true")
        return self


class Retriever(Protocol):
    async def search(self, question: str, k: int = 5) -> list[RetrievedChunk]: ...


class StructuredLLM(Protocol):
    async def ainvoke(self, messages: list[BaseMessage]) -> LLMAnswer: ...


async def answer_question(
    question: str, retriever: Retriever, llm: StructuredLLM, k: int = 5
) -> GroundedAnswer:
    """Answer from the retrieved articles only, or say "No lo sé".

    The reply is refused (no citations, `answerable=False`) when nothing was retrieved, when the
    LLM says it cannot answer, or when none of the ids it cites exist in what was retrieved.
    """
    if not question.strip():
        raise ValueError("question must not be blank")
    question = question.strip()

    retrieved = await retriever.search(question, k)
    if not retrieved:
        return _not_known(question)

    result = await llm.ainvoke(build_messages(question, retrieved))
    if not result.can_answer:
        return _not_known(question)

    by_id = {item.chunk.id: item.chunk for item in retrieved}
    seen: set[str] = set()
    citations: list[Citation] = []
    for chunk_id in result.used_ids:
        chunk = by_id.get(chunk_id)
        if chunk is None or chunk_id in seen:  # invented or repeated id: never cited
            continue
        seen.add(chunk_id)
        citations.append(chunk_to_citation(chunk))
    if not citations:
        return _not_known(question)

    return GroundedAnswer(
        question=question,
        answer=result.answer,
        answerable=True,
        citations=citations,
        warnings=status_warnings(citations),
        corpus_cutoff=max(item.chunk.retrieved_on for item in retrieved),
    )


def _not_known(question: str) -> GroundedAnswer:
    return GroundedAnswer(question=question, answer=NOT_KNOWN_ANSWER, answerable=False)
