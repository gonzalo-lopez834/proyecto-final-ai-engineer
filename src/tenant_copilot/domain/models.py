"""Domain models: the validated contract shared by the LLM, the tools and the API.

Pure data and rules, no I/O. Every object that crosses a boundary (LLM structured output,
tool input/output, API request/response) is one of these models, so bad data fails early
and loudly instead of flowing through the graph.
"""

from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

DISCLAIMER = (
    "Este informe es orientativo y no reemplaza el asesoramiento de un abogado. "
    "Se basa en la normativa indexada a la fecha de corte indicada."
)


class DomainModel(BaseModel):
    """Base for all domain models: strict, immutable and free of surprise fields."""

    model_config = ConfigDict(
        frozen=True,  # a validated object cannot be mutated behind our back
        extra="forbid",  # an LLM inventing fields is an error, not silently ignored
        str_strip_whitespace=True,
    )


class ClauseType(StrEnum):
    """Kinds of clause the system knows how to review."""

    DURATION = "duration"
    RENT = "rent"
    ADJUSTMENT = "adjustment"
    DEPOSIT = "deposit"
    EARLY_TERMINATION = "early_termination"
    EXPENSES = "expenses"
    REPAIRS = "repairs"
    PAYMENT_NOTICE = "payment_notice"
    OTHER = "other"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class LegalStatus(StrEnum):
    """Currency of a legal article, mirroring the `estado` field of the corpus."""

    IN_FORCE = "in_force"
    AMENDED = "amended"
    REPEALED = "repealed"


class Clause(DomainModel):
    type: ClauseType
    text: str = Field(min_length=1, description="Clause text, copied verbatim from the contract.")


class RentalContract(DomainModel):
    """What extraction managed to read from a contract. Everything may be missing."""

    duration_months: int | None = Field(default=None, gt=0)
    monthly_rent: Decimal | None = Field(default=None, gt=0)
    adjustment_period_months: int | None = Field(default=None, gt=0)
    clauses: list[Clause] = Field(default_factory=list)

    def clauses_of(self, clause_type: ClauseType) -> list[Clause]:
        return [clause for clause in self.clauses if clause.type is clause_type]


class Citation(DomainModel):
    """A legal source backing a finding."""

    law: str = Field(min_length=1, description="Law or code, e.g. 'CCyC' or 'DNU 70/2023'.")
    article: str = Field(min_length=1)
    status: LegalStatus
    chunk_id: str | None = Field(
        default=None, description="Id of the indexed chunk this citation was built from."
    )


class GroundedAnswer(DomainModel):
    """The reply to a legal question: backed by citations, or an explicit "I don't know".

    The two states are mutually exclusive by construction, so a consumer never has to guess
    whether an answer without sources is trustworthy.
    """

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    corpus_cutoff: date | None = Field(
        default=None, description="Most recent verification date among the sources consulted."
    )
    disclaimer: str = DISCLAIMER

    @model_validator(mode="after")
    def _citations_match_answerability(self) -> "GroundedAnswer":
        if self.answerable and not self.citations:
            raise ValueError("an answerable reply must carry at least one citation")
        if not self.answerable and self.citations:
            raise ValueError("a reply that cannot be answered must not carry citations")
        return self


class Finding(DomainModel):
    """One observation about a clause. It must always cite its legal basis."""

    clause_type: ClauseType
    severity: Severity
    explanation: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class ReviewReport(DomainModel):
    findings: list[Finding]
    corpus_cutoff: date = Field(description="Date the indexed legislation was last verified.")
    disclaimer: str = DISCLAIMER
