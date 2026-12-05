"""Domain models are the validated contract between the LLM, the tools and the API."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tenant_copilot.domain.models import (
    DISCLAIMER,
    Citation,
    Clause,
    ClauseType,
    Finding,
    GroundedAnswer,
    LegalStatus,
    RentalContract,
    ReviewReport,
    Severity,
)


def make_citation(**overrides: object) -> Citation:
    data = {"law": "CCyC", "article": "1198", "status": LegalStatus.IN_FORCE} | overrides
    return Citation(**data)


def make_finding(**overrides: object) -> Finding:
    data = {
        "clause_type": ClauseType.DURATION,
        "severity": Severity.WARNING,
        "explanation": "The clause sets a duration the regulation does not cover.",
        "citations": [make_citation()],
    } | overrides
    return Finding(**data)


# --- Clause -----------------------------------------------------------------------------------


def test_clause_keeps_the_verbatim_text() -> None:
    clause = Clause(type=ClauseType.RENT, text="  El alquiler mensual es de $300.000.  ")

    assert clause.text == "El alquiler mensual es de $300.000."


def test_clause_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError, match="type"):
        Clause(type="made_up", text="x")


def test_clause_rejects_empty_text() -> None:
    with pytest.raises(ValidationError, match="text"):
        Clause(type=ClauseType.OTHER, text="   ")


def test_models_reject_unexpected_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Clause(type=ClauseType.OTHER, text="x", invented="field")


def test_models_are_immutable() -> None:
    clause = Clause(type=ClauseType.OTHER, text="x")

    with pytest.raises(ValidationError):
        clause.text = "changed"


# --- RentalContract ---------------------------------------------------------------------------


def test_contract_fields_are_optional_because_extraction_may_miss_them() -> None:
    contract = RentalContract()

    assert contract.duration_months is None
    assert contract.monthly_rent is None
    assert contract.clauses == []


def test_contract_rent_is_decimal_and_positive() -> None:
    assert RentalContract(monthly_rent="350000.50").monthly_rent == Decimal("350000.50")

    with pytest.raises(ValidationError, match="monthly_rent"):
        RentalContract(monthly_rent=0)


def test_contract_duration_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="duration_months"):
        RentalContract(duration_months=-12)


def test_contract_returns_clauses_of_a_given_type() -> None:
    rent = Clause(type=ClauseType.RENT, text="rent")
    other = Clause(type=ClauseType.OTHER, text="other")
    contract = RentalContract(clauses=[rent, other])

    assert contract.clauses_of(ClauseType.RENT) == [rent]


# --- Citation and Finding ---------------------------------------------------------------------


def test_citation_requires_law_and_article() -> None:
    with pytest.raises(ValidationError):
        Citation(law="", article="1198", status=LegalStatus.IN_FORCE)
    with pytest.raises(ValidationError):
        Citation(law="CCyC", article="", status=LegalStatus.IN_FORCE)


def test_citation_status_must_be_known() -> None:
    with pytest.raises(ValidationError, match="status"):
        make_citation(status="maybe")


def test_finding_without_citations_is_rejected() -> None:
    with pytest.raises(ValidationError, match="citations"):
        make_finding(citations=[])


def test_finding_accepts_a_cited_explanation() -> None:
    finding = make_finding()

    assert finding.citations[0].article == "1198"
    assert finding.severity is Severity.WARNING


# --- ReviewReport -----------------------------------------------------------------------------


def test_report_always_carries_the_legal_disclaimer() -> None:
    report = ReviewReport(findings=[make_finding()], corpus_cutoff=date(2026, 11, 21))

    assert report.disclaimer == DISCLAIMER
    assert "abogado" in DISCLAIMER


def test_report_requires_the_corpus_cutoff_date() -> None:
    with pytest.raises(ValidationError, match="corpus_cutoff"):
        ReviewReport(findings=[])


def test_report_serializes_to_json_and_back() -> None:
    report = ReviewReport(findings=[make_finding()], corpus_cutoff=date(2026, 11, 21))

    assert ReviewReport.model_validate_json(report.model_dump_json()) == report


# --- Grounded answers -------------------------------------------------------------------------


def test_an_answerable_reply_must_carry_citations() -> None:
    with pytest.raises(ValidationError, match="citation"):
        GroundedAnswer(question="¿q?", answer="algo", answerable=True)


def test_a_reply_that_cannot_be_answered_must_not_carry_citations() -> None:
    with pytest.raises(ValidationError, match="citations"):
        GroundedAnswer(
            question="¿q?", answer="No lo sé", answerable=False, citations=[make_citation()]
        )


def test_valid_grounded_replies_keep_the_disclaimer() -> None:
    cited = GroundedAnswer(
        question="¿q?", answer="algo", answerable=True, citations=[make_citation()]
    )
    unknown = GroundedAnswer(question="¿q?", answer="No lo sé", answerable=False)

    assert cited.disclaimer == unknown.disclaimer == DISCLAIMER
    assert cited.citations[0].chunk_id is None  # optional: manual citations need no chunk
