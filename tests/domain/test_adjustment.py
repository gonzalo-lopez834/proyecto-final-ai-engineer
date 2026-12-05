"""Rent adjustment is pure arithmetic: exact decimals, explicit rounding, no I/O."""

from decimal import Decimal

import pytest

from tenant_copilot.domain.adjustment import (
    AdjustmentResult,
    adjust_by_index_ratio,
    adjust_by_period_variations,
)

D = Decimal


# --- Index ratio (e.g. an index published as a level, like the ICL) ---------------------------


def test_index_ratio_scales_the_rent() -> None:
    result = adjust_by_index_ratio(D("100000"), index_start=D("100"), index_end=D("130"))

    assert result.adjusted_rent == D("130000.00")
    assert result.factor == D("1.3")


def test_index_ratio_rounds_half_up_to_cents() -> None:
    result = adjust_by_index_ratio(D("100000"), index_start=D("3"), index_end=D("4"))

    assert result.adjusted_rent == D("133333.33")


@pytest.mark.parametrize(("start", "end"), [(D("0"), D("10")), (D("-1"), D("10")), (D("10"), D("0"))])
def test_index_ratio_rejects_non_positive_indexes(start: Decimal, end: Decimal) -> None:
    with pytest.raises(ValueError, match="index"):
        adjust_by_index_ratio(D("100000"), index_start=start, index_end=end)


# --- Period variations (e.g. monthly inflation) -----------------------------------------------


def test_period_variations_compound_instead_of_adding() -> None:
    # two months of +10% is 21%, not 20%
    result = adjust_by_period_variations(D("100000"), [D("0.10"), D("0.10")])

    assert result.adjusted_rent == D("121000.00")
    assert result.factor == D("1.21")


def test_no_variations_leaves_the_rent_unchanged() -> None:
    result = adjust_by_period_variations(D("100000"), [])

    assert result.adjusted_rent == D("100000.00")
    assert result.factor == D("1")


def test_negative_variation_lowers_the_rent() -> None:
    result = adjust_by_period_variations(D("100000"), [D("-0.05")])

    assert result.adjusted_rent == D("95000.00")


def test_variation_of_minus_100_percent_or_less_is_rejected() -> None:
    with pytest.raises(ValueError, match="variation"):
        adjust_by_period_variations(D("100000"), [D("-1")])


# --- Shared rules -----------------------------------------------------------------------------


@pytest.mark.parametrize("rent", [D("0"), D("-5")])
def test_rent_must_be_positive(rent: Decimal) -> None:
    with pytest.raises(ValueError, match="rent"):
        adjust_by_period_variations(rent, [D("0.1")])
    with pytest.raises(ValueError, match="rent"):
        adjust_by_index_ratio(rent, index_start=D("1"), index_end=D("2"))


def test_result_keeps_the_original_rent_and_is_immutable() -> None:
    result = adjust_by_period_variations(D("100000"), [D("0.1")])

    assert isinstance(result, AdjustmentResult)
    assert result.original_rent == D("100000")
    with pytest.raises(Exception):  # noqa: B017 - frozen model, exact error type is pydantic's
        result.adjusted_rent = D("1")
