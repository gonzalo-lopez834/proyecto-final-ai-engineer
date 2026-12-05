"""The analyst's tool: rent adjustment with exact decimals and validated inputs."""

import json
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from tenant_copilot.tools.rent_adjustment import (
    AdjustmentInput,
    calculate_rent_adjustment,
)


async def run(**args: Any) -> dict[str, Any]:
    return json.loads(await calculate_rent_adjustment.ainvoke(args))


async def test_it_adjusts_by_the_ratio_of_two_index_values() -> None:
    result = await run(rent="100000", index_start="200", index_end="250")

    assert result["original_rent"] == "100000"
    assert Decimal(result["adjusted_rent"]) == Decimal("125000.00")
    assert Decimal(result["factor"]) == Decimal("1.25")


async def test_it_compounds_period_variations() -> None:
    result = await run(rent="100000", variations=["0.10", "0.10"])

    assert Decimal(result["adjusted_rent"]) == Decimal("121000.00")


async def test_amounts_are_exact_decimals_not_floats() -> None:
    result = await run(rent="100000.10", variations=["0.1"])

    assert Decimal(result["adjusted_rent"]) == Decimal("110000.11")


def test_exactly_one_adjustment_method_must_be_given() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        AdjustmentInput(rent=Decimal(1000))
    with pytest.raises(ValidationError, match="exactly one"):
        AdjustmentInput(
            rent=Decimal(1000),
            index_start=Decimal(1),
            index_end=Decimal(2),
            variations=[Decimal("0.1")],
        )


def test_index_values_must_come_as_a_pair() -> None:
    with pytest.raises(ValidationError, match="index_start and index_end"):
        AdjustmentInput(rent=Decimal(1000), index_start=Decimal(1))


@pytest.mark.parametrize("rent", ["0", "-5"])
def test_rent_must_be_positive(rent: str) -> None:
    with pytest.raises(ValidationError):
        AdjustmentInput(rent=Decimal(rent), variations=[Decimal("0.1")])


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AdjustmentInput(rent=Decimal(1), variations=[Decimal("0.1")], eval="1+1")  # type: ignore[call-arg]


async def test_a_domain_error_is_reported_to_the_agent_not_raised() -> None:
    result = await run(rent="1000", variations=["-1"])

    assert "error" in result
    assert "variation" in result["error"]
