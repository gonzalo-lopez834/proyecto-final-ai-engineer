"""Rent adjustment arithmetic.

Pure functions over exact decimals: no I/O and no legal rules. Which index applies and how often
the rent may be adjusted is decided by the contract and the regulation (checked elsewhere); the
index values themselves are fetched by the MCP server. This module only does the math.
"""

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from tenant_copilot.domain.models import DomainModel

CENTS = Decimal("0.01")


class AdjustmentResult(DomainModel):
    original_rent: Decimal
    adjusted_rent: Decimal
    factor: Decimal


def adjust_by_index_ratio(
    rent: Decimal, *, index_start: Decimal, index_end: Decimal
) -> AdjustmentResult:
    """Scale the rent by the ratio of an index published as a level (end / start)."""
    _require_positive_rent(rent)
    if index_start <= 0 or index_end <= 0:
        raise ValueError("index values must be positive")
    return _result(rent, index_end / index_start)


def adjust_by_period_variations(rent: Decimal, variations: Sequence[Decimal]) -> AdjustmentResult:
    """Compound successive period variations given as fractions (0.025 means +2.5%)."""
    _require_positive_rent(rent)
    factor = Decimal(1)
    for variation in variations:
        if variation <= -1:
            raise ValueError("each variation must be greater than -1 (-100%)")
        factor *= 1 + variation
    return _result(rent, factor)


def _require_positive_rent(rent: Decimal) -> None:
    if rent <= 0:
        raise ValueError("rent must be positive")


def _result(rent: Decimal, factor: Decimal) -> AdjustmentResult:
    adjusted = (rent * factor).quantize(CENTS, rounding=ROUND_HALF_UP)
    return AdjustmentResult(original_rent=rent, adjusted_rent=adjusted, factor=factor)
