"""Analyst tool: recompute a rent adjustment with exact decimals.

LLMs make arithmetic mistakes, so every number in the analysis comes from this tool instead of
from the model. The math lives in `domain.adjustment`; this module only validates the call.
"""

import json
from collections.abc import Sequence
from decimal import Decimal
from typing import Self

from langchain_core.tools import StructuredTool
from pydantic import Field, model_validator

from tenant_copilot.domain.adjustment import adjust_by_index_ratio, adjust_by_period_variations
from tenant_copilot.domain.models import DomainModel


class AdjustmentInput(DomainModel):
    rent: Decimal = Field(gt=0, description="Current monthly rent, e.g. '350000'.")
    index_start: Decimal | None = Field(
        default=None, description="Index level at the start of the period (use with index_end)."
    )
    index_end: Decimal | None = Field(
        default=None, description="Index level at the end of the period (use with index_start)."
    )
    variations: list[Decimal] | None = Field(
        default=None,
        description="Successive period variations as fractions, e.g. ['0.025', '0.03'] for +2.5% then +3%.",
    )

    @model_validator(mode="after")
    def _exactly_one_method(self) -> Self:
        has_index = self.index_start is not None or self.index_end is not None
        if has_index and (self.index_start is None or self.index_end is None):
            raise ValueError("index_start and index_end must be given together")
        if has_index == (self.variations is not None):
            raise ValueError("give exactly one method: index_start/index_end or variations")
        return self


async def _calculate(
    rent: Decimal,
    index_start: Decimal | None = None,
    index_end: Decimal | None = None,
    variations: Sequence[Decimal] | None = None,
) -> str:
    try:
        if variations is not None:
            result = adjust_by_period_variations(rent, variations)
        else:
            assert index_start is not None and index_end is not None  # guaranteed by the schema
            result = adjust_by_index_ratio(rent, index_start=index_start, index_end=index_end)
    except ValueError as error:
        # The agent can read this and correct its call; raising would abort the whole run.
        return json.dumps({"error": str(error)})
    return result.model_dump_json()


calculate_rent_adjustment = StructuredTool.from_function(
    coroutine=_calculate,
    name="calculate_rent_adjustment",
    description=(
        "Recompute a rental price adjustment with exact decimal arithmetic. Pass the current "
        "rent and EITHER an index_start/index_end pair OR a list of period variations. Returns "
        "original_rent, adjusted_rent (rounded to cents) and the factor applied. Always use this "
        "instead of calculating by hand."
    ),
    args_schema=AdjustmentInput,
)
