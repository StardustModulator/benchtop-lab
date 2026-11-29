# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact rounding of proportions to percentages for the plain-language text.

A float is read as the shortest decimal that round-trips to it (`repr`), so 0.29 is exactly 29% rather than
28.999999999999996%, and `Decimal` rounding is exact from there. Reading floats this way keeps their order,
which the consistency guarantees in `interpret` rely on.
"""

from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Context, Decimal
from typing import Literal

MINUS = "\N{MINUS SIGN}"
NBSP = "\N{NO-BREAK SPACE}"
MAX_DECIMALS = 17
"""Most decimals ever needed: a float has at most 17 significant digits."""

Rounding = Literal["nearest", "down", "up"]
_MODES = {"nearest": ROUND_HALF_UP, "down": ROUND_FLOOR, "up": ROUND_CEILING}
_CONTEXT = Context(prec=400)  # enough digits for any finite float at MAX_DECIMALS places


def percent(value: float) -> Decimal:
    """`value` (a proportion) as an exact percentage."""
    return Decimal(repr(float(value))) * 100


def round_percent(value: float, decimals: int, rounding: Rounding = "nearest") -> Decimal:
    """`value` as a percentage rounded to `decimals` places; `down`/`up` round towards -inf/+inf."""
    return percent(value).quantize(Decimal(1).scaleb(-decimals), rounding=_MODES[rounding], context=_CONTEXT)


def exact_decimals(value: float) -> int:
    """Fewest decimals that show `value` exactly as a percentage: 0.4 needs 0, 0.425 needs 1."""
    exponent = percent(value).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def number(value: Decimal, decimals: int, *, plus: bool = False) -> str:
    """Format with thousands separators, a true minus sign, and `+` for positive values when `plus` is set."""
    text = f"{abs(value):,.{decimals}f}"
    if value.is_zero():
        return text
    if value < 0:
        return f"{MINUS}{text}"
    return f"+{text}" if plus else text
