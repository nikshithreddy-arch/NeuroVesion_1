#!/usr/bin/env python3
"""The one rounding helper for every number that goes into the paper.

A value enters as the string stored in a committed CSV and stays in Decimal until it is printed:

    Decimal(csv_string)  ->  any scaling or averaging in Decimal  ->  quantize(..., ROUND_HALF_UP)

Floats are refused (TypeError), because a float has already lost the stored decimal value: Decimal("16.825") rounds to
16.83, while f"{16.825:.2f}" depends on the nearest binary fraction. Imported by scripts/generate_paper_tables.py and
scripts/audit_paper_numbers.py. Standard library only.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable, List, Union

Exact = Union[str, int, Decimal]
HUNDRED = Decimal("100")


def dec(x: Exact) -> Decimal:
    """Exact Decimal of a CSV string (or of an int / Decimal). Floats, NaN and infinities are refused."""
    if isinstance(x, bool) or not isinstance(x, (str, int, Decimal)):
        raise TypeError(f"paper numbers must come from CSV strings, got {type(x).__name__}: {x!r}")
    d = Decimal(x.strip() if isinstance(x, str) else x)
    if not d.is_finite():
        raise ValueError(f"not a finite number: {x!r}")
    return d


def rnd(x: Exact, dp: int, plus: bool = False) -> str:
    """x rounded half up (away from zero) to dp decimals, as text. Never prints a negative zero."""
    q = dec(x).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP)
    if q.is_zero():
        q = abs(q)
    return f"{q:+f}" if plus and not q.is_zero() else f"{q:f}"


def pct(x: Exact) -> Decimal:
    """Fraction -> percent, in Decimal."""
    return dec(x) * HUNDRED


def _all(xs: Iterable[Exact]) -> List[Decimal]:
    return [dec(x) for x in xs]


def mean(xs: Iterable[Exact]) -> Decimal:
    v = _all(xs)
    return sum(v, Decimal(0)) / Decimal(len(v))


def sample_sd(xs: Iterable[Exact]) -> Decimal:
    """Sample SD (ddof = 1), in Decimal."""
    v = _all(xs)
    m = mean(v)
    return (sum(((x - m) ** 2 for x in v), Decimal(0)) / Decimal(len(v) - 1)).sqrt()
