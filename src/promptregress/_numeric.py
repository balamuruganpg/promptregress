"""Numerical helpers shared by the run and comparison statistics."""

import math
from collections.abc import Sequence
from fractions import Fraction


def fraction_to_float(value: Fraction) -> float:
    """Round once to a float, returning signed infinity for overflow."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def linear_percentile(ordered: Sequence[float], pct: float, *, divisor: int = 1) -> float:
    """Interpolate sorted values at rank ``pct/100 * (n - 1)``.

    Integer resample totals can share a divisor so their means need only
    be rounded after interpolation.
    """
    rank = (pct / 100.0) * (len(ordered) - 1)
    low_index, high_index = math.floor(rank), math.ceil(rank)
    low, high = ordered[low_index], ordered[high_index]
    weight = rank - low_index
    if isinstance(low, float) and (low_index == high_index or low == high):
        return low
    if (isinstance(low, float) and not math.isfinite(low)) or (
        isinstance(high, float) and not math.isfinite(high)
    ):
        return low * (1.0 - weight) + high * weight
    start, end = Fraction(low), Fraction(high)
    return fraction_to_float((start + (end - start) * Fraction(weight)) / divisor)
