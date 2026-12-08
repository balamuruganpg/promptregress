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


def linear_percentile(
    ordered: Sequence[int | float], probability: Fraction | float, *, divisor: int | Fraction = 1
) -> float:
    """Interpolate sorted values at rank ``probability * (n - 1)``.

    Integer resample totals can share a divisor to restore the original
    units and round once after interpolation.
    """
    rank = Fraction(probability) * (len(ordered) - 1)
    low_index, high_index = math.floor(rank), math.ceil(rank)
    low, high = ordered[low_index], ordered[high_index]
    weight = rank - low_index
    if divisor == 1 and isinstance(low, float) and low == high:
        return low
    if (isinstance(low, float) and not math.isfinite(low)) or (
        isinstance(high, float) and not math.isfinite(high)
    ):
        return low * float(1 - weight) + high * float(weight)
    start, end = Fraction(low), Fraction(high)
    return fraction_to_float((start + (end - start) * weight) / divisor)
