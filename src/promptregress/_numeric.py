"""Numerical helpers shared by the run and comparison statistics."""

import math
from collections.abc import Sequence
from decimal import Context, Decimal
from fractions import Fraction


def fraction_to_float(value: Fraction) -> float:
    """Round once to a float, returning signed infinity for overflow."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def terminating_decimal(value: Fraction) -> Decimal:
    """Convert a rational whose denominator has only factors of 2 and 5."""
    precision = abs(value.numerator).bit_length() + value.denominator.bit_length()
    return Context(prec=precision).divide(Decimal(value.numerator), Decimal(value.denominator))


def binary_units(values: Sequence[float | Fraction]) -> tuple[list[int], int]:
    """Express binary rationals as integer multiples of one common unit."""
    ratios = [value.as_integer_ratio() for value in values]
    denominator = max((divisor for _, divisor in ratios), default=1)
    return [numerator * (denominator // divisor) for numerator, divisor in ratios], denominator


def format_fraction(value: Fraction, places: int) -> str:
    """Round an exact rational half-even to ``places`` digits after the point."""
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    scale = 10**places
    quotient, remainder = divmod(magnitude.numerator * scale, magnitude.denominator)
    if remainder * 2 > magnitude.denominator or (
        remainder * 2 == magnitude.denominator and quotient % 2 == 1
    ):
        quotient += 1
    whole, frac = divmod(quotient, scale)
    return f"{sign}{whole}.{frac:0{places}d}"


def linear_percentile(
    ordered: Sequence[int | float],
    probability: Fraction | float,
    *,
    divisor: int | Fraction = 1,
    preserve_integer: bool = False,
) -> int | float:
    """Interpolate sorted values at rank ``probability * (n - 1)``.

    Integer resample totals can share a divisor to restore the original
    units and round once after interpolation. With ``preserve_integer``,
    interpolation of integer observations can return an integer to avoid
    rounding an integral result.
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
    interpolated = (start + (end - start) * weight) / divisor
    rounded = fraction_to_float(interpolated)
    if (
        preserve_integer
        and isinstance(low, int)
        and isinstance(high, int)
        and interpolated.denominator == 1
        and interpolated.numerator != rounded
    ):
        return interpolated.numerator
    return rounded
