"""Numerical helpers shared by the run and comparison statistics."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, Context, Decimal, Inexact
from fractions import Fraction

_MEAN_LATENCY_PLACES = 1100


@dataclass(frozen=True)
class RadicalSum:
    """A rational plus positively weighted irrational square roots."""

    rational: Fraction
    roots: tuple[tuple[Fraction, Fraction], ...]

    def bounds(self, bits: int) -> tuple[Fraction, Fraction]:
        scale = 1 << bits
        lower = self.rational
        upper = self.rational
        for square, weight in self.roots:
            root = math.isqrt((square.numerator << (2 * bits)) // square.denominator)
            lower += weight * Fraction(root, scale)
            upper += weight * Fraction(root + 1, scale)
        return lower, upper


def decimal_from_json_number(token: str) -> Decimal:
    """Read a JSON number without imposing Decimal's exponent limit on zero."""
    significand, exponent, _ = token.lower().partition("e")
    if exponent and not significand.strip("-0."):
        return Decimal("-0" if significand.startswith("-") else "0")
    return Decimal(token)


def decimal_spelling(value: int | float | Decimal) -> Decimal:
    """Use the decimal spelling a JSON report would publish."""
    return Decimal(str(value)) if isinstance(value, float) else Decimal(value)


def score_fractions(values: Sequence[float | Decimal]) -> list[Fraction]:
    """Use consistent source units for a group containing precise decimal scores."""
    if any(isinstance(value, Decimal) for value in values):
        return [Fraction(decimal_spelling(value)) for value in values]
    return [Fraction(value) for value in values]


def fraction_to_float(value: Fraction) -> float:
    """Round once to a float, returning signed infinity for overflow."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def terminating_decimal(value: Fraction) -> Decimal:
    """Convert a rational exactly, raising if its decimal expansion repeats."""
    precision = abs(value.numerator).bit_length() + value.denominator.bit_length()
    context = Context(prec=precision)
    context.traps[Inexact] = True
    try:
        return context.divide(Decimal(value.numerator), Decimal(value.denominator))
    except Inexact as exc:
        raise ValueError("value has no exact finite decimal representation") from exc


def exact_decimal_number(value: Fraction, *, exact_float_value: bool = False) -> float | Decimal:
    """Keep a float when its JSON spelling represents the exact value."""
    rounded = fraction_to_float(value)
    if (
        math.isfinite(rounded)
        and Fraction(str(rounded)) == value
        and (not exact_float_value or rounded == value)
    ):
        return rounded
    return terminating_decimal(value)


def is_finite_number(value: int | float | Decimal) -> bool:
    """Check finiteness without converting exact numbers to binary64."""
    if isinstance(value, int):
        return True
    if isinstance(value, Decimal):
        return value.is_finite()
    return math.isfinite(value)


def mean_latency_number(
    value: float | Fraction,
    *,
    precision: int = _MEAN_LATENCY_PLACES,
    exact_float_value: bool = False,
) -> float | Decimal:
    """Keep exact means when they terminate, rounding repeating means once."""
    if isinstance(value, float):
        return value
    try:
        return exact_decimal_number(value, exact_float_value=exact_float_value)
    except ValueError:
        numerator, denominator = Decimal(value.numerator), Decimal(value.denominator)
        # Share an absolute resolution covering even the smallest binary64
        # latency (1074 fractional decimal places), with room for division.
        # Grow beyond that for exact decimal inputs with larger denominators.
        precision = max(precision, 2 * denominator.adjusted() + 2)
        magnitude = Context(prec=1, rounding=ROUND_DOWN).divide(numerator, denominator).adjusted()
        context = Context(prec=precision + max(0, magnitude + 1))
        return context.divide(numerator, denominator)


def mean_latency_numbers(
    values: Sequence[float | Fraction],
    *,
    published: Sequence[float | Decimal] | None = None,
    exact_float_value: bool = False,
) -> list[float | Decimal]:
    """Keep independently rounded means when their order is faithful.

    If two arbitrary-precision means are closer than that resolution, round
    them at a common resolution derived from their exact denominators.
    """
    numbers = (
        list(published)
        if published is not None
        else [mean_latency_number(value, exact_float_value=exact_float_value) for value in values]
    )
    ordered = sorted(
        (Fraction(value), decimal_spelling(number))
        for value, number in zip(values, numbers, strict=True)
        if not isinstance(value, float) or math.isfinite(value)
    )
    if all(
        (left == right and shown_left == shown_right) or (left < right and shown_left < shown_right)
        for (left, shown_left), (right, shown_right) in zip(ordered, ordered[1:])
    ):
        return numbers

    # Two distinct rationals a/b and c/d differ by at least 1/(b*d).
    # Round at a finer shared absolute resolution than that separation.
    digits = max(Decimal(value.denominator).adjusted() + 1 for value, _ in ordered)
    precision = max(_MEAN_LATENCY_PLACES, 2 * digits)
    return [
        mean_latency_number(value, precision=precision, exact_float_value=exact_float_value)
        for value in values
    ]


def sqrt_ratio(numerator: int, denominator: int) -> float:
    """Round the square root of a nonnegative ratio directly to binary64."""
    if not numerator:
        return 0.0
    # Locate the result's binade to determine its float spacing.
    log_ratio = numerator.bit_length() - denominator.bit_length()
    if (numerator << max(0, -log_ratio)) < (denominator << max(0, log_ratio)):
        log_ratio -= 1
    exponent = max(-1074, log_ratio // 2 - 52)
    numerator <<= max(0, -2 * exponent)
    denominator <<= max(0, 2 * exponent)

    # Find the integer significand, then compare to the exact midpoint
    # between it and its successor. Resolve exact ties toward even.
    significand = math.isqrt(numerator // denominator)
    midpoint_squared = denominator * (2 * significand + 1) ** 2
    if 4 * numerator > midpoint_squared or (4 * numerator == midpoint_squared and significand % 2):
        significand += 1
    return math.ldexp(float(significand), exponent)


def binary_units(values: Sequence[float | Fraction]) -> tuple[list[int], int]:
    """Express exact rationals as integer multiples of one common unit."""
    ratios = [value.as_integer_ratio() for value in values]
    denominator = math.lcm(*(divisor for _, divisor in ratios))
    return [numerator * (denominator // divisor) for numerator, divisor in ratios], denominator


def cosine_products(
    left: Sequence[float | Fraction], right: Sequence[float | Fraction]
) -> tuple[int, int]:
    """Return the exact dot product and product of squared norms in common units."""
    left_units, _ = binary_units(left)
    right_units, _ = binary_units(right)
    dot = sum(a * b for a, b in zip(left_units, right_units, strict=True))
    norms = sum(a * a for a in left_units) * sum(b * b for b in right_units)
    return dot, norms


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
    return f"{sign}{Decimal(whole):f}.{frac:0{places}d}"


def linear_percentile(
    ordered: Sequence[int | float],
    probability: Fraction | float,
    *,
    divisor: int | Fraction = 1,
) -> float:
    """Interpolate sorted values at rank ``probability * (n - 1)``.

    Integer resample totals can share a divisor to restore the original
    units and round once after interpolation.
    """
    interpolated = interpolated_percentile(ordered, probability)
    if isinstance(interpolated, float):
        return interpolated / divisor
    return fraction_to_float(interpolated / divisor)


def interpolated_percentile(
    ordered: Sequence[int | float | Decimal], probability: Fraction | float
) -> Fraction | float:
    """Return the exact interpolation of finite endpoints."""
    rank = Fraction(probability) * (len(ordered) - 1)
    low_index, high_index = math.floor(rank), math.ceil(rank)
    low, high = ordered[low_index], ordered[high_index]
    weight = rank - low_index
    if isinstance(low, float) and not math.isfinite(low):
        if low == high or is_finite_number(high):
            return low
        return low * float(1 - weight) + float(high) * float(weight)
    if isinstance(high, float) and not math.isfinite(high):
        return high
    start, end = Fraction(low), Fraction(high)
    return start + (end - start) * weight


def population_sd(values: Sequence[float | Fraction]) -> float:
    """Population standard deviation. Divide by N. An empty input is ``0``."""
    count = len(values)
    if count == 0:
        return 0.0
    units, denominator = binary_units(values)
    total = sum(units)
    variance_numerator = count * sum(unit**2 for unit in units) - total**2
    return sqrt_ratio(variance_numerator, (count * denominator) ** 2)
