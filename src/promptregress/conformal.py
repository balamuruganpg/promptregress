"""Split-conformal threshold for LLM-judge pass/fail decisions.

Given calibration pairs ``(score, label)`` — a judge score in ``[0, 1]`` and a
gold pass/fail bit — :func:`calibrate_threshold` returns the score cut that
controls the false-pass rate at a user-chosen ``alpha`` under exchangeability.

A false pass is a gold-fail example the judge still passes. The nonconformity
score of a gold-fail example is the judge score itself (higher is more
pass-like). Pass-class rows do not enter the quantile; they are Mondrian /
class-conditional conformal on the fail class.

The cut is the standard split-conformal quantile: the
``k = ceil((n + 1) (1 - alpha))``-th order statistic of the ``n`` gold-fail
scores (the empirical quantile at level ``k / n``). When ``k > n`` the
quantile is ``+inf`` and the judge must never pass. That is the usual
``+inf`` padding of the calibration bag.

Simplifications, stated here so the numbers are not read as more than they
are:

- The finite-sample guarantee is ``P(s_new > threshold) <= guaranteed_bound``
  for a new gold-fail score exchangeable with the calibration fail scores.
  ``guaranteed_bound`` is ``floor(alpha * (n + 1)) / (n + 1)``, which is at
  most ``alpha``. The guarantee needs exchangeability (or i.i.d. as a
  special case). It does not need a well-calibrated judge, a Gaussian
  score, or a large ``n``.
- Prediction uses ``score >= threshold``. A score tied at the threshold is
  a pass. Equal scores sort as equal, so the ``k``-th order statistic is
  the unique value at that rank. The exchangeability bound is for the
  strict tail ``s_new > threshold``; atoms at the threshold can raise the
  observed false-pass rate by that point mass.
- ``n`` is the number of gold-fail calibration rows, not the number of
  pairs. All-pass input yields ``n = 0``, ``threshold = +inf``, and
  empirical error 0.
- The bound is for a new fail example, not for the empirical rate on a
  finite test set, and not for false-fails (gold pass, judge fail).
- Scores outside ``[0, 1]`` or non-finite scores are rejected. Labels must
  be the integers ``0`` and ``1``; ``True`` / ``False`` are not accepted.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Context, Decimal
from fractions import Fraction

from promptregress._numeric import (
    aligned_decimals,
    decimal_spelling,
    exact_decimal_number,
    is_finite_number,
)
from promptregress.gate import _fmt_precise

_Number = float | Decimal


@dataclass(frozen=True)
class ConformalResult:
    """Split-conformal false-pass threshold fit on gold-fail scores.

    ``n`` is the number of gold-fail calibration scores. ``threshold`` is
    ``+inf`` when no finite cut meets the bound (never pass).
    ``guaranteed_bound`` is ``floor(alpha * (n + 1)) / (n + 1)``.
    ``empirical_error_rate`` is the false-pass rate of this threshold on
    the same calibration fail scores (ties at the threshold count as pass).
    """

    threshold: _Number
    n: int
    alpha: _Number
    guaranteed_bound: _Number
    empirical_error_rate: float


@dataclass(frozen=True)
class ConformalEvaluation:
    """Empirical false-pass rate and fail-class coverage at a threshold.

    ``coverage`` is ``1 - false_pass_rate`` on gold-fail rows. When there
    are no gold-fail rows both rates are 0 and 1 respectively.
    """

    n: int
    n_fail: int
    n_false_pass: int
    n_false_fail: int
    false_pass_rate: float
    coverage: float


def calibrate_threshold(
    scores: Sequence[_Number],
    labels: Sequence[int],
    alpha: _Number,
) -> ConformalResult:
    """Fit a split-conformal score threshold that bounds the false-pass rate.

    ``scores`` are judge scores in ``[0, 1]``. ``labels`` are gold bits
    (``1`` pass, ``0`` fail). ``alpha`` is the target false-pass level in
    ``(0, 1)``.

    The threshold is the ``ceil((n + 1) (1 - alpha))``-th order statistic of
    the gold-fail scores, or ``+inf`` when that index is ``n + 1``.
    """
    values, bits = _pairs(scores, labels)
    level = _alpha(alpha)
    fail_scores = [score for score, label in zip(values, bits, strict=True) if label == 0]
    n = len(fail_scores)
    threshold = _fail_threshold(fail_scores, level)
    bound = _guaranteed_bound(n, level)
    return ConformalResult(
        threshold=threshold,
        n=n,
        alpha=level,
        guaranteed_bound=bound,
        empirical_error_rate=_false_pass_rate(values, bits, threshold),
    )


def predict_pass(score: _Number, threshold: _Number) -> bool:
    """Return True when ``score >= threshold``.

    A ``+inf`` threshold never passes a finite score. Ties at a finite
    threshold count as pass. Non-finite scores raise ``ValueError``.
    ``threshold`` must be finite or ``+inf``.
    """
    value = _score(score)
    cut = _predict_threshold(threshold)
    return _passes_cut(value, cut)


def evaluate_threshold(
    scores: Sequence[_Number],
    labels: Sequence[int],
    threshold: _Number,
) -> ConformalEvaluation:
    """Empirical coverage and false-pass error of ``threshold`` on held-out pairs.

    Pass is ``score >= threshold``, the same rule as :func:`predict_pass`.
    """
    values, bits = _pairs(scores, labels)
    cut = _predict_threshold(threshold)
    n_fail = 0
    n_false_pass = 0
    n_false_fail = 0
    for score, label in zip(values, bits, strict=True):
        passed = _passes_cut(score, cut)
        if label == 0:
            n_fail += 1
            if passed:
                n_false_pass += 1
        elif not passed:
            n_false_fail += 1
    if n_fail == 0:
        false_pass_rate = 0.0
        coverage = 1.0
    else:
        false_pass_rate = n_false_pass / n_fail
        coverage = 1.0 - false_pass_rate
    return ConformalEvaluation(
        n=len(values),
        n_fail=n_fail,
        n_false_pass=n_false_pass,
        n_false_fail=n_false_fail,
        false_pass_rate=false_pass_rate,
        coverage=coverage,
    )


def conformal_to_dict(result: ConformalResult) -> dict[str, object]:
    """JSON-ready conformal result. An infinite threshold is ``None``."""
    threshold: _Number | None
    if is_finite_number(result.threshold):
        threshold = result.threshold
    else:
        threshold = None
    return {
        "alpha": _replay_alpha(result),
        "n": result.n,
        "threshold": threshold,
        "guaranteed_bound": result.guaranteed_bound,
        "empirical_error_rate": result.empirical_error_rate,
    }


def format_conformal(result: ConformalResult) -> list[str]:
    """Human lines for a conformal block (no trailing blank)."""
    return [
        "conformal",
        f"alpha={_fmt_precise(_replay_alpha(result))}",
        f"n={result.n}",
        f"threshold={_fmt_threshold(result.threshold)}",
        f"guaranteed_bound={_fmt_precise(result.guaranteed_bound)}",
        f"empirical_error={_fmt_precise(result.empirical_error_rate)}",
    ]


def _replay_alpha(result: ConformalResult) -> _Number:
    """Keep the fitted rank when a printed float alpha is read as a Decimal."""
    alpha = result.alpha
    if isinstance(alpha, float):
        if _allowed_tail_count(result.n, decimal_spelling(alpha)) != _allowed_tail_count(
            result.n, alpha
        ):
            return Decimal.from_float(alpha)
    return alpha


def _fail_threshold(fail_scores: list[_Number], alpha: _Number) -> _Number:
    n = len(fail_scores)
    rank = _split_conformal_rank(n, alpha)
    if rank > n:
        return math.inf
    # Equal scores, including a float and Decimal.from_float of that float,
    # share one rank. The original value at that rank is the threshold.
    keys = aligned_decimals(fail_scores)
    order = sorted(range(n), key=lambda index: (keys[index], index))
    return fail_scores[order[rank - 1]]


def _split_conformal_rank(n: int, alpha: _Number) -> int:
    """1-based index ``k = ceil((n + 1) (1 - alpha))``.

    ``k == n + 1`` means the quantile is ``+inf``. ``n == 0`` returns 1.
    """
    return n + 1 - _allowed_tail_count(n, alpha)


def _allowed_tail_count(n: int, alpha: _Number) -> int:
    # Compute floor((n+1)*alpha) exactly for the supplied number. An epsilon
    # or a rounded product can admit an extra rank and violate bound <= alpha.
    if isinstance(alpha, Decimal) and alpha.adjusted() + Decimal(n + 1).adjusted() < -1:
        # The product is below one without constructing alpha's denominator.
        return 0
    numerator, denominator = alpha.as_integer_ratio()
    return ((n + 1) * numerator) // denominator


def _guaranteed_bound(n: int, alpha: _Number) -> _Number:
    allowed = _allowed_tail_count(n, alpha)
    exact = Fraction(allowed, n + 1)
    try:
        return exact_decimal_number(exact, exact_float_value=True)
    except ValueError:
        # A repeating rank probability needs a conservative approximation.
        pass
    bound = allowed / (n + 1)
    if Fraction(str(bound)) < exact or bound < exact:
        bound = math.nextafter(bound, math.inf)
    level = decimal_spelling(alpha)
    if isinstance(alpha, float) and _allowed_tail_count(n, level) != allowed:
        level = Decimal.from_float(alpha)
    if bound <= alpha and decimal_spelling(bound) <= level:
        return bound
    # No sufficiently precise float spelling fits below the supplied alpha.
    context = Context(prec=max(34, len(level.as_tuple().digits)), rounding=ROUND_CEILING)
    return context.divide(Decimal(allowed), Decimal(n + 1))


def _false_pass_rate(scores: Sequence[_Number], labels: Sequence[int], threshold: _Number) -> float:
    n_fail = 0
    n_false_pass = 0
    for score, label in zip(scores, labels, strict=True):
        if label == 0:
            n_fail += 1
            if _passes_cut(score, threshold):
                n_false_pass += 1
    if n_fail == 0:
        return 0.0
    return n_false_pass / n_fail


def _pairs(scores: Sequence[_Number], labels: Sequence[int]) -> tuple[list[_Number], list[int]]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    if len(scores) == 0:
        raise ValueError("conformal calibration requires at least one pair")
    values = [_score(score) for score in scores]
    bits = [_label(label) for label in labels]
    return values, bits


def _score(value: _Number) -> _Number:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("scores must be finite numbers in [0, 1]")
    if not is_finite_number(value) or not 0 <= value <= 1:
        raise ValueError("scores must be finite numbers in [0, 1]")
    return value if isinstance(value, Decimal) else float(value)


def _label(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError("labels must be 0 or 1")
    return value


def _alpha(value: _Number) -> _Number:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("alpha must be in (0, 1)")
    if not is_finite_number(value) or not 0 < value < 1:
        raise ValueError("alpha must be in (0, 1)")
    return value


def _predict_threshold(value: _Number) -> _Number:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("threshold must be a finite number or +inf")
    if isinstance(value, Decimal):
        invalid = value.is_nan() or (value.is_infinite() and value.is_signed())
    else:
        invalid = math.isnan(value) or value == -math.inf
    if invalid:
        raise ValueError("threshold must be a finite number or +inf")
    return value


def _passes_cut(score: _Number, threshold: _Number) -> bool:
    if isinstance(score, float) and isinstance(threshold, float):
        return score >= threshold
    left, right = aligned_decimals((score, threshold))
    return left >= right


def _fmt_threshold(value: _Number) -> str:
    if not is_finite_number(value):
        return "+inf"
    return _fmt_precise(value)
