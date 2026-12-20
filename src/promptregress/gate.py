"""Pass/fail gate for a paired comparison. The exit code in CI comes from this."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from promptregress._numeric import decimal_spelling
from promptregress._numeric import is_finite_number as _is_finite_number
from promptregress.models import Comparison, RunResult


@dataclass(frozen=True)
class GateRule:
    """Thresholds for :func:`evaluate_gate`.

    ``max_regression`` is the largest allowed upper bound on the score drop.
    ``min_candidate_pass_rate`` is a floor on the candidate's pass rate.
    ``require_significant`` demands that the bootstrap interval for
    (candidate - baseline) lie entirely above 0.
    ``max_mean_drift`` is an optional ceiling on mean semantic drift.
    ``None`` leaves that check off.
    ``max_cost_usd`` is an optional ceiling on the candidate's estimated
    cost. ``max_p95_latency_ms`` is an optional ceiling on the candidate's
    p95 case latency. ``None`` leaves each of those checks off.
    """

    max_regression: float = 0.0
    min_candidate_pass_rate: float | Decimal = 0.0
    require_significant: bool = False
    max_mean_drift: float | None = None
    max_cost_usd: int | float | Decimal | None = None
    max_p95_latency_ms: int | float | Decimal | None = None


@dataclass(frozen=True)
class GateVerdict:
    """Whether the gate passed, with one human-readable reason per check."""

    passed: bool
    reasons: list[str]


def evaluate_gate(
    comparison: Comparison,
    max_regression: float = 0.0,
    min_candidate_pass_rate: float | Decimal = 0.0,
    require_significant: bool = False,
    *,
    max_mean_drift: float | None = None,
    max_cost_usd: int | float | Decimal | None = None,
    max_p95_latency_ms: int | float | Decimal | None = None,
    rule: GateRule | None = None,
) -> GateVerdict:
    """Decide whether a candidate is allowed to replace the baseline.

    Per-case differences are ``candidate_score - baseline_score``. The
    regression magnitude's upper bound is ``-ci_low`` (the worst end of the
    percentile interval). The gate fails when that upper bound is greater
    than ``max_regression``. Using the interval, not the point estimate, is
    the conservative check: a change fails if the interval still allows a
    drop larger than the budget.

    The gate also fails when the candidate pass rate is below
    ``min_candidate_pass_rate``. When ``require_significant`` is true, the
    gate fails unless ``ci_low > 0`` (the improvement interval is entirely
    positive). A ``GateRule`` passed as ``rule`` replaces the scalar arguments,
    including ``max_mean_drift``, ``max_cost_usd``, and ``max_p95_latency_ms``.

    ``max_mean_drift`` is optional. When it is ``None`` the drift check is
    skipped and no drift reason is recorded, which is the historical gate.
    When it is set, the gate fails if semantic drift was not computed, if
    ``comparison.drift.mean_drift`` is non-finite or negative, or if the
    mean is greater than the budget. An equal finite non-negative mean
    passes. Drift is ``1 - cosine`` in ``[0, 2]``.

    ``max_cost_usd`` and ``max_p95_latency_ms`` are optional and apply to
    the candidate run. ``None`` skips that check and records no reason.
    Cost uses the estimate already stored on the candidate. A missing
    estimate, an estimate whose ``usd`` is ``None``, or a non-finite or
    negative ``usd`` fails a set cost budget. Latency uses the exact p95
    interpolation. A non-finite or negative p95 fails a set
    latency budget. An equal finite non-negative cost or an equal finite
    non-negative p95 passes. A greater value fails. A ``Decimal`` cost or
    latency budget is the supplied value and is not rounded to binary64,
    including a finite magnitude above the binary64 range. An integral
    latency budget above that range compares as that integer. The reason
    names the numbers, for example
    ``cost $1.500000 exceeds budget $1.000000`` and
    ``p95 latency 120.000000ms exceeds budget 100.000000ms``.

    ``max_regression`` and ``min_candidate_pass_rate`` must be finite numbers.
    A non-finite value raises ``ValueError`` (the same rule as a non-finite
    cost, latency, or drift budget). Decimal pass-rate floors retain their
    digits and compare against the published candidate pass rate.
    A non-finite regression upper bound
    (``-ci_low``) fails the regression check: ``nan > budget`` and
    ``-inf > budget`` are false in IEEE compare and would otherwise PASS.

    Regression, pass-rate, significance, drift, cost, and latency reasons
    print six decimal places. When that rendering makes the two compared
    values look identical, or rounds a nonzero value to a signed zero and
    hides the comparison, those reasons use more places. The printed pair
    then compares the same way as the full-precision check, and each
    numeral parses back to the value that was compared. Significance
    compares ``ci_low`` with 0. Drift, cost, and latency compare the
    observation with its budget. The decision is unchanged.

    Every check that runs adds a reason that includes the numbers it used.
    ``passed`` is false when any reason starts with ``FAIL``.
    """
    if rule is not None:
        max_regression = rule.max_regression
        min_candidate_pass_rate = rule.min_candidate_pass_rate
        require_significant = rule.require_significant
        max_mean_drift = rule.max_mean_drift
        max_cost_usd = rule.max_cost_usd
        max_p95_latency_ms = rule.max_p95_latency_ms

    max_regression = _budget_number(max_regression, "max_regression")
    if isinstance(min_candidate_pass_rate, Decimal):
        if not min_candidate_pass_rate.is_finite():
            raise ValueError("min_candidate_pass_rate must be a finite number")
    else:
        min_candidate_pass_rate = _budget_number(min_candidate_pass_rate, "min_candidate_pass_rate")

    reasons: list[str] = []
    regression_upper = -comparison.ci_low
    level = int(round((1.0 - comparison.alpha) * 100))
    places = _decision_places(regression_upper, max_regression)
    detail = (
        f"mean_diff {_fmt_at(comparison.mean_diff, places)}, "
        f"{level}% CI ["
        f"{_fmt_at(comparison.ci_low, places)}, {_fmt_at(comparison.ci_high, places)}], "
        f"regression upper bound {_fmt_at(regression_upper, places)}, "
        f"max_regression {_fmt_at(max_regression, places)}"
    )
    # Same IEEE trap as an invalid cost / latency / drift observation:
    # ``nan > budget`` and ``-inf > budget`` never hold, so a non-finite
    # upper bound would falsely PASS any finite ceiling.
    if not math.isfinite(regression_upper):
        reasons.append(f"FAIL regression: regression upper bound is invalid ({detail}).")
    elif regression_upper > max_regression:
        reasons.append(f"FAIL regression: upper bound exceeds max_regression ({detail}).")
    else:
        reasons.append(f"PASS regression: upper bound is within max_regression ({detail}).")

    pass_rate = comparison.candidate.pass_rate
    if isinstance(min_candidate_pass_rate, Decimal):
        observed = decimal_spelling(pass_rate)
        if min_candidate_pass_rate and abs(min_candidate_pass_rate.adjusted()) >= 100:
            shown_rate, shown_floor = _fmt_precise(pass_rate), str(min_candidate_pass_rate)
        else:
            shown_rate, shown_floor = _format_decimal_pair(observed, min_candidate_pass_rate)
        below_floor = observed < min_candidate_pass_rate
    else:
        rate_places = _decision_places(pass_rate, min_candidate_pass_rate)
        shown_rate = _fmt_at(pass_rate, rate_places)
        shown_floor = _fmt_at(min_candidate_pass_rate, rate_places)
        below_floor = pass_rate < min_candidate_pass_rate
    rate_detail = f"candidate pass rate {shown_rate}, minimum {shown_floor}"
    if below_floor:
        reasons.append(f"FAIL pass rate: candidate is below the minimum ({rate_detail}).")
    else:
        reasons.append(f"PASS pass rate: candidate meets the minimum ({rate_detail}).")

    if require_significant:
        shown = _fmt_at(comparison.ci_low, _decision_places(comparison.ci_low, 0.0))
        if comparison.ci_low > 0:
            reasons.append(
                f"PASS significance: improvement CI is entirely above 0 (ci_low {shown})."
            )
        else:
            reasons.append(
                f"FAIL significance: require_significant is set and ci_low {shown} is not above 0."
            )
    else:
        reasons.append("PASS significance: require_significant is off.")

    if max_mean_drift is not None:
        reasons.append(_drift_reason(comparison, max_mean_drift))
    reasons.extend(
        budget_reasons(
            comparison.candidate,
            max_cost_usd=max_cost_usd,
            max_p95_latency_ms=max_p95_latency_ms,
        )
    )

    passed = not any(reason.startswith("FAIL ") for reason in reasons)
    return GateVerdict(passed=passed, reasons=reasons)


def evaluate_run_budgets(
    result: RunResult,
    *,
    max_cost_usd: int | float | Decimal | None = None,
    max_p95_latency_ms: int | float | Decimal | None = None,
) -> GateVerdict:
    """Cost and latency checks for a single run.

    Both limits are optional. ``None`` records no reason, so an unset
    budget does not change a run that otherwise passes. The same checks
    are what :func:`evaluate_gate` applies to the candidate.
    """
    reasons = budget_reasons(
        result,
        max_cost_usd=max_cost_usd,
        max_p95_latency_ms=max_p95_latency_ms,
    )
    passed = not any(reason.startswith("FAIL ") for reason in reasons)
    return GateVerdict(passed=passed, reasons=reasons)


def budget_reasons(
    result: RunResult,
    *,
    max_cost_usd: int | float | Decimal | None,
    max_p95_latency_ms: int | float | Decimal | None,
) -> list[str]:
    """Reasons for the cost and latency budgets that are set.

    An unset budget contributes nothing. Each set budget contributes one
    ``PASS`` or ``FAIL`` reason.
    """
    reasons: list[str] = []
    if max_cost_usd is not None:
        reasons.append(_cost_reason(result, max_cost_usd))
    if max_p95_latency_ms is not None:
        reasons.append(_latency_reason(result, max_p95_latency_ms))
    return reasons


def _drift_reason(comparison: Comparison, max_mean_drift: float) -> str:
    if isinstance(max_mean_drift, bool) or not isinstance(max_mean_drift, (int, float)):
        raise ValueError("max_mean_drift must be a finite number")
    budget = float(max_mean_drift)
    if not math.isfinite(budget):
        raise ValueError("max_mean_drift must be a finite number")
    summary = comparison.drift
    if summary is None:
        return (
            "FAIL drift: max_mean_drift is set but semantic drift was not computed "
            f"(max_mean_drift {_fmt(budget)})."
        )
    mean_drift = summary.mean_drift
    places = _decision_places(mean_drift, budget)
    detail = (
        f"mean_drift {_fmt_at(mean_drift, places)}, "
        f"max_drift {_fmt_at(summary.max_drift, places)}, "
        f"max_mean_drift {_fmt_at(budget, places)}"
    )
    # Same rule as an invalid cost or latency observation: ``nan > budget``
    # and a negative mean never compare greater, so they would falsely PASS.
    # Documented drift is in ``[0, 2]``.
    if not math.isfinite(mean_drift) or mean_drift < 0:
        return f"FAIL drift: mean drift is invalid ({detail})."
    if mean_drift > budget:
        return f"FAIL drift: mean drift exceeds max_mean_drift ({detail})."
    return f"PASS drift: mean drift is within max_mean_drift ({detail})."


def _cost_reason(result: RunResult, max_cost_usd: int | float | Decimal) -> str:
    if isinstance(max_cost_usd, (int, Decimal)) and not isinstance(max_cost_usd, bool):
        exact_budget = Decimal(max_cost_usd)
        if not exact_budget.is_finite():
            raise ValueError("max_cost_usd must be a finite number")
        as_float = _decimal_float(exact_budget)
        if as_float is None:
            return _unrounded_cost_reason(result, exact_budget)
        budget = _budget_number(as_float, "max_cost_usd")
    else:
        exact_budget = None
        budget = _budget_number(max_cost_usd, "max_cost_usd")
    tiny_limit = f"${exact_budget:.6g}" if budget == 0.0 and exact_budget else None
    estimate = result.cost
    if estimate is None or estimate.usd is None:
        if estimate is None:
            detail = "cost was not estimated"
        else:
            note = estimate.note or "unknown model"
            detail = f"cost is unknown ({note})"
        if exact_budget is None:
            limit = _usd(budget)
        else:
            limit = f"${exact_budget}" if tiny_limit else _money(exact_budget)
        return f"FAIL cost: {detail} (budget {limit})."
    usd = estimate.usd
    exact = estimate.exact_usd
    if isinstance(usd, (int, Decimal)):
        # Match report reload's representation of the published amount.
        decimal_amount = estimate.decimal_usd
        assert decimal_amount is not None
        rounded = _decimal_float(decimal_amount)
        if rounded is None:
            return _unrounded_cost_reason(
                result, exact_budget if exact_budget is not None else Decimal.from_float(budget)
            )
        usd = rounded
        exact = None if decimal_amount == Decimal(str(rounded)) else decimal_amount
    # Non-finite or negative USD is not a valid estimate. A raw ``usd > budget``
    # compare would treat NaN / negatives as within budget.
    places = _decision_places(usd, budget)
    shown = _usd_at(usd, places)
    limit = tiny_limit or _usd_at(budget, places)
    if usd == 0.0 and exact:
        shown = f"${exact:.6g}"
    amount = usd if exact is None else exact
    if not math.isfinite(usd) or (exact is not None and not exact.is_finite()) or amount < 0:
        return f"FAIL cost: cost is invalid ({shown}) (budget {limit})."
    if exact_budget is not None:
        decimal_amount = estimate.decimal_usd
        assert decimal_amount is not None
        exceeds = decimal_amount > exact_budget
        if not _usd_matches(shown, decimal_amount) or not _usd_matches(limit, exact_budget):
            shown, limit = _money_pair(decimal_amount, exact_budget)
    else:
        # Float callers can use the rounded estimate as an inclusive ceiling.
        at_positive_boundary = budget > 0.0 and usd == budget
        exceeds = amount > budget and not at_positive_boundary
    if exceeds:
        return f"FAIL cost: cost {shown} exceeds budget {limit}."
    return f"PASS cost: cost {shown} is within budget {limit}."


def _unrounded_cost_reason(result: RunResult, budget: Decimal) -> str:
    """Compare a cost and its budget in decimal when either exceeds the float range."""
    estimate = result.cost
    limit = _money(budget)
    if estimate is None or estimate.usd is None:
        if estimate is None:
            detail = "cost was not estimated"
        else:
            note = estimate.note or "unknown model"
            detail = f"cost is unknown ({note})"
        return f"FAIL cost: {detail} (budget {limit})."
    usd = estimate.usd
    exact = estimate.exact_usd
    decimal_amount = estimate.decimal_usd
    assert decimal_amount is not None
    amount = usd if exact is None else exact
    if not _is_finite_number(usd) or (exact is not None and not exact.is_finite()):
        shown = _usd_at(usd, 6)
        return f"FAIL cost: cost is invalid ({shown}) (budget {limit})."
    shown, limit = _money_pair(decimal_amount, budget)
    if amount < 0:
        return f"FAIL cost: cost is invalid ({shown}) (budget {limit})."
    if decimal_amount > budget:
        return f"FAIL cost: cost {shown} exceeds budget {limit}."
    return f"PASS cost: cost {shown} is within budget {limit}."


def _decimal_float(value: Decimal) -> float | None:
    """Finite binary64 for this decimal, or ``None`` when the magnitude overflows."""
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _money(value: Decimal) -> str:
    return f"${_format_decimal_pair(value, value)[0]}"


def _money_pair(amount: Decimal, budget: Decimal) -> tuple[str, str]:
    shown, limit = _format_decimal_pair(amount, budget)
    return f"${shown}", f"${limit}"


def _usd_matches(text: str, value: Decimal) -> bool:
    if not text.startswith("$"):
        return False
    try:
        parsed = Decimal(text[1:])
    except InvalidOperation:
        return False
    return parsed == value


def _latency_reason(result: RunResult, max_p95_latency_ms: int | float | Decimal) -> str:
    observed = result._p95_latency_number()
    if isinstance(max_p95_latency_ms, Decimal):
        return _decimal_latency_reason(observed, max_p95_latency_ms)
    if isinstance(max_p95_latency_ms, int) and not isinstance(max_p95_latency_ms, bool):
        if _decimal_float(Decimal(max_p95_latency_ms)) is None:
            return _decimal_latency_reason(observed, Decimal(max_p95_latency_ms))
    budget = _budget_number(max_p95_latency_ms, "max_p95_latency_ms")
    if isinstance(max_p95_latency_ms, int) and not isinstance(max_p95_latency_ms, bool):
        budget = max_p95_latency_ms
    if isinstance(observed, Decimal):
        return _decimal_latency_reason(observed, Decimal(budget))
    # Same rule as an invalid cost estimate: a non-finite or negative p95
    # cannot pass a set budget. ``nan > budget`` and ``-1 > budget`` are both
    # false in IEEE compare and would PASS.
    places = 6 if observed == budget else _decision_places(observed, budget)
    shown = _fmt_at(observed, places)
    limit = _fmt_at(budget, places)
    if not _is_finite_number(observed) or observed < 0:
        return f"FAIL latency: p95 latency is invalid ({shown}ms) (budget {limit}ms)."
    if observed > budget:
        return f"FAIL latency: p95 latency {shown}ms exceeds budget {limit}ms."
    return f"PASS latency: p95 latency {shown}ms is within budget {limit}ms."


def _decimal_latency_reason(observed: int | float | Decimal, budget: Decimal) -> str:
    """Compare p95 with the exact supplied decimal, not its binary64 rounding.

    ``float("9007199254740991.6")`` is ``2**53``. The text is below that
    integer, so the gate fails when the p95 is that integer.
    """
    if not budget.is_finite():
        raise ValueError("max_p95_latency_ms must be a finite number")
    if not _is_finite_number(observed) or observed < 0:
        shown = _fmt_at(observed, 6)
        limit = f"{budget:.6f}"
        return f"FAIL latency: p95 latency is invalid ({shown}ms) (budget {limit}ms)."
    amount = _latency_decimal(observed)
    shown, limit = _format_decimal_pair(amount, budget)
    if amount > budget:
        return f"FAIL latency: p95 latency {shown}ms exceeds budget {limit}ms."
    return f"PASS latency: p95 latency {shown}ms is within budget {limit}ms."


def _latency_decimal(observed: int | float | Decimal) -> Decimal:
    """Exact p95 as a decimal.

    Integers keep every digit. An integer-valued float is that integer.
    Any other float uses its shortest round-trip, so a budget of ``0.1``
    matches a p95 of ``0.1``.
    """
    if isinstance(observed, float):
        if observed.is_integer():
            return Decimal(int(observed))
        return Decimal(str(observed))
    return Decimal(observed)


def _format_decimal_pair(left: Decimal, right: Decimal) -> tuple[str, str]:
    """Fixed-point spellings that parse back to these decimals and keep their order."""
    for places in range(6, 100):
        shown = f"{left:.{places}f}"
        limit = f"{right:.{places}f}"
        parsed_left = Decimal(shown)
        parsed_right = Decimal(limit)
        if (
            parsed_left == left
            and parsed_right == right
            and (parsed_left > parsed_right) == (left > right)
        ):
            return shown, limit
    return _decimal_fixed(left), _decimal_fixed(right)


def _decimal_fixed(value: Decimal) -> str:
    text = format(value, "f")
    if "." not in text:
        text += ".0"
    return text


def _budget_number(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _usd(value: float) -> str:
    return _usd_at(value, 6)


def _usd_at(value: float | Decimal, places: int) -> str:
    return f"${_fmt_at(value, places)}"


def _fmt(value: float) -> str:
    return _fmt_at(value, 6)


def _fmt_at(value: float | Decimal, places: int) -> str:
    if isinstance(value, int):
        return f"{Decimal(value):.{places}f}"
    return f"{value:.{places}f}"


def _fmt_precise(value: float | Decimal) -> str:
    """Keep the usual six places when they recover the standalone value."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    exact = decimal_spelling(value)
    text = _fmt_at(exact, 6)
    return text if Decimal(text) == exact else str(value)


def _fmt_vs_zero(value: float) -> str:
    """Format a number with enough decimal places to distinguish it from zero."""
    return _fmt_at(value, _decision_places(value, 0.0))


def _column_places(values: Sequence[float]) -> int:
    """Places that keep every finite value distinct from the others and from zero.

    Six places is the default, matching a single :func:`_fmt_vs_zero` call.
    The column uses more when any value would print like zero, or when two
    values in the column would print as the same numeral.
    """
    finite: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            finite.append(number)
    if not finite:
        return 6
    places = 6
    ordered = sorted(set(finite))
    for value in ordered:
        places = max(places, _decision_places(value, 0.0))
    previous = ordered[0]
    for value in ordered[1:]:
        places = max(places, _decision_places(previous, value))
        previous = value
    return places


def _distinct_column_places(values: Sequence[float | Decimal | None]) -> int:
    """Recheck distinctness at the precision actually used by the whole column."""
    distinct = {value for value in values if value is not None and math.isfinite(value)}
    distinct.add(0.0)
    if any(isinstance(value, Decimal) for value in distinct):
        places = 6
        while len({Decimal(_fmt_at(value, places)) for value in distinct}) < len(distinct):
            places += 1
        return places
    places = _column_places([value for value in distinct if not isinstance(value, Decimal)])
    # Increasing precision for one pair can make another pair round alike.
    while len({float(_fmt_at(value, places)) for value in distinct}) < len(distinct):
        places += 1
    return places


def _fmt_pair(left: float | Decimal, right: float | Decimal) -> tuple[str, str]:
    """Format two numbers at the same precision, preserving their order."""
    if isinstance(left, Decimal) or isinstance(right, Decimal):
        left, right = decimal_spelling(left), decimal_spelling(right)
        places = _distinct_column_places([left, right])
    else:
        places = 6 if left == right else _decision_places(left, right)
    return _fmt_at(left, places), _fmt_at(right, places)


def _decision_places(left: float, right: float) -> int:
    """Decimal places that keep a printed comparison faithful.

    Six places is the default. More places are used when that rendering
    makes the two strings identical, or rounds a nonzero value to a signed
    zero and hides the comparison. The extra places are the fewest at which
    the printed numerals compare the same way as the full-precision values
    and each numeral parses back to the value it came from.
    """
    # Six places of an integer keep every digit, so two integers never need more.
    if isinstance(left, int) and isinstance(right, int):
        return 6
    if not _is_finite_number(left) or not _is_finite_number(right):
        return 6
    left_text = _fmt_at(left, 6)
    right_text = _fmt_at(right, 6)
    if left_text != right_text and not _signed_zero_hides(left, right, left_text, right_text):
        return 6
    agreed: int | None = None
    for places in range(6, 360):
        left_text = _fmt_at(left, places)
        right_text = _fmt_at(right, places)
        if not _printed_agrees(left, right, left_text, right_text):
            continue
        if float(left_text) == left and float(right_text) == right:
            return places
        if agreed is None:
            agreed = places
    return 6 if agreed is None else agreed


def _signed_zero_hides(left: float, right: float, left_text: str, right_text: str) -> bool:
    hidden = _nonzero_as_zero(left, left_text) or _nonzero_as_zero(right, right_text)
    return hidden and not _printed_agrees(left, right, left_text, right_text)


def _nonzero_as_zero(value: float, text: str) -> bool:
    if isinstance(value, int) or value == 0.0 or not math.isfinite(value):
        return False
    body = text[1:] if text.startswith("-") else text
    whole, dot, frac = body.partition(".")
    return dot == "." and whole in {"0", ""} and frac != "" and set(frac) <= {"0"}


def _printed_agrees(left: float, right: float, left_text: str, right_text: str) -> bool:
    printed_left = float(left_text)
    printed_right = float(right_text)
    return (
        (left > right) == (printed_left > printed_right)
        and (left < right) == (printed_left < printed_right)
        and (left == right) == (printed_left == printed_right)
    )
