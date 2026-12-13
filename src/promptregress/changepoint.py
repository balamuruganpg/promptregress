"""One change point in the stored run-history mean scores.

``history`` appends one JSON object per ``run`` or ``compare``. This module
reads those records, in file order, and looks for a single shift in
``metrics.mean_score``. ``compare`` rows store the candidate mean, which is
the same number ``trend`` plots.

Series
------

A row with no ``metrics`` object, or a ``metrics`` object with no
``mean_score``, is not a scored run and is skipped. A present
``mean_score`` that is a bool, a non-number, a non-finite number, or an
integer that does not fit in a float raises ``ValueError``. The series is
not sorted by timestamp.

Statistic
---------

Let ``x_0, ..., x_{n-1}`` be the scored means and let ``k`` run from 1
through ``n - 1``. The before segment is the first ``k`` scores and the
after segment is the rest. The CUSUM statistic at ``k`` is::

    C_k = sqrt(k * (n - k) / n) * abs(before_mean - after_mean)

``change_index`` is the ``k`` that maximises ``C_k``. The smallest ``k``
wins a tie. The split and permutation comparisons use exact squared
statistics. The two segment means and their difference (``mean_shift``)
are rounded for the stored report. Text formats the exact means when a
stored-float rendering disagrees with its exact mean, and when those
rounded floats would print as one number. Text formats ``mean_shift`` from
the exact difference when that stored rendering disagrees with it. The
reported statistic is
``C`` at ``change_index``. It is not divided by the series
standard deviation: that factor is the same for every permutation of these
values, so it does not change the argmax or the p-value, and it is
undefined when the series is constant.

Permutation test
----------------

The null treats the scored means as exchangeable. ``random.Random(seed)``
shuffles a copy of the series ``permutations`` times (default 2000, default
seed 13). Each shuffle recomputes the maximum ``C_k`` with the same
tie-break. The generator is local to the call. The global ``random``
instance is not seeded and is not drawn from.

The p-value includes the observed series as one extra case::

    p = (1 + #{permutations with maximum C >= observed C}) / (permutations + 1)

Refusals
--------

``ValueError`` (the CLI exits 2) when the history has no records, when no
row has a ``mean_score``, when fewer than 8 scored runs remain, when every
scored mean is equal, or when a present ``mean_score`` is non-finite.

The report is a shift in the recorded means. It is not proof of cause, and
it does not change the gate.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from promptregress._numeric import format_fraction as _format_fraction
from promptregress.gate import _fmt_pair, _fmt_vs_zero
from promptregress.junit_xml import atomic_write_text, strip_unpaired_surrogates

MIN_RUNS = 8
DEFAULT_SEED = 13
DEFAULT_PERMUTATIONS = 2000

CHANGEPOINT_NOTE = (
    "The series is metrics.mean_score in history-file order. "
    "change_index is the 0-based index of the first run after the split. "
    "It maximises C_k = sqrt(k*(n-k)/n) * abs(before_mean - after_mean) "
    "for k from 1 to n-1. Splits and permutations compare exact squared statistics. "
    "The smallest k wins a tie. "
    "mean_shift is after_mean minus before_mean. "
    "The p-value is (1 + the number of permutations whose maximum C is at "
    "least the observed statistic) / (permutations + 1). "
    "Each permutation shuffles this series with random.Random(seed). "
    "That generator is local to the call. "
    "Text uses six decimals and adds digits when needed to show a change or a nonzero value. "
    "JSON keeps the stored floats. "
    "It reports a detected shift in the recorded means. It is not proof of "
    "cause, and it does not change the gate."
)

_ID_FIELDS = (
    "timestamp",
    "command",
    "suite",
    "config_name",
    "candidate_name",
    "baseline_name",
    "provider",
    "model",
)


@dataclass(frozen=True)
class RunRef:
    """One scored history row.

    ``index`` is the 0-based position in the scored series. ``record_index``
    is the 0-based position in the loaded history records, which is larger
    when unscored rows were skipped. Identifier fields are copied from the
    record when they are non-empty strings. A missing field is ``None``.
    """

    index: int
    record_index: int
    timestamp: str | None = None
    command: str | None = None
    suite: str | None = None
    config_name: str | None = None
    candidate_name: str | None = None
    baseline_name: str | None = None
    provider: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class ChangePointReport:
    """The single most likely mean shift in one scored series."""

    n: int
    change_index: int
    before_mean: float
    after_mean: float
    mean_shift: float
    statistic: float
    p_value: float
    permutations: int
    seed: int
    skipped: int
    before_runs: tuple[RunRef, ...]
    after_runs: tuple[RunRef, ...]
    exact_before_mean: Fraction
    exact_after_mean: Fraction
    note: str = CHANGEPOINT_NOTE

    @property
    def before_n(self) -> int:
        """Number of scored runs in the before segment."""
        return len(self.before_runs)

    @property
    def after_n(self) -> int:
        """Number of scored runs in the after segment."""
        return len(self.after_runs)


def detect_changepoint(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    permutations: int = DEFAULT_PERMUTATIONS,
) -> ChangePointReport:
    """Find one mean shift in history records and attach a permutation p-value.

    ``records`` is the list :func:`promptregress.history.load_history`
    returns. File order is the series order. See the module docstring for
    the statistic, the permutation scheme, and the refusals.
    """
    seed_value = _seed(seed)
    permutation_count = _permutations(permutations)
    if len(records) == 0:
        raise ValueError("empty history")
    scored: list[tuple[int | float, RunRef]] = []
    skipped = 0
    for record_index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {record_index}: row is not an object")
        score = _score_of(record, record_index)
        if score is None:
            skipped += 1
            continue
        scored.append((score, _run_ref(record, index=len(scored), record_index=record_index)))
    if not scored:
        raise ValueError("empty history: no mean_score rows")
    scores = [score for score, _ref in scored]
    n = len(scores)
    if n < MIN_RUNS:
        raise ValueError(f"changepoint needs at least {MIN_RUNS} scored runs, got {n}")
    if all(score == scores[0] for score in scores):
        raise ValueError("constant series: no variance to test")

    # Integers and binary floats have power-of-two denominators. Sum them in
    # common integer units so adjacent values across the range stay distinct.
    ratios = [score.as_integer_ratio() for score in scores]
    denominator = max(divisor for _, divisor in ratios)
    units = [numerator * (denominator // divisor) for numerator, divisor in ratios]
    total = sum(units)
    change_index, gap_numerator = _best_split(units, total)
    before_total = sum(units[:change_index])
    after_n = n - change_index
    split_weight = change_index * after_n
    exact_before_mean = Fraction(before_total, denominator * change_index)
    exact_after_mean = Fraction(total - before_total, denominator * after_n)
    # JSON keeps these rounded floats. Text uses the exact ratios above when
    # a stored rendering disagrees with its exact mean, or the floats would
    # print as the same number. The shift text does the same when its stored
    # rendering disagrees with the exact difference.
    before_mean = before_total / (denominator * change_index)
    after_mean = (total - before_total) / (denominator * after_n)
    gap_squared = gap_numerator**2
    try:
        mean_shift = -gap_numerator / (denominator * split_weight)
        statistic = _sqrt_ratio(gap_squared, denominator**2 * split_weight * n)
    except OverflowError as exc:
        raise ValueError("change-point statistic is non-finite") from exc
    p_value = _permutation_p_value(
        units,
        total,
        gap_squared,
        split_weight,
        seed=seed_value,
        permutations=permutation_count,
    )
    refs = tuple(ref for _score, ref in scored)
    return ChangePointReport(
        n=len(scores),
        change_index=change_index,
        before_mean=before_mean,
        after_mean=after_mean,
        mean_shift=mean_shift,
        statistic=statistic,
        p_value=p_value,
        permutations=permutation_count,
        seed=seed_value,
        skipped=skipped,
        before_runs=refs[:change_index],
        after_runs=refs[change_index:],
        exact_before_mean=exact_before_mean,
        exact_after_mean=exact_after_mean,
    )


def _sqrt_ratio(numerator: int, denominator: int) -> float:
    """Round the square root of a positive ratio directly to binary64."""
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


def format_changepoint(report: ChangePointReport) -> str:
    """Text report. Ends with a newline.

    Numbers use six decimals unless more are needed to show the change or
    distinguish a nonzero statistic from zero. Segment means use the exact
    averages when a stored-float rendering disagrees with its exact mean, and
    when the stored floats would print as one number. ``mean_shift`` uses the
    exact difference when the stored float's rendering disagrees with it. A
    run line lists only the identifier fields that record carries.
    """
    before_mean, after_mean = _format_segment_means(report)
    lines = [
        "changepoint",
        f"n={report.n}",
        f"change_index={report.change_index}",
        f"before_n={report.before_n}",
        f"after_n={report.after_n}",
        f"skipped={report.skipped}",
        f"before_mean={before_mean}",
        f"after_mean={after_mean}",
        f"mean_shift={_format_mean_shift(report)}",
        f"statistic={_fmt_vs_zero(report.statistic)}",
        f"p_value={_fmt_vs_zero(report.p_value)}",
        f"permutations={report.permutations}",
        f"seed={report.seed}",
        f"note={report.note}",
        "before:",
        *(_run_line(ref) for ref in report.before_runs),
        "after:",
        *(_run_line(ref) for ref in report.after_runs),
    ]
    return strip_unpaired_surrogates("\n".join(lines) + "\n")


def changepoint_to_dict(report: ChangePointReport) -> dict[str, object]:
    """JSON-ready report. Run objects keep nulls for identifier fields the row lacks."""
    return {
        "n": report.n,
        "change_index": report.change_index,
        "before_n": report.before_n,
        "after_n": report.after_n,
        "skipped": report.skipped,
        "before_mean": report.before_mean,
        "after_mean": report.after_mean,
        "mean_shift": report.mean_shift,
        "statistic": report.statistic,
        "p_value": report.p_value,
        "permutations": report.permutations,
        "seed": report.seed,
        "note": report.note,
        "before_runs": [_run_dict(ref) for ref in report.before_runs],
        "after_runs": [_run_dict(ref) for ref in report.after_runs],
    }


def write_changepoint_json(payload: Mapping[str, object], path: str | Path) -> None:
    """Write ``payload`` as indented JSON. Rejects NaN and Infinity.

    The write is atomic. A short write leaves the previous file in place.
    """
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    atomic_write_text(path, strip_unpaired_surrogates(text))


def _format_segment_means(report: ChangePointReport) -> tuple[str, str]:
    """Format the segment means from the exact ratios when float text would mislead.

    JSON keeps the stored floats. Text keeps their rendering when each one
    matches its exact mean at that precision. It prints the exact means when
    either rendering disagrees, and when the stored strings match while the
    exact means do not.
    """
    stored_before, stored_after = _fmt_pair(report.before_mean, report.after_mean)
    exact_before = report.exact_before_mean
    exact_after = report.exact_after_mean
    stored_hides_shift = stored_before == stored_after and exact_before != exact_after
    if (
        not stored_hides_shift
        and _matches_exact(stored_before, exact_before)
        and _matches_exact(stored_after, exact_after)
    ):
        return stored_before, stored_after
    return _fmt_exact_pair(exact_before, exact_after)


def _format_mean_shift(report: ChangePointReport) -> str:
    """Exact difference when the stored float's rendering is a different number.

    A shift that is the stored float keeps :func:`_fmt_vs_zero`, including the
    extra digits that recover that float. JSON still stores the float.
    """
    exact = report.exact_after_mean - report.exact_before_mean
    stored_text = _fmt_vs_zero(report.mean_shift)
    if exact == Fraction(report.mean_shift):
        return stored_text
    if _format_fraction(exact, _decimal_places(stored_text)) == stored_text:
        return stored_text
    return _format_exact_shift(exact, report.mean_shift)


def _decimal_places(text: str) -> int:
    dot = text.rfind(".")
    if dot < 0:
        return 0
    return len(text) - dot - 1


def _format_exact_shift(exact: Fraction, stored: float) -> str:
    """Fewest decimals at which the exact shift is not the stored spelling."""
    agreed: str | None = None
    for places in range(6, 360):
        exact_text = _format_fraction(exact, places)
        if exact_text == f"{stored:.{places}f}":
            continue
        if Fraction(Decimal(exact_text)) == exact:
            return exact_text
        if agreed is None:
            agreed = exact_text
    if agreed is not None:
        return agreed
    return _format_fraction(exact, 6)


def _matches_exact(stored: str, exact: Fraction) -> bool:
    """True when ``stored`` is the half-even fixed-point form of ``exact``."""
    return _format_fraction(exact, _decimal_places(stored)) == stored


def _fmt_exact_pair(left: Fraction, right: Fraction) -> tuple[str, str]:
    """Decimal rendering of two different exact means at a shared precision."""
    for places in range(6, 360):
        left_text = _format_fraction(left, places)
        right_text = _format_fraction(right, places)
        if left_text != right_text:
            return left_text, right_text
    return _format_fraction(left, 6), _format_fraction(right, 6)


def _best_split(units: Sequence[int], total: int) -> tuple[int, int]:
    """Return the first maximizing split and its signed mean-gap numerator."""
    n = len(units)
    prefix = 0
    best_k = 1
    best_gap_numerator = 0
    best_squared = 0
    best_weight = n - 1
    for k in range(1, n):
        prefix += units[k - 1]
        gap_numerator = n * prefix - k * total
        # C_k² is gap_numerator² / (n * k * (n-k) * denominator²).
        # The common factors cancel, so compare by cross multiplication.
        squared = gap_numerator**2
        weight = k * (n - k)
        if squared * best_weight > best_squared * weight:
            best_k = k
            best_gap_numerator = gap_numerator
            best_squared = squared
            best_weight = weight
    return best_k, best_gap_numerator


def _permutation_p_value(
    units: Sequence[int],
    total: int,
    observed_squared: int,
    observed_weight: int,
    *,
    seed: int,
    permutations: int,
) -> float:
    """Monte Carlo p-value of the maximum CUSUM. See the module docstring."""
    rng = random.Random(seed)
    pool = list(units)
    exceed = 0
    for _ in range(permutations):
        rng.shuffle(pool)
        k, gap_numerator = _best_split(pool, total)
        if gap_numerator**2 * observed_weight >= observed_squared * k * (len(pool) - k):
            exceed += 1
    return (exceed + 1) / (permutations + 1)


def _score_of(record: Mapping[str, Any], record_index: int) -> int | float | None:
    """Return the finite mean, ``None`` when the row has no mean, or raise."""
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping) or "mean_score" not in metrics:
        return None
    raw: object = metrics["mean_score"]
    where = _where(record, record_index)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{where}: mean_score must be a finite number")
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(f"{where}: mean_score must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{where}: mean_score is non-finite")
    return raw


def _run_ref(record: Mapping[str, Any], *, index: int, record_index: int) -> RunRef:
    config = record.get("config")
    config_map: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
    return RunRef(
        index=index,
        record_index=record_index,
        timestamp=_text(record.get("timestamp")),
        command=_text(record.get("command")),
        suite=_text(record.get("suite")),
        config_name=_text(config_map.get("config_name")),
        candidate_name=_text(config_map.get("candidate_name")),
        baseline_name=_text(config_map.get("baseline_name")),
        provider=_text(config_map.get("provider")),
        model=_text(config_map.get("model")),
    )


def _text(value: object) -> str | None:
    if isinstance(value, str) and value != "":
        return value
    return None


def _where(record: Mapping[str, Any], record_index: int) -> str:
    stamp = _text(record.get("timestamp"))
    if stamp is None:
        return f"record {record_index}"
    return f"record {record_index} ({stamp})"


def _run_line(ref: RunRef) -> str:
    parts = [f"[{ref.index}]", f"record={ref.record_index}"]
    for name in _ID_FIELDS:
        value = getattr(ref, name)
        if isinstance(value, str):
            parts.append(f"{name}={_one_line(value)}")
    return " ".join(parts)


def _run_dict(ref: RunRef) -> dict[str, object]:
    payload: dict[str, object] = {
        "index": ref.index,
        "record_index": ref.record_index,
    }
    for name in _ID_FIELDS:
        value = getattr(ref, name)
        payload[name] = None if value is None else strip_unpaired_surrogates(value)
    return payload


def _one_line(value: str) -> str:
    cleaned = strip_unpaired_surrogates(value)
    return cleaned.replace("\r", " ").replace("\n", " ")


def _seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    return seed


def _permutations(permutations: int) -> int:
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 1:
        raise ValueError("permutations must be an integer >= 1")
    return permutations
