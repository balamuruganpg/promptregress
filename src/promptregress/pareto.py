"""Pareto frontier over prompt and model variants.

A variant is one named run: a mean score, and a mean cost and/or a mean
latency. Score is maximised. Cost and latency are minimised. Variant A
dominates variant B when A is at least as good on every axis in use and
strictly better on at least one. The frontier is the set of variants that
nobody dominates.

Equal values on every axis in use do not dominate each other, so both
variants stay on the frontier. The comparison is exact. There is no
``1e-12`` tie band, unlike ``compare``.

Cost is the run's estimated USD (``cost.usd``). A missing ``cost`` object,
or ``cost.usd`` of null, is a missing cost. Latency is the mean of per-case
``latency_ms``. Means of saved latencies are compared exactly, so adjacent
integers stay distinct above ``2**53``. JSON preserves exact latency means
when they have a finite decimal expansion and rounds repeating means
with enough precision to preserve their ordering.
Text prints the exact mean when that float's six-decimal rendering disagrees
with it, and adds decimals when six places would hide a difference between
rows. Cost text prints the exact amount when its eight-decimal float
rendering disagrees, adding decimals until distinct costs stay distinct.
Text and JSON print each cost in the units the frontier compared, so a float
and ``Decimal.from_float`` of it print as one cost.
An empty run contributes score 0 and latency 0, which is what
that aggregate already reports. A cache hit's 0 ms is a real latency, not a
missing one.

When every variant is missing cost, or every variant is missing latency, the
frontier uses the axes that remain and the report names the omitted axis.
Score is always required. A mix, where some variants have an axis and others
do not, raises ``ValueError`` and names the variants and the axis. A
non-finite value, or a bool, raises ``ValueError`` and names the variant and
the axis. Both cost and latency missing is an error: one number is not a
frontier.

``dominated_by`` is the closest variant that dominates this one. That
variant may itself be dominated. Distance is Euclidean after each axis is
oriented so that larger is better and then scaled to ``[0, 1]`` by its
minimum and maximum in the set. An axis whose minimum equals its maximum
contributes 0. Equal distances break by variant name, ascending, using
ordinary code-point order. The same name in two files is an error.

Rows are ordered for display. Frontier rows come first: score descending,
then each minimised axis that is in use, ascending, then name ascending.
Dominated rows follow: ``dominated_by`` ascending, then that same key.
Adding or dropping a variant can change who is dominated and which
dominator is closest, because both the frontier and the scaling are
computed on the set you pass.

The inputs are comparison JSON from ``compare --report-json`` (baseline and
candidate) and run JSON from ``run --out``. Matrix ranking JSON stores a
mean score and does not store per-config cost or latency, so it is rejected.
The frontier describes only these runs. It is not a confidence interval,
and it does not change the gate.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from promptregress._numeric import (
    aligned_decimals,
    format_fraction,
    mean_latency_numbers,
    uses_decimal_spelling,
)
from promptregress.history import is_history_record
from promptregress.irt import run_from_dict
from promptregress.junit_xml import atomic_write_text, strip_unpaired_surrogates
from promptregress.loading import _JSONFloat, loads_strict_json, strip_utf8_bom_text
from promptregress.models import RunResult
from promptregress.report import _dumps_report, _pooled_config_names

PARETO_NOTE = (
    "A variant is dominated when another is at least as good on every axis "
    "in use and strictly better on one. Score is maximised. Cost is the "
    "estimated USD on the run and is minimised. Latency is the mean case "
    "latency in milliseconds and is minimised. Equal values on every axis "
    "in use do not dominate, so both variants stay on the frontier. There "
    "is no 1e-12 tie band. If cost is missing on every variant, or latency "
    "is, that axis is left out and named in omitted. A null cost.usd counts "
    "as missing cost. A mix of present and missing on one axis is an error. "
    "dominated_by is the closest dominating variant, which may itself be "
    "dominated. Distance is Euclidean after each axis is oriented so larger "
    "is better and scaled to [0, 1] by its minimum and maximum in this set. "
    "An axis with no spread contributes 0. Equal distances break by variant "
    "name, ascending, in code-point order. Frontier rows are listed first, "
    "by score descending, then by each minimised axis in use, ascending, "
    "then by name ascending. Dominated rows follow, by dominated_by "
    "ascending, then by that same key. The table rounds; JSON retains "
    "exact latency means and preserves distinct axis values. The frontier "
    "describes only these runs. It is not a "
    "confidence interval, and it does not change the gate."
)

_AXIS_SCORE = "score"
_AXIS_COST = "cost"
_AXIS_LATENCY = "latency"
_MINIMISE = (_AXIS_COST, _AXIS_LATENCY)


@dataclass(frozen=True)
class VariantPoint:
    """One variant's mean score and the optional cost and latency axes.

    ``cost`` is estimated USD. ``None`` means the run did not record a
    numeric cost. ``latency_ms`` is mean case latency. ``None`` means latency
    was not supplied. ``exact_latency_ms`` is that mean as a ratio of saved
    integer latencies, when every case latency is an integer. Dominance uses
    it so adjacent integers above ``2**53`` do not collapse. Text uses it when
    the stored float's rendering disagrees with that mean, and when six
    decimals would hide a difference between rows.
    ``exact_score`` is the exact mean of the per-case scores when loaded from a run.
    ``source`` is the file the point was loaded from, used in error text.
    Hand-built points may leave it empty.
    """

    name: str
    score: float
    cost: float | Decimal | None = None
    latency_ms: float | Fraction | None = None
    source: str = ""
    exact_latency_ms: Fraction | None = None
    exact_score: Fraction | None = None


@dataclass(frozen=True)
class ParetoRow:
    """One variant in display order.

    ``cost_unit`` is the cost in the units the frontier compared. A float and
    ``Decimal.from_float`` of it share one unit, so text and JSON print them
    as one cost. ``None`` on a hand-built row falls back to ``exact_cost``,
    then to the shortest spelling of ``cost``.
    """

    name: str
    score: float
    cost: float | Decimal | None
    latency_ms: float | Fraction | None
    on_frontier: bool
    dominated_by: str | None
    exact_cost: Decimal | None = None
    exact_latency_ms: Fraction | None = None
    exact_score: Fraction | None = None
    cost_unit: Decimal | None = None


@dataclass(frozen=True)
class ParetoReport:
    """The frontier for one set of variants.

    ``axes`` always starts with ``score`` and then lists whichever of
    ``cost`` and ``latency`` were present on every variant. ``omitted``
    names an axis that was missing on every variant. ``rows`` is the
    display order documented on :data:`PARETO_NOTE`.
    """

    axes: tuple[str, ...]
    omitted: tuple[str, ...]
    rows: tuple[ParetoRow, ...]
    note: str = PARETO_NOTE


def pareto_frontier(points: Sequence[VariantPoint]) -> ParetoReport:
    """Return the non-dominated set and the closest dominator of each loser.

    See the module docstring for dominance, the two-axis fallback, distance,
    and the display order. Raises ``ValueError`` on an empty set, a missing
    or non-finite axis, or a repeated variant name.
    """
    if len(points) == 0:
        raise ValueError("pareto needs at least one variant")
    cleaned = [_validate(point) for point in points]
    _reject_duplicates(cleaned)
    axes, omitted = _choose_axes(cleaned)
    # One cost alignment for the whole set. Pairwise dominates realigns two
    # costs, so a float beside a decimal nearer Decimal(str(float)) reads as
    # that short spelling even when Decimal.from_float of the float is also
    # in the set. The frontier, the closest dominator, and the display order
    # share this alignment, or the rows are not one Pareto order.
    cost_units = _cost_units(cleaned, axes)
    on_frontier = _frontier_mask(cleaned, axes, cost_units)
    closest = _closest_map(cleaned, axes, on_frontier, cost_units)
    frontier = sorted(
        (point for index, point in enumerate(cleaned) if on_frontier[index]),
        key=lambda point: _order_key(point, axes, cost_units),
    )
    dominated = sorted(
        (point for index, point in enumerate(cleaned) if not on_frontier[index]),
        key=lambda point: (closest[point.name], *_order_key(point, axes, cost_units)),
    )
    # Rows carry the same cost units, so the printed cost column agrees with
    # the frontier and dominated_by columns beside it.
    rows = tuple(
        _row(point, on=True, dominated_by=None, cost_unit=cost_units.get(point.name))
        for point in frontier
    ) + tuple(
        _row(
            point,
            on=False,
            dominated_by=closest[point.name],
            cost_unit=cost_units.get(point.name),
        )
        for point in dominated
    )
    return ParetoReport(axes=axes, omitted=omitted, rows=rows)


def dominates(winner: VariantPoint, loser: VariantPoint, axes: Sequence[str]) -> bool:
    """True when ``winner`` is at least as good on every axis and better on one.

    ``axes`` is a subset of ``score``, ``cost``, and ``latency``. Score is
    maximised. Cost and latency are minimised. The comparison is exact.
    Cost is aligned on this pair. :func:`pareto_frontier` aligns every cost
    in the set instead, so a third cost can change which spelling a float uses.
    """
    return _dominates(winner, loser, axes, None)


def _dominates(
    winner: VariantPoint,
    loser: VariantPoint,
    axes: Sequence[str],
    cost_units: Mapping[str, Decimal] | None,
) -> bool:
    """Dominance on ``axes``. ``cost_units`` is the set alignment, if any."""
    if not axes:
        raise ValueError("dominates needs at least one axis")
    strict = False
    left: float | Decimal | Fraction
    right: float | Decimal | Fraction
    for axis in axes:
        if axis == _AXIS_COST:
            if cost_units is None:
                left, right = _aligned_costs(winner, loser)
            else:
                left = cost_units[winner.name]
                right = cost_units[loser.name]
        else:
            left = _axis_value(winner, axis)
            right = _axis_value(loser, axis)
        at_least, better = _at_least_as_good(left, right, maximize=(axis == _AXIS_SCORE))
        if not at_least:
            return False
        strict = strict or better
    return strict


def point_from_run(
    run: RunResult,
    *,
    source: str,
    decimal_units: bool = False,
    group: Sequence[float | Decimal] | None = None,
) -> VariantPoint:
    """Build a point from a loaded run's mean score, cost, and mean latency.

    ``cost.usd`` of null, and a run with no cost estimate, are a missing
    cost. The mean score and mean latency are the run's own aggregates.
    """
    cost: float | Decimal | None = None
    if run.cost is not None and run.cost.usd is not None:
        cost = run.cost.exact_usd if run.cost.exact_usd is not None else run.cost.usd
    latency = run.mean_latency_ms
    exact_score = run._exact_mean_score(decimal_units=decimal_units, group=group)
    score = float(exact_score)
    exact_latency = (
        run._exact_total_latency_ms() / len(run.results)
        if run.results and (isinstance(latency, Fraction) or math.isfinite(latency))
        else None
    )
    return _validate(
        VariantPoint(
            name=run.config_name,
            score=score,
            cost=cost,
            latency_ms=latency,
            source=source,
            exact_latency_ms=exact_latency,
            exact_score=exact_score if run.results else None,
        )
    )


def load_variant_file(path: str | Path) -> list[VariantPoint]:
    """Load points from one comparison report or one run report.

    A comparison contributes the baseline and then the candidate. A run
    contributes its one config. Matrix ranking JSON raises ``ValueError``
    because it has no per-config cost or latency.
    """
    target = Path(path)
    payload = _read_json_object(target)
    return _points_for_runs(_runs_from_payload(payload, target))


def load_variants(paths: Sequence[str | Path]) -> list[VariantPoint]:
    """Load every file, in the order given.

    Repeated default comparison names are qualified by input report number.
    Other duplicate names are reported by :func:`pareto_frontier`.
    """
    loaded = [_runs_from_payload(_read_json_object(Path(path)), Path(path)) for path in paths]
    # Decimal spellings are shared across the loaded runs. Decimal.from_float(x)
    # whose shortest spelling differs is already x, so it must not rewrite the
    # other run through Decimal(str(x)). A decimal nearer that shortest spelling
    # still shares it.
    pooled = [case.score for report in loaded for run, _ in report for case in run.results]
    decimal_units = any(uses_decimal_spelling(score) for score in pooled)
    reports = [
        _points_for_runs(report, decimal_units=decimal_units, group=pooled) for report in loaded
    ]
    names = _pooled_config_names([[point.name for point in points] for points in reports])
    return [
        replace(point, name=name)
        for points, report_names in zip(reports, names, strict=True)
        for point, name in zip(points, report_names, strict=True)
    ]


def pareto_from_files(paths: Sequence[str | Path]) -> ParetoReport:
    """Load the files and compute the frontier."""
    return pareto_frontier(load_variants(paths))


def format_pareto(report: ParetoReport) -> str:
    """Text table. Ends with a newline.

    Score prints with at least 6 decimals and adds digits when two scores
    in the table would otherwise look the same. Latency prints with 6
    decimals, using the exact mean when that rendering of the stored float
    disagrees with it, and adds decimals when six places would hide a
    difference between rows. Cost prints with 8, or the exact amount when
    that rendering disagrees, adding decimals until distinct costs stay
    distinct. Values that need more than 359 fixed decimal places use
    decimal notation that can include an exponent. A missing axis prints as ``-``.
    """
    omitted = "none" if not report.omitted else ",".join(report.omitted)
    header = ("variant", "score", "cost", "latency", "frontier", "dominated_by")
    score_places = _faithful_places(
        report.rows,
        minimum=6,
        present=lambda row: True,
        render=_format_score,
        identity=_score_identity,
        matches=lambda row, text: float(text) == row.score,
        distinguish_zero=True,
    )
    exact_scores = _score_numbers(report.rows, exact=True) if score_places is None else {}
    cost_places = _cost_places(report.rows)
    latency_places = _latency_places(report.rows)
    exact_latencies = _latency_numbers(report.rows) if latency_places is None else {}
    body = []
    for row in report.rows:
        if latency_places is None:
            latency = str(exact_latencies[row.name]) if row.name in exact_latencies else "-"
        else:
            latency = _format_latency(row, latency_places)
        score = (
            str(exact_scores[row.name])
            if score_places is None
            else _format_score(row, score_places)
        )
        body.append(_cells(row, score, _format_cost(row, cost_places), latency))
    widths = [len(column) for column in header]
    for cells in body:
        for index, cell in enumerate(cells):
            widths[index] = max(widths[index], len(cell))

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)).rstrip()

    lines = [
        "pareto",
        f"n={len(report.rows)}",
        f"axes={','.join(report.axes)}",
        f"omitted={omitted}",
        f"note={report.note}",
        "",
        fmt(header),
        *(fmt(row) for row in body),
    ]
    return strip_unpaired_surrogates("\n".join(lines) + "\n")


def pareto_to_dict(report: ParetoReport, *, exact_costs: bool = True) -> dict[str, object]:
    """Map the report fields in display order, optionally retaining Decimal costs."""
    latencies = _latency_numbers(report.rows)
    scores = _score_numbers(report.rows)
    return {
        "n": len(report.rows),
        "axes": list(report.axes),
        "omitted": list(report.omitted),
        "note": report.note,
        "variants": [
            _variant_dict(row, scores[row.name], latencies.get(row.name), exact_costs=exact_costs)
            for row in report.rows
        ],
    }


def render_pareto_json(payload: Mapping[str, object]) -> str:
    """Render indented JSON, preserving Decimal costs as numbers."""
    return strip_unpaired_surrogates(_dumps_report(dict(payload), allow_nan=False)) + "\n"


def write_pareto_json(payload: Mapping[str, object], path: str | Path) -> None:
    """Write ``payload`` as indented JSON. Rejects NaN and Infinity."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, render_pareto_json(payload))


def _variant_dict(
    row: ParetoRow, score: float | Decimal, latency: float | Decimal | None, *, exact_costs: bool
) -> dict[str, object]:
    dominated = None if row.dominated_by is None else strip_unpaired_surrogates(row.dominated_by)
    return {
        "name": strip_unpaired_surrogates(row.name),
        "score": score,
        "cost": _json_cost(row) if exact_costs else row.cost,
        "latency_ms": latency,
        "on_frontier": row.on_frontier,
        "dominated_by": dominated,
    }


def _cells(row: ParetoRow, score: str, cost: str, latency: str) -> tuple[str, ...]:
    return (
        row.name.replace("\n", " "),
        score,
        cost,
        latency,
        "yes" if row.on_frontier else "no",
        "-" if row.dominated_by is None else row.dominated_by.replace("\n", " "),
    )


def _format_score(row: ParetoRow, places: int) -> str:
    return format_fraction(_score_identity(row), places)


def _format_cost(row: ParetoRow, places: int | None) -> str:
    """Cost at ``places`` decimals, using the exact amount when it disagrees.

    The text and JSON both use the cost in the frontier's units (see
    :func:`_json_cost`). Eight decimals stay when they already show each
    exact cost; more places are used when those strings would collide or
    round a nonzero cost to zero.
    """
    cost = row.cost
    if cost is None:
        return "-"
    if places is None:
        return str(_json_cost(row))
    return format_fraction(_cost_identity(row), places)


def _json_cost(row: ParetoRow) -> float | Decimal | None:
    """The published cost: the exact amount, in the units the frontier compared.

    A float the frontier read as ``Decimal.from_float`` publishes that decimal,
    so it prints as the same number as an equal exact cost. Other floats keep
    their stored value.
    """
    if row.exact_cost is not None:
        return row.exact_cost
    unit = row.cost_unit
    if isinstance(row.cost, float) and unit is not None and unit != Decimal(str(row.cost)):
        return unit
    return row.cost


def _format_latency(row: ParetoRow, places: int) -> str:
    """Latency at ``places`` decimals, using the exact mean when it disagrees.

    JSON retains the exact latency axis. Six decimals stay when they already show the
    relationship between rows.
    """
    latency = row.latency_ms
    if latency is None:
        return "-"
    if isinstance(latency, Fraction):
        return format_fraction(latency, places)
    stored = f"{latency:.{places}f}"
    exact = row.exact_latency_ms
    if exact is None:
        return stored
    exact_text = format_fraction(exact, places)
    if exact_text != stored:
        return exact_text
    return stored


def _cost_places(rows: Sequence[ParetoRow]) -> int | None:
    return _faithful_places(
        rows,
        minimum=8,
        present=_has_cost,
        render=_format_cost,
        identity=_cost_identity,
        matches=_cost_matches,
        distinguish_zero=True,
    )


def _latency_places(rows: Sequence[ParetoRow]) -> int | None:
    return _faithful_places(
        rows,
        minimum=6,
        present=_has_latency,
        render=_format_latency,
        identity=_latency_identity,
        matches=_latency_matches,
        distinguish_zero=True,
    )


def _latency_numbers(rows: Sequence[ParetoRow]) -> dict[str, float | Decimal]:
    present = [row for row in rows if row.latency_ms is not None]
    return _exact_axis_numbers(present, _latency_identity)


def _score_numbers(rows: Sequence[ParetoRow], *, exact: bool = False) -> dict[str, float | Decimal]:
    if not exact and _column_faithful(
        rows, [str(row.score) for row in rows], _score_identity, distinguish_zero=True
    ):
        return {row.name: row.score for row in rows}
    return _exact_axis_numbers(rows, _score_identity)


def _exact_axis_numbers(
    rows: Sequence[ParetoRow], identity: Callable[[ParetoRow], Fraction]
) -> dict[str, float | Decimal]:
    values = mean_latency_numbers([identity(row) for row in rows])
    return {row.name: value for row, value in zip(rows, values, strict=True)}


def _faithful_places(
    rows: Sequence[ParetoRow],
    *,
    minimum: int,
    present: Callable[[ParetoRow], bool],
    render: Callable[[ParetoRow, int], str],
    identity: Callable[[ParetoRow], Fraction],
    matches: Callable[[ParetoRow, str], bool],
    distinguish_zero: bool,
) -> int | None:
    """Minimum places that keep printed values in the same order as the exact ones.

    The default precision is kept when it already shows that order. Past that,
    the fewest precision that also round-trips each value is preferred.
    """
    chosen = [row for row in rows if present(row)]
    if not chosen:
        return minimum
    agreed: int | None = None
    for places in range(minimum, 360):
        texts = [render(row, places) for row in chosen]
        if not _column_faithful(chosen, texts, identity, distinguish_zero=distinguish_zero):
            continue
        if places == minimum or all(
            matches(row, text) for row, text in zip(chosen, texts, strict=True)
        ):
            return places
        if agreed is None:
            agreed = places
    return agreed


def _column_faithful(
    rows: Sequence[ParetoRow],
    texts: Sequence[str],
    identity: Callable[[ParetoRow], Fraction],
    *,
    distinguish_zero: bool = False,
) -> bool:
    seen: dict[Fraction, str] = {}
    for row, text in zip(rows, texts, strict=True):
        key = identity(row)
        if distinguish_zero and Decimal(text).is_zero() != (key == 0):
            return False
        previous = seen.get(key)
        if previous is not None:
            if previous != text:
                return False
            continue
        seen[key] = text
    ordered = [Decimal(seen[key]) for key in sorted(seen)]
    return all(left < right for left, right in zip(ordered, ordered[1:]))


def _has_cost(row: ParetoRow) -> bool:
    return row.cost is not None


def _has_latency(row: ParetoRow) -> bool:
    return row.latency_ms is not None


def _cost_identity(row: ParetoRow) -> Fraction:
    if row.cost_unit is not None:
        return Fraction(row.cost_unit)
    exact = row.exact_cost
    if exact is not None:
        return Fraction(exact)
    cost = row.cost
    assert cost is not None
    return Fraction(str(cost))


def _latency_identity(row: ParetoRow) -> Fraction:
    exact = row.exact_latency_ms
    if exact is not None:
        return exact
    latency = row.latency_ms
    assert latency is not None
    return Fraction(latency)


def _score_identity(row: ParetoRow) -> Fraction:
    return row.exact_score if row.exact_score is not None else Fraction(row.score)


def _cost_matches(row: ParetoRow, text: str) -> bool:
    return Fraction(Decimal(text)) == _cost_identity(row)


def _latency_matches(row: ParetoRow, text: str) -> bool:
    latency = row.latency_ms
    assert latency is not None
    exact = row.exact_latency_ms
    if exact is not None and (isinstance(latency, Fraction) or exact != latency):
        return Fraction(Decimal(text)) == exact
    return float(text) == latency


def _row(
    point: VariantPoint,
    *,
    on: bool,
    dominated_by: str | None,
    cost_unit: Decimal | None = None,
) -> ParetoRow:
    cost = point.cost
    if isinstance(cost, Decimal) and math.isfinite(float(cost)):
        cost = float(cost)
    return ParetoRow(
        name=point.name,
        score=point.score,
        cost=cost,
        latency_ms=point.latency_ms,
        on_frontier=on,
        dominated_by=dominated_by,
        exact_cost=point.cost if isinstance(point.cost, Decimal) else None,
        exact_latency_ms=point.exact_latency_ms,
        exact_score=point.exact_score,
        cost_unit=cost_unit,
    )


def _validate(point: VariantPoint) -> VariantPoint:
    where = _where(point)
    if not isinstance(point.name, str) or point.name == "":
        origin = point.source or "pareto"
        raise ValueError(f"{origin}: variant name is empty")
    score = point.score
    if not isinstance(score, int) or isinstance(score, bool):
        score = _as_finite(score, f"{where}: mean score")
    cost = point.cost
    if isinstance(cost, Decimal):
        if not cost.is_finite():
            raise ValueError(f"{where}: cost must be a finite number")
        if not cost:
            cost = cost.copy_abs()
    elif cost is not None and (not isinstance(cost, int) or isinstance(cost, bool)):
        cost = _as_finite(cost, f"{where}: cost")
    latency = point.latency_ms
    if isinstance(latency, int) and not isinstance(latency, bool):
        latency = Fraction(latency)
    elif latency is not None and not isinstance(latency, Fraction):
        latency = _as_finite(latency, f"{where}: mean latency")
    return replace(point, score=score, cost=cost, latency_ms=latency)


def _where(point: VariantPoint) -> str:
    if point.source:
        return f"{point.source}: variant {point.name!r}"
    return f"variant {point.name!r}"


def _as_finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be a finite number")
    # Signed zero would print as -0.000000. Normalise it.
    return number + 0.0


def _reject_duplicates(points: Sequence[VariantPoint]) -> None:
    seen: dict[str, str] = {}
    for point in points:
        if point.name in seen:
            raise ValueError(
                f"duplicate variant name {point.name!r} ({seen[point.name]} and {_origin(point)})"
            )
        seen[point.name] = _origin(point)


def _origin(point: VariantPoint) -> str:
    return point.source if point.source else "<in memory>"


def _choose_axes(points: Sequence[VariantPoint]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    missing_cost = [point.name for point in points if point.cost is None]
    missing_latency = [point.name for point in points if point.latency_ms is None]
    axes = [_AXIS_SCORE]
    omitted: list[str] = []
    if not missing_cost:
        axes.append(_AXIS_COST)
    elif len(missing_cost) != len(points):
        listed = ", ".join(repr(name) for name in missing_cost)
        raise ValueError(f"missing cost on variant(s) {listed}; other variants have a cost")
    else:
        omitted.append(_AXIS_COST)
    if not missing_latency:
        axes.append(_AXIS_LATENCY)
    elif len(missing_latency) != len(points):
        listed = ", ".join(repr(name) for name in missing_latency)
        raise ValueError(f"missing latency on variant(s) {listed}; other variants have a latency")
    else:
        omitted.append(_AXIS_LATENCY)
    if _AXIS_COST not in axes and _AXIS_LATENCY not in axes:
        raise ValueError("missing cost and latency on every variant")
    return tuple(axes), tuple(omitted)


def _frontier_mask(
    points: Sequence[VariantPoint],
    axes: Sequence[str],
    cost_units: Mapping[str, Decimal],
) -> list[bool]:
    on = [True] * len(points)
    for index, point in enumerate(points):
        for other_index, other in enumerate(points):
            if index == other_index:
                continue
            if _dominates(other, point, axes, cost_units):
                on[index] = False
                break
    return on


def _closest_map(
    points: Sequence[VariantPoint],
    axes: Sequence[str],
    on_frontier: Sequence[bool],
    cost_units: Mapping[str, Decimal],
) -> dict[str, str]:
    if all(on_frontier):
        return {}
    coordinates = _scaled_coordinates(points, axes)
    closest: dict[str, str] = {}
    for index, point in enumerate(points):
        if on_frontier[index]:
            continue
        closest[point.name] = _closest_name(index, points, axes, coordinates, cost_units)
    return closest


def _closest_name(
    index: int,
    points: Sequence[VariantPoint],
    axes: Sequence[str],
    coordinates: Sequence[tuple[Fraction, ...]],
    cost_units: Mapping[str, Decimal],
) -> str:
    """Closest dominator by exact squared distance, with name breaking ties."""
    point = points[index]
    best: tuple[Fraction, str] | None = None
    for other_index, other in enumerate(points):
        if other_index == index:
            continue
        if not _dominates(other, point, axes, cost_units):
            continue
        distance = sum(
            (
                (a - b) ** 2
                for a, b in zip(coordinates[index], coordinates[other_index], strict=True)
            ),
            Fraction(),
        )
        candidate = (distance, other.name)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError(f"variant {point.name!r} is dominated but no dominating variant was found")
    return best[1]


def _scaled_coordinates(
    points: Sequence[VariantPoint],
    axes: Sequence[str],
) -> list[tuple[Fraction, ...]]:
    # Work in rational units so spans and squared distances remain exact.
    # Reflecting a minimized axis leaves the squared distance the same.
    # Costs share one spelling across the frontier, so a float and
    # Decimal.from_float of that float do not open a fake distance.
    columns: list[list[Fraction]] = []
    aligned_costs = (
        aligned_decimals([_required_cost(point) for point in points])
        if _AXIS_COST in axes
        else None
    )
    for axis in axes:
        values = (
            aligned_costs if axis == _AXIS_COST else [_axis_value(point, axis) for point in points]
        )
        assert values is not None
        low, high = min(values), max(values)
        if low != high:
            origin = Fraction(low)
            span = Fraction(high) - origin
            columns.append([(Fraction(value) - origin) / span for value in values])
    return list(zip(*columns, strict=True))


def _required_cost(point: VariantPoint) -> float | Decimal:
    if point.cost is None:
        raise ValueError(f"variant {point.name!r}: missing cost")
    return point.cost


def _aligned_costs(winner: VariantPoint, loser: VariantPoint) -> tuple[Decimal, Decimal]:
    """Cost units in which ``Decimal.from_float(x)`` ties the float ``x``."""
    left, right = aligned_decimals((_required_cost(winner), _required_cost(loser)))
    return left, right


def _axis_value(point: VariantPoint, axis: str) -> float | Decimal | Fraction:
    if axis == _AXIS_SCORE:
        return point.exact_score if point.exact_score is not None else point.score
    if axis == _AXIS_COST:
        if point.cost is None:
            raise ValueError(f"variant {point.name!r}: missing cost")
        return point.cost if isinstance(point.cost, Decimal) else Decimal(str(point.cost))
    if axis == _AXIS_LATENCY:
        if point.exact_latency_ms is not None:
            return point.exact_latency_ms
        if point.latency_ms is None:
            raise ValueError(f"variant {point.name!r}: missing latency")
        return point.latency_ms
    raise ValueError(f"unknown axis {axis!r}")


def _at_least_as_good(
    left: float | Decimal | Fraction, right: float | Decimal | Fraction, *, maximize: bool
) -> tuple[bool, bool]:
    if maximize:
        return left >= right, left > right
    return left <= right, left < right


def _cost_units(points: Sequence[VariantPoint], axes: Sequence[str]) -> Mapping[str, Decimal]:
    """Group cost units. A float and ``Decimal.from_float`` of it tie."""
    if _AXIS_COST not in axes:
        return {}
    units = aligned_decimals([_required_cost(point) for point in points])
    return {point.name: unit for point, unit in zip(points, units, strict=True)}


def _order_key(
    point: VariantPoint,
    axes: Sequence[str],
    cost_units: Mapping[str, Decimal] | None = None,
) -> tuple[object, ...]:
    parts: list[object] = [-_axis_value(point, _AXIS_SCORE)]
    for axis in _MINIMISE:
        if axis not in axes:
            continue
        if axis == _AXIS_COST and cost_units is not None:
            parts.append(cost_units[point.name])
        else:
            parts.append(_axis_value(point, axis))
    parts.append(point.name)
    return tuple(parts)


def _runs_from_payload(payload: dict[str, Any], path: Path) -> list[tuple[RunResult, str]]:
    if "baseline" in payload or "candidate" in payload:
        baseline = payload.get("baseline")
        candidate = payload.get("candidate")
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            raise ValueError(
                f"{path}: comparison report needs object fields 'baseline' and 'candidate'"
            )
        return [
            _run_from_side(baseline, path, "baseline"),
            _run_from_side(candidate, path, "candidate"),
        ]
    if "config_name" in payload and "results" in payload:
        return [_run_from_side(payload, path, None)]
    if "rows" in payload and "best" in payload:
        raise ValueError(
            f"{path}: matrix ranking JSON stores mean_score but not per-config cost or "
            "latency. Pass comparison JSON from compare --report-json or run JSON from "
            "run --out."
        )
    if is_history_record(payload):
        raise ValueError(
            f"{path}: this is a history record of headline metrics, not a comparison "
            "or a run report. Pass compare --report-json or run --out files."
        )
    raise ValueError(
        f"{path}: expected a comparison report (baseline and candidate) "
        "or a run report (config_name and results)"
    )


def _run_from_side(raw: dict[str, Any], path: Path, side: str | None) -> tuple[RunResult, str]:
    label = str(path) if side is None else f"{path} {side}"
    source = str(path) if side is None else f"{path} ({side})"
    run = run_from_dict(raw, label=label)
    return run, source


def _points_for_runs(
    runs: Sequence[tuple[RunResult, str]],
    *,
    decimal_units: bool = False,
    group: Sequence[float | Decimal] | None = None,
) -> list[VariantPoint]:
    # Precise decimal scores and ordinary report floats must share units
    # across the frontier, including when they came from separate reports.
    # Decimal.from_float(x) with a different shortest spelling already shares
    # the float's fraction. A decimal nearer the shortest spelling still uses it.
    pooled = group
    if pooled is None:
        pooled = [case.score for run, _ in runs for case in run.results]
    decimal_units = decimal_units or any(uses_decimal_spelling(score) for score in pooled)
    return [
        point_from_run(run, source=source, decimal_units=decimal_units, group=pooled)
        for run, source in runs
    ]


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Report not found: {path}")
    try:
        text = strip_utf8_bom_text(path.read_text(encoding="utf-8-sig"))
    except UnicodeError as exc:
        raise ValueError(f"{path}: not valid UTF-8: {exc}") from exc
    if text.strip() == "":
        raise ValueError(f"{path}: file is empty")
    try:
        payload = loads_strict_json(text, parse_float=_JSONFloat)
    except json.JSONDecodeError as exc:
        if _looks_like_history(text):
            raise ValueError(
                f"{path}: this is a history JSONL file, not a comparison or a run "
                "report. Pass compare --report-json or run --out files."
            ) from exc
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: report must be a JSON object")
    return payload


def _looks_like_history(text: str) -> bool:
    saw_row = False
    for line in text.split("\n"):
        raw = line.strip().lstrip("\ufeff")
        if raw == "":
            continue
        try:
            row = loads_strict_json(raw)
        except (ValueError, RecursionError):
            return False
        if not is_history_record(row):
            return False
        saw_row = True
    return saw_row
