"""Pareto cost order from review 66.

A float and ``Decimal.from_float`` of that float are one cost. A third cost
one quarter of the way from ``Decimal(str(float))`` toward the binary value
is nearer the short spelling, so a pair that omits ``Decimal.from_float``
reads the float as that spelling. The frontier aligns every cost in the set
once. Pairwise ``dominates`` still aligns only its two arguments.
"""

import itertools
from decimal import Decimal
from fractions import Fraction

import pytest

from promptregress._numeric import aligned_decimals, score_fractions
from promptregress.flaky import _one_case
from promptregress.irt import fit_runs
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import CaseResult, RunResult
from promptregress.pareto import VariantPoint, dominates, pareto_frontier

_AXES = ("score", "cost", "latency")
_CHEAPER_MID = [
    ("mid", True, None),
    ("exact", False, "mid"),
    ("float", False, "mid"),
]
_DEARER_MID = [
    ("exact", True, None),
    ("float", True, None),
    ("mid", False, "exact"),
]
# (float, reviewed quarter cost, frontier rows). The quarter sits closer to
# Decimal(str(float)) than to Decimal.from_float(float).
_REVIEWED = [
    pytest.param(1 / 3, Decimal("0.3333333333333333037074040641"), _CHEAPER_MID, id="one-third"),
    pytest.param(float(2**60), Decimal("1152921504606846994"), _DEARER_MID, id="two-to-60"),
    pytest.param(
        float("1.0000000000000001e18"),
        Decimal("1000000000000000107"),
        _CHEAPER_MID,
        id="spelling-gap",
    ),
    pytest.param(
        2.0**-54,
        Decimal("5.551115123125782925529539585E-17"),
        _DEARER_MID,
        id="two-to-minus-54",
    ),
]


def _quarter(value: float) -> Decimal:
    exact = Decimal.from_float(value)
    return Decimal(str(value)) + (exact - Decimal(str(value))) / 4


def _point(name: str, cost: float | Decimal, *, latency: bool) -> VariantPoint:
    return VariantPoint(
        name=name,
        score=0.5,
        cost=cost,
        latency_ms=Fraction(1) if latency else None,
        exact_latency_ms=Fraction(1) if latency else None,
        exact_score=Fraction(1, 2),
    )


def _points(value: float, mid: Decimal, *, latency: bool) -> list[VariantPoint]:
    return [
        _point("float", value, latency=latency),
        _point("exact", Decimal.from_float(value), latency=latency),
        _point("mid", mid, latency=latency),
    ]


def _rows(points: list[VariantPoint]) -> list[tuple[str, bool, str | None]]:
    report = pareto_frontier(points)
    return [(row.name, row.on_frontier, row.dominated_by) for row in report.rows]


@pytest.mark.parametrize(("value", "mid", "expected"), _REVIEWED)
def test_quarter_cost_frontier_uses_one_set_alignment(
    value: float,
    mid: Decimal,
    expected: list[tuple[str, bool, str | None]],
) -> None:
    exact = Decimal.from_float(value)
    assert _quarter(value) == mid
    assert float(mid) == value
    aligned = aligned_decimals([value, exact, mid])
    assert aligned[0] == aligned[1] == exact
    assert aligned[2] == mid
    for latency in (True, False):
        points = _points(value, mid, latency=latency)
        for order in itertools.permutations(points):
            report = pareto_frontier(list(order))
            shown = [(row.name, row.on_frontier, row.dominated_by) for row in report.rows]
            assert shown == expected
        if latency:
            assert report.axes == _AXES
            assert report.omitted == ()
        else:
            assert report.axes == ("score", "cost")
            assert report.omitted == ("latency",)


@pytest.mark.parametrize(("value", "mid", "expected"), _REVIEWED)
def test_pairwise_dominates_still_aligns_only_the_pair(
    value: float,
    mid: Decimal,
    expected: list[tuple[str, bool, str | None]],
) -> None:
    """The two-argument predicate does not see the third cost.

    Composing those pairs is the cycle in review 66. The frontier rows are
    the set alignment, not that cycle.
    """
    exact = Decimal.from_float(value)
    short = Decimal(str(value))
    points = {point.name: point for point in _points(value, mid, latency=True)}
    assert not dominates(points["float"], points["exact"], _AXES)
    assert not dominates(points["exact"], points["float"], _AXES)
    assert dominates(points["float"], points["mid"], _AXES) is (short < mid)
    assert dominates(points["mid"], points["float"], _AXES) is (mid < short)
    assert dominates(points["exact"], points["mid"], _AXES) is (exact < mid)
    assert dominates(points["mid"], points["exact"], _AXES) is (mid < exact)
    pair = _rows([points["float"], points["mid"]])
    if short < mid:
        assert pair == [("float", True, None), ("mid", False, "float")]
    else:
        assert pair == [("mid", True, None), ("float", False, "mid")]
    assert _rows(list(points.values())) == expected
    assert pair != expected


@pytest.mark.parametrize(("value", "mid", "_expected"), _REVIEWED)
def test_score_group_keeps_float_with_from_float(
    value: float, mid: Decimal, _expected: list[tuple[str, bool, str | None]]
) -> None:
    exact = Decimal.from_float(value)
    values = [value, exact, mid]
    fractions = score_fractions(values)
    assert fractions[0] == fractions[1] == Fraction(exact)
    assert fractions[2] == Fraction(mid)
    assert fractions[0] != fractions[2]
    case = _one_case("0", [(True, value), (False, exact), (True, mid)], 3)
    assert case.scores[0] == case.scores[1] == exact
    assert case.scores[2] == mid
    assert case.sd != 0.0


def _run(name: str, score: float | Decimal) -> RunResult:
    return RunResult("s", name, [CaseResult("c", "", {}, score, True, 1)])


@pytest.mark.parametrize(("value", "mid", "_expected"), _REVIEWED)
def test_matrix_and_irt_keep_float_with_from_float(
    value: float, mid: Decimal, _expected: list[tuple[str, bool, str | None]]
) -> None:
    exact = Decimal.from_float(value)
    runs = [_run("float", value), _run("exact", exact), _run("mid", mid)]
    ranking = rank_runs(
        [(MatrixConfig(run.config_name, "mock", "{input}"), run, "mock") for run in runs],
        suite_name="s",
        n_boot=1,
    )
    by_name = {row.name: row for row in ranking.rows}
    assert by_name["float"].mean_score == by_name["exact"].mean_score == value
    assert by_name["float"].diff_vs_best == by_name["exact"].diff_vs_best
    if exact > mid:
        assert [row.name for row in ranking.rows] == ["exact", "float", "mid"]
    else:
        assert [row.name for row in ranking.rows] == ["mid", "exact", "float"]
    fitted = fit_runs(runs, iterations=1)
    abilities = {item.model: item for item in fitted.abilities}
    assert abilities["float"].theta == abilities["exact"].theta
    assert abilities["float"].rank == abilities["exact"].rank
    if 0.0 <= value <= 1.0:
        assert abilities["mid"].rank != abilities["float"].rank
