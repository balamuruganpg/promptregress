"""Arithmetic regressions from review 65.

``Decimal.from_float(x)`` is the same number as ``x``. ``Decimal("0.25")`` is
that float's own spelling and must not rewrite a different score through
``Decimal(str(float))``. ``Decimal(str(x))`` stays distinct from
``Decimal.from_float(x)`` when the shortest spelling drops digits. Short
spellings such as ``0.1`` still match ``Decimal("0.1")``.
"""

import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import pvariance

import pytest

from promptregress._numeric import aligned_decimals, score_fractions
from promptregress.flaky import _one_case
from promptregress.irt import fit_runs
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import CaseResult, RunResult
from promptregress.pareto import VariantPoint, dominates, pareto_from_files, pareto_frontier
from promptregress.report import render_run_json
from promptregress.stats import compare_runs

_AXES = ("score", "cost", "latency")
_BINARY_THIRD = Fraction(6004799503160661, 18014398509481984)
_BINARY_MEAN = Fraction(10508399130531157, 36028797018963968)
_SPELLED_MEAN = Fraction(5833333333333333, 20000000000000000)
_MEAN_GAP = Fraction(40763338773, 5497558138880000000000000000)
_FLOAT_MEAN = 0.29166666666666663
_EXACT_VARIANCE = Fraction(2253601067072406824083110727225, 1460333491462920270524202092593152)
_POWER = float(2**60)
_SPELLING_GAP = float("1.0000000000000001e18")
_HUGE = sys.float_info.max
_ANCHORS = [Decimal("0.25"), Decimal("0"), Decimal("0.5"), Decimal("0.1")]
_GAP_FLOATS = [1 / 3, _POWER, _SPELLING_GAP, _HUGE]
_UNINFORMATIVE = (
    "Ability estimates are uninformative: every model has the same responses. "
    "The table does not rank those models."
)
_OBSERVED = "Ability rankings use observed row means because the fitted spread is small."


def _shared_point(name: str, cost: float | Decimal) -> VariantPoint:
    return VariantPoint(
        name=name,
        score=0.5,
        cost=cost,
        latency_ms=Fraction(1),
        exact_latency_ms=Fraction(1),
        exact_score=Fraction(1, 2),
    )


def _rows(points: list[VariantPoint]) -> list[tuple[str, bool, str | None]]:
    report = pareto_frontier(points)
    return [(row.name, row.on_frontier, row.dominated_by) for row in report.rows]


def _case(case_id: str, score: float | Decimal) -> CaseResult:
    return CaseResult(case_id, "", {}, score, True, 1)


def _run(name: str, scores: list[tuple[str, float | Decimal]]) -> RunResult:
    return RunResult("s", name, [_case(case_id, score) for case_id, score in scores])


def test_binary_mean_gap_is_the_reviewed_fraction() -> None:
    assert Fraction(1 / 3) == _BINARY_THIRD
    assert _BINARY_MEAN - _SPELLED_MEAN == _MEAN_GAP
    assert float(_BINARY_MEAN) == float(_SPELLED_MEAN) == _FLOAT_MEAN


def test_pareto_mid_cost_is_cheaper_than_both_spellings_of_one_third() -> None:
    third = 1 / 3
    points = [
        _shared_point("float", third),
        _shared_point("exact", Decimal.from_float(third)),
        _shared_point("mid", Decimal("0.33333333333333331")),
    ]
    by_name = {point.name: point for point in points}
    assert not dominates(by_name["float"], by_name["exact"], _AXES)
    assert not dominates(by_name["exact"], by_name["float"], _AXES)
    assert not dominates(by_name["float"], by_name["mid"], _AXES)
    assert dominates(by_name["mid"], by_name["float"], _AXES)
    assert not dominates(by_name["exact"], by_name["mid"], _AXES)
    assert dominates(by_name["mid"], by_name["exact"], _AXES)
    assert _rows(points) == [
        ("mid", True, None),
        ("exact", False, "mid"),
        ("float", False, "mid"),
    ]


def test_pareto_tied_power_of_two_dominates_the_cost_between_spellings() -> None:
    points = [
        _shared_point("float", _POWER),
        _shared_point("exact", Decimal.from_float(_POWER)),
        _shared_point("mid", Decimal("1152921504606846980")),
    ]
    by_name = {point.name: point for point in points}
    assert not dominates(by_name["float"], by_name["exact"], _AXES)
    assert not dominates(by_name["exact"], by_name["float"], _AXES)
    assert dominates(by_name["exact"], by_name["mid"], _AXES)
    assert not dominates(by_name["mid"], by_name["float"], _AXES)
    assert _rows(points) == [
        ("exact", True, None),
        ("float", True, None),
        ("mid", False, "exact"),
    ]


@pytest.mark.parametrize("value", [_POWER, 2.0**-54, 1 / 3])
def test_tied_from_float_cost_displays_in_name_order(value: float) -> None:
    report = pareto_frontier(
        [
            _shared_point("a", value),
            _shared_point("b", Decimal.from_float(value)),
        ]
    )
    assert [row.name for row in report.rows] == ["a", "b"]
    assert [row.cost for row in report.rows] == [value, value]
    assert report.rows[0].exact_cost is None
    assert report.rows[1].exact_cost == Decimal.from_float(value)
    assert all(row.on_frontier and row.dominated_by is None for row in report.rows)


def test_score_fraction_keeps_one_third_with_an_exact_decimal() -> None:
    exact = Decimal.from_float(1 / 3)
    values = [Decimal("0.25"), exact, 1 / 3]
    assert score_fractions(values) == [Fraction(1, 4), _BINARY_THIRD, _BINARY_THIRD]
    aligned = aligned_decimals(values)
    assert aligned[1] == aligned[2] == exact
    # A short decimal still shares its spelling with the float.
    assert score_fractions([Decimal("0.25"), 0.1]) == [Fraction("0.25"), Fraction("0.1")]
    assert score_fractions([Decimal("0.1"), 0.3]) == [Fraction("0.1"), Fraction("0.3")]


@pytest.mark.parametrize("anchor", _ANCHORS)
@pytest.mark.parametrize("value", _GAP_FLOATS)
def test_exact_decimal_anchor_does_not_spell_a_gap_float(anchor: Decimal, value: float) -> None:
    exact = Decimal.from_float(value)
    binary = Fraction(value)
    assert score_fractions([anchor, exact, value]) == [Fraction(anchor), binary, binary]
    assert score_fractions([anchor, value])[1] == binary
    assert score_fractions([anchor, exact])[1] == binary
    spelled = _run("spelled", [("0", anchor), ("1", value)])
    full = _run("full", [("0", anchor), ("1", exact)])
    assert spelled._exact_mean_score() == full._exact_mean_score()
    assert spelled._exact_mean_score(decimal_units=True) == full._exact_mean_score()
    assert full._exact_mean_score() == (Fraction(anchor) + binary) / 2


def test_one_third_means_stay_on_the_binary_average() -> None:
    anchor = Decimal("0.25")
    exact = Decimal.from_float(1 / 3)
    spelled = _run("spelled", [("0", anchor), ("1", 1 / 3)])
    full = _run("full", [("0", anchor), ("1", exact)])
    assert spelled._exact_mean_score() == full._exact_mean_score() == _BINARY_MEAN
    assert float(spelled._exact_mean_score()) == _FLOAT_MEAN


def test_pareto_score_frontier_ties_float_and_from_float(tmp_path: Path) -> None:
    exact = Decimal.from_float(1 / 3)
    runs = [
        _run("a", [("0", Decimal("0.25")), ("1", exact)]),
        _run("b", [("0", Decimal("0.25")), ("1", 1 / 3)]),
    ]
    paths = []
    for run in runs:
        path = tmp_path / f"{run.config_name}.json"
        path.write_text(render_run_json(run), encoding="utf-8")
        paths.append(path)
    report = pareto_from_files(paths)
    assert [(row.name, row.on_frontier, row.dominated_by) for row in report.rows] == [
        ("a", True, None),
        ("b", True, None),
    ]
    assert report.rows[0].exact_score == report.rows[1].exact_score == _BINARY_MEAN
    assert report.rows[0].score == report.rows[1].score == _FLOAT_MEAN


@pytest.mark.parametrize(
    ("left", "right"),
    [(1 / 3, Decimal.from_float(1 / 3)), (Decimal.from_float(1 / 3), 1 / 3)],
)
def test_matrix_exact_decimal_tie_breaks_by_name(
    left: float | Decimal, right: float | Decimal
) -> None:
    runs = [
        _run("a", [("0", Decimal("0.25")), ("1", left)]),
        _run("b", [("0", Decimal("0.25")), ("1", right)]),
    ]
    ranking = rank_runs(
        [(MatrixConfig(run.config_name, "mock", "{input}"), run, "mock") for run in runs],
        suite_name="s",
        n_boot=1,
    )
    assert ranking.best_name == "a"
    assert [(row.name, row.mean_score, row.diff_vs_best) for row in ranking.rows] == [
        ("a", _FLOAT_MEAN, 0.0),
        ("b", _FLOAT_MEAN, 0.0),
    ]
    assert all(run._exact_mean_score() == _BINARY_MEAN for run in runs)
    comparison = compare_runs(runs[0], runs[1], n_boot=1)
    assert [row.outcome for row in comparison.per_case] == ["tie", "tie"]
    assert comparison.mean_diff == 0.0


def test_irt_exact_decimal_responses_stay_uninformative() -> None:
    exact = Decimal.from_float(1 / 3)
    runs = [
        _run("float", [("a", Decimal("0.25")), ("c", 1 / 3)]),
        _run("decimal", [("a", Decimal("0.25")), ("c", exact)]),
    ]
    for iterations in (1, 20):
        actual = fit_runs(runs, iterations=iterations)
        shown = [(item.model, item.rank, item.theta) for item in actual.abilities]
        assert shown == [("decimal", 1, 0.0), ("float", 1, 0.0)]
        assert _UNINFORMATIVE in actual.details
        assert _OBSERVED not in actual.details


def test_flaky_exact_decimal_scores_stay_equal_to_the_float() -> None:
    exact = Decimal.from_float(1 / 3)
    pair = _one_case("0", [(True, 1 / 3), (False, exact)], 2)
    assert pair.sd == 0.0
    assert pair.scores[0] == pair.scores[1] == 1 / 3
    case = _one_case(
        "0",
        [(True, 1 / 3), (False, exact), (True, Decimal("0.25"))],
        3,
    )
    assert case.scores[0] == case.scores[1] == 1 / 3
    assert case.scores[0] == case.scores[1]
    fractions = score_fractions(case.scores)
    assert fractions[0] == fractions[1] == _BINARY_THIRD
    assert fractions[2] == Fraction(1, 4)
    assert pvariance(fractions) == _EXACT_VARIANCE
    assert case.mean == 0.3055555555555555
    assert case.sd == 0.0392837100659193
