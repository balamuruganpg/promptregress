"""Arithmetic regressions from review 64.

``Decimal.from_float(x)`` is the same number as ``x``. Correlation, pass cuts,
conformal ties, Pareto cost, sample spread, judge disagreement, and equal
assertion weights follow that number. ``Decimal("0.1")`` still shares its
spelling with the float, and ``Decimal(str(x))`` stays distinct from
``Decimal.from_float(x)`` when a large float is read at full precision.
"""

import json
import sys
from decimal import Decimal
from fractions import Fraction

import pytest

from promptregress.calibration import (
    calibrate,
    judge_agreement_for_run,
    mean_pairwise_absolute,
    pearson,
    spearman,
)
from promptregress.conformal import calibrate_threshold, predict_pass
from promptregress.models import AssertionSpec, Case, CaseResult, Suite
from promptregress.pareto import VariantPoint, dominates, pareto_frontier
from promptregress.providers import MockProvider
from promptregress.report import render_run_json
from promptregress.runner import _aggregate_samples, run_suite
from promptregress.scorers import ScoringContext, score_case

_POWER = float(2**60)
_SPELLING_GAP = float("1.0000000000000001e18")
_HUGE = sys.float_info.max
_VALUES = [1 / 3, 2.0**-54, 0.1, 1e23, _POWER, _SPELLING_GAP, _HUGE, 1.2e308]
_UNIT = [1 / 3, 2.0**-54, 0.1]


def _long(value: float) -> str:
    return format(Decimal.from_float(value), "f")


def _numbers(text: str) -> dict[str, object]:
    return json.loads(text, parse_float=Decimal)


@pytest.mark.parametrize("value", _VALUES)
def test_from_float_pair_has_undefined_correlation_and_zero_mae(value: float) -> None:
    exact = Decimal.from_float(value)
    assert value == exact
    assert pearson([value, exact], [0, 1]) is None
    assert spearman([value, exact], [0, 1]) is None
    assert pearson([exact, value], [0, 1]) is None
    assert spearman([exact, value], [0, 1]) is None
    report = calibrate([value, exact], [value, value])
    assert report.pearson is None
    assert report.spearman is None
    assert report.mae == 0.0


@pytest.mark.parametrize("value", _UNIT)
@pytest.mark.parametrize("score_exact", [False, True])
@pytest.mark.parametrize("cut_exact", [False, True])
def test_from_float_cut_passes_with_the_human(
    value: float, score_exact: bool, cut_exact: bool
) -> None:
    exact = Decimal.from_float(value)
    score = exact if score_exact else value
    cut = exact if cut_exact else value
    report = calibrate([score], [1], threshold=cut)
    assert report.both_pass == 1
    assert report.judge_only == 0
    assert report.human_only == 0
    assert report.both_fail == 0
    assert report.kappa == 1.0


def test_short_spellings_stay_distinct_from_full_binary_floats() -> None:
    assert pearson([0.1, Decimal("0.1")], [0, 1]) is None
    assert calibrate([0.1, Decimal("0.1")], [0.1, 0.1]).mae == 0.0
    longer = Decimal("0.10000000000000000001")
    assert pearson([0.1, longer], [0, 1]) == 1.0
    huge = sys.float_info.max
    assert pearson([huge, Decimal(str(huge))], [0, 1]) == -1.0
    assert pearson([huge, Decimal.from_float(huge)], [0, 1]) is None


@pytest.mark.parametrize("value", _UNIT)
def test_conformal_tie_at_from_float_threshold_passes(value: float) -> None:
    exact = Decimal.from_float(value)
    for score in (value, exact):
        for cut in (value, exact):
            assert predict_pass(score, cut) is True
    pure = calibrate_threshold([value, value], [0, 0], Decimal("0.5"))
    assert pure.empirical_error_rate == 1.0
    assert pure.threshold == value
    for scores in ((value, exact), (exact, value)):
        mixed = calibrate_threshold(scores, [0, 0], Decimal("0.5"))
        assert mixed.empirical_error_rate == 1.0
        assert mixed.threshold == value
        assert predict_pass(value, mixed.threshold) is True
        assert predict_pass(exact, mixed.threshold) is True


@pytest.mark.parametrize("value", _VALUES)
def test_pareto_from_float_cost_does_not_dominate(value: float) -> None:
    exact = Decimal.from_float(value)
    shared = {
        "score": 0.5,
        "latency_ms": Fraction(1),
        "exact_latency_ms": Fraction(1),
        "exact_score": Fraction(1, 2),
    }
    point_a = VariantPoint(name="a", cost=value, **shared)
    point_b = VariantPoint(name="b", cost=exact, **shared)
    assert not dominates(point_a, point_b, ("score", "cost", "latency"))
    assert not dominates(point_b, point_a, ("score", "cost", "latency"))
    report = pareto_frontier([point_b, point_a])
    by_name = {row.name: row for row in report.rows}
    assert by_name["a"].on_frontier and by_name["a"].dominated_by is None
    assert by_name["b"].on_frontier and by_name["b"].dominated_by is None
    assert by_name["a"].cost == value
    assert by_name["b"].cost == value
    assert by_name["a"].exact_cost is None
    assert by_name["b"].exact_cost == exact


def _scored(score: float | Decimal) -> CaseResult:
    return CaseResult("c", "p", {}, score, False, 1)


@pytest.mark.parametrize("value", _VALUES)
def test_aggregate_from_float_pair_has_zero_population_sd(value: float) -> None:
    exact = Decimal.from_float(value)
    mixed = _aggregate_samples([_scored(value), _scored(exact)])
    flipped = _aggregate_samples([_scored(exact), _scored(value)])
    floats = _aggregate_samples([_scored(value), _scored(value)])
    assert mixed.score_sd == 0.0
    assert flipped.score_sd == 0.0
    assert floats.score_sd == 0.0
    assert mixed.score == value
    assert mixed.sample_scores == [value, value]
    assert floats.score == value


@pytest.mark.parametrize("value", _UNIT)
def test_sampled_judge_from_float_text_has_zero_score_sd(value: float) -> None:
    suite = Suite(
        "s",
        [Case("c", "q", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])],
    )

    def _run(responses: tuple[str, ...]):
        judge = MockProvider(rules=[("Output: p", responses)], vary=True)
        return run_suite(
            suite,
            MockProvider(default="p"),
            "r",
            samples=2,
            context=ScoringContext(judge=judge),
        )

    mixed_run = _run((str(value), _long(value)))
    control = _run((str(value), str(value))).results[0]
    mixed = mixed_run.results[0]
    assert mixed.sample_scores == [value, value]
    assert mixed.score == value
    assert mixed.score_sd == 0.0
    assert mixed.passed is False
    assert control.score_sd == 0.0
    assert control.passed is False
    row = _numbers(render_run_json(mixed_run))["results"][0]
    assert row["score_sd"] == 0
    assert row["sample_scores"][0] == row["sample_scores"][1] == Decimal(str(value))


@pytest.mark.parametrize("value", _UNIT)
def test_ensemble_from_float_text_has_zero_pairwise_gap(value: float) -> None:
    exact = Decimal.from_float(value)
    case = Case(
        "c",
        "q",
        None,
        [
            AssertionSpec(
                "llm_judge",
                params={
                    "rubric": "grade",
                    "judges": [
                        {
                            "provider": "mock",
                            "model": "a",
                            "rubric": "a",
                            "mock_rules": [["\nOutput: p\n", str(value)]],
                        },
                        {
                            "provider": "mock",
                            "model": "b",
                            "rubric": "b",
                            "mock_rules": [["\nOutput: p\n", _long(value)]],
                        },
                    ],
                },
            )
        ],
    )
    result = run_suite(Suite("s", [case]), MockProvider(default="p"), "r")
    row = result.results[0]
    assert row.judge_scores == (("mock/a", value), ("mock/b", value))
    agreement = judge_agreement_for_run(result, "candidate")
    assert agreement is not None
    assert agreement.mean_pairwise_abs == 0.0
    assert agreement.fleiss_kappa == 1.0
    assert agreement.per_judge_mean == (value, value)
    payload = _numbers(render_run_json(result))
    scores = payload["results"][0]["judge_scores"]
    assert scores[0][1] == scores[1][1] == Decimal(str(value))
    assert mean_pairwise_absolute([(value, value)]) == 0.0
    assert exact == Decimal(_long(value))


def _weighted(hit: float | Decimal, miss: float | Decimal):
    case = Case(
        "c",
        "p",
        None,
        [
            AssertionSpec("contains", value="p", weight=hit),
            AssertionSpec("contains", value="nope", weight=miss),
        ],
    )
    return score_case(case, "p")


@pytest.mark.parametrize("value", _UNIT)
@pytest.mark.parametrize("hit_exact", [False, True])
@pytest.mark.parametrize("miss_exact", [False, True])
def test_equal_from_float_weights_average_one_half(
    value: float, hit_exact: bool, miss_exact: bool
) -> None:
    exact = Decimal.from_float(value)
    outcome = _weighted(exact if hit_exact else value, exact if miss_exact else value)
    assert outcome[0] == {"contains": 0.5}
    assert outcome[1] == 0.5
    assert outcome[2] is False
    assert outcome._exact_score == Fraction(1, 2)


def test_weight_one_and_finer_decimals_keep_their_mean() -> None:
    for hit, miss in (
        (1.0, Decimal.from_float(1.0)),
        (Decimal.from_float(1.0), 1.0),
        (Decimal.from_float(1.0), Decimal.from_float(1.0)),
    ):
        outcome = _weighted(hit, miss)
        assert outcome[1] == 0.5
        assert outcome._exact_score == Fraction(1, 2)
    longer = Decimal("0.10000000000000000001")
    finer = _weighted(Decimal("0.1"), longer)
    assert finer._exact_score != Fraction(1, 2)
    assert finer[2] is False
