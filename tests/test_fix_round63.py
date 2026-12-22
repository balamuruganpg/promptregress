"""Arithmetic regressions from review 63.

``Decimal.from_float(x)`` is the same number as ``x``. A Decimal finer than
binary64, such as ``Decimal("0.1")``, still shares a spelling with that float
and stays distinct from a longer spelling.
"""

import json
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress._numeric import score_fractions
from promptregress.cluster import cluster_failures
from promptregress.flaky import _one_case, _population_sd
from promptregress.irt import fit_runs
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import Case, CaseResult, RunResult, Suite
from promptregress.pareto import pareto_from_files, point_from_run
from promptregress.report import render_json, render_run_json
from promptregress.risk import labeled_cases, predict_proba, regression_label, train
from promptregress.select import prioritize
from promptregress.stats import compare_runs

_UNINFORMATIVE = (
    "Ability estimates are uninformative: every model has the same responses. "
    "The table does not rank those models."
)
_OBSERVED = "Ability rankings use observed row means because the fitted spread is small."
_SPELLING_GAP = float("1.0000000000000001e18")
_POWER = float(2**60)
_HUGE = sys.float_info.max
_BASELINE_MEAN = Fraction(24019198012642645, 36028797018963968)
_COMPARE_PAIRS = [
    (Decimal.from_float(1e23), 1e23),
    (1e23, Decimal.from_float(1e23)),
    (Decimal.from_float(_SPELLING_GAP), _SPELLING_GAP),
    (Decimal.from_float(_POWER), _POWER),
    (Decimal.from_float(_HUGE), _HUGE),
    (Decimal.from_float(1.2e308), 1.2e308),
    (Decimal.from_float(1 / 3), 1 / 3),
    (Decimal.from_float(2.0**-54), 2.0**-54),
]
_CLUSTER_PAIRS = [
    (Decimal.from_float(1 / 3), 1 / 3),
    (1 / 3, Decimal.from_float(1 / 3)),
    (Decimal.from_float(2.0**-54), 2.0**-54),
    (Decimal.from_float(1e23), 1e23),
    (1e23, Decimal.from_float(1e23)),
]
_MATRIX_VALUES = [1e23, _POWER, _SPELLING_GAP, _HUGE, 1 / 3]
_PARETO_VALUES = [1 / 3, 1e23, _HUGE]
_SD_VALUES = [1 / 3, 1e23, _POWER, _HUGE]
_SELECT_PAIRS = [
    (Decimal.from_float(1 / 3), 1 / 3),
    (1e23, Decimal.from_float(1e23)),
]


def _run(name: str, score: float | Decimal, case_id: str = "0") -> RunResult:
    return RunResult("s", name, [CaseResult(case_id, "", {}, score, True, 1)])


def _pair(baseline: float | Decimal, candidate: float | Decimal):
    return compare_runs(_run("b", baseline), _run("c", candidate), n_boot=1)


def _odd_scores(odd: float | Decimal) -> tuple[list[float | Decimal], list[float | Decimal]]:
    baseline: list[float | Decimal] = []
    candidate: list[float | Decimal] = []
    for i in range(20):
        if i % 2 == 0:
            baseline.append(1.0)
            candidate.append(0.25)
        else:
            baseline.append(odd)
            candidate.append(1 / 3)
    return baseline, candidate


def _fit(baseline: list[float | Decimal], candidate: list[float | Decimal]):
    base = RunResult(
        "s",
        "b",
        [CaseResult(str(i), "", {}, score, True, 1) for i, score in enumerate(baseline)],
    )
    cand = RunResult(
        "s",
        "c",
        [CaseResult(str(i), "", {}, score, True, 1) for i, score in enumerate(candidate)],
    )
    return train([compare_runs(base, cand, n_boot=1)], iterations=5), base, cand


def test_exact_binary_decimal_matches_float_fraction() -> None:
    values = [1 / 3, 2.0**-54, 1e23, _POWER, _SPELLING_GAP, _HUGE, 1.2e308]
    for value in values:
        exact = Decimal.from_float(value)
        assert value == exact
        assert score_fractions([exact, value]) == [Fraction(value), Fraction(value)]
    # A short exact decimal keeps JSON spellings, so 0.1 matches Decimal("0.1").
    assert score_fractions([Decimal("0.25"), 0.1]) == [Fraction("0.25"), Fraction("0.1")]
    # A decimal finer than binary64 still shares its spelling with the float.
    assert score_fractions([Decimal("0.1"), 0.1]) == [Fraction("0.1"), Fraction("0.1")]
    longer = Decimal("0.10000000000000000001")
    spelled = score_fractions([longer, 0.1])
    assert spelled[0] == Fraction(longer)
    assert spelled[1] == Fraction("0.1")
    assert spelled[0] != spelled[1]
    assert regression_label(Decimal("0.1"), 0.1) == 0
    assert regression_label(longer, 0.1) == 1


def test_regression_label_treats_from_float_as_tie() -> None:
    assert regression_label(Decimal.from_float(1 / 3), 1 / 3) == 0
    assert regression_label(1 / 3, Decimal.from_float(1 / 3)) == 0
    assert regression_label(2.0**-54, Decimal.from_float(2.0**-54)) == 0
    assert regression_label(Decimal.from_float(2.0**-54), 2.0**-54) == 0


def test_risk_one_from_float_tie_matches_float_fit() -> None:
    baseline, candidate = _odd_scores(1 / 3)
    float_model, _, _ = _fit(baseline, candidate)
    replaced = list(baseline)
    replaced[1] = Decimal.from_float(1 / 3)
    model, base, cand = _fit(replaced, candidate)
    assert [row.label for row in labeled_cases(compare_runs(base, cand, n_boot=1))] == [1, 0] * 10
    assert model.means[0] == float_model.means[0] == _BASELINE_MEAN
    assert model.scales[0] == float_model.scales[0] == 0.33333333333333337
    assert model.coefficients == float_model.coefficients
    assert model.coefficients[0] == 0.9734254850178636
    assert not any(model.coefficients[1:])
    assert model.intercept == float_model.intercept == -2.7755575615628914e-17
    targets = [
        CaseResult("a", "", {}, 1 / 3, True, 1),
        CaseResult("b", "", {}, Decimal.from_float(1 / 3), True, 1),
    ]
    expected = [0.2741982571616361, 0.2741982571616361]
    assert predict_proba(model, targets) == expected
    assert predict_proba(float_model, targets) == expected


def test_risk_all_odd_from_float_baselines_keep_both_classes() -> None:
    baseline, candidate = _odd_scores(Decimal.from_float(1 / 3))
    model, base, cand = _fit(baseline, candidate)
    float_baseline, _ = _odd_scores(1 / 3)
    float_model, _, _ = _fit(float_baseline, candidate)
    labels = [row.label for row in labeled_cases(compare_runs(base, cand, n_boot=1))]
    assert labels == [1, 0] * 10
    assert labels.count(0) == labels.count(1) == 10
    assert model.coefficients == float_model.coefficients
    assert model.coefficients[0] == 0.9734254850178636
    assert model.intercept == -2.7755575615628914e-17


@pytest.mark.parametrize(("baseline", "candidate"), _COMPARE_PAIRS)
def test_compare_from_float_pair_is_a_tie(
    baseline: float | Decimal, candidate: float | Decimal
) -> None:
    comparison = _pair(baseline, candidate)
    rendered = render_json(comparison)
    data = json.loads(rendered)
    assert comparison.mean_diff == 0.0
    assert comparison.per_case[0].diff == 0.0
    assert comparison.per_case[0].outcome == "tie"
    assert data["mean_diff"] == 0.0
    assert data["per_case"][0]["diff"] == 0.0
    assert '"mean_diff": 0.0' in rendered


@pytest.mark.parametrize(("baseline", "candidate"), _CLUSTER_PAIRS)
def test_cluster_from_float_drop_is_zero(
    baseline: float | Decimal, candidate: float | Decimal
) -> None:
    comparison = _pair(baseline, candidate)
    cluster = cluster_failures(comparison.per_case, k=1)[0]
    rendered = render_json(comparison, failure_clusters=[cluster])
    data = json.loads(rendered)
    assert comparison.mean_diff == 0.0
    assert cluster.mean_score_drop == -comparison.mean_diff == 0.0
    assert data["failure_clustering"]["clusters"][0]["mean_score_drop"] == 0.0
    assert '"mean_score_drop": 0.0' in rendered


@pytest.mark.parametrize("value", _MATRIX_VALUES)
def test_matrix_from_float_ties_for_first_name(value: float) -> None:
    runs = [_run("a", Decimal.from_float(value), "x"), _run("b", value, "x")]
    ranking = rank_runs(
        [(MatrixConfig(run.config_name, "mock", "{input}"), run, "mock") for run in runs],
        suite_name="s",
        n_boot=1,
    )
    assert ranking.best_name == "a"
    assert [(row.name, row.diff_vs_best) for row in ranking.rows] == [("a", 0.0), ("b", 0.0)]
    float_mean = _run("f", value, "x").mean_score
    assert ranking.rows[0].mean_score == ranking.rows[1].mean_score == float_mean


@pytest.mark.parametrize("value", _PARETO_VALUES)
def test_pareto_from_float_runs_share_the_frontier(tmp_path: Path, value: float) -> None:
    runs = [_run("a", Decimal.from_float(value), "x"), _run("b", value, "x")]
    paths = []
    for run in runs:
        path = tmp_path / f"{run.config_name}-{value}.json"
        path.write_text(render_run_json(run), encoding="utf-8")
        paths.append(path)
    report = pareto_from_files(paths)
    separate = [point_from_run(run, source="probe").exact_score for run in runs]
    assert separate[0] == separate[1]
    assert [(row.name, row.on_frontier, row.dominated_by) for row in report.rows] == [
        ("a", True, None),
        ("b", True, None),
    ]
    assert report.rows[0].exact_score == report.rows[1].exact_score == separate[0]


def test_irt_from_float_responses_are_uninformative() -> None:
    shared = 1 / 3
    pure = [_run("float", shared, "c"), _run("decimal", shared, "c")]
    mixed = [_run("float", shared, "c"), _run("decimal", Decimal.from_float(shared), "c")]
    for iterations in (1, 20):
        expected = fit_runs(pure, iterations=iterations)
        actual = fit_runs(mixed, iterations=iterations)
        shown = [(item.model, item.rank, item.theta) for item in actual.abilities]
        assert shown == [(item.model, item.rank, item.theta) for item in expected.abilities]
        assert shown == [("decimal", 1, 0.0), ("float", 1, 0.0)]
        assert _UNINFORMATIVE in actual.details
        assert _OBSERVED not in actual.details


@pytest.mark.parametrize(("baseline", "candidate"), _SELECT_PAIRS)
def test_select_from_float_pair_has_no_regression(
    baseline: float | Decimal, candidate: float | Decimal
) -> None:
    comparison = _pair(baseline, candidate)
    assert comparison.per_case[0].outcome == "tie"
    assert comparison.per_case[0].diff == 0.0
    suite = Suite("s", [Case("0", "p", None, [])])
    row = prioritize(suite, [comparison], budget=1).selected[0]
    assert row.n_regressed == 0
    assert row.mean_drop == 0.0


@pytest.mark.parametrize("value", _SD_VALUES)
def test_population_sd_of_from_float_pair_is_zero(value: float) -> None:
    exact = Decimal.from_float(value)
    assert _population_sd([value, exact]) == 0.0
    assert _population_sd([exact, value]) == 0.0
    case = _one_case("0", [(True, value), (False, exact)], 2)
    assert case.sd == 0.0
    assert case.mean == value
    assert case.minimum == case.maximum == value
