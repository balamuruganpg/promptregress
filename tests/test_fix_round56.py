"""Arithmetic regressions from review 56."""

import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.cluster import _cosine_distance, kmeans
from promptregress.drift import cosine_similarity
from promptregress.irt import load_run_report, run_from_dict
from promptregress.loading import load_suite
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.pareto import pareto_from_files
from promptregress.power import load_report_effect
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import (
    labeled_cases,
    load_comparison,
    predict_proba,
    risk_to_dict,
    train,
    write_risk_json,
)
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext, score_case
from promptregress.select import prioritize
from promptregress.stats import cohens_dz, compare_runs


@pytest.mark.parametrize("multiplier", [1, 3])
def test_tfidf_cosine_passes_at_exact_half(multiplier: int) -> None:
    case = Case("x", "p", None, [AssertionSpec("tfidf_cosine", "a b c c c c")])
    result = score_case(case, " ".join(["a b b b b c"] * multiplier))
    assert result[:3] == ({"tfidf_cosine": 0.5}, 0.5, True)
    assert result._exact_score == Fraction(1, 2)


@pytest.mark.parametrize("token", ["1:00.00000000000000001", "60.00000000000000001"])
@pytest.mark.parametrize("suite_weights", [False, True])
def test_yaml_sexagesimal_weights_preserve_source_digits(
    tmp_path: Path, token: str, suite_weights: bool
) -> None:
    path = tmp_path / "suite.yaml"
    suite = {
        "name": "s",
        "cases": [{"id": "x", "input": "p", "assertions": []}],
    }
    assertions = [{"kind": "levenshtein", "value": "b"}, {"kind": "tfidf_cosine", "value": "a"}]
    suite["cases"][0]["assertions"] = assertions
    if suite_weights:
        suite["scoring"] = {"weights": {"levenshtein": "TOKEN", "tfidf_cosine": 60}}
    else:
        assertions[0]["weight"], assertions[1]["weight"] = "TOKEN", 60
    path.write_text(json.dumps(suite).replace('"TOKEN"', token), encoding="utf-8")
    row = run_suite(load_suite(path), MockProvider(default="a"), "r").results[0]
    assert row._exact_score == Fraction(6000000000000000000, 12000000000000000001)
    assert (row.score, row.passed) == (math.nextafter(0.5, 0), False)


_HIGH = "0.7600000000000000832667268468867405317723751068115234375"
_MIDPOINT = Fraction(1, 4) + Fraction(1, 2**55)


def test_repeating_sample_scores_keep_exact_sd_midpoint(tmp_path: Path) -> None:
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("llm_judge", params={"rubric": "grade"}),
            AssertionSpec("levenshtein", "z", weight=2),
        ],
    )
    run = run_suite(
        Suite("s", [case]),
        MockProvider(rules=[("p", ["a", "b"])], vary=True),
        "r",
        samples=2,
        context=ScoringContext(
            judge=MockProvider(
                rules=[
                    ("Output: a", "0.01"),
                    ("Output: b", _HIGH),
                ]
            )
        ),
    )
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        row = data["results"][0]
        x, y = map(Fraction, row["sample_scores"])
        assert y - x == _MIDPOINT
        assert float(row["score_sd"]) == float((y - x) / 2) == 0.125
        assert float(data["stability"]["mean_within_case_sd"]) == 0.125


def test_repeating_judge_scores_keep_exact_disagreement_midpoint(tmp_path: Path) -> None:
    judges = [
        {
            "provider": "mock",
            "model": name,
            "mock_default": "0",
            "mock_rules": [["Output: a", value]],
        }
        for name, value in [("A", "0.01"), ("B", _HIGH)]
    ]
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec(
                "llm_judge",
                params={
                    "rubric": "grade",
                    "judges": judges,
                },
            )
        ],
    )
    run = run_suite(
        Suite("s", [case]), MockProvider(rules=[("p", ["a", "b", "c"])], vary=True), "r", samples=3
    )
    comparison = compare_runs(run, run, n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    for result in (comparison, load_comparison(path)):
        data = json.loads(render_json(result), parse_float=Decimal)
        x, y = (Fraction(value) for _, value in data["candidate"]["results"][0]["judge_scores"])
        assert y - x == _MIDPOINT
        assert float(y - x) == 0.25
        assert [float(row["mean_pairwise_abs"]) for row in data["judge_agreement"]] == [0.25, 0.25]


def _write_score(path: Path, token: str) -> None:
    path.write_text(
        f'{{"config_name":"{path.stem}","results":['
        f'{{"case_id":"x","score":{token},"passed":false,"latency_ms":1}}]}}',
        encoding="utf-8",
    )


@pytest.mark.parametrize("offset", [0, 1])
def test_scientific_integer_score_has_same_exact_units(tmp_path: Path, offset: int) -> None:
    a, b = [tmp_path / f"{name}.json" for name in "ab"]
    n = 1000000000000000100
    _write_score(a, str(n + offset))
    _write_score(b, "1.0000000000000001e18")
    base, cand = [load_run_report(path) for path in (a, b)]
    assert Fraction(base.results[0].score) == n + offset
    assert Fraction(cand.results[0].score) == n
    assert compare_runs(base, cand, n_boot=1).mean_diff == -offset
    rows = pareto_from_files([a, b]).rows
    expected = [("a", True, None), ("b", offset == 0, "a" if offset else None)]
    assert [(row.name, row.on_frontier, row.dominated_by) for row in rows] == expected


@pytest.mark.parametrize(
    "low,high", [("0.25", "0.25000000000000001"), ("0.1", "0.100000000000000001")]
)
def test_fractional_report_scores_keep_strict_order_and_drop(
    tmp_path: Path, low: str, high: str
) -> None:
    a, b = [tmp_path / f"{name}.json" for name in "ab"]
    _write_score(a, low)
    _write_score(b, high)
    run = load_run_report(b)
    for result in (run, run_from_dict(run_to_dict(run))):
        row = json.loads(render_run_json(result), parse_float=Decimal)["results"][0]
        assert row["score"] == Decimal(high)
    assert [
        (row.name, row.on_frontier, row.dominated_by) for row in pareto_from_files([a, b]).rows
    ] == [
        ("b", True, None),
        ("a", False, "b"),
    ]
    path = tmp_path / "comparison.json"
    path.write_text('{"baseline":' + b.read_text() + ',"candidate":' + a.read_text() + "}")
    comparison = load_comparison(path)
    suite = Suite("s", [Case("x", "p", None, [])])
    entry = prioritize(suite, [comparison], budget=1).selected[0]
    assert labeled_cases(comparison)[0].label == entry.n_regressed == 1
    assert entry.mean_drop == float(Fraction(high) - Fraction(low))


def test_shorthand_power_moments_use_exact_decimal_units(tmp_path: Path) -> None:
    path = tmp_path / "short.json"
    path.write_text('{"per_case":[{"diff":0.1},{"diff":0.10000000000000001}]}')
    diffs, effect = load_report_effect(path)
    assert diffs == [Decimal("0.1"), Decimal("0.10000000000000001")]
    assert effect == cohens_dz(diffs) == 1.4142135623730952e16


def test_risk_standardization_keeps_adjacent_integer_features(tmp_path: Path) -> None:
    n = 2**53
    base = RunResult("s", "b", [CaseResult(str(i), "", {}, n + i % 2, True, 1) for i in range(20)])
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, n, True, 1) for i in range(20)])
    comparison = compare_runs(base, cand, n_boot=1)
    rows = labeled_cases(comparison)
    assert [(row.features[0], row.label) for row in rows[:4]] == [(n, 0), (n + 1, 1)] * 2
    model = train([comparison], iterations=1)
    assert model.means[0] == Fraction(2 * n + 1, 2)
    assert (model.scales[0], model.coefficients[0], model.holdout_auc) == (0.5, 0.25, 1.0)
    p0, p1 = predict_proba(model, base.results[:2])
    assert p0 < 0.5 < p1
    path = tmp_path / "risk.json"
    write_risk_json(risk_to_dict(model), path)
    assert json.loads(path.read_text(), parse_float=Decimal)["means"][0] == Fraction(2 * n + 1, 2)


def test_risk_standardization_uses_shared_decimal_feature_units() -> None:
    low, high = 0.1, Decimal("0.100000000000000001")
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, (low, high)[i % 2], True, 1) for i in range(20)]
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, low, True, 1) for i in range(20)])
    model = train([compare_runs(base, cand, n_boot=1)], iterations=1)
    assert model.means[0] == (Fraction("0.1") + Fraction(high)) / 2
    assert model.scales[0] == 5e-19
    assert model.coefficients[0] == pytest.approx(0.25, rel=2**-52)
    assert model.holdout_auc == 1.0
    p0, p1 = predict_proba(model, base.results[:2])
    assert p0 < 0.5 < p1


@pytest.mark.parametrize("scale", [1.0, 2.0**-500, 2.0**500])
def test_spherical_clusters_keep_close_directions_separate(scale: float) -> None:
    a = [scale, scale]
    b = [scale, scale * (1 + 2**-25)]
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, b) == math.nextafter(1.0, 0)
    assert _cosine_distance(a, a) == _cosine_distance(b, b) == 0.0
    assert _cosine_distance(a, b) == _cosine_distance(b, a) > 0.0
    labels = kmeans([a, a, b, b], 2)
    assert labels in ([1, 1, 0, 0], [0, 0, 1, 1])
