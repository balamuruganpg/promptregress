"""Arithmetic regressions from review 61."""

import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import pvariance

from promptregress._numeric import population_sd, terminating_decimal
from promptregress.calibration import mean_pairwise_absolute
from promptregress.cluster import _unit_direction, _update_centroids, kmeans
from promptregress.drift import cosine_similarity
from promptregress.irt import load_run_report, run_from_dict
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.providers import MockProvider
from promptregress.report import render_run_json, run_to_dict
from promptregress.risk import predict_proba, rank_cases, render_risk_json, risk_to_dict, train
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext
from promptregress.stats import compare_runs


def test_sample_sd_preserves_component_at_extremum_midpoint(tmp_path: Path) -> None:
    midpoint = Fraction(1, 64) + Fraction(5, 2**59)
    base = Fraction(5, 32) + Fraction(3, 2**56) - 2 * midpoint
    values = [base + midpoint * i for i in [Fraction(1, 3), 2, 2, -1, 1, -1, 0, 0, 0, 0]]
    assert pvariance(values) == midpoint**2
    assert values[0] == sum(values) / len(values)
    outputs = list("abcdefghij")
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
        MockProvider(rules=[("p", outputs)], vary=True),
        "r",
        samples=10,
        context=ScoringContext(
            judge=MockProvider(
                rules=[
                    ("Output: " + o, str(terminating_decimal(3 * v)))
                    for o, v in zip(outputs, values, strict=True)
                ]
            )
        ),
    )
    assert run.results[0]._exact_sample_scores == tuple(values)
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        row = data["results"][0]
        shown = list(map(Fraction, row["sample_scores"]))
        assert (
            list(map(float, shown)) == result.results[0].sample_scores == list(map(float, values))
        )
        assert float(sum(shown) / 10) == result.results[0].score == float(row["score"])
        assert (
            population_sd(shown)
            == float(row["score_sd"])
            == float(data["stability"]["mean_within_case_sd"])
            == float(midpoint)
            == 0.015625000000000007
        )


def test_panel_rounding_preserves_case_and_judge_means(tmp_path: Path) -> None:
    unit = Fraction(1, 2**55)
    case_means = [Fraction(1, 4) + i * unit for i in (3, 3, 1)]
    judge_means = [Fraction(1, 4) + i * unit for i in (1, 1, 5)]
    tokens = [[3 * r + 3 * c - sum(case_means) for c in judge_means] for r in case_means]
    judges = [
        {
            "provider": "mock",
            "model": str(j),
            "mock_default": "0",
            "mock_rules": [
                ["Output: " + o, str(terminating_decimal(tokens[i][j]))]
                for i, o in enumerate("abc")
            ],
        }
        for j in range(3)
    ]
    suite = Suite(
        "s",
        [
            Case(
                x,
                x,
                None,
                [AssertionSpec("llm_judge", params={"rubric": "grade", "judges": judges})],
            )
            for x in "xyz"
        ],
    )
    run = run_suite(
        suite,
        MockProvider(
            rules=[(x, [o, "d", "e"]) for x, o in zip("xyz", "abc", strict=True)], vary=True
        ),
        "r",
        samples=3,
    )
    expected_cases = [0.2500000000000001, 0.2500000000000001, 0.25]
    expected_judges = tuple(map(float, judge_means))
    assert [row.score for row in run.results] == list(map(float, case_means)) == expected_cases
    agreement = compare_runs(run, run, n_boot=1).judge_agreement[0]
    assert agreement.per_judge_mean == expected_judges
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        panels = [[Fraction(v) for _, v in row["judge_scores"]] for row in data["results"]]
        assert tuple(float(sum(col) / 3) for col in zip(*panels, strict=True)) == expected_judges
        assert [tuple(map(float, panel)) for panel in panels] == [
            tuple(v for _, v in row.judge_scores) for row in result.results
        ]
        assert [float(row["score"]) for row in data["results"]] == expected_cases
        assert [float(sum(panel) / 3) for panel in panels] == expected_cases
        assert mean_pairwise_absolute(panels) == agreement.mean_pairwise_abs
        assert compare_runs(result, result, n_boot=1).judge_agreement[0] == agreement


def test_spherical_positive_rescaling_preserves_opposite_centroids() -> None:
    points = [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]
    scaled = [[3.0, 3.0], *points[1:]]
    assert cosine_similarity(points[0], scaled[0]) == 1.0
    assert kmeans(points, 2, seed=0) == kmeans(scaled, 2, seed=0) == [0, 0, 1, 0]
    for vectors in (points, scaled):
        centroids, counts = _update_centroids(list(map(_unit_direction, vectors[:2])), [0, 0], 1, 2)
        assert counts == [2]
        assert centroids == [[0, 0]]


def test_risk_equal_float_and_decimal_scores_have_equal_probabilities() -> None:
    base = RunResult(
        "s",
        "b",
        [CaseResult(str(i), "", {}, (0.25, 1.0)[i % 2], True, 1) for i in range(20)],
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, 0.25, True, 1) for i in range(20)])
    model = train([compare_runs(base, cand, n_boot=1)], iterations=5)
    assert (model.means[0], model.scales[0]) == (0.625, 0.375)
    assert not any(model.coefficients[1:])
    value = 2.0**-54
    decimal_value = Decimal.from_float(value)
    assert value == decimal_value
    targets = [
        CaseResult("a", "", {}, value, True, 1),
        CaseResult("b", "", {}, decimal_value, True, 1),
    ]
    data = json.loads(render_risk_json(risk_to_dict(model)), parse_float=Decimal)
    z = float((Fraction(value) - Fraction(data["means"][0])) / Fraction(data["scales"][0]))
    logit = float(data["intercept"]) + float(data["coefficients"][0]) * z
    probability = 1 / (1 + math.exp(-logit))
    assert z == -1.6666666666666665
    assert probability == 0.16487747774737033
    assert predict_proba(model, targets) == [probability, probability]
    ranked = rank_cases(model, targets)
    assert [r.case_id for r in ranked] == ["a", "b"]
    assert [r.probability for r in ranked] == [probability, probability]
    assert [r.contributions[0].standardized_value for r in ranked] == [z, z]
