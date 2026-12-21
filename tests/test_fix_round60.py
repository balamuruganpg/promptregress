"""Arithmetic regressions from review 60."""

import json
import math
import random
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress._numeric import RadicalSum, population_sd, terminating_decimal
from promptregress.cluster import (
    _assign,
    _init_centroids,
    _precise_cosine_distance,
    _unit_direction,
    kmeans,
)
from promptregress.irt import load_run_report, run_from_dict
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import load_comparison, predict_proba, risk_to_dict, train, write_risk_json
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext, _refine_sample_scores
from promptregress.stats import compare_runs


def test_irrational_samples_refine_at_sd_midpoint(tmp_path: Path) -> None:
    token = "0.448683298050513744088516832071988538934283137256549423057252"
    midpoint = Fraction(1, 8) + Fraction(1, 2**56)
    assert (Fraction(token) + 4 * Fraction(1, 8)) ** 2 < Fraction(9, 10)
    assert Fraction(9, 10) < (Fraction(token) + 4 * midpoint) ** 2
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("tfidf_cosine", "a b"),
            AssertionSpec("llm_judge", params={"rubric": "grade"}),
        ],
    )
    run = run_suite(
        Suite("s", [case]),
        MockProvider(rules=[("p", ["a a b", "z"])], vary=True),
        "r",
        samples=2,
        context=ScoringContext(
            judge=MockProvider(
                rules=[
                    ("Output: a a b", "0"),
                    ("Output: z", token),
                ]
            )
        ),
    )
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        row = result.results[0]
        data = json.loads(render_run_json(result), parse_float=Decimal)
        samples = list(map(Fraction, data["results"][0]["sample_scores"]))
        assert list(map(float, samples)) == row.sample_scores
        assert float(sum(samples) / 2) == row.score
        assert (
            row.score_sd
            == float(data["stability"]["mean_within_case_sd"])
            == float(abs(samples[0] - samples[1]) / 2)
            == 0.125
        )


def test_radical_sample_sd_can_land_exactly_on_a_midpoint() -> None:
    # These differently expressed radicals have the same value. Their
    # cancellation gives a rational SD exactly at a binary64 midpoint.
    for offset in (1, 3):
        sd = Fraction(1, 8) + Fraction(offset, 2**56)
        samples = [
            RadicalSum(Fraction(), ((Fraction(2), Fraction(1, 8)),)),
            RadicalSum(2 * sd, ((Fraction(8), Fraction(1, 16)),)),
        ]
        assert population_sd(_refine_sample_scores(samples)) == float(sd)


def test_panel_column_midpoints_preserve_disagreement(tmp_path: Path) -> None:
    mid = Fraction(1, 4) + Fraction(3, 2**55)
    shift = Fraction(1, 2**54)
    tokens = [Fraction("0.7"), Fraction("0.7"), 9 * mid - Fraction("1.4")]
    judges = [
        {
            "provider": "mock",
            "model": "A",
            "mock_default": "0",
            "mock_rules": [
                ["Output: " + o, str(terminating_decimal(t))]
                for o, t in zip("abc", tokens, strict=True)
            ],
        },
        {"provider": "mock", "model": "B", "mock_default": str(terminating_decimal(shift))},
    ]
    suite = Suite(
        "s",
        [
            Case(
                x,
                x,
                None,
                [
                    AssertionSpec(
                        "llm_judge",
                        params={"rubric": "grade", "judges": judges},
                    )
                ],
            )
            for x in "xyz"
        ],
    )
    run = run_suite(
        suite,
        MockProvider(
            rules=[(x, [o, "d", "e"]) for x, o in zip("xyz", "abc", strict=True)],
            vary=True,
        ),
        "r",
        samples=3,
    )
    live = compare_runs(run, run, n_boot=1)
    assert sum(tokens) / 9 == mid
    assert float(mid - shift) == 0.25
    path = tmp_path / "comparison.json"
    path.write_text(render_json(live), encoding="utf-8")
    rebuilt = run_from_dict(run_to_dict(run))
    expected_means = (0.2500000000000001, float(shift))
    for comp in (live, load_comparison(path), compare_runs(rebuilt, rebuilt, n_boot=1)):
        assert [a.per_judge_mean for a in comp.judge_agreement] == [expected_means] * 2
        assert [a.mean_pairwise_abs for a in comp.judge_agreement] == [0.25] * 2
        data = json.loads(render_json(comp), parse_float=Decimal)
        for side in ("baseline", "candidate"):
            panels = [
                tuple(Fraction(v) for _, v in row["judge_scores"]) for row in data[side]["results"]
            ]
            assert tuple(float(sum(col) / 3) for col in zip(*panels, strict=True)) == expected_means
            assert float(sum(abs(a - b) for a, b in panels) / 3) == 0.25
            for panel, token, row in zip(panels, tokens, run.results, strict=True):
                assert tuple(map(float, panel)) == tuple(v for _, v in row.judge_scores)
                assert float(sum(panel) / 2) == float((token / 3 + shift) / 2)


@pytest.mark.parametrize(
    "center,lo,hi,expected_scale",
    [
        (0.1, math.nextafter(0.1, 0), math.nextafter(0.1, 1), math.ulp(0.1)),
        (
            Decimal("0.1"),
            Decimal("0.09999999999999999999"),
            Decimal("0.10000000000000000001"),
            1e-20,
        ),
    ],
)
def test_risk_report_preserves_center_at_narrow_scale(
    tmp_path: Path,
    center: float | Decimal,
    lo: float | Decimal,
    hi: float | Decimal,
    expected_scale: float,
) -> None:
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, (lo, hi)[i % 2], True, 1) for i in range(20)]
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, lo, True, 1) for i in range(20)])
    model = train([compare_runs(base, cand, n_boot=1)], iterations=1)
    assert model.means[0] == center
    assert model.scales[0] == expected_scale
    assert model.coefficients[0] == 0.25 and not any(model.coefficients[1:])
    path = tmp_path / "risk.json"
    write_risk_json(risk_to_dict(model), path)
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    saved_center, scale = Fraction(data["means"][0]), Fraction(data["scales"][0])
    assert saved_center == Fraction(center)
    assert scale == Fraction(expected_scale)
    shown = []
    for v in (lo, hi):
        standardized = float((Fraction(v) - saved_center) / scale)
        logit = float(data["intercept"]) + float(data["coefficients"][0]) * standardized
        shown.append(1 / (1 + math.exp(-logit)))
    assert (
        shown == predict_proba(model, base.results[:2]) == [0.43782349911420193, 0.5621765008857981]
    )


def test_matrix_ranks_in_shared_score_units(tmp_path: Path) -> None:
    a = RunResult("s", "a", [CaseResult("x", "", {}, float("1.0000000000000001e18"), True, 1)])
    b = RunResult("s", "b", [CaseResult("x", "", {}, Decimal("1000000000000000110"), True, 1)])
    files = [tmp_path / f"{r.config_name}.json" for r in (a, b)]
    for path, r in zip(files, (a, b), strict=True):
        path.write_text(render_run_json(r), encoding="utf-8")
    for runs in (
        (a, b),
        tuple(map(load_run_report, files)),
        tuple(run_from_dict(run_to_dict(r)) for r in (a, b)),
    ):
        result = rank_runs(
            [(MatrixConfig(r.config_name, "mock", "{input}"), r, "mock") for r in runs],
            suite_name="s",
            n_boot=1,
        )
        assert result.best_name == "b"
        assert [(r.name, r.diff_vs_best, r.ci_low, r.ci_high) for r in result.rows] == [
            ("b", 0.0, 0.0, 0.0),
            ("a", -10.0, -10.0, -10.0),
        ]


def test_spherical_clustering_orders_nearly_orthogonal_distances() -> None:
    e = 2.0**-150
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-2 * e, -e, 1.0]]
    points = list(map(_unit_direction, vectors))
    centroids = _init_centroids(points, 2, random.Random(2))
    assert centroids == points[:2]
    dots = [sum((a * b for a, b in zip(points[2], c, strict=True)), Fraction()) for c in centroids]
    assert dots[0] < dots[1]
    assert _precise_cosine_distance(points[2], centroids[1]) < _precise_cosine_distance(
        points[2], centroids[0]
    )
    assert _assign(points, centroids) == kmeans(vectors, 2, seed=2) == [0, 1, 1]
