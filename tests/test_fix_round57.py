"""Arithmetic regressions from review 57."""

import json
import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.cluster import _cosine_distance
from promptregress.drift import cosine_similarity, measure_drift
from promptregress.irt import fit_runs, load_run_report, response_matrix, run_from_dict
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.power import load_report_effect
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import load_comparison, predict_proba, train
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext, score_case
from promptregress.stats import cohens_dz, compare_runs

_HIGH = "0.800000000000000166533453693773481063544750213623046875"
_MIDPOINT = Fraction(1, 4) + Fraction(1, 2**55)


def _run(name: str, score: float | Decimal) -> RunResult:
    return RunResult("s", name, [CaseResult("x", name, {}, score, True, 1)])


def test_weighted_rational_cosine_passes_at_exact_half() -> None:
    output = "a b b b b"
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("tfidf_cosine", "a a a a b", weight=17),
            AssertionSpec("levenshtein", output),
        ],
    )
    row = run_suite(Suite("s", [case]), MockProvider(default=output), "r").results[0]
    assert row.scores["tfidf_cosine"] == float(Fraction(8, 17))
    assert row._exact_score == Fraction(1, 2)
    assert (row.score, row.passed) == (0.5, True)


@pytest.mark.parametrize("multiplier", [1, 3, 7])
def test_tfidf_repeated_document_keeps_direction(multiplier: int) -> None:
    case = Case("x", "p", None, [AssertionSpec("tfidf_cosine", "a b")])
    result = score_case(case, " ".join(["a c"] * multiplier))
    assert result[1] == 0.33609692727625745
    assert result._exact_score == score_case(case, "a c")._exact_score


def test_repeating_sample_scores_preserve_mean_midpoint(tmp_path: Path) -> None:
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
                    ("Output: a", "0.7"),
                    ("Output: b", _HIGH),
                ]
            )
        ),
    )
    assert run.results[0]._exact_score == _MIDPOINT
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        row = json.loads(render_run_json(result), parse_float=Decimal)["results"][0]
        published_mean = sum(map(Fraction, row["sample_scores"])) / 2
        assert float(published_mean) == float(row["score"]) == 0.25


def test_repeating_judge_means_preserve_cross_case_midpoint(tmp_path: Path) -> None:
    judges = [
        {
            "provider": "mock",
            "model": "A",
            "mock_default": "0",
            "mock_rules": [
                ["Output: a", "0.7"],
                ["Output: b", _HIGH],
            ],
        },
        {"provider": "mock", "model": "B", "mock_default": "0"},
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
                        params={
                            "rubric": "grade",
                            "judges": judges,
                        },
                    )
                ],
            )
            for x in ("x", "y")
        ],
    )
    run = run_suite(
        suite,
        MockProvider(
            rules=[
                ("x", ["a", "c", "d"]),
                ("y", ["b", "c", "d"]),
            ],
            vary=True,
        ),
        "r",
        samples=3,
    )
    comparison = compare_runs(run, run, n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    rebuilt = run_from_dict(run_to_dict(run))
    for result in (comparison, compare_runs(rebuilt, rebuilt, n_boot=1), load_comparison(path)):
        data = json.loads(render_json(result), parse_float=Decimal)
        published = [Fraction(row["judge_scores"][0][1]) for row in data["baseline"]["results"]]
        assert float(sum(published) / 2) == 0.25
        for agreement in result.judge_agreement:
            assert agreement.per_judge_mean == (0.25, 0.0)
            assert agreement.mean_pairwise_abs == 0.25


@pytest.mark.parametrize("decimal_candidate", [True, False])
def test_large_float_score_keeps_source_units(tmp_path: Path, decimal_candidate: bool) -> None:
    low = float("1.0000000000000001e18")
    high = Decimal("1000000000000000100.1") if decimal_candidate else math.nextafter(low, math.inf)
    base, cand = _run("b", low), _run("c", high)
    comparison = compare_runs(base, cand, n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    data = json.loads(path.read_text(), parse_float=Decimal)
    assert data["baseline"]["results"][0]["score"] == Decimal(str(low))
    rebuilt = compare_runs(*(run_from_dict(run_to_dict(r)) for r in (base, cand)), n_boot=1)
    for result in (comparison, rebuilt, load_comparison(path)):
        assert type(result.baseline.results[0].score) is float
        assert result.mean_diff == (0.1 if decimal_candidate else 128.0)
        assert result.per_case[0].outcome == "win"


@pytest.mark.parametrize(
    "scores,expected",
    [
        ((Decimal("0.1"), Decimal("0.3")), 0.2),
        ((0.1, 0.3), 0.19999999999999998),
        ((Decimal("0.1"), 0.3), 0.2),
    ],
)
def test_decimal_score_units_survive_comparison_reports(tmp_path: Path, scores, expected) -> None:
    base, cand = _run("b", scores[0]), _run("c", scores[1])
    comparison = compare_runs(base, cand, n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    rebuilt = compare_runs(*(run_from_dict(run_to_dict(r)) for r in (base, cand)), n_boot=1)
    for result in (comparison, rebuilt, load_comparison(path)):
        assert result.mean_diff == expected
        assert type(result.baseline.results[0].score) is type(scores[0])
        assert type(result.candidate.results[0].score) is type(scores[1])


def test_risk_preserves_center_between_adjacent_float_features() -> None:
    lo, hi = 0.5, math.nextafter(0.5, 1.0)
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, (lo, hi)[i % 2], True, 1) for i in range(20)]
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, lo, True, 1) for i in range(20)])
    model = train([compare_runs(base, cand, n_boot=1)], iterations=1)
    assert model.means[0] == Fraction(9007199254740993, 18014398509481984)
    assert (model.scales[0], model.coefficients[0]) == (5.551115123125783e-17, 0.25)
    assert predict_proba(model, base.results[:2]) == [0.43782349911420193, 0.5621765008857981]


def test_shorthand_power_preserves_shortest_decimal_score_units(tmp_path: Path) -> None:
    path = tmp_path / "short.json"
    path.write_text('{"per_case":[{"diff":0.1},{"diff":0.10000000000000002}]}', encoding="utf-8")
    diffs, effect = load_report_effect(path)
    assert diffs == [Decimal("0.1"), Decimal("0.10000000000000002")]
    assert effect == cohens_dz(diffs) == 7071067811865476.0


def test_shorthand_power_preserves_coarse_integral_float_units(tmp_path: Path) -> None:
    path = tmp_path / "short.json"
    path.write_text('{"per_case":[{"diff":1e308},{"diff":8e307}]}', encoding="utf-8")
    diffs, effect = load_report_effect(path)
    assert diffs == [1e308, 8e307]
    assert effect == cohens_dz(diffs) == 6.363961030678927


def test_irt_ranks_loaded_fractional_scores(tmp_path: Path) -> None:
    runs = []
    for name, token in (("a", "0.25"), ("b", "0.25000000000000001")):
        path = tmp_path / f"{name}.json"
        path.write_text(
            '{"config_name":"' + name + '","results":['
            '{"case_id":"x","score":' + token + ',"passed":false}]}',
            encoding="utf-8",
        )
        runs.append(load_run_report(path))
    assert response_matrix(runs)[2] == [[0.25], [Decimal("0.25000000000000001")]]
    fit = fit_runs(runs, iterations=1)
    assert [(a.model, a.rank, a.theta) for a in fit.abilities] == [
        ("b", 1, 5e-18),
        ("a", 2, -5e-18),
    ]
    assert "observed row means" in fit.details[-1]


def test_drift_preserves_distance_below_cosine_float_resolution() -> None:
    class Embedder:
        def embed(self, texts):
            return [[1.0, 1.0], [1.0, 1.0 + 2**-26]]

    embedder = Embedder()
    summary = measure_drift(
        compare_runs(_run("a", 1.0), _run("b", 1.0), n_boot=1), embedder, embedder_name="fixed"
    )
    with localcontext(Context(prec=90)):
        dot = Decimal(2) + Decimal(2) ** -26
        norms = Decimal(2) * (1 + (1 + Decimal(2) ** -26) ** 2)
        expected = float(1 - dot / norms.sqrt())
    left, right = embedder.embed(["a", "b"])
    assert cosine_similarity(left, right) == 1.0
    assert expected == _cosine_distance(left, right) == 2.775557520203861e-17
    assert summary.per_case[0].drift == summary.mean_drift == summary.max_drift == expected
