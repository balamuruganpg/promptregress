"""Arithmetic regressions from review 59."""

import json
import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import pvariance

from promptregress._numeric import terminating_decimal
from promptregress.cluster import kmeans
from promptregress.irt import load_run_report, run_from_dict
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import (
    load_comparison,
    predict_proba,
    risk_to_dict,
    train,
    write_risk_json,
)
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext
from promptregress.select import prioritize
from promptregress.stats import compare_runs


def test_irrational_samples_refine_at_aggregate_pass_floor(tmp_path: Path) -> None:
    token = "0.551316701949486200400331936670184439884"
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
                    ("Output: a a b", "0.5"),
                    ("Output: z", token),
                ]
            )
        ),
    )
    assert Fraction(9, 10) < (Fraction("1.5") - Fraction(token)) ** 2
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        row = result.results[0]
        assert (row.score, row.passed) == (0.49999999999999994, False)
        data = json.loads(render_run_json(result), parse_float=Decimal)
        values = list(map(Fraction, data["results"][0]["sample_scores"]))
        assert sum(values) / 2 < Fraction(1, 2)


def test_single_repeating_sample_at_mean_preserves_sd(tmp_path: Path) -> None:
    midpoint = Fraction(1, 64) + Fraction(5, 2**59)
    values = [Fraction(1, 8) + midpoint * i for i in [Fraction(1, 3), 2, 2, -1, 1, -1, 0, 0, 0, 0]]
    assert pvariance(values) == midpoint**2
    assert values[0] == sum(values[1:]) / 9
    outputs = list("abcdefghij")
    tokens = [str(terminating_decimal(3 * v)) for v in values]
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
                    ("Output: " + output, token)
                    for output, token in zip(outputs, tokens, strict=True)
                ]
            )
        ),
    )
    assert run.results[0]._exact_sample_scores == tuple(values)
    assert run.results[0].score_sd == float(midpoint) == 0.015625000000000007
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        row = data["results"][0]
        shown = list(map(Fraction, row["sample_scores"]))
        assert list(map(float, shown)) == list(map(float, values))
        assert float(sum(shown) / len(shown)) == float(row["score"])
        variance = pvariance(shown)
        with localcontext(Context(prec=1000)):
            sd = float((Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt())
        assert (
            sd
            == float(row["score_sd"])
            == float(data["stability"]["mean_within_case_sd"])
            == 0.015625000000000007
        )


def test_alternating_higher_judges_preserve_disagreement(tmp_path: Path) -> None:
    midpoint = Fraction(1, 4) + Fraction(1, 2**55)
    tokens = [Fraction("0.8"), Fraction("0.8"), 9 * midpoint - Fraction("1.6")]
    judges = [
        {
            "provider": "mock",
            "model": "A",
            "mock_default": "0",
            "mock_rules": [
                ["Output: " + o, str(terminating_decimal(t))]
                for o, t in zip("ab", tokens[:2], strict=True)
            ],
        },
        {
            "provider": "mock",
            "model": "B",
            "mock_default": "0",
            "mock_rules": [["Output: c", str(terminating_decimal(tokens[2]))]],
        },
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
    live = compare_runs(run, run, n_boot=1)
    assert sum(tokens) / 9 == midpoint
    path = tmp_path / "comparison.json"
    path.write_text(render_json(live), encoding="utf-8")
    rebuilt = run_from_dict(run_to_dict(run))
    for comparison in (live, load_comparison(path), compare_runs(rebuilt, rebuilt, n_boot=1)):
        data = json.loads(render_json(comparison), parse_float=Decimal)
        for side in ("baseline", "candidate"):
            values = [
                tuple(Fraction(v) for _, v in row["judge_scores"]) for row in data[side]["results"]
            ]
            assert float(sum(abs(a - b) for a, b in values) / 3) == 0.25
            assert tuple(float(sum(col) / 3) for col in zip(*values, strict=True)) == (
                float(sum(tokens[:2]) / 9),
                float(tokens[2] / 9),
            )
        assert [a.mean_pairwise_abs for a in comparison.judge_agreement] == [0.25, 0.25]


def test_risk_report_preserves_representable_subnormal_parameters(tmp_path: Path) -> None:
    u = math.ulp(0.0)
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, (0.0, 2 * u)[i % 2], True, 1) for i in range(20)]
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, 0.0, True, 1) for i in range(20)])
    model = train([compare_runs(base, cand, n_boot=1)], iterations=1)
    assert model.means[0] == model.scales[0] == u
    path = tmp_path / "risk.json"
    write_risk_json(risk_to_dict(model), path)
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    center, scale = Fraction(data["means"][0]), Fraction(data["scales"][0])
    assert center == scale == Fraction(u)
    shown = []
    for v in (0.0, 2 * u):
        standardized = float((Fraction(v) - center) / scale)
        logit = float(data["intercept"]) + float(data["coefficients"][0]) * standardized
        shown.append(1 / (1 + math.exp(-logit)))
    assert (
        shown == predict_proba(model, base.results[:2]) == [0.43782349911420193, 0.5621765008857981]
    )


def test_select_variance_uses_candidate_units_only(tmp_path: Path) -> None:
    lo, hi = 0.5, math.nextafter(0.5, 1.0)
    suite = Suite("s", [Case("x", "p", None, [])])

    def make(name: str, score: float | Decimal) -> RunResult:
        return RunResult("s", name, [CaseResult("x", "", {}, score, True, 1)])

    expected = (Fraction(hi) - Fraction(lo)) ** 2 / 4
    assert float(expected) == 3.0814879110195774e-33
    for baseline in (0.0, Decimal("0")):
        history = [compare_runs(make("b", baseline), make("c", c), n_boot=1) for c in (lo, hi)]
        paths = [tmp_path / f"c{i}.json" for i in range(2)]
        for path, comparison in zip(paths, history, strict=True):
            path.write_text(render_json(comparison), encoding="utf-8")
        for group in (history, [load_comparison(p) for p in paths]):
            row = prioritize(suite, group, budget=1).selected[0]
            assert row.candidate_variance == float(expected)
            assert row.priority == float(4 * expected / 3) == 4.108650548026103e-33
            assert row.n_regressed == row.n_flips == 0


def test_spherical_clustering_distinguishes_underflowing_distances() -> None:
    a, b = [1.0, 0.0], [1.0, 2.0**-537]
    assert a != b
    for seed in (0, 1, 13, 42):
        labels = kmeans([a, a, b, b], 2, seed=seed)
        assert labels in ([0, 0, 1, 1], [1, 1, 0, 0])
