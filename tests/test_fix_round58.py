"""Arithmetic regressions from review 58."""

import json
import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from promptregress._numeric import terminating_decimal
from promptregress.audit import audit_runs
from promptregress.cluster import _cosine_distance, kmeans
from promptregress.irt import load_run_report, run_from_dict
from promptregress.models import AssertionSpec, Case, CaseResult, Comparison, RunResult, Suite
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
from promptregress.scorers import ScoringContext
from promptregress.select import prioritize
from promptregress.stats import compare_runs


def test_weighted_irrational_cosine_keeps_strict_failure() -> None:
    weight = Decimal("0.8973665961010276")
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("tfidf_cosine", "a b"),
            AssertionSpec("levenshtein", "z", weight=weight),
        ],
    )
    row = run_suite(Suite("s", [case]), MockProvider(default="a a b"), "r").results[0]
    assert ((1 + Fraction(weight)) / 2) ** 2 > Fraction(9, 10)
    assert row.scores == {"tfidf_cosine": 0.9486832980505138, "levenshtein": 0.0}
    assert row._exact_score is not None and row._exact_score < Fraction(1, 2)
    assert (row.score, row.passed) == (math.nextafter(0.5, 0), False)


def test_four_repeating_samples_preserve_sd_midpoint(tmp_path: Path) -> None:
    midpoint = Fraction(1, 64) + Fraction(1, 2**59)
    center = Fraction(1, 32)
    tokens = [str(terminating_decimal(center * 17 + i * midpoint)) for i in (-23, 23, -7, 7)]
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("llm_judge", params={"rubric": "grade"}),
            AssertionSpec("levenshtein", "z", weight=16),
        ],
    )
    run = run_suite(
        Suite("s", [case]),
        MockProvider(rules=[("p", list("abcd"))], vary=True),
        "r",
        samples=4,
        context=ScoringContext(
            judge=MockProvider(
                rules=[("Output: " + o, t) for o, t in zip("abcd", tokens, strict=True)]
            )
        ),
    )
    assert run.results[0].score_sd == float(midpoint) == 0.015625
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        row = data["results"][0]
        values = list(map(Fraction, row["sample_scores"]))
        mean = sum(values) / 4
        variance = sum((value - mean) ** 2 for value in values) / 4
        assert mean == center
        assert float(mean) == row["score"]
        with localcontext(Context(prec=300)):
            sd = float((Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt())
        assert (
            sd
            == float(row["score_sd"])
            == float(data["stability"]["mean_within_case_sd"])
            == 0.015625
        )


def test_three_repeating_judge_means_preserve_agreement(tmp_path: Path) -> None:
    midpoint = Fraction(1, 4) + Fraction(1, 2**55)
    tokens = [Fraction("0.8"), Fraction("0.8"), 9 * midpoint - Fraction("1.6")]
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
        {"provider": "mock", "model": "B", "mock_default": "0"},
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
    rebuilt = run_from_dict(run_to_dict(run))
    path = tmp_path / "comparison.json"
    path.write_text(render_json(live), encoding="utf-8")
    for result in (live, load_comparison(path), compare_runs(rebuilt, rebuilt, n_boot=1)):
        data = json.loads(render_json(result), parse_float=Decimal)
        for side in ("baseline", "candidate"):
            shown = [Fraction(r["judge_scores"][0][1]) for r in data[side]["results"]]
            assert float(sum(shown) / 3) == 0.25
        assert len(result.judge_agreement) == 2
        for agreement in result.judge_agreement:
            assert agreement.per_judge_mean == (0.25, 0.0)
            assert agreement.mean_pairwise_abs == 0.25


def _alternating_scores(lo: float, hi: float) -> tuple[RunResult, Comparison]:
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, (lo, hi)[i % 2], True, 1) for i in range(20)]
    )
    cand = RunResult("s", "c", [CaseResult(str(i), "", {}, lo, True, 1) for i in range(20)])
    return base, compare_runs(base, cand, n_boot=1)


def test_risk_report_preserves_repeating_feature_center(tmp_path: Path) -> None:
    lo, hi = 0.5, math.nextafter(0.5, 1.0)
    base, comparison = _alternating_scores(lo, hi)
    model = train([comparison], iterations=1, holdout_fraction=0.25)
    assert model.n_train == 15 and not any(model.coefficients[1:])
    assert model.means[0] == Fraction(67553994410557447, 135107988821114880)
    expected = [0.4378234991142018, 0.5621765008857981]
    assert predict_proba(model, base.results[:2]) == expected
    path = tmp_path / "risk.json"
    write_risk_json(risk_to_dict(model), path)
    report = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    center = Fraction(report["means"][0])
    scale = Fraction(report["scales"][0])
    assert Fraction(lo) < center < Fraction(hi)
    probabilities = []
    for v in (lo, hi):
        standardized = float((Fraction(v) - center) / scale)
        logit = float(report["intercept"]) + float(report["coefficients"][0]) * standardized
        probabilities.append(1 / (1 + math.exp(-logit)))
    assert probabilities == expected


def test_risk_preserves_positive_underflowing_feature_scale(tmp_path: Path) -> None:
    lo, hi = 0.0, math.ulp(0.0)
    base, comparison = _alternating_scores(lo, hi)
    assert [r.label for r in labeled_cases(comparison)] == [0, 1] * 10
    model = train([comparison], iterations=1)
    assert model.means[0] == model.scales[0] == Fraction(hi) / 2 > 0
    assert (model.coefficients[0], model.holdout_auc) == (0.25, 1.0)
    assert predict_proba(model, base.results[:2]) == [0.43782349911420193, 0.5621765008857981]
    path = tmp_path / "risk.json"
    write_risk_json(risk_to_dict(model), path)
    report = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert Fraction(report["means"][0]) == Fraction(report["scales"][0]) == Fraction(hi) / 2


def test_audit_correlates_totals_in_run_score_units() -> None:
    runs = []
    for i, bit in enumerate([1, 1, 0, 0]):
        scores = [0.5 * bit, 0.5 * (1 - bit), Decimal("0.1") if bit else 0.1, Decimal("0"), 0.0]
        flags = [bool(bit), not bit, False, False, False]
        runs.append(
            RunResult(
                "s",
                str(i),
                [
                    CaseResult(str(j), "", {}, s, p, 1)
                    for j, (s, p) in enumerate(zip(scores, flags, strict=True))
                ],
            )
        )
    for group in (runs, [run_from_dict(run_to_dict(r)) for r in runs]):
        assert all(r._exact_mean_score() * 5 == Fraction(3, 5) for r in group)
        audit = audit_runs(group)
        assert [r.total_score for r in audit.config_fits] == [0.6] * 4
        assert audit.cases[0].point_biserial is None
        assert "misfit" not in audit.cases[0].flags


def test_select_keeps_drop_in_original_pair_units() -> None:
    def comparison(b: float | Decimal, c: float | Decimal) -> Comparison:
        return compare_runs(
            RunResult("s", "b", [CaseResult("x", "", {}, b, True, 1)]),
            RunResult("s", "c", [CaseResult("x", "", {}, c, True, 1)]),
            n_boot=1,
        )

    a = comparison(float("1.0000000000000001e18"), 1000000000000000110)
    b = comparison(Decimal("1000000000000000100"), Decimal("1000000000000000110"))
    suite = Suite("s", [Case("x", "p", None, [])])
    assert [a.mean_diff, b.mean_diff] == [-18.0, 10.0]
    assert [labeled_cases(c)[0].label for c in (a, b)] == [1, 0]
    for history in ([a], [a, b]):
        row = prioritize(suite, history, budget=1).selected[0]
        assert (row.n_regressed, row.mean_drop) == (1, 18.0)


def test_spherical_normalization_keeps_distinct_close_directions() -> None:
    a, b = [1.0, 0.58], [1.0, math.nextafter(0.58, math.inf)]
    assert _cosine_distance(a, a) == _cosine_distance(b, b) == 0.0
    assert _cosine_distance(a, b) == 3.4507820478399274e-33
    assert kmeans([a, a, b, b], 2) in ([1, 1, 0, 0], [0, 0, 1, 1])
