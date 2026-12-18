"""Regression coverage for all eleven findings in review 53."""

import json
import math
import re
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

import pytest

from promptregress.ablate import ablate
from promptregress.baseline import save_baseline
from promptregress.calibration import calibrate, render_calibration_json
from promptregress.conformal import format_conformal
from promptregress.flaky import analyze_baselines, flaky_to_dict, format_flaky
from promptregress.gate import evaluate_run_budgets
from promptregress.history import append_history, format_history_table, load_history, suite_points
from promptregress.irt import load_run_report, run_from_dict
from promptregress.junit_xml import render_junit_xml
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import (
    AssertionSpec,
    Case,
    CaseResult,
    CostEstimate,
    RunResult,
    ScoringConfig,
    Suite,
)
from promptregress.pareto import (
    VariantPoint,
    dominates,
    format_pareto,
    pareto_frontier,
    pareto_to_dict,
    point_from_run,
    render_pareto_json,
)
from promptregress.providers import MockProvider
from promptregress.report import render_run_json, run_to_dict
from promptregress.runner import run_suite
from promptregress.scorers import SCORERS
from promptregress.stats import compare_runs


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, score, score >= 0.5, 1) for i, score in enumerate(scores)],
    )


def _numbers(text: str) -> dict:
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


def test_run_means_round_once_and_rank_the_better_config() -> None:
    scores = [1.0, 1.0, 1.0 - 2**-52]
    worse, better = _run("a", scores), _run("b", [1.0] * 3)
    assert worse.mean_score == mean(scores) < better.mean_score
    assert json.loads(render_run_json(worse))["mean_score"] == mean(scores)
    ranked = rank_runs(
        [(MatrixConfig(r.config_name, "mock", "{input}"), r, "mock") for r in (worse, better)],
        suite_name="s",
        n_boot=1,
    )
    assert ranked.best_name == "b"
    sds = [0.5, 0.5, 0.5 - 2**-53]
    stability = replace(
        _run("sampled", sds),
        results=[
            CaseResult(
                str(i),
                "0",
                {},
                sd,
                sd >= 0.5,
                1,
                score_sd=sd,
                n_samples=2,
                sample_scores=[0.0, 2 * sd],
                sample_outputs=["0", str(2 * sd)],
            )
            for i, sd in enumerate(sds)
        ],
    )
    assert stability.mean_within_case_sd == mean(sds) < 0.5
    assert json.loads(render_run_json(stability))["stability"]["mean_within_case_sd"] == mean(sds)


def test_ordinary_graded_mean_keeps_below_floor_assertion_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kind = "review53_grade"
    monkeypatch.setitem(SCORERS, kind, lambda output, case, assertion: assertion.params["score"])
    low = math.nextafter(0.5, 0.0)
    case = Case(
        "x",
        "x",
        None,
        [AssertionSpec(kind, params={"score": value}) for value in (low, 0.5)],
    )
    run = run_suite(Suite("s", [case]), MockProvider(default="ok"), "r")
    for result in (run, run_from_dict(run_to_dict(run))):
        row = result.results[0]
        assert row.score == row.scores[kind] == low
        assert not row.passed
        xml = ElementTree.fromstring(render_junit_xml([result]))
        assert xml.find("testsuite").get("failures") == "1"
        assert f"{kind}=" in xml.find(".//failure").get("message")


@pytest.mark.parametrize("weight,scale", [(5e-324, 1.0), (5e-324, 5e-324), (1e308, 1e308)])
def test_positive_graded_weight_does_not_lose_its_score(weight: float, scale: float) -> None:
    case = Case("x", "x", "ab", [AssertionSpec("levenshtein", weight=weight)])
    suite = Suite("s", [case], scoring=ScoringConfig({"levenshtein": scale}))
    run = run_suite(suite, MockProvider(default="a"), "r")
    row = run.results[0]
    assert row.score == row.scores["levenshtein"] == 0.5
    assert row.passed
    xml = ElementTree.fromstring(render_junit_xml([run]))
    assert xml.find("testsuite").get("failures") == "0"


def test_identical_tfidf_vectors_still_score_exactly_one() -> None:
    reference = "The database moves to Postgres 16. A read-only window lasts about twenty minutes."
    case = Case(
        "x",
        "x",
        reference,
        [AssertionSpec("tfidf_cosine"), AssertionSpec("contains", value="Postgres 16")],
    )
    run = run_suite(Suite("s", [case]), MockProvider(default=reference), "r")
    assert run.results[0].scores["tfidf_cosine"] == run.results[0].score == 1.0


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_ablation_preserves_paired_residual(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    kind = "review53_numeric"
    monkeypatch.setitem(SCORERS, kind, lambda output, case, assertion: float(output))
    suite = Suite("s", [Case(x, x, None, [AssertionSpec(kind)]) for x in ("x", "y")])
    provider = MockProvider(
        rules=[("x\n## Demo", "1"), ("y\n## Demo", "0"), ("x", "1e-17"), ("y", "1")]
    )
    template = "{input}\n## Demo\nInstructions"
    impact = ablate(suite, provider, template, n_boot=1, seed=4, ci_method=method).sections[0]
    full = run_suite(suite, provider, "full", prompt_template=template)
    without = run_suite(suite, provider, "without", prompt_template="{input}\n")
    comparison = compare_runs(full, without, n_boot=1, seed=4, ci_method=method)
    assert (impact.delta, impact.ci_low, impact.ci_high) == (5e-18,) * 3
    assert (impact.delta, impact.ci_low, impact.ci_high) == (
        comparison.mean_diff,
        comparison.ci_low,
        comparison.ci_high,
    )
    assert impact.cases_affected == ("x", "y")


def test_flaky_sd_preserves_tiny_and_adjacent_score_spreads(tmp_path: Path) -> None:
    for name, scores in [("a", [0.0, 0.5]), ("b", [1e-200, math.nextafter(0.5, 1.0)])]:
        save_baseline(_run(name, scores), name, tmp_path)
    report = analyze_baselines("s", tmp_path)
    by_id = {case.case_id: case for case in report.cases}
    assert by_id["0"].sd == 5e-201
    assert by_id["1"].sd == 2**-54
    exported = {case["case_id"]: case["sd"] for case in flaky_to_dict(report)["cases"]}
    printed = {
        line.split()[0]: float(line.split()[5]) for line in format_flaky(report).splitlines()[1:-1]
    }
    assert exported == printed == {name: case.sd for name, case in by_id.items()}


def test_pareto_adjacent_integral_scores_remain_distinct() -> None:
    a, b = VariantPoint("a", 2**53, 1, 1), VariantPoint("b", 2**53 + 1, 1, 1)
    assert dominates(b, a, ["score", "cost", "latency"])
    report = pareto_frontier([a, b])
    assert [(r.name, r.score, r.on_frontier, r.dominated_by) for r in report.rows] == [
        ("b", 2**53 + 1, True, None),
        ("a", 2**53, False, "b"),
    ]
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert [row["score"] for row in rows] == [2**53 + 1, 2**53]
    assert [Decimal(line.split()[1]) for line in format_pareto(report).splitlines()[-2:]] == [
        row["score"] for row in rows
    ]


@pytest.mark.parametrize(
    "points,expected",
    [
        (
            [
                VariantPoint("fast", 1.0, latency_ms=1),
                VariantPoint(
                    "slow", 1.0, latency_ms=float(2**53 + 1), exact_latency_ms=Fraction(2**53 + 1)
                ),
            ],
            [Decimal(1), Decimal(2**53 + 1)],
        ),
        (
            [VariantPoint("a", 1.0, latency_ms=1e23), VariantPoint("b", 1.0, latency_ms=1e24)],
            [Decimal.from_float(1e23), Decimal.from_float(1e24)],
        ),
    ],
)
def test_pareto_latency_json_uses_exact_axis_values(
    points: list[VariantPoint], expected: list[Decimal]
) -> None:
    report = pareto_frontier(points)
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert [row["latency_ms"] for row in rows] == expected
    shown = [Decimal(line.split()[3]) for line in format_pareto(report).splitlines()[-2:]]
    assert shown == expected


def test_pareto_nonzero_underflowing_mean_score_survives_json() -> None:
    report = pareto_frontier(
        [
            point_from_run(_run("tiny", [5e-324, 0.0]), source="probe"),
            VariantPoint("one", 1.0, latency_ms=1),
        ]
    )
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert report.rows[1].exact_score == Fraction(5e-324) / 2
    assert Fraction(rows[1]["score"]) == report.rows[1].exact_score
    assert Decimal(format_pareto(report).splitlines()[-1].split()[1]) > 0


@pytest.mark.parametrize("budget", [1.0, Decimal("1e308")])
def test_oversized_integral_cost_fails_budget_before_and_after_reload(
    tmp_path: Path, budget: float | Decimal
) -> None:
    run = replace(_run("r", [1.0]), cost=CostEstimate("m", 10**309))
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    fresh, restored = (
        evaluate_run_budgets(r, max_cost_usd=budget) for r in (run, load_run_report(path))
    )
    assert not fresh.passed and not restored.passed
    assert fresh.reasons == restored.reasons


def test_history_mean_diff_is_independent_of_number_spelling(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    path.write_text(
        "".join(
            '{"timestamp":"t' + str(i) + '","command":"compare","suite":"s",'
            '"metrics":{"mean_diff":' + token + "}}\n"
            for i, token in enumerate(
                ["9007199254740993", "9007199254740993.0", "9007199254740993e0"]
            )
        ),
        encoding="utf-8",
    )
    records, notes = load_history(path)
    assert not notes
    assert (
        re.findall(r"mean_diff=(\S+)", format_history_table(records))
        == ["9007199254740993.000000"] * 3
    )


def test_history_append_preserves_loaded_numeric_source_digits(tmp_path: Path) -> None:
    source, copied = tmp_path / "source.jsonl", tmp_path / "copied.jsonl"
    tokens = ("0.5", "0.50000000000000001")
    source.write_text(
        "".join(
            '{"timestamp":"t' + str(i) + '","command":"compare","suite":"s",'
            '"metrics":{"mean_score":' + token + ',"mean_diff":' + token + "}}\n"
            for i, token in enumerate(tokens)
        ),
        encoding="utf-8",
    )
    records, notes = load_history(source)
    assert not notes
    for record in records:
        append_history(record, copied)
    restored, notes = load_history(copied)
    assert not notes
    assert (
        suite_points(restored, "s")
        == suite_points(records, "s")
        == [
            ("t0", 0.5),
            ("t1", Decimal(tokens[1])),
        ]
    )
    assert format_history_table(records) == format_history_table(restored)
    assert [_numbers(line)["metrics"] for line in source.read_text().splitlines()] == [
        _numbers(line)["metrics"] for line in copied.read_text().splitlines()
    ]


def test_calibration_large_scores_have_consistent_rows_and_gold_pass_bits() -> None:
    x = sys.float_info.max
    report = calibrate([x, x], [0, -1])
    assert report.pearson is None and report.spearman is None
    rows = _numbers(render_calibration_json(report))["rows"]
    assert rows[0]["judge_score"] == rows[1]["judge_score"] == Decimal.from_float(x)
    cut = Decimal("1.797693134862315705e308")
    assert calibrate([x], [0], threshold=cut).judge_only == 1
    assert calibrate([x], [-1], threshold=cut).judge_only == 1
    # Calibration preserves the full binary64 values of large float operands,
    # including in rows whose errors would fit in a float.
    fit = calibrate([0.0, 1.0], [-x, -x], threshold=-cut, conformal_alpha=Decimal(".5"))
    assert fit.pearson is None and fit.spearman is None
    assert (fit.both_pass, fit.judge_only) == (0, 2)
    assert fit.conformal is not None and fit.conformal.n == 2
    assert fit.conformal.threshold == 1.0
    assert "n=2" in format_conformal(fit.conformal)
    tied = calibrate([0.0, 1.0], [-x, -x], threshold=-x, conformal_alpha=Decimal(".5"))
    assert tied.both_pass == 2
    assert tied.conformal is not None and tied.conformal.n == 0
    assert tied.conformal.threshold == math.inf
