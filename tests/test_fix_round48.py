"""Regression coverage for the nine findings in review 48."""

import json
import re
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import (
    CalibrationExample,
    calibrate_examples,
    load_calibration_jsonl,
    render_calibration_json,
)
from promptregress.cli import main
from promptregress.conformal import calibrate_threshold, format_conformal
from promptregress.gate import evaluate_gate
from promptregress.history import make_compare_record, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import load_variant_file, pareto_from_files, pareto_to_dict
from promptregress.providers import MockProvider
from promptregress.report import (
    comparison_to_dict,
    format_text,
    render_html,
    render_json,
    render_markdown,
    render_run_json,
)
from promptregress.risk import load_comparison
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext, score_case
from promptregress.stats import compare_runs


def _run(name: str, *latencies: int | float | Decimal) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _numbers(text: str) -> dict:
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


@pytest.mark.parametrize("large, small", [(2**53, 0.5), (0.5, 0.1)])
def test_live_and_reloaded_latency_aggregates_match(
    tmp_path: Path, large: int | float, small: float
) -> None:
    candidate = _run("candidate", large, small)
    comparison = compare_runs(_run("base", 0, 0), candidate, n_boot=1)
    run_path, comparison_path = tmp_path / "run.json", tmp_path / "comparison.json"
    run_path.write_text(render_run_json(candidate), encoding="utf-8")
    comparison_path.write_text(render_json(comparison), encoding="utf-8")
    restored = load_comparison(comparison_path)
    total = Fraction(large) + Fraction(small)
    for run in (candidate, load_run_report(run_path), restored.candidate):
        payload = _numbers(render_run_json(run))
        case_latencies = [row["latency_ms"] for row in payload["results"]]
        assert sum(map(Fraction, case_latencies)) == total
        assert payload["total_latency_ms"] == total
        assert payload["mean_latency_ms"] == total / 2
        history = make_run_record(run, provider="mock", model="m", template="{input}")
        assert history["metrics"]["mean_latency_ms"] == total / 2
    for report in (comparison, restored):
        history = make_compare_record(
            report,
            provider="mock",
            model="m",
            baseline_template="{input}",
            candidate_template="{input}",
            gate_passed=evaluate_gate(report).passed,
        )
        assert history["metrics"]["mean_latency_ms"] == total / 2


def test_latency_summaries_keep_the_values_used_by_the_gate() -> None:
    cut, latency = Decimal("3e-7"), Decimal("4e-7")
    comparison = compare_runs(_run("base", cut), _run("candidate", latency), n_boot=1)
    verdict = evaluate_gate(comparison, max_p95_latency_ms=cut)
    assert not verdict.passed
    data = _numbers(render_json(comparison, verdict))["candidate"]
    assert [data[f"{key}_latency_ms"] for key in ("total", "mean", "p95")] == [latency] * 3

    text = format_text(comparison, verdict)
    markdown = render_markdown(comparison, verdict)
    html = render_html(comparison, verdict)
    for rendered in (text, markdown, html):
        assert "FAIL latency: p95 latency 0.0000004ms exceeds budget 0.0000003ms" in rendered
    assert list(
        map(Decimal, re.findall(r"^candidate_(?:mean|p95)_latency_ms=(\S+)", text, re.M))
    ) == [
        latency,
        latency,
    ]
    md_rows = [
        line.split("|")[2:-1] for line in markdown.splitlines() if line.startswith("| candidate |")
    ]
    assert Decimal(md_rows[0][-1].strip()) == latency
    assert [Decimal(cell.strip()) for cell in md_rows[1][:2]] == [latency, latency]
    html_rows = re.findall(r"<tr><td>candidate</td>(.*?)</tr>", html)
    assert Decimal(re.findall(r">([^<>]+)</td>", html_rows[0])[-1]) == latency
    assert [Decimal(cell) for cell in re.findall(r">([^<>]+)</td>", html_rows[1])[:2]] == [
        latency,
        latency,
    ]


def test_default_dict_exports_keep_distinct_costs(tmp_path: Path) -> None:
    amount = Decimal("1.00000000000000001")
    baseline = replace(_run("a", 1), cost=CostEstimate("m", 1.0))
    candidate = replace(_run("b", 1), cost=CostEstimate("m", 1.0, exact_usd=amount))
    comparison = compare_runs(baseline, candidate, n_boot=1)
    data = comparison_to_dict(comparison, evaluate_gate(comparison))
    costs = data["cost"]
    assert data["candidate"]["cost"]["usd"] == costs["candidate"]["usd"] == amount
    assert costs["baseline"]["usd"] == 1
    assert Decimal(str(costs["delta_usd"])) == amount - 1

    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    a, b = pareto_to_dict(pareto_from_files([path]))["variants"]
    assert (a["name"], a["cost"], a["dominated_by"]) == ("a", 1, None)
    assert (b["name"], b["cost"], b["dominated_by"]) == ("b", amount, "a")
    assert (a["score"], a["latency_ms"]) == (b["score"], b["latency_ms"])


@pytest.mark.parametrize(
    ("schema", "output", "passed"),
    [
        ({"enum": [2**53 + 1]}, "9007199254740993", True),
        ({"enum": [2**53 + 1]}, "9007199254740993e0", True),
        ({"enum": [2**53]}, "9007199254740993e0", False),
        ({"enum": [0]}, "1e-400", False),
        ({"enum": [{"x": [0.1, 1, True]}]}, '{"x": [0.100, 1e0, true]}', True),
        ({"enum": [{"x": [0.1, 1, True]}]}, '{"x": [0.1, 1.0, 1]}', False),
        ({"type": "integer", "enum": [1]}, "1.0", False),
    ],
)
def test_json_schema_enum_keeps_numeric_values(schema: dict, output: str, passed: bool) -> None:
    case = Case("x", "p", None, [AssertionSpec("json_schema", value=schema)])
    assert score_case(case, output)[2] is passed


@pytest.mark.parametrize("zero", ["0e+999999999999999999999", "-0.0e-999999999999999999999"])
def test_readers_accept_zero_with_an_extreme_exponent(tmp_path: Path, zero: str) -> None:
    run = replace(_run("r", 0), cost=CostEstimate("m", 0.0))
    text = render_run_json(run)
    report = tmp_path / "run.json"
    report.write_text(
        text.replace('"latency_ms": 0,', f'"latency_ms": {zero},').replace(
            '"usd": 0.0,', f'"usd": {zero},'
        ),
        encoding="utf-8",
    )
    assert report.read_text(encoding="utf-8").count(zero) == 2
    restored = load_run_report(report)
    assert restored.results[0].latency_ms == restored.cost.decimal_usd == 0
    point = load_variant_file(report)[0]
    assert point.latency_ms == point.cost == 0

    labels = tmp_path / "labels.jsonl"
    labels.write_text(f'{{"input":"x","output":"ok","human_score":{zero}}}\n', encoding="utf-8")
    assert load_calibration_jsonl(labels)[0].human_score == 0


def _calibrate_cli(tmp_path: Path, human: str, judge: str, *options: str) -> dict:
    labels, report = tmp_path / "labels.jsonl", tmp_path / "calibration.json"
    labels.write_text(f'{{"input":"x","output":"ok","human_score":{human}}}\n', encoding="utf-8")
    assert (
        main(
            [
                "calibrate",
                str(labels),
                "--rubric",
                "grade",
                "--judge-provider",
                "mock",
                "--mock-rules",
                json.dumps([["", judge]]),
                "--out",
                str(report),
                *options,
            ]
        )
        == 0
    )
    return _numbers(report.read_text(encoding="utf-8"))


def test_calibration_cli_preserves_threshold_for_both_scores(tmp_path: Path) -> None:
    cut = "0.50000000000000001"
    data = _calibrate_cli(tmp_path, "0.5", "0.5", "--threshold", cut, "--conformal-alpha", "0.5")
    assert data["threshold"] == Decimal(cut)
    assert (data["both_fail"], data["both_pass"], data["human_only"], data["judge_only"]) == (
        1,
        0,
        0,
        0,
    )
    assert data["conformal"]["n"] == 1
    assert data["conformal"]["threshold"] == Decimal("0.5")


def test_calibration_cli_preserves_alpha_below_the_rank_boundary(tmp_path: Path) -> None:
    alpha = "0.49999999999999999"
    data = _calibrate_cli(tmp_path, "0", "0.5", "--conformal-alpha", alpha)
    fit = data["conformal"]
    assert fit["alpha"] == Decimal(alpha)
    assert fit["n"] == 1
    assert fit["threshold"] is None
    assert fit["guaranteed_bound"] == fit["empirical_error_rate"] == 0


def test_conformal_accepts_a_decimal_alpha_below_float_range() -> None:
    alpha = Decimal("1e-999999999999999999")
    fit = calibrate_threshold([0.5], [0], alpha)
    assert fit.alpha == alpha
    assert fit.threshold == float("inf")
    assert fit.guaranteed_bound == 0


def test_printed_conformal_bound_respects_printed_alpha() -> None:
    fit = calibrate_threshold([0.1, 0.2], [0, 0], 0.6666666666666667)
    fields = dict(line.split("=", 1) for line in format_conformal(fit)[1:])
    assert Decimal(fields["guaranteed_bound"]) <= Decimal(fields["alpha"])
    assert float(fields["guaranteed_bound"]) == fit.guaranteed_bound


@pytest.mark.parametrize(("human", "judge"), [("0.1", "0.1"), ("0.10", "1e-1"), ("0.2", "0.1")])
def test_cli_mae_matches_the_published_scores(tmp_path: Path, human: str, judge: str) -> None:
    data = _calibrate_cli(tmp_path, human, judge)
    row = data["rows"][0]
    assert row == {"human_score": Decimal(human), "judge_score": Decimal(judge)}
    assert data["mae"] == abs(row["human_score"] - row["judge_score"])


@pytest.mark.parametrize("token", ["0.49999999999999994", "0.49999999999999999", "0.5"])
@pytest.mark.parametrize("samples", [1, 3])
def test_judge_pass_floor_matches_calibration_and_junit(token: str, samples: int) -> None:
    score = Decimal(token)
    passed = score >= Decimal("0.5")
    judge = MockProvider(default=f'{{"score":{token}}}')
    report = calibrate_examples([CalibrationExample("p", "ok", 0)], judge, "grade")
    assert _numbers(render_calibration_json(report))["rows"][0]["judge_score"] == score
    assert report.judge_only == int(passed)
    assert report.both_fail == int(not passed)
    assert report.notes == []

    case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
    result = run_suite(
        Suite("s", [case]),
        MockProvider(default="ok"),
        "r",
        context=ScoringContext(judge=judge),
        samples=samples,
    )
    assert result.results[0].passed is passed
    assert (result.results[0].score >= 0.5) is passed
    junit = ElementTree.fromstring(render_junit_xml([result])).find("testsuite")
    assert junit is not None and junit.get("failures") == str(int(not passed))


def test_exact_judge_score_contributes_to_the_ensemble_and_weighted_mean() -> None:
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec(
                "llm_judge",
                params={
                    "rubric": "grade",
                    "judges": [
                        {"provider": "mock", "mock_default": "0.49999999999999999"},
                        {"provider": "mock", "mock_default": "0.5"},
                    ],
                },
            ),
            AssertionSpec("llm_judge", params={"rubric": "grade"}, weight=3),
        ],
    )
    outcome = score_case(case, "ok", context=ScoringContext(judge=MockProvider(default="0.5")))
    assert not outcome.notes
    assert outcome[1] < 0.5
    assert not outcome[2]
