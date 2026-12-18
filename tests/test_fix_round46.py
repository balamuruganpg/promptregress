"""Regression coverage for the ten findings in review 46."""

import json
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import calibrate, format_calibration
from promptregress.cli import main
from promptregress.conformal import predict_pass
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import append_history, load_history, make_run_record
from promptregress.irt import load_run_report, run_from_dict
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.providers import Completion, MockProvider, TokenUsage
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext
from promptregress.stats import compare_runs


def _run(latencies: list[int | float | Decimal], name: str = "r") -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _suite(*inputs: str) -> Suite:
    return Suite(
        "s", [Case(value, value, "ok", [AssertionSpec("exact_match")]) for value in inputs]
    )


def _numbers(text: str) -> dict:
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


def _junit_times(run: RunResult) -> list[str]:
    root = ElementTree.fromstring(render_junit_xml([run]))
    return [node.attrib["time"] for node in root.iter() if "time" in node.attrib]


def _latency_metrics(payload: dict) -> tuple[Decimal, Decimal, Decimal]:
    return payload["total_latency_ms"], payload["mean_latency_ms"], payload["p95_latency_ms"]


class _DecimalLatencyProvider(MockProvider):
    def complete_at(self, prompt: str, index: int) -> Completion:
        latency = Decimal(prompt) if index == 0 else 0
        return Completion("ok", TokenUsage(0, 0, 0), latency)


def test_zero_latency_sample_leaves_exact_aggregates_and_timing_unchanged() -> None:
    provider = _DecimalLatencyProvider(default="ok")
    limit = Decimal("0.195")
    for samples in (1, 2):
        run = run_suite(_suite("0.1", "0.2"), provider, "r", samples=samples, max_workers=2)
        report = _numbers(render_run_json(run))
        assert [row["latency_ms"] for row in report["results"]] == [Decimal("0.1"), Decimal("0.2")]
        assert _latency_metrics(report) == (Decimal("0.3"), Decimal("0.15"), limit)
        assert evaluate_run_budgets(run, max_p95_latency_ms=limit).passed

        half_even = run_suite(_suite("0.0025"), provider, "r", samples=samples, max_workers=2)
        assert _junit_times(half_even) == ["0.000002", "0.000002"]


@pytest.mark.parametrize("tie_count", [2, 3])
def test_reordering_equal_float_and_decimal_latencies_keeps_p95(tie_count: int) -> None:
    rounded = 0.1
    exact = Decimal.from_float(rounded)
    for tie in ([rounded] * (tie_count - 1) + [exact], [exact] + [rounded] * (tie_count - 1)):
        candidate = _run([0] * 18 + tie + [1])
        comparison = compare_runs(_run([0] * candidate.n_cases, "base"), candidate, n_boot=1)
        assert _numbers(render_run_json(candidate))["p95_latency_ms"] == exact
        assert _numbers(render_json(comparison))["candidate"]["p95_latency_ms"] == exact
        assert evaluate_run_budgets(candidate, max_p95_latency_ms=exact).passed
        assert evaluate_gate(comparison, max_p95_latency_ms=exact).passed
        assert not evaluate_run_budgets(candidate, max_p95_latency_ms=Decimal("0.1")).passed
        assert not evaluate_gate(comparison, max_p95_latency_ms=Decimal("0.1")).passed


def test_repeating_oversized_mean_survives_run_comparison_and_history(tmp_path: Path) -> None:
    total = 10**400
    run = _run([total, 0, 0])
    comparison = compare_runs(_run([0, 0, 0], "base"), run, n_boot=1)
    run_payload = _numbers(render_run_json(run))
    comparison_payload = _numbers(render_json(comparison))["candidate"]
    reported_total, reported_mean, p95 = _latency_metrics(run_payload)
    assert (reported_total, p95) == (total, 9 * 10**399)
    assert reported_mean.is_finite()
    assert abs(Fraction(reported_mean) / Fraction(total, 3) - 1) < Fraction(1, 10**33)
    assert _latency_metrics(comparison_payload) == _latency_metrics(run_payload)

    path = tmp_path / "history.jsonl"
    append_history(make_run_record(run, provider="mock", model="m", template="{input}"), path)
    records, notes = load_history(path)
    assert notes == []
    assert records[0]["metrics"]["mean_latency_ms"] == reported_mean


@pytest.mark.parametrize("number_type", [int, Decimal])
@pytest.mark.parametrize("latency", [2**53 + 1, 10**18 + 128])
def test_provider_integer_latency_is_exact_across_aggregates(number_type, latency: int) -> None:
    provider = MockProvider(default="ok", latency_ms=number_type(latency))
    run = run_suite(_suite("a", "b"), provider, "r", max_workers=2)
    payload = _numbers(render_run_json(run))
    assert [row["latency_ms"] for row in payload["results"]] == [latency, latency]
    assert _latency_metrics(payload) == (2 * latency, latency, latency)
    record = make_run_record(run, provider="mock", model="m", template="{input}")
    assert record["metrics"]["mean_latency_ms"] == latency
    seconds = Decimal(2 * latency) / 1000
    assert _junit_times(run)[0] == f"{seconds:.6f}"


@pytest.mark.parametrize(
    ("token", "seconds"), [("0.0025", "0.000002"), ("1e-400", "0.000000"), ("1e400", None)]
)
def test_latency_reload_uses_numeric_value_regardless_of_json_spelling(
    tmp_path: Path, token: str, seconds: str | None
) -> None:
    latency = Decimal(token)
    run = _run([latency])
    original = render_run_json(run)
    rewritten = original.replace(f"{latency:f}e+0", token)
    assert original != rewritten and _numbers(original) == _numbers(rewritten)
    expected = _junit_times(run)
    if seconds is not None:
        assert expected == [seconds, seconds]
    path = tmp_path / "run.json"
    for text in (original, rewritten):
        path.write_text(text, encoding="utf-8")
        loaded = load_run_report(path)
        assert loaded.results[0].latency_ms == latency
        assert _junit_times(loaded) == expected


def test_float_latency_round_trip_preserves_junit_rounding(tmp_path: Path) -> None:
    run = _run([0.0025])
    output = "0123456789abcdef0123456789abcdef"
    run.results[0] = replace(run.results[0], output=output)
    assert (
        json.loads(json.dumps(run_to_dict(run, exact_latency=False)))["results"][0]["latency_ms"]
        == 0.0025
    )
    assert _numbers(_dumps_with_decimals(run_to_dict(run)))["results"][0][
        "latency_ms"
    ] == Decimal.from_float(0.0025)
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    loaded = load_run_report(path)
    assert loaded.results[0].output == output
    assert loaded.results[0].latency_ms == 0.0025
    assert _junit_times(loaded) == _junit_times(run) == ["0.000003", "0.000003"]


@pytest.mark.parametrize("exact_costs", [False, True])
def test_run_dict_round_trips_a_finite_decimal_cost(exact_costs: bool) -> None:
    amount = Decimal("2e308")
    run = replace(_run([1]), cost=CostEstimate("m", amount, "price note"))
    restored = run_from_dict(run_to_dict(run, exact_costs=exact_costs))
    assert restored.cost is not None
    assert restored.cost.decimal_usd == amount
    assert restored.cost.note == "price note"


def test_run_cost_headline_agrees_with_budget_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        '{"name":"s","cases":[{"id":"x","input":"p","reference":"ok",'
        '"assertions":[{"kind":"exact_match"}]}]}',
        encoding="utf-8",
    )
    prices = tmp_path / "prices.json"
    prices.write_text(
        '{"mock":{"prompt_per_1k":0,"completion_per_1k":4503599627370496500}}',
        encoding="utf-8",
    )
    out = tmp_path / "run.json"
    args = [
        "run",
        str(suite),
        "--config-name",
        "r",
        "--provider",
        "mock",
        "--mock-default",
        "ok",
        "--pricing",
        str(prices),
        "--max-cost-usd",
        "9007199254740992",
        "--no-history",
        "--out",
        str(out),
    ]
    assert main(args) == 1
    stdout = capsys.readouterr().out
    headline = next(
        word.split("=", 1)[1] for word in stdout.split() if word.startswith("estimated_cost_usd=")
    )
    assert Decimal(headline) == _numbers(out.read_text())["cost"]["usd"] == 9007199254740993
    assert "$9007199254740993.000000 exceeds budget $9007199254740992.000000" in stdout


def test_junit_failure_displays_the_score_below_the_assertion_floor() -> None:
    score = "0.49999999999999994"
    case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
    run = run_suite(
        Suite("s", [case]),
        MockProvider(default="ok"),
        "r",
        context=ScoringContext(judge=MockProvider(default=score)),
    )
    failure = ElementTree.fromstring(render_junit_xml([run])).find(".//failure")
    assert failure is not None
    assert failure.get("message") == failure.text == f"score={score}; llm_judge={score}"


def test_printed_conformal_threshold_reproduces_the_false_pass_rate() -> None:
    scores = [0.90000001, 0.90000002]
    report = calibrate(scores, [0.0, 0.0], conformal_alpha=0.5)
    assert report.conformal is not None
    block = format_calibration(report).split("\n\n")[1]
    rendered = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
    cut = float(rendered["threshold"])
    assert cut == report.conformal.threshold == 0.90000002
    assert (
        sum(predict_pass(score, cut) for score in scores) / len(scores)
        == float(rendered["empirical_error"])
        == 0.5
    )


@pytest.mark.parametrize(
    ("label", "cut", "mae"), [("-1e-400", "0", "1e-400"), ("0.49999999999999999", "0.5", "1e-17")]
)
def test_calibration_cli_keeps_exact_human_label_below_the_cut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], label: str, cut: str, mae: str
) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text(f'{{"input":"x","output":"ok","human_score":{label}}}\n', encoding="utf-8")
    out = tmp_path / "calibration.json"
    args = [
        "calibrate",
        str(labels),
        "--rubric",
        "grade",
        "--judge-provider",
        "mock",
        "--mock-rules",
        json.dumps([["", cut]]),
        "--threshold",
        cut,
        "--out",
        str(out),
    ]
    assert main(args) == 0
    payload = _numbers(out.read_text())
    assert payload["rows"][0]["human_score"] == Decimal(label)
    assert payload["both_pass"] == 0
    assert payload["judge_only"] == 1
    assert payload["mae"] == Decimal(mae)
    assert payload["conformal"]["n"] == 1
    assert f"| {Decimal(label)} |" in capsys.readouterr().out
