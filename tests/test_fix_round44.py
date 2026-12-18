"""Regression coverage for the numeric edge cases in review 44."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import calibrate, pearson, render_calibration_json
from promptregress.cli import main
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import append_history, load_history, make_compare_record, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.pareto import pareto_from_files
from promptregress.pricing import estimate_cost, load_pricing
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json
from promptregress.risk import load_comparison
from promptregress.runner import run_suite
from promptregress.stats import compare_runs

_NEIGHBOR = 2**53
_FLOAT_MAX = int(sys.float_info.max)


def _run(
    name: str, latencies: list[int | float], *, score: float = 1.0, tokens: int = 0
) -> RunResult:
    rows = [
        CaseResult(str(index), "ok", {}, score, score >= 0.5, latency, prompt_tokens=tokens)
        for index, latency in enumerate(latencies)
    ]
    return RunResult("suite", name, rows)


def _strict(text: str) -> dict:
    def reject(token: str) -> None:
        raise AssertionError(f"unexpected JSON constant {token}")

    return json.loads(text, parse_float=Decimal, parse_constant=reject)


def _xml_times(run: RunResult) -> list[Decimal]:
    root = ElementTree.fromstring(render_junit_xml([run]))
    return [Decimal(node.attrib["time"]) for node in root.iter() if "time" in node.attrib]


@pytest.mark.parametrize(
    ("latencies", "exact", "lower"),
    [
        (
            [0] * 19 + [_NEIGHBOR, _NEIGHBOR + 2, _NEIGHBOR + 1000],
            Decimal("9007199254740993.9"),
            Decimal("9007199254740993.8"),
        ),
        ([_NEIGHBOR] * 3 + [_NEIGHBOR + 1], Decimal("9007199254740992.85"), _NEIGHBOR),
        ([0, 1], Decimal("0.95"), 0.95),
    ],
)
def test_fractional_p95_gates_and_exports(
    tmp_path: Path, latencies: list[int | float], exact: Decimal, lower: int | float | Decimal
) -> None:
    run = _run("candidate", latencies)
    comparison = compare_runs(_run("baseline", [0] * len(latencies)), run, n_boot=1)
    assert evaluate_run_budgets(run, max_p95_latency_ms=exact).passed
    assert evaluate_gate(comparison, max_p95_latency_ms=exact).passed
    assert not evaluate_run_budgets(run, max_p95_latency_ms=lower).passed
    assert not evaluate_gate(comparison, max_p95_latency_ms=lower).passed
    verdict = evaluate_run_budgets(run, max_p95_latency_ms=exact)
    assert f"p95 latency {exact:.6f}ms" in verdict.reasons[0]
    assert _strict(render_run_json(run))["p95_latency_ms"] == exact
    assert _strict(render_json(comparison))["candidate"]["p95_latency_ms"] == exact

    path = tmp_path / "history.jsonl"
    append_history(make_run_record(run, provider="mock", model="m", template="{input}"), path)
    append_history(
        make_compare_record(
            comparison,
            provider="mock",
            model="m",
            baseline_template="{input}",
            candidate_template="{input}",
            gate_passed=True,
        ),
        path,
    )
    assert [
        _strict(line)["metrics"]["p95_latency_ms"] for line in path.read_text().splitlines()
    ] == [exact, exact]
    records, notes = load_history(path)
    assert notes == []
    assert [row["metrics"]["p95_latency_ms"] for row in records] == [exact, exact]


@pytest.mark.parametrize(("latency", "samples"), [(1e308, 2), (0.1, 3)])
def test_repeat_sample_latency_is_summed_exactly(
    tmp_path: Path, latency: float, samples: int
) -> None:
    suite = Suite("suite", [Case("x", "ok", "ok", [AssertionSpec("exact_match")])])
    run = run_suite(
        suite, MockProvider(default="ok", latency_ms=latency), "sampled", samples=samples
    )
    exact = Fraction(latency) * samples
    assert run.results[0].latency_ms == exact
    assert evaluate_run_budgets(run, max_p95_latency_ms=Decimal("3e308")).passed
    text = render_run_json(run)
    payload = _strict(text)
    assert payload["results"][0]["latency_ms"] == exact
    assert payload["total_latency_ms"] == payload["p95_latency_ms"] == exact
    path = tmp_path / "run.json"
    path.write_text(text, encoding="utf-8")
    assert load_run_report(path).results[0].latency_ms == exact
    assert list(map(Fraction, _xml_times(run))) == [round(exact / 1000, 6)] * 2


def test_pareto_compares_exact_means_of_mixed_latencies(tmp_path: Path) -> None:
    fast = tmp_path / "fast.json"
    slow = tmp_path / "slow.json"
    fast.write_text(render_run_json(_run("fast", [_NEIGHBOR, 0.0])), encoding="utf-8")
    slow.write_text(render_run_json(_run("slow", [_NEIGHBOR + 1, 0.0])), encoding="utf-8")
    frontier, dominated = pareto_from_files([slow, fast]).rows
    assert frontier.name == "fast" and frontier.on_frontier
    assert dominated.name == "slow" and not dominated.on_frontier
    assert dominated.dominated_by == "fast"


def _priced(tmp_path: Path, rate: str, tokens: int) -> tuple[RunResult, RunResult]:
    path = tmp_path / "pricing.json"
    path.write_text('{"m": {"prompt_per_1k": ' + rate + ', "completion_per_1k": 0}}')
    prices = load_pricing(path)
    free, paid = _run("free", [0]), _run("paid", [0], tokens=tokens)
    return (
        replace(free, cost=estimate_cost(free, "m", prices)),
        replace(paid, cost=estimate_cost(paid, "m", prices)),
    )


def test_integer_cost_budget_uses_exact_estimate(tmp_path: Path) -> None:
    free, paid = _priced(tmp_path, str(_NEIGHBOR + 1), 1000)
    comparison = compare_runs(free, paid, n_boot=1)
    fail = evaluate_run_budgets(paid, max_cost_usd=_NEIGHBOR)
    assert not fail.passed
    assert (
        "cost $9007199254740993.000000 exceeds budget $9007199254740992.000000" in (fail.reasons[0])
    )
    assert not evaluate_gate(comparison, max_cost_usd=_NEIGHBOR).passed
    assert evaluate_run_budgets(paid, max_cost_usd=_NEIGHBOR + 1).passed
    assert evaluate_gate(comparison, max_cost_usd=_NEIGHBOR + 1).passed


@pytest.mark.parametrize(
    ("rate", "tokens", "exact"),
    [(str(_FLOAT_MAX + 1), 1000, _FLOAT_MAX + 1), ("5e-324", 1, Decimal("5e-327"))],
)
def test_comparison_cost_delta_keeps_exact_overflow_and_underflow_digits(
    tmp_path: Path, rate: str, tokens: int, exact: int | Decimal
) -> None:
    free, paid = _priced(tmp_path, rate, tokens)
    increase = _strict(render_json(compare_runs(free, paid, n_boot=1)))["cost"]
    decrease = _strict(render_json(compare_runs(paid, free, n_boot=1)))["cost"]
    assert increase["candidate"]["usd"] == increase["delta_usd"] == exact
    assert decrease["baseline"]["usd"] == exact
    assert Fraction(decrease["delta_usd"]) == -Fraction(exact)


def test_junit_duration_just_above_binary64_range() -> None:
    run = _run("duration", [(_FLOAT_MAX + 1) * 1000])
    assert _xml_times(run) == [_FLOAT_MAX + 1, _FLOAT_MAX + 1]


@pytest.mark.parametrize("magnitude", [1e200, 1e308])
def test_calibrate_extreme_labels_exports_finite_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], magnitude: float
) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(
            json.dumps({"input": label, "output": "ok", "human_score": score}) + "\n"
            for label, score in [("first-label", -magnitude), ("second-label", magnitude)]
        )
    )
    rules = json.dumps([["first-label", "0.25"], ["second-label", "0.75"]])
    output = tmp_path / "calibration.json"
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
                rules,
                "--out",
                str(output),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "pearson=1.000000" in stdout
    saved = output.read_text()
    assert stdout.partition("\n{")[2] == saved[1:]
    # The two published row errors average to magnitude minus a quarter.
    assert Fraction(_strict(saved)["mae"]) == Fraction(str(magnitude)) - Fraction(1, 4)


def test_calibration_handles_subnormal_correlation_and_oversized_mean_error() -> None:
    assert pearson([0.0, 5e-324], [1e308, -1e308]) == -1.0
    report = calibrate([1e308, 1e308], [-1e308, -1e308])
    assert report.pearson is None
    assert _strict(render_calibration_json(report))["mae"] == 2 * int(1e308)


@pytest.mark.parametrize("candidate_score", [-1e308, 1e308])
def test_comparison_overflow_is_strict_in_reports_and_history(
    tmp_path: Path, candidate_score: float
) -> None:
    baseline = _run("baseline", [0], score=-candidate_score)
    candidate = _run("candidate", [0], score=candidate_score)
    candidate.results[0].tags.append("extreme")
    comparison = compare_runs(baseline, candidate, n_boot=1)
    sign = "-Infinity" if candidate_score < 0 else "Infinity"
    fields = ("mean_diff", "ci_low", "ci_high")
    report = tmp_path / "compare.json"
    report.write_text(render_json(comparison), encoding="utf-8")
    payload = _strict(report.read_text())
    assert [payload[field] for field in fields] == [sign] * 3
    assert [payload["slices"][0][field] for field in fields] == [sign] * 3
    assert payload["per_case"][0]["diff"] == sign
    reloaded = load_comparison(report)
    assert reloaded.mean_diff == comparison.mean_diff
    assert reloaded.ci_low == comparison.ci_low
    assert reloaded.ci_high == comparison.ci_high

    path = tmp_path / "history.jsonl"
    append_history(
        make_compare_record(
            comparison,
            provider="mock",
            model="m",
            baseline_template="{input}",
            candidate_template="{input}",
            gate_passed=False,
        ),
        path,
    )
    text = path.read_text()
    assert [_strict(text)["metrics"][field] for field in fields] == [sign] * 3
    for history in (text, text.replace(f'"{sign}"', sign)):
        path.write_text(history)
        records, notes = load_history(path)
        assert notes == []
        assert [records[0]["metrics"][field] for field in fields] == [float(sign)] * 3
        assert math.isinf(records[0]["metrics"]["mean_diff"])


def test_generated_latency_totals_round_trip_under_the_integer_digit_limit(tmp_path: Path) -> None:
    get_limit = getattr(sys, "get_int_max_str_digits", lambda: 0)
    limit = get_limit()
    if not limit:
        pytest.skip("integer string conversion limit is disabled")
    large = 6 * 10 ** (limit - 1)
    baseline, candidate = _run("baseline", [large, large]), _run("candidate", [large, large])
    run_file = tmp_path / "run.json"
    run_file.write_text(render_run_json(candidate), encoding="utf-8")
    assert _strict(run_file.read_text())["total_latency_ms"] == 2 * large
    loaded_run = load_run_report(run_file)
    assert [row.latency_ms for row in loaded_run.results] == [large, large]
    assert _strict(render_run_json(loaded_run))["total_latency_ms"] == 2 * large

    report = tmp_path / "compare.json"
    report.write_text(render_json(compare_runs(baseline, candidate, n_boot=1)), encoding="utf-8")
    assert _strict(report.read_text())["candidate"]["total_latency_ms"] == 2 * large
    loaded_comparison = load_comparison(report)
    assert [row.latency_ms for row in loaded_comparison.baseline.results] == [large, large]
    assert _strict(render_json(loaded_comparison))["candidate"]["total_latency_ms"] == 2 * large
