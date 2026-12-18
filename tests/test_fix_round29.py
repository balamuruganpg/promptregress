"""Regressions from the round-33 verification report."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.cli import main
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import CaseResult, RunResult
from promptregress.pricing import ModelPrice, estimate_cost
from promptregress.report import write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs, paired_bootstrap_ci

INT_DIGIT_LIMIT = getattr(sys, "get_int_max_str_digits", lambda: 0)()


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "probe",
        name,
        [
            CaseResult(str(index), "", {}, score, True, 0.0, tags=["probe"])
            for index, score in enumerate(scores)
        ],
    )


@pytest.mark.parametrize("steps", [(0, 1, 2, 3, 5), (0, 0, 0, 1)])
def test_bca_interval_and_jackknife_survive_translation(steps: tuple[int, ...]) -> None:
    offset = 1e308
    step = math.ulp(offset)
    baseline = _run("baseline", [0.0] * len(steps))
    centered = [index * step for index in steps]
    original = compare_runs(baseline, _run("original", centered), n_boot=257, ci_method="bca")
    translated = compare_runs(
        baseline,
        _run("translated", [offset + value for value in centered]),
        n_boot=257,
        ci_method="bca",
    )

    if len(steps) == 5:
        assert (original.ci_low / step, original.ci_high / step) == pytest.approx((1.0, 3.8))
        assert ((translated.ci_low - offset) / step, (translated.ci_high - offset) / step) == (
            1.0,
            4.0,
        )
    assert original.details == translated.details == []
    assert (translated.ci_low, translated.ci_high) == (
        offset + original.ci_low,
        offset + original.ci_high,
    )


def test_junit_sums_integer_latencies_before_converting_to_seconds() -> None:
    peak = int(sys.float_info.max)
    step = int(math.ulp(sys.float_info.max))
    a = (peak // 2 + step // 4) * 1000
    b = a - 1
    for latencies in ((a - 1, b), (a, b)):
        cases = [
            CaseResult(str(index), "", {}, 1, True, latency)
            for index, latency in enumerate(latencies)
        ]
        suite = ElementTree.fromstring(render_junit_xml([RunResult("probe", "api", cases)]))[0]
        assert [float(case.attrib["time"]) for case in suite] == [
            latency / 1000 for latency in latencies
        ]
        assert float(suite.attrib["time"]) == sum(latencies) / 1000 == sys.float_info.max


@pytest.mark.parametrize("translate", [False, True])
def test_changepoint_rounds_the_exact_subnormal_statistic(
    translate: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "change.jsonl"
    step = math.ulp(0.0)
    offset = -step if translate else 0.0
    scores = [0.0] * 6 + [step, 0.0]
    path.write_text(
        "".join(
            _dumps_with_decimals({"metrics": {"mean_score": Decimal.from_float(score + offset)}})
            + "\n"
            for score in scores
        ),
        encoding="utf-8",
    )

    assert (
        main(
            ["changepoint", "--file", str(path), "--seed", "29", "--permutations", "127", "--json"]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["change_index"] == 6
    assert result["p_value"] == 0.5390625
    assert result["mean_shift"] == 0.0
    assert result["statistic"] == step


@pytest.mark.parametrize("saved_mean", [0.0, 2.5])
def test_saved_drift_mean_cannot_override_per_case_evidence(
    saved_mean: float, tmp_path: Path
) -> None:
    path = tmp_path / "drift.json"
    run = {"config_name": "probe", "results": [{"case_id": "x", "score": 1, "passed": True}]}
    rows = [{"case_id": "x", "drift": 1.0}]
    for value in (1.0, saved_mean):
        drift = {
            "embedder": "hash",
            "mean_drift": value,
            "max_drift": 1.0,
            "per_case": rows,
            "top": rows,
        }
        path.write_text(
            json.dumps({"baseline": run, "candidate": run, "drift": drift}), encoding="utf-8"
        )

        comparison = load_comparison(path)
        assert comparison.drift is not None
        assert comparison.drift.mean_drift == 1.0
        assert not evaluate_gate(comparison, max_mean_drift=0).passed
        assert evaluate_gate(comparison, max_mean_drift=1).passed


def _write_run(path: Path, **columns: list[float] | list[int]) -> None:
    rows = [
        dict(case_id=str(index), score=1, passed=True, **dict(zip(columns, values, strict=True)))
        for index, values in enumerate(zip(*columns.values(), strict=True))
    ]
    path.write_text(json.dumps({"config_name": "probe", "results": rows}), encoding="utf-8")


def test_latency_totals_round_trip_independently_of_case_order(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    output = tmp_path / "latency-out.json"
    for latencies in ([1e308, -1e308, 1e308], [1e308, 1e308, -1e308]):
        _write_run(path, latency_ms=latencies)
        run = load_run_report(path)
        assert run.total_latency_ms == 1e308
        assert run.mean_latency_ms == Fraction(10**308, 3)
        write_run_json(run, output)
        saved = json.loads(output.read_bytes(), parse_float=Decimal)
        assert saved["total_latency_ms"] == 10**308
        assert float(saved["mean_latency_ms"]) == float(run.mean_latency_ms)
        assert load_run_report(output) == run


def test_latency_mean_is_finite_even_when_total_overflows(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    _write_run(path, latency_ms=[1e308, 1e308])
    run = load_run_report(path)

    assert run.total_latency_ms == math.inf
    assert run.mean_latency_ms == 10**308


def test_scaled_bootstrap_and_mean_round_at_the_regression_budget() -> None:
    values = [-1e308, -8e307, -1.0]
    result = compare_runs(_run("baseline", [0.0] * 3), _run("candidate", values), n_boot=1, seed=6)
    expected = -6e307
    assert paired_bootstrap_ci(sorted(values, reverse=True), n_boot=1, seed=6) == (
        expected,
        expected,
    )
    assert (result.mean_diff, result.ci_low, result.ci_high) == (expected, expected, expected)
    (slice_summary,) = result.slices
    assert (slice_summary.mean_diff, slice_summary.ci_low, slice_summary.ci_high) == (
        expected,
        expected,
        expected,
    )
    assert evaluate_gate(result, max_regression=-expected).passed


@pytest.mark.skipif(not INT_DIGIT_LIMIT, reason="integer digit limit is disabled")
@pytest.mark.parametrize("command", ["history", "trend", "changepoint"])
def test_history_distinguishes_over_limit_scores_from_unused_counts(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "history.jsonl"
    trend = tmp_path / "trend.html"
    command_args = {
        "history": [],
        "trend": ["probe", "--out", str(trend)],
        "changepoint": ["--permutations", "17", "--json"],
    }
    args = [command, *command_args[command], "--file", str(path)]
    prefix = '{"command":"run","suite":"probe","metrics":{'
    zero = prefix + '"mean_score":0}}\n'
    one = prefix + '"mean_score":1}}\n'

    def write_middle(metrics: str) -> None:
        path.write_text(zero * 4 + prefix + metrics + "}}\n" + one * 5, encoding="utf-8")

    write_middle('"mean_score":0,"total_tokens":' + "9" * (INT_DIGIT_LIMIT + 1))
    assert main(args) == 0
    captured = capsys.readouterr()
    assert captured.err.startswith(f"warning: {path}:5: invalid JSON (Exceeds the limit")
    if command == "history":
        assert len(captured.out.splitlines()) == 10
    elif command == "trend":
        assert "n=9\n" in captured.out
    else:
        assert json.loads(captured.out)["n"] == 9

    for digits in (INT_DIGIT_LIMIT, INT_DIGIT_LIMIT + 1):
        write_middle('"mean_score":' + "9" * digits)
        assert main(args) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == f"error: {path}:5: metrics.mean_score must be a finite number\n"


@pytest.mark.skipif(not INT_DIGIT_LIMIT, reason="integer digit limit is disabled")
def test_zero_rate_bills_digit_limit_usage_as_zero(tmp_path: Path) -> None:
    path = tmp_path / "billing.json"
    count = int("9" * INT_DIGIT_LIMIT)
    _write_run(path, completion_tokens=[count], total_tokens=[count])
    run = load_run_report(path)

    cost = estimate_cost(run, "m", {"m": ModelPrice(0, 0)})
    assert cost.usd == 0.0
    assert cost.note is None
    assert evaluate_run_budgets(replace(run, cost=cost), max_cost_usd=0).passed


def test_tiny_rate_keeps_cost_finite_for_tokens_outside_float_range(tmp_path: Path) -> None:
    path = tmp_path / "billing.json"
    for tokens, rate, expected_usd in ((1200, 0.25, 0.30), (10**310, 1e-300, 10_000_000.0)):
        _write_run(path, completion_tokens=[tokens], total_tokens=[tokens])
        run = load_run_report(path)

        cost = estimate_cost(run, "m", {"m": ModelPrice(0, rate)})
        assert cost.usd == expected_usd
        assert cost.note is None
        assert evaluate_run_budgets(replace(run, cost=cost), max_cost_usd=expected_usd).passed
