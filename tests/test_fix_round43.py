"""Exact finite latency and cost at the binary64 overflow boundary."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from helpers import case_result
from promptregress import cli
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import (
    append_history,
    load_history,
    make_compare_record,
    make_run_record,
)
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.models import RunResult
from promptregress.pareto import (
    format_pareto,
    load_variant_file,
    pareto_frontier,
    pareto_to_dict,
    point_from_run,
    render_pareto_json,
)
from promptregress.pricing import ModelPrice, estimate_cost, load_pricing
from promptregress.report import (
    format_text,
    render_html,
    render_json,
    render_markdown,
    render_run_json,
)
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs

HUGE = 10**309


def _run(*latencies: int | float, name: str = "probe") -> RunResult:
    return RunResult(
        "suite",
        name,
        [
            replace(case_result(str(index), 1.0, True), latency_ms=latency)
            for index, latency in enumerate(latencies)
        ],
    )


def _json(text: str) -> dict:
    def reject(token: str) -> None:
        raise AssertionError(f"unexpected JSON constant {token}")

    return json.loads(text, parse_float=Decimal, parse_constant=reject)


def _record(run: RunResult) -> dict:
    return make_run_record(run, provider="mock", model="m", template="{input}")


def _compare_record(baseline: RunResult, candidate: RunResult) -> dict:
    return make_compare_record(
        compare_runs(baseline, candidate, n_boot=1),
        provider="mock",
        model="m",
        baseline_template="{input}",
        candidate_template="{input}",
        gate_passed=True,
    )


def test_fractional_oversized_p95_is_exact_in_reports_history_and_gate(tmp_path: Path) -> None:
    run = _run(1, HUGE)
    baseline = _run(1, 1)
    comparison = compare_runs(baseline, run, n_boot=1)
    exact_p95 = Fraction(19 * HUGE + 1, 20)
    equal = Decimal(f"{19 * (HUGE // 20)}.05")
    below = Decimal(f"{19 * (HUGE // 20) - 1}.05")
    assert run.p95_latency_ms == exact_p95 == equal
    assert evaluate_run_budgets(run, max_p95_latency_ms=HUGE).passed
    assert evaluate_run_budgets(run, max_p95_latency_ms=Decimal("1e309")).passed
    assert evaluate_run_budgets(run, max_p95_latency_ms=equal).passed
    assert not evaluate_run_budgets(run, max_p95_latency_ms=below).passed
    assert not evaluate_run_budgets(run, max_p95_latency_ms=1e308).passed
    assert evaluate_gate(comparison, max_p95_latency_ms=equal).passed
    assert not evaluate_gate(comparison, max_p95_latency_ms=below).passed

    for payload in (_json(render_run_json(run)), _json(render_json(comparison))["candidate"]):
        assert payload["total_latency_ms"] == HUGE + 1
        assert payload["mean_latency_ms"] == Fraction(HUGE + 1, 2)
        assert payload["p95_latency_ms"] == exact_p95

    path = tmp_path / "history.jsonl"
    for record in (_record(run), _compare_record(baseline, run)):
        append_history(record, path)
    records, notes = load_history(path)
    assert notes == []
    for record in records:
        assert record["metrics"]["mean_latency_ms"] == Fraction(HUGE + 1, 2)
        assert record["metrics"]["p95_latency_ms"] == exact_p95
    assert len(records) == len(path.read_bytes().splitlines()) == 2


def test_oversized_integral_mean_keeps_the_last_digit() -> None:
    run = _run(1, HUGE, HUGE)
    comparison = compare_runs(_run(1, 1, 1), run, n_boot=1)
    expected = (2 * HUGE + 1) // 3
    for payload in (_json(render_run_json(run)), _json(render_json(comparison))["candidate"]):
        assert payload["mean_latency_ms"] == expected
        assert 3 * payload["mean_latency_ms"] == payload["total_latency_ms"]
        assert payload["p95_latency_ms"] == HUGE


def test_fractional_p95_just_above_float_range_keeps_the_fraction(tmp_path: Path) -> None:
    limit = int(sys.float_info.max)
    run = _run(limit, limit + 1)
    exact = Fraction(limit) + Fraction(19, 20)
    assert float(exact) == sys.float_info.max
    assert _json(render_run_json(run))["p95_latency_ms"] == exact
    assert not evaluate_run_budgets(run, max_p95_latency_ms=limit).passed
    path = tmp_path / "history.jsonl"
    append_history(_record(run), path)
    records, notes = load_history(path)
    assert not notes
    assert records[0]["metrics"]["p95_latency_ms"] == exact


@pytest.mark.parametrize(
    ("latencies", "p95"),
    [
        ((0, 1, HUGE), Fraction(9 * HUGE + 1, 10)),
        ((HUGE, HUGE, HUGE + 1), Fraction(HUGE) + Fraction(9, 10)),
    ],
)
def test_repeating_oversized_mean_exports_and_p95_stays_exact(
    latencies: tuple[int, ...], p95: Fraction
) -> None:
    run = _run(*latencies)
    baseline = _run(1, 1, 1)
    comparison = compare_runs(baseline, run, n_boot=1)
    exact_mean = Fraction(sum(latencies), len(latencies))
    assert run.mean_latency_ms == exact_mean
    assert run.p95_latency_ms == p95
    verdict = evaluate_gate(comparison)
    payload = _json(render_run_json(run))
    mean = payload["mean_latency_ms"]
    assert mean.is_finite()
    assert abs(Fraction(mean) / exact_mean - 1) < Fraction(1, 10**33)
    for metrics in (
        _json(render_json(comparison, verdict))["candidate"],
        _record(run)["metrics"],
        _compare_record(baseline, run)["metrics"],
    ):
        assert metrics["mean_latency_ms"] == mean
        assert metrics["p95_latency_ms"] == p95
    displayed = f"{mean:.6f}"
    if Decimal(displayed) != mean:
        displayed = str(mean)
    for render in (render_markdown, render_html, format_text):
        assert displayed in render(comparison, verdict)


def test_huge_integer_latency_renders_in_text_and_html() -> None:
    comparison = compare_runs(_run(1, name="baseline"), _run(HUGE, name="candidate"), n_boot=1)
    verdict = evaluate_gate(comparison)
    fixed = f"{HUGE}.000000"
    assert f"candidate_mean_latency_ms={fixed}" in format_text(comparison)
    assert f"| candidate | {fixed} | {fixed} |" in render_markdown(comparison, verdict)
    assert f'<td class="num">{fixed}</td>' in render_html(comparison, verdict)


def _mock_cli_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *latencies: int
) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps({"name": "suite", "cases": [{"id": "0", "input": "ok", "reference": "ok"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "run_suite", lambda *args, **kwargs: _run(*latencies))
    return suite, tmp_path / "run.json"


@pytest.mark.parametrize("difference", [0, 1])
def test_cli_run_saves_report_and_history_with_gate_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    difference: int,
) -> None:
    suite, output = _mock_cli_run(monkeypatch, tmp_path, HUGE)
    code = cli.main(
        [
            "run",
            str(suite),
            "--provider",
            "mock",
            "--config-name",
            "probe",
            "--out",
            str(output),
            "--max-p95-latency-ms",
            str(HUGE - difference),
        ]
    )
    captured = capsys.readouterr()
    assert code == difference
    assert captured.err == ""
    assert f"mean_latency_ms={HUGE}.000000" in captured.out
    assert ("FAIL latency:" if difference else "PASS latency:") in captured.out
    assert _json(output.read_text())["mean_latency_ms"] == HUGE
    records, notes = load_history()
    assert not notes
    (record,) = records
    assert record["metrics"]["mean_latency_ms"] == record["metrics"]["p95_latency_ms"] == HUGE


def test_cli_saves_report_and_history_for_repeating_oversized_mean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite, output = _mock_cli_run(monkeypatch, tmp_path, HUGE, HUGE, HUGE + 1)
    args = ["run", str(suite), "--provider", "mock", "--config-name", "probe", "--out", str(output)]
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    mean = _json(output.read_text())["mean_latency_ms"]
    assert captured.err == ""
    assert f"mean_latency_ms={mean:.6f}" in captured.out

    junit = tmp_path / "comparison.xml"
    args = [
        "compare",
        str(suite),
        "--provider",
        "mock",
        "--baseline-template",
        "{input}",
        "--candidate-template",
        "{input}",
        "--junit-xml",
        str(junit),
    ]
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert f"candidate_mean_latency_ms={mean:.6f}" in captured.out
    assert ElementTree.parse(junit).getroot().tag == "testsuites"
    records, notes = load_history()
    assert notes == []
    assert [record["command"] for record in records] == ["run", "compare"]
    assert [record["metrics"]["mean_latency_ms"] for record in records] == [mean, mean]


def test_pareto_distinguishes_adjacent_oversized_means_from_runs_and_reports(
    tmp_path: Path,
) -> None:
    points = []
    for name, latency in (("slow", HUGE + 1), ("fast", HUGE)):
        run = _run(latency, name=name)
        point = point_from_run(run, source=name)
        assert point.latency_ms == point.exact_latency_ms == latency
        path = tmp_path / f"{name}.json"
        path.write_text(render_run_json(run), encoding="utf-8")
        (loaded,) = load_variant_file(path)
        assert loaded.latency_ms == point.latency_ms
        points.append(loaded)

    report = pareto_frontier(points)
    fast, slow = report.rows
    assert (fast.name, fast.on_frontier) == ("fast", True)
    assert (slow.name, slow.dominated_by) == ("slow", "fast")
    assert f"{HUGE + 1}.000000" in format_pareto(report)
    variants = _json(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert [row["latency_ms"] for row in variants] == [HUGE, HUGE + 1]


def test_oversized_cost_is_known_and_survives_report_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    path.write_text('{"m": {"prompt_per_1k": 1e308, "completion_per_1k": 0}}', encoding="utf-8")
    usage = _run(1)
    usage = replace(usage, results=[replace(usage.results[0], prompt_tokens=2000)])
    prices = load_pricing(path)
    cost = estimate_cost(usage, "m", prices)
    expected = 2 * 10**308
    assert cost.usd == cost.exact_usd == cost.decimal_usd == expected
    assert cost.note is None
    priced = replace(usage, cost=cost)
    assert evaluate_run_budgets(priced, max_cost_usd=expected).passed
    assert evaluate_run_budgets(priced, max_cost_usd=Decimal("2e308")).passed
    assert evaluate_run_budgets(priced, max_cost_usd=Decimal("1e309")).passed
    assert not evaluate_run_budgets(priced, max_cost_usd=Decimal(expected - 1)).passed
    assert not evaluate_run_budgets(priced, max_cost_usd=1e308).passed

    base = _run(1, name="base")
    free = replace(base, cost=estimate_cost(base, "m", prices))
    comparison = compare_runs(free, priced, n_boot=1)
    assert evaluate_gate(comparison, max_cost_usd=Decimal(expected)).passed
    path.write_text(render_run_json(priced), encoding="utf-8")
    assert load_run_report(path).cost == cost
    report = render_json(comparison)
    assert _json(report)["cost"]["delta_usd"] == expected
    path.write_text(report, encoding="utf-8")
    assert load_comparison(path).candidate.cost == cost
    row = pareto_frontier([point_from_run(priced, source="priced")]).rows[0]
    assert row.cost == expected

    unknown = estimate_cost(usage, "missing", prices)
    invalid = estimate_cost(usage, "m", {"m": ModelPrice(math.inf, 0)})
    for estimate in (unknown, invalid):
        assert estimate.usd is estimate.exact_usd is None
        assert not evaluate_run_budgets(
            replace(usage, cost=estimate), max_cost_usd=Decimal("1e309")
        ).passed


def test_junit_expands_oversized_seconds_and_clamps_invalid_times() -> None:
    run = _run(10**312 + 1, -(10**312), math.inf, math.nan, -0.0, 1000)
    suite = ElementTree.fromstring(render_junit_xml([run])).find("testsuite")
    assert suite is not None
    times = [case.attrib["time"] for case in suite.findall("testcase")]
    assert times == [f"{HUGE}.001000", *["0.000000"] * 4, "1.000000"]
    assert suite.attrib["time"] == f"{HUGE + 1}.001000"


def test_junit_suite_preserves_overflow_after_summing_in_range_case_seconds() -> None:
    run = _run(10**311, 10**311)
    suite = ElementTree.fromstring(render_junit_xml([run])).find("testsuite")
    assert suite is not None
    assert [case.attrib["time"] for case in suite.findall("testcase")] == [f"{10**308}.000000"] * 2
    assert suite.attrib["time"] == f"{2 * 10**308}.000000"


def test_actual_nonfinite_latency_still_fails_budget_and_json() -> None:
    run = _run(1, math.inf)
    verdict = evaluate_run_budgets(run, max_p95_latency_ms=HUGE)
    assert not verdict.passed
    assert "latency is invalid" in verdict.reasons[0]
    with pytest.raises(ValueError, match="non-finite case latency"):
        render_run_json(run)
    with pytest.raises(ValueError, match="non-finite case latency"):
        render_json(compare_runs(_run(1, 1), run, n_boot=1))
