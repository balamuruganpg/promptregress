"""Regressions from the round-31 verification report."""

import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.cli import main
from promptregress.gate import evaluate_gate
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import CaseResult, RunResult
from promptregress.power import load_report_effect
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import paired_bootstrap_ci

SUITE_JSON = '{"name":"probe","cases":[{"id":"x","input":"x","reference":"x"}]}'
INT_DIGIT_LIMIT = getattr(sys, "get_int_max_str_digits", lambda: 0)()


@pytest.mark.parametrize("command", ["history", "trend", "changepoint"])
def test_history_commands_reject_duplicate_members(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "duplicate-history.jsonl"
    row = '{"timestamp":"t","command":"run","suite":"probe","metrics":{"mean_score":0}}\n'
    duplicate = row.replace('"mean_score":0', '"mean_score":0,"mean_score":1')
    path.write_text(row + duplicate + row * 3 + row.replace(":0", ":1") * 4, encoding="utf-8")
    out = tmp_path / "trend.html"
    operands = ["probe", "--out", str(out)] if command == "trend" else []

    assert main([command, *operands, "--file", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {path}:2: invalid JSON: duplicate key 'mean_score'\n"
    assert not out.exists()


def test_shorthand_power_with_large_finite_diffs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "diff.json"
    path.write_text('{"per_case":[{"diff":1e308},{"diff":8e307}]}', encoding="utf-8")

    diffs, dz = load_report_effect(path)
    assert diffs == [1e308, 8e307]
    assert dz == pytest.approx(6.363961030678927)
    assert main(["power", "--from-report", str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "observed_dz=6.363961" in captured.out


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_bootstrap_means_stay_finite_in_original_units(method: str) -> None:
    assert paired_bootstrap_ci([1e308, 8e307], n_boot=10, method=method) == (8e307, 1e308)
    small = [-1.0, 0.8, 1.0]
    expected = tuple(bound * 1e308 for bound in paired_bootstrap_ci(small, method=method))
    assert paired_bootstrap_ci([value * 1e308 for value in small], method=method) == pytest.approx(
        expected
    )


def test_changepoint_permutation_p_value_ignores_common_offset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    high = 1e308
    low = math.nextafter(high, 0.0)
    values = [high] * 4 + [low] * 4
    path = tmp_path / "scores.jsonl"
    for offset in (0.0, low):
        # Publish the exact binary64 observations used in this translation test.
        rows = ({"metrics": {"mean_score": Decimal.from_float(value - offset)}} for value in values)
        path.write_text("".join(_dumps_with_decimals(row) + "\n" for row in rows), encoding="utf-8")

        assert main(["changepoint", "--file", str(path), "--permutations", "99", "--json"]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        result = json.loads(captured.out)
        assert result["change_index"] == 4
        assert result["before_mean"] == high - offset
        assert result["after_mean"] == low - offset
        assert result["mean_shift"] == low - high
        assert result["statistic"] == (high - low) * math.sqrt(2.0)
        assert result["p_value"] == 0.07


@pytest.mark.parametrize(("candidate", "passed"), [("{input}", True), ("different", False)])
def test_comparison_round_trip_preserves_drift_and_gate(
    candidate: str,
    passed: bool,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(SUITE_JSON, encoding="utf-8")
    path = tmp_path / "comparison.json"
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert main(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-template",
            "{input}",
            "--candidate-template",
            candidate,
            "--max-regression",
            "1",
            "--max-mean-drift",
            "0",
            "--report-json",
            str(path),
            "--no-history",
        ]
    ) == int(not passed)
    assert capsys.readouterr().err == ""

    saved = json.loads(path.read_bytes())
    assert saved["gate"]["passed"] is passed
    report = load_comparison(path)
    assert report.drift is not None
    assert report.drift.mean_drift == saved["drift"]["mean_drift"]
    verdict = evaluate_gate(report, max_regression=1, max_mean_drift=0)
    assert verdict.passed is passed
    assert list(verdict.reasons) == saved["gate"]["reasons"]
    rewritten = tmp_path / "rewritten.json"
    write_json(report, rewritten, verdict)
    reloaded = json.loads(rewritten.read_bytes())
    assert reloaded["drift"] == saved["drift"]
    assert reloaded["gate"] == saved["gate"]


@pytest.mark.parametrize(("field", "digits"), [("ignored", INT_DIGIT_LIMIT), ("timeout", 308)])
def test_matrix_reports_file_field_and_line_for_oversized_integer(
    field: str, digits: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if digits == 0:
        pytest.skip("integer digit limit is disabled")
    suite = tmp_path / "suite.json"
    suite.write_text(SUITE_JSON, encoding="utf-8")
    matrix = tmp_path / "matrix.yaml"
    config = (
        'a: {provider: echo, template: "{input}"}\n'
        'b: {provider: echo, template: "{input}", ' + field + ": DIGITS}\n"
    )
    args = ["matrix", str(suite), str(matrix)]
    matrix.write_text(config.replace("DIGITS", "9" * (digits + 1)), encoding="utf-8")
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{matrix}:2:" in captured.err
    assert f"field {field!r}" in captured.err

    matrix.write_text(config.replace("DIGITS", "9" * digits), encoding="utf-8")
    assert main(args) == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("latencies", "case_times", "suite_time"),
    [
        ([10**309], [1e306], 1e306),
        ([1e308, 1e308], [1e305, 1e305], 2e305),
        ([-(10**309), 1000], [0.0, 1.0], 1.0),
    ],
)
def test_junit_converts_and_clamps_latencies_before_aggregation(
    latencies: list[float], case_times: list[float], suite_time: float
) -> None:
    cases = [
        CaseResult(case_id=str(index), score=1, scores={}, passed=True, output="x", latency_ms=ms)
        for index, ms in enumerate(latencies)
    ]
    xml = ElementTree.fromstring(render_junit_xml([RunResult("probe", "api", cases)]))
    suite = xml.find("testsuite")
    assert suite is not None
    assert float(suite.attrib["time"]) == pytest.approx(suite_time)
    assert [float(case.attrib["time"]) for case in suite.findall("testcase")] == pytest.approx(
        case_times
    )


@pytest.mark.skipif(not INT_DIGIT_LIMIT, reason="integer digit limit is disabled")
@pytest.mark.parametrize(
    ("case_field", "total_field"),
    [
        ("prompt_tokens", "total_prompt_tokens"),
        ("completion_tokens", "total_completion_tokens"),
        ("total_tokens", "total_tokens"),
    ],
)
def test_run_loader_rejects_token_totals_that_cannot_round_trip(
    case_field: str, total_field: str, tmp_path: Path
) -> None:
    path = tmp_path / "tokens.json"
    rows = [f'{{"case_id":"{i}","score":1,"passed":true,"{case_field}":DIGITS}}' for i in range(2)]
    report = '{"config_name":"r","results":[' + ",".join(rows) + "]}"
    path.write_text(report.replace("DIGITS", "9" * INT_DIGIT_LIMIT), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{total_field} exceeds the JSON integer digit limit"):
        load_run_report(path)

    path.write_text(report.replace("DIGITS", "1" * INT_DIGIT_LIMIT), encoding="utf-8")
    run = load_run_report(path)
    out = tmp_path / "tokens-out.json"
    write_run_json(run, out)
    total = json.loads(out.read_bytes())[total_field]
    assert total == 2 * int("1" * INT_DIGIT_LIMIT)
    assert load_run_report(out) == run
