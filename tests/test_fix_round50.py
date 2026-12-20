"""Regression coverage for the nine findings in review 50."""

import json
import math
import re
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import (
    calibrate,
    format_calibration,
    judge_agreement_for_run,
    render_calibration_json,
)
from promptregress.cli import main
from promptregress.conformal import evaluate_threshold, format_conformal
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import append_history, load_history, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.providers import MockProvider
from promptregress.report import comparison_to_dict, render_html, render_run_json, run_to_dict
from promptregress.runner import run_suite
from promptregress.stats import compare_runs


def _run(name: str, *latencies: int | float | Decimal) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _numbers(text: str) -> dict:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


def _junit_times(run: RunResult) -> tuple[str | None, str | None]:
    root = ElementTree.fromstring(render_junit_xml([run]))
    suite, case = root.find("testsuite"), root.find(".//testcase")
    assert suite is not None and case is not None
    return suite.get("time"), case.get("time")


@pytest.mark.parametrize(
    "latencies,expected",
    [
        ((2**52, 0.25), ("4503599627370496.25", "2251799813685248.125", "4278419646001971.2125")),
        ((2**52 - 1, 2**52), ("9007199254740991", "4503599627370495.5", "4503599627370495.95")),
        ((1, 2), ("3", "1.5", "1.95")),
    ],
)
def test_default_latency_dicts_preserve_exact_aggregates_below_float_cutoff(
    latencies: tuple[int | float, ...], expected: tuple[str, ...]
) -> None:
    candidate = _run("b", *latencies)
    comparison = compare_runs(_run("a", 0, 0), candidate, n_boot=1)
    keys = ("total_latency_ms", "mean_latency_ms", "p95_latency_ms")
    for payload in (
        run_to_dict(candidate),
        comparison_to_dict(comparison, evaluate_gate(comparison))["candidate"],
        _numbers(render_run_json(candidate)),
    ):
        assert tuple(Fraction(payload[key]) for key in keys) == tuple(map(Fraction, expected))
        cut = Decimal(str(payload["p95_latency_ms"]))
        assert evaluate_run_budgets(candidate, max_p95_latency_ms=cut).passed
        assert evaluate_gate(comparison, max_p95_latency_ms=cut).passed


def test_history_latency_fields_restore_exact_values_for_equivalent_json_tokens(
    tmp_path: Path,
) -> None:
    history = tmp_path / "history.jsonl"
    run = _run("b", 10**23)
    append_history(make_run_record(run, provider="mock", model="mock", template="{input}"), history)
    original = history.read_text(encoding="utf-8")
    tokens = [
        "1e+23",
        "100000000000000000000000",
        "100000000000000000000000.0",
        "1e23",
        "100000000000000000000000e+0",
    ]
    for token in (None, *tokens):
        text = original
        if token is not None:
            text = re.sub(r'("(?:mean|p95)_latency_ms":\s*)[^,}]+', rf"\g<1>{token}", text)
        history.write_text(text, encoding="utf-8")
        records, notes = load_history(history)
        assert notes == []
        metrics = records[0]["metrics"]
        assert Fraction(metrics["mean_latency_ms"]) == Fraction(metrics["p95_latency_ms"]) == 10**23


def test_html_case_latency_matches_exact_export_and_summary() -> None:
    candidate = _run("b", 1e23)
    comparison = compare_runs(_run("a", 0), candidate, n_boot=1)
    html = render_html(comparison, evaluate_gate(comparison))
    payload = _numbers(render_run_json(candidate))
    exact = Decimal.from_float(1e23)
    assert payload["results"][0]["latency_ms"] == exact
    assert list(map(Decimal, re.findall(r'data-latency="([^"]+)"', html))) == [exact]
    case_group = re.search(r'<tbody class="case" .*?</tbody>', html, re.S)
    assert case_group is not None and f'<td class="num">{exact:.6f}</td>' in case_group.group()
    summary_rows = re.findall(r"<tr><td>b</td>(.*?)</tr>", html)
    assert Decimal(re.findall(r">([^<>]+)</td>", summary_rows[0])[-1]) == exact
    assert list(map(Decimal, re.findall(r">([^<>]+)</td>", summary_rows[1])[:2])) == [exact] * 2


@pytest.mark.parametrize("exact_costs", [False, True])
@pytest.mark.parametrize("difference", [str(2**53 + 1), "0.1"])
def test_cost_delta_matches_the_published_oversized_amounts(
    exact_costs: bool, difference: str
) -> None:
    a = Decimal(10**309)
    # Construct the full decimal outside the default Decimal context precision.
    b = Decimal(f"{a:f}.1") if difference == "0.1" else Decimal(10**309 + int(difference))
    baseline = replace(_run("a", 1), cost=CostEstimate("m", a, exact_usd=a))
    candidate = replace(_run("b", 1), cost=CostEstimate("m", b, exact_usd=b))
    comparison = compare_runs(baseline, candidate, n_boot=1)
    payload = comparison_to_dict(comparison, evaluate_gate(comparison), exact_costs=exact_costs)
    costs = payload["cost"]
    published_delta = Fraction(costs["candidate"]["usd"]) - Fraction(costs["baseline"]["usd"])
    assert Fraction(costs["delta_usd"]) == published_delta == Fraction(difference)


@pytest.mark.parametrize(
    "latency,seconds",
    [(0.0025, "0.000003"), (0.0055, "0.000005"), (0.0075, "0.000007"), (0.0095, "0.000009")],
)
def test_default_dictionary_json_preserves_junit_half_even_time(
    tmp_path: Path, latency: float, seconds: str
) -> None:
    run = _run("b", latency)
    file = tmp_path / "run.json"
    for text in (
        json.dumps(run_to_dict(run, exact_latency=False)),
        _dumps_with_decimals(run_to_dict(run)),
        render_run_json(run),
    ):
        file.write_text(text, encoding="utf-8")
        restored = load_run_report(file)
        assert Fraction(restored.results[0].latency_ms) == Fraction(latency)
        assert _junit_times(restored) == _junit_times(run) == (seconds, seconds)


@pytest.mark.parametrize(
    "kind,token,floor",
    [("llm_judge", "0.49999999999999999", 0.5), ("contains", "0.99899999999999999", 0.999)],
)
def test_run_report_preserves_below_floor_junit_assertion(
    tmp_path: Path, kind: str, token: str, floor: float
) -> None:
    path = tmp_path / "run.json"
    path.write_text(
        '{"suite_name":"s","config_name":"r","results":['
        '{"case_id":"x","score":'
        + token
        + ',"scores":{"'
        + kind
        + '":'
        + token
        + '},"passed":false,"latency_ms":1}]}',
        encoding="utf-8",
    )
    run = load_run_report(path)
    assert run.results[0].scores[kind] < floor
    failure = ElementTree.fromstring(render_junit_xml([run])).find(".//failure")
    assert failure is not None and f"{kind}=" in failure.get("message", "")


def test_large_terminating_calibration_mae_matches_rows(tmp_path: Path) -> None:
    direct = calibrate([1.0, 0.0], [10**16, 10**16])
    labels, output = tmp_path / "labels.jsonl", tmp_path / "calibration.json"
    labels.write_text(
        '{"input":"first","output":"ok","human_score":10000000000000000}\n'
        '{"input":"second","output":"ok","human_score":10000000000000000}\n',
        encoding="utf-8",
    )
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
                '[["first","1"],["second","0"]]',
                "--out",
                str(output),
            ]
        )
        == 0
    )
    for text in (render_calibration_json(direct), output.read_text(encoding="utf-8")):
        data = _numbers(text)
        expected = sum(
            abs(Fraction(row["human_score"]) - Fraction(row["judge_score"])) for row in data["rows"]
        ) / int(data["n"])
        assert Fraction(data["mae"]) == expected == Fraction("9999999999999999.5")


@pytest.mark.parametrize("second,passes", [("0.5", False), ("0.50000000000000001", True)])
def test_multi_sample_ensemble_preserves_judge_mean_decision(second: str, passes: bool) -> None:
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
                        {
                            "provider": "mock",
                            "model": "A",
                            "mock_default": second,
                            "mock_rules": [["\nOutput: first\n", "0.49999999999999999"]],
                        },
                        {"provider": "mock", "model": "B", "mock_default": "0.5"},
                    ],
                },
            )
        ],
    )
    provider = MockProvider(rules=[("p", ["first", "second"])], vary=True)
    result = run_suite(Suite("s", [case]), provider, "r", samples=2)
    row = result.results[0]
    assert row.sample_outputs == ["first", "second"]
    assert row.passed == passes
    expected = 0.5 if passes else math.nextafter(0.5, 0.0)
    assert row.judge_scores == (("mock/A", expected), ("mock/B", 0.5))
    agreement = judge_agreement_for_run(result, "candidate")
    assert agreement is not None
    assert agreement.fleiss_kappa == (1.0 if passes else -1.0)
    mean_a = (Fraction("0.49999999999999999") + Fraction(second)) / 2
    assert agreement.mean_pairwise_abs == float(abs(mean_a - Fraction(1, 2)))


def test_printed_nonterminating_conformal_error_replays_threshold() -> None:
    report = calibrate([0.1, 0.2, 0.3], [0, 0, 0], conformal_alpha=0.5)
    assert report.conformal is not None
    fields = dict(line.split("=", 1) for line in format_conformal(report.conformal)[1:])
    data = json.loads(render_calibration_json(report))
    table = format_calibration(report)
    scores = [Decimal(line.split("|")[2]) for line in table.splitlines() if line.startswith("| 0.")]
    assert len(scores) == 3
    replay = evaluate_threshold(scores, [0, 0, 0], Decimal(fields["threshold"]))
    assert float(fields["empirical_error"]) == data["conformal"]["empirical_error_rate"]
    assert replay.false_pass_rate == float(fields["empirical_error"]) == 2 / 3
