"""Regression tests for the twelve findings in review 45."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.audit import audit_comparison_files
from promptregress.baseline import load_baseline, save_baseline
from promptregress.cache import ResponseCache
from promptregress.calibration import calibrate, render_calibration_json
from promptregress.cli import main
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import append_history, load_history, make_compare_record, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_compare_junit
from promptregress.matrix import MatrixConfig, rank_runs, write_matrix_json
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import pareto_from_files
from promptregress.pricing import estimate_cost, load_pricing
from promptregress.providers import Completion, MockProvider, TokenUsage
from promptregress.report import render_json, render_run_json, write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.runner import run_suite
from promptregress.stats import compare_runs

_SUITE = Suite("suite", [Case("x", "p", "ok", [AssertionSpec("exact_match")])])
_LARGE_P95 = 1_000_000_000_000_000_128


def _run(
    name: str, latencies: list[int | float | Decimal], scores: list[float] | None = None
) -> RunResult:
    if scores is None:
        scores = [1.0] * len(latencies)
    return RunResult(
        "suite",
        name,
        [
            CaseResult(str(index), "ok", {}, score, score >= 0.5, latency)
            for index, (latency, score) in enumerate(zip(latencies, scores, strict=True))
        ],
    )


def _numbers(text: str) -> dict:
    def reject_constant(token: str) -> None:
        raise AssertionError(f"unexpected JSON constant {token}")

    return json.loads(text, parse_int=Decimal, parse_float=Decimal, parse_constant=reject_constant)


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        ((2**53 + 1, 0.5, Decimal("0.1"), 0), Decimal("9007199254740993.6")),
        ((0, 10**400), Decimal("1e400")),
        ((0, Decimal("1e400")), Decimal("1e400")),
    ],
)
def test_sample_aggregation_preserves_provider_latency(
    readings: tuple[int | float | Decimal, ...], expected: Decimal
) -> None:
    class MixedProvider(MockProvider):
        def complete_at(self, prompt: str, index: int) -> Completion:
            return Completion("ok", TokenUsage(0, 0, 0), readings[index])

    result = run_suite(_SUITE, MixedProvider(), "sampled", samples=len(readings))
    assert result.results[0].latency_ms == expected
    assert _numbers(render_run_json(result))["results"][0]["latency_ms"] == expected


@pytest.mark.parametrize("latency", [2**53 + 1, 10**400, Decimal("1e400")])
def test_mock_provider_preserves_explicit_latency(latency: int | Decimal) -> None:
    result = run_suite(_SUITE, MockProvider(default="ok", latency_ms=latency), "mock")
    assert result.results[0].latency_ms == latency


@pytest.mark.parametrize(
    "latencies",
    [
        [0, float(_LARGE_P95), _LARGE_P95],
        [0, _LARGE_P95, float(_LARGE_P95)],
        [0, float(_LARGE_P95), float(_LARGE_P95)],
        [float(_LARGE_P95)],
    ],
)
def test_equal_p95_endpoints_publish_an_inclusive_budget(latencies: list[int | float]) -> None:
    candidate = _run("candidate", latencies)
    comparison = compare_runs(_run("baseline", [0] * len(latencies)), candidate, n_boot=1)
    published = _numbers(render_run_json(candidate))["p95_latency_ms"]
    assert published == _numbers(render_json(comparison))["candidate"]["p95_latency_ms"]
    assert published == _LARGE_P95
    assert evaluate_run_budgets(candidate, max_p95_latency_ms=published).passed
    assert evaluate_gate(comparison, max_p95_latency_ms=published).passed
    assert not evaluate_run_budgets(candidate, max_p95_latency_ms=published - 1).passed
    assert not evaluate_gate(comparison, max_p95_latency_ms=published - 1).passed


def test_tiny_mean_latency_survives_baseline_and_history(tmp_path: Path) -> None:
    candidate = _run("tiny", [0.0, 0, Decimal("4e-399"), 0])
    baseline_file, _ = save_baseline(candidate, "tiny", tmp_path)
    payload = _numbers(baseline_file.read_text())
    assert payload["total_latency_ms"] == Decimal("4e-399")
    assert payload["mean_latency_ms"] == Decimal("1e-399")

    reloaded = load_baseline("tiny", tmp_path)
    comparison = compare_runs(_run("baseline", [0] * 4), reloaded, n_boot=1)
    assert _numbers(render_json(comparison))["candidate"]["mean_latency_ms"] == Decimal("1e-399")
    history = tmp_path / "history.jsonl"
    append_history(
        make_run_record(reloaded, provider="mock", model="m", template="{input}"), history
    )
    append_history(
        make_compare_record(
            comparison,
            provider="mock",
            model="m",
            baseline_template="{input}",
            candidate_template="{input}",
            gate_passed=True,
        ),
        history,
    )
    records, notes = load_history(history)
    assert notes == []
    assert [record["metrics"]["mean_latency_ms"] for record in records] == [Decimal("1e-399")] * 2


def test_mean_latency_stays_nonzero_when_its_decimal_expansion_repeats() -> None:
    latency = math.ulp(0.0)
    result = _run("tiny", [0.0, 0, latency])
    payload = _numbers(render_run_json(result))
    assert 0 < payload["mean_latency_ms"] < Fraction(latency)


def test_pareto_uses_exact_mean_scores_from_case_rows(tmp_path: Path) -> None:
    fast = _run("fast", [0, 0], [1.0, 0.5])
    higher = _run("higher", [1, 1], [1.0, math.nextafter(0.5, 1.0)])
    paths = [tmp_path / "fast.json", tmp_path / "higher.json"]
    for variant, path in zip([fast, higher], paths, strict=True):
        write_run_json(variant, path)

    rows = pareto_from_files(paths).rows
    assert [(row.name, row.on_frontier, row.dominated_by) for row in rows] == [
        ("higher", True, None),
        ("fast", True, None),
    ]


@pytest.mark.parametrize(
    ("rate", "tokens", "expected"),
    [("5e-324", 600, Decimal("3e-324")), ("9007199254740993", 1000, Decimal("9007199254740993"))],
)
def test_comparison_cost_delta_matches_published_costs(
    tmp_path: Path, rate: str, tokens: int, expected: Decimal
) -> None:
    pricing = tmp_path / "pricing.json"
    pricing.write_text('{"m":{"prompt_per_1k":' + rate + ',"completion_per_1k":0}}')
    prices = load_pricing(pricing)
    baseline = _run("baseline", [0])
    candidate = _run("candidate", [0])
    candidate = replace(candidate, results=[replace(candidate.results[0], prompt_tokens=tokens)])
    baseline = replace(baseline, cost=estimate_cost(baseline, "m", prices))
    candidate = replace(candidate, cost=estimate_cost(candidate, "m", prices))
    comparison = compare_runs(baseline, candidate, n_boot=1)
    cost = _numbers(render_json(comparison))["cost"]
    assert cost["candidate"]["usd"] == expected
    assert cost["delta_usd"] == cost["candidate"]["usd"] - cost["baseline"]["usd"]
    reverse_cost = _numbers(render_json(compare_runs(candidate, baseline, n_boot=1)))["cost"]
    assert reverse_cost["delta_usd"] == expected.copy_negate()
    assert evaluate_gate(comparison, max_cost_usd=cost["candidate"]["usd"]).passed


@pytest.mark.parametrize("cost", [None, CostEstimate("m", None, "unknown model")])
def test_missing_cost_diagnostic_keeps_exact_budget(cost: CostEstimate | None) -> None:
    candidate = replace(_run("unknown", [0]), cost=cost)
    verdict = evaluate_run_budgets(candidate, max_cost_usd=Decimal("9007199254740993"))
    assert not verdict.passed
    assert "(budget $9007199254740993.000000)." in verdict.reasons[0]


def test_comparison_junit_rounds_exact_seconds_half_even(tmp_path: Path) -> None:
    save_baseline(_run("original", [Decimal("0.0025")]), "junit", tmp_path)
    baseline = load_baseline("junit", tmp_path)
    candidate = _run("candidate", [Decimal("0.0035")])
    comparison = compare_runs(baseline, candidate, n_boot=1)
    root = ElementTree.fromstring(render_compare_junit(comparison))
    times = [node.attrib["time"] for node in root.iter() if "time" in node.attrib]
    assert times == ["0.000002", "0.000002", "0.000004", "0.000004"]


def test_calibration_cli_exports_subnormal_mean_error(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        '{"input":"x","output":"ok","human_score":5e-324}\n'
        '{"input":"y","output":"ok","human_score":0}\n'
    )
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
                '[["", "0"]]',
                "--out",
                str(output),
            ]
        )
        == 0
    )
    assert _numbers(output.read_text())["mae"] == Fraction(math.ulp(0.0)) / 2


def test_calibration_mean_error_keeps_unit_above_float_max() -> None:
    report = calibrate([sys.float_info.max], [-1.0])
    assert _numbers(render_calibration_json(report))["mae"] == int(sys.float_info.max) + 1


def test_judge_agreement_averages_before_converting_to_float(tmp_path: Path) -> None:
    candidate = _run("judged", [0, 0])
    panel = (("a", -1e308), ("b", 0.0), ("c", 1e308))
    candidate = replace(
        candidate, results=[replace(case, judge_scores=panel) for case in candidate.results]
    )
    path = tmp_path / "judged.json"
    write_run_json(candidate, path)
    comparison = compare_runs(_run("baseline", [0, 0]), load_run_report(path), n_boot=1)
    expected = float(4 * Fraction(1e308) / 3)
    assert comparison.judge_agreement[0].mean_pairwise_abs == expected
    assert comparison.judge_agreement[0].per_judge_mean == (-1e308, 0.0, 1e308)
    assert _numbers(render_json(comparison))["judge_agreement"][0]["mean_pairwise_abs"] == Decimal(
        str(expected)
    )


def test_matrix_json_encodes_signed_overflow_as_strings(tmp_path: Path) -> None:
    runs = [_run("best", [0], [1e308]), _run("worse", [0], [-1e308])]
    ranked = rank_runs(
        [(MatrixConfig(run.config_name, "mock", "{input}"), run, "m") for run in runs],
        suite_name="suite",
        n_boot=1,
    )
    path = tmp_path / "matrix.json"
    write_matrix_json(ranked, path)
    best, worse = _numbers(path.read_text())["rows"]
    assert best["name"] == "best" and worse["name"] == "worse"
    for field in ("diff_vs_best", "ci_low", "ci_high"):
        assert best[field] == 0
        assert worse[field] == "-Infinity"


def test_audit_keeps_costs_above_json_integer_digit_limit_distinct(tmp_path: Path) -> None:
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("integer string conversion limit is disabled")
    baseline = replace(_run("baseline", [0] * 5), cost=CostEstimate("m", 0.0))
    candidate = _run("candidate", [0] * 5)
    candidate = replace(
        candidate,
        results=[
            replace(candidate.results[0], prompt_tokens=10 ** (limit - 1)),
            *candidate.results[1:],
        ],
    )
    pricing = tmp_path / "pricing.json"
    reports = [tmp_path / "audit-a.json", tmp_path / "audit-b.json"]
    for multiple, path in enumerate(reports, start=1):
        pricing.write_text(
            '{"m":{"prompt_per_1k":' + str(10000 * multiple) + ',"completion_per_1k":0}}'
        )
        priced = replace(candidate, cost=estimate_cost(candidate, "m", load_pricing(pricing)))
        write_json(compare_runs(baseline, priced, n_boot=1), path)
        assert load_comparison(path).candidate.cost.decimal_usd == multiple * 10**limit

    equivalent = tmp_path / "audit-copy.json"
    equivalent.write_text(reports[0].read_text().replace(f"{10 ** (limit - 1)}0e0", f"1e{limit}"))
    assert equivalent.read_bytes() != reports[0].read_bytes()
    audit = audit_comparison_files([*reports, equivalent])
    assert audit.n_comparisons == 2
    assert audit.n_configs == 4


def test_cache_read_above_digit_limit_falls_back_to_provider(tmp_path: Path) -> None:
    if not hasattr(sys, "set_int_max_str_digits"):
        pytest.skip("integer string conversion limit is unavailable")
    cache = ResponseCache(tmp_path / "cache")
    provider = MockProvider(default="ok")
    original_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(1000)
        cache.put("mock", "mock", "p", "saved", prompt_tokens=10**640)
        assert cache.get("mock", "mock", "p") == "saved"
        sys.set_int_max_str_digits(640)
        assert cache.get("mock", "mock", "p") is None
        result = run_suite(_SUITE, provider, "live", cache=cache).results[0]
        assert (result.output, result.cached, provider.call_count) == ("ok", False, 1)
        assert cache.get("mock", "mock", "p") == "ok"
        assert (cache.hits, cache.misses) == (2, 2)
    finally:
        sys.set_int_max_str_digits(original_limit)
