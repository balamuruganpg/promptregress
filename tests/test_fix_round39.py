"""Regression coverage for the eight review 39 findings."""

import json
import math
import sys
from pathlib import Path

import pytest

from helpers import run_with
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.loading import load_suite
from promptregress.models import RunResult
from promptregress.pricing import load_pricing
from promptregress.report import write_json, write_run_json
from promptregress.stats import cohens_dz, compare_runs, paired_ttest, wilcoxon_signed_rank


def test_pricing_plain_scalar_quotes_leave_chunk_bom_outside(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(
        'first:\n  prompt_per_1k: 1\n  completion_per_1k: 2\n  note: an inch" mark\n'
        "\ufeffsecond: {prompt_per_1k: 3, completion_per_1k: 4}\n",
        encoding="utf-8",
    )
    assert list(load_pricing(path)) == ["first", "second"]


def test_csv_unquoted_field_quote_leaves_chunk_bom_outside(tmp_path: Path) -> None:
    path = tmp_path / "suite.csv"
    path.write_bytes(b'id,input,reference\r\na,inch",yes\r\n\xef\xbb\xbfb,ok,yes\r\n')
    assert [(case.id, case.input) for case in load_suite(path).cases] == [
        ("a", 'inch"'),
        ("b", "ok"),
    ]


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        ("csv", "id,input,reference\na,left\u2028\ufeffright,yes\n"),
        ("jsonl", '{"id":"a","input":"left\u2028\ufeffright","reference":"yes"}\n'),
    ],
)
def test_unicode_separator_and_feff_stay_inside_field(
    tmp_path: Path, suffix: str, text: str
) -> None:
    path = tmp_path / f"suite.{suffix}"
    path.write_text(text, encoding="utf-8")
    assert [case.input for case in load_suite(path).cases] == ["left\u2028\ufeffright"]


@pytest.mark.parametrize("sign", [1, -1])
def test_constant_nonzero_diffs_keep_signed_infinite_effect(sign: int) -> None:
    diffs = [sign * 1e-200] * 2
    assert paired_ttest(diffs) == (sign * math.inf, 1.0, 0.0)
    assert cohens_dz(diffs) == sign * math.inf

    baseline = run_with([("a", 0.0, True), ("b", 0.0, True)], "baseline")
    candidate = run_with([("a", diffs[0], True), ("b", diffs[1], True)], "candidate")
    comparison = compare_runs(baseline, candidate, n_boot=1)
    assert (comparison.ties, comparison.ttest_stat, comparison.cohens_dz) == (2, 0.0, 0.0)


def test_wilcoxon_ranks_tiny_nonzero_diffs() -> None:
    assert wilcoxon_signed_rank([1e-200, 2e-200, 0.0]) == (3.0, 0.5)


def test_comparison_retains_representable_extreme_t_tail() -> None:
    baseline = run_with([("a", 0.0, True), ("b", 1e-200, True)], "baseline")
    candidate = run_with([("a", 1.0, True), ("b", 1.0, True)], "candidate")
    comparison = compare_runs(baseline, candidate, n_boot=1)
    assert (comparison.ttest_stat, comparison.ttest_df) == (2e200, 1.0)
    assert comparison.ttest_p == pytest.approx(3.1830988618379067e-201, abs=0.0)


def _load_run(path: Path, **columns: list[object]) -> RunResult:
    rows = [
        {"case_id": str(i), "score": 1, "passed": True, **dict(zip(columns, values, strict=True))}
        for i, values in enumerate(zip(*columns.values(), strict=True))
    ]
    path.write_text(json.dumps({"config_name": "c", "results": rows}), encoding="utf-8")
    return load_run_report(path)


def test_interpolated_integer_p95_stays_above_budget(tmp_path: Path) -> None:
    limit = 2**53
    run = _load_run(tmp_path / "latency.json", latency_ms=[limit - 18, limit + 2])
    assert run.p95_latency_ms == limit + 1
    verdict = evaluate_run_budgets(run, max_p95_latency_ms=limit)
    assert not verdict.passed
    assert f"{limit + 1}.000000ms exceeds budget {limit}.000000ms" in verdict.reasons[0]
    assert evaluate_run_budgets(run, max_p95_latency_ms=limit + 1).passed
    comparison = compare_runs(run, run, n_boot=1)
    assert not evaluate_gate(comparison, max_p95_latency_ms=limit).passed

    path = tmp_path / "report.json"
    write_run_json(run, path)
    assert json.loads(path.read_bytes())["p95_latency_ms"] == limit + 1


def test_json_latency_total_exceeds_float_range_before_rounding(tmp_path: Path) -> None:
    limit = int(sys.float_info.max)
    run = _load_run(tmp_path / "latency.json", latency_ms=[limit, 1])
    path = tmp_path / "report.json"
    write_run_json(run, path)
    assert json.loads(path.read_bytes())["total_latency_ms"] == limit + 1
    assert load_run_report(path) == run


@pytest.mark.parametrize("comparison_report", [False, True])
def test_large_finite_stability_mean_stays_strict_json(
    tmp_path: Path, comparison_report: bool
) -> None:
    run = _load_run(
        tmp_path / "stability.json",
        n_samples=[2, 2],
        sample_scores=[[-1e308, 1e308], [-1e308, 1e308]],
        score_sd=[1e308, 1e308],
    )
    path = tmp_path / "report.json"
    if comparison_report:
        write_json(compare_runs(run, run, n_boot=1), path)
    else:
        write_run_json(run, path)

    def reject_constant(value: str) -> None:
        pytest.fail(f"unexpected JSON constant {value}")

    payload = json.loads(path.read_bytes(), parse_constant=reject_constant)
    runs = [payload["baseline"], payload["candidate"]] if comparison_report else [payload]
    assert [item["stability"]["mean_within_case_sd"] for item in runs] == [1e308] * len(runs)
    assert run.mean_within_case_sd == 1e308
