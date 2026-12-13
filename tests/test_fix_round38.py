"""Regression coverage for the ten review 38 findings."""

import json
import math
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from helpers import case_result, run_with
from promptregress.cli import main
from promptregress.cluster import HashEmbedder
from promptregress.drift import measure_drift, with_drift
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.models import RunResult
from promptregress.pricing import estimate_cost, load_pricing
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import (
    cohens_dz,
    compare_runs,
    mcnemar_p_value,
    paired_bootstrap_ci,
    paired_ttest,
)


def _run(name: str, values: list[float]) -> RunResult:
    return run_with(
        [(str(i), value, True) for i, value in enumerate(values)],
        name,
        tags={str(i): ["all"] for i in range(len(values))},
    )


@pytest.mark.parametrize(
    ("suffix", "table"),
    [
        ("json", '{"mock":{"prompt_per_1k":0,"completion_per_1k":0.1}}'),
        ("yaml", "mock:\n  prompt_per_1k: 0\n  completion_per_1k: 0.1\n"),
    ],
)
def test_decimal_rate_equal_to_cli_budget_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str, table: str
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        '{"name":"probe","cases":[{"id":"a","input":"q",'
        '"assertions":[{"kind":"contains","value":"x"}]}]}',
        encoding="utf-8",
    )
    prices = tmp_path / f"prices.{suffix}"
    prices.write_text(table, encoding="utf-8")
    report = tmp_path / "priced.json"

    status = main(
        [
            "run",
            str(suite),
            "--provider",
            "mock",
            "--mock-default",
            "x" * 1000,
            "--pricing",
            str(prices),
            "--config-name",
            "c",
            "--out",
            str(report),
            "--no-history",
            "--max-cost-usd",
            "0.1",
        ]
    )

    saved = json.loads(report.read_text(encoding="utf-8"), parse_float=Decimal)
    assert saved["total_completion_tokens"] == 1000
    assert saved["cost"]["usd"] == Decimal("0.1")
    assert status == 0
    assert "PASS cost" in capsys.readouterr().out


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_comparison_resamples_unrounded_finite_differences(method: str) -> None:
    comparison = compare_runs(
        _run("baseline", [2.0**-55, 1.0]),
        _run("candidate", [1.0, 0.0]),
        n_boot=1,
        seed=4,
        ci_method=method,
    )

    expected = (-(2.0**-56),) * 3
    assert [row.diff for row in comparison.per_case] == [1.0, -1.0]
    assert (comparison.mean_diff, comparison.ci_low, comparison.ci_high) == expected
    (tagged,) = comparison.slices
    assert (tagged.mean_diff, tagged.ci_low, tagged.ci_high) == expected
    assert not evaluate_gate(comparison).passed


class _TinyOppositeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["a", "b"]
        return [[1e-200], [-1e-200]]


@pytest.mark.parametrize("expected", [0.0, 2.0])
def test_cosine_direction_survives_rounding_at_zero_drift_budget(expected: float) -> None:
    if expected == 0.0:
        left = "w0 w0 w0 w0 w1 w2 w2 w3"
        right = " ".join([left] * 3)
        embedder = HashEmbedder()
    else:
        left, right = "a", "b"
        embedder = _TinyOppositeEmbedder()
    baseline = RunResult("probe", "baseline", [case_result("a", 1.0, True, left)])
    candidate = RunResult("probe", "candidate", [case_result("a", 1.0, True, right)])
    comparison = compare_runs(baseline, candidate, n_boot=1)

    drift = measure_drift(comparison, embedder, embedder_name="probe")
    assert drift.mean_drift == expected
    assert evaluate_gate(with_drift(comparison, drift), max_mean_drift=0.0).passed == (
        expected == 0.0
    )


def test_bca_keeps_the_sign_of_a_far_tail_endpoint() -> None:
    scores = [1e20, 8.75e19, 1.25e19, 0.0]
    settings = dict(n_boot=53, seed=1, alpha=1e-18)
    expected = (-1.1094888935126848e-13, 1e20)
    assert (
        paired_bootstrap_ci(
            [*scores[:3], -658.6090069607761],
            method="bca",
            **settings,
        )
        == expected
    )

    comparison = compare_runs(
        _run("baseline", [0.0, 0.0, 0.0, 658.6090069607761]),
        _run("candidate", scores),
        ci_method="bca",
        **settings,
    )
    assert (comparison.ci_low, comparison.ci_high) == expected
    verdict = evaluate_gate(comparison, require_significant=True)
    assert not verdict.passed
    assert any(reason.startswith("FAIL regression") for reason in verdict.reasons)
    assert any(reason.startswith("FAIL significance") for reason in verdict.reasons)


def _load_latencies(path: Path, latencies: list[int | float]) -> RunResult:
    rows = [
        {"case_id": str(index), "score": 1, "passed": True, "latency_ms": latency}
        for index, latency in enumerate(latencies)
    ]
    path.write_text(json.dumps({"config_name": "c", "results": rows}), encoding="utf-8")
    return load_run_report(path)


def test_single_case_p95_preserves_the_saved_integer(tmp_path: Path) -> None:
    latency = 2**53 + 1
    run = _load_latencies(tmp_path / "in.json", [latency])
    assert run.p95_latency_ms == latency
    verdict = evaluate_run_budgets(run, max_p95_latency_ms=latency - 1)
    assert not verdict.passed
    assert f"{latency}.000000ms exceeds budget {latency - 1}.000000ms" in verdict.reasons[0]
    assert evaluate_run_budgets(run, max_p95_latency_ms=latency).passed
    report = tmp_path / "out.json"
    write_run_json(run, report)
    assert json.loads(report.read_text(encoding="utf-8"))["p95_latency_ms"] == latency


@pytest.mark.parametrize(
    "prefix",
    ['# unmatched " in comment', 'other: {prompt_per_1k: 1, completion_per_1k: 2} # " in comment'],
)
def test_yaml_comment_quotes_do_not_hide_pricing_chunk_boms(tmp_path: Path, prefix: str) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(
        f"{prefix}\n\ufeffm:\n  prompt_per_1k: 1\n  completion_per_1k: 2\n",
        encoding="utf-8",
    )
    case = replace(case_result("a", 1.0, True), prompt_tokens=1000)
    cost = estimate_cost(RunResult("probe", "c", [case]), "m", load_pricing(path))
    assert cost.usd == 1.0


def test_run_with_overflowing_total_latency_round_trips_as_json(tmp_path: Path) -> None:
    run = _load_latencies(tmp_path / "in.json", [1e308, 1e308])
    report = tmp_path / "out.json"
    write_run_json(run, report)

    saved = json.loads(report.read_text(encoding="utf-8"), parse_float=Decimal)
    assert saved["total_latency_ms"] == 2 * int(1e308)
    loaded = load_run_report(report)
    assert loaded == run
    assert loaded.total_latency_ms == math.inf
    assert loaded.mean_latency_ms == loaded.p95_latency_ms == 1e308

    comparison_report = tmp_path / "comparison.json"
    write_json(compare_runs(run, loaded, n_boot=1), comparison_report)
    saved_comparison = json.loads(
        comparison_report.read_text(encoding="utf-8"), parse_float=Decimal
    )
    assert saved_comparison["candidate"]["total_latency_ms"] == saved["total_latency_ms"]
    assert load_comparison(comparison_report).candidate == run


@pytest.mark.parametrize(
    ("diffs", "t", "p", "dz"),
    [
        (
            [2.0**110, 2.0**55, 1.0, -(2.0**55), -(2.0**110)],
            4.872260190548068e-34,
            1.0,
            2.1789409980263117e-34,
        ),
        ([1e-200, 2e-200], 3.0, 0.20483276469913345, 2.1213203435596424),
    ],
)
def test_t_and_dz_keep_cancelling_means_and_tiny_variances(
    diffs: list[float], t: float, p: float, dz: float
) -> None:
    expected = pytest.approx((t, len(diffs) - 1, p), rel=1e-14, abs=0)
    assert paired_ttest(diffs) == expected
    assert cohens_dz(diffs) == pytest.approx(dz, rel=1e-14, abs=0)

    # Scale the tiny sample above the comparison's documented score tie band.
    scores = [value * 1e200 for value in diffs] if len(diffs) == 2 else diffs
    comparison = compare_runs(
        _run("baseline", [0.0] * len(scores)), _run("candidate", scores), n_boot=1
    )
    assert (comparison.ttest_stat, comparison.ttest_df, comparison.ttest_p) == expected
    assert comparison.cohens_dz == pytest.approx(dz, rel=1e-14, abs=0)


def test_t_probability_uses_the_complement_near_one() -> None:
    t, df, p = paired_ttest([1.0, -0.99999999])
    assert df == 1.0
    assert p == 1 - 2 * math.atan(abs(t)) / math.pi
    assert p < 1.0

    # With many degrees of freedom, a small t/sqrt(df) can also describe
    # a tiny p-value. This check exercises the other side of the beta switch.
    offset = 10 / math.sqrt(9999)
    _, _, small_p = paired_ttest([offset + 1] * 5000 + [offset - 1] * 5000)
    assert small_p == pytest.approx(1.9633301506494276e-23, rel=1e-10, abs=0)


@pytest.mark.parametrize(("b", "c"), [(1526, 14), (14, 1526)])
def test_mcnemar_rounds_below_half_the_least_subnormal_to_zero(b: int, c: int) -> None:
    assert mcnemar_p_value(b, c) == 0.0
    assert mcnemar_p_value(max(b, c) - 1, min(b, c)) == math.ulp(0.0)
