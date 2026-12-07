"""Regressions from the round-35 verification report."""

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import mean

import pytest

from promptregress.cli import main
from promptregress.cluster import HashEmbedder
from promptregress.drift import measure_drift
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.models import CaseResult, RunResult
from promptregress.pricing import PricingError, load_pricing
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs, paired_bootstrap_ci


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "probe",
        name,
        [CaseResult(str(i), "", {}, score, True, 0.0) for i, score in enumerate(scores)],
    )


def _write_saved_drift(
    path: Path,
    rows: list[dict[str, str | float]],
    *,
    saved_mean: float,
    saved_max: float,
    top: list[dict[str, str | float]],
) -> None:
    run = {
        "config_name": "probe",
        "results": [
            dict(case_id=row["case_id"], score=1, passed=True, output="same") for row in rows
        ],
    }
    candidate = {**run, "results": [dict(row, output="changed") for row in run["results"]]}
    drift = {
        "embedder": "hash",
        "mean_drift": saved_mean,
        "max_drift": saved_max,
        "per_case": rows,
        "top": top,
    }
    path.write_text(json.dumps(dict(baseline=run, candidate=candidate, drift=drift, n_boot=1)))


def test_saved_drift_summary_is_rebuilt_from_case_rows(tmp_path: Path) -> None:
    path = tmp_path / "drift.json"
    rows: list[dict[str, str | float]] = [{"case_id": "Case", "drift": 2.0}]
    _write_saved_drift(
        path, rows, saved_mean=1.0, saved_max=-1.0, top=[dict(rows[0], case_id="case")]
    )
    comparison = load_comparison(path)
    verdict = evaluate_gate(comparison, max_mean_drift=2.0)
    assert verdict.passed
    assert "max_drift 2.000000" in verdict.reasons[3]
    write_json(comparison, path, verdict)
    saved = json.loads(path.read_bytes())["drift"]
    assert (saved["mean_drift"], saved["max_drift"], saved["top"]) == (2.0, 2.0, rows)
    assert saved["per_case"] == rows


def test_exact_rank_at_latency_budget_and_upper_bootstrap_bound(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    path.write_text(
        json.dumps(
            {
                "config_name": "probe",
                "results": [
                    dict(case_id=str(i), score=1, passed=True, latency_ms=latency)
                    for i, latency in enumerate((0, 7.999999999999992e307))
                ],
            }
        )
    )
    run = load_run_report(path)
    expected = 7.599999999999992e307
    assert run.p95_latency_ms == expected
    assert evaluate_run_budgets(run, max_p95_latency_ms=expected).passed
    assert not evaluate_run_budgets(run, max_p95_latency_ms=math.nextafter(expected, 0.0)).passed
    write_run_json(run, path)
    assert json.loads(path.read_bytes())["p95_latency_ms"] == expected

    diffs = [-1.0, 5e307, 8e307, 1e308]
    comparison = compare_runs(_run("b", [0.0] * 4), _run("c", diffs), n_boot=2, seed=27)
    assert (comparison.ci_low, comparison.ci_high) == (4.575e307, 7.425000000000001e307)
    assert paired_bootstrap_ci(diffs[::-1], n_boot=2, seed=27) == (
        comparison.ci_low,
        comparison.ci_high,
    )


def test_oversized_integer_rate_has_pricing_diagnostic(tmp_path: Path) -> None:
    path = tmp_path / "huge.json"
    path.write_text(json.dumps({"m": {"prompt_per_1k": 10**309, "completion_per_1k": 0}}))
    with pytest.raises(PricingError) as error:
        load_pricing(path)
    msg = str(error.value)
    assert str(path) in msg
    assert "model 'm' prompt_per_1k must be a non-negative finite number" in msg


def test_drift_mean_rounds_after_division_for_live_and_saved_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = [0.0, 0.1, 0.25]
    rows: list[dict[str, str | float]] = [
        dict(case_id=str(i), drift=value) for i, value in enumerate(values)
    ]
    expected = mean(values)
    path = tmp_path / "drift.json"
    _write_saved_drift(path, rows, saved_mean=expected, saved_max=0.25, top=rows[::-1])
    comparison = load_comparison(path)
    assert comparison.drift is not None
    assert comparison.drift.mean_drift == expected == 0.11666666666666667
    assert not evaluate_gate(comparison, max_mean_drift=math.nextafter(expected, 0.0)).passed
    assert evaluate_gate(comparison, max_mean_drift=expected).passed

    drifts = iter(values)
    monkeypatch.setattr("promptregress.drift._pair_drift", lambda *_: next(drifts))
    assert measure_drift(comparison, HashEmbedder(), embedder_name="hash") == comparison.drift


def test_exact_zero_bootstrap_bounds_are_not_significant() -> None:
    x = float(2**1018)
    u = float(2**1015)
    for method, values, seed in (
        ("percentile", [-x, 39 * x], 3),
        ("bca", [38 * u, u, -u, -38 * u], 5),
    ):
        result = compare_runs(
            _run("b", [0.0] * len(values)), _run("c", values), n_boot=2, seed=seed, ci_method=method
        )
        assert result.ci_low == 0.0
        assert result.ci_high > 0.0
        assert result.details == []
        verdict = evaluate_gate(result, require_significant=True)
        assert not verdict.passed
        assert verdict.reasons[2].startswith("FAIL significance:")


def test_positive_subfloat_cost_fails_zero_budget_and_round_trips(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The CLI emits documented ::error annotations on stderr under
    # GITHUB_ACTIONS=true; the empty-stderr assertion below is only
    # meaningful with annotations disabled (repo-wide convention).
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    pricing = tmp_path / "pricing.json"
    suite = tmp_path / "suite.json"
    output = tmp_path / "run.json"
    for count, rate, status in ((500, 5e-324, 1), (501, 5e-324, 1), (500, 0.0, 0)):
        pricing.write_text(json.dumps({"mock": {"prompt_per_1k": 0, "completion_per_1k": rate}}))
        completion = "x" * count
        suite.write_text(
            json.dumps(
                {
                    "name": "probe",
                    "cases": [
                        dict(
                            id="same",
                            input="q",
                            reference=completion,
                            assertions=[{"kind": "exact_match"}],
                        )
                    ],
                }
            )
        )
        assert (
            main(
                [
                    "run",
                    str(suite),
                    "--provider",
                    "mock",
                    "--mock-default",
                    completion,
                    "--pricing",
                    str(pricing),
                    "--max-cost-usd",
                    "0",
                    "--config-name",
                    "probe",
                    "--out",
                    str(output),
                    "--no-history",
                ]
            )
            == status
        )
        captured = capsys.readouterr()
        assert captured.err == ""
        assert ("FAIL cost:" if status else "PASS cost:") in captured.out
        if status:
            assert "cost $0.000000 exceeds" not in captured.out
        with localcontext() as context:
            context.prec = 1100
            expected = Decimal.from_float(rate) * count / 1000
        saved = json.loads(output.read_bytes(), parse_float=Decimal)
        assert saved["total_completion_tokens"] == count
        assert saved["cost"]["usd"] == expected
        reloaded = load_run_report(output)
        assert evaluate_run_budgets(reloaded, max_cost_usd=0.0).passed is (status == 0)
        write_run_json(reloaded, output)
        assert json.loads(output.read_bytes(), parse_float=Decimal)["cost"]["usd"] == expected
        if count == 500 and status:
            comparison = compare_runs(reloaded, reloaded, n_boot=1)
            write_json(comparison, output)
            saved_compare = json.loads(output.read_bytes(), parse_float=Decimal)
            assert saved_compare["candidate"]["cost"]["usd"] == expected
            assert saved_compare["cost"]["candidate"]["usd"] == expected
            assert not evaluate_gate(load_comparison(output), max_cost_usd=0.0).passed
