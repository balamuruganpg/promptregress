"""Regressions from the round-34 verification report."""

import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.models import CaseResult, RunResult
from promptregress.pricing import PricingError, estimate_cost, load_pricing
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs, paired_bootstrap_ci


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "probe",
        name,
        [
            CaseResult(str(index), "", {}, score, True, 0.0, tags=["probe"])
            for index, score in enumerate(scores)
        ],
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_saved_drift_requires_one_row_per_paired_case(tmp_path: Path) -> None:
    path = tmp_path / "drift.json"
    run = {
        "config_name": "probe",
        "results": [{"case_id": case, "score": 1, "passed": True} for case in ("a", "b")],
    }
    payload = {"baseline": run, "candidate": run, "n_boot": 1}
    rows = [{"case_id": "a", "drift": 0.0}, {"case_id": "b", "drift": 2.0}]
    drift = {"embedder": "hash", "mean_drift": 1.0, "max_drift": 2.0, "top": rows[::-1]}

    for saved_mean in (1.0, 0.25):
        _write_json(
            path, {**payload, "drift": {**drift, "mean_drift": saved_mean, "per_case": rows}}
        )
        comparison = load_comparison(path)
        assert comparison.drift is not None
        assert comparison.drift.mean_drift == 1.0
        assert not evaluate_gate(comparison, max_mean_drift=0.75).passed
        assert evaluate_gate(comparison, max_mean_drift=1.0).passed

    for incomplete in (rows[:1], [], [rows[0], rows[0]], [rows[0], dict(case_id="c", drift=2)]):
        _write_json(path, {**payload, "drift": {**drift, "per_case": incomplete}})
        with pytest.raises(ValueError) as error:
            load_comparison(path)
        assert str(path) in str(error.value)
        assert "drift.per_case" in str(error.value)

    _write_json(path, payload)
    comparison = load_comparison(path)
    assert comparison.drift is None
    assert evaluate_gate(comparison).passed
    assert not evaluate_gate(comparison, max_mean_drift=1.0).passed
    write_json(comparison, path)
    assert "drift" not in json.loads(path.read_bytes())


def test_percentile_ci_passes_at_the_exact_regression_budget() -> None:
    values = [1.0, -5e307, -8e307, -1e308]
    result = compare_runs(_run("b", [0.0] * 4), _run("c", values), n_boot=2, seed=27)
    low, high = map(Fraction, (-7.75e307, -4e307))
    expected = float(low + (high - low) / 40)
    assert result.ci_low == expected == -7.65625e307
    assert paired_bootstrap_ci(values, n_boot=2, seed=27) == (result.ci_low, result.ci_high)
    assert evaluate_gate(result, max_regression=-expected).passed
    assert not evaluate_gate(result, max_regression=math.nextafter(-expected, 0.0)).passed

    for method in ("percentile", "bca"):
        constant = compare_runs(
            _run("b", [0.0] * 4), _run("c", [1e308] * 4), n_boot=2, seed=27, ci_method=method
        )
        assert (constant.mean_diff, constant.ci_low, constant.ci_high) == (1e308,) * 3
        if method == "bca":
            assert constant.details == ["BCa fell back to percentile: constant diffs."]


def test_latency_p95_cannot_fall_below_repeated_observations(tmp_path: Path) -> None:
    path = tmp_path / "latency.json"
    latency = 7.999999999999992e307
    rows = [
        dict(case_id=str(index), score=1, passed=True, latency_ms=latency) for index in range(2)
    ]
    _write_json(path, {"config_name": "probe", "results": rows})
    run = load_run_report(path)
    budget = math.nextafter(latency, 0.0)
    exact = Decimal(str(latency))
    assert run.mean_latency_ms == exact
    assert run.total_latency_ms == latency * 2
    assert run.p95_latency_ms == exact
    assert not evaluate_run_budgets(run, max_p95_latency_ms=budget).passed
    assert evaluate_run_budgets(run, max_p95_latency_ms=exact).passed
    write_run_json(run, path)
    assert json.loads(path.read_bytes(), parse_float=Decimal)["p95_latency_ms"] == exact

    rows[0]["latency_ms"] = budget
    _write_json(path, {"config_name": "probe", "results": rows})
    assert Decimal(str(budget)) <= load_run_report(path).p95_latency_ms <= exact


def test_pricing_rejects_underflow_in_json_and_yaml(tmp_path: Path) -> None:
    report = tmp_path / "billing.json"
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    digits = min(limit or 4300, 4300)
    count = int("9" * digits)
    _write_json(
        report,
        {
            "config_name": "probe",
            "results": [dict(case_id="x", score=1, passed=True, completion_tokens=count)],
        },
    )
    run = load_run_report(report)
    for suffix, template in (
        ("json", '{{"m":{{"prompt_per_1k":0.125,"completion_per_1k":{rate}}}}}'),
        ("yaml", "m:\n  prompt_per_1k: 0.125\n  completion_per_1k: {rate}\n"),
    ):
        path = tmp_path / f"rates.{suffix}"
        significand = "1.0" if suffix == "yaml" else "1"
        path.write_text(template.format(rate=f"{significand}e-{digits}"), encoding="utf-8")
        with pytest.raises(PricingError) as error:
            load_pricing(path)
        assert str(path) in str(error.value)
        assert "model 'm' completion_per_1k" in str(error.value)
        assert "rounds to zero" in str(error.value)

        path.write_text(template.format(rate="5.0e-324"), encoding="utf-8")
        cost = estimate_cost(run, "m", load_pricing(path))
        expected = Fraction(count, 1000) * Fraction("5.0e-324")
        assert cost.usd == cost.exact_usd == expected
        assert cost.note is None
        assert evaluate_run_budgets(replace(run, cost=cost), max_cost_usd=1.0).passed is False

        path.write_text(template.format(rate=f"0.0e-{digits}"), encoding="utf-8")
        cost = estimate_cost(run, "m", load_pricing(path))
        assert cost.usd == 0.0 and cost.note is None
        assert evaluate_run_budgets(replace(run, cost=cost), max_cost_usd=0.0).passed


def test_bca_keeps_the_residual_of_opposite_oversized_differences() -> None:
    x = 1e308
    y = math.nextafter(x, math.inf)
    result = compare_runs(
        _run("b", [-y, x, 0.0]), _run("c", [x, -x, 1.0]), n_boot=1, seed=6, ci_method="bca"
    )
    expected = float((Fraction(y) - Fraction(x) + 1) / 3)
    assert [row.diff for row in result.per_case] == [math.inf, -math.inf, 1.0]
    assert (result.mean_diff, result.ci_low, result.ci_high) == (expected,) * 3
    assert result.details == []
    (tagged,) = result.slices
    assert (tagged.mean_diff, tagged.ci_low, tagged.ci_high) == (expected,) * 3
    assert evaluate_gate(result, max_regression=-expected).passed
    assert not evaluate_gate(result, max_regression=math.nextafter(-expected, -math.inf)).passed

    values = [-1e308, -8e307, -3e307, 2e307, 9e307, 1e308]
    mixed = compare_runs(
        _run("b", [0.0] * 6), _run("c", values), n_boot=257, seed=38, ci_method="bca"
    )
    assert mixed.details == []
    assert mixed.mean_diff == float(sum(map(Fraction, values)) / 6)
    # Review 34's rational resample and jackknife reference for these six scores.
    assert (mixed.ci_low, mixed.ci_high) == (-5.333333333333333e307, 6.166666666666667e307)
