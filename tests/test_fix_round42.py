"""Extreme finite latencies stay exact in run and comparison JSON."""

import json
import sys
from dataclasses import replace

import pytest

from helpers import case_result
from promptregress.models import RunResult
from promptregress.report import render_json, render_run_json
from promptregress.stats import compare_runs

# Least positive integer float() rejects. The next-smaller integer still fits.
_FLOAT_INT_LIMIT = 2**1024 - 2**970
_HUGE = 10**309


def _run(*latencies: int | float) -> RunResult:
    rows = [
        replace(case_result(str(index), 1.0, True), latency_ms=latency)
        for index, latency in enumerate(latencies)
    ]
    return RunResult("suite", "c", rows)


def _loads(text: str) -> dict[str, object]:
    def reject(token: str) -> None:
        raise AssertionError(token)

    payload = json.loads(text, parse_constant=reject)
    assert isinstance(payload, dict)
    assert "Infinity" not in text
    assert "NaN" not in text
    return payload


def _side(payload: dict[str, object], name: str) -> dict[str, object]:
    side = payload[name]
    assert isinstance(side, dict)
    return side


@pytest.mark.parametrize("latency", [_HUGE, _FLOAT_INT_LIMIT])
def test_extreme_finite_latency_serializes_exactly(latency: int) -> None:
    payload = _loads(render_run_json(_run(latency)))
    assert payload["total_latency_ms"] == latency
    assert payload["p95_latency_ms"] == latency
    assert payload["mean_latency_ms"] == latency
    results = payload["results"]
    assert isinstance(results, list)
    assert results[0]["latency_ms"] == latency

    normal = _run(1)
    huge = _run(latency)
    for baseline, candidate, side in (
        (huge, normal, "baseline"),
        (normal, huge, "candidate"),
    ):
        comparison = _loads(render_json(compare_runs(baseline, candidate, n_boot=1)))
        reported = _side(comparison, side)
        assert reported["total_latency_ms"] == latency
        assert reported["p95_latency_ms"] == latency
        assert reported["mean_latency_ms"] == latency
        other = "candidate" if side == "baseline" else "baseline"
        assert _side(comparison, other)["total_latency_ms"] == 1.0


def test_two_extreme_cases_sum_exactly() -> None:
    payload = _loads(render_run_json(_run(_HUGE, _HUGE)))
    assert payload["total_latency_ms"] == 2 * _HUGE
    assert payload["mean_latency_ms"] == _HUGE
    assert payload["p95_latency_ms"] == _HUGE
    comparison = _loads(render_json(compare_runs(_run(_HUGE, _HUGE), _run(_HUGE, _HUGE), n_boot=1)))
    assert _side(comparison, "baseline")["total_latency_ms"] == 2 * _HUGE
    assert _side(comparison, "candidate")["total_latency_ms"] == 2 * _HUGE


def test_boundary_minus_one_latency_is_exact() -> None:
    latency = _FLOAT_INT_LIMIT - 1
    payload = _loads(render_run_json(_run(latency)))
    assert payload["total_latency_ms"] == latency
    assert payload["p95_latency_ms"] == latency
    results = payload["results"]
    assert isinstance(results, list)
    assert results[0]["latency_ms"] == latency
    # This integer still converts, so the mean stays the rounded finite float.
    assert payload["mean_latency_ms"] == sys.float_info.max


def test_two_10_308_latencies_sum_exactly() -> None:
    latency = 10**308
    payload = _loads(render_run_json(_run(latency, latency)))
    assert payload["total_latency_ms"] == 2 * latency
    assert payload["p95_latency_ms"] == latency
    results = payload["results"]
    assert isinstance(results, list)
    assert [row["latency_ms"] for row in results] == [latency, latency]
    assert payload["mean_latency_ms"] == float(latency)
    comparison = _loads(
        render_json(compare_runs(_run(latency, latency), _run(latency, latency), n_boot=1))
    )
    assert _side(comparison, "candidate")["total_latency_ms"] == 2 * latency


def test_negative_extreme_latency_serializes_exactly() -> None:
    latency = -_HUGE
    payload = _loads(render_run_json(_run(latency)))
    assert payload["total_latency_ms"] == latency
    assert payload["p95_latency_ms"] == latency
    assert payload["mean_latency_ms"] == latency
    results = payload["results"]
    assert isinstance(results, list)
    assert results[0]["latency_ms"] == latency
    comparison = _loads(render_json(compare_runs(_run(latency), _run(1), n_boot=1)))
    assert _side(comparison, "baseline")["total_latency_ms"] == latency
    assert _side(comparison, "candidate")["total_latency_ms"] == 1.0
