"""A non-integral latency budget must not round onto a large integer p95."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

import pytest

from promptregress.cli import _parse_latency_budget
from promptregress.gate import GateVerdict, evaluate_gate, evaluate_run_budgets
from promptregress.irt import load_run_report
from promptregress.models import RunResult
from promptregress.stats import compare_runs

_P95_2_53 = 2**53
_P95_2_53_PLUS_1 = 2**53 + 1
_P95_2_53_PLUS_2 = 2**53 + 2


def _load(path: Path, latencies: list[int]) -> RunResult:
    rows = [
        {"case_id": str(index), "score": 1, "passed": True, "latency_ms": latency}
        for index, latency in enumerate(latencies)
    ]
    path.write_text(json.dumps({"config_name": "c", "results": rows}), encoding="utf-8")
    return load_run_report(path)


def _budget(text: str) -> int | float | Decimal:
    """Parse the flag the way ``run`` and ``compare`` do."""
    parsed = _parse_latency_budget(text)
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-p95-latency-ms", type=_parse_latency_budget)
    from_cli = parser.parse_args(["--max-p95-latency-ms", text]).max_p95_latency_ms
    assert type(from_cli) is type(parsed)
    assert from_cli == parsed
    return parsed


def _verdicts(run: RunResult, budget: int | float | Decimal) -> tuple[GateVerdict, GateVerdict]:
    comparison = compare_runs(run, run, n_boot=1)
    return (
        evaluate_run_budgets(run, max_p95_latency_ms=budget),
        evaluate_gate(comparison, max_p95_latency_ms=budget),
    )


def _latency_line(verdict: GateVerdict) -> str:
    lines = [reason for reason in verdict.reasons if " latency:" in reason]
    assert len(lines) == 1
    return lines[0]


@pytest.mark.parametrize(
    ("latencies", "budget_text", "p95", "reason"),
    [
        (
            [_P95_2_53],
            "9007199254740991.6",
            _P95_2_53,
            "FAIL latency: p95 latency 9007199254740992.000000ms "
            "exceeds budget 9007199254740991.600000ms.",
        ),
        (
            [_P95_2_53],
            "9007199254740991.9",
            _P95_2_53,
            "FAIL latency: p95 latency 9007199254740992.000000ms "
            "exceeds budget 9007199254740991.900000ms.",
        ),
        (
            [_P95_2_53_PLUS_2, _P95_2_53_PLUS_2],
            "9007199254740993.1",
            float(_P95_2_53_PLUS_2),
            "FAIL latency: p95 latency 9007199254740994.000000ms "
            "exceeds budget 9007199254740993.100000ms.",
        ),
    ],
)
def test_nonintegral_budget_below_large_p95_fails(
    tmp_path: Path,
    latencies: list[int],
    budget_text: str,
    p95: int | float,
    reason: str,
) -> None:
    run = _load(tmp_path / "latency.json", latencies)
    assert run.p95_latency_ms == p95
    assert type(run.p95_latency_ms) is type(p95)
    assert Decimal(budget_text) < p95
    assert float(budget_text) == float(p95)
    budget = _budget(budget_text)
    assert type(budget) is Decimal
    assert budget == Decimal(budget_text)
    for verdict in _verdicts(run, budget):
        assert verdict.passed is False
        assert _latency_line(verdict) == reason


@pytest.mark.parametrize(
    ("latencies", "budget_text", "p95", "reason"),
    [
        (
            [_P95_2_53],
            "9007199254740992",
            _P95_2_53,
            "PASS latency: p95 latency 9007199254740992.000000ms "
            "is within budget 9007199254740992.000000ms.",
        ),
        (
            [_P95_2_53],
            "9007199254740992.0",
            _P95_2_53,
            "PASS latency: p95 latency 9007199254740992.000000ms "
            "is within budget 9007199254740992.000000ms.",
        ),
        (
            [_P95_2_53_PLUS_2, _P95_2_53_PLUS_2],
            "9007199254740994",
            float(_P95_2_53_PLUS_2),
            "PASS latency: p95 latency 9007199254740994.000000ms "
            "is within budget 9007199254740994.000000ms.",
        ),
    ],
)
def test_equal_latency_budget_passes(
    tmp_path: Path,
    latencies: list[int],
    budget_text: str,
    p95: int | float,
    reason: str,
) -> None:
    run = _load(tmp_path / "latency.json", latencies)
    assert run.p95_latency_ms == p95
    budget = _budget(budget_text)
    assert type(budget) is int
    assert budget == int(p95)
    for verdict in _verdicts(run, budget):
        assert verdict.passed is True
        assert _latency_line(verdict) == reason


def test_integral_budget_compares_as_int(tmp_path: Path) -> None:
    """An integral budget above 2**53 stays an int, so float rounding cannot pass it."""
    on_power = _load(tmp_path / "power.json", [_P95_2_53])
    below_power = _budget("9007199254740991")
    assert type(below_power) is int
    assert below_power == _P95_2_53 - 1
    for verdict in _verdicts(on_power, below_power):
        assert verdict.passed is False
        assert _latency_line(verdict) == (
            "FAIL latency: p95 latency 9007199254740992.000000ms "
            "exceeds budget 9007199254740991.000000ms."
        )

    between = _load(tmp_path / "between.json", [_P95_2_53_PLUS_1])
    assert between.p95_latency_ms == _P95_2_53_PLUS_1
    assert type(between.p95_latency_ms) is int
    fractional = _budget("9007199254740992.6")
    assert type(fractional) is Decimal
    assert float("9007199254740992.6") == float(_P95_2_53)
    for verdict in _verdicts(between, fractional):
        assert verdict.passed is False
        assert _latency_line(verdict) == (
            "FAIL latency: p95 latency 9007199254740993.000000ms "
            "exceeds budget 9007199254740992.600000ms."
        )
    exact = _budget("9007199254740993")
    assert type(exact) is int
    assert exact == _P95_2_53_PLUS_1
    # float() rounds this integer onto 2**53, which would fail an equal p95.
    assert float("9007199254740993") == float(_P95_2_53)
    for verdict in _verdicts(between, exact):
        assert verdict.passed is True
        assert _latency_line(verdict) == (
            "PASS latency: p95 latency 9007199254740993.000000ms "
            "is within budget 9007199254740993.000000ms."
        )
