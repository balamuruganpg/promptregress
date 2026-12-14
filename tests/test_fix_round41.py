"""Finite cost and latency budgets compare exactly above the binary64 range."""

import json
import math
import re
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from helpers import case_result
from promptregress.cli import _parse_latency_budget, main
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.models import CostEstimate, RunResult
from promptregress.stats import compare_runs

_ABOVE_FLOAT = (
    "1.7976931348623159e308",
    "1.8e308",
    "2e308",
    "1e309",
)
_IN_RANGE_FLOAT = (
    "1.7976931348623157e308",
    "1.7976931348623158e308",
)
_EXACT_COST = 2**53 + 1
_COST_LINE = re.compile(
    r"cost \$(?P<obs>\S+) (?P<verb>exceeds|is within) budget \$(?P<budget>\S+)\."
)
_LATENCY_LINE = re.compile(
    r"p95 latency (?P<obs>\S+)ms (?P<verb>exceeds|is within) budget (?P<budget>\S+)ms\."
)

_SUITE = (
    '{"name": "s", "cases": [{"id": "a", "input": "hi", "reference": "hi", '
    '"assertions": [{"kind": "exact_match", "value": "hi"}]}]}'
)


def _suite(path: Path, text: str = "hi") -> None:
    path.write_text(_SUITE.replace('"hi"', json.dumps(text), 1), encoding="utf-8")


def _run(
    *flags: str,
    suite: Path,
    pricing: Path | None = None,
    out: Path | None = None,
) -> tuple[int, str, str]:
    command = [
        "run",
        str(suite),
        "--config-name",
        "c",
        "--template",
        "{input}",
        "--provider",
        "mock",
        "--mock-default",
        "hi",
        "--no-history",
        "--out",
        str(out or suite.with_name("out.json")),
        *flags,
    ]
    if pricing is not None:
        command.extend(["--pricing", str(pricing)])
    status = main(command)
    captured = _run.capsys.readouterr()  # type: ignore[attr-defined]
    return status, captured.out, captured.err


@pytest.fixture
def capsys_holder(capsys: pytest.CaptureFixture[str]) -> None:
    _run.capsys = capsys  # type: ignore[attr-defined]


def _priced(directory: Path, prompt_per_1k: int) -> tuple[Path, Path]:
    suite = directory / "suite.json"
    _suite(suite, "x" * 1000 if prompt_per_1k else "hi")
    pricing = directory / "prices.json"
    pricing.write_text(
        json.dumps({"mock": {"prompt_per_1k": prompt_per_1k, "completion_per_1k": 0}}),
        encoding="utf-8",
    )
    return suite, pricing


def _latency_run(latency: int | float, cost: CostEstimate | None = None) -> RunResult:
    row = replace(case_result("a", 1.0, True), latency_ms=latency)
    return RunResult("s", "c", [row], cost=cost)


def _cost_parts(text: str) -> tuple[str, Decimal, Decimal]:
    match = _COST_LINE.search(text)
    assert match is not None
    return match.group("verb"), Decimal(match.group("obs")), Decimal(match.group("budget"))


def _latency_parts(text: str) -> tuple[str, Decimal, Decimal]:
    match = _LATENCY_LINE.search(text)
    assert match is not None
    return match.group("verb"), Decimal(match.group("obs")), Decimal(match.group("budget"))


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize("budget", _ABOVE_FLOAT)
def test_finite_cost_above_float_range_passes(tmp_path: Path, budget: str) -> None:
    suite, pricing = _priced(tmp_path, 0)
    status, out, err = _run(f"--max-cost-usd={budget}", suite=suite, pricing=pricing)
    assert status == 0
    assert err == ""
    verb, observed, limit = _cost_parts(out)
    assert verb == "is within"
    assert observed == Decimal(0)
    assert limit == Decimal(budget)
    assert "PASS cost:" in out


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize("budget", _IN_RANGE_FLOAT)
def test_max_finite_float_cost_budgets_still_pass(tmp_path: Path, budget: str) -> None:
    suite, pricing = _priced(tmp_path, 0)
    status, out, err = _run(f"--max-cost-usd={budget}", suite=suite, pricing=pricing)
    assert status == 0
    assert err == ""
    verb, observed, limit = _cost_parts(out)
    assert verb == "is within"
    assert observed == Decimal(0)
    assert limit == Decimal(budget)


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize("budget", ["inf", "nan", "-inf"])
def test_nonfinite_cost_budget_still_exits_2(tmp_path: Path, budget: str) -> None:
    suite, pricing = _priced(tmp_path, 0)
    status, out, err = _run(f"--max-cost-usd={budget}", suite=suite, pricing=pricing)
    assert status == 2
    assert err == "error: max_cost_usd must be a finite number\n"
    assert "PASS cost:" not in out
    assert "FAIL cost:" not in out


@pytest.mark.usefixtures("capsys_holder")
def test_equal_cost_at_two_to_the_53_plus_one_prints_exact_numerals(tmp_path: Path) -> None:
    suite, pricing = _priced(tmp_path, _EXACT_COST)
    report = tmp_path / "out.json"
    status, out, err = _run(
        "--max-cost-usd",
        str(_EXACT_COST),
        suite=suite,
        pricing=pricing,
        out=report,
    )
    assert status == 0
    assert err == ""
    assert json.loads(report.read_text(encoding="utf-8"))["cost"] == {
        "model": "mock",
        "usd": _EXACT_COST,
        "note": None,
    }
    assert (
        "PASS cost: cost $9007199254740993.000000 is within budget $9007199254740993.000000." in out
    )
    verb, observed, limit = _cost_parts(out)
    assert verb == "is within"
    assert observed == limit == Decimal(_EXACT_COST)


@pytest.mark.usefixtures("capsys_holder")
def test_cost_above_the_rounded_float_still_fails(tmp_path: Path) -> None:
    """The float of ``2**53 + 1`` is ``2**53`` and must not pass that smaller budget."""
    suite, pricing = _priced(tmp_path, _EXACT_COST)
    status, out, err = _run("--max-cost-usd", str(2**53), suite=suite, pricing=pricing)
    assert status == 1
    assert err == ""
    assert (
        "FAIL cost: cost $9007199254740993.000000 exceeds budget $9007199254740992.000000." in out
    )
    verb, observed, limit = _cost_parts(out)
    assert verb == "exceeds"
    assert observed == Decimal(_EXACT_COST)
    assert limit == Decimal(2**53)


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize(
    ("budget", "status", "verb"),
    [("0", 0, "is within"), ("-1", 1, "exceeds")],
)
def test_zero_cost_keeps_ordinary_six_decimals(
    tmp_path: Path, budget: str, status: int, verb: str
) -> None:
    suite, pricing = _priced(tmp_path, 0)
    code, out, err = _run(f"--max-cost-usd={budget}", suite=suite, pricing=pricing)
    assert code == status
    assert err == ""
    found, observed, limit = _cost_parts(out)
    assert found == verb
    assert observed == Decimal(0)
    assert limit == Decimal(budget)
    assert "$0.000000" in out
    assert f"${Decimal(budget):.6f}" in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1e309", 10**309),
        ("1.0e309", 10**309),
        ("+1e309", 10**309),
        ("1e308", 10**308),
        ("1.5e308", int(Decimal("1.5e308"))),
        ("1.5e309", Decimal("1.5e309")),
        ("1.50e309", Decimal("1.50e309")),
        ("-1.5e309", Decimal("-1.5e309")),
    ],
)
def test_latency_parser_keeps_magnitude_and_spelling(text: str, expected: int | Decimal) -> None:
    parsed = _parse_latency_budget(text)
    assert type(parsed) is type(expected)
    assert parsed == expected


@pytest.mark.parametrize("text", ["inf", "+inf", "-inf", "Infinity", "nan", "NaN"])
def test_nonfinite_latency_text_stays_a_float(text: str) -> None:
    parsed = _parse_latency_budget(text)
    assert type(parsed) is float
    assert math.isnan(parsed) if "nan" in text.lower() else math.isinf(parsed)


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize(
    ("flag", "limit"),
    [("1e309", 10**309), ("1.5e309", Decimal("1.5e309")), ("1e308", 10**308), ("1", 1)],
)
def test_latency_budget_contains_one_millisecond(
    tmp_path: Path, flag: str, limit: int | Decimal
) -> None:
    suite = tmp_path / "suite.json"
    _suite(suite)
    pricing = tmp_path / "zero.json"
    pricing.write_text(
        json.dumps({"mock": {"prompt_per_1k": 0, "completion_per_1k": 0}}),
        encoding="utf-8",
    )
    status, out, err = _run(f"--max-p95-latency-ms={flag}", suite=suite, pricing=pricing)
    assert status == 0
    assert err == ""
    verb, observed, printed = _latency_parts(out)
    assert verb == "is within"
    assert observed == Decimal(1)
    assert printed == Decimal(limit)
    assert "PASS latency:" in out


@pytest.mark.usefixtures("capsys_holder")
def test_ordinary_latency_over_budget_still_exits_1(tmp_path: Path) -> None:
    suite = tmp_path / "suite.json"
    _suite(suite)
    status, out, err = _run("--max-p95-latency-ms=0.5", suite=suite)
    assert status == 1
    assert err == ""
    assert "FAIL latency: p95 latency 1.000000ms exceeds budget 0.500000ms." in out


@pytest.mark.usefixtures("capsys_holder")
@pytest.mark.parametrize("flag", ["inf", "nan"])
def test_nonfinite_latency_budget_still_exits_2(tmp_path: Path, flag: str) -> None:
    suite = tmp_path / "suite.json"
    _suite(suite)
    status, out, err = _run(f"--max-p95-latency-ms={flag}", suite=suite)
    assert status == 2
    assert err == "error: max_p95_latency_ms must be a finite number\n"
    assert "latency:" not in out


def test_huge_integer_latency_budget_compares_exactly() -> None:
    one = _latency_run(1)
    huge = 10**309
    for budget in (huge, Decimal("1e309"), Decimal("1.5e309")):
        verdict = evaluate_run_budgets(one, max_p95_latency_ms=budget)
        assert verdict.passed
        verb, observed, limit = _latency_parts(verdict.reasons[0])
        assert verb == "is within"
        assert observed == Decimal(1)
        assert limit == Decimal(budget)

    same = _latency_run(huge)
    held = evaluate_run_budgets(same, max_p95_latency_ms=huge)
    assert held.passed
    assert _latency_parts(held.reasons[0]) == ("is within", Decimal(huge), Decimal(huge))
    below = evaluate_run_budgets(same, max_p95_latency_ms=huge - 1)
    assert not below.passed
    assert _latency_parts(below.reasons[0]) == ("exceeds", Decimal(huge), Decimal(huge - 1))
    fractional = Decimal("1.5e309")
    assert not evaluate_run_budgets(
        _latency_run(int(fractional) + 1), max_p95_latency_ms=fractional
    ).passed
    comparison = compare_runs(one, one, n_boot=1)
    assert evaluate_gate(comparison, max_p95_latency_ms=huge).passed
    with pytest.raises(ValueError, match="max_p95_latency_ms"):
        evaluate_run_budgets(one, max_p95_latency_ms=float("inf"))


def test_huge_cost_budget_compares_exactly() -> None:
    free = _latency_run(1, CostEstimate("mock", 0.0))
    budget = Decimal("1e309")
    held = evaluate_run_budgets(free, max_cost_usd=budget)
    assert held.passed
    assert _cost_parts(held.reasons[0]) == ("is within", Decimal(0), budget)

    equal = _latency_run(1, CostEstimate("mock", float(2**53), exact_usd=budget))
    matched = evaluate_run_budgets(equal, max_cost_usd=budget)
    assert matched.passed
    assert _cost_parts(matched.reasons[0]) == ("is within", budget, budget)

    above = Decimal(10**309 + 1)
    over = _latency_run(1, CostEstimate("mock", float(2**53), exact_usd=above))
    failed = evaluate_run_budgets(over, max_cost_usd=budget)
    assert not failed.passed
    assert _cost_parts(failed.reasons[0]) == ("exceeds", above, budget)

    negative = evaluate_run_budgets(free, max_cost_usd=Decimal("-1e309"))
    assert not negative.passed
    assert _cost_parts(negative.reasons[0])[0] == "exceeds"

    missing = evaluate_run_budgets(_latency_run(1), max_cost_usd=budget)
    assert not missing.passed
    assert "cost was not estimated" in missing.reasons[0]
    budget_text = missing.reasons[0].rsplit("$", 1)[1].removesuffix(").")
    assert Decimal(budget_text) == budget
    with pytest.raises(ValueError, match="max_cost_usd"):
        evaluate_run_budgets(free, max_cost_usd=Decimal("NaN"))


@pytest.mark.usefixtures("capsys_holder")
def test_compare_accepts_a_latency_budget_above_the_float_range(tmp_path: Path) -> None:
    suite = tmp_path / "suite.json"
    _suite(suite)
    status = main(
        [
            "compare",
            str(suite),
            "--provider",
            "mock",
            "--mock-default",
            "hi",
            "--baseline-template",
            "{input}",
            "--candidate-template",
            "{input}",
            "--max-regression",
            "0",
            "--max-p95-latency-ms",
            "1e309",
            "--no-history",
        ]
    )
    captured = _run.capsys.readouterr()  # type: ignore[attr-defined]
    assert status == 0
    assert captured.err == ""
    verb, observed, limit = _latency_parts(captured.out)
    assert verb == "is within"
    assert observed == Decimal(1)
    assert limit == 10**309
