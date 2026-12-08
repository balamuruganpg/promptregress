"""Regression coverage for the six review 36 findings."""

import json
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree.ElementTree import fromstring

import pytest

from promptregress.cli import main
from promptregress.gate import evaluate_gate
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.models import CaseResult, RunResult
from promptregress.pricing import ModelPrice, estimate_cost
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs, paired_bootstrap_ci


def _priced_run(name: str, tokens: int, rate: float = 5e-324) -> RunResult:
    row = CaseResult("x", "", {}, 1.0, True, 1.0, completion_tokens=tokens)
    run = RunResult("probe", name, [row])
    return replace(run, cost=estimate_cost(run, "m", {"m": ModelPrice(0, rate)}))


def _score_run(name: str, scores: list[float]) -> RunResult:
    rows = [CaseResult(str(i), "", {}, score, True, 0.0) for i, score in enumerate(scores)]
    return RunResult("probe", name, rows)


def test_cli_accepts_a_budget_equal_to_the_saved_subfloat_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite.json"
    case = {"id": "a", "input": "q", "reference": "x", "assertions": [{"kind": "exact_match"}]}
    suite.write_text(json.dumps({"name": "probe", "cases": [case]}))
    rates = tmp_path / "rates.json"
    rates.write_text('{"mock":{"prompt_per_1k":0,"completion_per_1k":5e-324}}')
    output = tmp_path / "run.json"
    command = [
        "run",
        str(suite),
        "--provider",
        "mock",
        "--mock-default",
        "x",
        "--pricing",
        str(rates),
        "--config-name",
        "probe",
        "--out",
        str(output),
        "--no-history",
        "--max-cost-usd",
    ]

    assert main([*command, "0"]) == 1
    assert "FAIL cost:" in capsys.readouterr().out
    cost = json.loads(output.read_text(), parse_float=Decimal)["cost"]["usd"]
    assert Fraction(cost) == Fraction(5e-324) / 1000
    assert main([*command, str(cost)]) == 0
    assert "PASS cost:" in capsys.readouterr().out
    assert main([*command, "5e-324"]) == 0


def test_saved_comparison_cost_delta_rounds_once(tmp_path: Path) -> None:
    result = compare_runs(_priced_run("baseline", 501), _priced_run("candidate", 1499), n_boot=2)
    path = tmp_path / "comparison.json"
    write_json(result, path)
    for _ in range(2):
        cost = json.loads(path.read_text(), parse_float=Decimal)["cost"]
        exact_delta = Fraction(cost["candidate"]["usd"]) - Fraction(cost["baseline"]["usd"])
        assert float(exact_delta) == 5e-324
        assert cost["delta_usd"] == Decimal("5e-324")
        write_json(load_comparison(path), path)


def test_scaled_bootstrap_preserves_significant_positive_lower_bound() -> None:
    scores = [1e308, 1e-10, 0.0]
    baseline = _score_run("baseline", [0.0] * 3)
    candidate = _score_run("candidate", scores)
    result = compare_runs(baseline, candidate, n_boot=2, seed=376, alpha=1e-100)
    expected = paired_bootstrap_ci(scores, n_boot=2, seed=376, alpha=1e-100)
    assert expected == (5e-111, 1e-10)
    assert (result.ci_low, result.ci_high) == expected
    assert evaluate_gate(result, require_significant=True).passed


def test_bca_preserves_bias_correction_for_extreme_confidence() -> None:
    scores = [1.0, 0.875, 0.125, 0.0]
    baseline = _score_run("baseline", [0.0] * 4)
    candidate = _score_run("candidate", scores)
    result = compare_runs(baseline, candidate, n_boot=53, seed=1, alpha=1e-18, ci_method="bca")
    assert result.ci_low == pytest.approx(4.3469668859396795e-18, rel=1e-12, abs=0)
    assert result.ci_high == 1.0
    assert result.details == []


def test_pareto_free_run_dominates_an_identical_subfloat_cost_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    free, paid = tmp_path / "free.json", tmp_path / "paid.json"
    write_run_json(_priced_run("free", 1, rate=0.0), free)
    write_run_json(_priced_run("paid", 1), paid)

    assert main(["pareto", str(free), str(paid)]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    outcomes = {row[0]: row[-2:] for row in rows if row and row[0] in {"free", "paid"}}
    assert outcomes == {"free": ["yes", "-"], "paid": ["no", "free"]}


def test_junit_times_survive_round_trip_with_large_integer_latency(tmp_path: Path) -> None:
    latency = 2**53 + 3
    run = RunResult("probe", "config", [CaseResult("x", "", {}, 1.0, True, latency)])
    path = tmp_path / "run.json"
    write_run_json(run, path)
    reloaded = load_run_report(path)

    direct = render_junit_xml([run])
    suite = fromstring(direct).find("testsuite")
    assert suite is not None and suite.get("time") == "9007199254740.994141"
    case = suite.find("testcase")
    assert case is not None and case.get("time") == suite.get("time")
    assert render_junit_xml([reloaded]) == direct
    assert reloaded.results[0].latency_ms == latency
