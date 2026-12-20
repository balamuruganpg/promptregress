"""Regression coverage for the twelve findings in review 51."""

import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import calibrate, format_calibration, render_calibration_json
from promptregress.changepoint import detect_changepoint
from promptregress.conformal import calibrate_threshold, format_conformal
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import append_history, load_history, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import (
    format_pareto,
    pareto_from_files,
    pareto_to_dict,
    render_pareto_json,
)
from promptregress.providers import MockProvider
from promptregress.report import (
    comparison_to_dict,
    format_text,
    render_html,
    render_json,
    render_markdown,
    render_run_json,
    run_to_dict,
)
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext
from promptregress.stats import compare_runs


def _run(name: str, *latencies: int | float | Decimal) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _numbers(text: str) -> dict:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


def _sampled_run(first: str, second: str) -> RunResult:
    case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
    judge = MockProvider(rules=[("\nOutput: first\n", first)], default=second)
    provider = MockProvider(rules=[("p", ["first", "second"])], vary=True)
    return run_suite(
        Suite("s", [case]), provider, "r", samples=2, context=ScoringContext(judge=judge)
    )


def _ensemble_run(first: str, second: str) -> RunResult:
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
                        {"provider": "mock", "model": "A", "mock_default": first},
                        {"provider": "mock", "model": "B", "mock_default": second},
                    ],
                },
            )
        ],
    )
    return run_suite(Suite("s", [case]), MockProvider(default="ok"), "r")


def test_default_latency_dicts_keep_the_exact_published_budget() -> None:
    latency = 2**48 + 0.0625
    run = _run("b", latency)
    comparison = compare_runs(_run("a", 0), run, n_boot=1)
    for data in (
        run_to_dict(run),
        comparison_to_dict(comparison, evaluate_gate(comparison))["candidate"],
    ):
        # The dictionary may contain Decimal values, as with exact cost amounts.
        exported = _numbers(_dumps_with_decimals(data))
        keys = ("total_latency_ms", "mean_latency_ms", "p95_latency_ms")
        assert [exported[key] for key in keys] == [Decimal.from_float(latency)] * 3
        assert evaluate_run_budgets(run, max_p95_latency_ms=exported["p95_latency_ms"]).passed
        assert evaluate_gate(comparison, max_p95_latency_ms=exported["p95_latency_ms"]).passed


def test_explicit_exact_latency_dicts_keep_decimal_totals_and_means() -> None:
    run = _run("b", Decimal("0.1"))
    comparison = compare_runs(_run("a", 0), run, n_boot=1)
    for data in (
        run_to_dict(run, exact_latency=True),
        comparison_to_dict(comparison, evaluate_gate(comparison), exact_costs=True)["candidate"],
    ):
        assert Fraction(data["results"][0]["latency_ms"]) == Fraction(1, 10)
        for key in ("total_latency_ms", "mean_latency_ms", "p95_latency_ms"):
            assert Fraction(data[key]) == Fraction(1, 10)


@pytest.mark.parametrize("places", [40, 60])
def test_repeating_mean_order_in_report_history_and_pareto(tmp_path: Path, places: int) -> None:
    runs = [
        _run("fastest", Decimal("1." + "9" * (places - 1) + "8"), 0, 0),
        _run("fast", 2, 0, 0),
        _run("slow", 2, Decimal(f"2e-{places}"), 0),
    ]
    paths = [tmp_path / f"{run.config_name}.json" for run in runs]
    history = tmp_path / "history.jsonl"
    means = []
    for run, path in zip(runs, paths, strict=True):
        path.write_text(render_run_json(run), encoding="utf-8")
        means.append(_numbers(path.read_text())["mean_latency_ms"])
        append_history(
            make_run_record(run, provider="mock", model="mock", template="{input}"), history
        )
    records, notes = load_history(history)
    assert not notes
    assert [record["metrics"]["mean_latency_ms"] for record in records] == means
    assert means[0] < means[1] < means[2]
    variants = _numbers(render_pareto_json(pareto_to_dict(pareto_from_files(paths))))["variants"]
    by_name = {row["name"]: row for row in variants}
    assert [by_name[run.config_name]["latency_ms"] for run in runs] == means
    assert [by_name[run.config_name]["dominated_by"] for run in runs] == [
        None,
        "fastest",
        "fast",
    ]
    comparison = compare_runs(runs[1], runs[2], n_boot=1)
    fields = dict(
        line.split("=", 1)
        for line in format_text(comparison).splitlines()
        if "_mean_latency_ms=" in line
    )
    assert (
        Decimal(fields["baseline_mean_latency_ms"])
        == means[1]
        < Decimal(fields["candidate_mean_latency_ms"])
        == means[2]
    )


def test_rounded_cost_delta_matches_published_costs() -> None:
    baseline = replace(_run("a", 1), cost=CostEstimate("m", 1.0))
    candidate = replace(_run("b", 1), cost=CostEstimate("m", 1e20))
    comparison = compare_runs(baseline, candidate, n_boot=1)
    costs = _numbers(
        _dumps_with_decimals(
            comparison_to_dict(comparison, evaluate_gate(comparison), exact_costs=False)
        )
    )["cost"]
    expected = Fraction(costs["candidate"]["usd"]) - Fraction(costs["baseline"]["usd"])
    assert Fraction(costs["delta_usd"]) == expected == 10**20 - 1


@pytest.mark.parametrize(
    "before,token",
    [
        ("9007199254740992", "9007199254740993"),
        ("9007199254740992", "9007199254740993.0"),
        ("9007199254740992", "9007199254740993e0"),
        ("99999999999999999999999", "1e23"),
        ("99999999999999999999999", "100000000000000000000000.0"),
        ("0.1", "1.1"),
        ("0.1000", "11e-1"),
    ],
)
def test_changepoint_keeps_equal_json_number_spellings(
    tmp_path: Path, before: str, token: str
) -> None:
    path = tmp_path / "h.jsonl"
    path.write_text(
        "".join(
            '{"command":"run","suite":"s","timestamp":"t","metrics":{"mean_score":' + score + "}}\n"
            for score in [before] * 4 + [token] * 4
        ),
        encoding="utf-8",
    )
    records, notes = load_history(path)
    assert not notes
    fit = detect_changepoint(records, permutations=5)
    assert fit.change_index == 4 and fit.mean_shift == 1.0
    assert fit.exact_after_mean - fit.exact_before_mean == 1


def test_run_reload_preserves_below_floor_sample_score(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    token = "0.49999999999999999"
    path.write_text(
        '{"suite_name":"s","config_name":"r","results":['
        '{"case_id":"x","output":"ok","score":T,"scores":{"llm_judge":T},'
        '"passed":false,"latency_ms":1,"sample_scores":[T],'
        '"sample_outputs":["ok"],"n_samples":1}]}'.replace("T", token),
        encoding="utf-8",
    )
    run = load_run_report(path)
    row = run.results[0]
    assert row.score == row.scores["llm_judge"] == row.sample_scores[0] == math.nextafter(0.5, 0)
    assert not row.passed
    assert ElementTree.fromstring(render_junit_xml([run])).find(".//failure") is not None
    exported = _numbers(render_run_json(run))["results"][0]
    assert exported["sample_scores"][0] == Decimal(token) < Decimal("0.5")
    assert exported["score"] == Decimal("0.49999999999999994")


@pytest.mark.parametrize("make_run", [_ensemble_run, _sampled_run])
def test_judge_means_preserve_below_floor_ordinary_float_scores(
    make_run: Callable[[str, str], RunResult],
) -> None:
    run = make_run("0.49999999999999994", "0.5")
    row = run.results[0]
    assert row.score == row.scores["llm_judge"] == math.nextafter(0.5, 0)
    assert not row.passed
    assert ElementTree.fromstring(render_junit_xml([run])).find(".//failure") is not None


@pytest.mark.parametrize(("first", "second"), [("0.49999999999999994", "0.5"), ("1e-200", "0")])
def test_sample_population_sd_uses_recorded_scores(first: str, second: str) -> None:
    run = _sampled_run(first, second)
    row = run.results[0]
    expected = float(abs(Fraction(first) - Fraction(second)) / 2)
    assert row.score_sd == expected > 0
    assert json.loads(render_run_json(run))["stability"]["mean_within_case_sd"] == expected


def test_judge_agreement_human_reports_keep_disagreement() -> None:
    run = _ensemble_run("0.49999999999999994", "0.5")
    comparison = compare_runs(replace(run, config_name="a"), run, n_boot=1)
    agreement = _numbers(render_json(comparison))["judge_agreement"][1]
    expected = agreement["mean_pairwise_abs"]
    assert expected > 0 and agreement["fleiss_kappa"] == -1
    text = format_text(comparison)
    printed = re.search(
        r"mean_pairwise_abs=([^ ]+) .*per_judge_mean=mock/A:([^,]+),mock/B:([^\n]+)", text
    )
    assert printed is not None
    assert tuple(map(Decimal, printed.groups())) == (
        expected,
        Decimal("0.49999999999999994"),
        Decimal("0.5"),
    )
    for output in (
        render_markdown(comparison, evaluate_gate(comparison)),
        render_html(comparison, evaluate_gate(comparison)),
    ):
        assert str(expected).lower() in output.lower()
        assert "mock/A 0.49999999999999994; mock/B 0.500000" in output


def test_overflow_calibration_mae_can_be_recomputed_from_published_rows() -> None:
    report = calibrate([sys.float_info.max], [-1.0])
    table, appended = format_calibration(report).split("\n\n{", 1)
    human, judge = table.splitlines()[-1].strip("|").split("|")
    assert (
        abs(Fraction(Decimal(judge.strip())) - Fraction(Decimal(human.strip())))
        == int(sys.float_info.max) + 1
    )
    for output in (render_calibration_json(report), "{" + appended):
        data = _numbers(output)
        row = data["rows"][0]
        assert row["judge_score"] == Decimal.from_float(sys.float_info.max)
        assert (
            Fraction(data["mae"])
            == abs(Fraction(row["judge_score"]) - Fraction(row["human_score"]))
            == int(sys.float_info.max) + 1
        )


@pytest.mark.parametrize(
    "alpha", [Decimal("0.3333333333333333333333333333333334"), Decimal("0.4"), 0.4]
)
def test_conformal_bound_rounds_conservatively_at_decimal_alpha(alpha: float | Decimal) -> None:
    fit = calibrate_threshold([0.1, 0.2], [0, 0], alpha)
    fields = dict(line.split("=", 1) for line in format_conformal(fit)[1:])
    assert fit.n == 2 and fit.threshold == 0.2
    bound = Fraction(fields["guaranteed_bound"])
    assert Fraction(1, 3) <= bound <= Fraction(alpha)
    data = _numbers(render_calibration_json(calibrate([0.1, 0.2], [0, 0], conformal_alpha=alpha)))
    assert Fraction(data["conformal"]["guaranteed_bound"]) == bound


def test_pareto_score_axes_keep_exact_dominance_distinction(tmp_path: Path) -> None:
    better = _run("better", 1, 1)
    worse = _run("worse", 1, 1)
    worse.results[1] = replace(worse.results[1], score=math.nextafter(1.0, 0.0))
    paths = [tmp_path / f"{run.config_name}.json" for run in (better, worse)]
    for run, path in zip((better, worse), paths, strict=True):
        path.write_text(render_run_json(run), encoding="utf-8")
    report = pareto_from_files(paths)
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert rows[0]["score"] == 1 > rows[1]["score"]
    assert rows[0]["latency_ms"] == rows[1]["latency_ms"] == 1
    assert rows[1]["dominated_by"] == "better"
    printed = [Decimal(line.split()[1]) for line in format_pareto(report).splitlines()[-2:]]
    assert printed[0] > printed[1]
