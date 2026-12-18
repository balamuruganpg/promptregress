"""Regression coverage for all ten findings in review 52."""

import json
import math
import re
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.audit import audit_comparison_files
from promptregress.calibration import calibrate, render_calibration_json
from promptregress.cli import _run_summary
from promptregress.conformal import calibrate_threshold, format_conformal
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.history import (
    format_history_table,
    load_history,
    make_compare_record,
    make_run_record,
    render_trend_html,
    suite_points,
)
from promptregress.irt import load_run_report, run_from_dict
from promptregress.junit_xml import render_junit_xml
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import (
    VariantPoint,
    dominates,
    format_pareto,
    pareto_from_files,
    pareto_frontier,
    pareto_to_dict,
    render_pareto_json,
)
from promptregress.providers import MockProvider
from promptregress.report import (
    format_text,
    render_html,
    render_json,
    render_markdown,
    render_run_json,
    run_to_dict,
)
from promptregress.runner import run_suite
from promptregress.scorers import EXACT_KINDS, SCORERS, ScoringContext, register_scorer
from promptregress.stats import compare_runs


def _numbers(text: str) -> dict:
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


def _run(name: str, *latencies: int | float | Decimal) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _save(path: Path, run: RunResult) -> Path:
    file = path / f"{run.config_name}.json"
    file.write_text(render_run_json(run), encoding="utf-8")
    return file


@pytest.mark.parametrize("field", ["score", "scores", "sample_scores", "judge_scores"])
def test_audit_uses_restored_case_score_in_digest(tmp_path: Path, field: str) -> None:
    def side(name: str) -> dict:
        rows = [
            {"case_id": str(i), "score": s, "passed": i != 0 and bool(s)}
            for i, s in enumerate([0.5, 1, 0, 1, 0])
        ]
        row = rows[0]
        if field != "score":
            row["score"] = 0.0
            row[field] = {
                "scores": {"llm_judge": 0.5},
                "sample_scores": [0.5],
                "judge_scores": [["judge", 0.5]],
            }[field]
        return {"config_name": name, "results": rows}

    source = json.dumps({"baseline": side("baseline"), "candidate": side("candidate")})
    paths = [tmp_path / f"audit-{i}.json" for i in range(3)]
    for path, token in zip(
        paths, ["0.5", "0.49999999999999999", "0.49999999999999994"], strict=True
    ):
        path.write_text(source.replace("0.5", token, 1), encoding="utf-8")
    report = audit_comparison_files(paths)
    assert (report.n_comparisons, report.n_configs) == (2, 4)
    assert report.comparison_paths == tuple(map(str, paths[:2]))


@pytest.mark.parametrize("places", [100, 320, 1000])
def test_repeating_latency_means_remain_ordered_across_outputs(tmp_path: Path, places: int) -> None:
    fast = _run("fast", 2, 0, 0)
    slow = _run("slow", 2, Decimal(f"2e-{places}"), 0)
    comparison = compare_runs(fast, slow, n_boot=1)
    files = [_save(tmp_path, run) for run in (fast, slow)]
    key = "mean_latency_ms"
    means = [_numbers(file.read_text())[key] for file in files]
    assert means[0] < means[1]
    assert [run_to_dict(run)[key] for run in (fast, slow)] == means
    data = _numbers(render_json(comparison))
    assert [data[side][key] for side in ("baseline", "candidate")] == means
    printed = re.findall(r"\w+_mean_latency_ms=(\S+)", format_text(comparison))
    assert list(map(Decimal, printed)) == means
    h1 = make_run_record(fast, provider="mock", model="mock", template="p")
    h2 = make_compare_record(
        comparison,
        provider="mock",
        model="mock",
        baseline_template="p",
        candidate_template="p",
        gate_passed=True,
    )
    assert [h1["metrics"][key], h2["metrics"][key]] == means
    rows = _numbers(render_pareto_json(pareto_to_dict(pareto_from_files(files))))["variants"]
    assert [row["latency_ms"] for row in rows] == means
    assert rows[1]["dominated_by"] == "fast"


def test_comparison_adapts_to_latency_precision_beyond_binary64(tmp_path: Path) -> None:
    fast = _run("fast", 2, 0, 0)
    slow = _run("slow", 2, Decimal("2e-1500"), 0)
    comparison = compare_runs(fast, slow, n_boot=1)
    data = _numbers(render_json(comparison))
    means = [data[side]["mean_latency_ms"] for side in ("baseline", "candidate")]
    assert means[0] < means[1]
    assert (
        list(map(Decimal, re.findall(r"\w+_mean_latency_ms=(\S+)", format_text(comparison))))
        == means
    )
    verdict = evaluate_gate(comparison)
    for rendered in (render_markdown(comparison, verdict), render_html(comparison, verdict)):
        assert all(str(mean) in rendered for mean in means)
    history = make_compare_record(
        comparison,
        provider="mock",
        model="mock",
        baseline_template="p",
        candidate_template="p",
        gate_passed=True,
    )
    assert history["metrics"]["mean_latency_ms"] == means[1]
    files = [_save(tmp_path, run) for run in (fast, slow)]
    rows = _numbers(render_pareto_json(pareto_to_dict(pareto_from_files(files))))["variants"]
    assert [row["latency_ms"] for row in rows] == means
    assert rows[1]["dominated_by"] == "fast"


def test_pareto_cost_text_uses_published_decimal_amount(tmp_path: Path) -> None:
    runs = [
        replace(_run(name, 1), cost=CostEstimate("m", cost))
        for name, cost in [("a", 1e23), ("b", 1e24)]
    ]
    report = pareto_from_files([_save(tmp_path, run) for run in runs])
    data = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    shown = [Decimal(line.split()[2]) for line in format_pareto(report).splitlines()[-2:]]
    assert shown == [row["cost"] for row in data] == [Decimal("1e23"), Decimal("1e24")]


@pytest.mark.parametrize(
    "amount,budget,expected",
    [
        (Decimal("0.3"), 0.3, True),
        (Decimal("0.30000000000000001"), 0.3, True),
        (Decimal("0.3000000000000001"), 0.3, False),
        (Decimal("1e-400"), 0.0, False),
        (Decimal("0.30000000000000001"), Decimal("0.3"), False),
    ],
)
def test_cost_budget_survives_report_round_trip(
    tmp_path: Path, amount: Decimal, budget: float | Decimal, expected: bool
) -> None:
    run = replace(_run("run", 1), cost=CostEstimate("m", amount))
    restored = load_run_report(_save(tmp_path, run))
    for result in (run, restored, run_from_dict(run_to_dict(run))):
        assert result.cost is not None and result.cost.decimal_usd == amount
        assert evaluate_run_budgets(result, max_cost_usd=budget).passed == expected


@pytest.mark.parametrize("axis", ["cost", "latency"])
def test_pareto_public_points_preserve_adjacent_integers(axis: str) -> None:
    a, b = [
        VariantPoint(name, 1.0, value if axis == "cost" else 1, value if axis == "latency" else 1)
        for name, value in [("a", 2**53), ("b", 2**53 + 1)]
    ]
    assert dominates(a, b, ["score", "cost", "latency"])
    report = pareto_frontier([a, b])
    assert [(row.on_frontier, row.dominated_by) for row in report.rows] == [
        (True, None),
        (False, "a"),
    ]
    key = "cost" if axis == "cost" else "latency_ms"
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert [row[key] for row in rows] == [2**53, 2**53 + 1]
    index = 2 if axis == "cost" else 3
    assert [Decimal(line.split()[index]) for line in format_pareto(report).splitlines()[-2:]] == [
        2**53,
        2**53 + 1,
    ]


@pytest.mark.parametrize(
    "before,after,equivalent",
    [
        ("0.5", "0.50000000000000001", "50000000000000001e-17"),
        ("0.1", "0.100000000000000001", "100000000000000001e-18"),
        ("9007199254740992", "9007199254740993", "9007199254740993.0"),
    ],
)
def test_history_and_trend_keep_exact_source_scores(
    tmp_path: Path, before: str, after: str, equivalent: str
) -> None:
    tokens = [before] * 4 + [after, equivalent] * 2
    path = tmp_path / "trend.jsonl"
    path.write_text(
        "".join(
            '{"timestamp":"t' + str(i) + '","command":"run","suite":"s",'
            '"metrics":{"mean_score":' + token + "}}\n"
            for i, token in enumerate(tokens)
        ),
        encoding="utf-8",
    )
    records, notes = load_history(path)
    assert not notes
    expected = list(map(Decimal, tokens))
    history = re.findall(r"mean_score=(\S+)", format_history_table(records))
    assert list(map(Decimal, history)) == expected
    points = suite_points(records, "s")
    assert [score for _, score in points] == expected
    trend = re.findall(r'<td class="num">([^<]+)</td>', render_trend_html("s", points))
    assert list(map(Decimal, trend)) == expected


def test_repeated_exact_assertion_mean_preserves_failing_detail() -> None:
    kind = "review52_exact"
    try:

        @register_scorer(kind, exact=True)
        def exact_probe(output, case, assertion):
            return assertion.params["value"]

        low = math.nextafter(0.999, 0)
        case = Case(
            "x", "p", None, [AssertionSpec(kind, params={"value": value}) for value in (low, 0.999)]
        )
        run = run_suite(Suite("s", [case]), MockProvider(default="ok"), "exact")
        assert not run.results[0].passed
        assert run.results[0].scores[kind] == low
        for result in (run, run_from_dict(run_to_dict(run))):
            failure = ElementTree.fromstring(render_junit_xml([result])).find(".//failure")
            assert failure is not None and f"{kind}=" in failure.get("message", "")
    finally:
        SCORERS.pop(kind, None)
        EXACT_KINDS.discard(kind)


@pytest.mark.parametrize("alpha", [Decimal("0.1"), Decimal("0.3")])
def test_conformal_api_bound_matches_exact_rank(alpha: Decimal) -> None:
    fit = calibrate_threshold([0.1] * 9, [0] * 9, alpha)
    exact = Fraction(alpha)
    assert exact <= fit.guaranteed_bound <= alpha
    fields = dict(line.split("=", 1) for line in format_conformal(fit)[1:])
    assert Fraction(fields["guaranteed_bound"]) == Fraction(fit.guaranteed_bound) == exact


def test_overflow_calibration_keeps_ordinary_score_rows_and_classifications() -> None:
    cut = Decimal("0.100000000000000001")
    alone = calibrate([0.1], [0.0], threshold=cut)
    mixed = calibrate([0.1, sys.float_info.max], [0.0, -sys.float_info.max], threshold=cut)
    assert (alone.judge_only, alone.both_fail) == (0, 1)
    assert (mixed.judge_only, mixed.both_fail) == (1, 1)
    a = _numbers(render_calibration_json(alone))["rows"][0]
    b = _numbers(render_calibration_json(mixed))["rows"][0]
    assert a == b and a["judge_score"] == Decimal("0.1")
    data = [
        _numbers(render_calibration_json(calibrate([sys.float_info.max], [label])))
        for label in (-1, -1.0, Decimal(-1))
    ]
    assert all(row["rows"] == data[0]["rows"] for row in data)
    assert all(row["mae"] == int(sys.float_info.max) + 1 for row in data)


def test_human_stability_reports_preserve_nonzero_deviations() -> None:
    suite = Suite(
        "s", [Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])]
    )

    def sampled(name: str, first: str) -> RunResult:
        provider = MockProvider(rules=[("p", ["first", "second"])], vary=True)
        judge = MockProvider(rules=[("\nOutput: first\n", first)], default="0")
        return run_suite(suite, provider, name, samples=2, context=ScoringContext(judge=judge))

    stable, variable = sampled("stable", "0"), sampled("variable", "1e-200")
    expected = Decimal("5e-201")
    assert _numbers(render_run_json(variable))["stability"]["mean_within_case_sd"] == expected
    summary = re.search(r"mean_within_case_sd=(\S+)", _run_summary(variable))
    assert summary is not None and Decimal(summary.group(1)) == expected
    comparison = compare_runs(stable, variable, n_boot=1)
    text = format_text(comparison)
    assert list(map(Decimal, re.findall(r"\w+_mean_within_case_sd=(\S+)", text))) == [0, expected]
    assert list(map(Decimal, re.findall(r"least_stable:\n- x (\S+)", text))) == [0, expected]
    markdown = render_markdown(comparison, evaluate_gate(comparison))
    assert list(
        map(
            Decimal,
            re.findall(r"\| (?:stable|variable|x) \| (\S+) \|", markdown.split("## Stability")[1]),
        )
    )[:4] == [0, expected, 0, expected]
    html = (
        render_html(comparison, evaluate_gate(comparison))
        .split("<h2>Stability</h2>")[1]
        .split("</section>")[0]
    )
    assert list(map(Decimal, re.findall(r'<td class="num">([^<]+)</td>', html))) == [
        0,
        expected,
        0,
        expected,
    ]
