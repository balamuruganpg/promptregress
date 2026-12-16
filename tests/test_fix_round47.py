"""Regression coverage for the nine findings in review 47."""

import json
import re
import shutil
import subprocess
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import (
    CalibrationExample,
    calibrate,
    calibrate_examples,
    format_calibration,
)
from promptregress.cli import main
from promptregress.conformal import calibrate_threshold, format_conformal, predict_pass
from promptregress.gate import evaluate_gate
from promptregress.history import append_history, load_history, make_run_record
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import (
    VariantPoint,
    format_pareto,
    pareto_from_files,
    pareto_frontier,
    pareto_to_dict,
    render_pareto_json,
)
from promptregress.providers import MockProvider
from promptregress.report import render_html, render_json, render_run_json
from promptregress.risk import load_comparison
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
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


def _record(run: RunResult) -> dict:
    return make_run_record(run, provider="mock", model="m", template="{input}")


@pytest.mark.parametrize(
    "token", ["9007199254740992.0", "9007199254740992e0", "9.007199254740992e15"]
)
def test_equivalent_case_latency_tokens_preserve_recomputed_totals(
    tmp_path: Path, token: str
) -> None:
    candidate = _run("candidate", 2**53, 1)
    original = render_json(compare_runs(_run("base", 0, 0), candidate, n_boot=1))
    rewritten = original.replace(f'"latency_ms": {2**53},', f'"latency_ms": {token},')
    assert rewritten != original and _numbers(rewritten) == _numbers(original)
    path = tmp_path / "comparison.json"
    path.write_text(rewritten, encoding="utf-8")

    loaded = load_comparison(path).candidate
    payload = _numbers(render_run_json(loaded))
    mean = Decimal("4503599627370496.5")
    assert payload["total_latency_ms"] == 2**53 + 1
    assert payload["mean_latency_ms"] == _record(loaded)["metrics"]["mean_latency_ms"] == mean
    variants = pareto_to_dict(pareto_from_files([path]))["variants"]
    assert next(row for row in variants if row["name"] == "candidate")["latency_ms"] == mean


@pytest.mark.parametrize("small", [Decimal(1), Decimal("0.5")])
def test_decimal_case_latency_round_trip_recomputes_the_same_aggregates(
    tmp_path: Path, small: Decimal
) -> None:
    original = render_run_json(_run("candidate", Decimal(2**53), small))
    path = tmp_path / "run.json"
    path.write_text(original, encoding="utf-8")
    loaded = load_run_report(path)
    payload = _numbers(render_run_json(loaded))
    assert payload["total_latency_ms"] == 2**53 + small
    assert payload["mean_latency_ms"] == (2**53 + small) / 2
    assert payload["mean_latency_ms"] == _numbers(original)["mean_latency_ms"]


@pytest.mark.parametrize("base", [2**53, 10**100])
def test_repeating_means_keep_the_same_order_in_reports_and_pareto(
    tmp_path: Path, base: int
) -> None:
    files = []
    means = []
    history_path = tmp_path / "history.jsonl"
    for name, extra in (("fast", 1), ("slow", 2)):
        run = _run(name, 3 * base + extra, 0, 0)
        path = tmp_path / f"{name}.json"
        text = render_run_json(run)
        path.write_text(text, encoding="utf-8")
        files.append(path)
        mean = _numbers(text)["mean_latency_ms"]
        assert abs(Fraction(mean) - Fraction(3 * base + extra, 3)) < Fraction(1, 100)
        means.append(mean)
        append_history(_record(run), history_path)
    assert means[0] < means[1]
    records, notes = load_history(history_path)
    assert notes == []
    assert [record["metrics"]["mean_latency_ms"] for record in records] == means

    report = pareto_from_files(files)
    variants = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert [(row["name"], row["latency_ms"], row["dominated_by"]) for row in variants] == [
        ("fast", means[0], None),
        ("slow", means[1], "fast"),
    ]


def test_pareto_increases_json_precision_for_nearby_repeating_axes() -> None:
    fast = Fraction(1, 3)
    slow = fast + Fraction(1, 10**80 + 1)
    report = pareto_frontier(
        [
            VariantPoint("fast", 1.0, latency_ms=0.3, exact_latency_ms=fast),
            VariantPoint("slow", 1.0, latency_ms=0.3, exact_latency_ms=slow),
        ]
    )
    rows = _numbers(render_pareto_json(pareto_to_dict(report)))["variants"]
    assert rows[0]["latency_ms"] < rows[1]["latency_ms"]
    assert rows[1]["dominated_by"] == "fast"


def test_html_latency_sort_orders_exact_values_and_keeps_ties_stable() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the embedded report script")
    comparison = compare_runs(
        _run("base", 0, 0, 0, 0),
        _run("candidate", 2**53 + 1, 2**53, Decimal("1e400"), 2**53),
        n_boot=1,
    )
    page = render_html(comparison, evaluate_gate(comparison))
    groups = [
        dict(re.findall(r'(data-[\w-]+)="([^"]*)"', group))
        for group in re.findall(r'<tbody class="case" ([^>]*)>', page)
    ]
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = """
const groups = ATTRIBUTES.map(attrs => ({
    getAttribute: key => attrs[key],
    classList: {toggle() {}},
}));
let click;
const button = {
    addEventListener(event, handler) { if (event === "click") click = handler; },
    getAttribute: () => "latency",
    closest: () => null,
};
const order = [];
const table = {
    querySelectorAll(selector) {
        if (selector === "tbody.case") return groups;
        if (selector === "thead button[data-sort]") return [button];
        return [];
    },
    appendChild(group) { order.push(group.getAttribute("data-case-id")); },
};
const controls = {value: "", addEventListener() {}};
global.document = {
    getElementById(id) {
        if (id === "case-results") return {querySelector: () => table};
        if (id === "case-outcome") return {...controls, value: "all"};
        return controls;
    },
};
"""
    result = subprocess.run(
        [node],
        input=harness.replace("ATTRIBUTES", json.dumps(groups))
        + script
        + "click.call(button); click.call(button); console.log(JSON.stringify(order));",
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == ["1", "3", "0", "2", "2", "0", "1", "3"]


def test_comparison_prints_small_costs_consistently_with_json_and_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite, pricing, report, md, html = (
        tmp_path / name
        for name in ("suite.json", "prices.json", "report.json", "report.md", "report.html")
    )
    suite.write_text(
        '{"name":"s","cases":[{"id":"x","input":"p","reference":"ok",'
        '"assertions":[{"kind":"exact_match"}]}]}',
        encoding="utf-8",
    )
    pricing.write_text(
        '{"mock":{"prompt_per_1k":0.0000001,"completion_per_1k":0}}', encoding="utf-8"
    )
    assert (
        main(
            [
                "compare",
                str(suite),
                "--provider",
                "mock",
                "--mock-default",
                "ok",
                "--baseline-template",
                "{input}",
                "--candidate-template",
                "extra words {input}",
                "--pricing",
                str(pricing),
                "--max-cost-usd",
                "5e-10",
                "--no-history",
                "--report-json",
                str(report),
                "--report-md",
                str(md),
                "--report-html",
                str(html),
            ]
        )
        == 1
    )
    stdout = capsys.readouterr().out
    costs = _numbers(report.read_text(encoding="utf-8"))["cost"]
    expected = [costs["baseline"]["usd"], costs["candidate"]["usd"], costs["delta_usd"]]
    shown = re.findall(
        r"^(?:baseline_cost_usd|candidate_cost_usd|cost_delta_usd)=(\S+)", stdout, re.M
    )
    markdown = md.read_text(encoding="utf-8").split("## Estimated cost", 1)[1]
    markdown_cells = re.findall(
        r"^\| (?:baseline|candidate|delta .*?) \|[^|]*\|\s+([^\s|]+)", markdown, re.M
    )
    html_costs = (
        html.read_text(encoding="utf-8")
        .split("<h2>Estimated cost</h2>", 1)[1]
        .split("</section>", 1)[0]
    )
    html_cells = re.findall(r'<td class="num">([^<]+)</td>', html_costs)
    assert list(map(Decimal, shown)) == list(map(Decimal, markdown_cells)) == expected
    assert list(map(Decimal, html_cells)) == expected
    assert "$0.0000000013 exceeds budget $0.0000000005" in stdout


def test_pareto_text_keeps_tiny_costs_and_latencies_distinct(tmp_path: Path) -> None:
    files = []
    for name, amount in (("fast", Decimal("1e-400")), ("slow", Decimal("2e-400"))):
        run = replace(_run(name, amount), cost=CostEstimate("m", amount))
        path = tmp_path / f"{name}.json"
        path.write_text(render_run_json(run), encoding="utf-8")
        files.append(path)
    report = pareto_from_files(files)
    fast, slow = [line.split() for line in format_pareto(report).splitlines()[-2:]]
    assert list(map(Decimal, fast[2:4])) == [Decimal("1e-400")] * 2
    assert list(map(Decimal, slow[2:4])) == [Decimal("2e-400")] * 2
    assert fast[4:] == ["yes", "-"]
    assert slow[4:] == ["no", "fast"]


@pytest.mark.parametrize("alpha", [0.4999999, 1e-8, 0.99999999])
def test_printed_conformal_alpha_reproduces_the_fit(alpha: float) -> None:
    fit = calibrate_threshold([0.5], [0], alpha)
    text = dict(line.split("=", 1) for line in format_conformal(fit)[1:])
    assert calibrate_threshold([0.5], [0], float(text["alpha"])) == fit


def test_calibration_table_scores_reproduce_the_conformal_error() -> None:
    text = format_calibration(calibrate([0.90000001, 0.90000002], [0.0, 0.0], conformal_alpha=0.5))
    conformal = dict(line.split("=", 1) for line in text.split("\n\n")[1].splitlines()[1:])
    scores = [float(line.split("|")[2]) for line in text.splitlines() if line.startswith("| 0.")]
    assert len(scores) == 2
    assert (
        sum(predict_pass(score, float(conformal["threshold"])) for score in scores) / 2
        == (float(conformal["empirical_error"]))
        == 0.5
    )


def test_calibration_cli_bins_equivalent_json_human_labels_identically(tmp_path: Path) -> None:
    labels, out = tmp_path / "labels.jsonl", tmp_path / "calibration.json"
    labels.write_text(
        '{"input":"one","output":"ok","human_score":1000000000000000105}\n'
        '{"input":"two","output":"ok","human_score":1000000000000000105e0}\n',
        encoding="utf-8",
    )
    assert (
        main(
            [
                "calibrate",
                str(labels),
                "--rubric",
                "grade",
                "--judge-provider",
                "mock",
                "--mock-rules",
                '[["","0"]]',
                "--threshold",
                "1000000000000000100",
                "--conformal-alpha",
                "0.5",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    payload = _numbers(out.read_text(encoding="utf-8"))
    assert payload["rows"][0] == payload["rows"][1]
    assert payload["human_only"] == 2
    assert payload["both_fail"] == payload["conformal"]["n"] == 0
    assert payload["conformal"]["threshold"] is None


@pytest.mark.parametrize("template", ["{}", '{{"score":{}}}', '{{"score":"{}"}}', "Score: {}"])
@pytest.mark.parametrize("number", ["1.00000000000000001", "-1e-400", "1e+999999999999999999999"])
def test_judge_checks_original_digits_in_calibration_and_suite_scoring(
    template: str, number: str
) -> None:
    judge = MockProvider(default=template.format(number))
    calibration = calibrate_examples([CalibrationExample("p", "ok", 1)], judge, "grade")
    assert calibration.judge_scores == [0.0]
    assert calibration.both_pass == 0
    assert len(calibration.notes) == 1 and "[0, 1]" in calibration.notes[0]

    case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
    result = run_suite(
        Suite("s", [case]), MockProvider(default="ok"), "r", context=ScoringContext(judge=judge)
    )
    assert not result.results[0].passed
    junit = ElementTree.fromstring(render_junit_xml([result])).find("testsuite")
    assert junit is not None and junit.get("failures") == "1"


@pytest.mark.parametrize("number", ["1e-999999999999999999999", "-0e-999999999999999999999"])
def test_judge_accepts_valid_scores_whose_exponents_exceed_decimal_range(number: str) -> None:
    judge = MockProvider(default=f'{{"score":{number}}}')
    report = calibrate_examples([CalibrationExample("p", "ok", 0)], judge, "grade")
    assert report.judge_scores == [0.0]
    assert report.notes == []
