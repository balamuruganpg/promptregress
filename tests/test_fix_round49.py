"""Regression coverage for the ten precision findings in review 49."""

import json
import math
import re
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress.calibration import calibrate, pearson, render_calibration_json, spearman
from promptregress.cli import _run_summary, main
from promptregress.conformal import calibrate_threshold, format_conformal
from promptregress.gate import evaluate_gate, evaluate_run_budgets
from promptregress.irt import run_from_dict
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import load_suite
from promptregress.models import AssertionSpec, Case, CaseResult, CostEstimate, RunResult, Suite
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
from promptregress.scorers import ScoringContext, score_case
from promptregress.select import select_suite
from promptregress.stats import compare_runs
from promptregress.synth import write_suite


def _numbers(text: str) -> dict:
    return json.loads(text, parse_int=Decimal, parse_float=Decimal)


def _run(name: str, *latencies: int | float | Decimal) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, 1.0, True, latency) for i, latency in enumerate(latencies)],
    )


def _suite_json(path: Path, case: str) -> None:
    document = case + "\n" if path.suffix == ".jsonl" else '{"name":"s","cases":[' + case + "]}\n"
    path.write_text(document, encoding="utf-8")


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
@pytest.mark.parametrize(
    ("token", "equal", "different"),
    [
        ("9007199254740993", "9007199254740993e0", "9007199254740992"),
        ("9007199254740993e0", "9007199254740993", "9007199254740992"),
        ("0.100000000000000001", "0.1000000000000000010", "0.1"),
        ("1e-400", "10e-401", "0"),
        ("1e400", "10e399", "1e399"),
    ],
)
def test_schema_enum_numbers_survive_suite_loading(
    tmp_path: Path, suffix: str, token: str, equal: str, different: str
) -> None:
    path = tmp_path / f"suite{suffix}"
    _suite_json(
        path,
        '{"id":"x","input":"x","metadata":{"number":0.100000000000000001},'
        '"assertions":[{"kind":"json_schema","value":{"enum":[{"x":[' + token + "]}]}}]}",
    )
    case = load_suite(path).cases[0]
    assert type(case.metadata["number"]) is float
    assert score_case(case, '{"x":[' + equal + "]}")[2]
    assert not score_case(case, '{"x":[' + different + "]}")[2]


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".yaml"])
def test_schema_precision_survives_suite_rewrites(tmp_path: Path, suffix: str) -> None:
    source = tmp_path / "source.json"
    _suite_json(
        source,
        '{"id":"0","input":"x","assertions":[{"kind":"json_schema",'
        '"value":{"enum":[9007199254740993e0,0.100000000000000001]}}]}',
    )
    rewritten = tmp_path / f"rewritten{suffix}"
    write_suite(load_suite(source), rewritten)
    comparison_path = tmp_path / "compare.json"
    comparison_path.write_text(render_json(compare_runs(_run("a", 1), _run("b", 1), n_boot=1)))
    selected = tmp_path / f"selected{suffix}"
    select_suite(rewritten, [comparison_path], budget=1, out_path=selected)
    for path in (rewritten, selected):
        case = load_suite(path).cases[0]
        assert score_case(case, "9007199254740993")[2]
        assert score_case(case, "0.100000000000000001")[2]
        assert not score_case(case, "9007199254740992")[2]
        assert not score_case(case, "0.1")[2]


def _calibrate_cli(tmp_path: Path, rows: list[tuple[str, str]], *options: str) -> dict:
    labels, report = tmp_path / "labels.jsonl", tmp_path / "calibration.json"
    labels.write_text(
        "".join(
            f'{{"input":"row-{index}","output":"ok","human_score":{human}}}\n'
            for index, (human, _) in enumerate(rows)
        ),
        encoding="utf-8",
    )
    rules = [[f"Input: row-{index}", judge] for index, (_, judge) in enumerate(rows)]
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
                json.dumps(rules),
                "--out",
                str(report),
                *options,
            ]
        )
        == 0
    )
    return _numbers(report.read_text(encoding="utf-8"))


def test_calibration_correlations_match_published_columns(tmp_path: Path) -> None:
    rows = [("0.1", "0.1"), ("0.100000000000000001", "0.100000000000000001")]
    report = _calibrate_cli(tmp_path, rows)
    assert report["rows"] == [
        {"human_score": Decimal(human), "judge_score": Decimal(judge)} for human, judge in rows
    ]
    assert report["pearson"] == report["spearman"] == 1
    assert report["mae"] == 0


def test_correlation_midranks_tie_equivalent_float_and_decimal_scores() -> None:
    scores = [0.1, Decimal("0.1"), Decimal("0.100000000000000001")]
    for correlation in (pearson, spearman):
        assert correlation(scores, [0, 0, 1]) == 1
        assert correlation(scores[:2], [0, 1]) is None


@pytest.mark.parametrize("judge", ["1e-400", '{"score":1e-400}', "Score: 1e-400"])
def test_calibration_does_not_collapse_underflowed_judge_scores(tmp_path: Path, judge: str) -> None:
    report = _calibrate_cli(tmp_path, [("1e-400", judge)], "--threshold", "1e-400")
    score = Decimal("1e-400")
    assert report["rows"] == [{"human_score": score, "judge_score": score}]
    assert report["both_pass"] == 1
    assert report["human_only"] == report["judge_only"] == report["both_fail"] == 0
    assert report["mae"] == 0
    assert report["notes"] == []


@pytest.mark.parametrize(
    ("human", "judge", "expected"),
    [
        ("1", "0.7", "0.3"),
        ("1.0", "0.7", "0.3"),
        ("1e0", "0.7", "0.3"),
        ("0.100000000000000001", "0", "0.100000000000000001"),
        ("9007199254740993", "0", "9007199254740993"),
    ],
)
def test_calibration_mae_preserves_terminating_decimal_difference(
    tmp_path: Path, human: str, judge: str, expected: str
) -> None:
    report = _calibrate_cli(tmp_path, [(human, judge)])
    assert report["mae"] == Decimal(expected)
    row = report["rows"][0]
    assert report["mae"] == abs(row["human_score"] - row["judge_score"])


def test_calibration_mae_preserves_exact_multi_row_average(tmp_path: Path) -> None:
    report = _calibrate_cli(tmp_path, [("0.100000000000000001", "0"), ("0", "0")])
    assert report["mae"] == Decimal("0.0500000000000000005")


def test_multi_sample_junit_identifies_the_below_floor_judge() -> None:
    class SequenceJudge:
        def __init__(self) -> None:
            self.values = iter(["0.49999999999999999", "0.5"])

        def complete(self, prompt: str) -> str:
            return next(self.values)

    suite = Suite(
        "s", [Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])]
    )
    result = run_suite(
        suite,
        MockProvider(default="ok"),
        "r",
        samples=2,
        context=ScoringContext(judge=SequenceJudge()),
    )
    row = result.results[0]
    assert not row.passed
    assert row.scores["llm_judge"] == row.score == math.nextafter(0.5, 0)
    for run in (result, run_from_dict(run_to_dict(result))):
        failure = ElementTree.fromstring(render_junit_xml([run])).find(".//failure")
        assert failure is not None
        assert "llm_judge=" in failure.get("message", "")


@pytest.mark.parametrize("alpha", [0.6, 0.4, 0.5999999999999999])
def test_published_conformal_alpha_replays_the_fitted_rank(alpha: float) -> None:
    scores = [0.1, 0.2, 0.3, 0.4]
    labels = [0] * len(scores)
    fit = calibrate_threshold(scores, labels, alpha)
    fields = dict(line.split("=", 1) for line in format_conformal(fit)[1:])
    report = _numbers(render_calibration_json(calibrate(scores, labels, conformal_alpha=alpha)))
    for published in (Decimal(fields["alpha"]), report["conformal"]["alpha"]):
        restored = calibrate_threshold(scores, labels, published)
        assert restored.threshold == fit.threshold
        assert restored.guaranteed_bound == fit.guaranteed_bound
        assert restored.empirical_error_rate == fit.empirical_error_rate
        assert restored.alpha == published
    assert float(fields["alpha"]) == alpha


def test_standalone_dict_preserves_exact_cost_and_rounded_comparison_delta() -> None:
    amount = Decimal("1.00000000000000001")
    baseline = replace(_run("a", 1), cost=CostEstimate("m", 1.0))
    candidate = replace(_run("b", 1), cost=CostEstimate("m", 1.0, exact_usd=amount))
    data = run_to_dict(candidate)
    assert data["cost"]["usd"] == amount
    restored = run_from_dict(data)
    for run in (candidate, restored):
        assert not evaluate_run_budgets(run, max_cost_usd=Decimal("1")).passed
    comparison = compare_runs(baseline, candidate, n_boot=1)
    rounded = comparison_to_dict(comparison, evaluate_gate(comparison), exact_costs=False)
    costs = rounded["cost"]
    assert costs["baseline"]["usd"] == costs["candidate"]["usd"] == 1
    assert costs["delta_usd"] == 0
    assert rounded["candidate"]["cost"] == costs["candidate"]


@pytest.mark.parametrize("small", [Decimal("0.5"), 0.5])
def test_default_dictionaries_preserve_exact_latency_aggregates(small: float | Decimal) -> None:
    candidate = _run("b", 2**53, small)
    comparison = compare_runs(_run("a", 0, 0), candidate, n_boot=1)
    data = run_to_dict(candidate)
    comparison_data = comparison_to_dict(comparison, evaluate_gate(comparison))["candidate"]
    for payload in (data, comparison_data, _numbers(render_run_json(candidate))):
        assert payload["total_latency_ms"] == Decimal("9007199254740992.5")
        assert payload["mean_latency_ms"] == Decimal("4503599627370496.25")
        assert payload["p95_latency_ms"] == Decimal("8556839292003942.425")
    restored = run_from_dict(data)
    cut = Decimal("8556839292003942.4")
    assert not evaluate_run_budgets(restored, max_p95_latency_ms=cut).passed


def test_default_run_dict_preserves_a_large_sum_of_smaller_integer_latencies() -> None:
    candidate = _run("b", 2**53 - 1, 2**53 - 2)
    payload = run_to_dict(candidate)
    assert payload["total_latency_ms"] == 2**54 - 3
    assert payload["mean_latency_ms"] == Decimal("9007199254740990.5")
    assert payload["p95_latency_ms"] == Decimal("9007199254740990.95")


def test_run_stdout_and_html_case_latencies_keep_small_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cut, latency = Decimal("3e-7"), Decimal("4e-7")
    suite = tmp_path / "suite.json"
    _suite_json(suite, '{"id":"x","input":"x","assertions":[{"kind":"contains","value":"ok"}]}')
    monkeypatch.setattr(
        "promptregress.cli._build_provider",
        lambda *a, **kw: MockProvider(
            default="ok",
            latency_ms=latency,
        ),
    )
    result_path = tmp_path / "run.json"
    assert (
        main(
            [
                "run",
                str(suite),
                "--provider",
                "mock",
                "--config-name",
                "r",
                "--out",
                str(result_path),
                "--no-history",
                "--max-p95-latency-ms",
                str(cut),
            ]
        )
        == 1
    )
    stdout = capsys.readouterr().out
    assert [Decimal(value) for value in re.findall(r"(?:mean|p95)_latency_ms=(\S+)", stdout)] == [
        latency,
        latency,
    ]
    assert "FAIL latency" in stdout
    assert _numbers(result_path.read_text())["p95_latency_ms"] == latency

    comparison = compare_runs(_run("a", cut), _run("b", latency), n_boot=1)
    html = render_html(comparison, evaluate_gate(comparison, max_p95_latency_ms=cut))
    row = re.search(r'data-latency="([^"]+)"[^>]*>\s*<tr>(.*?)</tr>', html, re.S)
    assert row is not None
    assert Decimal(row[1]) == latency
    cells = re.findall(r'<td class="num">([^<]*)</td>', row[2])
    assert Decimal(cells[-1]) == latency


@pytest.mark.parametrize("latency", [10**23, 10**23 + 1])
def test_summary_latency_numbers_match_large_exact_measurement(latency: int) -> None:
    candidate = _run("b", latency)
    comparison = compare_runs(_run("a", 0), candidate, n_boot=1)
    verdict = evaluate_gate(comparison, max_p95_latency_ms=latency)
    for text in (_run_summary(candidate), format_text(comparison, verdict)):
        candidate_lines = (
            text
            if text.startswith("suite=s config=b")
            else "\n".join(line for line in text.splitlines() if line.startswith("candidate_"))
        )
        values = re.findall(r"(?:mean|p95)_latency_ms=(\S+)", candidate_lines)
        assert list(map(Decimal, values)) == [latency, latency]
    markdown_rows = [
        line.split("|")[2:-1]
        for line in render_markdown(comparison, verdict).splitlines()
        if line.startswith("| b |")
    ]
    assert Decimal(markdown_rows[0][-1].strip()) == latency
    assert [Decimal(cell.strip()) for cell in markdown_rows[1][:2]] == [latency, latency]
    html_rows = re.findall(r"<tr><td>b</td>(.*?)</tr>", render_html(comparison, verdict))
    assert Decimal(re.findall(r">([^<>]+)</td>", html_rows[0])[-1]) == latency
    assert [Decimal(cell) for cell in re.findall(r">([^<>]+)</td>", html_rows[1])[:2]] == [
        latency,
        latency,
    ]
    payload = _numbers(render_json(comparison))["candidate"]
    assert [payload[f"{name}_latency_ms"] for name in ("total", "mean", "p95")] == [latency] * 3
