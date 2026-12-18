"""Regression coverage for the five review 37 findings."""

import json
import math
from decimal import Decimal
from pathlib import Path
from xml.etree.ElementTree import fromstring

import pytest

from promptregress.cli import main
from promptregress.gate import evaluate_gate
from promptregress.irt import load_run_report
from promptregress.junit_xml import render_junit_xml
from promptregress.loading import _dumps_with_decimals
from promptregress.models import CaseResult, RunResult
from promptregress.report import write_run_json
from promptregress.stats import compare_runs, paired_bootstrap_ci


def _score_run(name: str, scores: list[float]) -> RunResult:
    rows = [
        CaseResult(str(i), "", {}, score, True, 0, tags=["probe"]) for i, score in enumerate(scores)
    ]
    return RunResult("probe", name, rows)


def _saved_variant(path: Path, *, score: float, cost: str, latency: int) -> str:
    path.write_text(
        f'{{"config_name":"{path.stem}","cost":{{"model":"m","usd":{cost}}},'
        f'"results":[{{"case_id":"a","score":{score},"passed":true,"latency_ms":{latency}}}]}}',
        encoding="utf-8",
    )
    return str(path)


def test_bca_keeps_a_representable_endpoint_below_float_probability_range() -> None:
    alpha = 1e-300
    x = float(2**1023)
    result = compare_runs(
        _score_run("baseline", [0, 0, 0]),
        _score_run("candidate", [x, x * (65 / 128), 0]),
        n_boot=29,
        seed=2,
        alpha=alpha,
        ci_method="bca",
    )
    assert result.ci_low == pytest.approx(2.13369876424e-26, rel=1e-11, abs=0)
    assert result.ci_high == x
    assert result.details == []
    assert evaluate_gate(result, require_significant=True).passed

    low, high = paired_bootstrap_ci(
        [1.0, 0.875, 0.125, 0.0], n_boot=53, seed=1, alpha=alpha, method="bca"
    )
    assert low == pytest.approx(8.997401793755136e-298, rel=1e-12, abs=0)
    assert high == 1.0
    tiny_scores = [5e-324, -2e-323, 1e-323, 0.0]
    tiny = compare_runs(
        _score_run("baseline", [0.0] * 4),
        _score_run("candidate", tiny_scores),
        n_boot=29,
        seed=2,
        alpha=alpha,
        ci_method="bca",
    )
    (tagged,) = tiny.slices
    assert (tagged.ties, tagged.ci_low, tagged.ci_high) == (4, 0.0, 0.0)


def test_pareto_json_keeps_exact_saved_costs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "pareto.json"
    for cheap_cost, paid_cost, paid_latency in (("0", "5e-327", 2), ("3e-322", "3.01e-322", 1)):
        cheap = _saved_variant(tmp_path / "cheap.json", score=1, cost=cheap_cost, latency=1)
        paid = _saved_variant(tmp_path / "paid.json", score=1, cost=paid_cost, latency=paid_latency)

        assert main(["pareto", "--json", "--out", str(output), cheap, paid]) == 0
        stdout = capsys.readouterr().out
        assert output.read_bytes() == stdout.encode("utf-8")
        rows = json.loads(stdout, parse_float=Decimal)["variants"]
        assert [(row["name"], row["on_frontier"], row["dominated_by"]) for row in rows] == [
            ("cheap", True, None),
            ("paid", False, "cheap"),
        ]
        assert [row["cost"] for row in rows] == [Decimal(cheap_cost), Decimal(paid_cost)]


def test_pareto_closest_dominator_across_an_overflowing_score_span(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    far = _saved_variant(tmp_path / "far.json", score=1e308, cost="1", latency=1)
    near = _saved_variant(tmp_path / "near.json", score=0, cost="1", latency=1)
    target = _saved_variant(tmp_path / "target.json", score=-1e308, cost="1", latency=1)

    for first, second in ((far, near), (near, far)):
        assert main(["pareto", "--json", first, second, target]) == 0
        rows = json.loads(capsys.readouterr().out)["variants"]
        assert [(row["name"], row["on_frontier"], row["dominated_by"]) for row in rows] == [
            ("far", True, None),
            ("near", False, "far"),
            ("target", False, "near"),
        ]


def test_run_json_sums_reloaded_integer_latencies_before_rounding(tmp_path: Path) -> None:
    latencies = [2**53 + 1, 1]
    rows = [
        {"case_id": str(i), "score": 1, "passed": True, "latency_ms": latency}
        for i, latency in enumerate(latencies)
    ]
    source = tmp_path / "in.json"
    source.write_text(json.dumps({"config_name": "probe", "results": rows}), encoding="utf-8")
    run = load_run_report(source)
    output = tmp_path / "out.json"
    write_run_json(run, output)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert [row["latency_ms"] for row in saved["results"]] == latencies
    assert saved["total_latency_ms"] == 9007199254740994.0

    reloaded = load_run_report(output)
    xml = render_junit_xml([reloaded])
    assert xml == render_junit_xml([run])
    suite = fromstring(xml).find("testsuite")
    assert suite is not None and suite.get("time") == f"{Decimal(sum(latencies)) / 1000:.6f}"
    assert [case.get("time") for case in suite.findall("testcase")] == [
        f"{Decimal(latency) / 1000:.6f}" for latency in latencies
    ]


def test_changepoint_is_invariant_under_exact_score_translations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "change.jsonl"
    command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59", "--json"]

    def check(scores: list[int] | list[float], expected: tuple[int, float, float, float]) -> None:
        rows = [
            {
                "timestamp": f"2026-01-01T00:00:{i:02}Z",
                "command": "run",
                "suite": "probe",
                "metrics": {"mean_score": Decimal(score)},
            }
            for i, score in enumerate(scores)
        ]
        path.write_text("".join(_dumps_with_decimals(row) + "\n" for row in rows), encoding="utf-8")
        assert main(command) == 0
        result = json.loads(capsys.readouterr().out)
        assert tuple(
            result[key] for key in ("change_index", "mean_shift", "statistic", "p_value")
        ) == (expected)

    for offset in (0, 2**53, -(2**53 + 4)):
        check([offset] * 4 + [offset + 1] * 4, (4, 1.0, math.sqrt(2), 1 / 60))

    step = math.ulp(1e308)
    for offset in (0.0, 1e308, -1e308):
        scores = [offset + i * step for i in (3, 1, 4, 1, 5, 9, 10, 8, 7, 6, 8)]
        check(scores, (5, 1.0378369609580543e293, 1.713931332185519e293, 1 / 60))

    step = math.ulp(0.0)
    for offset in (0.0, -31 * step, 8 * step):
        scores = [offset + i * step for i in (0, 2, 2, 1, 4, 3, -3, -2, -1, -4, 0)]
        check(scores, (6, -2e-323, 3.5e-323, 2 / 60))
