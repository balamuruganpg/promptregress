"""Fix round 74: a huge negative exponent in an input file cannot stall a command.

Round 73 bounded model replies and judge scores. ``Fraction(Decimal("1e-9999999"))``
builds ``10**9999999``, so the same ten-character number in a suite weight, a
saved run or comparison report, a history row or a calibration row took
minutes to read. Before this round each repro below ran past a 12 s timeout.
A nonzero number needing more than 4300 decimal places (CPython's int/str
digit limit, round 73's bound) is now a named error wherever its exact value
is kept. Each test runs under a wall-clock bound.
"""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from pathlib import Path

import pytest

from promptregress.calibration import calibrate, pearson, spearman
from promptregress.cli import main
from promptregress.irt import load_run_report
from promptregress.loading import SuiteError, load_suite
from promptregress.models import AssertionSpec, Case
from promptregress.scorers import ScoreError, score_case

_BOUND_S = 5.0
_TINY = "1e-9999999"
_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _timed_main(argv: list[str]) -> int:
    start = time.perf_counter()
    code = main(argv)
    assert time.perf_counter() - start < _BOUND_S
    return code


def _swap_first(text: str, field: str, token: str) -> str:
    swapped = re.sub(rf'("{field}": )[-0-9.e]+', rf"\g<1>{token}", text, count=1)
    assert swapped != text
    return swapped


def _suite(path: Path, assertion_weight: str | None = None, kind_weight: str | None = None) -> Path:
    weight = f', "weight": {assertion_weight}' if assertion_weight else ""
    scoring = f'"scoring": {{"weights": {{"contains": {kind_weight}}}}}, ' if kind_weight else ""
    path.write_text(
        f'{{"name": "w", {scoring}"cases": [{{"id": "c1", "input": "hello", "assertions": ['
        f'{{"kind": "contains", "value": "hello"{weight}}}, {{"kind": "exact_match", "value": "z"}}'
        "]}]}",
        encoding="utf-8",
    )
    return path


# --- Suite weights ----------------------------------------------------------


def test_assertion_weight_with_too_many_places_is_a_load_error(tmp_path: Path) -> None:
    suite = _suite(tmp_path / "s.json", assertion_weight=_TINY)
    with pytest.raises(SuiteError, match=r"^Case c1 assertion 1 weight has more than 4300"):
        load_suite(suite)
    yaml_suite = tmp_path / "s.yaml"
    yaml_suite.write_text(
        "name: w\ncases:\n  - id: c1\n    input: hello\n    assertions:\n"
        "      - {kind: contains, value: hello, weight: 1.0e-9999999}\n",
        encoding="utf-8",
    )
    with pytest.raises(SuiteError, match="weight has more than 4300 decimal places"):
        load_suite(yaml_suite)


def test_scoring_weight_with_too_many_places_fails_validate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _suite(tmp_path / "s.json", kind_weight=_TINY)
    assert _timed_main(["validate", str(suite)]) == 1
    message = "scoring weight for 'contains' has more than 4300 decimal places"
    assert message in capsys.readouterr().out


def test_weight_at_the_place_bound_still_runs(tmp_path: Path) -> None:
    suite = _suite(tmp_path / "s.json", assertion_weight="1e-4300", kind_weight="1e-4300")
    out = tmp_path / "out.json"
    argv = ["run", str(suite), "--provider", "echo", "--config-name", "c"]
    assert _timed_main([*argv, "--out", str(out), "--no-history"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["results"][0]["error"] is None


def test_programmatic_weights_with_too_many_places_raise_fast() -> None:
    spec = AssertionSpec(kind="contains", value="hello", weight=Decimal(_TINY))
    case = Case(id="c1", input="hello", reference=None, assertions=[spec])
    start = time.perf_counter()
    with pytest.raises(ScoreError, match="assertion weight has more than 4300"):
        score_case(case, "hello")
    plain_spec = AssertionSpec(kind="contains", value="hello")
    plain = Case(id="c1", input="hello", reference=None, assertions=[plain_spec])
    with pytest.raises(ScoreError, match="Scorer weight for 'contains' has more than 4300"):
        score_case(plain, "hello", weights={"contains": Decimal(_TINY)})
    assert time.perf_counter() - start < _BOUND_S


# --- Saved run and comparison reports ----------------------------------------


@pytest.fixture
def run_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    Path("s.json").write_text(
        '{"name": "s", "cases": ['
        '{"id": "c1", "input": "hello", "assertions": [{"kind": "contains", "value": "hello"}]},'
        '{"id": "c2", "input": "bye", "assertions": [{"kind": "contains", "value": "zz"}]}]}',
        encoding="utf-8",
    )
    Path("price.json").write_text(
        '{"echo": {"prompt_per_1k": 1, "completion_per_1k": 1}}', encoding="utf-8"
    )
    for name in ("a", "b"):
        argv = ["run", "s.json", "--provider", "echo", "--config-name", name, "--no-history"]
        assert main([*argv, "--pricing", "price.json", "--out", f"{name}.json"]) == 0
    return tmp_path


@pytest.mark.parametrize(("field", "token"), [("score", _TINY), ("latency_ms", "-" + _TINY)])
def test_run_report_number_with_too_many_places_is_named(
    run_reports: Path, field: str, token: str
) -> None:
    text = Path("a.json").read_text(encoding="utf-8")
    Path("bad.json").write_text(_swap_first(text, field, token), encoding="utf-8")
    start = time.perf_counter()
    with pytest.raises(ValueError, match=rf"^bad.json: results\[0\]\.{field} has more than 4300"):
        load_run_report("bad.json")
    assert time.perf_counter() - start < _BOUND_S


@pytest.mark.parametrize(
    ("field", "token", "message"),
    [
        ("score", _TINY, r"results[0].score"),
        ("latency_ms", _TINY, r"results[0].latency_ms"),
        ("usd", _TINY, "cost.usd"),
    ],
)
def test_pareto_refuses_report_numbers_with_too_many_places(
    run_reports: Path, capsys: pytest.CaptureFixture[str], field: str, token: str, message: str
) -> None:
    text = Path("a.json").read_text(encoding="utf-8")
    Path("bad.json").write_text(_swap_first(text, field, token), encoding="utf-8")
    capsys.readouterr()
    assert _timed_main(["pareto", "bad.json", "b.json"]) == 2
    assert capsys.readouterr().err.strip() == (
        f"error: bad.json: {message} has more than 4300 decimal places"
    )


def test_report_score_at_the_place_bound_still_loads(
    run_reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = Path("a.json").read_text(encoding="utf-8")
    text = _swap_first(_swap_first(text, "score", "1e-4300"), "latency_ms", "1e-4300")
    Path("ok.json").write_text(text, encoding="utf-8")
    assert load_run_report("ok.json").results[0].score == Decimal("1e-4300")
    assert _timed_main(["pareto", "ok.json", "b.json"]) == 0


@pytest.mark.parametrize("command", ["compare", "flaky", "baseline"])
def test_stored_baseline_score_with_too_many_places_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    suite = _suite(tmp_path / "s.json")
    Path("tpl.txt").write_text("{input}", encoding="utf-8")
    argv = ["run", str(suite), "--provider", "echo", "--config-name", "a", "--no-history"]
    assert main([*argv, "--save-baseline", "base", "--out", "r.json"]) == 0
    stored = tmp_path / ".promptregress" / "baselines" / "base.json"
    stored.write_text(_swap_first(stored.read_text(encoding="utf-8"), "score", _TINY), "utf-8")
    capsys.readouterr()
    argv = {
        "compare": ["compare", str(suite), "--baseline-name", "base", "--provider", "echo"],
        "flaky": ["flaky", "w"],
        "baseline": ["baseline", "list"],
    }[command]
    if command == "compare":
        argv += ["--candidate-template", "tpl.txt", "--no-history"]
    assert _timed_main(argv) == 2
    assert capsys.readouterr().err.strip() == (
        f"error: {stored}: results[0].score has more than 4300 decimal places"
    )


@pytest.mark.parametrize("command", ["bayes", "power", "risk", "audit", "select"])
def test_comparison_score_with_too_many_places_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    source = (_EXAMPLES / "risk" / "cmp_01.json").read_text(encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text(_swap_first(source, "score", _TINY), encoding="utf-8")
    others = [str(_EXAMPLES / "risk" / f"cmp_0{i}.json") for i in (2, 3)]
    argv = {
        "bayes": ["bayes", str(bad)],
        "power": ["power", "--from-report", str(bad)],
        "risk": ["risk", str(bad), *others, "--target", str(_EXAMPLES / "risk" / "cmp_04.json")],
        "audit": ["audit", str(bad), *others],
        "select": [
            "select",
            "--suite",
            str(_EXAMPLES / "select" / "suite.json"),
            "--budget",
            "3",
            "--out",
            str(tmp_path / "selected.json"),
            str(bad),
        ],
    }[command]
    assert _timed_main(argv) == 2
    assert capsys.readouterr().err.strip() == (
        f"error: {bad} baseline: results[0].score has more than 4300 decimal places"
    )


# --- History (changepoint) ---------------------------------------------------


def test_changepoint_history_mean_with_too_many_places_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (_EXAMPLES / "changepoint" / "history.jsonl").read_text(encoding="utf-8")
    bad = tmp_path / "history.jsonl"
    bad.write_text(_swap_first(source, "mean_score", _TINY), encoding="utf-8")
    assert _timed_main(["changepoint", "--file", str(bad)]) == 2
    assert capsys.readouterr().err.strip() == (
        "error: record 0 (2026-11-12T00:00:00Z): mean_score has more than 4300 decimal places"
    )
    bad.write_text(_swap_first(source, "mean_score", "1e-4300"), encoding="utf-8")
    assert _timed_main(["changepoint", "--file", str(bad)]) == 0


# --- Calibration --------------------------------------------------------------


def test_calibrate_human_score_with_too_many_places_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (_EXAMPLES / "calibrate" / "labels.jsonl").read_text(encoding="utf-8")
    rules = (_EXAMPLES / "calibrate" / "rules.json").read_text(encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(_swap_first(source, "human_score", _TINY), encoding="utf-8")
    argv = ["calibrate", str(labels), "--rubric", "r", "--judge-provider", "mock"]
    assert _timed_main([*argv, "--mock-rules", rules]) == 2
    assert capsys.readouterr().err.strip() == (
        f"error: {labels}:1: human_score has more than 4300 decimal places"
    )
    labels.write_text(_swap_first(source, "human_score", "1e-4300"), encoding="utf-8")
    assert _timed_main([*argv, "--mock-rules", rules]) == 0


def test_exact_calibration_statistics_refuse_too_many_places_fast() -> None:
    tiny = [Decimal(_TINY), 1, 0.5]
    start = time.perf_counter()
    for statistic in (pearson, calibrate):
        with pytest.raises(ValueError, match="^scores has more than 4300 decimal places"):
            statistic(tiny, [0, 1, 0.5])
    # Rank correlation compares values only and keeps reading them.
    assert spearman(tiny, [0, 1, 0.5]) == 1.0
    assert time.perf_counter() - start < _BOUND_S
