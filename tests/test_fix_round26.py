"""Regressions from findings 2–12 of the round-30 review."""

import json
import sys
from pathlib import Path

import pytest

from helpers import run_with
from promptregress.cli import main
from promptregress.gate import evaluate_gate
from promptregress.history import append_history, load_history, suite_points
from promptregress.irt import load_run_report, response_matrix
from promptregress.power import load_report_diffs
from promptregress.report import write_json, write_run_json
from promptregress.risk import load_comparison
from promptregress.stats import compare_runs

STAMP = "2026-12-06T02:00:00Z"
HISTORY_ROW = {
    "timestamp": STAMP,
    "command": "run",
    "suite": "probe",
    "metrics": {"mean_score": 1},
}


@pytest.mark.parametrize("command", ["irt", "power", "history", "bayes", "matrix"])
def test_over_nested_input_exits_two(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if command == "matrix":
        suite = tmp_path / "suite.json"
        suite.write_text('{"cases":[{"id":"x","input":"x","reference":"x"}]}', encoding="utf-8")
        path = tmp_path / "deep.yaml"
        path.write_text("[" * 550 + "0" + "]" * 550, encoding="utf-8")
        operands = [str(suite), str(path)]
    else:
        path = tmp_path / "deep.json"
        path.write_text('{"nested":' + "[" * 20000 + "0" + "]" * 20000 + "}", encoding="utf-8")
        flag = {"history": ["--file"], "power": ["--from-report"]}.get(command, [])
        operands = [*flag, str(path)]

    assert main([command, *operands]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    where = f"{path}:1" if command == "history" else str(path)
    kind = "YAML" if command == "matrix" else "JSON"
    assert captured.err == f"error: {where}: invalid {kind}: document is too deeply nested\n"


def test_run_report_rejects_duplicate_score_member(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "duplicate-key.json"
    path.write_text(
        '{"config_name":"r","results":[{"case_id":"x","score":0,"score":1,"passed":true}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate key 'score'"):
        load_run_report(path)
    assert main(["irt", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {path}: invalid JSON: duplicate key 'score'\n"


def test_history_recovers_rows_around_torn_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "torn.jsonl"
    row = HISTORY_ROW | {"config": {"model": "a\u2028b"}}
    valid = json.dumps(row, ensure_ascii=False).encode("utf-8")
    path.write_bytes(b"\xef\xbb\xbf" + valid + b'\r\n{"config":{"model":"\xc3')

    records, notes = load_history(path)
    assert records == [row]
    assert len(notes) == 1
    assert notes[0].startswith(f"{path}:2: not valid UTF-8")
    assert main(["history", "--file", str(path)]) == 0
    captured = capsys.readouterr()
    assert "mean_score=1.000000" in captured.out
    assert captured.err == f"warning: {notes[0]}\n"

    append_history(HISTORY_ROW, path)
    assert load_history(path) == ([row, HISTORY_ROW], notes)


@pytest.mark.parametrize("side", [{"candidate": None}, {}], ids=["null-side", "missing-side"])
def test_power_requires_valid_run_sides(
    side: dict[str, object], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken-side.json"
    payload = {
        "baseline": {"config_name": "b", "results": []},
        "per_case": [{"case_id": "x", "diff": 0}],
        **side,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    message = "comparison report needs an object field 'candidate'"
    with pytest.raises(ValueError, match=message):
        load_report_diffs(path)
    assert main(["power", "--from-report", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {path}: {message}\n"


def test_irt_suffixes_reserve_all_literal_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    literal_names = ["m", "m", "m#2", "m#2", "m", "m#2#2"]
    runs = [run_with([("x", 1.0, True)], name) for name in literal_names]
    expected = ["m", "m#3", "m#2", "m#2#3", "m#4", "m#2#2"]
    assert response_matrix(runs)[0] == expected

    paths = [tmp_path / f"run-{index}.json" for index in range(len(runs))]
    for run, path in zip(runs, paths, strict=True):
        write_run_json(run, path)
    out = tmp_path / "irt.json"
    assert main(["irt", *map(str, paths), "--iterations", "1", "--out", str(out)]) == 0
    assert capsys.readouterr().err == ""
    assert sorted(row["model"] for row in json.loads(out.read_bytes())["abilities"]) == sorted(
        expected
    )


@pytest.mark.parametrize("stamp", ["1e9999", "NaN", "Infinity", "-Infinity", "-0.0"])
def test_history_warns_and_leaves_numeric_timestamp_blank(
    stamp: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "numeric-stamp.jsonl"
    path.write_text(json.dumps(HISTORY_ROW).replace(json.dumps(STAMP), stamp), encoding="utf-8")

    records, notes = load_history(path)
    assert notes == [f"{path}:1: timestamp must be a string"]
    assert suite_points(records, "probe") == [("", 1.0)]
    assert main(["history", "--file", str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.err == f"warning: {notes[0]}\n"
    assert captured.out.splitlines()[1].split() == ["run", "probe", "mean_score=1.000000"]


@pytest.mark.parametrize("score", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_trend_warns_about_dropped_nonfinite_scores(
    score: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "scores.jsonl"
    row = json.dumps(HISTORY_ROW | {"metrics": {"mean_score": "SCORE"}})
    path.write_text(
        row.replace('"SCORE"', score) + "\n" + json.dumps(HISTORY_ROW), encoding="utf-8"
    )
    message = f"{path}:1: non-finite metrics.mean_score is skipped by trend"
    rows, notes = load_history(path)
    assert len(rows) == 2
    assert notes == ([message] if score == "NaN" else [])
    assert suite_points(rows, "probe") == [(STAMP, 1.0)]

    assert main(["history", "--file", str(path)]) == 0
    history = capsys.readouterr()
    assert f"mean_score={float(score):f}" in history.out
    assert history.err == (f"warning: {message}\n" if score == "NaN" else "")
    out = tmp_path / "trend.html"
    assert main(["trend", "probe", "--file", str(path), "--out", str(out)]) == 0
    trend = capsys.readouterr()
    assert trend.out == "suite=probe\nn=1\n█\n"
    assert trend.err == f"warning: {message}\n"
    assert out.read_text(encoding="utf-8").count(STAMP) == 1


def test_shorthand_power_rejects_duplicate_case_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "short-dupe.json"
    path.write_text(
        '{"per_case":[{"case_id":"x","diff":-1},{"case_id":"x","diff":1}]}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate case id 'x'"):
        load_report_diffs(path)
    assert main(["power", "--from-report", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {path}: duplicate case id 'x'\n"

    path.write_text('{"per_case":[{"diff":-1},{"diff":1}]}', encoding="utf-8")
    assert load_report_diffs(path) == [-1.0, 1.0]


@pytest.mark.parametrize(
    ("n_boot", "seed", "ci_method"),
    [(2000, 13, "percentile"), (17, 73, "bca")],
)
def test_comparison_round_trip_rebuilds_with_saved_ci_settings(
    n_boot: int, seed: int, ci_method: str, tmp_path: Path
) -> None:
    baseline = run_with([("a", 1.0, True), *((case, 0.0, False) for case in "bcd")], "baseline")
    candidate = run_with([("a", 0.0, False), *((case, 1.0, True) for case in "bcd")], "candidate")
    original = compare_runs(
        baseline, candidate, n_boot=n_boot, seed=seed, alpha=0.5, ci_method=ci_method
    )
    path = tmp_path / "custom-ci.json"
    write_json(original, path)

    if ci_method == "percentile":
        assert (original.ci_low, original.ci_high) == (0.0, 1.0)
        assert evaluate_gate(original).passed
        assert not evaluate_gate(compare_runs(baseline, candidate)).passed

    saved = json.loads(path.read_bytes())
    assert (saved["alpha"], saved["ci_method"]) == (0.5, ci_method)
    if ci_method == "percentile":
        assert "n_boot" not in saved and "seed" not in saved
    else:
        assert (saved["n_boot"], saved["seed"]) == (n_boot, seed)
    # The loader recomputes the interval and gate even if the saved verdict was edited.
    saved.update(ci_low=-42, ci_high=42, gate={"passed": not evaluate_gate(original).passed})
    path.write_text(json.dumps(saved), encoding="utf-8")
    loaded = load_comparison(path)
    assert (loaded.alpha, loaded.ci_method, loaded.n_boot, loaded.seed) == (
        0.5,
        ci_method,
        n_boot,
        seed,
    )
    assert (loaded.ci_low, loaded.ci_high, loaded.details) == (
        original.ci_low,
        original.ci_high,
        original.details,
    )
    assert evaluate_gate(loaded) == evaluate_gate(original)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([1e308, 1e308], 1e308), ([1e308, 1e308, -1e308, -1e308], 0.0)],
)
def test_run_with_large_finite_scores_round_trips(
    scores: list[float], expected: float, tmp_path: Path
) -> None:
    source = tmp_path / "finite-huge.json"
    results = [
        {"case_id": str(index), "score": score, "passed": True}
        for index, score in enumerate(scores)
    ]
    source.write_text(json.dumps({"config_name": "huge", "results": results}), encoding="utf-8")
    run = load_run_report(source)
    assert run.mean_score == expected

    output = tmp_path / "roundtrip.json"
    write_run_json(run, output)
    assert json.loads(output.read_bytes())["mean_score"] == expected
    assert load_run_report(output) == run


@pytest.mark.skipif(
    not getattr(sys, "get_int_max_str_digits", lambda: 0)(),
    reason="requires Python's integer string conversion limit",
)
def test_history_skips_an_overlong_integer_in_an_unused_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "long-int.jsonl"
    row = json.dumps(HISTORY_ROW)
    overlong = "9" * (sys.get_int_max_str_digits() + 1)
    path.write_text(row + '\r{"ignored":' + overlong + "}\n" + row + "\n", encoding="utf-8")
    records, notes = load_history(path)
    assert records == [HISTORY_ROW, HISTORY_ROW]
    assert len(notes) == 1
    assert notes[0].startswith(f"{path}:2: invalid JSON")
    assert main(["history", "--file", str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.out.count("mean_score=1.000000") == 2
    assert captured.err == f"warning: {notes[0]}\n"
