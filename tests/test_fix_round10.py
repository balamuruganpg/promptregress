"""Regressions from the round-10 review."""

import errno
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main

RUN = ["run", "suite.json", "--provider", "echo", "--config-name", "echo", "--template", "YES"]
COMPARE = [
    "compare",
    "suite.json",
    "--provider",
    "echo",
    "--baseline-template",
    "YES",
    "--candidate-template",
    "YES",
]
MATRIX = ["matrix", "suite.json", "matrix.json"]
ABLATE = ["ablate", "--suite", "suite.json", "--provider", "echo", "--template", "## Section\nYES"]


def _write(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def _suite(n: int) -> None:
    _write(
        "suite.json",
        {
            "name": "tiny",
            "cases": [
                {
                    "id": f"c{i}",
                    "input": "YES",
                    "assertions": [{"kind": "contains", "value": "YES"}],
                }
                for i in range(n)
            ],
        },
    )


def _run(name: str, scores: list[float], passed: bool | None = None) -> dict:
    return {
        "config_name": name,
        "suite_name": "tiny",
        "results": [
            {
                "case_id": f"c{i}",
                "score": score,
                "passed": score > 0.5 if passed is None else passed,
                "latency_ms": 1,
            }
            for i, score in enumerate(scores)
        ],
    }


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _suite(1)


@pytest.fixture
def matrix_definition() -> None:
    _write(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": name} for name in ("YES", "NO")],
    )


def _cache_entry(prompt: str = "YES") -> Path:
    cache = ResponseCache("cache")
    return cache.directory / f"{cache.key('echo', 'echo', prompt)}.json"


@pytest.mark.usefixtures("matrix_definition")
@pytest.mark.parametrize(
    ("command", "source", "label", "prompt"),
    [
        ([*RUN, "--out", "run.json", "--no-history"], "suite.json", "--suite", "YES"),
        ([*COMPARE, "--no-history"], "suite.json", "--suite", "YES"),
        (MATRIX, "suite.json", "--suite", "YES"),
        (ABLATE, "suite.json", "--suite", "## Section\nYES"),
        (MATRIX, "matrix.json", "the matrix file", "YES"),
        (
            [*COMPARE, "--baseline-name", "saved", "--no-history"],
            ".promptregress/baselines/saved.json",
            "--baseline-name",
            "YES",
        ),
    ],
)
def test_generated_cache_entry_cannot_replace_scoring_input(
    command: list[str], source: str, label: str, prompt: str, capsys: pytest.CaptureFixture[str]
) -> None:
    protected = Path(source)
    if label == "--baseline-name":
        protected.parent.mkdir(parents=True)
        _write(protected, _run("saved", [1]))
    entry = _cache_entry(prompt)
    old = protected.read_bytes()
    protected.rename(entry)
    protected.symlink_to(entry.absolute())

    status = main([*command, "--cache", "cache"])
    assert protected.read_bytes() == old
    assert status == 2
    assert f"must be a different path from {label}" in capsys.readouterr().err
    assert protected.is_symlink()
    if label == "--suite":
        assert main(["validate", source]) == 0


@pytest.mark.usefixtures("matrix_definition")
@pytest.mark.parametrize(
    ("command", "out_flag", "last_flag", "last"),
    [
        (RUN, "--out", "--junit-xml", "run.xml"),
        (COMPARE, "--report-json", "--report-md", "compare.md"),
        (MATRIX, "--report-json", "--report-md", "matrix.md"),
    ],
)
def test_report_at_generated_cache_entry_survives_install_failure(
    command: list[str],
    out_flag: str,
    last_flag: str,
    last: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = _cache_entry()
    report.write_bytes(b"previous report\n")
    replace = os.replace

    def fail_last(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == Path(last):
            raise PermissionError(errno.EACCES, "injected install failure", dst)
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", fail_last)
    assert main([*command, "--cache", "cache", out_flag, str(report), last_flag, last]) == 2
    assert report.read_bytes() == b"previous report\n"
    assert f"must be a different path from {out_flag}" in capsys.readouterr().err
    assert not Path(last).exists()
    assert not Path(".promptregress/history.jsonl").exists()


@pytest.mark.parametrize("interleave", ["detach", "restore"])
def test_init_rollback_cannot_overwrite_init_at_restore(
    interleave: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path("scaffold")
    root.mkdir()
    suite, config = root / "suite.json", root / "promptregress.yaml"
    suite.write_text("old suite\n", encoding="utf-8")
    config.write_text("old config\n", encoding="utf-8")
    replace, link = os.replace, os.link
    newer_pair = []

    def run_second_init() -> None:
        child = subprocess.run(
            [sys.executable, "-B", "-m", "promptregress", "init", str(root)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert child.returncode == 0, child.stderr
        newer_pair.extend((suite.read_bytes(), config.read_bytes()))

    def interleave_replace(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == config:
            raise PermissionError(errno.EACCES, "injected outer failure", dst)
        if (Path(dst) == suite and Path(src).name == "original") or (
            interleave == "detach" and Path(src) == suite
        ):
            run_second_init()
        replace(src, dst)

    def interleave_link(src: str | Path, dst: str | Path, **kwargs: object) -> None:
        if interleave == "restore" and Path(dst) == suite and Path(src).name == "original":
            run_second_init()
        link(src, dst, **kwargs)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", interleave_replace)
    monkeypatch.setattr("promptregress.junit_xml.os.link", interleave_link)
    assert main(["init", str(root)]) == 2
    assert "injected outer failure" in capsys.readouterr().err
    assert newer_pair and [suite.read_bytes(), config.read_bytes()] == newer_pair
    assert set(root.iterdir()) == {suite, config}


def test_audit_irt_parameters_and_flags_ignore_saved_row_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    a, b, c, d = [
        _run(name, list(map(int, scores)))
        for name, scores in zip("abcd", ("10000", "11010", "01101", "01101"), strict=True)
    ]
    _write("forward.json", {"baseline": a, "candidate": b})
    _write(
        "reverse.json",
        {
            "baseline": {**a, "results": a["results"][::-1]},
            "candidate": {**b, "results": b["results"][::-1]},
        },
    )
    _write("second.json", {"baseline": c, "candidate": d})
    audits = []
    for path in ("forward.json", "reverse.json"):
        assert main(["audit", path, "second.json", "--json"]) == 0
        audits.append(json.loads(capsys.readouterr().out))
    forward, reverse = [{row["case_id"]: row for row in audit["cases"]} for audit in audits]
    assert list(forward) == list(reversed(reverse))
    assert forward == reverse
    assert audits[0]["abilities"] == audits[1]["abilities"]
    assert forward["c3"]["discrimination"] <= 0.15
    assert forward["c3"]["flags"] == ["non_discriminating", "redundant"]


@pytest.mark.parametrize("budget", [1, 2])
def test_select_ranks_exact_priority_before_rounding(
    budget: int, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(3)
    _write(
        "close.json",
        {
            "baseline": _run("baseline", [0.5, math.nextafter(0.5, 1)], True),
            "candidate": _run("candidate", [0, 0], False),
        },
    )
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                "close.json",
                "--budget",
                str(budget),
                "--out",
                "selected.json",
                "--json",
            ]
        )
        == 0
    )
    selected = json.loads(capsys.readouterr().out)["selected"]
    assert [(row["case_id"], row["priority"]) for row in selected] == [("c1", 0.5), ("c0", 0.5)][
        :budget
    ]
    assert {row["id"] for row in json.loads(Path("selected.json").read_bytes())["cases"]} == {
        row["case_id"] for row in selected
    }


def test_audit_counts_equivalent_json_numbers_once(capsys: pytest.CaptureFixture[str]) -> None:
    _write(
        "a.json",
        {
            "baseline": _run("baseline", [1, 1, 1, 0, 0]),
            "candidate": _run("candidate", [0, 0, 1, 1, 1]),
        },
    )
    source = Path("a.json").read_text(encoding="utf-8")
    variant = source.replace('"score": 1', '"score": 1.0', 1).replace(
        '"score": 0', '"score": -0e0', 1
    )
    assert json.loads(source) == json.loads(variant)
    Path("numeric.json").write_text(variant, encoding="utf-8")
    assert main(["audit", "a.json", "numeric.json", "--json"]) == 2
    assert "got 2 configs and 5 cases" in capsys.readouterr().err


@pytest.mark.parametrize("surface", ["pareto", "history", "baseline"])
def test_report_column_precision_keeps_close_scores_distinct(
    surface: str, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = [math.nextafter(0.1000005, 0), math.nextafter(0.1000005, 1), 0.3, 0.3000001]
    baselines = Path(".promptregress/baselines")
    baselines.mkdir(parents=True)
    with Path("history.jsonl").open("w", encoding="utf-8") as handle:
        for i, score in enumerate(scores):
            name = f"m{i}"
            report = _run(name, [score])
            _write(f"{name}.json", report)
            _write(baselines / f"{name}.json", report)
            handle.write(
                json.dumps({"command": "run", "suite": name, "metrics": {"mean_score": score}})
                + "\n"
            )
    commands = {
        "pareto": ["pareto", *(f"m{i}.json" for i in range(4))],
        "history": ["history", "--file", "history.jsonl"],
        "baseline": ["baseline", "list"],
    }
    assert main(commands[surface]) == 0
    shown = {}
    for line in capsys.readouterr().out.splitlines():
        words = line.split()
        if surface == "history" and words[:1] == ["run"]:
            shown[words[1]] = float(words[-1].split("=", 1)[1])
        elif words[:1] and words[0] in {"m0", "m1", "m2", "m3"}:
            shown[words[0]] = float(words[1] if surface == "pareto" else words[-1])
    assert [shown[f"m{i}"] for i in range(4)] == sorted(set(shown.values()))
