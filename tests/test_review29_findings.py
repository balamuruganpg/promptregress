"""Regression tests for the six v0.15.9 review findings."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from helpers import case_result
from promptregress.cli import main
from promptregress.irt import IRTResult, fit_2pl, format_irt
from promptregress.loading import SuiteError, load_suite
from promptregress.models import CostEstimate, RunResult
from promptregress.report import write_run_json

_CLOSE = json.loads(json.dumps(1.0 - 1e-8))


def _suite(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "name": "tiny",
                "cases": [
                    {
                        "id": "c0",
                        "input": "ping",
                        "reference": "YES",
                        "assertions": [{"kind": "contains", "value": "YES"}],
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _passing(suite: Path) -> list[str]:
    return [
        "compare",
        str(suite),
        "--provider",
        "echo",
        "--baseline-template",
        "YES {input}",
        "--candidate-template",
        "YES {input}",
        "--max-regression",
        "1",
    ]


def _invoke(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_history_is_inside_same_file_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A passing command must not append onto an input, or replace the history."""
    work = tmp_path / "link"
    work.mkdir()
    monkeypatch.chdir(work)
    suite = Path("suite.json")
    _suite(suite)
    before = suite.read_bytes()
    assert len(before) == 223
    Path(".promptregress").mkdir()
    history = Path(".promptregress") / "history.jsonl"
    history.symlink_to(suite.resolve())
    code, _out, err = _invoke(_passing(suite), capsys)
    assert code == 2, err
    assert "history file must be a different path from --suite" in err
    assert suite.read_bytes() == before
    code, _out, err = _invoke([*_passing(suite), "--no-history"], capsys)
    assert code == 0, err
    assert err == ""
    assert suite.read_bytes() == before

    hard = tmp_path / "hard"
    hard.mkdir()
    monkeypatch.chdir(hard)
    suite = Path("suite.json")
    _suite(suite)
    before = suite.read_bytes()
    Path(".promptregress").mkdir()
    os.link(suite, Path(".promptregress") / "history.jsonl")
    code, _out, err = _invoke(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "echo",
            "--template",
            "YES {input}",
            "--out",
            "run.json",
        ],
        capsys,
    )
    assert code == 2, err
    assert "history file must be a different path from --suite" in err
    assert suite.read_bytes() == before
    assert not Path("run.json").exists()

    priced = tmp_path / "priced"
    priced.mkdir()
    monkeypatch.chdir(priced)
    suite = Path("suite.json")
    _suite(suite)
    prices = Path("prices.yaml")
    prices.write_text(
        "echo:\n  prompt_per_1k: 1000\n  completion_per_1k: 1000\n",
        encoding="utf-8",
    )
    price_bytes = prices.read_bytes()
    Path(".promptregress").mkdir()
    (Path(".promptregress") / "history.jsonl").symlink_to(prices.resolve())
    code, _out, err = _invoke(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "echo",
            "--template",
            "YES {input}",
            "--pricing",
            str(prices),
            "--max-cost-usd",
            "0",
            "--out",
            "run.json",
        ],
        capsys,
    )
    assert code == 2, err
    assert "history file must be a different path from --pricing" in err
    assert prices.read_bytes() == price_bytes
    assert not Path("run.json").exists()

    stored = tmp_path / "stored"
    stored.mkdir()
    monkeypatch.chdir(stored)
    suite = Path("suite.json")
    _suite(suite)
    code, _out, err = _invoke(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "echo",
            "--template",
            "YES {input}",
            "--out",
            "run.json",
            "--save-baseline",
            "kept",
            "--no-history",
        ],
        capsys,
    )
    assert code == 0, err
    baseline = Path(".promptregress") / "baselines" / "kept.json"
    baseline_bytes = baseline.read_bytes()
    (Path(".promptregress") / "history.jsonl").symlink_to(baseline.resolve())
    code, _out, err = _invoke(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-name",
            "kept",
            "--candidate-template",
            "YES {input}",
            "--max-regression",
            "1",
        ],
        capsys,
    )
    assert code == 2, err
    assert "history file must be a different path from --baseline-name" in err
    assert baseline.read_bytes() == baseline_bytes

    own = tmp_path / "own"
    own.mkdir()
    monkeypatch.chdir(own)
    Path(".promptregress").mkdir()
    history = Path(".promptregress") / "history.jsonl"
    history.write_text(
        json.dumps(
            {
                "id": "c0",
                "input": "ping",
                "reference": "YES",
                "assertions": [{"kind": "contains", "value": "YES"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    own_bytes = history.read_bytes()
    code, _out, err = _invoke(_passing(history), capsys)
    assert code == 2, err
    assert "history file must be a different path from --suite" in err
    assert history.read_bytes() == own_bytes
    assert len(history.read_text(encoding="utf-8").splitlines()) == 1

    planted = tmp_path / "planted"
    planted.mkdir()
    monkeypatch.chdir(planted)
    suite = Path("suite.json")
    _suite(suite)
    Path(".promptregress").mkdir()
    history = Path(".promptregress") / "history.jsonl"
    history.write_text(
        json.dumps({"timestamp": "t0", "command": "run", "metrics": {"mean_score": 1.0}})
        + "\n",
        encoding="utf-8",
    )
    planted_bytes = history.read_bytes()
    report = [
        "compare",
        str(suite),
        "--provider",
        "echo",
        "--baseline-template",
        "YES {input}",
        "--candidate-template",
        "NO {input}",
        "--max-regression",
        "0",
        "--report-json",
        str(history),
    ]
    code, _out, err = _invoke(report, capsys)
    assert code == 2, err
    assert "--report-json must be a different path from the history file" in err
    assert history.read_bytes() == planted_bytes
    code, _out, err = _invoke([*report, "--no-history"], capsys)
    assert code == 2, err
    assert history.read_bytes() == planted_bytes
    code, _out, err = _invoke(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "echo",
            "--template",
            "YES {input}",
            "--out",
            str(history),
        ],
        capsys,
    )
    assert code == 2, err
    assert "--out must be a different path from the history file" in err
    assert history.read_bytes() == planted_bytes

    missing = tmp_path / "missing"
    missing.mkdir()
    monkeypatch.chdir(missing)
    suite = Path("suite.json")
    _suite(suite)
    absent = Path(".promptregress") / "history.jsonl"
    code, _out, err = _invoke(
        [
            *_passing(suite),
            "--report-json",
            str(absent),
            "--no-history",
        ],
        capsys,
    )
    assert code == 2, err
    assert "the history file" in err
    assert not absent.exists()


def test_select_out_refuses_every_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--out`` must differ from the suite and from every comparison that was read."""
    monkeypatch.chdir(tmp_path)
    suite = Path("suite.json")
    _suite(suite)
    comparison = Path("cmp.json")
    code, _out, err = _invoke(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-template",
            "YES {input}",
            "--candidate-template",
            "NO {input}",
            "--max-regression",
            "0",
            "--report-json",
            str(comparison),
            "--no-history",
        ],
        capsys,
    )
    assert code == 1, err
    original = comparison.read_bytes()
    assert b"per_case" in original

    def refuse(out: Path) -> str:
        code, _out, err = _invoke(
            [
                "select",
                "--suite",
                str(suite),
                str(comparison),
                "--budget",
                "1",
                "--out",
                str(out),
            ],
            capsys,
        )
        assert code == 2, err
        assert comparison.read_bytes() == original
        return err

    err = refuse(comparison)
    assert "--out must be a different path from the comparison file" in err
    link = Path("out-link.json")
    link.symlink_to(comparison)
    err = refuse(link)
    assert "--out must be a different path from the comparison file" in err
    assert link.is_symlink()
    hard = Path("cmp-hard.json")
    os.link(comparison, hard)
    err = refuse(hard)
    assert "--out must be a different path from the comparison file" in err
    assert os.path.samefile(comparison, hard)
    assert hard.read_bytes() == original

    suite_link = Path("suite-link.json")
    suite_link.symlink_to(suite)
    suite_bytes = suite.read_bytes()
    err = refuse(suite_link)
    assert "--out must be a different path from --suite" in err
    assert suite.read_bytes() == suite_bytes
    assert comparison.read_bytes() == original


def test_repeated_csv_headers_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repeated CSV header is an error, including one that only adds whitespace."""
    monkeypatch.chdir(tmp_path)
    files = {
        "keep.csv": "id,input,reference\nc0,YES,YES\n",
        "drop.csv": "id,input,reference,input\nc0,YES,YES,NO\n",
        "space.csv": "id,input,reference,input \nc0,YES,YES,NO\n",
        "case.csv": "id,input,reference,Input\nc0,YES,YES,NO\n",
        "id.csv": "id,id ,input,reference\nc0,OTHER,ping,YES\n",
    }
    for name, text in files.items():
        Path(name).write_text(text, encoding="utf-8")

    def compare(name: str) -> tuple[int, str, str]:
        return _invoke(
            [
                "compare",
                name,
                "--provider",
                "echo",
                "--baseline-template",
                "YES",
                "--candidate-template",
                "{input}",
                "--max-regression",
                "0",
                "--no-history",
            ],
            capsys,
        )

    code, out, err = compare("keep.csv")
    assert code == 0, err
    assert "baseline_mean=1.000000" in out
    assert "candidate_mean=1.000000" in out
    assert "gate_passed=true" in out
    code, out, err = compare("case.csv")
    assert code == 0, err
    assert "candidate_mean=1.000000" in out
    assert "gate_passed=true" in out
    loaded = load_suite("case.csv")
    assert loaded.cases[0].id == "c0"
    assert loaded.cases[0].input == "YES"

    for name in ("drop.csv", "space.csv"):
        code, out, err = compare(name)
        assert code == 2, out
        assert "duplicate column 'input'" in err
        assert "gate_passed" not in out
        with pytest.raises(SuiteError, match="duplicate column 'input'"):
            load_suite(name)
    code, out, err = compare("id.csv")
    assert code == 2, out
    assert "duplicate column 'id'" in err
    with pytest.raises(SuiteError, match="duplicate column 'id'"):
        load_suite("id.csv")


def _close_run(name: str, score: float) -> RunResult:
    row = replace(case_result("c0", score, True), latency_ms=10.0)
    return RunResult(
        suite_name="tiny",
        config_name=name,
        results=[row],
        cost=CostEstimate(model="echo", usd=1.0),
    )


def test_close_scores_print_faithfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """1.0 and 1 - 1e-8 stay different numerals wherever both are shown."""
    monkeypatch.chdir(tmp_path)
    write_run_json(_close_run("alpha", 1.0), "a.json")
    write_run_json(_close_run("beta", _CLOSE), "b.json")
    code, out, err = _invoke(["pareto", "a.json", "b.json"], capsys)
    assert code == 0, err
    alpha = re.search(r"^alpha\s+(\S+)\s+1\.00000000\s+10\.000000\s+yes", out, re.M)
    beta = re.search(r"^beta\s+(\S+)\s+1\.00000000\s+10\.000000\s+no\s+alpha", out, re.M)
    assert alpha is not None and beta is not None
    assert alpha.group(1) != beta.group(1)
    assert float(alpha.group(1)) == 1.0
    assert float(beta.group(1)) == _CLOSE
    assert f"{1.0:.6f}" == f"{_CLOSE:.6f}"

    suite = Path("suite.json")
    suite.write_text(
        json.dumps(
            {
                "name": "tiny",
                "cases": [
                    {
                        "id": "c0",
                        "input": "0",
                        "reference": "0",
                        "assertions": [{"kind": "numeric_tolerance", "value": 0}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    code, out, err = _invoke(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-template",
            "0",
            "--candidate-template",
            "1e-8",
            "--max-regression",
            "0",
            "--no-history",
            "--cluster-failures",
            "--report-md",
            "cluster.md",
            "--report-html",
            "cluster.html",
        ],
        capsys,
    )
    assert code == 1, err
    assert "baseline_mean=1.00000000" in out
    assert "candidate_mean=0.99999999" in out
    drop = re.search(r"mean_score_drop=([0-9.]+)", out)
    assert drop is not None
    numeral = drop.group(1)
    assert numeral != "0.000000"
    assert f"{float(numeral):.6f}" == "0.000000"
    assert float(numeral) > 0
    markdown = Path("cluster.md").read_text(encoding="utf-8")
    html = Path("cluster.html").read_text(encoding="utf-8")
    assert numeral in markdown
    assert numeral in html

    rows = [
        {
            "timestamp": "t0",
            "command": "compare",
            "suite": "s",
            "metrics": {
                "mean_score": 0.5,
                "mean_diff": -1e-8,
                "pairwise_win_rate": 1.0,
                "gate_passed": False,
            },
        },
        {
            "timestamp": "t1",
            "command": "compare",
            "suite": "s",
            "metrics": {
                "mean_score": 0.5,
                "mean_diff": -1e-8,
                "pairwise_win_rate": _CLOSE,
                "gate_passed": False,
            },
        },
    ]
    Path("history.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    code, out, err = _invoke(["history", "--file", "history.jsonl"], capsys)
    assert code == 0, err
    rates = re.findall(r"pairwise_win_rate=([0-9.]+)", out)
    assert len(rates) == 2
    assert rates[0] != rates[1]
    assert float(rates[0]) == 1.0
    assert float(rates[1]) == _CLOSE
    assert out.count("mean_score=0.500000") == 2
    assert "mean_score=0.5000000" not in out
    assert out.count("mean_diff=-0.00000001") == 2

    write_run_json(_close_run("high", 1.0), ".promptregress/baselines/high.json")
    write_run_json(_close_run("low", _CLOSE), ".promptregress/baselines/low.json")
    os.utime(".promptregress/baselines/high.json", (1_700_000_000, 1_700_000_000))
    os.utime(".promptregress/baselines/low.json", (1_700_000_100, 1_700_000_100))
    code, out, err = _invoke(["baseline", "list"], capsys)
    assert code == 0, err
    high = re.search(r"^high\s+\S+\s+tiny\s+(\S+)", out, re.M)
    low = re.search(r"^low\s+\S+\s+tiny\s+(\S+)", out, re.M)
    assert high is not None and low is not None
    assert high.group(1) != low.group(1)
    assert float(high.group(1)) == 1.0
    assert float(low.group(1)) == _CLOSE

    code, out, err = _invoke(["flaky", "tiny"], capsys)
    assert code == 0, err
    flaky = re.search(
        r"^c0\s+2\s+0\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$",
        out,
        re.M,
    )
    assert flaky is not None
    flip_rate, mean, deviation, minimum, maximum = flaky.groups()
    assert flip_rate == "0.000000"
    assert minimum != maximum
    assert float(maximum) == 1.0
    assert float(minimum) == _CLOSE
    assert float(mean) == pytest.approx((1.0 + _CLOSE) / 2)
    assert deviation != "0.000000"
    assert f"{float(deviation):.6f}" == "0.000000"
    assert float(deviation) > 0


def _limited(cwd: Path, limit: int, argv: list[str]) -> subprocess.CompletedProcess[str]:
    script = (
        "import resource, signal, sys\n"
        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[1]), int(sys.argv[1])))\n"
        "from promptregress.cli import main\n"
        "raise SystemExit(main(sys.argv[2:]))\n"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", script, str(limit), *argv],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _temps(root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, _dirnames, names in os.walk(root):
        for name in names:
            if name.endswith(".tmp"):
                found.append(name)
    return found


def _assert_kept(cwd: Path, limit: int, argv: list[str], path: Path, before: bytes) -> str:
    result = _limited(cwd, limit, argv)
    assert result.returncode == 2, result.stderr
    assert "[Errno 27] File too large" in result.stderr
    assert path.read_bytes() == before
    assert _temps(cwd) == []
    return result.stdout


def test_report_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A short write leaves the previous document in place."""
    monkeypatch.chdir(tmp_path)
    history_rows = [
        json.dumps(
            {
                "timestamp": f"t{index}",
                "command": "run",
                "suite": "s",
                "metrics": {"mean_score": 1.0 if index < 4 else 0.0},
            }
        )
        for index in range(8)
    ]
    history = Path("history.jsonl")
    history.write_text("\n".join(history_rows) + "\n", encoding="utf-8")
    page = Path("page.html")
    page.write_text("<previous-good-trend/>\n", encoding="utf-8")
    trend_before = page.read_bytes()
    assert len(trend_before) == 23
    stdout = _assert_kept(
        tmp_path,
        80,
        ["trend", "s", "--file", "history.jsonl", "--out", "page.html"],
        page,
        trend_before,
    )
    assert "n=8" in stdout

    point = Path("cp.json")
    point.write_text('{"marker":"previous-good"}', encoding="utf-8")
    point_before = point.read_bytes()
    stdout = _assert_kept(
        tmp_path,
        80,
        [
            "changepoint",
            "--file",
            "history.jsonl",
            "--out",
            "cp.json",
            "--permutations",
            "20",
        ],
        point,
        point_before,
    )
    assert stdout == ""

    _suite(Path("suite.json"))
    Path("matrix.yaml").write_text(
        "- name: alpha\n  provider: echo\n  template: '{input}'\n"
        "- name: beta\n  provider: echo\n  template: 'YES {input}'\n",
        encoding="utf-8",
    )
    rank = Path("rank.md")
    rank.write_text("previous-good-matrix", encoding="utf-8")
    rank_before = rank.read_bytes()
    stdout = _assert_kept(
        tmp_path,
        80,
        [
            "matrix",
            "suite.json",
            "matrix.yaml",
            "--report-md",
            "rank.md",
            "--n-boot",
            "20",
        ],
        rank,
        rank_before,
    )
    assert stdout == ""

    wide = {
        "name": "tiny",
        "cases": [
            {
                "id": f"c{index}",
                "input": "ping",
                "reference": "YES",
                "assertions": [{"kind": "contains", "value": "YES"}],
            }
            for index in range(5)
        ],
    }
    Path("wide.json").write_text(json.dumps(wide), encoding="utf-8")
    code, _out, err = _invoke(
        [
            "compare",
            "wide.json",
            "--provider",
            "echo",
            "--baseline-template",
            "YES {input}",
            "--candidate-template",
            "NO {input}",
            "--max-regression",
            "0",
            "--report-json",
            "cmp.json",
            "--no-history",
        ],
        capsys,
    )
    assert code == 1, err
    risk = Path("risk.json")
    risk.write_text('{"marker":"previous-good"}', encoding="utf-8")
    risk_before = risk.read_bytes()
    stdout = _assert_kept(
        tmp_path,
        60,
        ["risk", "cmp.json", "--out", "risk.json"],
        risk,
        risk_before,
    )
    assert stdout == ""

    ablated = Path("ablated.json")
    ablated.write_text('{"marker":"previous-good"}', encoding="utf-8")
    ablated_before = ablated.read_bytes()
    stdout = _assert_kept(
        tmp_path,
        200,
        [
            "ablate",
            "--suite",
            "suite.json",
            "--template",
            "## one\nSay YES\n## two\n{input}\n",
            "--provider",
            "mock",
            "--mock-rules",
            '[["ping","YES"]]',
            "--out",
            "ablated.json",
            "--n-boot",
            "20",
        ],
        ablated,
        ablated_before,
    )
    assert stdout == ""

    selected = Path("out.json")
    selected.write_text('{"marker":"previous-good"}', encoding="utf-8")
    selected_before = selected.read_bytes()
    result = _limited(
        tmp_path,
        40,
        [
            "select",
            "--suite",
            "suite.json",
            "cmp.json",
            "--budget",
            "1",
            "--out",
            "out.json",
        ],
    )
    assert result.returncode == 2, result.stderr
    assert "cannot write suite to out.json" in result.stderr
    assert "[Errno 27] File too large" in result.stderr
    assert selected.read_bytes() == selected_before
    assert result.stdout == ""
    assert _temps(tmp_path) == []

    junit = Path("out.xml")
    junit.write_text("<previous-good-junit/>\n", encoding="utf-8")
    junit_before = junit.read_bytes()
    assert len(junit_before) == 23
    stdout = _assert_kept(
        tmp_path,
        120,
        [
            "compare",
            "suite.json",
            "--provider",
            "mock",
            "--mock-rules",
            '[["BASE","YES"],["CAND","NO"]]',
            "--baseline-template",
            "BASE {input}",
            "--candidate-template",
            "CAND {input}" + ("Z" * 2000),
            "--max-regression",
            "0",
            "--no-history",
            "--junit-xml",
            "out.xml",
        ],
        junit,
        junit_before,
    )
    assert stdout == ""


def _near(cell: float, *, seed: int = 13):
    rows = [[1.0] * 5, [1.0] * 5, [1.0] * 5, [*([1.0] * 4), cell]]
    return fit_2pl(
        rows,
        case_ids=[f"c{index}" for index in range(5)],
        model_names=["a", "b", "c", "d"],
        seed=seed,
        iterations=800,
    )


def _assert_lower_last(fit: IRTResult) -> None:
    text = format_irt(fit)
    assert "abilities=uninformative" not in text
    assert fit.abilities[-1].model == "d"
    shared = fit.abilities[:-1]
    assert [item.model for item in shared] == ["a", "b", "c"]
    assert {item.rank for item in shared} == {1}
    assert len({item.theta for item in shared}) == 1
    assert shared[0].theta > fit.abilities[-1].theta
    assert fit.abilities[-1].rank == 4
    assert all(case.very_easy and 1.3 < case.a < 1.5 for case in fit.cases)


def test_near_constant_irt_ranks_by_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A one-cell gap is not ranked by start jitter, and the lower score is last."""
    fit = _near(_CLOSE)
    _assert_lower_last(fit)
    again = _near(_CLOSE, seed=99)
    assert [(item.model, item.rank, item.theta) for item in again.abilities] == [
        (item.model, item.rank, item.theta) for item in fit.abilities
    ]
    _assert_lower_last(_near(math.nextafter(1.0, 0.0)))

    monkeypatch.chdir(tmp_path)
    ids = [f"c{index}" for index in range(5)]
    for name, last in (("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", _CLOSE)):
        scores = [1.0, 1.0, 1.0, 1.0, last]
        write_run_json(
            RunResult(
                suite_name="tiny",
                config_name=name,
                results=[
                    case_result(case_id, score, True)
                    for case_id, score in zip(ids, scores, strict=True)
                ],
            ),
            f"{name}.json",
        )
    code, out, err = _invoke(
        [
            "irt",
            "a.json",
            "b.json",
            "c.json",
            "d.json",
            "--response",
            "score",
            "--iterations",
            "800",
        ],
        capsys,
    )
    assert code == 0, err
    assert "abilities=uninformative" not in out
    assert "| 1 | a |" in out
    assert "| 1 | b |" in out
    assert "| 1 | c |" in out
    assert "| 4 | d |" in out
    table = [
        line
        for line in out.splitlines()
        if line.startswith("| ") and "rank" not in line and "---" not in line and "case" not in line
    ]
    ability_rows = table[:4]
    assert [line.split("|")[2].strip() for line in ability_rows] == ["a", "b", "c", "d"]

    names = ["a", "b", "c", "d"]
    case_ids = [f"c{index}" for index in range(5)]
    tied = fit_2pl([[1.0] * 5] * 4, case_ids=case_ids, model_names=names, seed=13)
    assert [item.rank for item in tied.abilities] == [1, 1, 1, 1]
    assert [item.theta for item in tied.abilities] == [0.0, 0.0, 0.0, 0.0]
    assert [item.model for item in tied.abilities] == names
    assert "abilities=uninformative" in format_irt(tied)

    clean = fit_2pl(
        [[1.0] * 5, [1.0] * 5, [0.0] * 5, [0.0] * 5],
        case_ids=case_ids,
        model_names=["h1", "h2", "l1", "l2"],
        seed=13,
    )
    assert sorted(item.rank for item in clean.abilities) == [1, 2, 3, 4]
    assert sum(item.theta > 3 for item in clean.abilities) == 2
    assert sum(item.theta < -3 for item in clean.abilities) == 2

    one = fit_2pl([[1.0]], case_ids=["only"], model_names=["only"])
    assert one.iterations == 800
    assert one.abilities[0].theta == 0.0
    assert one.abilities[0].rank == 1
    assert one.cases[0].very_easy
