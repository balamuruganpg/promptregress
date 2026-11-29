"""Regressions from the v0.15.9 review."""

import errno
import json
import math
import os
import re
import stat
from pathlib import Path

import pytest

from helpers import run_with
from promptregress.cli import main
from promptregress.irt import fit_2pl
from promptregress.report import write_json, write_run_json
from promptregress.stats import compare_runs

RUN = ["run", "suite.json", "--provider", "echo", "--config-name", "echo", "--template", "YES"]
COMPARE = [
    "compare",
    "suite.json",
    "--provider",
    "echo",
    "--baseline-template",
    "YES",
    "--candidate-template",
    "NO",
]
ABLATE = ["ablate", "--suite", "suite.json", "--provider", "echo", "--template", "## test\nYES"]
HISTORY = Path(".promptregress/history.jsonl")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _case(index: int = 0, *, input_text: str = "ping") -> dict[str, object]:
    return {
        "id": f"c{index}",
        "input": input_text,
        "reference": "YES",
        "assertions": [{"kind": "contains", "value": "YES"}],
    }


def _comparison(
    path: Path, base_scores: list[float], cand_scores: list[float], *, all_pass: bool = False
) -> None:
    baseline, candidate = (
        run_with(
            [(f"c{i}", score, all_pass or score > 0.5) for i, score in enumerate(scores)],
            name,
            suite="tiny",
        )
        for name, scores in (("baseline", base_scores), ("candidate", cand_scores))
    )
    write_json(compare_runs(baseline, candidate, n_boot=20), path)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    _write_json(Path("suite.json"), {"name": "tiny", "cases": [_case()]})
    return tmp_path


@pytest.fixture
def comparison(project: Path) -> Path:
    path = project / "cmp.json"
    _comparison(path, [1.0], [0.0])
    return path


@pytest.fixture
def matrix(project: Path) -> Path:
    path = project / "matrix.yaml"
    path.write_text(
        "- name: alpha\n  provider: echo\n  template: 'YES'\n"
        "- name: beta\n  provider: echo\n  template: 'YES {input}'\n",
        encoding="utf-8",
    )
    return path


def test_saved_baseline_cannot_replace_suite_or_history(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = Path("suite.json").read_bytes()
    stored = Path(".promptregress/baselines/saved.json")
    stored.parent.mkdir(parents=True)
    stored.write_bytes(suite)
    run = [*RUN, "--out", "run.json", "--save-baseline", "saved"]
    assert main([run[0], str(stored), *run[2:], "--no-history"]) == 2
    assert "--save-baseline must be a different path from --suite" in capsys.readouterr().err
    assert stored.read_bytes() == suite
    assert not Path("run.json").exists()
    assert not HISTORY.exists()

    stored.unlink()
    HISTORY.symlink_to("baselines/saved.json")
    for flags in ([], ["--no-history"]):
        assert main([*run, *flags]) == 2
        assert "--save-baseline must be a different path from the history file" in (
            capsys.readouterr().err
        )
        assert not stored.exists()
        assert not Path("run.json").exists()
        assert HISTORY.readlink() == Path("baselines/saved.json")


def test_other_writers_reserve_default_history(
    project: Path, comparison: Path, matrix: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        {
            "timestamp": f"t{i}",
            "suite": "tiny",
            "command": "run",
            "metrics": {"mean_score": int(i < 4)},
        }
        for i in range(8)
    ]
    before = "".join(json.dumps(row) + "\n" for row in rows).encode()
    HISTORY.parent.mkdir()
    HISTORY.write_bytes(before)
    Path("other.jsonl").write_bytes(before)
    _write_json(Path("suite.jsonl"), _case())
    _write_json(Path("calibration.jsonl"), {"input": "ping", "output": "YES", "human_score": 1})
    write_run_json(run_with([("c0", 1, True)], "echo"), "run.json")
    alias = Path("alias.jsonl")
    alias.hardlink_to(HISTORY)
    commands = [
        ["trend", "tiny", "--file", "other.jsonl", "--out"],
        ["changepoint", "--file", "other.jsonl", "--out"],
        ["matrix", "suite.json", str(matrix), "--report-json"],
        ["matrix", "suite.json", str(matrix), "--report-md"],
        ["risk", str(comparison), "--out"],
        [*ABLATE, "--out"],
        ["select", "--suite", "suite.jsonl", str(comparison), "--budget", "1", "--out"],
        ["synth", "--suite", "suite.json", "--out"],
        ["flaky", "tiny", "--out"],
        ["audit", str(comparison), "--out"],
        [
            "calibrate",
            "calibration.jsonl",
            "--rubric",
            "Match",
            "--judge-provider",
            "echo",
            "--out",
        ],
        ["pareto", str(comparison), "--out"],
        ["irt", "run.json", "run.json", "--out"],
        ["bayes", str(comparison), "--out"],
        ["power", "--effect", "1", "--out"],
    ]
    for argv in commands:
        assert main([*argv, str(alias)]) == 2, argv
        assert "different path from the history file" in capsys.readouterr().err, argv
        assert alias.samefile(HISTORY)
        assert HISTORY.read_bytes() == before

    Path("scaffold").mkdir()
    Path("scaffold/promptregress.yaml").symlink_to(HISTORY.resolve())
    assert main(["init", "scaffold"]) == 2
    assert "different path from the history file" in capsys.readouterr().err
    assert not Path("scaffold/suite.json").exists()
    assert HISTORY.read_bytes() == before
    assert Path("other.jsonl").read_bytes() == before


def test_synth_and_init_preserve_destinations_if_staging_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = Path("synth.json")
    output.write_bytes(b"previous synthesis\n")
    Path("scaffold").mkdir()
    suite, config = Path("scaffold/suite.json"), Path("scaffold/promptregress.yaml")
    suite.write_bytes(b"previous suite\n")
    config.write_bytes(b"previous config\n")
    real_fsync = os.fsync
    attempts = 0

    def fail_on_selected_file(descriptor: int) -> None:
        nonlocal attempts
        attempts += 1
        if attempts in {1, 3}:
            raise OSError(errno.EFBIG, os.strerror(errno.EFBIG))
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_on_selected_file)
    assert main(["synth", "--suite", "suite.json", "--out", str(output)]) == 2
    assert main(["init", "scaffold"]) == 2
    assert capsys.readouterr().err.count(f"[Errno {errno.EFBIG}]") == 2
    assert attempts == 3
    assert output.read_bytes() == b"previous synthesis\n"
    assert suite.read_bytes() == b"previous suite\n"
    assert config.read_bytes() == b"previous config\n"
    assert list(project.rglob("*.tmp")) == []


def test_multiple_outputs_cannot_share_a_destination(
    project: Path, matrix: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("sub").mkdir()
    before = b"previous\n"
    Path("result").write_bytes(before)
    Path("alias").hardlink_to("result")
    for argv, last_flag, first_flag in (
        (
            [*COMPARE, "--report-json", "result", "--report-md", "sub/../result"],
            "--report-md",
            "--report-json",
        ),
        ([*RUN, "--out", "result", "--junit-xml", "./result"], "--junit-xml", "--out"),
        (
            [
                "matrix",
                "suite.json",
                str(matrix),
                "--report-json",
                "result",
                "--report-md",
                "alias",
            ],
            "--report-md",
            "--report-json",
        ),
        (
            [*RUN, "--out", ".promptregress/baselines/saved.json", "--save-baseline", "saved"],
            "--save-baseline",
            "--out",
        ),
    ):
        assert main(argv) == 2, argv
        assert f"{last_flag} must be a different path from {first_flag}" in capsys.readouterr().err
        assert Path("result").read_bytes() == before
        assert Path("alias").samefile("result")
        assert not Path(".promptregress").exists()


def test_atomic_report_replacement_preserves_permissions(project: Path, matrix: Path) -> None:
    for path, mode in ((Path("result.json"), 0o644), (Path("result.md"), 0o640)):
        path.write_bytes(b"previous\n")
        path.chmod(mode)
    assert (
        main(
            [
                "matrix",
                "suite.json",
                str(matrix),
                "--report-json",
                "result.json",
                "--report-md",
                "result.md",
            ]
        )
        == 0
    )
    assert stat.S_IMODE(Path("result.json").stat().st_mode) == 0o644
    assert stat.S_IMODE(Path("result.md").stat().st_mode) == 0o640
    assert Path("result.json").read_bytes() != b"previous\n"
    assert Path("result.md").read_bytes() != b"previous\n"


def test_doctor_does_not_touch_existing_probe(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = Path(".promptregress/cache")
    cache.mkdir(parents=True)
    probe = cache / ".doctor-write-probe"
    target = Path("previous")
    target.write_bytes(b"previous cache data\n")
    probe.symlink_to(target.resolve())
    assert main(["doctor"]) == 0
    assert "writable" in capsys.readouterr().out
    assert probe.is_symlink()
    assert target.read_bytes() == b"previous cache data\n"
    assert list(cache.iterdir()) == [probe]


def test_seeded_compare_gate_is_invariant_to_pair_order(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [_case(i, input_text="NO" if i < 2 else "YES") for i in range(7)]
    reports = []
    for filename, rows in (("forward.json", cases), ("reverse.json", cases[::-1])):
        _write_json(Path(filename), {"name": "tiny", "cases": rows})
        report_path = Path(filename + ".report")
        assert (
            main(
                [
                    "compare",
                    filename,
                    "--provider",
                    "echo",
                    "--baseline-template",
                    "YES",
                    "--candidate-template",
                    "{input}",
                    "--max-regression",
                    "0.6428571428571428",
                    "--seed",
                    "13",
                    "--no-history",
                    "--report-json",
                    str(report_path),
                ]
            )
            == 0
        )
        text = capsys.readouterr().out
        assert "ci_low=-0.571429\n" in text
        assert "gate_passed=true\n" in text
        reports.append(json.loads(report_path.read_text(encoding="utf-8"))["per_case"])
    assert reports[0] == reports[1][::-1]


def test_compare_rejects_paths_before_any_provider_call(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = Path("suite.json").read_bytes()
    assert (
        main([*COMPARE, "--no-history", "--cache", "cache", "--report-json", "./suite.json"]) == 2
    )
    assert "--report-json must be a different path from --suite" in capsys.readouterr().err
    assert not Path("cache").exists()
    assert Path("suite.json").read_bytes() == before

    HISTORY.parent.mkdir()
    HISTORY.symlink_to(project / "suite.json")
    assert main([*COMPARE, "--cache", "cache", "--report-json", "report.json"]) == 2
    assert "history file must be a different path from --suite" in capsys.readouterr().err
    assert not Path("cache").exists()
    assert not Path("report.json").exists()
    assert Path("suite.json").read_bytes() == before


def test_irt_fallback_ranks_exact_row_means() -> None:
    h, e = math.nextafter(1.0, 0.0), 2**-28
    split = [[1, 1 - 2 * e], [1 - e, 1 - e], [1, 1 - 2 * e]]
    anchored = [[0, h, h], *([[0, 1, 1]] * 3)]
    permuted = [row[1:] + row[:1] for row in anchored]
    short = [[1] * 5] * 3 + [[1, 1, 1, 1 - e, 1 - e]]
    results = []
    for rows, iterations, seed in (
        (split, 800, 13),
        (anchored, 800, 13),
        (permuted, 800, 13),
        (short, 1, 0),
    ):
        results.append(
            fit_2pl(
                rows,
                model_names=list("abcd"[: len(rows)]),
                case_ids=list("ijklm"[: len(rows[0])]),
                iterations=iterations,
                seed=seed,
            )
        )
    tied, forward, reverse, early = results
    assert [item.rank for item in tied.abilities] == [1, 1, 1]
    assert forward.abilities == reverse.abilities
    for fit, lower in ((forward, "a"), (early, "d")):
        assert [item.rank for item in fit.abilities] == [1, 1, 1, 4]
        assert fit.abilities[-1].model == lower
        assert fit.abilities[-1].theta < fit.abilities[0].theta


def test_select_budget_one_uses_precise_variance(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_json(Path("suite.json"), {"name": "tiny", "cases": [_case(), _case(1)]})
    for path, scores in (
        (Path("r1.json"), [0.5, 0.125]),
        (Path("r2.json"), [0.5 + 2**-53, 0.125 + 5 * 2**-55]),
    ):
        _comparison(path, scores, scores, all_pass=True)
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                "r1.json",
                "r2.json",
                "--budget",
                "1",
                "--json",
                "--out",
                "selected.json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    selected = json.loads(Path("selected.json").read_text(encoding="utf-8"))["cases"]
    assert [item["id"] for item in selected] == ["c1"]
    assert payload["selected"][0]["candidate_variance"] == (5 * 2**-55) ** 2 / 4


def test_audit_counts_same_file_once(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _comparison(Path("audit.json"), [1, 1, 1, 0, 0], [0, 0, 1, 1, 1])
    Path("hard.json").hardlink_to("audit.json")
    Path("link.json").symlink_to("audit.json")
    for second in ("./audit.json", "hard.json", "link.json"):
        assert main(["audit", "audit.json", second, "--json"]) == 2
        assert "got 2 configs and 5 cases" in capsys.readouterr().err


def test_comparison_loader_rejects_duplicate_keys_and_malformed_history(
    project: Path, comparison: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = comparison.read_text(encoding="utf-8")
    Path("duplicate.json").write_text(
        text.replace('"passed": false,', '"passed": false, "passed": true,', 1),
        encoding="utf-8",
    )
    for argv in (["bayes", "duplicate.json"], ["power", "--from-report", "duplicate.json"]):
        assert main(argv) == 2
        assert "duplicate.json: invalid JSON: duplicate key 'passed'" in capsys.readouterr().err
    for content in ('{"command": []}', '{"command": {}, "metrics": {}}\n{"command": "run"}'):
        Path("malformed.json").write_text(content, encoding="utf-8")
        assert main(["bayes", "malformed.json"]) == 2
        assert "error: malformed.json:" in capsys.readouterr().err


def test_bayes_tail_at_largest_delta(comparison: Path, capsys: pytest.CaptureFixture[str]) -> None:
    delta = math.nextafter(1.0, 0.0)
    assert main(["bayes", str(comparison), "--delta", str(delta), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    gap = 1.0 - delta
    assert result["p_worse_than_delta"] == pytest.approx(
        gap**3 * (2 - 1.25 * gap), rel=1e-12, abs=0
    )


def test_text_preserves_small_differences(
    project: Path, comparison: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = {**_case(), "reference": "0", "assertions": [{"kind": "numeric_tolerance", "value": 0}]}
    _write_json(Path("suite.json"), {"name": "tiny", "cases": [case]})
    for template, expected in (("0", 1.0), ("1e-8", 0.99999999)):
        assert main([*RUN[:-1], template, "--out", "run.json", "--no-history"]) == 0
        assert _number(capsys.readouterr().out, "mean_score") == expected

    assert (
        main(
            [
                "ablate",
                "--suite",
                "suite.json",
                "--provider",
                "mock",
                "--template",
                "## one\nKEEP\n## two\nCHANGE\n{input}\n",
                "--mock-rules",
                '[["CHANGE", "0"], ["KEEP", "1e-8"]]',
                "--n-boot",
                "20",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert _number(out, "full_mean") == 1.0
    section = next(line for line in out.splitlines() if line.startswith("- two "))
    assert _number(section, "mean") == 0.99999999
    assert _number(section, "delta") < 0
    interval = re.search(r"ci=\[([^,]+), ([^\]]+)\]", section)
    assert interval is not None and all(float(value) < 0 for value in interval.groups())

    _comparison(Path("numeric.json"), [1.0], [0.99999999], all_pass=True)
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                "numeric.json",
                "--budget",
                "1",
                "--out",
                "selected.json",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert _number(out, "mean_drop") > 0
    assert _number(out, "priority") > 0

    for name, second in (("a", math.nextafter(1.0, 0.0)), ("b", 1.0)):
        write_run_json(run_with([("x", 0.0, False), ("y", second, True)], name), f"{name}.json")
    assert main(["irt", "a.json", "b.json"]) == 0
    out = capsys.readouterr().out
    thetas = re.findall(r"^\| [12] \| [ab] \| ([^|]+) \|$", out, re.MULTILINE)
    assert len(thetas) == 2 and float(thetas[0]) > 0 > float(thetas[1])

    assert main(["bayes", str(comparison), "--delta", "0.99999999"]) == 0
    out = capsys.readouterr().out
    assert _number(out, "delta") == 0.99999999
    assert _number(out, "p_worse_than_delta") > 0


def _number(text: str, key: str) -> float:
    match = re.search(rf"\b{key}=([^\s]+)", text)
    assert match is not None, text
    return float(match[1])
