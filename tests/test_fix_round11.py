"""Regressions from the round-11 review."""

import errno
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main
from promptregress.irt import fit_2pl
from test_fix_round10 import ABLATE, COMPARE, MATRIX, RUN, _run, _suite, _write


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _suite(1)
    _write(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": name} for name in ("YES", "NO")],
    )


@pytest.mark.usefixtures("project")
@pytest.mark.parametrize(
    ("command", "prompt", "report_flag"),
    [
        ([*RUN, "--out", "run.json", "--no-history"], "YES", "--junit-xml"),
        ([*COMPARE, "--no-history"], "YES", "--report-html"),
        (MATRIX, "YES", "--report-md"),
        (ABLATE, "## Section\nYES", "--out"),
    ],
)
@pytest.mark.parametrize("protected", ["input", "report"])
def test_cache_repair_preserves_protected_directory_symlink(
    command: list[str],
    prompt: str,
    report_flag: str,
    protected: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache = ResponseCache("cache")
    entry = cache.directory / f"{cache.key('echo', 'echo', prompt)}.json"
    files = Path("files")
    files.mkdir()
    (files / "suite.json").write_bytes(Path("suite.json").read_bytes())
    (files / "report").write_bytes(b"previous report\n")
    entry.symlink_to(files.absolute(), target_is_directory=True)
    args = [*command, "--cache", "cache"]
    if protected == "input":
        path = entry / "suite.json"
        args[args.index("suite.json")] = str(path)
        label = "--suite"
    else:
        path = entry / "report"
        args.extend((report_flag, str(path)))
        label = report_flag
    original = path.read_bytes()

    status = main(args)

    assert entry.is_symlink()
    assert path.read_bytes() == original
    assert status == 2
    assert f"must be a different path from {label}" in capsys.readouterr().err


@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("through_entry", [True, False])
def test_cache_protects_only_paths_that_traverse_the_directory_link(through_entry: bool) -> None:
    cache = ResponseCache("cache-alias", protected_paths=[("--suite", Path("route/suite.json"))])
    cache.directory.rename("cache")
    cache.directory.symlink_to("cache", target_is_directory=True)
    entry = Path("cache") / f"{cache.key('echo', 'echo', 'YES')}.json"
    files = Path("files")
    files.mkdir()
    Path("suite.json").rename(files / "suite.json")
    original = (files / "suite.json").read_bytes()
    entry.symlink_to(files.absolute(), target_is_directory=True)
    Path("route").symlink_to(entry if through_entry else files, target_is_directory=True)

    if through_entry:
        with pytest.raises(ValueError, match="must be a different path from --suite"):
            cache.put("echo", "echo", "YES", "response")
    else:
        cache.put("echo", "echo", "YES", "response")
        assert cache.get("echo", "echo", "YES") == "response"

    assert entry.is_symlink() == through_entry
    assert Path("route/suite.json").read_bytes() == original


@pytest.mark.usefixtures("project")
@pytest.mark.parametrize(
    ("command", "first_path", "last_path"),
    [
        (["init", "scaffold"], "scaffold/suite.json", "scaffold/promptregress.yaml"),
        (
            [*RUN, "--out", "run.json", "--junit-xml", "run.xml", "--no-history"],
            "run.json",
            "run.xml",
        ),
        (
            [*COMPARE, "--report-json", "cmp.json", "--report-md", "cmp.md", "--no-history"],
            "cmp.json",
            "cmp.md",
        ),
        ([*MATRIX, "--report-json", "grid.json", "--report-md", "grid.md"], "grid.json", "grid.md"),
    ],
)
@pytest.mark.parametrize("second_fails", [True, False])
def test_concurrent_output_rollback_restores_only_successful_writes(
    command: list[str],
    first_path: str,
    last_path: str,
    second_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, last = Path(first_path), Path(last_path)
    first.parent.mkdir(exist_ok=True)
    original = (b"old first report\n", b"old last report\n")
    first.write_bytes(original[0])
    last.write_bytes(original[1])
    replace = os.replace
    second_installed, first_finished = Event(), Event()
    statuses = {}
    newer = []

    def install(src: str | Path, dst: str | Path) -> None:
        if Path(dst) != last:
            return replace(src, dst)
        if not second.is_alive():
            assert first.read_bytes() != original[0]
            second.start()
            assert second_installed.wait(10)
            raise PermissionError(errno.EACCES, "first install failure", dst)
        if second_fails:
            second_installed.set()
            assert first_finished.wait(10)
            raise PermissionError(errno.EACCES, "second install failure", dst)
        replace(src, dst)

    def run_second() -> None:
        try:
            statuses["second"] = main(command)
            newer.extend((first.read_bytes(), last.read_bytes()))
        finally:
            second_installed.set()

    second = Thread(target=run_second, daemon=True)
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    try:
        statuses["first"] = main(command)
    finally:
        first_finished.set()
        if second.ident is not None:
            second.join(10)

    assert not second.is_alive()
    assert statuses == {"first": 2, "second": 2 if second_fails else 0}
    assert (first.read_bytes(), last.read_bytes()) == (original if second_fails else tuple(newer))
    if not second_fails:
        assert all(before != after for before, after in zip(original, newer, strict=True))
    assert not list(first.parent.glob(f".{first.name}.*"))
    assert not list(last.parent.glob(f".{last.name}.*"))
    err = capsys.readouterr().err
    assert "first install failure" in err
    assert ("second install failure" in err) == second_fails


@pytest.mark.parametrize("originally_present", [True, False])
def test_output_rollback_rebases_a_separate_process_backup(
    originally_present: bool, project: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path("scaffold")
    root.mkdir()
    suite, config = root / "suite.json", root / "promptregress.yaml"
    if originally_present:
        suite.symlink_to("missing.json")
    config.write_bytes(b"old config\n")
    child_code = """
import os
from pathlib import Path
from unittest.mock import patch
from promptregress.cli import main

replace = os.replace

def install(src, dst):
    if Path(dst) == Path('scaffold/promptregress.yaml'):
        print('ready', flush=True)
        input()
        raise PermissionError('second install failure')
    replace(src, dst)

with patch('promptregress.junit_xml.os.replace', install):
    raise SystemExit(main(['init', 'scaffold']))
"""
    replace = os.replace
    child = None

    def install(src: str | Path, dst: str | Path) -> None:
        nonlocal child
        if Path(dst) != config:
            return replace(src, dst)
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", child_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert child.stdout is not None
        result = []
        reader = Thread(target=lambda: result.append(child.stdout.readline()), daemon=True)
        reader.start()
        reader.join(10)
        assert result == ["ready\n"]
        raise PermissionError("first install failure")

    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    try:
        assert main(["init", str(root)]) == 2
        assert child is not None
        _, err = child.communicate("\n", timeout=10)
        assert child.returncode == 2
        assert "second install failure" in err
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=10)

    assert set(root.iterdir()) == ({suite, config} if originally_present else {config})
    if originally_present:
        assert suite.readlink() == Path("missing.json")
    assert config.read_bytes() == b"old config\n"


def test_fit_2pl_is_invariant_to_case_column_order() -> None:
    rows = [list(map(int, row)) for row in ("10000", "11010", "01101", "01101")]
    results = []
    for order in (range(5), reversed(range(5))):
        order = list(order)
        ids = [f"c{i}" for i in order]
        result = fit_2pl(
            [[row[i] for i in order] for row in rows],
            case_ids=ids,
            model_names=list("abcd"),
            seed=13,
            min_discrimination=0.15,
        )
        assert [row.case_id for row in result.cases] == ids
        results.append(result)

    by_case = [{case.case_id: case for case in result.cases} for result in results]
    assert by_case[0]["c3"].low_discrimination
    assert by_case[0] == by_case[1]
    assert results[0].abilities == results[1].abilities


@pytest.fixture
def comparisons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.chdir(tmp_path)
    _write(
        "other.json",
        {"baseline": _run("x", [0.75, 1, 1, 0, 0]), "candidate": _run("y", [0.25, 0, 1, 1, 1])},
    )
    return {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }


@pytest.mark.parametrize(
    "field", ["prompt_tokens", "completion_tokens", "total_tokens", "input_length", "n_samples"]
)
def test_audit_validates_integer_fields_before_deduplication(
    field: str, comparisons: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    comparisons["baseline"]["results"][0][field] = 1
    _write("good.json", comparisons)
    comparisons["baseline"]["results"][0][field] = 1.0
    _write("bad.json", comparisons)

    for paths in (["good.json", "bad.json"], ["bad.json", "good.json"]):
        assert main(["audit", *paths, "other.json", "--json"]) == 2
        err = capsys.readouterr().err
        assert "bad.json baseline" in err
        assert f"results[0].{field} must be" in err


@pytest.mark.parametrize("latency", [9007199254740992, 9007199254740993, 9007199254740994])
def test_audit_deduplicates_large_equivalent_json_numbers(
    latency: int, comparisons: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    comparisons["baseline"]["results"][0]["latency_ms"] = latency
    _write("a.json", comparisons)
    Path("b.json").write_text(
        Path("a.json").read_text(encoding="utf-8").replace(str(latency), f"{latency}.0", 1),
        encoding="utf-8",
    )
    for paths in (["a.json", "b.json"], ["b.json", "a.json"]):
        assert main(["audit", *paths, "--json"]) == 2
        assert "got 2 configs and 5 cases" in capsys.readouterr().err


@pytest.mark.usefixtures("project")
@pytest.mark.parametrize("surface", ["history", "trend", "flaky"])
def test_related_report_columns_keep_close_scores_distinct(
    surface: str, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = [math.nextafter(0.1000005, 0), math.nextafter(0.1000005, 1), 0.3, 0.3000001]
    rows = [
        {
            "timestamp": f"2026-01-0{i + 1}",
            "command": "compare",
            "suite": "tiny",
            "metrics": {"mean_score": score, "pairwise_win_rate": score},
        }
        for i, score in enumerate(scores)
    ]
    Path("history.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    baselines = Path(".promptregress/baselines")
    baselines.mkdir(parents=True)
    for name in ("a", "b"):
        _write(baselines / f"{name}.json", _run(name, scores))

    if surface == "history":
        assert main(["history", "--file", "history.jsonl"]) == 0
        rendered = re.findall(r"pairwise_win_rate=(\S+)", capsys.readouterr().out)
        columns = [rendered]
    elif surface == "trend":
        assert main(["trend", "tiny", "--file", "history.jsonl", "--out", "trend.html"]) == 0
        html = Path("trend.html").read_text(encoding="utf-8")
        columns = [re.findall(r'<tr><td>2026-01-0[1-4]</td><td class="num">([^<]+)', html)]
    else:
        assert main(["flaky", "tiny", "--out", "flaky.json"]) == 0
        by_case = {
            line.split()[0]: line.split()
            for line in capsys.readouterr().out.splitlines()
            if re.match(r"^c[0-3]\s", line)
        }
        columns = [[by_case[f"c{i}"][index] for i in range(4)] for index in (4, 6, 7)]

    for column in columns:
        assert len(column) == 4
        assert float(column[0]) < float(column[1]) < float(column[2]) < float(column[3])
