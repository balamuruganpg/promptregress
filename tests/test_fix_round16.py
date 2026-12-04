"""Regressions from the round-16 review."""

import json
import os
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress.cli import main
from test_fix_round10 import COMPARE, RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("alpha", 1, "must be in [0, 1)"),
        ("ci_method", "bogus", "must be 'percentile' or 'bca'"),
    ],
)
def test_audit_rejects_invalid_top_level_ci_settings(
    field: str, value: int | str, error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(5)
    assert main([*COMPARE, "--report-json", "good.json", "--no-history"]) == 0
    capsys.readouterr()
    data = json.loads(Path("good.json").read_bytes())
    _write("invalid.json", data | {field: value})

    for paths in (("good.json", "invalid.json"), ("invalid.json", "good.json")):
        assert main(["audit", *paths, "--json"]) == 2
        assert capsys.readouterr().err.strip() == f"error: invalid.json: {field} {error}"


def test_audit_keeps_latency_below_decimal_range_distinct_from_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    payload["candidate"]["results"][0]["latency_ms"] = "LATENCY"
    source = json.dumps(payload)
    for path, token in (
        ("zero.json", "0"),
        ("tiny.json", "1e-9999999999999999999"),
        ("copy.json", "10.0E-10000000000000000000"),
        ("zero-copy.json", "-0e-9999999999999999999"),
    ):
        Path(path).write_text(source.replace('"LATENCY"', token), encoding="utf-8")

    for paths in (("zero.json", "tiny.json"), ("tiny.json", "zero.json")):
        assert main(["audit", *paths, "copy.json", "zero-copy.json", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
        assert result["comparison_paths"] == list(paths)


@pytest.mark.parametrize(
    ("install_order", "early", "finish_order"),
    [
        ("BXCA", None, "XCBA"),
        ("BXCA", None, "XABC"),
        ("BCA", "C", "CBA"),
        ("BCA", "C", "ABC"),
        ("BCA", "A", "ABC"),
    ],
    ids=[
        "failed-predecessor-before-publication",
        "failed-predecessor-after-rollback",
        "early-success-before-rollback",
        "early-success-after-rollback",
        "early-failure-older-publication-first",
    ],
)
def test_latest_successful_install_survives_rollback(
    install_order: str,
    early: str | None,
    finish_order: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _suite(1)
    report = Path("report.json")
    compare = "X" in install_order
    secondary = Path("report.md" if compare else "report.xml")
    _write(report, {"candidate": {"config_name": "old"}} if compare else {"config_name": "old"})
    secondary.write_bytes(b"old secondary")
    if compare:
        common = [*COMPARE, "--report-json", str(report), "--no-history"]
        name_flag, secondary_flag = "--candidate-name", "--report-md"
    else:
        common = [*RUN, "--out", str(report), "--no-history"]
        name_flag, secondary_flag = "--config-name", "--junit-xml"
    failed = set(install_order) & {"A", "X"}

    replace = os.replace
    paused = {point: Event() for point in [*install_order, "staged"]}
    release = {point: Event() for point in paused}
    codes = {}
    snapshots = {}

    def pause(point: str) -> None:
        paused[point].set()
        assert release[point].wait(10)

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if name in failed and Path(dst) == secondary:
            pause(name)
            raise PermissionError(f"{name} secondary install failed")
        if Path(dst) == report and name == early and not paused["staged"].is_set():
            pause("staged")
        replace(src, dst)
        if Path(dst) == report and name in {"B", "C"}:
            snapshots[name] = (report.stat(), report.read_bytes())
            pause(name)

    def write(name: str) -> None:
        args = [*common, name_flag, name]
        if name in failed:
            args += [secondary_flag, str(secondary)]
        codes[name] = main(args)

    def owner() -> str:
        data = json.loads(report.read_bytes())
        return (data["candidate"] if compare else data)["config_name"]

    threads = {
        name: Thread(name=name, target=write, args=(name,), daemon=True) for name in install_order
    }
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    try:
        if early is not None:
            threads[early].start()
            assert paused["staged"].wait(10)
            assert owner() == "old"
        for name in install_order:
            if name == early:
                release["staged"].set()
            else:
                threads[name].start()
            assert paused[name].wait(10)
            assert owner() == name
        for name in finish_order:
            release[name].set()
            threads[name].join(10)
            assert not threads[name].is_alive()
    finally:
        for event in release.values():
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join(10)

    assert codes == {name: 2 if name in failed else 0 for name in install_order}
    assert owner() == "C"
    info, contents = snapshots["C"]
    assert os.path.samestat(report.stat(), info)
    assert report.read_bytes() == contents
    assert secondary.read_bytes() == b"old secondary"
    stderr = capsys.readouterr().err
    assert all(f"{name} secondary install failed" in stderr for name in failed)
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, secondary}
