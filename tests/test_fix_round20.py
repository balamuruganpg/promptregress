"""Regressions from the round-20 review."""

import json
import os
from pathlib import Path
from threading import Event, current_thread
from time import sleep

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from test_fix_round10 import MATRIX, RUN, _run, _suite, _write
from test_fix_round19 import _join, _writers


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _check_audit(
    fields: dict[str, object],
    first: str,
    second: str,
    *,
    duplicate: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scores = [0, 1, 0, 1, 0]
    template = json.dumps(
        {"baseline": _run("baseline", scores), "candidate": _run("candidate", scores)} | fields
    )
    for path, token in (("a.json", first), ("b.json", second)):
        Path(path).write_text(template.replace('"TOKEN"', token), encoding="utf-8")

    for paths in (("a.json", "b.json"), ("b.json", "a.json")):
        code = main(["audit", *paths, "--json"])
        capture = capsys.readouterr()
        if duplicate:
            assert code == 2
            assert "got 2 configs and 5 cases" in capture.err
        else:
            assert code == 0, capture.err
            result = json.loads(capture.out)
            assert (result["n_comparisons"], result["n_configs"]) == (2, 4)


@pytest.fixture(params=["score", "pairwise", "slice"])
def interval_fields(request: pytest.FixtureRequest, endpoint: str) -> dict[str, object]:
    bound = {endpoint: "TOKEN"}
    return {
        "score": bound,
        "pairwise": {"pairwise": bound},
        "slice": {"slices": [{"tag": "peak", **bound}]},
    }[request.param]


@pytest.mark.parametrize("endpoint", ["ci_low", "ci_high"])
@pytest.mark.parametrize("sign", ["", "-"], ids=["positive", "negative"])
@pytest.mark.parametrize("integer", [False, True], ids=["exponent-control", "integer"])
def test_audit_deduplicates_equivalent_overflowing_ci_bounds(
    interval_fields: dict[str, object], sign: str, integer: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    equivalent = str(10**309) if integer else "10e308"
    _check_audit(interval_fields, sign + "1e309", sign + equivalent, duplicate=True, capsys=capsys)


@pytest.mark.parametrize("endpoint", ["ci_low", "ci_high"])
@pytest.mark.parametrize("sign", ["", "-"], ids=["positive", "negative"])
@pytest.mark.parametrize("bound", ["5e-324", "1e-325"], ids=["subnormal-control", "underflow"])
def test_audit_distinguishes_underflowing_ci_bounds_from_zero(
    interval_fields: dict[str, object], sign: str, bound: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _check_audit(interval_fields, "0", sign + bound, duplicate=False, capsys=capsys)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
@pytest.mark.parametrize("quoted", [True, False], ids=["quoted-control", "bare"])
def test_audit_distinguishes_exact_alphas_that_round_to_one(
    field: str, quoted: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    fields = {"alpha": "TOKEN"} if field == "alpha" else {"pairwise": {"alpha": "TOKEN"}}
    first, second = "0.99999999999999999", "0.99999999999999998"
    if quoted:
        first, second = json.dumps(first), json.dumps(second)
    _check_audit(fields, first, second, duplicate=False, capsys=capsys)


def _write_run(name: str, report: Path, *, xml: bool = False) -> int:
    extra = ["--junit-xml", f"{name}.xml"] if xml else []
    return main([*RUN, "--out", str(report), "--no-history", "--config-name", name, *extra])


@pytest.mark.parametrize("finish_order", ["BY", "YB"], ids=["control", "early-cleanup"])
def test_retained_detached_snapshot_skips_failed_predecessor(
    finish_order: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report = Path("out.json")
    replace, restore = os.replace, junit_xml._restore_output
    paused, resume = ({point: Event() for point in ("move", "moved", "B", "Y")} for _ in range(2))
    codes = {}

    def pause(point: str) -> None:
        paused[point].set()
        assert resume[point].wait(10)

    def write(name: str) -> None:
        codes[name] = _write_run(name, report, xml=name != "C")

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if Path(dst) == Path(f"{name}.xml"):
            if name == "B":
                pause("B")
            raise PermissionError(f"{name} XML install failed")
        if name == "X" and Path(src) == report:
            pause("move")
            replace(src, dst)
            assert json.loads(Path(dst).read_bytes())["config_name"] == "Y"
            pause("moved")
        else:
            replace(src, dst)

    def restore_paused_for_y(*args, **kwargs) -> None:
        if current_thread().name == "Y":
            pause("Y")
        restore(*args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml, "_restore_output", restore_paused_for_y)
    with _writers("XBY", write, *resume.values()) as threads:
        write("C")
        saved_c = report.stat(), report.read_bytes()
        for name, point in (("X", "move"), ("B", "B"), ("Y", "Y")):
            threads[name].start()
            assert paused[point].wait(10)
        resume["move"].set()
        assert paused["moved"].wait(10) and not report.exists()
        for name in finish_order:
            resume[name].set()
            _join(threads[name])
        resume["moved"].set()
        _join(threads["X"])

    assert codes == {"C": 0, "X": 2, "B": 2, "Y": 2}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in "BXY"
    ]
    assert os.path.samestat(report.stat(), saved_c[0])
    assert report.read_bytes() == saved_c[1]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report}


@pytest.mark.parametrize("late", [False, True], ids=["control", "late-publication"])
def test_successful_report_published_while_both_rollbacks_hold_the_slot(
    late: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report = Path("out.json")
    replace, backup = os.replace, junit_xml._backup_output
    staged, enter = ({name: Event() for name in "AYZ"} for _ in range(2))
    detached, resume = ({name: Event() for name in "XZ"} for _ in range(2))
    a_xml, finish_a, y_installed, finish_y = (Event() for _ in range(4))
    codes, stamps = {}, {}
    saved_a = None

    def write(name: str) -> None:
        codes[name] = _write_run(name, report, xml=name != "C")

    def stage(path: Path, *args, **kwargs) -> Path:
        result = backup(path, *args, **kwargs)
        name = current_thread().name
        if path == report and name in staged:
            staged[name].set()
            assert enter[name].wait(10)
        return result

    def install(src: str | Path, dst: str | Path) -> None:
        nonlocal saved_a
        name = current_thread().name
        src, dst = Path(src), Path(dst)
        if dst == Path(f"{name}.xml"):
            if name != "A":
                raise PermissionError(f"{name} XML install failed")
            a_xml.set()
            assert finish_a.wait(10)
        if dst == report and src.name == "pending":
            sleep(0.003)
            replace(src, dst)
            name = json.loads(report.read_bytes())["config_name"]
            stamps[name] = src.parent.stat().st_mtime_ns
            if name == "A":
                saved_a = report.stat(), report.read_bytes()
            if name == "Y":
                y_installed.set()
                assert finish_y.wait(10)
        else:
            replace(src, dst)
        if src == report and name in detached:
            assert json.loads(dst.read_bytes())["config_name"] == name
            detached[name].set()
            assert resume[name].wait(10)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml, "_backup_output", stage)
    with _writers("XAYZ", write, *enter.values(), *resume.values(), finish_a, finish_y) as threads:
        write("C")
        threads["X"].start()
        assert detached["X"].wait(10) and not report.exists()
        for name in "AYZ":
            threads[name].start()
            assert staged[name].wait(10) and not report.exists()
        enter["A"].set()
        assert a_xml.wait(10)
        if not late:
            finish_a.set()
            _join(threads["A"])
        enter["Y"].set()
        assert y_installed.wait(10)
        enter["Z"].set()
        assert detached["Z"].wait(10) and not report.exists()
        if late:
            finish_a.set()
            _join(threads["A"])
            assert not report.exists()
        resume["X"].set()
        _join(threads["X"])
        finish_y.set()
        _join(threads["Y"])
        resume["Z"].set()
        _join(threads["Z"])

    assert [stamps[name] for name in "CXAYZ"] == sorted(set(stamps.values()))
    assert codes == {"C": 0, "X": 2, "A": 0, "Y": 2, "Z": 2}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in "XYZ"
    ]
    assert saved_a is not None
    assert os.path.samestat(report.stat(), saved_a[0])
    assert report.read_bytes() == saved_a[1]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, Path("A.xml")}


@pytest.mark.parametrize("overlap", [False, True], ids=["control", "stat-readlink-race"])
def test_matrix_staging_retries_when_symlink_becomes_regular_file(
    overlap: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    _write(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": "YES"} for name in ("one", "two")],
    )
    report, markdown, old = Path("out.json"), Path("out.md"), Path("old.json")
    report.symlink_to(old)
    old.write_bytes(b"old report")
    replace, readlink, backup = os.replace, os.readlink, junit_xml._backup_output
    staged, install, installed = (Event() for _ in range(3))
    staging_matrix = False
    codes = {}

    def write(name: str) -> None:
        if name == "B":
            codes[name] = _write_run(name, report)
        else:
            codes[name] = main(
                [
                    *MATRIX,
                    "--n-boot",
                    "20",
                    "--report-json",
                    str(report),
                    "--report-md",
                    str(markdown),
                ]
            )

    def replace_during_staging(src: str | Path, dst: str | Path) -> None:
        if current_thread().name == "B" and Path(dst) == report:
            staged.set()
            assert install.wait(10)
            replace(src, dst)
            installed.set()
        else:
            replace(src, dst)

    def stage(path: Path, *args, **kwargs) -> Path:
        nonlocal staging_matrix
        if current_thread().name != "B" and path == report:
            staging_matrix = True
            try:
                return backup(path, *args, **kwargs)
            finally:
                staging_matrix = False
        return backup(path, *args, **kwargs)

    def readlink_after_replace(path, *args, **kwargs):
        if current_thread().name != "B" and staging_matrix and Path(path) == report:
            install.set()
            assert installed.wait(10)
        return readlink(path, *args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", replace_during_staging)
    monkeypatch.setattr(junit_xml.os, "readlink", readlink_after_replace)
    monkeypatch.setattr(junit_xml, "_backup_output", stage)
    with _writers("B", write, install) as threads:
        threads["B"].start()
        assert staged.wait(10)
        if not overlap:
            install.set()
            _join(threads["B"])
        write("A")

    assert codes == {"A": 0, "B": 0}, capsys.readouterr().err
    assert [row["name"] for row in json.loads(report.read_bytes())["rows"]] == ["one", "two"]
    assert markdown.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")
    assert old.read_bytes() == b"old report"
