"""Regressions from the round-22 review."""

import json
import os
import stat
from itertools import permutations
from pathlib import Path
from threading import Event, current_thread
from time import sleep

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from test_fix_round10 import COMPARE, MATRIX, _suite, _write
from test_fix_round19 import _join, _writers
from test_fix_round20 import _check_audit, _write_run


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("first", "second", "duplicate"),
    [
        ("2.2250738585072013e-308", "2.2250738585072014e-308", False),
        ("2.2250738585072011e-308", "2.2250738585072013e-308", False),
        ("2.2250738585072013e-308", "2.22507385850720130e-308", True),
    ],
    ids=["same-smallest-normal", "subnormal-to-normal", "equivalent-spelling"],
)
def test_audit_distinguishes_ci_bounds_rounding_to_smallest_normal(
    first: str, second: str, duplicate: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    _check_audit({"ci_high": "TOKEN"}, first, second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
@pytest.mark.parametrize(
    ("first", "second", "duplicate"),
    [
        ("3e-324", "5e-324", False),
        ("0.99999999999999977", "0.99999999999999978", False),
        ("0.99999999999999978", "0.99999999999999988", False),
        ("3e-324", "30e-325", True),
    ],
    ids=["smallest-subnormal", "second-float-below-one", "adjacent-floats", "equivalent-spelling"],
)
def test_audit_distinguishes_alphas_rounding_to_adjacent_boundary_buckets(
    field: str, first: str, second: str, duplicate: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    fields = {"alpha": "TOKEN"} if field == "alpha" else {"pairwise": {"alpha": "TOKEN"}}
    _check_audit(fields, first, second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("overlap", [False, True], ids=["control", "before-backup-stat"])
@pytest.mark.parametrize("writer", ["matrix", "run"])
def test_staging_preserves_mode_when_symlink_is_replaced_before_backup_stat(
    writer: str, overlap: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    _write(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": "YES"} for name in ("one", "two")],
    )
    report, markdown, old = Path("out.json"), Path("out.md"), Path("old.json")
    report.symlink_to(old)
    old.write_bytes(b"old report")
    replace, backup = os.replace, junit_xml._backup_output
    staged, install, installed = (Event() for _ in range(3))
    codes = {}

    def write(name: str) -> None:
        codes[name] = _write_run(name, report)

    def replace_during_staging(src: str | Path, dst: str | Path) -> None:
        if current_thread().name == "B" and Path(dst) == report:
            staged.set()
            assert install.wait(10)
            Path(src).chmod(0o640)
            replace(src, dst)
            installed.set()
        else:
            replace(src, dst)

    def stage(path: Path, *args, **kwargs) -> Path:
        if current_thread().name != "B" and path == report:
            install.set()
            assert installed.wait(10)
        return backup(path, *args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", replace_during_staging)
    monkeypatch.setattr(junit_xml, "_backup_output", stage)
    with _writers("B", write, install) as threads:
        threads["B"].start()
        assert staged.wait(10)
        if not overlap:
            install.set()
            _join(threads["B"])
        if writer == "matrix":
            codes["A"] = main(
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
        else:
            write("A")

    assert codes == {"A": 0, "B": 0}, capsys.readouterr().err
    payload = json.loads(report.read_bytes())
    if writer == "matrix":
        assert [row["name"] for row in payload["rows"]] == ["one", "two"]
        assert markdown.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")
    else:
        assert payload["config_name"] == "A"
    assert old.read_bytes() == b"old report"
    assert stat.S_IMODE(report.stat().st_mode) == 0o640


@pytest.mark.parametrize("writer", ["run", "compare"])
@pytest.mark.parametrize("order", list(permutations(("A", "Xm", "Zm"))), ids="-".join)
def test_detached_success_replaces_older_retained_rollback_snapshot(
    writer: str,
    order: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _suite(1)
    report = Path("out.json")
    replace = os.replace
    arrived, resume = ({key: Event() for key in ("X", "Xm", "Y", "Z", "Zm", "A")} for _ in range(2))
    codes, stamps, saved = {}, {}, {}

    def write(name: str) -> None:
        if writer == "run":
            codes[name] = _write_run(name, report, xml=name != "C")
        else:
            xml = ["--junit-xml", f"{name}.xml"] if name != "C" else []
            codes[name] = main(
                [
                    *COMPARE,
                    "--no-history",
                    "--candidate-name",
                    name,
                    "--report-json",
                    str(report),
                    *xml,
                ]
            )

    def snapshot(path: Path) -> tuple[int, bytes]:
        return path.stat().st_ino, path.read_bytes()

    def pause(key: str) -> None:
        arrived[key].set()
        assert resume[key].wait(10), key

    def install(src: str | Path, dst: str | Path) -> None:
        name, src, dst = current_thread().name, Path(src), Path(dst)
        if name in "XYZA" and dst == Path(f"{name}.xml"):
            if name in "YA":
                pause(name)
            if name != "A":
                raise PermissionError(f"{name} XML install failed")
        if src == report and name in ("X", "Z"):
            pause(name)
            replace(src, dst)
            assert snapshot(dst) == saved[{"X": "Y", "Z": "A"}[name]]
            pause(name + "m")
        elif dst == report and src.name == "pending":
            sleep(0.004)
            replace(src, dst)
            identifier = "C" if name == "MainThread" else name
            stamps[identifier] = src.parent.stat().st_mtime_ns
            saved[identifier] = snapshot(report)
        else:
            replace(src, dst)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    with _writers("XYZA", write, *resume.values()) as threads:
        write("C")
        for rollback, detached in (("X", "Y"), ("Z", "A")):
            for name in (rollback, detached):
                threads[name].start()
                assert arrived[name].wait(10), name
            resume[rollback].set()
            assert arrived[rollback + "m"].wait(10)
            assert not report.exists()
            if detached == "Y":
                resume[detached].set()
                _join(threads[detached])
                assert not report.exists()
                (retained,) = Path(".").glob(".out.json.rollback.*/detached-failure/original")
                assert snapshot(retained) == saved["C"]
        for key in order:
            resume[key].set()
            _join(threads[key[0]])

    assert [stamps[name] for name in "CXYZA"] == sorted(set(stamps.values()))
    assert codes == {"C": 0, "X": 2, "Y": 2, "Z": 2, "A": 0}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in "XYZ"
    ]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, Path("A.xml")}
    assert snapshot(report) == saved["A"]
