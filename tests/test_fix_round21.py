"""Regressions from the round-21 review."""

import json
import os
import stat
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


@pytest.mark.parametrize("section", ["score", "pairwise", "slice"])
@pytest.mark.parametrize("sign", ["", "-"], ids=["positive", "negative"])
@pytest.mark.parametrize(
    ("first", "second", "duplicate"),
    [
        ("3e-324", "5e-324", False),
        ("3e-324", "30e-325", True),
        ("5e-324", "10e-324", False),
    ],
    ids=["same-subnormal", "equivalent-spelling", "different-subnormal"],
)
def test_audit_distinguishes_exact_subnormal_ci_bounds(
    section: str,
    sign: str,
    first: str,
    second: str,
    duplicate: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fields = {
        "score": {"ci_high": "TOKEN"},
        "pairwise": {"pairwise": {"ci_low": "TOKEN"}},
        "slice": {"slices": [{"tag": "peak", "ci_high": "TOKEN"}]},
    }[section]
    _check_audit(fields, sign + first, sign + second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
@pytest.mark.parametrize(
    ("first", "second", "duplicate"),
    [
        ("0.99999999999999988", "0.99999999999999990", False),
        ("0.99999999999999988", "0.99999999999999999", False),
        ("0", "1e-325", False),
        ("0", "5e-324", False),
        ("0.99999999999999990", "0.9999999999999999", True),
        ("0", "-0e-325", True),
    ],
    ids=[
        "same-float-below-one",
        "rounds-to-one",
        "rounds-to-zero",
        "nonzero-float",
        "equivalent-near-one",
        "equivalent-zero",
    ],
)
def test_audit_distinguishes_exact_alphas_at_binary64_boundaries(
    field: str, first: str, second: str, duplicate: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    fields = {"alpha": "TOKEN"} if field == "alpha" else {"pairwise": {"alpha": "TOKEN"}}
    _check_audit(fields, first, second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("overlap", [False, True], ids=["control", "stat-readlink-race"])
def test_matrix_staging_preserves_mode_after_symlink_replacement(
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
        codes["A"] = main(
            [*MATRIX, "--n-boot", "20", "--report-json", str(report), "--report-md", str(markdown)]
        )

    assert codes == {"A": 0, "B": 0}, capsys.readouterr().err
    assert [row["name"] for row in json.loads(report.read_bytes())["rows"]] == ["one", "two"]
    assert markdown.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")
    assert old.read_bytes() == b"old report"
    assert stat.S_IMODE(report.stat().st_mode) == 0o640


@pytest.mark.parametrize("writer", ["run", "compare"])
@pytest.mark.parametrize("order", [("Zm", "Xm"), ("Xm", "Zm")], ids=["newer-first", "older-first"])
def test_publication_rebases_retained_detached_snapshot(
    writer: str,
    order: tuple[str, str],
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
            resume[detached].set()
            _join(threads[detached])
            assert not report.exists()
            if rollback == "X":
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
    assert not list(Path(".").glob(".out.json.rollback.*"))
    assert snapshot(report) == saved["A"]
