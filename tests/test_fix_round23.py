"""Regressions from the round-23 review and addendum."""

import json
import os
import stat
from itertools import permutations
from pathlib import Path
from threading import Event, current_thread
from time import sleep
from xml.etree import ElementTree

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
        ("2.2250738585072018e-308", "2.2250738585072019e-308", False),
        ("2.2250738585072014e-308", "2.2250738585072019e-308", False),
        ("2.2250738585072013e-308", "2.2250738585072014e-308", False),
        ("2.2250738585072019e-308", "22.2507385850720190e-309", True),
    ],
    ids=["same-next-normal", "adjacent-normals", "same-smallest-normal", "equivalent-spelling"],
)
def test_audit_distinguishes_ci_bounds_rounding_above_smallest_normal(
    first: str, second: str, duplicate: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    _check_audit({"ci_high": "TOKEN"}, first, second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
@pytest.mark.parametrize(
    ("first", "second", "duplicate"),
    [
        ("9e-324", "1e-323", False),
        ("0.99999999999999965", "0.99999999999999967", False),
        ("5e-324", "9e-324", False),
        ("0.99999999999999967", "0.99999999999999978", False),
        ("1e-323", "10.0e-324", True),
        ("0.99999999999999967", "9.99999999999999670e-1", True),
    ],
    ids=[
        "second-subnormal",
        "third-float-below-one",
        "adjacent-subnormals",
        "adjacent-floats-below-one",
        "equivalent-subnormal",
        "equivalent-near-one",
    ],
)
def test_audit_distinguishes_alphas_in_same_binary64_bucket(
    field: str, first: str, second: str, duplicate: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    fields = {"alpha": "TOKEN"} if field == "alpha" else {"pairwise": {"alpha": "TOKEN"}}
    _check_audit(fields, first, second, duplicate=duplicate, capsys=capsys)


@pytest.mark.parametrize("overlap", [False, True], ids=["control", "after-backup"])
@pytest.mark.parametrize("writer", ["matrix", "run"])
def test_install_preserves_mode_when_symlink_is_replaced_after_backup(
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
    staged, install = Event(), Event()
    codes = {}

    def write(name: str) -> None:
        codes[name] = _write_run(name, report)

    def replace_during_staging(src: str | Path, dst: str | Path) -> None:
        if current_thread().name == "B" and Path(dst) == report:
            staged.set()
            assert install.wait(10)
            Path(src).chmod(0o640)
        replace(src, dst)

    def stage(path: Path, *args, **kwargs) -> Path:
        result = backup(path, *args, **kwargs)
        if current_thread().name != "B" and path == report:
            install.set()
            _join(threads["B"])
        return result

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

    captured = capsys.readouterr()
    assert codes == {"A": 0, "B": 0}, captured.err
    payload = json.loads(report.read_bytes())
    if writer == "matrix":
        assert [row["name"] for row in payload["rows"]] == ["one", "two"]
        printed_markdown = captured.out[captured.out.index("# PromptRegress matrix\n") :]
        assert markdown.read_text(encoding="utf-8") == printed_markdown
    else:
        assert payload["config_name"] == "A"
    assert old.read_bytes() == b"old report"
    assert stat.S_IMODE(report.stat().st_mode) == 0o640


_COMPLETION_ORDERS = [
    pytest.param(y_state, order, id=f"{y_state}-{'-'.join(order)}")
    for y_state, events in (
        ("early-cleanup", ("A", "Xm", "Zm")),
        ("late-cleanup", ("A", "Xm", "Zm", "Yd")),
        ("delayed-failure", ("A", "Xm", "Zm", "Y")),
        ("older-success", ("A", "Xm", "Zm", "Y")),
    )
    for order in permutations(events)
]


@pytest.mark.parametrize("writer", ["run", "compare", "matrix", "init"])
@pytest.mark.parametrize(
    "after_secondary", [False, True], ids=["before-secondary", "after-secondary"]
)
@pytest.mark.parametrize(("y_state", "order"), _COMPLETION_ORDERS)
def test_detached_latest_success_survives_overlapping_rollbacks(
    writer: str,
    after_secondary: bool,
    y_state: str,
    order: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # X and Z each fail and detach a newer installed JSON before trying to restore it.
    _suite(1)
    report = Path("scaffold/suite.json") if writer == "init" else Path("out.json")
    inputs = {Path("suite.json")}
    if writer == "matrix":
        for name in "CXYZA":
            path = Path(f"matrix-{name}.json")
            _write(
                path,
                [{"name": n, "provider": "echo", "template": "YES"} for n in (name, "reference")],
            )
            inputs.add(path)
    replace, restore = os.replace, junit_xml._restore_output
    arrived, resume = (
        {key: Event() for key in ("X", "Xm", "Y", "Yd", "Z", "Zm", "A")} for _ in range(2)
    )
    failures = "XZ" if y_state == "older-success" else "XYZ"
    codes, stamps, saved, secondary_saved = {}, {}, {}, {}

    def secondary(name: str) -> Path:
        if writer == "init":
            return report.with_name("promptregress.yaml")
        extension = "md" if writer == "matrix" else "xml"
        return Path(f"{name}.{extension}")

    def write(name: str) -> None:
        output = str(secondary(name))
        if writer == "run":
            codes[name] = _write_run(name, report, xml=name != "C")
        elif writer == "compare":
            extra = ["--junit-xml", output] if name != "C" else []
            codes[name] = main(
                [
                    *COMPARE,
                    "--no-history",
                    "--candidate-name",
                    name,
                    "--report-json",
                    str(report),
                    *extra,
                ]
            )
        elif writer == "matrix":
            extra = ["--report-md", output] if name != "C" else []
            codes[name] = main(
                [
                    "matrix",
                    "suite.json",
                    f"matrix-{name}.json",
                    "--n-boot",
                    "20",
                    "--report-json",
                    str(report),
                    *extra,
                ]
            )
        else:
            codes[name] = main(["init", str(report.parent)])

    def snapshot(path: Path) -> tuple[int, bytes]:
        return path.stat().st_ino, path.read_bytes()

    def pause(key: str) -> None:
        arrived[key].set()
        assert resume[key].wait(10), key

    def install(src: str | Path, dst: str | Path) -> None:
        name, source, destination = current_thread().name, Path(src), Path(dst)
        name = "C" if name == "MainThread" else name
        if destination == secondary(name):
            if name == "Y" or (name == "A" and not after_secondary):
                pause(name)
            if name in failures:
                raise PermissionError(f"{name} secondary install failed")
            replace(source, destination)
            secondary_saved[name] = snapshot(destination)
            if name == "A" and after_secondary:
                pause(name)
        elif source == report and name in ("X", "Z"):
            pause(name)
            replace(source, destination)
            assert snapshot(destination) == saved[{"X": "Y", "Z": "A"}[name]]
            pause(name + "m")
        elif destination == report and source.name == "pending":
            sleep(0.004)
            replace(source, destination)
            stamps[name] = source.parent.stat().st_mtime_ns
            saved[name] = snapshot(report)
        else:
            replace(source, destination)

    def restore_then_pause(target: Path, *args, **kwargs) -> None:
        restore(target, *args, **kwargs)
        if y_state == "late-cleanup" and target == report and current_thread().name == "Y":
            pause("Yd")

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml, "_restore_output", restore_then_pause)
    with _writers("XYZA", write, *resume.values()) as threads:
        write("C")
        for rollback, detached in (("X", "Y"), ("Z", "A")):
            for name in (rollback, detached):
                threads[name].start()
                assert arrived[name].wait(10), name
            resume[rollback].set()
            assert arrived[rollback + "m"].wait(10)
            assert not report.exists()
            if detached == "Y" and y_state in ("early-cleanup", "late-cleanup"):
                resume["Y"].set()
                if y_state == "late-cleanup":
                    assert arrived["Yd"].wait(10)
                    owner = report.with_name(f".{report.name}.rollback.{saved['Y'][0]}")
                    assert (owner / "failed").is_file()
                    assert snapshot(owner / "original") == saved["C"]
                else:
                    _join(threads["Y"])
                    (retained,) = report.parent.glob(
                        f".{report.name}.rollback.*/detached-failure/original"
                    )
                    assert snapshot(retained) == saved["C"]
                assert not report.exists()
        for key in order:
            resume[key].set()
            _join(threads[key[0]])

    assert [stamps[name] for name in "CXYZA"] == sorted(set(stamps.values()))
    assert codes == {name: 2 if name in failures else 0 for name in "CXYZA"}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} secondary install failed" for name in failures
    ]
    winners = "YA" if y_state == "older-success" else "A"
    outputs = inputs | {report} | {secondary(name) for name in winners}
    if writer == "init":
        outputs.add(report.parent)
        # These writers share a YAML destination, so the last install owns it.
        assert set(secondary_saved) == set(winners) | {"C"}
        assert snapshot(secondary("A")) == next(reversed(secondary_saved.values()))
        assert json.loads(report.read_bytes())["cases"]
    else:
        for name in winners:
            output = secondary(name)
            assert snapshot(output) == secondary_saved[name]
            if writer == "matrix":
                assert output.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")
            else:
                assert ElementTree.parse(output).getroot().tag == "testsuites"
    assert set(Path(".").rglob("*")) == outputs
    assert snapshot(report) == saved["A"]
