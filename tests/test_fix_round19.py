"""Regressions from the round-19 review."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread, current_thread
from time import sleep

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from test_fix_round10 import MATRIX, RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def comparison() -> dict:
    scores = [0, 1, 0, 1, 0]
    return {"baseline": _run("baseline", scores), "candidate": _run("candidate", scores)}


@pytest.mark.parametrize("section", ["score", "pairwise", "slice"])
@pytest.mark.parametrize(
    ("finite", "infinity"), [("1e400", "Infinity"), ("-1e400", "-Infinity"), ("1e307", "Infinity")]
)
def test_audit_distinguishes_finite_bounds_from_infinity(
    section: str, finite: str, infinity: str, comparison: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    bounds = {"ci_low": "TOKEN", "ci_high": "TOKEN"}
    fields = {
        "score": bounds,
        "pairwise": {"pairwise": bounds},
        "slice": {"slices": [{"tag": "peak", **bounds}]},
    }[section]
    source = json.dumps(comparison | fields)
    for name, token in (("finite.json", finite), ("infinite.json", infinity)):
        Path(name).write_text(source.replace('"TOKEN"', token), encoding="utf-8")

    for paths in (("finite.json", "infinite.json"), ("infinite.json", "finite.json")):
        assert main(["audit", *paths, "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
        assert result["comparison_paths"] == list(paths)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
@pytest.mark.parametrize("quoted", [False, True], ids=["number", "string"])
@pytest.mark.parametrize(
    ("token", "valid"),
    [("0.9999999999999999", True), ("0.99999999999999999", True), ("1", False)],
)
def test_audit_validates_stored_alpha_below_one(
    field: str,
    quoted: bool,
    token: str,
    valid: bool,
    comparison: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    comparison.update(alpha=0.05, pairwise={"alpha": 0.05})
    _write("good.json", comparison)
    fields = comparison if field == "alpha" else comparison["pairwise"]
    fields["alpha"] = "TOKEN"
    value = json.dumps(token) if quoted else token
    Path("edge.json").write_text(json.dumps(comparison).replace('"TOKEN"', value), encoding="utf-8")

    for paths in (("good.json", "edge.json"), ("edge.json", "good.json")):
        code = main(["audit", *paths, "--json"])
        capture = capsys.readouterr()
        if valid:
            assert code == 0
            assert json.loads(capture.out)["n_comparisons"] == 2
        else:
            assert code == 2
            assert capture.err == f"error: edge.json: {field} must be in [0, 1)\n"


def _join(thread: Thread) -> None:
    thread.join(10)
    assert not thread.is_alive()


@contextmanager
def _writers(
    names: str, write: Callable[[str], None], *release: Event
) -> Iterator[dict[str, Thread]]:
    threads = {name: Thread(name=name, target=write, args=(name,), daemon=True) for name in names}
    try:
        yield threads
    finally:
        for event in release:
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                _join(thread)


@pytest.mark.parametrize("early_cleanup", [False, True], ids=["control", "early-cleanup"])
def test_failed_detached_writer_stays_failed_after_cleanup(
    early_cleanup: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, xml = Path("out.json"), Path("out.xml")
    replace, restore = os.replace, junit_xml._restore_output
    before_move, move, detached, before_y, before_a = (Event() for _ in range(5))
    finish = {name: Event() for name in "XYA"}
    codes = {}

    def write(name: str) -> None:
        extra = ["--junit-xml", str(xml)] if name != "C" else []
        codes[name] = main(
            [*RUN, "--out", str(report), "--no-history", "--config-name", name, *extra]
        )

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if Path(dst) == xml:
            if name == "A":
                before_a.set()
                assert finish[name].wait(10)
            raise PermissionError(f"{name} XML install failed")
        if name == "X" and Path(src) == report:
            before_move.set()
            assert move.wait(10)
            replace(src, dst)
            assert json.loads(Path(dst).read_bytes())["config_name"] == "Y"
            detached.set()
            assert finish[name].wait(10)
        else:
            replace(src, dst)

    def restore_paused_for_y(*args, **kwargs) -> None:
        if current_thread().name == "Y":
            before_y.set()
            assert finish["Y"].wait(10)
        restore(*args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml, "_restore_output", restore_paused_for_y)
    with _writers("XYA", write, move, *finish.values()) as threads:
        write("C")
        saved_c = report.stat(), report.read_bytes()
        threads["X"].start()
        assert before_move.wait(10)
        threads["Y"].start()
        assert before_y.wait(10)
        y_backup = report.with_name(f".out.json.rollback.{report.stat().st_ino}")
        move.set()
        assert detached.wait(10) and not report.exists()
        if early_cleanup:
            finish["Y"].set()
            _join(threads["Y"])
            assert not y_backup.exists() and not report.exists()
        else:
            assert y_backup.is_dir()
        threads["A"].start()
        assert before_a.wait(10)
        for name in "YXA":
            finish[name].set()
            _join(threads[name])

    assert codes == {"C": 0, "X": 2, "Y": 2, "A": 2}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in "AXY"
    ]
    assert os.path.samestat(report.stat(), saved_c[0])
    assert report.read_bytes() == saved_c[1]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report}


@pytest.mark.parametrize("overlap", [False, True], ids=["control", "stat-link-race"])
def test_matrix_snapshots_report_moved_during_staging(
    overlap: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    _write(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": name} for name in ("YES", "NO")],
    )
    report, xml, markdown = Path("out.json"), Path("x.xml"), Path("a.md")
    replace, link = os.replace, os.link
    before_move, move, moved, finish_x, before_link, try_link = (Event() for _ in range(6))
    codes = {}

    def write(name: str) -> None:
        if name == "A":
            args = [*MATRIX, "--report-json", str(report), "--report-md", str(markdown)]
        else:
            args = [*RUN, "--out", str(report), "--no-history", "--config-name", name]
            if name == "X":
                args += ["--junit-xml", str(xml)]
        codes[name] = main(args)

    def install(src: str | Path, dst: str | Path) -> None:
        if current_thread().name == "X" and Path(dst) == xml:
            raise PermissionError("X XML install failed")
        if current_thread().name == "X" and Path(src) == report:
            before_move.set()
            assert move.wait(10)
            replace(src, dst)
            moved.set()
            assert finish_x.wait(10)
        else:
            replace(src, dst)

    def link_during_move(src: str | Path, dst: str | Path, *args, **kwargs) -> None:
        if current_thread().name == "A" and Path(src) == report:
            before_link.set()
            assert try_link.wait(10)
        link(src, dst, *args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml.os, "link", link_during_move)
    with _writers("XA", write, move, try_link, finish_x) as threads:
        write("C")
        old = report.stat(), report.read_bytes()
        threads["X"].start()
        assert before_move.wait(10)
        if overlap:
            threads["A"].start()
            assert before_link.wait(10)
        move.set()
        assert moved.wait(10) and not report.exists()
        if not overlap:
            threads["A"].start()
        try_link.set()
        _join(threads["A"])
        finish_x.set()
        _join(threads["X"])

    assert codes == {"C": 0, "X": 2, "A": 0}
    assert capsys.readouterr().err == "error: X XML install failed\n"
    assert not os.path.samestat(report.stat(), old[0])
    assert report.read_bytes() != old[1]
    assert [row["name"] for row in json.loads(report.read_bytes())["rows"]] == ["YES", "NO"]
    assert markdown.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")


@pytest.mark.parametrize("late", [False, True], ids=["control", "late-publication"])
def test_overlapping_rollbacks_preserve_newer_successful_json(
    late: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report = Path("out.json")
    replace, backup = os.replace, junit_xml._backup_output
    staged, enter = ({name: Event() for name in "AYZ"} for _ in range(2))
    detached, resume = ({name: Event() for name in "XZ"} for _ in range(2))
    a_xml, finish_a, y_installed, finish_y = (Event() for _ in range(4))
    codes, snapshots, stamps = {}, {}, {}

    def write(name: str) -> None:
        extra = ["--junit-xml", f"{name}.xml"] if name != "C" else []
        codes[name] = main(
            [*RUN, "--out", str(report), "--no-history", "--config-name", name, *extra]
        )

    def stage(path: Path, *args, **kwargs) -> Path:
        result = backup(path, *args, **kwargs)
        name = current_thread().name
        if path == report and name in staged:
            staged[name].set()
            assert enter[name].wait(10)
        return result

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        src, dst = Path(src), Path(dst)
        if dst.suffix == ".xml":
            if name != "A":
                raise PermissionError(f"{name} XML install failed")
            a_xml.set()
            assert finish_a.wait(10)
        if dst == report and src.name == "pending":
            sleep(0.003)
            replace(src, dst)
            name = json.loads(report.read_bytes())["config_name"]
            stamps[name] = src.parent.stat().st_mtime_ns
            snapshots[name] = report.stat(), report.read_bytes()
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
        resume["X"].set()
        _join(threads["X"])
        if late:
            finish_a.set()
            _join(threads["A"])
        finish_y.set()
        _join(threads["Y"])
        resume["Z"].set()
        _join(threads["Z"])

    assert [stamps[name] for name in "CXAYZ"] == sorted(set(stamps.values()))
    assert codes == {"C": 0, "X": 2, "A": 0, "Y": 2, "Z": 2}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in "XYZ"
    ]
    assert os.path.samestat(report.stat(), snapshots["A"][0])
    assert report.read_bytes() == snapshots["A"][1]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, Path("A.xml")}
