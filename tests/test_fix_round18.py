"""Regressions from the round-18 review."""

import json
import math
import os
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from promptregress.report import write_json
from promptregress.risk import load_comparison
from test_fix_round10 import RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("field", ["alpha", "pairwise.alpha"])
def test_audit_checks_exact_numeric_string_alpha(
    field: str, capsys: pytest.CaptureFixture[str]
) -> None:
    scores = [0, 1, 0, 1, 0]
    comparison = {
        "baseline": _run("baseline", scores),
        "candidate": _run("candidate", scores),
        "alpha": 0.05,
        "pairwise": {"alpha": 0.05},
    }
    _write("good.json", comparison)
    fields = comparison if field == "alpha" else comparison["pairwise"]
    for alpha, valid in (
        ("-1e-324", False),
        ("-5e-324", False),
        (" -0.0_1e-999999999999999999999 ", False),
        ("-0.0", True),
        ("-0e-999999999999999999999", True),
        ("1e-324", True),
    ):
        fields["alpha"] = alpha
        _write("changed.json", comparison)
        for paths in (("good.json", "changed.json"), ("changed.json", "good.json")):
            code = main(["audit", *paths, "--json"])
            capture = capsys.readouterr()
            if valid:
                assert code == 0
                assert json.loads(capture.out)["n_comparisons"] == 2
            else:
                assert code == 2
                assert capture.err == f"error: changed.json: {field} must be in [0, 1)\n"


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("peak", [1e308, 1.7e308], ids=["slice", "score-and-slice"])
def test_audit_accepts_comparison_writer_infinite_intervals(
    direction: int, peak: float, capsys: pytest.CaptureFixture[str]
) -> None:
    def generate(path: str, scores: tuple[float, float]) -> None:
        data = {}
        for side, score in zip(("baseline", "candidate"), scores, strict=True):
            run = _run(side, [score, 1, 0, 1, 0])
            run["results"][0].update(passed=False, tags=["peak"])
            data[side] = run
        _write("raw.json", data)
        write_json(load_comparison("raw.json"), path)

    generate("good.json", (-1.0, 1.0))
    generate("overflow.json", (-direction * peak, direction * peak))
    loaded = load_comparison("overflow.json")
    bound = direction * math.inf
    assert (loaded.slices[0].ci_low, loaded.slices[0].ci_high) == (bound, bound)
    score_bound = loaded.ci_high if direction > 0 else loaded.ci_low
    if peak == 1.7e308:
        assert score_bound == bound
    else:
        assert math.isfinite(score_bound)
    for paths in (("good.json", "overflow.json"), ("overflow.json", "good.json")):
        assert main(["audit", *paths, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["n_comparisons"] == 2


def _join(thread: Thread) -> None:
    thread.join(10)
    assert not thread.is_alive()


@pytest.mark.parametrize("schedule", ["sequential", "overlap-x-first", "overlap-a-first"])
def test_failed_writers_keep_success_during_empty_slot_handoff(
    schedule: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, xml = Path("out.json"), Path("out.xml")
    common = [*RUN, "--out", str(report), "--no-history"]
    replace = os.replace
    moved, resume_x, a_installed, resume_a = (Event() for _ in range(4))
    codes = {}

    def run(name: str) -> None:
        extra = [] if name == "C" else ["--junit-xml", str(xml)]
        codes[name] = main([*common, "--config-name", name, *extra])

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if Path(dst) == xml:
            if name == "A":
                a_installed.set()
                assert resume_a.wait(10)
            raise PermissionError(f"{name} XML install failed")
        replace(src, dst)
        if name == "X" and Path(src) == report:
            assert json.loads(Path(dst).read_bytes())["config_name"] == "X"
            moved.set()
            assert resume_x.wait(10)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    x, a = (Thread(name=name, target=run, args=(name,), daemon=True) for name in "XA")
    try:
        run("C")
        saved = report.stat(), report.read_bytes()
        x.start()
        assert moved.wait(10) and not report.exists()
        if schedule == "sequential":
            resume_x.set()
            _join(x)
        a.start()
        assert a_installed.wait(10)
        if schedule == "overlap-x-first":
            resume_x.set()
            _join(x)
        resume_a.set()
        _join(a)
        if schedule == "overlap-a-first":
            assert os.path.samestat(report.stat(), saved[0])
            resume_x.set()
            _join(x)
    finally:
        resume_x.set()
        resume_a.set()
        for thread in (x, a):
            if thread.ident is not None:
                thread.join(10)

    assert codes == {"C": 0, "X": 2, "A": 2}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        "error: A XML install failed",
        "error: X XML install failed",
    ]
    assert os.path.samestat(report.stat(), saved[0])
    assert report.read_bytes() == saved[1]
    assert set(Path(".").iterdir()) == {Path("suite.json"), report}


@pytest.mark.parametrize("finish_order", ["XYA", "YXA", "AXY"])
@pytest.mark.parametrize("y_fails", [True, False], ids=["y-fails", "y-succeeds"])
def test_failed_rollback_handoff_keeps_latest_successful_inode(
    finish_order: str,
    y_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _suite(1)
    report, xml = Path("out.json"), Path("out.xml")
    common = [*RUN, "--out", str(report), "--no-history"]
    replace, restore = os.replace, junit_xml._restore_output
    before_x, move_x, detached, before_y, before_a = (Event() for _ in range(5))
    finish = {name: Event() for name in "XYA"}
    failed = {"X", "A"} | ({"Y"} if y_fails else set())
    codes = {}

    def run(name: str) -> None:
        extra = ["--junit-xml", str(xml)] if name in failed else []
        codes[name] = main([*common, "--config-name", name, *extra])

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if Path(dst) == xml:
            if name == "A":
                before_a.set()
                assert finish["A"].wait(10)
            raise PermissionError(f"{name} XML install failed")
        if name == "X" and Path(src) == report:
            before_x.set()
            assert move_x.wait(10)
            replace(src, dst)
            assert json.loads(Path(dst).read_bytes())["config_name"] == "Y"
            detached.set()
            assert finish["X"].wait(10)
        else:
            replace(src, dst)

    def restore_paused_for_y(*args, **kwargs) -> None:
        if current_thread().name == "Y":
            before_y.set()
            assert finish["Y"].wait(10)
        restore(*args, **kwargs)

    monkeypatch.setattr(junit_xml.os, "replace", install)
    monkeypatch.setattr(junit_xml, "_restore_output", restore_paused_for_y)
    threads = {name: Thread(name=name, target=run, args=(name,), daemon=True) for name in "XYA"}
    try:
        run("C")
        saved_c = report.stat(), report.read_bytes()
        threads["X"].start()
        assert before_x.wait(10)
        threads["Y"].start()
        if y_fails:
            assert before_y.wait(10)
        else:
            _join(threads["Y"])
        saved_y = report.stat(), report.read_bytes()
        info, contents = saved_c if y_fails else saved_y
        move_x.set()
        assert detached.wait(10) and not report.exists()
        threads["A"].start()
        assert before_a.wait(10)
        for name in finish_order:
            finish[name].set()
            _join(threads[name])
            if name == "A":
                assert os.path.samestat(report.stat(), info)
    finally:
        move_x.set()
        for event in finish.values():
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join(10)

    assert codes == {name: 2 if name in failed else 0 for name in "CXYA"}
    assert sorted(capsys.readouterr().err.splitlines()) == [
        f"error: {name} XML install failed" for name in sorted(failed)
    ]
    assert os.path.samestat(report.stat(), info)
    assert report.read_bytes() == contents
    assert set(Path(".").iterdir()) == {Path("suite.json"), report}
