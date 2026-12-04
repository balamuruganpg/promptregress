"""Regressions from the round-17 review."""

import json
import os
from itertools import permutations
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress.cli import main
from test_fix_round10 import COMPARE, RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def comparison() -> dict:
    return {
        "baseline": _run("baseline", [0, 1, 0, 1, 0]),
        "candidate": _run("candidate", [0, 1, 0, 1, 0]),
    }


@pytest.mark.parametrize("section", ["score", "pairwise"])
def test_audit_rejects_negative_alpha_rounded_to_zero(
    section: str, comparison: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    comparison.update(alpha=0.05, pairwise={"alpha": 0.05})
    _write("good.json", comparison)
    fields, label = (
        (comparison, "alpha") if section == "score" else (comparison["pairwise"], "pairwise.alpha")
    )
    fields["alpha"] = "NUMBER"
    source = json.dumps(comparison)
    for token in ("-1e-324", "-5e-324", "-0.0", "0"):
        Path("changed.json").write_text(source.replace('"NUMBER"', token), encoding="utf-8")
        for paths in (("good.json", "changed.json"), ("changed.json", "good.json")):
            code = main(["audit", *paths, "--json"])
            capture = capsys.readouterr()
            if token in {"-0.0", "0"}:
                assert code == 0
                result = json.loads(capture.out)
                assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
            else:
                assert code == 2
                assert capture.err == f"error: changed.json: {label} must be in [0, 1)\n"


@pytest.mark.parametrize("field", ["total_latency_ms", "mean_latency_ms", "p95_latency_ms"])
def test_audit_deduplicates_overflowing_aggregate_latencies_by_exact_value(
    field: str, comparison: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    comparison["candidate"][field] = "NUMBER"
    source = json.dumps(comparison)
    for name, token in (("a", "1e309"), ("b", "2e309"), ("copy", "1" + "0" * 309)):
        Path(name).write_text(source.replace('"NUMBER"', token), encoding="utf-8")

    for paths in permutations(("a", "b", "copy")):
        assert main(["audit", *paths, "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        first_a = next(path for path in paths if path != "b")
        assert result["comparison_paths"] == [path for path in paths if path in {"b", first_a}]
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)


@pytest.mark.parametrize("section", ["score", "pairwise", "slice"])
@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"ci_low": "bad"}, "ci_low must be a number"),
        ({"ci_high": True}, "ci_high must be a number"),
        ({"ci_low": 0.75, "ci_high": 0.25}, "ci_low must be <= ci_high"),
    ],
)
def test_audit_validates_interval_endpoints_before_deduplication(
    section: str, update: dict, error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(5)
    suite = json.loads(Path("suite.json").read_bytes())
    for case in suite["cases"]:
        case["tags"] = ["all"]
    _write("suite.json", suite)
    assert (
        main(
            [
                *COMPARE,
                "--pairwise-judge",
                "--judge-provider",
                "mock",
                "--judge-rubric",
                "quality",
                "--report-json",
                "good.json",
                "--no-history",
            ]
        )
        == 0
    )
    capsys.readouterr()
    data = json.loads(Path("good.json").read_bytes())
    fields, prefix = {
        "score": (data, ""),
        "pairwise": (data["pairwise"], "pairwise."),
        "slice": (data["slices"][0], "slices[0]."),
    }[section]
    fields.update(update)
    _write("changed.json", data)

    for paths in (("good.json", "changed.json"), ("changed.json", "good.json")):
        assert main(["audit", *paths, "--json"]) == 2
        assert capsys.readouterr().err == f"error: changed.json: {prefix}{error}\n"


@pytest.mark.parametrize("stage_a_after_b", [False, True])
@pytest.mark.parametrize("finish_order", ["".join(order) for order in permutations("ABC")])
def test_overlapping_staging_preserves_latest_successful_install(
    stage_a_after_b: bool, finish_order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _suite(1)
    report, xml = Path("report.json"), Path("report.xml")
    _write(report, {"config_name": "original"})
    common = [*RUN, "--out", str(report), "--no-history"]
    replace = os.replace
    staged, install_now, installed, finish_now = (
        {name: Event() for name in "BCA"} for _ in range(4)
    )
    codes = {}
    snapshots = {}

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if Path(dst) == xml:
            raise PermissionError("A XML install failed")
        if Path(dst) == report and Path(src).name == "pending":
            staged[name].set()
            assert install_now[name].wait(10)
            replace(src, dst)
            snapshots[name] = (report.stat(), report.read_bytes())
            installed[name].set()
            assert finish_now[name].wait(10)
        else:
            replace(src, dst)

    def run(name: str) -> None:
        secondary = ["--junit-xml", str(xml)] if name == "A" else []
        codes[name] = main([*common, "--config-name", name, *secondary])

    threads = {name: Thread(name=name, target=run, args=(name,), daemon=True) for name in "BCA"}
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)

    def stage(name: str) -> None:
        threads[name].start()
        assert staged[name].wait(10)

    try:
        stage("C")
        if not stage_a_after_b:
            stage("A")
        stage("B")
        install_now["B"].set()
        assert installed["B"].wait(10)
        if stage_a_after_b:
            stage("A")
        install_now["C"].set()
        assert installed["C"].wait(10)
        install_now["A"].set()
        assert installed["A"].wait(10)
        for name in finish_order:
            finish_now[name].set()
            threads[name].join(10)
            assert not threads[name].is_alive()
    finally:
        for event in (*install_now.values(), *finish_now.values()):
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join(10)

    assert codes == {"B": 0, "C": 0, "A": 2}
    latest, contents = snapshots["C"]
    assert report.read_bytes() == contents
    assert os.path.samestat(report.stat(), latest)
    assert set(Path.cwd().iterdir()) == {report.absolute(), Path("suite.json").absolute()}


def test_failed_rollback_preserves_successful_file_moved_aside(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, xml = Path("report.json"), Path("report.xml")
    _write(report, {"config_name": "original"})
    common = [*RUN, "--out", str(report), "--no-history"]
    replace = os.replace
    before_move, move, after_move, relink, a_installed, fail_a = (Event() for _ in range(6))
    codes = {}

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if name == "X" and Path(src) == report:
            before_move.set()
            assert move.wait(10)
            replace(src, dst)
            after_move.set()
            assert relink.wait(10)
            return
        if Path(dst) == xml:
            if name == "A":
                a_installed.set()
                assert fail_a.wait(10)
            raise PermissionError(f"{name} XML install failed")
        replace(src, dst)

    def run(name: str) -> None:
        secondary = ["--junit-xml", str(xml)] if name != "C" else []
        codes[name] = main([*common, "--config-name", name, *secondary])

    x, a = (Thread(name=name, target=run, args=(name,), daemon=True) for name in "XA")
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    try:
        x.start()
        assert before_move.wait(10)
        run("C")
        latest, contents = report.stat(), report.read_bytes()
        move.set()
        assert after_move.wait(10)
        assert not report.exists()
        a.start()
        assert a_installed.wait(10)
        relink.set()
        x.join(10)
        assert not x.is_alive()
        fail_a.set()
        a.join(10)
        assert not a.is_alive()
    finally:
        for event in (move, relink, fail_a):
            event.set()
        for thread in (x, a):
            if thread.ident is not None:
                thread.join(10)

    assert codes == {"X": 2, "C": 0, "A": 2}
    assert capsys.readouterr().err == "error: X XML install failed\nerror: A XML install failed\n"
    assert report.read_bytes() == contents
    assert os.path.samestat(report.stat(), latest)
    assert set(Path.cwd().iterdir()) == {report.absolute(), Path("suite.json").absolute()}
