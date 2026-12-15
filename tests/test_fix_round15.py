"""Regressions from the round-15 review."""

import json
import os
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress.cli import main
from promptregress.risk import load_comparison
from test_fix_round10 import COMPARE, RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("left", "right", "equivalent"),
    [
        ("0.5", "0.49999999999999999", "5.000e-1"),
        ("4503599627370494.5", "4503599627370494.49", "4503599627370494.500"),
    ],
)
def test_audit_distinguishes_latencies_rounding_to_the_same_fraction(
    left: str, right: str, equivalent: str, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    payload["baseline"]["results"][0]["latency_ms"] = "LATENCY"
    source = json.dumps(payload)
    for path, token in (("left.json", left), ("right.json", right), ("copy.json", equivalent)):
        Path(path).write_text(source.replace('"LATENCY"', token), encoding="utf-8")
        assert load_comparison(path).baseline.results[0].latency_ms == Decimal(token)

    for paths in (("left.json", "right.json"), ("right.json", "left.json")):
        assert main(["audit", *paths, "copy.json", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
        assert result["comparison_paths"] == list(paths)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("alpha", 1, "must be in [0, 1)"),
        ("ci_method", "bogus", "must be 'percentile' or 'bca'"),
    ],
)
def test_audit_rejects_invalid_pairwise_confidence_interval_parameters(
    field: str, value: int | str, error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(5)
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
    _write("invalid.json", data | {"pairwise": data["pairwise"] | {field: value}})

    for paths in (("good.json", "invalid.json"), ("invalid.json", "good.json")):
        assert main(["audit", *paths, "--json"]) == 2
        assert f"invalid.json: pairwise.{field} {error}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "release_order"),
    [("run", "CBA"), ("run", "BCA"), ("compare", "ABC")],
    ids=["displaced-newer-first", "displaced-older-first", "restored-newer"],
)
def test_rollback_preserves_newer_successful_install(
    command: str,
    release_order: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _suite(1)
    report = Path("report.json")
    secondary = Path("report.xml" if command == "run" else "report.md")
    report.write_bytes(b"old JSON")
    secondary.write_bytes(b"old secondary report")
    if command == "run":
        common = [*RUN, "--out", str(report), "--junit-xml", str(secondary), "--no-history"]
        args = {name: [*common, "--config-name", name] for name in "BCA"}
        outputs = (report, secondary)
    else:
        common = [*COMPARE, "--report-json", str(report), "--no-history"]
        args = {name: [*common, "--candidate-name", name] for name in "BCA"}
        args["A"] += ["--report-md", str(secondary)]
        outputs = (report,)

    replace = os.replace
    paused = {name: Event() for name in args}
    release = {name: Event() for name in args}
    codes = {}
    newer = {}

    def pause(name: str) -> None:
        paused[name].set()
        assert release[name].wait(10)

    def install(src: str | Path, dst: str | Path) -> None:
        name = current_thread().name
        if name == "A" and Path(dst) == secondary:
            pause(name)
            raise PermissionError("A secondary install failed")
        replace(src, dst)
        if name in ("B", "C") and Path(dst) == outputs[-1]:
            if name == "C":
                newer.update((path, (path.stat(), path.read_bytes())) for path in outputs)
            pause(name)

    def write(name: str) -> None:
        codes[name] = main(args[name])

    def config() -> str:
        data = json.loads(report.read_bytes())
        return data["config_name"] if command == "run" else data["candidate"]["config_name"]

    threads = {name: Thread(name=name, target=write, args=(name,), daemon=True) for name in args}
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    try:
        for name, thread in threads.items():
            thread.start()
            assert paused[name].wait(10)
            assert config() == name
        for name in release_order:
            release[name].set()
            threads[name].join(10)
            assert not threads[name].is_alive()
            if command == "compare":
                assert config() == "C"
    finally:
        for event in release.values():
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join(10)

    assert codes == {"A": 2, "B": 0, "C": 0}
    assert config() == "C"
    for path, (info, contents) in newer.items():
        assert os.path.samestat(path.stat(), info)
        assert path.read_bytes() == contents
    if command == "compare":
        assert secondary.read_bytes() == b"old secondary report"
    assert "A secondary install failed" in capsys.readouterr().err
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, secondary}
