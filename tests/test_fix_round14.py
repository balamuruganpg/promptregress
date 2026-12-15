"""Regressions from the round-14 review."""

import json
import os
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main
from promptregress.risk import load_comparison
from test_fix_round10 import COMPARE, RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("integer", "fraction"),
    [(2**52 - 1, "4503599627370494.75"), (1, "0.99999999999999999")],
)
def test_audit_distinguishes_exact_latencies_rounding_to_the_same_integer(
    integer: int, fraction: str, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    payload["baseline"]["results"][0]["latency_ms"] = integer
    _write("int.json", payload)
    source = Path("int.json").read_text(encoding="utf-8")
    Path("frac.json").write_text(
        source.replace(f'"latency_ms": {integer}', f'"latency_ms": {fraction}', 1),
        encoding="utf-8",
    )
    Path("copy.json").write_text(
        source.replace(f'"latency_ms": {integer}', f'"latency_ms": {fraction}0', 1),
        encoding="utf-8",
    )

    expected = {"int.json": integer, "frac.json": Decimal(fraction)}
    for paths in (("int.json", "frac.json"), ("frac.json", "int.json")):
        assert [load_comparison(p).baseline.results[0].latency_ms for p in paths] == [
            expected[p] for p in paths
        ]
        assert main(["audit", *paths, "copy.json", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
        assert result["comparison_paths"] == list(paths)


@pytest.mark.parametrize("two_outputs", [False, True], ids=["json", "json-and-xml"])
def test_commit_survives_rollback_before_publication(
    two_outputs: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, xml_a, xml_b = map(Path, ("run.json", "a.xml", "b.xml"))
    _write(report, {"config_name": "old"})
    xml_a.write_text("old XML", encoding="utf-8")
    replace = os.replace
    staged, installed, rolled_back = Event(), Event(), Event()
    codes = {}
    committed = {}
    outputs_b = (report, xml_b) if two_outputs else (report,)
    common = [*RUN, "--out", str(report), "--no-history"]
    a_args = [*common, "--config-name", "A", "--junit-xml", str(xml_a)]
    b_args = [*common, "--config-name", "B"]
    if two_outputs:
        b_args.extend(["--junit-xml", str(xml_b)])

    def install(src: str | Path, dst: str | Path) -> None:
        if current_thread() is a:
            if Path(dst) == report:
                staged.set()
                assert installed.wait(10)
            if Path(dst) == xml_a:
                raise PermissionError("A XML install failed")
        replace(src, dst)
        if current_thread() is b and Path(dst) == outputs_b[-1]:
            committed.update((p, (p.stat(), p.read_bytes())) for p in outputs_b)
            installed.set()
            assert rolled_back.wait(10)

    a = Thread(target=lambda: codes.update(A=main(a_args)), daemon=True)
    b = Thread(target=lambda: codes.update(B=main(b_args)), daemon=True)
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    a.start()
    try:
        assert staged.wait(10)
        b.start()
        a.join(12)
        assert not a.is_alive()
    finally:
        installed.set()
        rolled_back.set()
        if b.ident is not None:
            b.join(12)
        a.join(12)

    assert not a.is_alive() and not b.is_alive()
    assert codes == {"A": 2, "B": 0}
    assert json.loads(report.read_bytes())["config_name"] == "B"
    for path, (info, contents) in committed.items():
        assert os.path.samestat(path.stat(), info)
        assert path.read_bytes() == contents
    assert xml_a.read_text(encoding="utf-8") == "old XML"
    assert "A XML install failed" in capsys.readouterr().err
    assert set(Path(".").iterdir()) == {Path("suite.json"), xml_a, *outputs_b}


def test_cache_repairs_entry_without_touching_indirect_hard_link(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _suite(1)
    suite = Path("suite.json")
    original = suite.read_bytes()
    cache = ResponseCache("cache")
    entry = cache.directory / f"{cache.key('echo', 'echo', 'YES')}.json"
    entry.symlink_to(suite.absolute())
    hard = Path("hard.json")
    os.link(entry, hard, follow_symlinks=False)
    chain = Path("chain.json")
    chain.symlink_to(hard)
    assert os.path.samestat(entry.lstat(), hard.lstat())

    for path in (chain, hard, chain):
        assert main([COMPARE[0], str(path), *COMPARE[2:], "--no-history", "--cache", "cache"]) == 0
        assert not entry.is_symlink()
        assert chain.samefile(suite) and chain.read_bytes() == original
        assert hard.samefile(suite) and hard.is_symlink()
    assert capsys.readouterr().err == ""
    assert cache.get("echo", "echo", "YES") == "YES"


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("n_boot", 0, "must be an integer >= 1"), ("seed", "13", "must be an integer")],
)
def test_audit_rejects_invalid_pairwise_bootstrap_parameters(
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


def test_delayed_publication_does_not_replace_a_newer_rollback_predecessor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, xml = Path("run.json"), Path("run.xml")
    _write(report, {"config_name": "old"})
    xml.write_text("old XML", encoding="utf-8")
    replace = os.replace
    a_staged, b_installed, c_returned, a_installed, b_returned = (Event() for _ in range(5))
    common = [*RUN, "--out", str(report), "--junit-xml", str(xml), "--no-history"]
    codes = {}

    def install(src: str | Path, dst: str | Path) -> None:
        if current_thread() is a:
            if Path(dst) == report:
                a_staged.set()
                assert c_returned.wait(10)
                replace(src, dst)
                a_installed.set()
                return
            if Path(dst) == xml:
                assert b_returned.wait(10)
                raise PermissionError("A XML install failed")
        replace(src, dst)
        if current_thread() is b and Path(dst) == xml:
            b_installed.set()
            assert a_installed.wait(10)

    def run_b() -> None:
        try:
            codes["B"] = main([*common, "--config-name", "B"])
        finally:
            b_returned.set()

    a = Thread(target=lambda: codes.update(A=main([*common, "--config-name", "A"])), daemon=True)
    b = Thread(target=run_b, daemon=True)
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    a.start()
    try:
        assert a_staged.wait(10)
        b.start()
        assert b_installed.wait(10)
        stat_b = report.stat()
        codes["C"] = main([*common, "--config-name", "C"])
        assert json.loads(report.read_bytes())["config_name"] == "C"
        committed = [(p.stat(), p.read_bytes()) for p in (report, xml)]
    finally:
        c_returned.set()
        if b.ident is not None:
            b.join(12)
        a.join(12)

    assert not a.is_alive() and not b.is_alive()
    assert codes == {"A": 2, "B": 0, "C": 0}
    assert not os.path.samestat(report.stat(), stat_b)
    for path, (info, contents) in zip((report, xml), committed, strict=True):
        assert os.path.samestat(path.stat(), info)
        assert path.read_bytes() == contents
    assert "A XML install failed" in capsys.readouterr().err
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, xml}
