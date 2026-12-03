"""Regressions from the round-13 review."""

import json
import os
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress import audit
from promptregress.cache import ResponseCache
from promptregress.cli import main
from test_fix_round10 import RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("single_output", [True, False], ids=["single-output", "multi-output"])
def test_run_rollback_preserves_overwritten_commit(
    single_output: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    report, junit = Path("run.json"), Path("run.xml")
    report.write_text('{"config_name":"old"}', encoding="utf-8")
    junit.write_text("old XML", encoding="utf-8")
    staged, installed, replaced, returned = Event(), Event(), Event(), Event()
    replace = os.replace
    committed = {}
    statuses = {}
    common = [*RUN, "--out", str(report), "--no-history"]
    with_junit = [*common, "--junit-xml", str(junit)]

    def record_outputs() -> None:
        for path in (report, junit):
            committed[path] = (path.read_bytes(), path.stat())

    def install(src: str | Path, dst: str | Path) -> None:
        if current_thread() is failing:
            if Path(dst) == report:
                staged.set()
                assert installed.wait(10)
                replace(src, dst)
                replaced.set()
                return
            if Path(dst) == junit:
                assert returned.wait(10)
                raise PermissionError("XML install failed")
        replace(src, dst)
        if current_thread() is succeeding and Path(dst) == junit:
            record_outputs()
            installed.set()
            assert replaced.wait(10)

    def succeed() -> None:
        try:
            args = common if single_output else with_junit
            statuses["success"] = main([*args, "--config-name", "success"])
            if single_output:
                record_outputs()
        finally:
            returned.set()
            installed.set()

    failing = Thread(
        target=lambda: statuses.update(failure=main([*with_junit, "--config-name", "failure"])),
        daemon=True,
    )
    succeeding = Thread(target=succeed, daemon=True)
    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    failing.start()
    try:
        assert staged.wait(10)
        succeeding.start()
        succeeding.join(12)
    finally:
        installed.set()
        returned.set()
        failing.join(12)

    assert not failing.is_alive() and not succeeding.is_alive()
    assert statuses == {"success": 0, "failure": 2}
    assert json.loads(report.read_bytes())["config_name"] == "success"
    for path, (contents, info) in committed.items():
        assert path.read_bytes() == contents
        assert os.path.samestat(path.stat(), info)
    assert "XML install failed" in capsys.readouterr().err
    assert set(Path(".").iterdir()) == {Path("suite.json"), report, junit}


@pytest.mark.parametrize("offset", [1, 2])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("location", ["baseline", "candidate", "total"])
def test_audit_hashes_distinct_latencies_just_below_the_integer_cutoff(
    offset: int,
    sign: int,
    location: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    integer = 2**53 - offset
    payload = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    if location == "total":
        payload["baseline"]["total_latency_ms"] = sign * integer
    else:
        payload[location]["results"][0]["latency_ms"] = sign * integer
    source = json.dumps(payload)
    prefix = "-" if sign < 0 else ""
    paths = [Path(f"{name}.json") for name in ("integer", "fraction", "equivalent")]
    digests = {}
    for path, token in zip(
        paths,
        (str(sign * integer), f"{prefix}{integer - 1}.75", f"{prefix}{integer * 100 - 25}e-2"),
        strict=True,
    ):
        data = source.replace(str(sign * integer), token, 1)
        path.write_text(data, encoding="utf-8")
        parsed = json.loads(data, parse_float=audit._audit_float)
        digests[path] = sha256(audit._canonical_json(parsed).encode("ascii")).digest()

    integer_path, fraction_path, equivalent_path = paths
    assert digests[integer_path] != digests[fraction_path]
    assert digests[fraction_path] == digests[equivalent_path]
    for order in (
        (integer_path, fraction_path, equivalent_path),
        (equivalent_path, integer_path, fraction_path),
    ):
        names = [str(path) for path in order]
        assert main(["audit", *names, "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result["n_comparisons"], result["n_configs"]) == (2, 4)
        assert result["comparison_paths"] == names[:2]


@pytest.mark.parametrize("suite_path", ["hard-link", "through-entry", "referent"])
def test_cache_file_symlink_allows_an_independent_hard_link(
    suite_path: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _suite(1)
    suite = Path("suite.json")
    original = suite.read_bytes()
    cache = ResponseCache("cache")
    entry = cache.directory / f"{cache.key('echo', 'echo', 'YES')}.json"
    entry.symlink_to(suite.absolute())
    alias = Path("alias.json")
    if suite_path == "hard-link":
        os.link(entry, alias, follow_symlinks=False)
        assert os.path.samestat(entry.lstat(), alias.lstat())
    elif suite_path == "through-entry":
        alias.symlink_to(entry)
    else:
        alias = suite

    args = [*RUN, "--cache", "cache", "--out", "run.json", "--no-history"]
    args[1] = str(alias)
    assert main(args) == (0 if suite_path == "hard-link" else 2)
    assert alias.samefile(suite) and alias.read_bytes() == original
    if suite_path == "hard-link":
        assert not entry.is_symlink()
        assert cache.get("echo", "echo", "YES") == "YES"
    else:
        assert entry.is_symlink()
        assert "must be a different path from --suite" in capsys.readouterr().err


@pytest.mark.parametrize("token", ['"5"', "5e0", "5.0", "5.5", "true", "null", "-1"])
@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("pairwise", "wins"),
        ("pairwise", "losses"),
        ("pairwise", "ties"),
        ("pairwise", "n_boot"),
        ("judge_agreement[0]", "n_cases"),
        ("judge_agreement[0]", "n_judges"),
        ("failure_clustering.clusters[0]", "size"),
    ],
)
def test_audit_validates_optional_summary_counts_before_deduplication(
    section: str, field: str, token: str, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    if section == "pairwise":
        payload["pairwise"] = {field: 5}
    elif section == "judge_agreement[0]":
        payload["judge_agreement"] = [{field: 5}]
    else:
        payload["failure_clustering"] = {"clusters": [{field: 5}]}
    _write("good.json", payload)
    source = Path("good.json").read_text(encoding="utf-8")
    Path("bad.json").write_text(
        source.replace(f'"{field}": 5', f'"{field}": {token}'), encoding="utf-8"
    )

    for paths in (("good.json", "bad.json"), ("bad.json", "good.json")):
        assert main(["audit", *paths, "--json"]) == 2
        assert (
            f"bad.json: {section}.{field} must be a non-negative integer" in capsys.readouterr().err
        )
