"""Regressions from the round-12 review."""

import json
import math
import os
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from promptregress import audit
from promptregress.cache import ResponseCache
from promptregress.cli import main
from promptregress.risk import load_comparison
from test_fix_round10 import RUN, _run, _suite, _write


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def test_init_rollback_preserves_writer_that_commits_after_staging(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path("scaffold")
    root.mkdir()
    suite, config = root / "suite.json", root / "promptregress.yaml"
    suite.write_bytes(b"old suite\n")
    config.write_bytes(b"old config\n")
    staged, proceed = Event(), Event()
    replace = os.replace
    statuses = {}
    args = ["init", str(root)]
    failing = Thread(target=lambda: statuses.update(failure=main(args)), daemon=True)

    def install(src: str | Path, dst: str | Path) -> None:
        if current_thread() is failing:
            if Path(dst) == suite:
                staged.set()
                assert proceed.wait(10)
            if Path(dst) == config:
                raise PermissionError("second install failed")
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", install)
    failing.start()
    try:
        assert staged.wait(10)
        statuses["success"] = main(args)
        installed = (suite.read_bytes(), config.read_bytes())
        installed_inodes = (suite.stat(), config.stat())
    finally:
        proceed.set()
        failing.join(10)

    assert not failing.is_alive()
    assert statuses == {"success": 0, "failure": 2}
    assert installed[0] != b"old suite\n"
    assert installed[1] != b"old config\n"
    assert (suite.read_bytes(), config.read_bytes()) == installed
    assert os.path.samestat(suite.stat(), installed_inodes[0])
    assert os.path.samestat(config.stat(), installed_inodes[1])
    assert "second install failed" in capsys.readouterr().err
    assert set(root.iterdir()) == {suite, config}


@pytest.mark.parametrize("reverse", [False, True])
def test_audit_keeps_fractional_latency_distinct_from_rounded_integer(
    reverse: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    integer = 9007199254740994
    baseline = _run("baseline", [1, 1, 1, 0, 0])
    baseline["results"][0]["latency_ms"] = integer
    serialized = json.dumps({"baseline": baseline, "candidate": _run("candidate", [0, 0, 1, 1, 1])})
    Path("integer.json").write_text(serialized, encoding="utf-8")
    for name, fraction in (
        ("fraction", "9007199254740993.5"),
        ("equivalent", "90071992547409935e-1"),
    ):
        Path(f"{name}.json").write_text(
            serialized.replace(str(integer), fraction), encoding="utf-8"
        )
    paths = ["integer.json", "fraction.json"]
    if reverse:
        paths.reverse()
    expected = {"integer.json": integer, "fraction.json": Decimal("9007199254740993.5")}
    assert [load_comparison(path).baseline.results[0].latency_ms for path in paths] == [
        expected[path] for path in paths
    ]
    digests = []

    def record_digest(data: bytes):
        hashed = sha256(data)
        digests.append(hashed.digest())
        return hashed

    monkeypatch.setattr(audit, "sha256", record_digest)
    status = main(["audit", *paths, "equivalent.json", "--json"])
    by_path = dict(zip([*paths, "equivalent.json"], digests, strict=True))
    assert by_path["integer.json"] != by_path["fraction.json"]
    assert by_path["fraction.json"] == by_path["equivalent.json"]
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert report["comparison_paths"] == paths
    assert (report["n_comparisons"], report["n_configs"]) == (2, 4)


def test_flaky_table_preserves_distinct_standard_deviations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    baselines = Path(".promptregress/baselines")
    baselines.mkdir(parents=True)
    sd = [math.nextafter(0.1000005, 0), math.nextafter(0.1000005, 1), 0.3, 0.3000001]
    _write(baselines / "a.json", _run("a", [0] * 4, passed=False))
    _write(baselines / "b.json", _run("b", [2 * value for value in sd], passed=False))

    assert main(["flaky", "tiny", "--out", "flaky.json"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    rendered = {row[0]: row[5] for row in rows if row and row[0] in ("c0", "c1", "c2", "c3")}
    reported = {
        case["case_id"]: case["sd"] for case in json.loads(Path("flaky.json").read_bytes())["cases"]
    }
    assert len(set(rendered.values())) == len(set(reported.values())) == 4
    assert float(rendered["c0"]) < float(rendered["c1"])


def test_cache_repair_allows_independent_hard_link_to_directory_symlink() -> None:
    _suite(1)
    files = Path("files")
    files.mkdir()
    suite = Path("suite.json").rename(files / "suite.json")
    original = suite.read_bytes()
    cache = ResponseCache("cache")
    entry = cache.directory / f"{cache.key('echo', 'echo', 'YES')}.json"
    entry.symlink_to(files.absolute(), target_is_directory=True)
    alias = Path("alias")
    os.link(entry, alias, follow_symlinks=False)
    assert alias.is_symlink() and os.path.samestat(alias.lstat(), entry.lstat())

    args = [*RUN, "--out", "run.json", "--no-history", "--cache", "cache"]
    args[1] = str(alias / "suite.json")
    assert main(args) == 0
    assert not entry.is_symlink()
    assert cache.get("echo", "echo", "YES") == "YES"
    assert (alias / "suite.json").samefile(suite)
    assert (alias / "suite.json").read_bytes() == original


@pytest.mark.parametrize("token", ["1e0", "1.5", '"1"', "true"])
@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("", "wins"),
        ("", "losses"),
        ("", "ties"),
        ("", "mcnemar_b"),
        ("", "mcnemar_c"),
        ("baseline", "total_prompt_tokens"),
        ("candidate", "total_completion_tokens"),
        ("baseline", "total_tokens"),
        ("candidate", "n_cached"),
        ("slices[0]", "n"),
    ],
)
def test_audit_rejects_invalid_stored_integer_summaries_before_deduplication(
    section: str, field: str, token: str, capsys: pytest.CaptureFixture[str]
) -> None:
    good = {
        "baseline": _run("baseline", [1, 1, 1, 0, 0]),
        "candidate": _run("candidate", [0, 0, 1, 1, 1]),
    }
    if section == "slices[0]":
        good["slices"] = [{field: 1}]
    elif section:
        good[section][field] = 1
    else:
        good[field] = 1
    serialized = json.dumps(good)
    Path("good.json").write_text(serialized, encoding="utf-8")
    Path("bad.json").write_text(
        serialized.replace(f'"{field}": 1', f'"{field}": {token}'), encoding="utf-8"
    )
    _write(
        "peer.json",
        {"baseline": _run("x", [1, 0, 1, 0, 1]), "candidate": _run("y", [0, 1, 0, 1, 1])},
    )

    label = f"{section}.{field}" if section else field
    for paths in (["good.json", "bad.json"], ["bad.json", "good.json"]):
        assert main(["audit", *paths, "peer.json", "--json"]) == 2
        assert f"bad.json: {label} must be a non-negative integer" in capsys.readouterr().err
