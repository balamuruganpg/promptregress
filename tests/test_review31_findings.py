"""Regressions from the v0.15.10 review."""

import errno
import json
import math
import os
import stat
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main

COMPARE = [
    "compare",
    "suite.json",
    "--provider",
    "echo",
    "--baseline-template",
    "YES",
    "--candidate-template",
    "NO",
]
RUN = ["run", "suite.json", "--provider", "echo", "--config-name", "echo", "--template", "YES"]
HISTORY = Path(".promptregress/history.jsonl")


def _json(path: str, payload: object) -> None:
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def _case(index: int, input_text: str = "YES") -> dict[str, object]:
    return {
        "id": f"c{index}",
        "input": input_text,
        "reference": "YES",
        "assertions": [{"kind": "contains", "value": "YES"}],
    }


def _suite(path: str = "suite.json", cases: list[dict[str, object]] | None = None) -> None:
    _json(path, {"name": "tiny", "cases": cases if cases is not None else [_case(0), _case(1)]})


def _run(name: str, scores: list[float], *, all_pass: bool = False) -> dict[str, object]:
    return {
        "suite_name": "tiny",
        "config_name": name,
        "results": [
            {"case_id": f"c{i}", "output": "x", "score": score, "passed": all_pass or score > 0.5}
            for i, score in enumerate(scores)
        ],
    }


def _comparison(
    path: str, baseline: list[float], candidate: list[float], *, all_pass: bool = False
) -> None:
    _json(
        path,
        {
            "baseline": _run("baseline", baseline, all_pass=all_pass),
            "candidate": _run("candidate", candidate, all_pass=all_pass),
        },
    )


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _suite()


def test_cache_cannot_claim_reserved_files(capsys: pytest.CaptureFixture[str]) -> None:
    baseline = Path(".promptregress/baselines/saved.json")
    _json(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": name} for name in ("YES", "NO")],
    )
    matrix = ["matrix", "suite.json", "matrix.json"]
    for command, cache, reserved in (
        (COMPARE, HISTORY, "history file"),
        ([*COMPARE, "--no-history"], HISTORY / "child", "history file"),
        (matrix, HISTORY, "history file"),
        (
            [*RUN, "--out", "run.json", "--save-baseline", "saved", "--no-history"],
            baseline,
            "--save-baseline",
        ),
    ):
        assert main([*command, "--cache", str(cache)]) == 2
        error = capsys.readouterr().err
        assert "--cache" in error and reserved in error
        assert not HISTORY.parent.exists()
        assert not Path("run.json").exists()


def test_compare_checks_directories_and_rolls_back_report_set(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = [*COMPARE, "--no-history", "--cache", "cache"]
    Path("existing-dir").mkdir()
    Path("file-parent").write_text("keep\n", encoding="utf-8")
    for reports, message in (
        (
            ["--report-json", "bundle", "--report-html", "bundle/index.html"],
            "parent directory for --report-html must be a different path from --report-json",
        ),
        (["--report-md", "cache"], "--cache must be a different path from --report-md"),
        (["--report-html", "existing-dir"], "existing-dir is a directory"),
        (["--report-html", "file-parent/index.html"], "file-parent is not a directory"),
    ):
        assert main([*command, *reports]) == 2
        assert message in capsys.readouterr().err
        assert not Path("cache").exists()
        assert not Path("bundle").exists()

    assert main([*COMPARE, "--cache", "cache", "--report-json", str(HISTORY.parent)]) == 2
    assert "parent directory for the history file" in capsys.readouterr().err
    assert not HISTORY.parent.exists()
    assert not Path("cache").exists()

    original = Path("report.json")
    original.write_bytes(b"previous comparison\n")
    original.chmod(0o640)
    replace = os.replace

    def reject_junit(src: str | Path, dst: str | Path) -> None:
        if Path(dst).name == "report.xml":
            raise PermissionError(errno.EACCES, "injected install failure", dst)
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", reject_junit)
    before = set(Path(".").iterdir())
    assert (
        main(
            [
                *COMPARE,
                "--no-history",
                "--report-json",
                str(original),
                "--report-md",
                "report.md",
                "--report-html",
                "report.html",
                "--junit-xml",
                "report.xml",
            ]
        )
        == 2
    )
    assert "injected install failure" in capsys.readouterr().err
    assert set(Path(".").iterdir()) == before
    assert original.read_bytes() == b"previous comparison\n"
    assert stat.S_IMODE(original.stat().st_mode) == 0o640


def test_init_restores_original_scaffold_on_second_rename_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path("scaffold")
    root.mkdir()
    suite = root / "suite.json"
    config = root / "promptregress.yaml"
    replace = os.replace

    def reject_config(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == config:
            raise PermissionError(errno.EACCES, "injected scaffold failure", dst)
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", reject_config)
    assert main(["init", str(root)]) == 2
    assert list(root.iterdir()) == []
    suite.write_bytes(b"old suite\n")
    config.write_bytes(b"old config\n")
    assert main(["init", str(root)]) == 2
    assert "injected scaffold failure" in capsys.readouterr().err
    assert set(root.iterdir()) == {suite, config}
    assert suite.read_bytes() == b"old suite\n"
    assert config.read_bytes() == b"old config\n"


def test_cache_repair_preserves_regular_file_mode() -> None:
    cache = ResponseCache("cache")
    key = cache.key("echo", "echo", "YES")
    entry = Path("cache") / f"{key}.json"
    entry.write_bytes(b"{}\n")
    entry.chmod(0o640)
    assert main([*RUN, "--no-history", "--cache", "cache", "--out", "run.json"]) == 0
    assert json.loads(entry.read_bytes())["response"] == "YES"
    assert stat.S_IMODE(entry.stat().st_mode) == 0o640


def test_seeded_ablation_intervals_are_invariant_to_case_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = [_case(i, "NO" if i < 2 else "YES") for i in range(7)]
    _suite("forward.json", cases)
    _suite("reverse.json", cases[::-1])
    for method in ("percentile", "bca"):
        intervals = []
        for path in ("forward.json", "reverse.json"):
            assert (
                main(
                    [
                        "ablate",
                        "--suite",
                        path,
                        "--provider",
                        "mock",
                        "--template",
                        "## keep\nKEEP\n## input\n{input}\n",
                        "--mock-rules",
                        '[["KEEP","YES"],["NO","NO"]]',
                        "--mock-default",
                        "YES",
                        "--seed",
                        "13",
                        "--n-boot",
                        "2000",
                        "--ci-method",
                        method,
                    ]
                )
                == 0
            )
            intervals.append(
                next(
                    line
                    for line in capsys.readouterr().out.splitlines()
                    if line.startswith("- keep ")
                )
            )
        assert intervals[0] == intervals[1]


def test_irt_close_model_ranks_are_independent_of_input_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, score in (("a", math.nextafter(1.0, 0.0)), ("b", 1.0), ("c", 0.0)):
        _json(f"{name}.json", _run(name, [score]))
    for iterations in ("1", "2", "800"):
        results = []
        for order in ("abc", "bac", "cba"):
            assert (
                main(
                    [
                        "irt",
                        *(f"{name}.json" for name in order),
                        "--iterations",
                        iterations,
                        "--out",
                        "irt.json",
                    ]
                )
                == 0
            )
            results.append(json.loads(Path("irt.json").read_bytes())["abilities"])
        assert results[0] == results[1] == results[2]
        ranks = {row["model"]: row["rank"] for row in results[0]}
        assert ranks["b"] <= ranks["a"] < ranks["c"]
    assert capsys.readouterr().err == ""


def test_select_keeps_representable_priority_from_subnormal_variance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gap = math.ldexp(1.375, -537)
    _comparison("v0.json", [0.0, 0.0], [0.0, 0.0], all_pass=True)
    _comparison("v1.json", [0.0, gap], [0.0, gap], all_pass=True)
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                "v0.json",
                "v1.json",
                "--budget",
                "1",
                "--out",
                "selected.json",
                "--json",
            ]
        )
        == 0
    )
    item = json.loads(capsys.readouterr().out)["selected"][0]
    assert item["case_id"] == "c1"
    assert item["candidate_variance"] == 0.0
    assert item["priority"] == float(Fraction(gap) ** 2 / 3) == math.ulp(0.0)
    assert json.loads(Path("selected.json").read_bytes())["cases"][0]["id"] == "c1"


def test_audit_counts_byte_for_byte_reports_once(capsys: pytest.CaptureFixture[str]) -> None:
    _comparison("audit.json", [1, 1, 1, 0, 0], [0, 0, 1, 1, 1])
    Path("copy.json").write_bytes(Path("audit.json").read_bytes())
    assert main(["audit", "audit.json", "copy.json", "--json"]) == 2
    assert "got 2 configs and 5 cases" in capsys.readouterr().err

    _comparison("distinct.json", [1, 1, 0, 1, 0], [0, 1, 0, 0, 1])
    assert main(["audit", "audit.json", "copy.json", "distinct.json", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_comparisons"] == 2
    assert payload["n_configs"] == 4


def test_pareto_rejects_duplicate_scores_and_malformed_history(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _comparison("good.json", [1], [0])
    assert main(["pareto", "good.json"]) == 0
    capsys.readouterr()
    text = Path("good.json").read_text(encoding="utf-8")
    Path("duplicate.json").write_text(
        text.replace('"score": 0', '"score": 0, "score": 1', 1), encoding="utf-8"
    )
    assert main(["pareto", "duplicate.json"]) == 2
    assert "duplicate.json: invalid JSON: duplicate key 'score'" in capsys.readouterr().err

    _json("malformed.json", {"command": [], "metrics": {}})
    Path("malformed.jsonl").write_text(
        '{"command":{},"metrics":{}}\n{"command":"run","metrics":{}}\n', encoding="utf-8"
    )
    for path in ("malformed.json", "malformed.jsonl"):
        assert main(["pareto", path]) == 2
        assert f"error: {path}:" in capsys.readouterr().err


def test_select_text_distinguishes_nearby_nonzero_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _comparison("scores.json", [0.5, 0.5], [0.2, 0.199999999], all_pass=True)
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                "scores.json",
                "--budget",
                "2",
                "--out",
                "selected.json",
            ]
        )
        == 0
    )
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("- c")]
    assert len(rows) == 2
    values = [dict(part.split("=", 1) for part in row.split()[2:]) for row in rows]
    for field in ("priority", "mean_drop"):
        assert 0 < float(values[0][field]) < float(values[1][field])
