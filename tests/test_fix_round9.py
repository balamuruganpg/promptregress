"""Regressions from the round-9 review."""

import errno
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from promptregress.cli import main

RUN = ["run", "suite.json", "--provider", "echo", "--config-name", "echo", "--template", "YES"]


def _write_json(path: str, value: object) -> None:
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def _suite(n: int) -> None:
    _write_json(
        "suite.json",
        {
            "name": "tiny",
            "cases": [
                {
                    "id": f"c{i}",
                    "input": "YES",
                    "reference": "YES",
                    "assertions": [{"kind": "contains", "value": "YES"}],
                }
                for i in range(n)
            ],
        },
    )


def _run(name: str, scores: list[float], *, reverse: bool = False) -> dict[str, object]:
    results = [
        {"case_id": f"c{i}", "score": score, "passed": score > 0.5}
        for i, score in enumerate(scores)
    ]
    return {
        "config_name": name,
        "suite_name": "tiny",
        "results": results[::-1] if reverse else results,
    }


def _comparison(path: str, baseline: list[float], candidate: list[float]) -> None:
    _write_json(
        path, {"baseline": _run("baseline", baseline), "candidate": _run("candidate", candidate)}
    )


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _suite(2)


@pytest.mark.parametrize("history_exists", [True, False])
def test_generated_cache_entry_cannot_replace_symlinked_history(
    history_exists: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    key = hashlib.sha256(b"echo\0echo\0YES").hexdigest()
    entry = Path("cache") / f"{key}.json"
    entry.parent.mkdir()
    history = Path(".promptregress/history.jsonl")
    history.parent.mkdir()
    history.symlink_to(Path("..") / entry)
    old = b'{"command":"run","suite":"old","metrics":{"mean_score":0}}\n'
    if history_exists:
        entry.write_bytes(old)

    assert main([*RUN, "--cache", "cache", "--out", "run.json"]) == 2
    assert "the history file" in capsys.readouterr().err
    assert not Path("run.json").exists()
    assert history.is_symlink()
    if history_exists:
        assert history.read_bytes() == old
    else:
        assert not entry.exists()


@pytest.mark.parametrize(
    ("command", "first", "last", "created"),
    [
        ([*RUN, "--out", "run.json", "--junit-xml", "run.xml"], "run.json", "run.xml", None),
        (
            [
                "matrix",
                "suite.json",
                "matrix.json",
                "--report-json",
                "matrix-output.json",
                "--report-md",
                "matrix-output.md",
            ],
            "matrix-output.json",
            "matrix-output.md",
            None,
        ),
        (
            [*RUN, "--out", "run.json", "--junit-xml", "run.xml", "--save-baseline", "saved"],
            "run.json",
            ".promptregress/baselines/saved.json",
            "run.xml",
        ),
    ],
)
def test_scoring_outputs_roll_back_as_a_set(
    command: list[str],
    first: str,
    last: str,
    created: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_json(
        "matrix.json",
        [{"name": name, "provider": "echo", "template": name} for name in ("YES", "NO")],
    )
    first_path, last_path = Path(first), Path(last)
    first_path.write_bytes(b"previous output\n")
    first_path.chmod(0o640)
    last_path.parent.mkdir(parents=True, exist_ok=True)
    last_path.symlink_to("missing")
    before = set(Path(".").rglob("*"))
    replace = os.replace

    def fail_last(src: str | Path, dst: str | Path) -> None:
        if Path(dst).absolute() == last_path.absolute():
            raise PermissionError(errno.EACCES, "injected installation failure", dst)
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", fail_last)
    assert main(command) == 2
    assert "injected installation failure" in capsys.readouterr().err
    assert first_path.read_bytes() == b"previous output\n"
    assert first_path.stat().st_mode & 0o777 == 0o640
    assert last_path.readlink() == Path("missing")
    assert set(Path(".").rglob("*")) == before
    if created:
        assert not Path(created).exists()


def test_init_rollback_preserves_a_second_successful_init(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path("scaffold")
    root.mkdir()
    suite, config = root / "suite.json", root / "promptregress.yaml"
    suite.write_bytes(b"old suite\n")
    config.write_bytes(b"old config\n")
    replace = os.replace
    newer_pair = []

    def interleave(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == config:
            child = subprocess.run(
                [sys.executable, "-B", "-m", "promptregress", "init", str(root)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert child.returncode == 0, child.stderr
            newer_pair.extend((suite.read_bytes(), config.read_bytes()))
            raise PermissionError(errno.EACCES, "injected outer failure", dst)
        replace(src, dst)

    monkeypatch.setattr("promptregress.junit_xml.os.replace", interleave)
    assert main(["init", str(root)]) == 2
    assert "injected outer failure" in capsys.readouterr().err
    assert [suite.read_bytes(), config.read_bytes()] == newer_pair
    assert set(root.iterdir()) == {suite, config}


def test_seeded_pairwise_intervals_ignore_suite_order(capsys: pytest.CaptureFixture[str]) -> None:
    cases = [
        {
            "id": f"c{i}",
            "input": "flag" if i < 2 else "ordinary",
            "assertions": [{"kind": "contains", "value": " "}],
        }
        for i in range(7)
    ]
    _write_json("forward.json", {"name": "tiny", "cases": cases})
    _write_json("reverse.json", {"name": "tiny", "cases": cases[::-1]})
    for method in ("percentile", "bca"):
        intervals = []
        for path in ("forward.json", "reverse.json"):
            assert (
                main(
                    [
                        "compare",
                        path,
                        "--provider",
                        "echo",
                        "--baseline-template",
                        "base {input}",
                        "--candidate-template",
                        "cand {input}",
                        "--pairwise-judge",
                        "--judge-provider",
                        "mock",
                        "--judge-rubric",
                        "prefer base for flagged inputs",
                        "--judge-mock-rules",
                        json.dumps(
                            [
                                ["Output A:\nbase flag\n", "first"],
                                ["Output B:\nbase flag\n", "second"],
                            ]
                        ),
                        "--judge-mock-default",
                        "tie",
                        "--seed",
                        "13",
                        "--ci-method",
                        method,
                        "--no-history",
                    ]
                )
                == 0
            )
            intervals.append(
                [
                    line
                    for line in capsys.readouterr().out.splitlines()
                    if line.startswith("pairwise_ci_")
                ]
            )
        assert intervals[0] == intervals[1]
        assert "pairwise_ci_low=0.142857" in intervals[0]


def test_irt_model_ranks_ignore_case_order_of_first_report() -> None:
    _write_json("a.json", _run("a", [1, 0]))
    _write_json("b.json", _run("b", [0, 1], reverse=True))
    _write_json("c.json", _run("c", [0, 0]))
    for response in ("score", "passed"):
        fits = []
        for order in ("abc", "bac"):
            assert (
                main(
                    [
                        "irt",
                        *(f"{model}.json" for model in order),
                        "--response",
                        response,
                        "--out",
                        "fit.json",
                    ]
                )
                == 0
            )
            fit = json.loads(Path("fit.json").read_bytes())
            fits.append((fit["abilities"], {item["case_id"]: item for item in fit["cases"]}))
        assert fits[0] == fits[1]


def test_select_combines_exact_drop_mean_with_scaled_variance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    smallest = math.ulp(0.0)
    gap = math.ldexp(1.0, -538)
    for i, (baseline, candidate) in enumerate(
        [(smallest, 0), (smallest, 0), (2 * smallest, 0), (gap, gap)]
    ):
        _comparison(f"drop{i}.json", [0, baseline], [0, candidate])
    assert (
        main(
            [
                "select",
                "--suite",
                "suite.json",
                *(f"drop{i}.json" for i in range(4)),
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
    assert item["priority"] == smallest
    assert item["mean_drop"] == smallest


@pytest.mark.parametrize("formatting", ["indentation", "bom", "newline", "sorted keys"])
def test_audit_counts_reformatted_reports_once(
    formatting: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _comparison("audit.json", [1, 1, 1, 0, 0], [0, 0, 1, 1, 1])
    original = Path("audit.json").read_text(encoding="utf-8")
    reformatted = {
        "indentation": json.dumps(json.loads(original), indent=2),
        "bom": "\ufeff" + original,
        "newline": original + "\n",
        "sorted keys": json.dumps(json.loads(original), sort_keys=True),
    }[formatting]
    Path("reformatted.json").write_text(reformatted, encoding="utf-8")
    assert main(["audit", "audit.json", "reformatted.json", "--json"]) == 2
    assert "got 2 configs and 5 cases" in capsys.readouterr().err
    _comparison("distinct.json", [1, 1, 0, 1, 0], [0, 1, 0, 0, 1])
    assert main(["audit", "audit.json", "reformatted.json", "distinct.json", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["n_comparisons"], payload["n_configs"]) == (2, 4)


def test_pareto_recognizes_history_with_unicode_separators(
    capsys: pytest.CaptureFixture[str],
) -> None:
    row = {"command": "run", "metrics": {"mean_score": 0}, "suite": "a\u2028b\u2029c\u0085d"}
    Path("history.jsonl").write_text(
        (json.dumps(row, ensure_ascii=False) + "\n") * 2, encoding="utf-8"
    )
    assert main(["pareto", "history.jsonl"]) == 2
    assert "history.jsonl: this is a history JSONL file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field", ["priority", "mean_drop", "candidate_variance", "variance_component"]
)
def test_select_text_distinguishes_distinct_priority_components(
    field: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if field in {"priority", "mean_drop"}:
        _suite(4)
        values = [math.nextafter(0.1000005, 0), math.nextafter(0.1000005, 1), 0.3, 0.3000001]
        scores = [3 * x for x in values] if field == "priority" else values
        _comparison("scores.json", scores, [0] * 4)
        paths, budget = ["scores.json"], "4"
    else:
        _comparison("v0.json", [0, 0], [0, 0])
        values = [0.5, math.nextafter(0.5, 1)]
        _comparison("v1.json", values, values)
        paths, budget = ["v0.json", "v1.json"], "2"
    command = [
        "select",
        "--suite",
        "suite.json",
        *paths,
        "--budget",
        budget,
        "--out",
        "selected.json",
    ]
    assert main([*command, "--json"]) == 0
    stored = {
        item["case_id"]: item[field] for item in json.loads(capsys.readouterr().out)["selected"]
    }
    assert stored["c0"] < stored["c1"]
    assert main(command) == 0
    displayed = {}
    for line in capsys.readouterr().out.splitlines():
        if line.startswith("- c"):
            _, case_id, *columns = line.split()
            displayed[case_id] = float(dict(column.split("=", 1) for column in columns)[field])
    assert displayed["c0"] < displayed["c1"]
