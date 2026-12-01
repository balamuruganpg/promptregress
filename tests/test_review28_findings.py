"""Regression tests for the six v0.15.8 review findings."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from helpers import run_with
from promptregress.audit import audit_runs, format_suite_audit, suite_audit_to_dict
from promptregress.cli import main
from promptregress.cluster import _TFIDF_MAX_DIM, TfidfEmbedder, cluster_failures
from promptregress.history import format_history_table, render_trend_html
from promptregress.irt import fit_2pl, fit_runs, format_irt
from promptregress.junit_xml import write_junit_xml
from promptregress.loading import SuiteError, load_suite, loads_strict_yaml
from promptregress.matrix import MatrixError, load_matrix
from promptregress.models import AssertionSpec, Case, CaseResult
from promptregress.pricing import PricingError, load_pricing
from promptregress.scorers import ScoreError, score_case


def _suite(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "name": "tiny",
                "cases": [
                    {
                        "id": "c0",
                        "input": "ping",
                        "reference": "ping",
                        "assertions": [{"kind": "exact_match"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _refuse(argv: list[str], path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    before = path.read_bytes()
    code = main(argv)
    captured = capsys.readouterr()
    assert code == 2, captured.err
    assert "must be a different path" in captured.err
    assert path.read_bytes() == before
    return captured.err


def test_same_file_outputs_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every writer that just read a file refuses to replace that file."""
    monkeypatch.chdir(tmp_path)
    suite = tmp_path / "suite.json"
    _suite(suite)
    echo = [
        "--provider",
        "echo",
        "--baseline-template",
        "{input}",
        "--candidate-template",
        "{input}",
        "--no-history",
    ]
    err = _refuse(
        ["compare", str(suite), *echo, "--junit-xml", str(suite)],
        suite,
        capsys,
    )
    assert "--junit-xml must be a different path from --suite" in err
    err = _refuse(
        ["compare", str(suite), *echo, "--report-json", str(suite)],
        suite,
        capsys,
    )
    assert "--report-json must be a different path from --suite" in err

    link = tmp_path / "suite-link.json"
    link.symlink_to(suite)
    _refuse(["compare", str(suite), *echo, "--junit-xml", str(link)], suite, capsys)
    hard = tmp_path / "suite-hard.json"
    os.link(suite, hard)
    _refuse(["compare", str(suite), *echo, "--junit-xml", str(hard)], suite, capsys)

    _refuse(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "c",
            "--out",
            str(suite),
            "--no-history",
        ],
        suite,
        capsys,
    )
    _refuse(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "c",
            "--out",
            str(tmp_path / "run.json"),
            "--junit-xml",
            str(suite),
            "--no-history",
        ],
        suite,
        capsys,
    )

    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "- name: alpha\n  provider: echo\n  template: '{input}'\n"
        "- name: beta\n  provider: echo\n  template: '{input}'\n",
        encoding="utf-8",
    )
    err = _refuse(
        ["matrix", str(suite), str(matrix), "--report-json", str(matrix), "--n-boot", "1"],
        matrix,
        capsys,
    )
    assert "the matrix file" in err
    assert "name: alpha" in matrix.read_text(encoding="utf-8")
    _refuse(
        ["matrix", str(suite), str(matrix), "--report-md", str(matrix), "--n-boot", "1"],
        matrix,
        capsys,
    )

    report = tmp_path / "run.json"
    assert (
        main(
            [
                "run",
                str(suite),
                "--provider",
                "echo",
                "--config-name",
                "c",
                "--out",
                str(report),
                "--no-history",
            ]
        )
        == 0
    )
    capsys.readouterr()
    err = _refuse(["irt", str(report), str(report), "--out", str(report)], report, capsys)
    assert "the input reports" in err
    assert "results" in report.read_text(encoding="utf-8")

    comparison = tmp_path / "cmp.json"
    assert main(["compare", str(suite), *echo, "--report-json", str(comparison)]) == 0
    capsys.readouterr()
    err = _refuse(["audit", str(comparison), "--out", str(comparison)], comparison, capsys)
    assert "the input reports" in err
    err = _refuse(["risk", str(comparison), "--out", str(comparison)], comparison, capsys)
    assert "the input comparisons" in err
    target = tmp_path / "target.json"
    target.write_bytes(comparison.read_bytes())
    err = _refuse(
        ["risk", str(comparison), "--target", str(target), "--out", str(target)],
        target,
        capsys,
    )
    assert "--target" in err
    _refuse(
        ["power", "--from-report", str(comparison), "--out", str(comparison)],
        comparison,
        capsys,
    )

    history = tmp_path / "history.jsonl"
    rows = [
        json.dumps(
            {
                "timestamp": f"t{index}",
                "command": "run",
                "suite": "tiny",
                "metrics": {"mean_score": index / 10},
            }
        )
        for index in range(8)
    ]
    history.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _refuse(["changepoint", "--file", str(history), "--out", str(history)], history, capsys)
    err = _refuse(
        ["trend", "tiny", "--file", str(history), "--out", str(history)],
        history,
        capsys,
    )
    assert "the history file" in err
    assert not history.read_text(encoding="utf-8").startswith("<!DOCTYPE")
    missing = tmp_path / ".promptregress" / "history.jsonl"
    code = main(["trend", "tiny", "--out", str(missing)])
    captured = capsys.readouterr()
    assert code == 2
    assert "must be a different path from the history file" in captured.err
    assert not missing.exists()

    _refuse(
        [
            "ablate",
            "--suite",
            str(suite),
            "--template",
            "## Section\n{input}",
            "--provider",
            "echo",
            "--out",
            str(suite),
            "--n-boot",
            "1",
        ],
        suite,
        capsys,
    )
    assert "exact_match" in suite.read_text(encoding="utf-8")

    pricing = tmp_path / "prices.yaml"
    pricing.write_text(
        "echo:\n  prompt_per_1k: 1\n  completion_per_1k: 1\n",
        encoding="utf-8",
    )
    err = _refuse(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "c",
            "--out",
            str(pricing),
            "--pricing",
            str(pricing),
            "--no-history",
        ],
        pricing,
        capsys,
    )
    assert "--pricing" in err

    assert (
        main(
            [
                "run",
                str(suite),
                "--provider",
                "echo",
                "--config-name",
                "c",
                "--out",
                str(tmp_path / "saved.json"),
                "--save-baseline",
                "kept",
                "--no-history",
            ]
        )
        == 0
    )
    capsys.readouterr()
    stored = tmp_path / ".promptregress" / "baselines" / "kept.json"
    err = _refuse(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-name",
            "kept",
            "--candidate-template",
            "{input}",
            "--report-json",
            str(stored),
            "--no-history",
        ],
        stored,
        capsys,
    )
    assert "--report-json must be a different path from --baseline-name" in err
    err = _refuse(["flaky", "tiny", "--out", str(stored)], stored, capsys)
    assert "the stored baselines" in err

    data = tmp_path / "judge.jsonl"
    data.write_text(
        json.dumps({"input": "q", "output": "a", "human_score": 1}) + "\n",
        encoding="utf-8",
    )
    err = _refuse(
        [
            "calibrate",
            str(data),
            "--rubric",
            "grade",
            "--judge-provider",
            "mock",
            "--mock-default",
            "1",
            "--out",
            str(data),
        ],
        data,
        capsys,
    )
    assert "--data" in err


def test_junit_xml_write_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed replace keeps the previous JUnit document, including from compare."""
    target = tmp_path / "junit.xml"
    target.write_text("previous-document", encoding="utf-8")
    write_junit_xml(target, [run_with([("c0", 0.0, False)], "candidate")])
    written = target.read_text(encoding="utf-8")
    assert "previous-document" not in written
    assert "<testsuite" in written

    target.write_text("previous-document", encoding="utf-8")

    def fail_replace(src: object, dst: object) -> None:
        raise OSError("simulated crash before replace")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated crash"):
        write_junit_xml(target, [run_with([("c0", 0.0, False)], "candidate")])
    assert target.read_text(encoding="utf-8") == "previous-document"

    suite = tmp_path / "suite.json"
    _suite(suite)
    junit = tmp_path / "compare.xml"
    junit.write_text("previous-document", encoding="utf-8")
    code = main(
        [
            "compare",
            str(suite),
            "--provider",
            "echo",
            "--baseline-template",
            "{input}",
            "--candidate-template",
            "NO {input}",
            "--max-regression",
            "0",
            "--junit-xml",
            str(junit),
            "--no-history",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert junit.read_text(encoding="utf-8") == "previous-document"


def test_duplicate_config_keys_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Duplicate keys and disagreeing merge aliases never silently pick a price."""
    monkeypatch.chdir(tmp_path)
    pricing = tmp_path / "prices.yaml"
    pricing.write_text(
        "echo:\n"
        "  prompt_per_1k: 1000\n"
        "  completion_per_1k: 1000\n"
        "  prompt_per_1k: 0\n"
        "  completion_per_1k: 0\n",
        encoding="utf-8",
    )
    suite = tmp_path / "suite.json"
    _suite(suite)
    code = main(
        [
            "run",
            str(suite),
            "--provider",
            "echo",
            "--config-name",
            "c",
            "--out",
            str(tmp_path / "run.json"),
            "--pricing",
            str(pricing),
            "--max-cost-usd",
            "0",
            "--no-history",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "duplicate key" in captured.err
    assert captured.out == ""
    with pytest.raises(PricingError, match="duplicate key"):
        load_pricing(pricing)
    identical = tmp_path / "same.yaml"
    identical.write_text(
        "echo:\n  prompt_per_1k: 1\n  prompt_per_1k: 1\n  completion_per_1k: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(PricingError, match="duplicate key"):
        load_pricing(identical)
    nested = tmp_path / "nested.json"
    nested.write_text(
        '{"echo": {"prompt_per_1k": 1, "completion_per_1k": 1, "extra": {"k": 1, "k": 2}}}',
        encoding="utf-8",
    )
    with pytest.raises(PricingError, match="duplicate key"):
        load_pricing(nested)

    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "- name: alpha\n  provider: echo\n  provider: mock\n  template: '{input}'\n"
        "- name: beta\n  provider: echo\n  template: '{input}'\n",
        encoding="utf-8",
    )
    with pytest.raises(MatrixError, match="duplicate key"):
        load_matrix(matrix)
    repeated_input = tmp_path / "suite.yaml"
    repeated_input.write_text(
        "name: s\ncases:\n  - id: a\n    input: x\n    input: y\n    assertions: []\n",
        encoding="utf-8",
    )
    with pytest.raises(SuiteError, match="duplicate key"):
        load_suite(repeated_input)

    def load_doc(text: str) -> object:
        path = tmp_path / "doc.yaml"
        path.write_text(text, encoding="utf-8")
        return loads_strict_yaml(path.read_text(encoding="utf-8"))

    disagree = (
        "high: &high\n  provider: mock\n  prompt_per_1k: 1000\n"
        "low: &low\n  provider: echo\n  prompt_per_1k: 0\n"
    )
    for body in ("  <<: *high\n  <<: *low\n", "  <<: [*high, *low]\n"):
        with pytest.raises(yaml.YAMLError, match="ambiguous YAML merge"):
            load_doc(disagree + "merged:\n" + body)
    mixed = load_doc(
        "high: &high\n  prompt_per_1k: 1000\n  completion_per_1k: 1000\n"
        "mixed:\n  <<: *high\n  prompt_per_1k: 0\n"
    )
    assert isinstance(mixed, dict)
    assert mixed["mixed"] == {"prompt_per_1k": 0, "completion_per_1k": 1000}
    merged = load_doc(
        "a: &a\n  prompt_per_1k: 1\nb: &b\n  completion_per_1k: 2\nmerged:\n  <<: [*a, *b]\n"
    )
    assert isinstance(merged, dict)
    assert merged["merged"] == {"prompt_per_1k": 1, "completion_per_1k": 2}
    cycle = load_doc("meta: &m\n  name: loop\n  self: *m\n")
    assert isinstance(cycle, dict)
    assert cycle["meta"]["self"] is cycle["meta"]


def test_history_and_trend_distinguish_close_scores() -> None:
    """1.0 and 1 - 1e-8 must not print as the same mean_score numeral."""
    close_high = 1.0
    close_low = 1.0 - 1e-8
    records = [
        {
            "timestamp": "t1",
            "command": "run",
            "suite": "tiny",
            "metrics": {"mean_score": close_high, "mean_diff": -1e-8},
        },
        {
            "timestamp": "t2",
            "command": "run",
            "suite": "tiny",
            "metrics": {"mean_score": close_low, "mean_diff": -1e-8},
        },
    ]
    text = format_history_table(records)
    numerals = re.findall(r"mean_score=([0-9.]+)", text)
    assert numerals[0] != numerals[1]
    assert float(numerals[0]) == close_high
    assert float(numerals[1]) == close_low
    assert "mean_diff=-0.00000001" in text
    ordinary = format_history_table(
        [
            {
                "timestamp": "t",
                "command": "run",
                "suite": "tiny",
                "metrics": {"mean_score": 1.0},
            },
            {
                "timestamp": "u",
                "command": "run",
                "suite": "tiny",
                "metrics": {"mean_score": 0.5},
            },
        ]
    )
    assert "mean_score=1.000000" in ordinary
    assert "mean_score=0.500000" in ordinary
    assert "mean_score=1.0000000" not in ordinary

    html = render_trend_html("tiny", [("t1", close_high), ("t2", close_low)])
    cells = re.findall(r'<td class="num">([^<]+)', html)
    assert cells[0] != cells[1]
    assert float(cells[0]) == close_high
    assert float(cells[1]) == close_low
    separated = render_trend_html("tiny", [("t", 1.0), ("u", 0.5)])
    assert ">1.000000<" in separated
    assert ">0.500000<" in separated
    assert ">1.0000000<" not in separated


def test_clustering_audit_and_levenshtein_stay_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TF-IDF, redundant pairs, and edit distance do not grow with the square of the input."""
    docs = [f"w{index}a w{index}b w{index}c w{index}d" for index in range(80)]
    vectors = TfidfEmbedder().embed(docs)
    assert len(vectors) == 80
    assert all(len(row) == _TFIDF_MAX_DIM for row in vectors)
    assert _TFIDF_MAX_DIM < 80 * 4
    small = TfidfEmbedder().embed(["alpha bravo", "bravo alpha"])
    assert len(small[0]) == 2
    items = [
        CaseResult(
            case_id=f"c{index}",
            output=docs[index],
            scores={"exact_match": 0.0},
            score=0.0,
            passed=False,
            latency_ms=1.0,
        )
        for index in range(80)
    ]
    clusters = cluster_failures(items, embedder=TfidfEmbedder(), k=2, seed=1)
    assert sum(cluster.size for cluster in clusters) == 80

    import promptregress.audit as audit

    monkeypatch.setattr(audit, "MAX_LISTED_REDUNDANT_PAIRS", 3)
    rows = [(f"c{index}", 1.0, True) for index in range(8)]
    runs = [run_with(rows, name) for name in ("m1", "m2", "m3", "m4")]
    report = audit_runs(runs)
    assert report.redundant_pair_count == 28
    assert len(report.redundant_pairs) == 3
    assert [(pair.case_a, pair.case_b) for pair in report.redundant_pairs] == [
        ("c0", "c1"),
        ("c0", "c2"),
        ("c0", "c3"),
    ]
    assert all("redundant" in case.flags for case in report.cases)
    text = format_suite_audit(report)
    assert "redundant_pairs=28" in text
    assert "redundant_pairs_listed=3" in text

    far = score_case(_levenshtein_case("b" * 200), "a" * 200)
    assert far[1] == 0.0
    with pytest.raises(ScoreError, match="not computed") as raised:
        score_case(_levenshtein_case("ba" * 200), "ab" * 200)
    message = str(raised.value)
    assert "400 x 400" in message
    assert "8192" in message
    kitten = score_case(_levenshtein_case("sitting"), "kitten")
    assert kitten[1] == pytest.approx(1.0 - 3 / 7)


def _levenshtein_case(reference: str) -> Case:
    return Case(
        id="c",
        input="q",
        reference=reference,
        assertions=[AssertionSpec(kind="levenshtein", value=reference)],
    )


def test_degenerate_irt_labels_abilities_uninformative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Identical responses are not ranked. A real difference still is."""
    rows = [(f"c{index}", 1.0, True) for index in range(5)]
    runs = [run_with(rows, name) for name in ("m1", "m2", "m3", "m4")]
    report = audit_runs(runs)
    assert [fit.rank for fit in report.config_fits] == [1, 1, 1, 1]
    assert [fit.theta for fit in report.config_fits] == [0.0, 0.0, 0.0, 0.0]
    text = format_suite_audit(report)
    assert "abilities=uninformative" in text
    assert "| 2 |" not in text
    payload = suite_audit_to_dict(report)
    assert payload["abilities_informative"] is False

    shared = fit_runs(
        [run_with([("only", 1.0, True)], "beta"), run_with([("only", 1.0, True)], "alpha")]
    )
    assert [item.rank for item in shared.abilities] == [1, 1]
    assert [item.theta for item in shared.abilities] == [0.0, 0.0]
    assert [item.model for item in shared.abilities] == ["alpha", "beta"]
    shared_text = format_irt(shared)
    assert "abilities=uninformative" in shared_text
    assert "| 2 |" not in shared_text

    ranked = fit_2pl([[1.0], [0.0]], case_ids=["only"], model_names=["alpha", "beta"], iterations=5)
    assert [item.rank for item in ranked.abilities] == [1, 2]
    assert "abilities=uninformative" not in format_irt(ranked)
    mixed_rows_high = [(f"c{index}", 1.0, True) for index in range(5)]
    mixed_rows_low = [(f"c{index}", 0.0, False) for index in range(5)]
    mixed = audit_runs(
        [
            run_with(mixed_rows_high, "high1"),
            run_with(mixed_rows_high, "high2"),
            run_with(mixed_rows_low, "low1"),
            run_with(mixed_rows_low, "low2"),
        ]
    )
    assert sorted(fit.rank for fit in mixed.config_fits) == [1, 2, 3, 4]
    assert "abilities=uninformative" not in format_suite_audit(mixed)

    monkeypatch.chdir(tmp_path)
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "name": "tiny",
                "cases": [
                    {
                        "id": f"c{index}",
                        "input": "ping",
                        "reference": "ping",
                        "assertions": [{"kind": "exact_match"}],
                    }
                    for index in range(5)
                ],
            }
        ),
        encoding="utf-8",
    )
    reports = []
    for index in (1, 2):
        path = tmp_path / f"cmp_{index}.json"
        assert (
            main(
                [
                    "compare",
                    str(suite),
                    "--provider",
                    "echo",
                    "--baseline-template",
                    "{input}",
                    "--candidate-template",
                    "{input}",
                    "--baseline-config-name",
                    f"baseline_{index}",
                    "--candidate-name",
                    f"candidate_{index}",
                    "--report-json",
                    str(path),
                    "--no-history",
                ]
            )
            == 0
        )
        reports.append(str(path))
    capsys.readouterr()
    code = main(["audit", *reports])
    captured = capsys.readouterr()
    assert code == 0
    assert "abilities=uninformative" in captured.out
    assert "| 2 |" not in captured.out
