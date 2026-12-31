"""Fix round 72: a line break in a suite name, case id or config name fails closed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from promptregress.cli import main
from promptregress.loading import SuiteError, has_line_break, load_suite
from promptregress.matrix import MatrixError, load_matrix

_TEMPLATES = ["--baseline-template", "{input}", "--candidate-template", "{input}"]
_MOCK = ["--provider", "mock", "--mock-default", "GOOD", "--no-history"]
_CASE = {"id": "c1", "input": "q", "reference": "GOOD", "assertions": [{"kind": "exact_match"}]}


def _suite(tmp_path: Path, name: str = "s", case_id: str = "c1") -> Path:
    path = tmp_path / "suite.json"
    body = {"name": name, "cases": [{**_CASE, "id": case_id}]}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_has_line_break_uses_splitlines_boundaries() -> None:
    for text in ("a\nb", "a\rb", "a\r\nb", "ab\n", "a\u2028b", "a\x85b"):
        assert has_line_break(text), repr(text)
    for text in ("ab", "a b", "a\tb", "a,b"):
        assert not has_line_break(text), repr(text)


@pytest.mark.parametrize("name", ["s\nx", "s\rx", "s\n"])
def test_suite_name_with_line_break_is_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(SuiteError, match="Suite name .* must be a single line"):
        load_suite(_suite(tmp_path, name=name))


def test_case_id_with_line_break_is_rejected_json_and_csv(tmp_path: Path) -> None:
    with pytest.raises(SuiteError, match=r"Case 1 id 'c\\n1' must be a single line"):
        load_suite(_suite(tmp_path, case_id="c\n1"))
    csv_path = tmp_path / "suite.csv"
    csv_path.write_text('id,input,reference\n"c\n1",q,GOOD\n', encoding="utf-8")
    with pytest.raises(SuiteError, match=r"CSV row 1 id 'c\\n1' must be a single line"):
        load_suite(csv_path)


def test_validate_exits_1_on_line_break_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", str(_suite(tmp_path, name="s\nx"))]) == 1
    assert "must be a single line" in capsys.readouterr().out


def test_matrix_config_name_with_line_break_is_rejected(tmp_path: Path) -> None:
    listed = tmp_path / "list.yaml"
    listed.write_text(
        '- name: "a\\nb"\n  provider: mock\n  template: "{input}"\n'
        '- name: c\n  provider: mock\n  template: "{input}"\n',
        encoding="utf-8",
    )
    mapped = tmp_path / "map.yaml"
    mapped.write_text(
        '"a\\nb":\n  provider: mock\n  template: "{input}"\n'
        'c:\n  provider: mock\n  template: "{input}"\n',
        encoding="utf-8",
    )
    for path in (listed, mapped):
        with pytest.raises(MatrixError, match=r"config name 'a\\nb' must be a single line"):
            load_matrix(path)


@pytest.mark.parametrize(
    "extra",
    [
        ["run", "--config-name", "cfg\nx", "--out", "OUT"],
        ["compare", *_TEMPLATES, "--candidate-name", "cand\rx"],
        ["compare", *_TEMPLATES, "--baseline-config-name", "b\nx"],
    ],
)
def test_config_name_flags_with_line_break_exit_2_before_scoring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    out = tmp_path / "out.json"
    argv = [str(out) if arg == "OUT" else arg for arg in extra]
    argv[1:1] = [str(_suite(tmp_path)), *_MOCK]
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    assert "config name must be a single line" in capsys.readouterr().err
    assert not out.exists()


def test_single_line_names_still_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out.json"
    argv = [
        "run",
        str(_suite(tmp_path, name="s x", case_id="c 1")),
        "--provider",
        "mock",
        "--mock-default",
        "GOOD",
        "--config-name",
        "cfg x",
        "--out",
        str(out),
        "--no-history",
    ]
    assert main(argv) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("suite=s x config=cfg x mean_score=")
