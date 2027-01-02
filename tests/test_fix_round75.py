"""Fix round 75: JSON nested past the recursion limit is bad input, not a crash.

``json.loads`` raises ``RecursionError`` (not ``ValueError``) on a value nested
about 10,000 levels deep (20 KB of brackets). The suite, report, history,
pricing and matrix readers already named that as ``document is too deeply
nested``. Before this round a model reply scored by ``json_valid``,
``json_schema`` or ``trace_match``, a judge reply, a cache entry, an ``audit``
input, a calibration row and ``--mock-rules`` each ended the command with a
``RecursionError`` traceback (exit 1). ``run`` wrote no report, so one bad
reply lost every other case.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main
from promptregress.models import AssertionSpec, Case
from promptregress.providers import MockProvider
from promptregress.scorers import ScoringContext, score_case

_DEPTH = 100_000
_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _deep_array() -> str:
    text = "[" * _DEPTH + "]" * _DEPTH
    # Precondition: this interpreter cannot decode it, which is the bug's trigger.
    with pytest.raises(RecursionError):
        json.loads(text)
    return text


def _case(assertion: AssertionSpec) -> Case:
    return Case(id="c1", input="q", reference=None, assertions=[assertion])


# --- Model replies ----------------------------------------------------------


@pytest.mark.parametrize(
    "assertion",
    [
        AssertionSpec(kind="json_valid"),
        AssertionSpec(kind="json_schema", value={"type": "array"}),
        AssertionSpec(kind="trace_match", value=[{"tool": "search"}]),
    ],
    ids=["json_valid", "json_schema", "trace_match"],
)
def test_too_deep_model_reply_scores_zero(assertion: AssertionSpec) -> None:
    outcome = score_case(_case(assertion), _deep_array())
    assert (outcome[1], outcome[2]) == (0.0, False)
    # The same scorer still passes a shallow reply of that shape.
    shallow = '[{"tool": "search"}]' if assertion.kind == "trace_match" else "[[1]]"
    assert score_case(_case(assertion), shallow)[2] is True


def test_run_with_a_too_deep_reply_writes_the_report(tmp_path: Path) -> None:
    deep = _deep_array()
    suite = tmp_path / "s.json"
    suite.write_text(
        json.dumps(
            {
                "name": "s",
                "cases": [
                    {"id": "deep", "input": deep, "assertions": [{"kind": "json_valid"}]},
                    {"id": "ok", "input": "[1]", "assertions": [{"kind": "json_valid"}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "run.json"
    argv = ["run", str(suite), "--provider", "echo", "--config-name", "a", "--no-history"]
    assert main([*argv, "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert [(row["case_id"], row["score"], row["passed"]) for row in results] == [
        ("deep", 0.0, False),
        ("ok", 1.0, True),
    ]


# --- Judge replies ----------------------------------------------------------


def test_too_deep_context_judge_reply_is_a_recorded_failure() -> None:
    reply = '{"score": ' + _deep_array() + "}"
    assertion = AssertionSpec(kind="llm_judge", params={"rubric": "r"})
    outcome = score_case(_case(assertion), "x", ScoringContext(judge=MockProvider(default=reply)))
    assert (outcome[1], outcome[2]) == (0.0, False)
    assert len(outcome.notes) == 1
    assert "could not parse a 0-1 score from judge output" in outcome.notes[0]


def test_too_deep_ensemble_judge_reply_is_a_recorded_failure() -> None:
    reply = '{"score": ' + _deep_array() + "}"
    judges = [{"provider": "mock", "mock_default": reply}]
    assertion = AssertionSpec(kind="llm_judge", params={"rubric": "r", "judges": judges})
    outcome = score_case(_case(assertion), "x")
    assert (outcome[1], outcome[2]) == (0.0, False)
    assert any("could not parse a 0-1 score" in note for note in outcome.notes)


def test_a_later_judge_score_still_wins_after_a_too_deep_object() -> None:
    reply = '{"notes": ' + _deep_array() + '} then {"score": 0.75}'
    assertion = AssertionSpec(kind="llm_judge", params={"rubric": "r"})
    outcome = score_case(_case(assertion), "x", ScoringContext(judge=MockProvider(default=reply)))
    assert outcome[1] == 0.75
    assert outcome.notes == ()


# --- Files ------------------------------------------------------------------


def test_too_deep_cache_entry_is_a_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    cache.put("prov", "model", "hi", "there")
    entry = tmp_path / f"{cache.key('prov', 'model', 'hi')}.json"
    entry.write_text('{"response": ' + _deep_array() + "}", encoding="utf-8")
    assert cache.get("prov", "model", "hi") is None
    assert (cache.hits, cache.misses) == (0, 1)
    cache.put("prov", "model", "hi", "again")
    assert cache.get("prov", "model", "hi") == "again"


def test_audit_of_a_too_deep_file_is_a_lint_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "deep.json"
    target.write_text(_deep_array(), encoding="utf-8")
    assert main(["audit", str(target)]) == 1
    assert f"Malformed JSON in {target}: document is too deeply nested" in capsys.readouterr().out


def test_calibrate_row_too_deep_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (_EXAMPLES / "calibrate" / "labels.jsonl").read_text(encoding="utf-8")
    rules = (_EXAMPLES / "calibrate" / "rules.json").read_text(encoding="utf-8")
    first, rest = source.split("\n", 1)
    labels = tmp_path / "labels.jsonl"
    labels.write_text(f'{first}\n{{"a": {_deep_array()}}}\n{rest}', encoding="utf-8")
    argv = ["calibrate", str(labels), "--rubric", "r", "--judge-provider", "mock"]
    assert main([*argv, "--mock-rules", rules]) == 2
    assert capsys.readouterr().err.strip() == (
        f"error: {labels}:2: invalid JSON: document is too deeply nested"
    )


def test_mock_rules_too_deep_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "s.json"
    suite.write_text(
        '{"name": "s", "cases": [{"id": "c1", "input": "q", "assertions": '
        '[{"kind": "contains", "value": "q"}]}]}',
        encoding="utf-8",
    )
    out = tmp_path / "run.json"
    argv = ["run", str(suite), "--provider", "mock", "--config-name", "a", "--no-history"]
    assert main([*argv, "--mock-rules", _deep_array(), "--out", str(out)]) == 2
    assert capsys.readouterr().err.strip() == (
        "error: --mock-rules: invalid JSON: document is too deeply nested"
    )
    assert not out.exists()
