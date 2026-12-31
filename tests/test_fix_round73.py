"""Fix round 73: a short number with a huge negative exponent cannot stall scoring.

``Fraction(Decimal("1e-99999999"))`` builds ``10**99999999``. Before this
round, a 12-character model reply ``answer 1e-9999999`` took about a minute
to score one ``numeric_tolerance`` case, and a judge reply ``1e-99999999``
stalled the same way. Each test runs under a wall-clock bound.
"""

from __future__ import annotations

import time
from decimal import Decimal

import pytest

from promptregress.models import AssertionSpec, Case
from promptregress.scorers import (
    ScoreError,
    _parse_judge_score,
    numeric_tolerance,
)

_BOUND_S = 5.0


def _case(value: object = 0, tol: object = 0.5) -> tuple[Case, AssertionSpec]:
    spec = AssertionSpec(kind="numeric_tolerance", value=value, params={"tol": tol})
    return Case(id="c1", input="q", reference=None, assertions=[spec]), spec


def _timed(fn, *args):  # type: ignore[no-untyped-def]
    start = time.perf_counter()
    result = fn(*args)
    assert time.perf_counter() - start < _BOUND_S
    return result


@pytest.mark.parametrize("reply", ["answer 1e-99999999", "1.5E-9999999", "-1e-4301"])
def test_numeric_tolerance_huge_negative_exponent_scores_zero_fast(reply: str) -> None:
    case, spec = _case()
    assert _timed(numeric_tolerance, reply, case, spec) == 0.0


def test_numeric_tolerance_keeps_exact_tiny_values_within_bound() -> None:
    case, spec = _case()
    assert numeric_tolerance("1e-400", case, spec) == 1.0
    assert numeric_tolerance("1e-4300", case, spec) == 1.0
    # Zero spelled with a huge exponent is still zero, and cheap.
    assert _timed(numeric_tolerance, "0e-99999999", case, spec) == 1.0
    tight, tight_spec = _case(value=0, tol=0)
    assert numeric_tolerance("1e-4300", tight, tight_spec) < 1


def test_numeric_tolerance_suite_value_and_tol_with_too_many_places_raise() -> None:
    case, spec = _case(value="1e-99999999")
    with pytest.raises(ScoreError, match="value has more than 4300 decimal places"):
        _timed(numeric_tolerance, "0", case, spec)
    case, spec = _case(tol=Decimal("1e-99999999"))
    with pytest.raises(ScoreError, match="tol has more than 4300 decimal places"):
        _timed(numeric_tolerance, "0", case, spec)


@pytest.mark.parametrize("reply", ["1e-99999999", "Score: 1e-99999999", '{"score": "1e-99999999"}'])
def test_judge_score_with_too_many_places_is_unreadable_fast(reply: str) -> None:
    with pytest.raises(ValueError):
        _timed(_parse_judge_score, reply)


def test_judge_tiny_score_within_bound_keeps_digits() -> None:
    assert _parse_judge_score("1e-400") == Decimal("1e-400")
    assert _parse_judge_score("0e-99999999") == 0.0


def test_judge_timeout_beyond_float_range_is_a_case_error_not_a_crash(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A 400-digit integer timeout is a judge failure like ``-1``, not an aborted run."""
    import json

    from promptregress.cli import main

    judge = {"provider": "openai", "base_url": "http://127.0.0.1:9", "api_key": "x"}
    judge["timeout"] = int("1" + "0" * 400)  # type: ignore[assignment]
    params = {"rubric": "r", "judges": [judge]}
    case = {"id": "c1", "input": "q", "assertions": [{"kind": "llm_judge", "params": params}]}
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"name": "j", "cases": [case]}), encoding="utf-8")
    out = tmp_path / "out.json"
    argv = ["run", str(suite), "--provider", "echo", "--config-name", "c"]
    code = main([*argv, "--out", str(out), "--no-history"])
    assert code == 0
    row = json.loads(out.read_text(encoding="utf-8"))["results"][0]
    assert row["score"] == 0.0
    assert row["passed"] is False
    assert row["error"] == "llm_judge (c1): params.judges[0].timeout must be a positive number"
