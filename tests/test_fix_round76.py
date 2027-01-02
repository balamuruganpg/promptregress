"""Fix round 76: judge provider type and one-line fenced judge scores.

A list/object ``params.judges[0].provider`` crashed ``run`` with
``TypeError: unhashable type``. A judge reply in a one-line code fence lost
its score because fence stripping dropped the whole first line.
"""

from __future__ import annotations

import pytest

from promptregress.models import AssertionSpec
from promptregress.scorers import _JudgeFailure, _parse_judge_score, _parse_judge_spec


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('```{"score": 0.9}```', 0.9),
        ('```json {"score": 0.8} ```', 0.8),
        ("```0.8```", 0.8),
        ('```json {"score": 0.8}\n```', 0.8),
        ("```\n0.8\n```\nprose after", 0.8),
        ('{"score": 0.7}', 0.7),
        ("0.6", 0.6),
    ],
)
def test_fenced_judge_score(reply: str, expected: float) -> None:
    assert _parse_judge_score(reply) == expected


@pytest.mark.parametrize("reply", ["```no score```", "```\nnope\n```", ""])
def test_fenced_judge_no_score_still_fails(reply: str) -> None:
    with pytest.raises(ValueError, match="could not parse"):
        _parse_judge_score(reply)


@pytest.mark.parametrize("provider", [["mock"], {"name": "mock"}, 1, None])
def test_judge_provider_non_string_is_recorded_failure(provider: object) -> None:
    spec = AssertionSpec(kind="llm_judge", value=None, params={"rubric": "r"})
    with pytest.raises(_JudgeFailure, match=r"params\.judges\[0\]\.provider"):
        _parse_judge_spec({"provider": provider, "rubric": "r"}, 0, spec)
