"""Arithmetic regressions from review 62."""

import json
import math
from decimal import Decimal
from fractions import Fraction

from promptregress.models import CaseResult, RunResult
from promptregress.risk import (
    RiskModel,
    predict_proba,
    rank_cases,
    render_risk_json,
    risk_to_dict,
    train,
)
from promptregress.stats import compare_runs


def _fit(scores: list[float | Decimal]) -> RiskModel:
    baseline = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, score, True, 1) for i, score in enumerate(scores)]
    )
    candidate = RunResult("s", "c", [CaseResult(str(i), "", {}, 0.25, True, 1) for i in range(20)])
    return train([compare_runs(baseline, candidate, n_boot=1)], iterations=5)


def test_equal_float_and_decimal_from_float_share_risk_probability() -> None:
    float_scores = [(0.25, 1.0)[i % 2] for i in range(20)]
    decimal_scores = [Decimal("0.25") if i == 0 else score for i, score in enumerate(float_scores)]
    model = _fit(decimal_scores)
    float_model = _fit(float_scores)
    assert model.means[0] == float_model.means[0] == 0.625
    assert model.scales[0] == float_model.scales[0] == 0.375
    assert model.coefficients == float_model.coefficients
    assert model.coefficients[0] == 0.9734254850178636
    assert not any(model.coefficients[1:])
    assert model.intercept == float_model.intercept
    value = 1 / 3
    decimal_value = Decimal.from_float(value)
    assert value == decimal_value
    targets = [
        CaseResult("a", "", {}, value, True, 1),
        CaseResult("b", "", {}, decimal_value, True, 1),
    ]
    data = json.loads(render_risk_json(risk_to_dict(model)), parse_float=Decimal)
    z = float((Fraction(value) - Fraction(data["means"][0])) / Fraction(data["scales"][0]))
    logit = float(data["intercept"]) + float(data["coefficients"][0]) * z
    probability = 1 / (1 + math.exp(-logit))
    assert z == -0.7777777777777778
    assert probability == 0.3192743253223109
    assert predict_proba(model, targets) == [probability, probability]
    assert predict_proba(float_model, targets) == [probability, probability]
    ranked = rank_cases(model, targets)
    assert [row.case_id for row in ranked] == ["a", "b"]
    assert [row.probability for row in ranked] == [probability, probability]
    assert [row.contributions[0].name for row in ranked] == ["baseline_score", "baseline_score"]
    assert [row.contributions[0].standardized_value for row in ranked] == [z, z]
