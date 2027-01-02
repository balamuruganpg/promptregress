"""2PL item-response fit for a models-by-cases score matrix.

This is a small, deterministic gradient fit, not a production IRT package.
The simplifications are intentional and should be read with the numbers:

- The model is two-parameter logistic, ``P = sigmoid(a * (theta - b))``.
  There is no guessing parameter (that would be 3PL) and no graded-response
  steps. A score in ``[0, 1]`` is a soft Bernoulli label: the loss is binary
  cross-entropy with that score as ``y``. Binary pass/fail is the special
  case ``y in {0, 1}``.
- Parameters are fit by full-batch gradient descent for a fixed number of
  iterations and a fixed step size. There is no EM cycle, no Newton step,
  no quadrature, and no convergence test. The seed jitters the initial item
  parameters by ``±0.01``. Model abilities start at zero.
- Discrimination ``a`` is penalised by ``(prior_l2 / 2) * (a - 1)^2``, a
  Gaussian pull toward 1 rather than toward 0, and clipped to
  ``[0.05, 5]``. The pull stops ``a`` from exploding and keeps the scale
  from collapsing. A zero-mean penalty would shrink every item toward "no
  signal".
- After each step, abilities are recentered to mean 0 and every difficulty
  is shifted by the same constant, so ``theta - b`` is unchanged. That
  fixes location. Scale is only weakly identified, through the penalty on
  ``a`` and the clips. Abilities are not EAP or MAP estimates from a
  marginal likelihood.
- An item that everyone passes, or everyone fails, has no finite maximum
  likelihood. ``b`` is clipped to ``[-6, 6]``, so those items pile up at
  a rail. With two models the difficulties are a coarse ordering, not a
  standard error.
- ``low_discrimination``, ``very_hard``, and ``very_easy`` are threshold
  flags on the fitted numbers. They are not hypothesis tests.
"""

import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, overload

from promptregress._numeric import (
    MAX_DECIMAL_PLACES,
    SpellingGroup,
    decimal_from_json_number,
    decimal_spelling,
    is_finite_number,
    too_many_places,
    uses_decimal_spelling,
)
from promptregress.gate import _column_places, _decision_places, _fmt_at, _fmt_pair
from promptregress.loading import _JSONFloat as _ReportFloat
from promptregress.loading import loads_strict_json, strip_utf8_bom_text
from promptregress.models import CaseResult, CostEstimate, RunResult
from promptregress.scorers import EXACT_KINDS, EXACT_PASS_FLOOR, GRADED_MEAN_FLOOR

_A_MIN = 0.05
_A_MAX = 5.0
_B_LIMIT = 6.0
_THETA_LIMIT = 6.0
_LOGIT_CLIP = 30.0
_DEFAULT_ITERATIONS = 800
_DEFAULT_LR = 0.35
_DEFAULT_PRIOR = 0.02
_DEFAULT_MIN_A = 0.5
_DEFAULT_HARD = 1.0
_DEFAULT_EASY = -1.0
_JITTER = 0.01

_NOTES = [
    "2PL joint gradient descent for a fixed number of steps, not marginal MLE.",
    "Graded scores are soft Bernoulli labels, not a graded-response model.",
    "L2 penalty pulls discrimination toward 1. Abilities are recentered to mean 0.",
    "Difficulty is clipped to [-6, 6]. All-correct and all-wrong items have no finite MLE.",
]
_UNINFORMATIVE_ABILITY = (
    "Ability estimates are uninformative: every model has the same responses. "
    "The table does not rank those models."
)
_OBSERVED_ABILITIES = "Ability rankings use observed row means because the fitted spread is small."


@dataclass(frozen=True)
class CaseIRT:
    """Fitted difficulty and discrimination for one case."""

    case_id: str
    a: float
    b: float
    low_discrimination: bool
    very_hard: bool
    very_easy: bool


@dataclass(frozen=True)
class ModelAbility:
    """Fitted ability. ``rank`` 1 is the highest theta.

    Equal fitted abilities are ordered by exact observed row means, then
    by model name. When every model gave the same responses, the fit marks
    the table as uninformative. When the fitted spread is small, ranks use
    exact row means, equal means share a rank, and theta shows the centered mean.
    """

    model: str
    theta: float
    rank: int


@dataclass(frozen=True)
class IRTResult:
    """A 2PL fit and the threshold flags derived from it."""

    cases: list[CaseIRT]
    abilities: list[ModelAbility]
    iterations: int
    seed: int
    learning_rate: float
    prior_l2: float
    min_discrimination: float
    hard_threshold: float
    easy_threshold: float
    details: list[str] = field(default_factory=list)


def load_run_report(path: str | Path) -> RunResult:
    """Load a run JSON file written by ``promptregress run``."""
    target = Path(path)
    try:
        # utf-8-sig (+ residual / per-line BOM strip) so a Windows-saved
        # baseline or run report loads; json.loads rejects a leading or
        # mid-file line-leading U+FEFF on pretty-printed JSON.
        text = strip_utf8_bom_text(target.read_text(encoding="utf-8-sig"))
    except UnicodeError as exc:
        raise ValueError(f"{target}: not valid UTF-8: {exc}") from exc
    try:
        payload = loads_strict_json(text, parse_float=_ReportFloat)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{target}: invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise ValueError(f"{target}: invalid JSON: document is too deeply nested") from exc
    except ValueError as exc:
        raise ValueError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: run report must be a JSON object")
    return run_from_dict(payload, label=str(target))


def run_from_dict(payload: dict[str, object], *, label: str = "run report") -> RunResult:
    """Build a :class:`RunResult` from the ``run`` JSON shape.

    Headline aggregates are recomputed from ``results``. Per-case ``output``
    is restored (it is part of the run report). Token counts, cache flags,
    sample lists, ``score_sd``, ``n_samples``, ``cost``, and ``judge_scores``
    are restored when present and otherwise keep the dataclass defaults, so
    an older report that omitted them still loads.

    Stored JSON is untrusted: non-finite scores, duplicate case ids, and
    ``n_samples`` that do not match ``sample_scores`` / ``sample_outputs``
    raise ``ValueError`` instead of producing NaN means or fake stability.
    Derived token totals must fit the interpreter's JSON integer digit limit
    so accepted runs can be written again as JSON numbers.
    """
    if "results" not in payload or "config_name" not in payload:
        raise ValueError(f"{label}: expected a run report with config_name and results")
    raw_results = payload["results"]
    if not isinstance(raw_results, list):
        raise ValueError(f"{label}: results must be a list")
    config_name = payload["config_name"]
    suite_name = payload.get("suite_name", "")
    if not isinstance(config_name, str) or not isinstance(suite_name, str):
        raise ValueError(f"{label}: config_name and suite_name must be strings")
    results: list[CaseResult] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw_results):
        case = _case_result(item, label, index)
        if case.case_id in seen_ids:
            raise ValueError(f"{label}: duplicate case id {case.case_id!r}")
        seen_ids.add(case.case_id)
        results.append(case)
    run = RunResult(
        suite_name=suite_name,
        config_name=config_name,
        results=results,
        cost=_parse_cost(payload.get("cost"), label),
    )
    for total_field, total in (
        ("total_prompt_tokens", run.total_prompt_tokens),
        ("total_completion_tokens", run.total_completion_tokens),
        ("total_tokens", run.total_tokens),
    ):
        try:
            str(total)
        except ValueError as exc:
            message = f"{label}: {total_field} exceeds the JSON integer digit limit"
            raise ValueError(message) from exc
    return run


def response_matrix(
    runs: Sequence[RunResult],
    *,
    response: str = "score",
) -> tuple[list[str], list[str], list[list[float | Decimal]], list[str]]:
    """Align runs into ``matrix[model][case]``.

    Case order follows the first run. Every run must contain exactly that
    set of case ids. Model names are ``config_name``. Repeated names receive
    numbered suffixes that skip literal names. ``response`` is ``score`` (the
    graded score) or ``passed`` (1 or 0). Values outside ``[0, 1]`` are clipped
    and noted.
    """
    if response not in {"score", "passed"}:
        raise ValueError("response must be 'score' or 'passed'")
    if len(runs) < 2:
        raise ValueError("IRT needs at least two runs")
    if not runs[0].results:
        raise ValueError("IRT needs at least one case")
    case_ids = [item.case_id for item in runs[0].results]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"Duplicate case id in {runs[0].config_name}")
    expected = set(case_ids)
    notes: list[str] = []
    matrix: list[list[float | Decimal]] = []
    names: list[str] = []
    literal_names = {run.config_name for run in runs}
    next_suffix: dict[str, int] = {}
    for run in runs:
        found = run.by_id()
        if set(found) != expected or len(found) != len(run.results):
            raise ValueError(
                f"Run {run.config_name!r} case ids do not match {runs[0].config_name!r}. "
                "IRT does not impute missing cases."
            )
        row: list[float | Decimal] = []
        for case_id in case_ids:
            result = found[case_id]
            value: float | Decimal
            if response == "passed":
                value = 1.0 if result.passed else 0.0
            else:
                value = result.score
            if not is_finite_number(value):
                raise ValueError(f"Non-finite score for {run.config_name} case {case_id}")
            if value < 0.0 or value > 1.0:
                # Print the clipped value against the bound it crossed, with
                # the digits that keep it outside [0, 1] and off signed zero.
                shown, _bound = _fmt_pair(value, 1.0 if value > 1.0 else 0.0)
                notes.append(f"Clipped {run.config_name} case {case_id} from {shown} into [0, 1].")
                value = min(1.0, max(0.0, value))
            row.append(value)
        base = run.config_name
        suffix = next_suffix.get(base, 1)
        name = base
        if suffix > 1:
            name = f"{base}#{suffix}"
            while name in literal_names:
                suffix += 1
                name = f"{base}#{suffix}"
        names.append(name)
        next_suffix[base] = suffix + 1
        matrix.append(row)
    return names, case_ids, matrix, notes


def _responses_identical(rows: Sequence[Sequence[float | Decimal]]) -> bool:
    """True when multiple models all gave the same responses."""
    return len(rows) > 1 and all(row == rows[0] for row in rows[1:])


def _abilities_from_rows(
    rows: Sequence[Sequence[float | Decimal]], model_names: Sequence[str]
) -> list[ModelAbility]:
    """Rank exact row means and round only after centering the displayed theta."""
    means = [_response_total(row) / len(row) for row in rows]
    center = sum(means, Fraction()) / len(means)
    ordered = sorted(zip(means, model_names, strict=True), key=lambda item: (-item[0], item[1]))
    ranked: list[ModelAbility] = []
    previous = None
    group_rank = 1
    for position, (mean, name) in enumerate(ordered, start=1):
        if mean != previous:
            group_rank = position
            previous = mean
        ranked.append(ModelAbility(model=name, theta=float(mean - center), rank=group_rank))
    return ranked


def _response_total(row: Sequence[float | Decimal]) -> Fraction:
    return sum(map(Fraction, row), Fraction())


def fit_2pl(
    matrix: Sequence[Sequence[float | Decimal]],
    *,
    case_ids: Sequence[str],
    model_names: Sequence[str],
    seed: int = 13,
    iterations: int = _DEFAULT_ITERATIONS,
    learning_rate: float = _DEFAULT_LR,
    prior_l2: float = _DEFAULT_PRIOR,
    min_discrimination: float = _DEFAULT_MIN_A,
    hard_threshold: float = _DEFAULT_HARD,
    easy_threshold: float = _DEFAULT_EASY,
) -> IRTResult:
    """Fit 2PL parameters by seeded full-batch gradient descent.

    ``matrix`` is ``[model][case]`` with entries in ``[0, 1]``. The fit uses
    case-ID order and returns cases in the supplied column order.
    """
    rows = _checked_matrix(matrix, case_ids, model_names)
    # Seeded jitter and gradient sums must see the same case order on every fit.
    case_order = sorted(range(len(case_ids)), key=case_ids.__getitem__)
    rows = [[row[index] for index in case_order] for row in rows]
    # Accumulate item gradients in response order so permuting the input
    # models cannot shift the result through floating-point summation.
    ordered_rows = sorted(zip(rows, model_names, strict=True), key=lambda item: item[0])
    rows = [row for row, _ in ordered_rows]
    model_names = [name for _, name in ordered_rows]
    _check_int(seed, "seed")
    _check_int(iterations, "iterations")
    if iterations < 1:
        raise ValueError("iterations must be an integer >= 1")
    step = _positive("learning_rate", learning_rate)
    prior = _non_negative("prior_l2", prior_l2)
    min_a = _finite_number("min_discrimination", min_discrimination)
    hard = _finite_number("hard_threshold", hard_threshold)
    easy = _finite_number("easy_threshold", easy_threshold)
    if easy > hard:
        raise ValueError("easy_threshold must be <= hard_threshold")
    n_models = len(rows)
    n_cases = len(case_ids)
    rng = random.Random(seed)
    discrimination = [1.0 + rng.uniform(-_JITTER, _JITTER) for _ in range(n_cases)]
    difficulty = [rng.uniform(-_JITTER, _JITTER) for _ in range(n_cases)]
    ability = [0.0] * n_models
    for _ in range(iterations):
        grad_a = [0.0] * n_cases
        grad_b = [0.0] * n_cases
        grad_theta = [0.0] * n_models
        for model_index, row in enumerate(rows):
            for case_index, observed in enumerate(row):
                gap = ability[model_index] - difficulty[case_index]
                probability = _sigmoid(discrimination[case_index] * gap)
                residual = probability - float(observed)
                grad_theta[model_index] += residual * discrimination[case_index]
                grad_b[case_index] += residual * (-discrimination[case_index])
                grad_a[case_index] += residual * gap
        for case_index in range(n_cases):
            grad_a[case_index] = grad_a[case_index] / n_models + prior * (
                discrimination[case_index] - 1.0
            )
            grad_b[case_index] /= n_models
            discrimination[case_index] = _clip(
                discrimination[case_index] - step * grad_a[case_index],
                _A_MIN,
                _A_MAX,
            )
            difficulty[case_index] = _clip(
                difficulty[case_index] - step * grad_b[case_index],
                -_B_LIMIT,
                _B_LIMIT,
            )
        for model_index in range(n_models):
            grad_theta[model_index] /= n_cases
            ability[model_index] = _clip(
                ability[model_index] - step * grad_theta[model_index],
                -_THETA_LIMIT,
                _THETA_LIMIT,
            )
        center = sum(ability) / n_models
        for model_index in range(n_models):
            ability[model_index] -= center
        for case_index in range(n_cases):
            difficulty[case_index] = _clip(difficulty[case_index] - center, -_B_LIMIT, _B_LIMIT)
    cases = {
        original_index: CaseIRT(
            case_id=case_ids[original_index],
            a=discrimination[index],
            b=difficulty[index],
            low_discrimination=discrimination[index] < min_a,
            very_hard=difficulty[index] >= hard,
            very_easy=difficulty[index] <= easy,
        )
        for index, original_index in enumerate(case_order)
    }
    details = list(_NOTES)
    if _responses_identical(rows):
        abilities = [ModelAbility(model=name, theta=0.0, rank=1) for name in sorted(model_names)]
        details.append(_UNINFORMATIVE_ABILITY)
    elif max(ability) - min(ability) <= _JITTER:
        abilities = _abilities_from_rows(rows, model_names)
        details.append(_OBSERVED_ABILITIES)
    else:
        frequencies = Counter(ability)
        ordered = sorted(
            zip(ability, rows, model_names, strict=True),
            key=lambda item: (
                -item[0],
                -_response_total(item[1]) if frequencies[item[0]] > 1 else 0,
                item[2],
            ),
        )
        abilities = [
            ModelAbility(model=name, theta=theta, rank=rank)
            for rank, (theta, _, name) in enumerate(ordered, start=1)
        ]
    return IRTResult(
        cases=[cases[index] for index in range(n_cases)],
        abilities=abilities,
        iterations=iterations,
        seed=seed,
        learning_rate=step,
        prior_l2=prior,
        min_discrimination=min_a,
        hard_threshold=hard,
        easy_threshold=easy,
        details=details,
    )


def fit_runs(
    runs: Sequence[RunResult],
    *,
    response: str = "score",
    seed: int = 13,
    iterations: int = _DEFAULT_ITERATIONS,
    learning_rate: float = _DEFAULT_LR,
    prior_l2: float = _DEFAULT_PRIOR,
    min_discrimination: float = _DEFAULT_MIN_A,
    hard_threshold: float = _DEFAULT_HARD,
    easy_threshold: float = _DEFAULT_EASY,
) -> IRTResult:
    """Fit 2PL in case-ID order and display cases in the first run's order."""
    display_case_ids = [item.case_id for item in runs[0].results] if runs else []
    if display_case_ids != sorted(display_case_ids):
        # Seeded item jitter and the gradients depend on the order of the columns.
        runs = [
            replace(runs[0], results=sorted(runs[0].results, key=lambda item: item.case_id)),
            *runs[1:],
        ]
    names, case_ids, matrix, notes = response_matrix(runs, response=response)
    result = fit_2pl(
        matrix,
        case_ids=case_ids,
        model_names=names,
        seed=seed,
        iterations=iterations,
        learning_rate=learning_rate,
        prior_l2=prior_l2,
        min_discrimination=min_discrimination,
        hard_threshold=hard_threshold,
        easy_threshold=easy_threshold,
    )
    by_case = {item.case_id: item for item in result.cases}
    return replace(
        result,
        cases=[by_case[case_id] for case_id in display_case_ids],
        details=[*notes, *result.details],
    )


def irt_to_dict(result: IRTResult) -> dict[str, object]:
    """JSON-ready 2PL fit."""
    return {
        "iterations": result.iterations,
        "seed": result.seed,
        "learning_rate": result.learning_rate,
        "prior_l2": result.prior_l2,
        "min_discrimination": result.min_discrimination,
        "hard_threshold": result.hard_threshold,
        "easy_threshold": result.easy_threshold,
        "abilities": [
            {"model": item.model, "theta": item.theta, "rank": item.rank}
            for item in result.abilities
        ],
        "cases": [
            {
                "case_id": item.case_id,
                "a": item.a,
                "b": item.b,
                "low_discrimination": item.low_discrimination,
                "very_hard": item.very_hard,
                "very_easy": item.very_easy,
            }
            for item in result.cases
        ],
        "details": list(result.details),
    }


def format_irt(result: IRTResult) -> str:
    """Ability table, case table, and JSON. Ends with a newline."""
    lines = [
        "irt",
        f"iterations={result.iterations}",
        f"seed={result.seed}",
        "",
    ]
    if _UNINFORMATIVE_ABILITY in result.details:
        lines.append("abilities=uninformative")
    lines.extend(
        [
            "| rank | model | theta |",
            "| ---: | --- | ---: |",
        ]
    )
    theta_places = _column_places([ability.theta for ability in result.abilities])
    for ability in result.abilities:
        lines.append(
            f"| {ability.rank} | {ability.model} | {_fmt_at(ability.theta, theta_places)} |"
        )
    lines.extend(
        [
            "",
            "| case | a | b | flags |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    # Each column keeps the digits that put every value on the same side of
    # its flag threshold as the stored flag.
    a_places = max(
        (_decision_places(case.a, result.min_discrimination) for case in result.cases),
        default=6,
    )
    b_places = max(
        (
            max(
                _decision_places(case.b, result.hard_threshold),
                _decision_places(case.b, result.easy_threshold),
            )
            for case in result.cases
        ),
        default=6,
    )
    for case in result.cases:
        lines.append(
            f"| {case.case_id} | {_fmt_at(case.a, a_places)} | "
            f"{_fmt_at(case.b, b_places)} | {_flags(case)} |"
        )
    if result.details:
        lines.extend(["", "details:"])
        lines.extend(f"- {note}" for note in result.details)
    lines.extend(["", json.dumps(irt_to_dict(result), indent=2), ""])
    return "\n".join(lines)


def _flags(item: CaseIRT) -> str:
    flags: list[str] = []
    if item.low_discrimination:
        flags.append("low_discrimination")
    if item.very_hard:
        flags.append("very_hard")
    if item.very_easy:
        flags.append("very_easy")
    if not flags:
        return "-"
    return ",".join(flags)


def _sigmoid(value: float) -> float:
    if value >= _LOGIT_CLIP:
        return 1.0
    if value <= -_LOGIT_CLIP:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _checked_matrix(
    matrix: Sequence[Sequence[float | Decimal]],
    case_ids: Sequence[str],
    model_names: Sequence[str],
) -> list[list[float | Decimal]]:
    if len(matrix) != len(model_names):
        raise ValueError("matrix must have one row per model")
    if not case_ids:
        raise ValueError("IRT needs at least one case")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("case ids must be unique")
    if not model_names:
        raise ValueError("IRT needs at least one model")
    rows: list[list[float | Decimal]] = []
    # Decimal.from_float(x) whose shortest spelling differs is that float.
    # Spelling it would rank the decimal above or below x. An exact spelling
    # such as Decimal("0.25") must not spell a different gap float either.
    flat = [value for row in matrix for value in row]
    decimal_units = any(uses_decimal_spelling(value) for value in flat)
    spelling = SpellingGroup(flat) if decimal_units else None
    width = len(case_ids)
    for row in matrix:
        if len(row) != width:
            raise ValueError("every matrix row must have one entry per case")
        values: list[float | Decimal] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                raise ValueError("matrix entries must be finite numbers in [0, 1]")
            if not is_finite_number(value) or value < 0.0 or value > 1.0:
                raise ValueError("matrix entries must be finite numbers in [0, 1]")
            values.append(spelling.unit(value) if spelling is not None else float(value))
        rows.append(values)
    return rows


def _case_result(item: object, label: str, index: int) -> CaseResult:
    if not isinstance(item, dict):
        raise ValueError(f"{label}: results[{index}] must be an object")
    try:
        case_id = item["case_id"]
        score = item["score"]
        passed = item["passed"]
    except KeyError as exc:
        raise ValueError(f"{label}: results[{index}] is missing {exc.args[0]}") from exc
    if not isinstance(case_id, str):
        raise ValueError(f"{label}: results[{index}].case_id must be a string")
    score_label = f"{label}: results[{index}].score"
    decimal_units = _optional_bool(item, "score_decimal", label, index)
    binary_units = _optional_bool(item, "score_binary64", label, index)
    if decimal_units and binary_units:
        raise ValueError(f"{score_label} has conflicting numeric units")
    if decimal_units:
        if isinstance(score, bool) or not isinstance(score, (int, float, Decimal)):
            raise ValueError(f"{score_label} must be a finite number")
        score = (
            decimal_from_json_number(score.source)
            if isinstance(score, _ReportFloat)
            else decimal_spelling(score)
        )
    score_value: float | Decimal
    if binary_units:
        score_value = _require_finite(
            float(score) if isinstance(score, Decimal) else score, score_label
        )
    else:
        score_value = _report_score(score, score_label, preserve_fractional=True)
    if not isinstance(passed, bool):
        raise ValueError(f"{label}: results[{index}].passed must be a boolean")
    output = item.get("output", "")
    if not isinstance(output, str):
        raise ValueError(f"{label}: results[{index}].output must be a string")
    raw_scores = item.get("scores", {})
    if not isinstance(raw_scores, dict):
        raise ValueError(f"{label}: results[{index}].scores must be an object")
    scores: dict[str, float] = {}
    for key, value in raw_scores.items():
        if not isinstance(key, str):
            raise ValueError(f"{label}: results[{index}].scores must map strings to numbers")
        floor = EXACT_PASS_FLOOR if key in EXACT_KINDS else GRADED_MEAN_FLOOR
        scores[key] = _report_score(value, f"{label}: results[{index}].scores", floor=floor)
    latency_ms = _case_latency(
        item.get("latency_ms", 0.0),
        f"{label}: results[{index}].latency_ms",
        binary64=_optional_bool(item, "latency_ms_binary64", label, index),
    )
    error = item.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError(f"{label}: results[{index}].error must be a string or null")
    raw_tags = item.get("tags", [])
    if not isinstance(raw_tags, list) or not all(isinstance(tag, str) for tag in raw_tags):
        raise ValueError(f"{label}: results[{index}].tags must be a list of strings")
    sample_scores = _optional_numbers(item, "sample_scores", label, index)
    judge_scores = _optional_judge_scores(item, label, index)
    sample_outputs = _optional_strings(item, "sample_outputs", label, index)
    n_samples = _optional_samples(item, label, index)
    _check_sample_consistency(item, label, index, n_samples, sample_scores, sample_outputs)
    return CaseResult(
        case_id=case_id,
        output=output,
        scores=scores,
        score=score_value,
        passed=passed,
        latency_ms=latency_ms,
        error=error,
        tags=list(raw_tags),
        prompt_tokens=_optional_count(item, "prompt_tokens", label, index),
        completion_tokens=_optional_count(item, "completion_tokens", label, index),
        total_tokens=_optional_count(item, "total_tokens", label, index),
        cached=_optional_bool(item, "cached", label, index),
        sample_scores=sample_scores,
        sample_outputs=sample_outputs,
        score_sd=_optional_float(item, "score_sd", label, index),
        n_samples=n_samples,
        judge_scores=judge_scores,
        _exact_sample_scores=tuple(_component_number(value) for value in item["sample_scores"])
        if sample_scores
        else (),
        _exact_judge_scores=tuple(_component_number(entry[1]) for entry in item["judge_scores"])
        if judge_scores
        else (),
        input_length=_optional_count(item, "input_length", label, index)
        if "input_length" in item
        else None,
    )


def _case_latency(value: object, label: str, *, binary64: bool = False) -> int | float | Decimal:
    if binary64:
        return _require_finite(value, label)
    if isinstance(value, _ReportFloat):
        try:
            value = value.case_latency_number()
        except InvalidOperation as exc:
            raise ValueError(f"{label} must be a finite number") from exc
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, Decimal) and value.is_finite():
        return _bounded_places(value, label)
    return _require_finite(value, label)


def _parse_cost(raw: object, label: str) -> CostEstimate | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: cost must be an object or null")
    model = raw.get("model")
    if not isinstance(model, str):
        raise ValueError(f"{label}: cost.model must be a string")
    usd_raw = raw.get("usd")
    usd: float | Decimal | None = None
    exact_usd = None
    if usd_raw is not None:
        try:
            if isinstance(usd_raw, _ReportFloat):
                exact_usd = decimal_from_json_number(usd_raw.source)
            elif isinstance(usd_raw, (int, Decimal)) and not isinstance(usd_raw, bool):
                exact_usd = Decimal(usd_raw)
        except InvalidOperation as exc:
            raise ValueError(f"{label}: cost.usd must be a finite number") from exc
        if exact_usd is not None and exact_usd.is_finite():
            _bounded_places(exact_usd, f"{label}: cost.usd")
        if exact_usd is None:
            usd = _require_finite(usd_raw, f"{label}: cost.usd")
        elif not exact_usd.is_finite():
            raise ValueError(f"{label}: cost.usd must be a finite number")
        else:
            rounded = float(exact_usd)
            usd = rounded if math.isfinite(rounded) else exact_usd
            if isinstance(usd, float) and exact_usd == Decimal(str(usd)):
                exact_usd = None
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"{label}: cost.note must be a string or null")
    return CostEstimate(model=model, usd=usd, note=note, exact_usd=exact_usd)


def _optional_count(item: dict[Any, Any], key: str, label: str, index: int) -> int:
    if key not in item:
        return 0
    value = item[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label}: results[{index}].{key} must be a non-negative integer")
    return int(value)


def _optional_bool(item: dict[Any, Any], key: str, label: str, index: int) -> bool:
    if key not in item:
        return False
    value = item[key]
    if not isinstance(value, bool):
        raise ValueError(f"{label}: results[{index}].{key} must be a boolean")
    return value


def _optional_float(item: dict[Any, Any], key: str, label: str, index: int) -> float:
    if key not in item:
        return 0.0
    return _require_finite(item[key], f"{label}: results[{index}].{key}")


def _optional_numbers(item: dict[Any, Any], key: str, label: str, index: int) -> list[float]:
    if key not in item:
        return []
    value = item[key]
    if not isinstance(value, list):
        raise ValueError(f"{label}: results[{index}].{key} must be a list of numbers")
    return [_report_score(entry, f"{label}: results[{index}].{key}") for entry in value]


def _optional_strings(item: dict[Any, Any], key: str, label: str, index: int) -> list[str]:
    if key not in item:
        return []
    value = item[key]
    if not isinstance(value, list) or not all(isinstance(entry, str) for entry in value):
        raise ValueError(f"{label}: results[{index}].{key} must be a list of strings")
    return list(value)


def _optional_judge_scores(
    item: dict[Any, Any],
    label: str,
    index: int,
) -> tuple[tuple[str, float], ...]:
    if "judge_scores" not in item or item["judge_scores"] is None:
        return ()
    raw = item["judge_scores"]
    if not isinstance(raw, list):
        raise ValueError(f"{label}: results[{index}].judge_scores must be a list of pairs")
    parsed: list[tuple[str, float]] = []
    for entry in raw:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or isinstance(entry[1], bool)
            or not isinstance(entry[1], (int, float, Decimal))
        ):
            raise ValueError(
                f"{label}: results[{index}].judge_scores entries must be [label, score]"
            )
        parsed.append(
            (entry[0], _report_score(entry[1], f"{label}: results[{index}].judge_scores"))
        )
    return tuple(parsed)


def _optional_samples(item: dict[Any, Any], label: str, index: int) -> int:
    if "n_samples" not in item:
        return 1
    value = item["n_samples"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label}: results[{index}].n_samples must be an integer >= 1")
    return int(value)


def _check_sample_consistency(
    item: dict[Any, Any],
    label: str,
    index: int,
    n_samples: int,
    sample_scores: list[float],
    sample_outputs: list[str],
) -> None:
    """Require sample lists to match ``n_samples`` when multi-sample data is claimed.

    Older single-sample reports may store ``n_samples: 1`` with empty
    ``sample_scores`` / ``sample_outputs`` lists; that shape still loads.
    """
    has_scores = "sample_scores" in item
    has_outputs = "sample_outputs" in item
    if n_samples > 1 and not has_scores and not has_outputs:
        raise ValueError(
            f"{label}: results[{index}].n_samples is {n_samples} but sample_scores "
            "and sample_outputs are missing"
        )
    if n_samples > 1:
        if has_scores and len(sample_scores) != n_samples:
            raise ValueError(
                f"{label}: results[{index}].sample_scores length {len(sample_scores)} "
                f"does not match n_samples {n_samples}"
            )
        if has_outputs and len(sample_outputs) != n_samples:
            raise ValueError(
                f"{label}: results[{index}].sample_outputs length {len(sample_outputs)} "
                f"does not match n_samples {n_samples}"
            )
        return
    if sample_scores and len(sample_scores) != 1:
        raise ValueError(
            f"{label}: results[{index}].sample_scores length {len(sample_scores)} "
            f"does not match n_samples {n_samples}"
        )
    if sample_outputs and len(sample_outputs) != 1:
        raise ValueError(
            f"{label}: results[{index}].sample_outputs length {len(sample_outputs)} "
            f"does not match n_samples {n_samples}"
        )


def _require_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        # A JSON integer longer than the float range is not a finite score.
        # ``float`` raises OverflowError instead of returning infinity.
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


@overload
def _report_score(
    value: object,
    label: str,
    *,
    floor: float = GRADED_MEAN_FLOOR,
    preserve_fractional: Literal[False] = False,
) -> float: ...


@overload
def _report_score(
    value: object,
    label: str,
    *,
    floor: float = GRADED_MEAN_FLOOR,
    preserve_fractional: Literal[True],
) -> float | Decimal: ...


def _report_score(
    value: object,
    label: str,
    *,
    floor: float = GRADED_MEAN_FLOOR,
    preserve_fractional: bool = False,
) -> float | Decimal:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be a finite number")
        rounded = float(value)
        if not math.isfinite(rounded):
            raise ValueError(f"{label} must be a finite number")
        if preserve_fractional:
            return _bounded_places(value, label)
        if rounded == floor and value < Decimal(str(floor)):
            return math.nextafter(rounded, -math.inf)
        if value != rounded and value == value.to_integral_value():
            return int(value)
        return rounded
    rounded = _require_finite(value, label)
    if isinstance(value, int):
        return value
    if isinstance(value, _ReportFloat):
        exact = _component_number(value)
        if isinstance(exact, Decimal):
            # Preserve the public floor projection while retaining other
            # source digits on case scores used for strict comparisons.
            if rounded == floor and exact < Decimal(str(floor)):
                return math.nextafter(rounded, -math.inf)
            if exact == exact.to_integral_value():
                return int(exact)
            if preserve_fractional:
                return _bounded_places(exact, label)
    return rounded


def _component_number(value: int | float | Decimal) -> float | Decimal:
    """Keep the source digits of a validated report component."""
    if isinstance(value, _ReportFloat):
        try:
            exact = decimal_from_json_number(value.source)
        except InvalidOperation:
            # A finite rounded score can have an exponent below Decimal's range.
            return float(value)
        if exact != Decimal(str(value)):
            return exact
        # Fine-grained integer spellings can coincide with the shortest
        # scientific notation of a binary float even when digits were lost.
        # Keep source precision when its decimal unit is at most a float step.
        # Coarse, round-tripping scientific spellings retain legacy float units.
        exponent = exact.as_tuple().exponent
        if isinstance(exponent, int) and exact == exact.to_integral_value() and exact != value:
            if exponent <= 0 or Decimal((0, (1,), exponent)) <= Decimal.from_float(math.ulp(value)):
                return exact
        return float(value)
    return value


def _bounded_places(number: Decimal, label: str) -> Decimal:
    """Refuse a decimal whose exact fraction needs a ``10**places`` denominator.

    ``1e-9999999`` is ten characters, but exact score and latency arithmetic
    on it takes minutes. Round 73 applies the same bound to model replies.
    """
    if too_many_places(number):
        raise ValueError(f"{label} has more than {MAX_DECIMAL_PLACES} decimal places")
    return number


def _check_int(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")


def _finite_number(label: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _positive(label: str, value: float) -> float:
    number = _finite_number(label, value)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def _non_negative(label: str, value: float) -> float:
    number = _finite_number(label, value)
    if number < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return number
