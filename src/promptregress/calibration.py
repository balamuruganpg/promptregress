"""Judge calibration and two bias audits. All of this is stdlib.

``calibrate`` compares judge scores with human scores: Pearson, Spearman,
MAE, and Cohen's kappa on a pass/fail cut. ``position_bias_audit`` presents
each pair in both orders. ``verbosity_bias`` correlates the length gap with
the judge's preference on the given order only, so position is not swapped
in that audit.

Simplifications, stated here so the numbers are not read as more than they are:

- Pearson and Spearman are undefined (``None``) when a side has no variance
  or there are fewer than two rows. They are not imputed as 0.
- Spearman uses midranks and then Pearson on those ranks. The
  ``1 - 6 sum(d^2) / (n (n^2 - 1))`` shortcut is not used, because it is
  wrong when ranks tie.
- A score at or above ``threshold`` is a pass. Kappa's chance term is the
  product of the marginal pass rates. When chance agreement is already 1,
  kappa is 1 if the raters fully agree and ``None`` otherwise.
- The position-bias flag is ``flip_rate >= 0.5``. It is a descriptive cut,
  not a hypothesis test. A flip is a change in which output wins when the
  order is swapped, including a side versus a tie.
- Verbosity preference is ``+1`` for the first output, ``-1`` for the
  second, and ``0`` for a tie. The reported correlation is Pearson.
- Ensemble agreement (see :func:`judge_agreement_for_run`) reports the mean
  pairwise absolute score difference and Fleiss' kappa on pass/fail. The
  pass cut is the graded floor (0.5). It is Fleiss' kappa, not Cohen's.
"""

import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from statistics import mean
from typing import TypeVar

from promptregress._numeric import (
    MAX_DECIMAL_PLACES,
    aligned_decimals,
    binary_gap_float,
    decimal_from_json_number,
    decimal_spelling,
    exact_decimal_number,
    fraction_to_float,
    too_many_places,
)
from promptregress.conformal import (
    ConformalResult,
    _alpha,
    calibrate_threshold,
    conformal_to_dict,
    format_conformal,
)
from promptregress.gate import _fmt_precise
from promptregress.loading import (
    DuplicateJSONKeyError,
    _dumps_with_decimals,
    loads_strict_json,
    strip_utf8_bom_text,
)
from promptregress.models import AssertionSpec, Case, JudgeAgreement, RunResult
from promptregress.providers import Provider
from promptregress.scorers import (
    GRADED_MEAN_FLOOR,
    ScoringContext,
    _score_at_pass_floor,
    _score_fraction,
    score_case,
)

# A judge score at or above this is a pass for Fleiss' kappa. It is the same
# cut the graded pass rule uses for a case mean. It is not a second threshold.
JUDGE_PASS_THRESHOLD = GRADED_MEAN_FLOOR

JUDGE_AGREEMENT_DEFINITION = (
    "mean_pairwise_abs is the mean, across cases, of the mean absolute "
    "difference between every pair of judge scores on that case. "
    "fleiss_kappa is Fleiss' kappa on pass/fail: a judge passes when its "
    "score is >= pass_threshold (the graded pass cut, 0.5). It is undefined "
    "when chance agreement is 1 and the judges are not in full agreement. "
    "per_judge_mean is each judge's mean score on the included cases. "
    "The case score is the unweighted mean of the judge scores. "
    "This does not change the gate."
)

JudgeFn = Callable[[str, str], str]
_LeftScore = TypeVar("_LeftScore", bound=float | Decimal)
_RightScore = TypeVar("_RightScore", bound=float | Decimal)


@dataclass(frozen=True)
class CalibrationReport:
    """Agreement between judge scores and human scores on the same rows.

    ``conformal`` is the split-conformal false-pass threshold at
    ``conformal_alpha`` when that argument was set on :func:`calibrate`.
    Gold pass/fail for that fit uses the same ``threshold`` cut as kappa.
    """

    n: int
    pearson: float | None
    spearman: float | None
    mae: float | Decimal
    threshold: float | Decimal
    kappa: float | None
    raw_agreement: float
    both_pass: int
    judge_only: int
    human_only: int
    both_fail: int
    judge_scores: list[float | Decimal]
    human_scores: list[float | Decimal]
    notes: list[str]
    conformal: ConformalResult | None = None


@dataclass(frozen=True)
class PositionBiasAudit:
    """Order-swap audit for a pairwise judge.

    ``flip_rate`` is ``n_flips / n_pairs``. ``first_position_win_rate`` counts
    presentations where the first slot wins, over both orders (ties are not
    first-position wins). ``flagged`` is true when ``flip_rate`` is at least
    ``flag_flip_rate`` (default 0.5).
    """

    n_pairs: int
    n_flips: int
    flip_rate: float
    first_position_wins: int
    first_position_win_rate: float
    flagged: bool
    flag_flip_rate: float


@dataclass(frozen=True)
class VerbosityBias:
    """Pearson correlation of length gap and judge preference.

    ``length_diffs`` is ``len(output_a) - len(output_b)``. ``preferences`` is
    ``+1`` when the judge picks A, ``-1`` when it picks B, and ``0`` for a
    tie. A positive correlation means longer outputs are preferred.
    ``correlation`` is ``None`` when either side has no variance.
    """

    n_pairs: int
    correlation: float | None
    length_diffs: list[float]
    preferences: list[float]


@dataclass(frozen=True)
class CalibrationExample:
    """One JSONL row for ``promptregress calibrate``."""

    input: str
    output: str
    human_score: float | Decimal
    reference: str | None = None
    example_id: str = ""


def pearson(left: Sequence[float | Decimal], right: Sequence[float | Decimal]) -> float | None:
    """Pearson correlation, or ``None`` if it is undefined."""
    xs, ys = _pair(left, right, "scores", bounded=True)
    n = len(xs)
    if n < 2:
        return None
    # The units of each series and the common factor n cancel in the ratio.
    centered_x = _centered_units(xs)
    centered_y = _centered_units(ys)
    sum_x = sum(value * value for value in centered_x)
    sum_y = sum(value * value for value in centered_y)
    if not sum_x or not sum_y:
        return None
    cross = sum(a * b for a, b in zip(centered_x, centered_y, strict=True))
    context = Context(prec=34)
    squared = context.divide(Decimal(cross * cross), Decimal(sum_x * sum_y))
    magnitude = float(context.sqrt(squared))
    return -magnitude if cross < 0 else magnitude


def _centered_units(values: Sequence[float | Decimal]) -> list[int]:
    prepared = [_calibration_number(value) for value in values]
    ratios = [value.as_integer_ratio() for value in _calibration_units(prepared)]
    denominator = math.lcm(*(divisor for _, divisor in ratios))
    units = [numerator * (denominator // divisor) for numerator, divisor in ratios]
    total = sum(units)
    return [len(units) * value - total for value in units]


def _calibration_number(value: float | Decimal) -> float | Decimal:
    """Preserve large float operands consistently, independent of row errors."""
    if isinstance(value, float) and abs(value) > sys.float_info.max / 2:
        return Decimal.from_float(value)
    return value


def _calibration_units(values: Sequence[float | Decimal]) -> list[Decimal]:
    """:func:`aligned_decimals`, keeping a large float on its binary value.

    :func:`_calibration_number` reads a float above half the float range as
    ``Decimal.from_float``, whatever the other rows hold. A group on decimal
    spellings reads ``Decimal.from_float(x)`` of a short float as ``x``'s
    spelling, which would put that large operand back on ``Decimal(str(x))``
    and change its units with the other rows. Smaller values follow the
    group, so ``Decimal.from_float(0.1)`` stays the same score as ``0.1``.
    """
    units = aligned_decimals(values)
    return [
        value if isinstance(value, Decimal) and _large_binary(value) else unit
        for value, unit in zip(values, units, strict=True)
    ]


def _large_binary(value: Decimal) -> bool:
    gap = binary_gap_float(value)
    return gap is not None and abs(gap) > sys.float_info.max / 2


def _mean_absolute_error(
    left: Sequence[float | Decimal], right: Sequence[float | Decimal]
) -> float | Decimal:
    # Use the same numbers as the published rows, regardless of input spelling.
    # A float and Decimal.from_float of that float are one number, so they
    # contribute nothing. Decimal(str(x)) stays on its own spelling.
    total = Fraction()
    for left_score, right_score in zip(left, right, strict=True):
        left_unit, right_unit = _calibration_units((left_score, right_score))
        total += abs(Fraction(left_unit) - Fraction(right_unit))
    average = total / len(left)
    try:
        return exact_decimal_number(average)
    except ValueError:
        rounded = fraction_to_float(average)
        if math.ulp(0.0) <= average <= sys.float_info.max:
            return rounded
        return Context(prec=34).divide(Decimal(average.numerator), Decimal(average.denominator))


def spearman(left: Sequence[float | Decimal], right: Sequence[float | Decimal]) -> float | None:
    """Spearman rank correlation with midranks, or ``None`` if undefined."""
    xs, ys = _pair(left, right, "scores")
    return pearson(_average_ranks(xs), _average_ranks(ys))


def cohens_kappa(
    judge_labels: Sequence[int], human_labels: Sequence[int]
) -> tuple[float | None, float]:
    """Cohen's kappa and raw agreement for binary labels in ``{0, 1}``.

    Returns ``(kappa, raw_agreement)``. ``kappa`` is ``None`` when the
    chance agreement is 1 and the raters are not in full agreement.
    """
    judge_bin, human_bin = _binary_pair(judge_labels, human_labels)
    both_pass, judge_only, human_only, both_fail = _confusion(judge_bin, human_bin)
    return _kappa_from_counts(both_pass, judge_only, human_only, both_fail)


def calibrate(
    judge_scores: Sequence[float | Decimal],
    human_scores: Sequence[float | Decimal],
    *,
    threshold: float | Decimal = 0.5,
    notes: Sequence[str] = (),
    conformal_alpha: float | Decimal | None = None,
) -> CalibrationReport:
    """Compare judge scores with human scores.

    ``threshold`` binarises both series: a score ``>= threshold`` is a pass.
    MAE is the mean absolute error on the raw scores.

    When ``conformal_alpha`` is set, the report also carries a
    split-conformal false-pass threshold on the judge scores against the
    gold bits ``human_score >= threshold``.
    """
    judge, human = _pair(judge_scores, human_scores, "scores", bounded=True)
    if not judge:
        raise ValueError("calibrate requires at least one pair of scores")
    judge = [_calibration_number(score) for score in judge]
    human = [_calibration_number(score) for score in human]
    cut = _calibration_number(_threshold(threshold))
    judge_bin = [int(_passes_cut(score, cut)) for score in judge]
    human_bin = [int(_passes_cut(score, cut)) for score in human]
    both_pass, judge_only, human_only, both_fail = _confusion(judge_bin, human_bin)
    kappa, agreement = _kappa_from_counts(both_pass, judge_only, human_only, both_fail)
    conformal = None
    if conformal_alpha is not None:
        conformal = calibrate_threshold(judge, human_bin, conformal_alpha)
    return CalibrationReport(
        n=len(judge),
        pearson=pearson(judge, human),
        spearman=spearman(judge, human),
        mae=_mean_absolute_error(judge, human),
        threshold=cut,
        kappa=kappa,
        raw_agreement=agreement,
        both_pass=both_pass,
        judge_only=judge_only,
        human_only=human_only,
        both_fail=both_fail,
        judge_scores=judge,
        human_scores=human,
        notes=list(notes),
        conformal=conformal,
    )


def position_bias_audit(
    pairs: Sequence[tuple[str, str]],
    judge: JudgeFn,
    *,
    flag_flip_rate: float = 0.5,
) -> PositionBiasAudit:
    """Run each pair in both orders and measure order flips.

    ``judge(first, second)`` returns ``"first"``, ``"second"``, ``"tie"``,
    or the exact text of the preferred output. An always-first judge has
    flip rate 1 on distinct outputs. A judge that picks the same output in
    both orders has flip rate 0 and is not flagged.
    """
    if not math.isfinite(flag_flip_rate) or not 0.0 <= flag_flip_rate <= 1.0:
        raise ValueError("flag_flip_rate must be in [0, 1]")
    n_flips = 0
    first_wins = 0
    n_pairs = 0
    for left, right in pairs:
        if not isinstance(left, str) or not isinstance(right, str):
            raise TypeError("each pair must be two strings")
        forward = judge(left, right)
        backward = judge(right, left)
        if _winner(left, right, forward) != _winner(right, left, backward):
            n_flips += 1
        if _side(left, right, forward) == "first":
            first_wins += 1
        if _side(right, left, backward) == "first":
            first_wins += 1
        n_pairs += 1
    if n_pairs == 0:
        return PositionBiasAudit(
            n_pairs=0,
            n_flips=0,
            flip_rate=0.0,
            first_position_wins=0,
            first_position_win_rate=0.0,
            flagged=False,
            flag_flip_rate=flag_flip_rate,
        )
    flip_rate = n_flips / n_pairs
    return PositionBiasAudit(
        n_pairs=n_pairs,
        n_flips=n_flips,
        flip_rate=flip_rate,
        first_position_wins=first_wins,
        first_position_win_rate=first_wins / (2 * n_pairs),
        flagged=flip_rate >= flag_flip_rate,
        flag_flip_rate=flag_flip_rate,
    )


def verbosity_bias(pairs: Sequence[tuple[str, str]], judge: JudgeFn) -> VerbosityBias:
    """Correlate ``len(a) - len(b)`` with the judge's preference for ``a``.

    The judge is called once per pair, in the given order. Preference is
    ``+1`` / ``-1`` / ``0``. The correlation is Pearson.
    """
    length_diffs: list[float] = []
    preferences: list[float] = []
    for left, right in pairs:
        if not isinstance(left, str) or not isinstance(right, str):
            raise TypeError("each pair must be two strings")
        side = _side(left, right, judge(left, right))
        length_diffs.append(float(len(left) - len(right)))
        if side == "first":
            preferences.append(1.0)
        elif side == "second":
            preferences.append(-1.0)
        else:
            preferences.append(0.0)
    return VerbosityBias(
        n_pairs=len(length_diffs),
        correlation=pearson(length_diffs, preferences) if length_diffs else None,
        length_diffs=length_diffs,
        preferences=preferences,
    )


def parse_preference(first: str, second: str, raw: str) -> str:
    """Return ``first``, ``second``, or ``tie`` for one pairwise reply.

    Same rules as :func:`position_bias_audit`: the reply may be those words
    (or ``equal`` / ``draw`` / ``same``) or the exact text of one of the two
    outputs (including when an output has leading/trailing whitespace). A
    reply that matches after stripping both sides also counts. When both
    outputs are the same text (exact or after strip) and the reply matches
    that text, the result is ``tie``. Anything else raises ``ValueError``.
    """
    return _side(first, second, raw)


def load_calibration_jsonl(path: str | Path) -> list[CalibrationExample]:
    """Load ``{input, reference, output, human_score}`` rows.

    Blank lines are skipped. ``reference`` may be omitted or null. ``id`` is
    optional. A malformed line, including one that repeats a JSON key, raises
    :class:`ValueError` with the line number.
    """
    examples: list[CalibrationExample] = []
    # utf-8-sig (+ residual / per-line BOM strip) matches suite/pricing
    # JSONL loaders: a Windows-saved calibration file must not fail on
    # line 1 with a BOM, and concatenated chunks keep every row.
    try:
        text = strip_utf8_bom_text(Path(path).read_text(encoding="utf-8-sig"))
    except UnicodeError as exc:
        raise ValueError(f"{path}: not valid UTF-8: {exc}") from exc
    for line_number, raw in enumerate(text.split("\n"), start=1):
        if raw.strip() == "":
            continue
        try:
            payload = loads_strict_json(raw, parse_float=decimal_from_json_number)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        except RecursionError as exc:
            raise ValueError(
                f"{path}:{line_number}: invalid JSON: document is too deeply nested"
            ) from exc
        except DuplicateJSONKeyError as exc:
            # Last-wins would silently swap a ``human_score`` and move
            # kappa / MAE / the conformal cut; suite and history JSONL
            # already reject a repeated key.
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        except InvalidOperation as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON number") from exc
        examples.append(_example_from_payload(payload, path, line_number))
    if not examples:
        raise ValueError(f"{path}: no calibration rows")
    return examples


def score_with_judge(
    examples: Sequence[CalibrationExample],
    judge: Provider,
    rubric: str,
) -> tuple[list[float | Decimal], list[str]]:
    """Score each example with the ``llm_judge`` scorer.

    Judge failures stay inside that scorer: the score is 0 and the note is
    returned alongside the scores. This function does not reimplement parsing.
    """
    if not isinstance(rubric, str) or rubric.strip() == "":
        raise ValueError("rubric must be a non-empty string")
    scores: list[float | Decimal] = []
    notes: list[str] = []
    for index, example in enumerate(examples):
        case = Case(
            id=example.example_id or f"row-{index}",
            input=example.input,
            reference=example.reference,
            assertions=[AssertionSpec(kind="llm_judge", params={"rubric": rubric.strip()})],
        )
        outcome = score_case(case, example.output, context=ScoringContext(judge=judge))
        scores.append(
            outcome[1]
            if outcome._exact_score is None
            else exact_decimal_number(outcome._exact_score)
        )
        notes.extend(outcome.notes)
    return scores, notes


def calibrate_examples(
    examples: Sequence[CalibrationExample],
    judge: Provider,
    rubric: str,
    *,
    threshold: float | Decimal = 0.5,
    conformal_alpha: float | Decimal | None = None,
) -> CalibrationReport:
    """Run ``llm_judge`` on each example and calibrate against ``human_score``.

    A non-finite ``threshold`` or a ``conformal_alpha`` outside ``(0, 1)``
    raises :class:`ValueError` before the judge is called, with the same
    message :func:`calibrate` would raise after scoring every row.
    """
    _threshold(threshold)
    if conformal_alpha is not None:
        _alpha(conformal_alpha)
    judge_scores, notes = score_with_judge(examples, judge, rubric)
    human_scores = [example.human_score for example in examples]
    return calibrate(
        judge_scores,
        human_scores,
        threshold=threshold,
        notes=notes,
        conformal_alpha=conformal_alpha,
    )


def calibration_to_dict(report: CalibrationReport) -> dict[str, object]:
    """JSON-ready calibration report. Undefined correlations are ``None``."""
    payload: dict[str, object] = {
        "n": report.n,
        "pearson": _json_float(report.pearson),
        "spearman": _json_float(report.spearman),
        "mae": report.mae,
        "threshold": report.threshold,
        "kappa": _json_float(report.kappa),
        "raw_agreement": report.raw_agreement,
        "both_pass": report.both_pass,
        "judge_only": report.judge_only,
        "human_only": report.human_only,
        "both_fail": report.both_fail,
        "notes": list(report.notes),
        "rows": [
            {"human_score": human, "judge_score": judge}
            for human, judge in zip(report.human_scores, report.judge_scores, strict=True)
        ],
    }
    if report.conformal is not None:
        payload["conformal"] = conformal_to_dict(report.conformal)
    return payload


def render_calibration_json(report: CalibrationReport) -> str:
    """Render calibration metrics as strict JSON."""
    return _dumps_with_decimals(calibration_to_dict(report), indent=2, allow_nan=False) + "\n"


def format_calibration(report: CalibrationReport) -> str:
    """Human table plus a JSON document. Ends with a newline.

    Scores and thresholds retain the digits needed to reproduce the pass/fail bins.
    """
    lines = [
        "calibration",
        f"n={report.n}",
        f"pearson={_fmt_optional(report.pearson)}",
        f"spearman={_fmt_optional(report.spearman)}",
        f"mae={_fmt_precise(report.mae)}",
        f"threshold={_format_score(report.threshold)}",
        f"kappa={_fmt_optional(report.kappa)}",
        f"raw_agreement={report.raw_agreement:.6f}",
        f"both_pass={report.both_pass}",
        f"judge_only={report.judge_only}",
        f"human_only={report.human_only}",
        f"both_fail={report.both_fail}",
    ]
    if report.conformal is not None:
        lines.extend(["", *format_conformal(report.conformal)])
    lines.extend(
        [
            "",
            "| human_score | judge_score |",
            "| ---: | ---: |",
        ]
    )
    for human, judge in zip(report.human_scores, report.judge_scores, strict=True):
        lines.append(f"| {_format_score(human)} | {_format_score(judge)} |")
    if report.notes:
        lines.extend(["", "notes:"])
        lines.extend(f"- {note}" for note in report.notes)
    return "\n".join(lines) + "\n\n" + render_calibration_json(report)


def fleiss_kappa(ratings: Sequence[Sequence[int]]) -> float | None:
    """Fleiss' kappa for equal-length categorical ratings.

    Each inner sequence is one subject and holds one label per rater. Labels
    are compared with ``==``. Returns ``None`` when there are no subjects,
    fewer than two raters, or chance agreement is 1 and the raters are not
    in full agreement. Full agreement when chance is already 1 returns 1.
    """
    if not ratings:
        return None
    n_raters = len(ratings[0])
    if n_raters < 2:
        return None
    if any(len(row) != n_raters for row in ratings):
        raise ValueError("Fleiss' kappa requires the same number of raters on every case")
    categories: list[int] = []
    seen: set[int] = set()
    for row in ratings:
        for label in row:
            if label not in seen:
                seen.add(label)
                categories.append(label)
    n_cases = len(ratings)
    observed_sum = 0.0
    totals = dict.fromkeys(categories, 0)
    pair_scale = float(n_raters * (n_raters - 1))
    for row in ratings:
        counts = dict.fromkeys(categories, 0)
        for label in row:
            counts[label] += 1
            totals[label] += 1
        squared = sum(count * count for count in counts.values())
        observed_sum += (squared - n_raters) / pair_scale
    observed = observed_sum / n_cases
    total_ratings = float(n_cases * n_raters)
    chance = 0.0
    for category in categories:
        proportion = totals[category] / total_ratings
        chance += proportion * proportion
    if math.isclose(chance, 1.0, rel_tol=0.0, abs_tol=1e-12):
        if math.isclose(observed, 1.0, rel_tol=0.0, abs_tol=1e-12):
            return 1.0
        return None
    return (observed - chance) / (1.0 - chance)


def mean_pairwise_absolute(panels: Sequence[Sequence[float | Fraction]]) -> float:
    """Mean, across panels, of the mean absolute pairwise difference.

    Panel ``i`` is one case. Within a panel every unordered pair contributes
    ``|score_a - score_b|``, those values are averaged, and the per-case
    means are then averaged. Every panel must have at least two scores.
    """
    if not panels:
        raise ValueError("mean pairwise absolute disagreement requires at least one case")
    total = Fraction()
    for scores in panels:
        width = len(scores)
        if width < 2:
            raise ValueError("mean pairwise absolute disagreement requires at least two judges")
        # In sorted order each score is the larger endpoint of index pairs
        # and the smaller endpoint of width - index - 1 pairs.
        pair_total = sum(
            (
                (2 * index - width + 1) * Fraction(score)
                for index, score in enumerate(sorted(scores))
            ),
            Fraction(),
        )
        pair_count = width * (width - 1) // 2
        total += pair_total / pair_count
    return fraction_to_float(total / len(panels))


def judge_agreement_for_run(result: RunResult, side: str) -> JudgeAgreement | None:
    """Agreement of an ensemble panel on ``result``, or ``None`` if there is none.

    A case counts only when it stored at least two judge scores. The panel
    is the label tuple with the most such cases. Ties keep the first label
    tuple in result order. Other panels are excluded and named in ``notes``.
    Pass/fail for Fleiss' kappa uses :data:`JUDGE_PASS_THRESHOLD`.
    """
    groups: dict[tuple[str, ...], list[tuple[Fraction, ...]]] = {}
    order: list[tuple[str, ...]] = []
    for row in result.results:
        if len(row.judge_scores) < 2:
            continue
        labels = tuple(label for label, _score in row.judge_scores)
        if len(row._exact_judge_scores) == len(labels):
            scores = tuple(_score_fraction(score) for score in row._exact_judge_scores)
        else:
            scores = tuple(_score_fraction(score) for _label, score in row.judge_scores)
        if labels not in groups:
            order.append(labels)
            groups[labels] = []
        groups[labels].append(scores)
    if not order:
        return None
    signature = max(order, key=lambda key: (len(groups[key]), -order.index(key)))
    panels = groups[signature]
    notes: list[str] = []
    excluded = sum(len(rows) for key, rows in groups.items() if key != signature)
    if excluded:
        rendered = ", ".join(signature)
        notes.append(f"excluded {excluded} cases whose judge labels were not ({rendered})")
    binary = [
        tuple(1 if score >= JUDGE_PASS_THRESHOLD else 0 for score in panel) for panel in panels
    ]
    width = len(signature)
    per_judge = tuple(
        _score_at_pass_floor(mean(panel[index] for panel in panels)) for index in range(width)
    )
    return JudgeAgreement(
        side=side,
        config_name=result.config_name,
        n_cases=len(panels),
        n_judges=width,
        mean_pairwise_abs=mean_pairwise_absolute(panels),
        fleiss_kappa=fleiss_kappa(binary),
        pass_threshold=JUDGE_PASS_THRESHOLD,
        labels=signature,
        per_judge_mean=per_judge,
        notes=tuple(notes),
    )


def _average_ranks(values: Sequence[float | Decimal]) -> list[float]:
    decimals = _calibration_units([_calibration_number(value) for value in values])
    order = sorted(range(len(values)), key=lambda index: (decimals[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and decimals[order[end + 1]] == decimals[order[start]]:
            end += 1
        average = ((start + 1) + (end + 1)) / 2.0
        for position in range(start, end + 1):
            ranks[order[position]] = average
        start = end + 1
    return ranks


def _pair(
    left: Sequence[_LeftScore],
    right: Sequence[_RightScore],
    label: str,
    *,
    bounded: bool = False,
) -> tuple[list[_LeftScore], list[_RightScore]]:
    if len(left) != len(right):
        raise ValueError(f"{label} must have the same length")
    check = _exact_score if bounded else _finite
    xs = [check(value, label) for value in left]
    ys = [check(value, label) for value in right]
    return xs, ys


def _binary_pair(left: Sequence[int], right: Sequence[int]) -> tuple[list[int], list[int]]:
    if len(left) != len(right):
        raise ValueError("labels must have the same length")
    return [_as_bit(value, "judge label") for value in left], [
        _as_bit(value, "human label") for value in right
    ]


def _as_bit(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{label} must be 0 or 1")
    return value


def _finite(value: _LeftScore, label: str) -> _LeftScore:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{label} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not finite:
        raise ValueError(f"{label} must be a finite number")
    return value


def _exact_score(value: _LeftScore, label: str) -> _LeftScore:
    """A finite score whose exact fraction stays small enough to compute with."""
    _finite(value, label)
    if isinstance(value, Decimal) and too_many_places(value):
        # Exact MAE and correlation would build a 10**places denominator.
        raise ValueError(f"{label} has more than {MAX_DECIMAL_PLACES} decimal places")
    return value


def _threshold(value: float | Decimal) -> float | Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("threshold must be a finite number")
    return _finite(value, "threshold")


def _passes_cut(score: float | Decimal, cut: float | Decimal) -> bool:
    prepared_score = _calibration_number(score) if isinstance(score, float) else score
    prepared_cut = _calibration_number(cut) if isinstance(cut, float) else cut
    if isinstance(prepared_score, float) and isinstance(prepared_cut, float):
        return prepared_score >= prepared_cut
    left, right = _calibration_units((prepared_score, prepared_cut))
    return left >= right


def _confusion(judge_bin: Sequence[int], human_bin: Sequence[int]) -> tuple[int, int, int, int]:
    both_pass = judge_only = human_only = both_fail = 0
    for judge, human in zip(judge_bin, human_bin, strict=True):
        if judge == 1 and human == 1:
            both_pass += 1
        elif judge == 1 and human == 0:
            judge_only += 1
        elif judge == 0 and human == 1:
            human_only += 1
        else:
            both_fail += 1
    return both_pass, judge_only, human_only, both_fail


def _kappa_from_counts(
    both_pass: int,
    judge_only: int,
    human_only: int,
    both_fail: int,
) -> tuple[float | None, float]:
    n = both_pass + judge_only + human_only + both_fail
    if n == 0:
        return None, 1.0
    agreement = (both_pass + both_fail) / n
    judge_pass = (both_pass + judge_only) / n
    human_pass = (both_pass + human_only) / n
    chance = judge_pass * human_pass + (1.0 - judge_pass) * (1.0 - human_pass)
    if abs(1.0 - chance) <= 1e-15:
        if abs(agreement - 1.0) <= 1e-15:
            return 1.0, agreement
        return None, agreement
    return (agreement - chance) / (1.0 - chance), agreement


def _side(first: str, second: str, raw: str) -> str:
    if not isinstance(raw, str):
        raise TypeError("judge preference must be a string")
    token = raw.strip().casefold()
    if token in {"first", "second", "tie"}:
        return token
    # Exact text of one output (docstring contract). Check the raw reply
    # before any strip so outputs with leading/trailing whitespace still match
    # when the judge returns that exact string. Matching both sides is a tie.
    if raw == first and raw == second:
        return "tie"
    if raw == first:
        return "first"
    if raw == second:
        return "second"
    stripped = raw.strip()
    first_stripped = first.strip()
    second_stripped = second.strip()
    if stripped == first_stripped and stripped == second_stripped:
        return "tie"
    if stripped == first_stripped:
        return "first"
    if stripped == second_stripped:
        return "second"
    if token in {"equal", "draw", "same"}:
        return "tie"
    raise ValueError(
        f"judge preference {raw!r} is not 'first', 'second', 'tie', or one of the two outputs"
    )


def _winner(first: str, second: str, raw: str) -> str | None:
    side = _side(first, second, raw)
    if side == "first":
        return first
    if side == "second":
        return second
    return None


def _example_from_payload(
    payload: object, path: str | Path, line_number: int
) -> CalibrationExample:
    location = f"{path}:{line_number}"
    if not isinstance(payload, dict):
        raise ValueError(f"{location}: row must be a JSON object")
    if "input" not in payload or "output" not in payload or "human_score" not in payload:
        raise ValueError(f"{location}: row needs input, output, and human_score")
    raw_input = payload["input"]
    raw_output = payload["output"]
    if not isinstance(raw_input, str) or not isinstance(raw_output, str):
        raise ValueError(f"{location}: input and output must be strings")
    reference: str | None
    if "reference" not in payload or payload["reference"] is None:
        reference = None
    elif isinstance(payload["reference"], str):
        reference = payload["reference"]
    else:
        raise ValueError(f"{location}: reference must be a string or null")
    example_id = ""
    if "id" in payload and payload["id"] is not None:
        if not isinstance(payload["id"], str):
            raise ValueError(f"{location}: id must be a string")
        example_id = payload["id"]
    try:
        human_score = _exact_score(payload["human_score"], "human_score")
    except ValueError as exc:
        raise ValueError(f"{location}: {exc}") from exc
    return CalibrationExample(
        input=raw_input,
        output=raw_output,
        human_score=human_score,
        reference=reference,
        example_id=example_id,
    )


def _json_float(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return value


def _fmt_optional(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.6f}"


def _format_score(value: float | Decimal) -> str:
    return _fmt_precise(decimal_spelling(value))
