"""Paired bootstrap intervals, hypothesis tests, and run comparison."""

import math
import random
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from statistics import NormalDist
from statistics import mean as exact_mean

from promptregress._numeric import (
    binary_units,
    fraction_to_float,
    linear_percentile,
    paired_score_fractions,
)
from promptregress.calibration import judge_agreement_for_run
from promptregress.models import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    CaseResult,
    Comparison,
    JudgeAgreement,
    Outcome,
    PairedRow,
    RunResult,
    SliceSummary,
)

_TIE_EPS = 1e-12
_WILCOXON_EXACT_MAX_N = 20
_CI_METHODS = {"percentile", "bca"}
_STANDARD_NORMAL = NormalDist()
_SQRT_TWO_PI = Decimal("2.50662827463100050241576528481104525300698674060993831662992357634229365")
_NORMAL_CONTEXT = Context(prec=64)
_EFFECT_SMALL = 0.2
_EFFECT_MEDIUM = 0.5
_EFFECT_LARGE = 0.8


class StatsError(ValueError):
    """Baseline and candidate runs cannot be paired."""


def paired_bootstrap_ci(
    diffs: Sequence[float | Decimal | Fraction],
    n_boot: int = 2000,
    seed: int = 13,
    alpha: float = 0.05,
    *,
    method: str = "percentile",
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean of ``diffs``.

    Resamples case-level differences with replacement using ``random.Random(seed)``
    and returns the ``alpha/2`` and ``1 - alpha/2`` interval endpoints.

    ``method='percentile'`` (default) uses linear interpolation at rank
    ``p/100 * (n_boot - 1)``, the same rule as NumPy's legacy linear
    percentile. ``method='bca'`` is the bias-corrected and accelerated
    interval with a jackknife acceleration estimate. Constant diffs, ``n < 3``,
    and a degenerate jackknife or bias correction fall back to the percentile
    interval. An empty ``diffs`` returns ``(0.0, 0.0)``.
    """
    low, high, _notes = _mean_confidence_interval(
        _finite_values(diffs, "diffs"), n_boot=n_boot, seed=seed, alpha=alpha, method=method
    )
    return (low, high)


def wilcoxon_signed_rank(diffs: Sequence[float | Decimal | Fraction]) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Returns ``(W, p)``. ``W`` is the sum of the ranks of the positive
    differences after zeros are dropped. Ties in absolute value take midranks.

    For ``n <= 20`` non-zero differences the p-value is exact: the null
    distribution of the rank sum is enumerated by dynamic programming over
    subsets of the ranks. For larger ``n`` the p-value is a normal
    approximation with continuity correction and the usual tie correction
    ``sum(t^3 - t) / 48``. All-zero input returns ``(0.0, 1.0)``.
    """
    units, _ = binary_units(_finite_values(diffs, "diffs"))
    return _wilcoxon_nonzero([item for item in units if item])


def _wilcoxon_nonzero(nonzero: Sequence[float]) -> tuple[float, float]:
    n = len(nonzero)
    if n == 0:
        return (0.0, 1.0)
    ranks = _signed_rank_values(nonzero)
    w_plus = sum(rank for rank, value in zip(ranks, nonzero, strict=True) if value > 0)
    if n <= _WILCOXON_EXACT_MAX_N:
        p_value = _wilcoxon_exact_p(ranks, w_plus)
    else:
        p_value = _wilcoxon_normal_p(ranks, w_plus, nonzero)
    return (w_plus, p_value)


def paired_ttest(diffs: Sequence[float | Decimal | Fraction]) -> tuple[float, float, float]:
    """Two-sided paired t-test on ``diffs``.

    Returns ``(t, df, p)``. ``p`` is the two-sided tail of Student's t with
    ``n - 1`` degrees of freedom, computed from the regularised incomplete
    beta function. ``n < 2`` returns ``(0.0, 0.0, 1.0)``. Zero-variance
    diffs that are identically zero return ``t = 0``, ``p = 1``; non-zero
    constant diffs return an infinite ``t`` and ``p = 0``.
    """
    values = _finite_values(diffs, "diffs")
    units, _ = binary_units(values)
    t_stat, _ = _paired_effects(units)
    return _ttest_from_stat(len(values), t_stat)


def _ttest_from_stat(n: int, t_stat: float) -> tuple[float, float, float]:
    if n < 2:
        return (0.0, 0.0, 1.0)
    df = float(n - 1)
    return (t_stat, df, _student_t_two_sided_p(t_stat, df))


def cohens_dz(diffs: Sequence[float | Decimal | Fraction]) -> float:
    """Cohen's ``d_z`` for paired diffs: mean divided by the sample standard deviation.

    ``n < 2`` returns ``0.0``. Zero variance with a zero mean returns ``0.0``;
    a non-zero constant mean returns signed infinity.
    """
    units, _ = binary_units(_finite_values(diffs, "diffs"))
    _, dz = _paired_effects(units)
    return dz


def _paired_effects(units: list[int]) -> tuple[float, float]:
    """Compute the t statistic and Cohen's dz from exact paired moments."""
    n = len(units)
    if n < 2:
        return (0.0, 0.0)
    total = sum(units)
    variance_numerator = n * sum(value * value for value in units) - total * total
    if not variance_numerator:
        if total == 0:
            return (0.0, 0.0)
        effect = math.inf if total > 0 else -math.inf
        return (effect, effect)
    # The common unit cancels. Take the square root before rounding to float
    # so a representable effect can survive an unrepresentable variance.
    with localcontext(Context(prec=40)):
        t_stat = Decimal(total) * (Decimal(n - 1) / Decimal(variance_numerator)).sqrt()
        dz = t_stat / Decimal(n).sqrt()
    return (float(t_stat), float(dz))


def effect_size_label(dz: float) -> str:
    """Plain-language magnitude for |d_z| using Cohen's 0.2 / 0.5 / 0.8 cuts.

    ``|d| < 0.2`` is negligible, ``< 0.5`` small, ``< 0.8`` medium, otherwise
    large. Non-finite values (zero-variance non-zero diffs) are large.
    """
    if not math.isfinite(dz):
        return "large"
    magnitude = abs(dz)
    if magnitude < _EFFECT_SMALL:
        return "negligible"
    if magnitude < _EFFECT_MEDIUM:
        return "small"
    if magnitude < _EFFECT_LARGE:
        return "medium"
    return "large"


def mcnemar_p_value(b: int, c: int) -> float:
    """Two-sided p-value for McNemar's test.

    ``b`` is the number of cases the baseline passed and the candidate failed.
    ``c`` is the number the baseline failed and the candidate passed.

    When ``b + c < 25`` the p-value is the exact two-sided binomial test of
    ``X ~ Binomial(b + c, 0.5)``: ``min(1, 2 * P(X <= min(b, c)))``. When
    ``b == c`` the p-value is 1.

    Otherwise the p-value is the chi-square test with continuity correction,

        chi2 = (|b - c| - 1)^2 / (b + c)

    and survival ``math.erfc(sqrt(chi2 / 2))`` for chi-square with 1 degree
    of freedom.
    """
    if (
        isinstance(b, bool)
        or isinstance(c, bool)
        or not isinstance(b, int)
        or not isinstance(c, int)
    ):
        raise TypeError("b and c must be integers")
    if b < 0 or c < 0:
        raise ValueError("b and c must be non-negative")
    if b == c:
        return 1.0
    n = b + c
    if n < 25:
        tail = min(b, c)
        total = sum(math.comb(n, index) for index in range(tail + 1))
        return min(1.0, 2.0 * total / float(2**n))
    numerator = (abs(b - c) - 1) ** 2
    try:
        stat = numerator / n
    except OverflowError:
        # The chi-square tail rounds to zero long before the statistic overflows.
        return 0.0
    if stat < 1400.0:
        return math.erfc(math.sqrt(stat / 2.0))
    # Round the two-sided probability only once near binary64 underflow.
    with localcontext(_NORMAL_CONTEXT):
        z = (Decimal(numerator) / Decimal(n)).sqrt()
        return float(2 * _decimal_normal_tail(z))


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    *,
    ci_method: str = "percentile",
) -> Comparison:
    """Pair cases by id and summarize the candidate-minus-baseline score diff.

    Raises ``StatsError`` when either run repeats a case id or the two id
    sets differ. Per-case rows follow baseline order. The seeded bootstrap
    samples differences in descending score order. A score difference
    within ``1e-12`` is a tie and is stored as ``0.0``. Wins are higher
    candidate scores. McNemar's test uses pass/fail flips, not score ties.

    Wilcoxon, the paired t-test, and Cohen's ``d_z`` are computed on the
    same diffs and stored on the result. They do not change the gate, which
    still reads the bootstrap interval. ``ci_method`` is ``'percentile'`` or
    ``'bca'``. Cases that carry tags produce one :class:`SliceSummary` per
    distinct tag.

    When a run stored an ``llm_judge`` ensemble, that side is added to
    ``judge_agreement`` (baseline first, then candidate). The case score is
    already the mean of the judges. The agreement summary does not change
    the diffs or the gate.

    Statistics use exact differences of the original scores after applying
    the tie band. Every case is read in one set of score units chosen from
    all the scores in both runs, so equal cases get equal differences. Rows
    store the difference rounded to a float. An out-of-range result in score
    units, including a row's difference, is signed infinity.
    """
    if ci_method not in _CI_METHODS:
        raise ValueError("ci_method must be 'percentile' or 'bca'")
    baseline_map = _index_results(baseline, "baseline")
    candidate_map = _index_results(candidate, "candidate")
    if set(baseline_map) != set(candidate_map):
        missing_from_candidate = sorted(set(baseline_map) - set(candidate_map))
        missing_from_baseline = sorted(set(candidate_map) - set(baseline_map))
        raise StatsError(
            "Baseline and candidate case ids do not match: "
            f"missing from candidate {missing_from_candidate}, "
            f"missing from baseline {missing_from_baseline}"
        )
    rows: list[PairedRow] = []
    diffs: list[Fraction] = []
    pairs = [(result, candidate_map[result.case_id]) for result in baseline.results]
    for result, other in pairs:
        if not math.isfinite(result.score) or not math.isfinite(other.score):
            raise ValueError("diffs must be finite")
    # One score alignment for the whole comparison, as the matrix uses. Per
    # pair, a float beside a decimal nearer its shortest spelling reads as that
    # spelling while Decimal.from_float of the same float does not, so equal
    # cases in one comparison could get opposite outcomes.
    score_units = paired_score_fractions([(result.score, other.score) for result, other in pairs])
    for (result, other), (base_score, cand_score) in zip(pairs, score_units, strict=True):
        raw_diff = cand_score - base_score
        if abs(raw_diff) <= _TIE_EPS:
            raw_diff = Fraction()
            outcome: Outcome = "tie"
        elif raw_diff > 0:
            outcome = "win"
        else:
            outcome = "loss"
        diffs.append(raw_diff)
        tags = _row_tags(result, other)
        rows.append(
            PairedRow(
                case_id=result.case_id,
                baseline_output=result.output,
                candidate_output=other.output,
                baseline_score=result.score,
                candidate_score=other.score,
                diff=fraction_to_float(raw_diff),
                baseline_passed=result.passed,
                candidate_passed=other.passed,
                outcome=outcome,
                tags=tags,
            )
        )
    mean_diff, ci_low, ci_high, details = _score_summary(
        diffs, n_boot=n_boot, seed=seed, alpha=alpha, method=ci_method
    )
    discordant_b = sum(1 for row in rows if row.baseline_passed and not row.candidate_passed)
    discordant_c = sum(1 for row in rows if row.candidate_passed and not row.baseline_passed)
    wins, losses, ties = _outcome_counts(rows)
    # Pairing already applied the tie band in the original score units.
    units, _ = binary_units(diffs)
    wilcoxon_stat, wilcoxon_p = _wilcoxon_nonzero([unit for unit in units if unit])
    t_stat, dz = _paired_effects(units)
    ttest_stat, ttest_df, ttest_p = _ttest_from_stat(len(diffs), t_stat)
    slices = _slice_summaries(rows, diffs, n_boot=n_boot, seed=seed, alpha=alpha, method=ci_method)
    return Comparison(
        baseline=baseline,
        candidate=candidate,
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        mcnemar_p=mcnemar_p_value(discordant_b, discordant_c),
        wins=wins,
        losses=losses,
        ties=ties,
        per_case=rows,
        mcnemar_b=discordant_b,
        mcnemar_c=discordant_c,
        alpha=float(alpha),
        ci_method=ci_method,
        wilcoxon_stat=wilcoxon_stat,
        wilcoxon_p=wilcoxon_p,
        ttest_stat=ttest_stat,
        ttest_df=ttest_df,
        ttest_p=ttest_p,
        cohens_dz=dz,
        effect_size_label=effect_size_label(dz),
        slices=slices,
        details=details,
        judge_agreement=_judge_agreements(baseline, candidate),
        n_boot=n_boot,
        seed=seed,
    )


def _score_summary(
    diffs: list[Fraction],
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
) -> tuple[float, float, float, list[str]]:
    low, high, notes = _mean_confidence_interval(
        sorted(diffs, reverse=True), n_boot=n_boot, seed=seed, alpha=alpha, method=method
    )
    if not diffs:
        return 0.0, low, high, notes
    return fraction_to_float(exact_mean(diffs)), low, high, notes


def _judge_agreements(baseline: RunResult, candidate: RunResult) -> tuple[JudgeAgreement, ...]:
    found: list[JudgeAgreement] = []
    for side, run in (("baseline", baseline), ("candidate", candidate)):
        agreement = judge_agreement_for_run(run, side)
        if agreement is not None:
            found.append(agreement)
    return tuple(found)


def _mean_confidence_interval(
    values: Sequence[float | Fraction],
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
) -> tuple[float, float, list[str]]:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be an integer >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    alpha_value = float(alpha)
    if not 0.0 <= alpha_value < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    if method not in _CI_METHODS:
        raise ValueError("method must be 'percentile' or 'bca'")
    if not values:
        return (0.0, 0.0, [])
    notes: list[str] = []
    # Interpret the nominal alpha as a decimal setting and keep both tails exact.
    tail = Fraction(str(alpha_value)) / 2
    low_prob = tail
    high_prob = 1 - tail
    # Keep resample totals in common binary units so dividing by the sample
    # size and interpolating the endpoints take only one final rounding.
    units, denominator = binary_units(values)
    width = len(units)
    rng = random.Random(seed)
    totals = sorted(sum(units[rng.randrange(width)] for _ in units) for _ in range(n_boot))
    if method == "bca":
        adjusted, fallback = _bca_percentiles(units, totals, tail)
        if adjusted is None:
            notes.append(f"BCa fell back to percentile: {fallback}.")
        else:
            low_prob, high_prob = adjusted
    divisor = width * denominator
    return (
        linear_percentile(totals, low_prob, divisor=divisor),
        linear_percentile(totals, high_prob, divisor=divisor),
        notes,
    )


def _bca_percentiles(
    units: list[int],
    totals: list[int],
    tail: Fraction,
) -> tuple[tuple[Fraction, Fraction] | None, str]:
    n = len(units)
    if n < 3:
        return None, "n<3"

    if min(units) == max(units):
        return None, "constant diffs"

    total = sum(units)
    proportion = _bias_correction_proportion(totals, total)
    if not 0 < proportion < 1:
        return None, "degenerate bias correction"

    moment_ratio = _jackknife_moment_ratio(units, total)
    if proportion == Fraction(1, 2) and not moment_ratio:
        return (tail, 1 - tail), ""

    if not tail:
        return None, "degenerate acceleration mapping"
    adjusted = _decimal_bca_percentiles(proportion, tail, moment_ratio)
    if adjusted is None or adjusted[0] > adjusted[1]:
        return None, "degenerate acceleration mapping"
    return adjusted, ""


def _decimal_bca_percentiles(
    proportion: Fraction, tail: Fraction, moment_ratio: Fraction
) -> tuple[Fraction, Fraction] | None:
    # A binary64 rank can change the sign when interpolation cancels two
    # opposite-signed resample means. Carry extra digits through the mapping.
    with localcontext(_NORMAL_CONTEXT):
        z0 = _decimal_normal_quantile(proportion)
        z_lo = _decimal_normal_quantile(tail)
        ratio = _as_decimal(moment_ratio)
        acceleration = abs(ratio).sqrt().copy_sign(ratio) / 6
        adjusted = []
        for z_crit in (z_lo, -z_lo):
            numer = z0 + z_crit
            denom = 1 - acceleration * numer
            if not denom:
                return None
            z = z0 + numer / denom
            adjusted_tail = Fraction(_decimal_normal_tail(abs(z)))
            adjusted.append(1 - adjusted_tail if z > 0 else adjusted_tail)
        return adjusted[0], adjusted[1]


def _as_decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _decimal_normal_quantile(probability: Fraction) -> Decimal:
    tail = min(probability, 1 - probability)
    target = _as_decimal(tail)
    z = Decimal(-_inverse_normal_cdf(tail))
    # Starting with the binary64 quantile, Newton steps recover the extra digits.
    for _ in range(3):
        z += (_decimal_normal_tail(z) - target) * _SQRT_TWO_PI * (z * z / 2).exp()
    return z if probability > Fraction(1, 2) else -z


def _decimal_normal_tail(z: Decimal) -> Decimal:
    """Return the standard-normal probability below -z for nonnegative z."""
    if z < 8:
        return _decimal_normal_cdf(-z)
    if z >= 64:
        # No such tail can affect a binary64 endpoint, even when multiplied
        # by the largest possible resample rank and score range.
        return Decimal(0)

    # Laplace's continued fraction for the Mills ratio:
    # tail(z) / pdf(z) = 1 / (z + 1 / (z + 2 / (z + ...))).
    denominator = z
    for order in range(256, 0, -1):
        denominator = z + order / denominator
    return (-z * z / 2).exp() / (_SQRT_TWO_PI * denominator)


def _decimal_normal_cdf(z: Decimal) -> Decimal:
    # Integrate the Taylor series of exp(-t**2 / 2) from 0 to z.
    # At |z| < 8 the intermediate terms leave ample precision in 64 digits.
    integral = term = z
    exponent = -z * z / 2
    order = 1
    while True:
        term *= exponent / order
        updated = integral + term / (2 * order + 1)
        if updated == integral:
            return Decimal("0.5") + integral / _SQRT_TWO_PI
        integral = updated
        order += 1


def _inverse_normal_cdf(probability: Fraction) -> float:
    """Standard-normal quantile of an exact probability in ``(0, 1)``.

    A normal float has a full 53-bit significand, so it is passed to
    ``NormalDist``. A subnormal float, or a probability that underflows to
    zero, does not. Those tails stay exact: the logarithm is taken from the
    rational value and the quantile is the AS 241 far-tail approximation.
    """
    approx = float(probability)
    if approx != 0.0 and math.ldexp(abs(approx), 1022) >= 1.0:
        return _STANDARD_NORMAL.inv_cdf(approx)
    return _far_tail_normal_quantile(_ln_fraction(probability))


def _ln_fraction(value: Fraction) -> float:
    """Natural log of a positive rational.

    The leading 53 bits determine the float logarithm. Discarding the rest
    changes it by at most half an ulp, which is below the quantile spacing.
    """
    numerator, numerator_shift = _leading_significand(value.numerator)
    denominator, denominator_shift = _leading_significand(value.denominator)
    return math.log(numerator / denominator) + (numerator_shift - denominator_shift) * math.log(2.0)


def _leading_significand(magnitude: int) -> tuple[float, int]:
    bits = magnitude.bit_length()
    shift = max(0, bits - 53)
    return float(magnitude >> shift), shift


def _far_tail_normal_quantile(log_probability: float) -> float:
    """AS 241 lower-tail quantile from ``log(p)``, for ``sqrt(-log p) > 5``.

    Wichura, M.J. (1988). Algorithm AS 241. Applied Statistics 37 (3).
    Every subnormal probability is in this branch (``r`` is about 26 or more).
    """
    reduced = math.sqrt(-log_probability) - 5.0
    if reduced < 0.0:
        approx = math.exp(log_probability)
        if 0.0 < approx < 1.0:
            return _STANDARD_NORMAL.inv_cdf(approx)
    # Hash sum: 47.52583_31754_92896_71629
    num = (
        (
            (
                (
                    (
                        (2.01033_43992_92288_13265e-7 * reduced + 2.71155_55687_43487_57815e-5)
                        * reduced
                        + 1.24266_09473_88078_43860e-3
                    )
                    * reduced
                    + 2.65321_89526_57612_30930e-2
                )
                * reduced
                + 2.96560_57182_85048_91230e-1
            )
            * reduced
            + 1.78482_65399_17291_33580e0
        )
        * reduced
        + 5.46378_49111_64114_36990e0
    ) * reduced + 6.65790_46435_01103_77720e0
    den = (
        (
            (
                (
                    (
                        (2.04426_31033_89939_78564e-15 * reduced + 1.42151_17583_16445_88870e-7)
                        * reduced
                        + 1.84631_83175_10054_68180e-5
                    )
                    * reduced
                    + 7.86869_13114_56132_59100e-4
                )
                * reduced
                + 1.48753_61290_85061_48525e-2
            )
            * reduced
            + 1.36929_88092_27358_05310e-1
        )
        * reduced
        + 5.99832_20655_58879_37690e-1
    ) * reduced + 1.0
    return -(num / den)


def _jackknife_moment_ratio(units: list[int], total: int) -> Fraction:
    # For a mean, each jackknife deviation is proportional to x_i - mean.
    # The common factor cancels. Keep the signed square of the moment ratio
    # exact until it is converted to the precision used for the normal mapping.
    n = len(units)
    deviations = [n * item - total for item in units]
    sum_sq = sum(item**2 for item in deviations)
    sum_cubed = sum(item**3 for item in deviations)
    return Fraction(sum_cubed * abs(sum_cubed), sum_sq**3)


def _bias_correction_proportion(totals: list[int], total: int) -> Fraction:
    """Share of resample totals below the observed total, with a half-count on ties.

    A raw ``#{θ* < θ̂} / B`` is pulled away from 1/2 when many replicates land
    on the sample mean, which is common for small discrete score diffs. Counting
    ties as half keeps z0 near 0 on symmetric data.
    """
    n_less = bisect_left(totals, total)
    n_at_most = bisect_right(totals, total, lo=n_less)
    return Fraction(n_less + n_at_most, 2 * len(totals))


def _signed_rank_values(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: abs(values[index]))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        magnitude = abs(values[order[index]])
        while end < len(order) and abs(values[order[end]]) == magnitude:
            end += 1
        midrank = 0.5 * ((index + 1) + end)
        for position in range(index, end):
            ranks[order[position]] = midrank
        index = end
    return ranks


def _wilcoxon_exact_p(ranks: list[float], w_plus: float) -> float:
    scaled_ranks = [int(round(rank * 2.0)) for rank in ranks]
    observed = int(round(w_plus * 2.0))
    total = sum(scaled_ranks)
    ways = [0] * (total + 1)
    ways[0] = 1
    running = 0
    for rank in scaled_ranks:
        running += rank
        for score in range(running, rank - 1, -1):
            ways[score] += ways[score - rank]
    assignments = 1 << len(ranks)
    mu = total / 2.0
    deviation = abs(observed - mu)
    extreme = 0
    for score, count in enumerate(ways):
        if abs(score - mu) + 1e-12 >= deviation:
            extreme += count
    return min(1.0, extreme / assignments)


def _wilcoxon_normal_p(ranks: list[float], w_plus: float, values: Sequence[float]) -> float:
    n = len(values)
    mu = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    for tie_size in Counter(abs(item) for item in values).values():
        if tie_size > 1:
            variance -= (tie_size**3 - tie_size) / 48.0
    if variance <= 0.0:
        return 1.0 if abs(w_plus - mu) <= _TIE_EPS else 0.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(variance)
    if z <= 0.0:
        return 1.0
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def _student_t_two_sided_p(t_stat: float, df: float) -> float:
    if df <= 0.0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    if df == 1.0:
        # Student's t with one degree of freedom is Cauchy. Its far tail
        # decays as 1 / |t|, so the squared beta argument can underflow first.
        magnitude = abs(t_stat)
        if magnitude <= 1.0:
            return 1.0 - 2.0 * math.atan(magnitude) / math.pi
        return 2.0 * math.atan2(1.0, magnitude) / math.pi
    ratio = abs(t_stat) / math.sqrt(df)
    a = df / 2.0
    if ratio <= 1.0:
        # The complementary beta argument retains the distance from 1 when
        # df / (df + t*t) would already have rounded to 1. Use it only on
        # the near-one side of the beta switch to preserve small p-values too.
        squared = ratio * ratio
        complement = squared / (1.0 + squared)
        if complement < 1.5 / (a + 2.5):
            return 1.0 - _regularised_incomplete_beta(complement, 0.5, a)
        return _regularised_incomplete_beta(1.0 / (1.0 + squared), a, 0.5)
    inverse = 1.0 / ratio
    squared = inverse * inverse
    return _regularised_incomplete_beta(squared / (1.0 + squared), a, 0.5)


def _regularised_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta I_x(a, b) via a continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("incomplete beta parameters must be positive")
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float, max_iter: int = 200, epsilon: float = 3e-14) -> float:
    """Lentz continued fraction for the incomplete beta (Numerical Recipes)."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            return h
    return h


def _finite_values(diffs: Sequence[float | Decimal | Fraction], label: str) -> list[Fraction]:
    values: list[Fraction] = []
    for item in diffs:
        try:
            rounded = float(item)
        except OverflowError as exc:
            raise ValueError(f"{label} must be finite") from exc
        if not math.isfinite(rounded):
            raise ValueError(f"{label} must be finite")
        values.append(Fraction(item))
    return values


def _index_results(run: RunResult, label: str) -> dict[str, CaseResult]:
    found: dict[str, CaseResult] = {}
    for result in run.results:
        if result.case_id in found:
            raise StatsError(f"Duplicate case id in {label} results: {result.case_id}")
        found[result.case_id] = result
    return found


def _row_tags(baseline: CaseResult, candidate: CaseResult) -> list[str]:
    source = baseline.tags if baseline.tags else candidate.tags
    seen: set[str] = set()
    tags: list[str] = []
    for tag in source:
        if not tag or tag in seen:
            continue
        seen.add(tag)
        tags.append(tag)
    return tags


def _outcome_counts(rows: Sequence[PairedRow]) -> tuple[int, int, int]:
    wins = sum(1 for row in rows if row.outcome == "win")
    losses = sum(1 for row in rows if row.outcome == "loss")
    ties = sum(1 for row in rows if row.outcome == "tie")
    return wins, losses, ties


def _slice_summaries(
    rows: Sequence[PairedRow],
    diffs: Sequence[Fraction],
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
) -> list[SliceSummary]:
    grouped: dict[str, list[tuple[PairedRow, Fraction]]] = defaultdict(list)
    for row, diff in zip(rows, diffs, strict=True):
        for tag in row.tags:
            grouped[tag].append((row, diff))
    slices: list[SliceSummary] = []
    for tag in sorted(grouped):
        group, group_diffs = zip(*grouped[tag], strict=True)
        mean_diff, ci_low, ci_high, _notes = _score_summary(
            list(group_diffs), n_boot=n_boot, seed=seed, alpha=alpha, method=method
        )
        wins, losses, ties = _outcome_counts(group)
        slices.append(
            SliceSummary(
                tag=tag,
                n=len(group),
                mean_diff=mean_diff,
                ci_low=ci_low,
                ci_high=ci_high,
                wins=wins,
                losses=losses,
                ties=ties,
            )
        )
    return slices
