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
from statistics import variance as sample_variance

from promptregress._numeric import fraction_to_float, linear_percentile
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
_DIFF_SCALE_EXPONENT = 256
_WILCOXON_EXACT_MAX_N = 20
_CI_METHODS = {"percentile", "bca"}
_STANDARD_NORMAL = NormalDist()
_DECIMAL_NORMAL_LIMIT = 8
_SQRT_TWO_PI = Decimal("2.50662827463100050241576528481104525300698674060993831662992357634229365")
_EFFECT_SMALL = 0.2
_EFFECT_MEDIUM = 0.5
_EFFECT_LARGE = 0.8


class StatsError(ValueError):
    """Baseline and candidate runs cannot be paired."""


def paired_bootstrap_ci(
    diffs: Sequence[float],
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


def wilcoxon_signed_rank(diffs: Sequence[float]) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Returns ``(W, p)``. ``W`` is the sum of the ranks of the positive
    differences after zeros are dropped. Ties in absolute value take midranks.

    For ``n <= 20`` non-zero differences the p-value is exact: the null
    distribution of the rank sum is enumerated by dynamic programming over
    subsets of the ranks. For larger ``n`` the p-value is a normal
    approximation with continuity correction and the usual tie correction
    ``sum(t^3 - t) / 48``. All-zero input returns ``(0.0, 1.0)``.
    """
    values = _finite_values(diffs, "diffs")
    return _wilcoxon_nonzero([item for item in values if abs(item) > _TIE_EPS])


def _wilcoxon_nonzero(nonzero: list[float]) -> tuple[float, float]:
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


def paired_ttest(diffs: Sequence[float]) -> tuple[float, float, float]:
    """Two-sided paired t-test on ``diffs``.

    Returns ``(t, df, p)``. ``p`` is the two-sided tail of Student's t with
    ``n - 1`` degrees of freedom, computed from the regularised incomplete
    beta function. ``n < 2`` returns ``(0.0, 0.0, 1.0)``. Zero-variance
    diffs that are identically zero return ``t = 0``, ``p = 1``; non-zero
    constant diffs return an infinite ``t`` and ``p = 0``.
    """
    values, scale = _scaled_finite_diffs(diffs)
    mean, variance = _paired_moments(values, scaled=scale != 1.0)
    return _ttest_from_moments(len(values), mean, variance, _TIE_EPS * scale)


def _ttest_from_moments(
    n: int, mean: float, variance: float, tie_eps: float
) -> tuple[float, float, float]:
    if n < 2:
        return (0.0, 0.0, 1.0)
    df = float(n - 1)
    if variance <= 0.0:
        if abs(mean) <= tie_eps:
            return (0.0, df, 1.0)
        t_stat = math.copysign(math.inf, mean)
        return (t_stat, df, 0.0)
    se = math.sqrt(variance / n)
    t_stat = mean / se
    p_value = _student_t_two_sided_p(t_stat, df)
    return (t_stat, df, p_value)


def cohens_dz(diffs: Sequence[float]) -> float:
    """Cohen's ``d_z`` for paired diffs: mean divided by the sample standard deviation.

    ``n < 2`` returns ``0.0``. Zero variance with a zero mean returns ``0.0``;
    a non-zero constant mean returns signed infinity.
    """
    values, scale = _scaled_finite_diffs(diffs)
    mean, variance = _paired_moments(values, scaled=scale != 1.0)
    return _dz_from_moments(mean, variance, _TIE_EPS * scale)


def _paired_moments(values: list[float], *, scaled: bool = False) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return (0.0, 0.0)
    if scaled:
        return (exact_mean(values), sample_variance(values))
    mean = sum(values) / n
    sum_sq = sum((item - mean) ** 2 for item in values)
    return (mean, sum_sq / (n - 1))


def _dz_from_moments(mean: float, variance: float, tie_eps: float) -> float:
    if variance <= 0.0:
        if abs(mean) <= tie_eps:
            return 0.0
        return math.copysign(math.inf, mean)
    return mean / math.sqrt(variance)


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
    try:
        stat = (abs(b - c) - 1) ** 2 / n
    except OverflowError:
        # The chi-square tail rounds to zero long before the statistic overflows.
        return 0.0
    return math.erfc(math.sqrt(stat / 2.0))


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

    For very large finite scores, the hypothesis tests use scaled differences.
    If a paired difference overflows, the mean and interval use exact
    differences of the original scores. An out-of-range result in score
    units, including a row's raw difference, is represented by signed infinity.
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
    for result in baseline.results:
        other = candidate_map[result.case_id]
        raw_diff = other.score - result.score
        if abs(raw_diff) <= _TIE_EPS:
            diff = 0.0
            outcome: Outcome = "tie"
        elif raw_diff > 0:
            diff = raw_diff
            outcome = "win"
        else:
            diff = raw_diff
            outcome = "loss"
        tags = _row_tags(result, other)
        rows.append(
            PairedRow(
                case_id=result.case_id,
                baseline_output=result.output,
                candidate_output=other.output,
                baseline_score=result.score,
                candidate_score=other.score,
                diff=diff,
                baseline_passed=result.passed,
                candidate_passed=other.passed,
                outcome=outcome,
                tags=tags,
            )
        )
    diffs, scale = _comparison_diffs(rows)
    test_diffs = _finite_values(diffs, "diffs")
    mean_diff, ci_low, ci_high, details = _score_summary(
        rows, diffs, scale, n_boot=n_boot, seed=seed, alpha=alpha, method=ci_method
    )
    discordant_b = sum(1 for row in rows if row.baseline_passed and not row.candidate_passed)
    discordant_c = sum(1 for row in rows if row.candidate_passed and not row.baseline_passed)
    wins, losses, ties = _outcome_counts(rows)
    # Pairing already applied the tie band in the original score units.
    wilcoxon_stat, wilcoxon_p = _wilcoxon_nonzero([diff for diff in test_diffs if diff != 0.0])
    mean, variance = _paired_moments(test_diffs, scaled=scale != 1.0)
    tie_eps = _TIE_EPS * scale
    ttest_stat, ttest_df, ttest_p = _ttest_from_moments(len(diffs), mean, variance, tie_eps)
    dz = _dz_from_moments(mean, variance, tie_eps)
    slices = _slice_summaries(rows, n_boot=n_boot, seed=seed, alpha=alpha, method=ci_method)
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


def _comparison_diffs(rows: Sequence[PairedRow]) -> tuple[list[float], float]:
    diffs = [row.diff for row in rows]
    scale = _diff_scale(max(map(abs, diffs), default=0.0))
    if scale == 1.0:
        return sorted(diffs, reverse=True), scale

    # Two finite binary64 scores can differ by up to twice the largest float.
    # Scaling by a power of two leaves room for sums, squares, and cubes
    # while keeping every difference above the tie threshold in range.
    diffs = [
        row.candidate_score * scale - row.baseline_score * scale
        if math.isinf(row.diff)
        else row.diff * scale
        for row in rows
    ]
    return sorted(diffs, reverse=True), scale


def _diff_scale(peak: float) -> float:
    if peak <= 2.0**_DIFF_SCALE_EXPONENT:
        return 1.0
    exponent = 1025 if math.isinf(peak) else math.frexp(peak)[1]
    return math.ldexp(1.0, _DIFF_SCALE_EXPONENT - exponent)


def _scaled_finite_diffs(diffs: Sequence[float]) -> tuple[list[float], float]:
    values = _finite_values(diffs, "diffs")
    scale = _diff_scale(max(map(abs, values), default=0.0))
    if scale != 1.0:
        values = [value * scale for value in values]
    return values, scale


def _score_summary(
    rows: Sequence[PairedRow],
    diffs: list[float],
    scale: float,
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
) -> tuple[float, float, float, list[str]]:
    if scale != 1.0 and any(math.isinf(row.diff) for row in rows):
        # Subtracting even in scaled floats can erase the residual between
        # opposite oversized differences. Keep the original scores exact.
        exact_diffs = sorted(
            (
                Fraction(row.candidate_score) - Fraction(row.baseline_score)
                if row.diff != 0.0
                else Fraction(0)
                for row in rows
            ),
            reverse=True,
        )
        low, high, notes = _mean_confidence_interval(
            exact_diffs, n_boot=n_boot, seed=seed, alpha=alpha, method=method
        )
        return fraction_to_float(exact_mean(exact_diffs)), low, high, notes

    low, high, notes = _mean_confidence_interval(
        diffs, n_boot=n_boot, seed=seed, alpha=alpha, method=method, scale=scale
    )
    if not diffs:
        return 0.0, low, high, notes
    return exact_mean(diffs) / scale, low, high, notes


def _judge_agreements(baseline: RunResult, candidate: RunResult) -> tuple[JudgeAgreement, ...]:
    found: list[JudgeAgreement] = []
    for side, run in (("baseline", baseline), ("candidate", candidate)):
        agreement = judge_agreement_for_run(run, side)
        if agreement is not None:
            found.append(agreement)
    return tuple(found)


def _mean_confidence_interval(
    values: list[float] | list[Fraction],
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
    *,
    scale: float = 1.0,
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
    ratios = [value.as_integer_ratio() for value in values]
    denominator = max(divisor for _, divisor in ratios)
    units = [numerator * (denominator // divisor) for numerator, divisor in ratios]
    width = len(units)
    rng = random.Random(seed)
    totals = sorted(sum(units[rng.randrange(width)] for _ in units) for _ in range(n_boot))
    if method == "bca":
        adjusted, fallback = _bca_percentiles(units, totals, tail)
        if adjusted is None:
            notes.append(f"BCa fell back to percentile: {fallback}.")
        else:
            low_prob, high_prob = adjusted
    divisor = width * denominator * Fraction(scale)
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
    z0 = _STANDARD_NORMAL.inv_cdf(float(proportion))
    # Keep the nominal tail exact. float(tail) is subnormal for alpha near
    # 1e-320, and that rounding can push a positive endpoint down to zero.
    z_lo = _inverse_normal_cdf(tail)
    if max(abs(z0), abs(z_lo)) <= _DECIMAL_NORMAL_LIMIT:
        adjusted = _decimal_bca_percentiles(proportion, tail, moment_ratio, z0, z_lo)
    else:
        acceleration = math.sqrt(abs(moment_ratio)) / 6.0
        if moment_ratio < 0:
            acceleration = -acceleration
        low = _bca_adjusted_alpha(z0, acceleration, z_lo)
        # Normal quantiles are symmetric, even when float(1 - tail) is 1.0.
        high = _bca_adjusted_alpha(z0, acceleration, -z_lo)
        adjusted = None if low is None or high is None else (low, high)
    if adjusted is None or adjusted[0] > adjusted[1]:
        return None, "degenerate acceleration mapping"
    return adjusted, ""


def _decimal_bca_percentiles(
    proportion: Fraction, tail: Fraction, moment_ratio: Fraction, z0_guess: float, z_lo_guess: float
) -> tuple[Fraction, Fraction] | None:
    # A binary64 rank can change the sign when interpolation cancels two
    # opposite-signed resample means. Carry extra digits through the mapping.
    with localcontext(Context(prec=64)):
        z0 = _decimal_normal_quantile(proportion, z0_guess)
        z_lo = _decimal_normal_quantile(tail, z_lo_guess)
        ratio = _as_decimal(moment_ratio)
        acceleration = abs(ratio).sqrt().copy_sign(ratio) / 6
        adjusted = []
        for z_crit in (z_lo, -z_lo):
            numer = z0 + z_crit
            denom = 1 - acceleration * numer
            if not denom:
                return None
            z = z0 + numer / denom
            if abs(z) <= _DECIMAL_NORMAL_LIMIT:
                adjusted_tail = Fraction(_decimal_normal_cdf(-abs(z)))
            else:
                adjusted_tail = _normal_tail_fraction(float(abs(z)))
            adjusted.append(1 - adjusted_tail if z > 0 else adjusted_tail)
        return adjusted[0], adjusted[1]


def _as_decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _decimal_normal_quantile(probability: Fraction, guess: float) -> Decimal:
    target = _as_decimal(probability)
    z = Decimal(guess)
    # Starting with the binary64 quantile, Newton steps recover the extra digits.
    for _ in range(3):
        z -= (_decimal_normal_cdf(z) - target) * _SQRT_TWO_PI * (z * z / 2).exp()
    return z


def _decimal_normal_cdf(z: Decimal) -> Decimal:
    # Integrate the Taylor series of exp(-t**2 / 2) from 0 to z.
    # At |z| <= 8 the intermediate terms leave ample precision in 64 digits.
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


def _bca_adjusted_alpha(z0: float, acceleration: float, z_crit: float) -> Fraction | None:
    numer = z0 + z_crit
    denom = 1.0 - acceleration * numer
    if denom == 0.0 or not math.isfinite(denom):
        return None
    z = z0 + numer / denom
    if math.isnan(z):
        return None
    tail = _normal_tail_fraction(abs(z))
    return 1 - tail if z > 0 else tail


def _normal_tail_fraction(z: float) -> Fraction:
    """Return the lower tail at -z for nonnegative z, before interpolation."""
    if z < 37.0:
        return Fraction(_norm_cdf(-z))

    # Use the asymptotic Mills ratio before erfc loses precision in the
    # subnormal range. At z >= 37 the omitted term is below float precision.
    inverse_square = (1.0 / z) ** 2
    term = correction = 1.0
    for k in range(1, 8):
        term *= -(2 * k - 1) * inverse_square
        correction += term
    log_tail = -0.5 * z * z - math.log(z) - 0.5 * math.log(2 * math.pi) + math.log(correction)

    # Exponentiate a quarter of the log and restore the power in rational
    # arithmetic. This retains tails whose interpolated endpoint can still
    # be representable, even with the largest floats and resample counts.
    return Fraction(math.exp(log_tail / 4.0)) ** 4


def _bias_correction_proportion(totals: list[int], total: int) -> Fraction:
    """Share of resample totals below the observed total, with a half-count on ties.

    A raw ``#{θ* < θ̂} / B`` is pulled away from 1/2 when many replicates land
    on the sample mean, which is common for small discrete score diffs. Counting
    ties as half keeps z0 near 0 on symmetric data.
    """
    n_less = bisect_left(totals, total)
    n_at_most = bisect_right(totals, total, lo=n_less)
    return Fraction(n_less + n_at_most, 2 * len(totals))


def _signed_rank_values(values: list[float]) -> list[float]:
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


def _wilcoxon_normal_p(ranks: list[float], w_plus: float, values: list[float]) -> float:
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
    x = df / (df + t_stat * t_stat)
    return _regularised_incomplete_beta(x, df / 2.0, 0.5)


def _regularised_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta I_x(a, b) via a continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("incomplete beta parameters must be positive")
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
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


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _finite_values(diffs: Sequence[float], label: str) -> list[float]:
    values = [float(item) for item in diffs]
    if any(math.isnan(item) or math.isinf(item) for item in values):
        raise ValueError(f"{label} must be finite")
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
    n_boot: int,
    seed: int,
    alpha: float,
    method: str,
) -> list[SliceSummary]:
    grouped: dict[str, list[PairedRow]] = defaultdict(list)
    for row in rows:
        for tag in row.tags:
            grouped[tag].append(row)
    slices: list[SliceSummary] = []
    for tag in sorted(grouped):
        group = grouped[tag]
        diffs, scale = _comparison_diffs(group)
        mean_diff, ci_low, ci_high, _notes = _score_summary(
            group, diffs, scale, n_boot=n_boot, seed=seed, alpha=alpha, method=method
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
