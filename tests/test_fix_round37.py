"""Regressions for the four statistics review findings."""

import math

import pytest

from helpers import run_with
from promptregress.stats import compare_runs, mcnemar_p_value, paired_bootstrap_ci


@pytest.mark.parametrize("x", [2**-40, 2**-39])
def test_bca_distinguishes_small_resample_differences(x: float) -> None:
    diffs = [-5 * x / 8] * 3 + [3 * x / 8]
    # The same draws on [0, 0, 0, 1] have BCa ranks selecting 0 and 0.75.
    assert paired_bootstrap_ci(diffs, n_boot=127, seed=7, alpha=0.2, method="bca") == (
        -5 * x / 8,
        x / 8,
    )


def test_bca_interpolates_positive_bounds_at_the_largest_alpha() -> None:
    diffs = [-1.866992337010736, -0.866992337010736, 1.133007662989264, 2.133007662989264]
    # At both adjusted ranks the exact interpolation lies just above zero.
    assert paired_bootstrap_ci(
        diffs, n_boot=2, seed=31, alpha=0.9999999999999999, method="bca"
    ) == (4.274152798463817e-17, 1.0312783944814565e-16)


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_comparison_preserves_the_mean_after_cancellation(method: str) -> None:
    middle, large = float(2**55), float(2**110)
    baseline_scores = [0.0, 0.0, 0.0, middle, large]
    candidate_scores = [large, middle, 1.0, 0.0, 0.0]
    tags = {str(i): ["all"] for i in range(5)}
    baseline = run_with(
        [(str(i), score, True) for i, score in enumerate(baseline_scores)], "baseline", tags=tags
    )
    candidate = run_with(
        [(str(i), score, True) for i, score in enumerate(candidate_scores)], "candidate", tags=tags
    )

    result = compare_runs(baseline, candidate, n_boot=1, seed=97, alpha=0.05, ci_method=method)
    assert [row.diff for row in result.per_case] == [large, middle, 1.0, -middle, -large]
    # Seed 97 selects each pair once, so the interval agrees with the exact mean.
    assert (result.mean_diff, result.ci_low, result.ci_high) == (0.2, 0.2, 0.2)
    (tagged,) = result.slices
    assert (tagged.mean_diff, tagged.ci_low, tagged.ci_high) == (0.2, 0.2, 0.2)


@pytest.mark.parametrize("reverse", [False, True])
def test_mcnemar_handles_arbitrary_size_counts(reverse: bool) -> None:
    unbalanced = (10**309, 0)
    assert mcnemar_p_value(*(unbalanced[::-1] if reverse else unbalanced)) == 0.0

    # Huge counts can also have a small chi-square statistic.
    balanced = (10**400 + 10**200 + 1, 10**400)
    assert mcnemar_p_value(*(balanced[::-1] if reverse else balanced)) == math.erfc(0.5)
