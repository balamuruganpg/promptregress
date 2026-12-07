"""Regressions from the round-32 verification report."""

import math
import sys
from pathlib import Path

import pytest

from promptregress.cli import main
from promptregress.models import CaseResult, RunResult
from promptregress.stats import compare_runs, paired_bootstrap_ci, paired_ttest

INT_DIGIT_LIMIT = getattr(sys, "get_int_max_str_digits", lambda: 0)()


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "probe",
        name,
        [CaseResult(str(index), "", {}, score, True, 0.0) for index, score in enumerate(scores)],
    )


@pytest.mark.parametrize(("second_diff", "expected_t"), [(0.0, 1.0), (8e307, 9.0)])
def test_paired_ttest_matches_comparison_for_large_finite_diffs(
    second_diff: float, expected_t: float
) -> None:
    diffs = [1e308, second_diff]
    report = compare_runs(_run("baseline", [0.0, 0.0]), _run("candidate", diffs), n_boot=10)

    result = paired_ttest(diffs)
    assert result == (report.ttest_stat, report.ttest_df, report.ttest_p)
    expected_p = 2.0 * math.atan(1.0 / expected_t) / math.pi
    assert result == pytest.approx((expected_t, 1.0, expected_p))
    assert result == pytest.approx(paired_ttest([diff / 1e308 for diff in diffs]))


@pytest.mark.parametrize("method", ["percentile", "bca"])
@pytest.mark.parametrize("diff", [1e308, -1e308, 1.0])
def test_comparison_interval_stays_at_constant_observed_diff(method: str, diff: float) -> None:
    diffs = [diff] * 59
    report = compare_runs(
        _run("baseline", [0.0] * len(diffs)), _run("candidate", diffs), n_boot=10, ci_method=method
    )

    assert (report.ci_low, report.ci_high) == (diff, diff)
    assert report.mean_diff == diff
    assert paired_bootstrap_ci(diffs, n_boot=10, method=method) == (diff, diff)


@pytest.mark.skipif(not INT_DIGIT_LIMIT, reason="integer digit limit is disabled")
@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ("extra: !!omap\n    - detail: DIGITS", "field 'detail' in 'extra'"),
        ("extra: !!set\n    ? DIGITS", "mapping key in field 'extra'"),
        ("extra:\n    detail: DIGITS", "field 'detail' in 'extra'"),
    ],
)
def test_matrix_reports_field_path_for_oversized_yaml_integer(
    extra: str, field: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        '{"name":"probe","cases":[{"id":"x","input":"x","reference":"x"}]}', encoding="utf-8"
    )
    matrix = tmp_path / "matrix.yaml"
    config = (
        'a:\n  provider: echo\n  template: "{input}"\n'
        f"  {extra}\n"
        'b: {provider: echo, template: "{input}"}\n'
    )
    args = ["matrix", str(suite), str(matrix)]

    matrix.write_text(config.replace("DIGITS", "9" * (INT_DIGIT_LIMIT + 1)), encoding="utf-8")
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"error: {matrix}:5: invalid YAML {field}:")
    assert "Exceeds the limit" in captured.err

    matrix.write_text(config.replace("DIGITS", "9" * INT_DIGIT_LIMIT), encoding="utf-8")
    assert main(args) == 0
