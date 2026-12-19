"""Regression coverage for all twelve findings in review 54."""

import json
import math
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import correlation, pstdev

import pytest

from promptregress.audit import audit_runs
from promptregress.calibration import calibrate, pearson, spearman
from promptregress.changepoint import detect_changepoint
from promptregress.cli import main
from promptregress.cluster import cluster_failures
from promptregress.history import (
    append_history,
    format_trend,
    load_history,
    make_run_record,
    render_trend_html,
    suite_points,
)
from promptregress.irt import load_run_report, run_from_dict
from promptregress.loading import load_suite
from promptregress.matrix import MatrixConfig, rank_runs
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.pareto import pareto_from_files, pareto_frontier, point_from_run
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import train
from promptregress.runner import run_suite
from promptregress.scorers import ScoringContext, score_case
from promptregress.stats import compare_runs


def _run(name: str, scores: list[float]) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(str(i), "ok", {}, score, score >= 0.5, 1) for i, score in enumerate(scores)],
    )


def test_adjacent_integer_assertion_and_suite_weights(tmp_path: Path) -> None:
    n = 2**53
    weights = {"levenshtein": n + 1, "tfidf_cosine": n}
    specs = [AssertionSpec(kind, value=value) for kind, value in zip(weights, ["b", "a"])]
    plain = Case("x", "p", None, specs)
    weighted = Case(
        "x",
        "p",
        None,
        [AssertionSpec(spec.kind, value=spec.value, weight=weights[spec.kind]) for spec in specs],
    )
    expected = (math.nextafter(0.5, 0.0), False)
    assert score_case(weighted, "a")[1:3] == expected
    assert score_case(plain, "a", weights=weights)[1:3] == expected
    path = tmp_path / "suite.json"
    for use_suite_weights in (False, True):
        assertions = [
            {"kind": spec.kind, "value": spec.value, "weight": spec.weight}
            for spec in (plain if use_suite_weights else weighted).assertions
        ]
        payload = {"name": "s", "cases": [{"id": "x", "input": "p", "assertions": assertions}]}
        if use_suite_weights:
            payload["scoring"] = {"weights": weights}
        path.write_text(json.dumps(payload), encoding="utf-8")
        run = run_suite(load_suite(path), MockProvider(default="a"), "r")
        assert (run.results[0].score, run.results[0].passed) == expected


@pytest.mark.parametrize(
    ("expected", "found", "tol", "score", "passed"),
    [
        (-(2**-54), 0.5, 0, math.nextafter(0.5, 0.0), False),
        (-sys.float_info.max / 4, sys.float_info.max, sys.float_info.max, 0.75, True),
    ],
)
def test_numeric_tolerance_exact_decay(
    expected: float, found: float, tol: float, score: float, passed: bool
) -> None:
    case = Case("x", "p", None, [AssertionSpec("numeric_tolerance", expected, params={"tol": tol})])
    result = score_case(case, repr(found))
    assert result[0]["numeric_tolerance"] == score
    assert result[1:3] == (score, passed)


@pytest.mark.parametrize("mode", ["samples", "ensemble", "sampled_ensemble"])
@pytest.mark.parametrize("second,passed", [("0.89999999999999999", False), ("0.9", True)])
def test_report_components_reproduce_exact_graded_mean(
    tmp_path: Path, mode: str, second: str, passed: bool
) -> None:
    if mode == "samples":
        case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
        provider = MockProvider(rules=[("p", ["a", "b"])], vary=True)
        judge = MockProvider(rules=[("Output: a", "0.1"), ("Output: b", second)])
        run = run_suite(
            Suite("s", [case]), provider, "r", samples=2, context=ScoringContext(judge=judge)
        )
    else:
        case = Case(
            "x",
            "p",
            None,
            [
                AssertionSpec(
                    "llm_judge",
                    params={
                        "rubric": "grade",
                        "judges": [
                            {"provider": "mock", "model": "a", "mock_default": "0.1"},
                            {"provider": "mock", "model": "b", "mock_default": second},
                        ],
                    },
                )
            ],
        )
        run = run_suite(
            Suite("s", [case]),
            MockProvider(default="ok"),
            "r",
            samples=2 if mode == "sampled_ensemble" else 1,
        )
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        row = json.loads(render_run_json(result), parse_float=Decimal)["results"][0]
        if mode == "samples":
            components = row["sample_scores"]
        else:
            components = [value for _, value in row["judge_scores"]]
        assert components == [Decimal("0.1"), Decimal(second)]
        exact_mean = sum(map(Fraction, components)) / len(components)
        assert (exact_mean >= Fraction(1, 2)) is row["passed"] is passed
        assert row["score"] == Decimal("0.5" if passed else "0.49999999999999994")
        if mode == "sampled_ensemble":
            assert sum(map(Fraction, row["sample_scores"])) / 2 == exact_mean


@pytest.mark.parametrize(
    "second,passed", [("0.9", True), ("0.89999999999999999999999999999999999999999", False)]
)
def test_repeating_sample_components_preserve_floor(second: str, passed: bool) -> None:
    case = Case(
        "x",
        "p",
        None,
        [
            AssertionSpec("llm_judge", params={"rubric": "grade"}),
            AssertionSpec("levenshtein", value="b", weight=2),
        ],
    )
    provider = MockProvider(rules=[("p", ["a", "b"])], vary=True)
    judge = MockProvider(rules=[("Output: a", "0.1"), ("Output: b", second)])
    run = run_suite(
        Suite("s", [case]), provider, "r", samples=2, context=ScoringContext(judge=judge)
    )
    for result in (run, run_from_dict(run_to_dict(run))):
        row = json.loads(render_run_json(result), parse_float=Decimal)["results"][0]
        mean = sum(map(Fraction, row["sample_scores"])) / 2
        assert (mean >= Fraction(1, 2)) is row["passed"] is passed
        assert row["score"] == Decimal("0.5" if passed else "0.49999999999999994")


@pytest.mark.parametrize("scores", [[0.0, 0.0, 2**-52], [-1e308, -1e308]])
def test_cluster_mean_is_exact_paired_drop(scores: list[float]) -> None:
    comparison = compare_runs(_run("base", [1.0] * len(scores)), _run("cand", scores), n_boot=1)
    cluster = cluster_failures(comparison.per_case, k=1)[0]
    report = json.loads(render_json(comparison, failure_clusters=[cluster]))
    assert cluster.mean_score_drop == -comparison.mean_diff
    assert report["failure_clustering"]["clusters"][0]["mean_score_drop"] == -comparison.mean_diff


@pytest.mark.parametrize("score", [0.5, 1e16])
def test_matrix_ranks_exact_means_before_name_ties(score: float) -> None:
    a, b = _run("a", [score, score]), _run("b", [score, math.nextafter(score, math.inf)])
    equal = _run("c", [score, math.nextafter(score, math.inf)])
    assert a.mean_score == b.mean_score
    ranking = rank_runs(
        [(MatrixConfig(run.config_name, "mock", "{input}"), run, "mock") for run in (a, equal, b)],
        suite_name="s",
        n_boot=1,
    )
    assert ranking.best_name == "b"
    assert [row.name for row in ranking.rows] == ["b", "c", "a"]
    assert all(row.diff_vs_best <= 0 for row in ranking.rows)


def test_audit_misfit_on_adjacent_totals() -> None:
    bits = [1] * 7 + [0]
    totals = [0.5] * 2 + [math.nextafter(0.5, 1.0)] * 6
    runs = [
        _run(str(i), [0.5 * bit, total - 0.5 * bit, 0.0, 0.0, 0.0])
        for i, (bit, total) in enumerate(zip(bits, totals, strict=True))
    ]
    row = next(case for case in audit_runs(runs).cases if case.case_id == "0")
    assert row.point_biserial == pytest.approx(correlation(bits, [0] * 2 + [1] * 6))
    assert "misfit" in row.flags


def test_risk_scale_is_population_sd_of_subnormal_features() -> None:
    u = math.ulp(0.0)
    latencies = [i * u for i in [0, 1, 2, 4] * 5]
    base = RunResult(
        "s", "b", [CaseResult(str(i), "", {}, 0.5, True, t) for i, t in enumerate(latencies)]
    )
    cand = RunResult(
        "s",
        "c",
        [
            CaseResult(str(i), "", {}, 0.4 if i % 2 else 0.5, not i % 2, t)
            for i, t in enumerate(latencies)
        ],
    )
    model = train([compare_runs(base, cand, n_boot=1)], iterations=1)
    idx = model.feature_names.index("baseline_latency_ms")
    assert model.n_train == 16
    # Exact variance is 35/16 * u**2. Its square root rounds to one ulp.
    assert model.scales[idx] == u
    if sys.version_info >= (3, 11):
        assert model.scales[idx] == pstdev(latencies[: model.n_train])


def test_pareto_saved_integer_scores_match_live_dominance(tmp_path: Path) -> None:
    runs = [_run("a", [2**53]), _run("b", [2**53 + 1])]
    files = [tmp_path / f"{run.config_name}.json" for run in runs]
    for run, path in zip(runs, files, strict=True):
        path.write_text(render_run_json(run), encoding="utf-8")
        assert load_run_report(path).results[0].score == run.results[0].score
    reports = (
        pareto_frontier([point_from_run(run, source="probe") for run in runs]),
        pareto_from_files(files),
    )
    for report in reports:
        assert [
            (row.name, row.on_frontier, row.dominated_by, row.exact_score) for row in report.rows
        ] == [
            ("b", True, None, Fraction(2**53 + 1)),
            ("a", False, "b", Fraction(2**53)),
        ]


def test_trend_uses_exact_score_at_bucket_boundary(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    path.write_text(
        "".join(
            '{"timestamp":"t'
            + str(i)
            + '","command":"run","suite":"s","metrics":{"mean_score":'
            + token
            + "}}\n"
            for i, token in enumerate(["0.49999999999999999", "0.5"])
        ),
        encoding="utf-8",
    )
    records, notes = load_history(path)
    assert not notes
    points = suite_points(records, "s")
    assert format_trend("s", [value for _, value in points]).splitlines()[-1] == "▄▅"
    assert "ASCII: <code>▄▅</code>" in render_trend_html("s", points)


def test_changepoint_is_identical_after_history_round_trip(tmp_path: Path) -> None:
    scores = [0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.2, 0.2]
    records = [
        make_run_record(
            _run("r", [score]), provider="mock", model="m", template="{input}", timestamp=str(i)
        )
        for i, score in enumerate(scores)
    ]
    path = tmp_path / "history.jsonl"
    for record in records:
        append_history(record, path)
    loaded, notes = load_history(path)
    assert not notes
    fresh, restored = (
        detect_changepoint(rows, permutations=300, seed=13) for rows in (records, loaded)
    )
    assert fresh.change_index == restored.change_index == 2
    assert fresh.statistic == restored.statistic
    assert fresh.p_value == restored.p_value == 286 / 301


@pytest.mark.parametrize("x", [sys.float_info.max, 1.2e308])
@pytest.mark.parametrize("equal", [True, False])
def test_public_calibration_correlations_match_report(x: float, equal: bool) -> None:
    other = Decimal.from_float(x) if equal else Decimal(str(x))
    expected = None if equal else (1.0 if x < other else -1.0)
    scores = [x, other]
    report = calibrate(scores, [0, 1])
    assert pearson(scores, [0, 1]) == report.pearson == expected
    assert spearman(scores, [0, 1]) == report.spearman == expected


@pytest.mark.parametrize(
    "floor,status", [("0.5", 0), ("0.50000000000000001", 1), ("0.5000000000000001", 1)]
)
def test_cli_pass_rate_floor_uses_source_decimal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], floor: str, status: int
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "name": "s",
                "cases": [
                    {
                        "id": "pass",
                        "input": "p",
                        "assertions": [{"kind": "contains", "value": "ok"}],
                    },
                    {
                        "id": "fail",
                        "input": "p",
                        "assertions": [{"kind": "contains", "value": "missing"}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "compare",
                str(suite),
                "--provider",
                "mock",
                "--mock-default",
                "ok",
                "--baseline-template",
                "{input}",
                "--candidate-template",
                "{input}",
                "--no-history",
                "--min-pass-rate",
                floor,
            ]
        )
        == status
    )
    reason = next(line for line in capsys.readouterr().out.splitlines() if "pass rate:" in line)
    assert reason.startswith("- FAIL" if status else "- PASS")
    assert Decimal(reason.split("minimum ")[-1].rstrip(").")) == Decimal(floor)
