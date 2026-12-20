"""Regression coverage for all twelve findings in review 55."""

import json
import math
from decimal import Context, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.audit import audit_runs
from promptregress.cluster import kmeans
from promptregress.drift import cosine_similarity
from promptregress.irt import load_run_report, run_from_dict
from promptregress.loading import SuiteError, load_suite
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.pareto import pareto_from_files
from promptregress.power import load_report_effect
from promptregress.providers import MockProvider
from promptregress.report import render_json, render_run_json, run_to_dict
from promptregress.risk import labeled_cases, load_comparison
from promptregress.runner import run_suite
from promptregress.scorers import ScoreError, ScoringContext, score_case
from promptregress.select import prioritize
from promptregress.stats import cohens_dz, compare_runs, paired_ttest

_WEIGHT_FORMATS = [
    ("assertion", "json"),
    ("assertion", "yaml"),
    ("assertion", "jsonl"),
    ("suite", "json"),
    ("suite", "yaml"),
]


def _weighted_suite(path: Path, location: str, high: str, low: str) -> Suite:
    assertions = [
        {"kind": "levenshtein", "value": "b"},
        {"kind": "tfidf_cosine", "value": "a"},
    ]
    case = {"id": "x", "input": "p", "assertions": assertions}
    payload = {"name": "s", "cases": [case]}
    if location == "assertion":
        assertions[0]["weight"], assertions[1]["weight"] = "HIGH", "LOW"
    else:
        payload["scoring"] = {"weights": {"levenshtein": "HIGH", "tfidf_cosine": "LOW"}}
    raw = json.dumps(case if path.suffix == ".jsonl" else payload)
    path.write_text(raw.replace('"HIGH"', high).replace('"LOW"', low) + "\n", encoding="utf-8")
    return load_suite(path)


@pytest.mark.parametrize("location,format", _WEIGHT_FORMATS)
@pytest.mark.parametrize("suffix", ["", ".0"])
def test_weight_spelling_keeps_exact_graded_decision(
    tmp_path: Path, location: str, format: str, suffix: str
) -> None:
    n = 2**53
    suite = _weighted_suite(
        tmp_path / f"suite.{format}", location, f"{n + 1}{suffix}", f"{n}{suffix}"
    )
    row = run_suite(suite, MockProvider(default="a"), "r").results[0]
    assert row._exact_score == Fraction(n, 2 * n + 1)
    assert (row.score, row.passed) == (math.nextafter(0.5, 0), False)


@pytest.mark.parametrize("location,format", _WEIGHT_FORMATS)
def test_negative_underflow_weight_is_rejected(tmp_path: Path, location: str, format: str) -> None:
    # YAML recognizes an exponent on a decimal mantissa.
    negative = "-1.0e-400" if format == "yaml" else "-1e-400"
    error = ScoreError if location == "assertion" else SuiteError
    with pytest.raises(error, match="non-negative"):
        suite = _weighted_suite(tmp_path / f"suite.{format}", location, negative, "1")
        run_suite(suite, MockProvider(default="a"), "r")


@pytest.mark.parametrize(
    "expected,found,score",
    [(2**53 + 1, str(2**53), 0.0), (0, "0.50000000000000001", math.nextafter(0.5, 0))],
)
def test_numeric_tolerance_preserves_target_and_extracted_digits(
    expected: int, found: str, score: float
) -> None:
    case = Case("x", "p", None, [AssertionSpec("numeric_tolerance", expected)])
    result = score_case(case, found)
    assert result[0]["numeric_tolerance"] == score
    assert result[1:3] == (score, False)


@pytest.mark.parametrize("format", ["json", "yaml", "jsonl"])
@pytest.mark.parametrize(
    "target,tol,found,expected",
    [
        ("9007199254740993.0", "0", "9007199254740992", (0.0, False)),
        ("0", "9007199254740993.0", "13510798882111489.5", (0.5, True)),
        ("0.50000000000000001", "0", "0", (math.nextafter(0.5, 0), False)),
    ],
)
def test_numeric_tolerance_file_arguments_keep_decimal_digits(
    tmp_path: Path, format: str, target: str, tol: str, found: str, expected: tuple[float, bool]
) -> None:
    case = {
        "id": "x",
        "input": "p",
        "assertions": [{"kind": "numeric_tolerance", "value": "TARGET", "params": {"tol": "TOL"}}],
    }
    payload = case if format == "jsonl" else {"name": "s", "cases": [case]}
    path = tmp_path / f"suite.{format}"
    path.write_text(
        json.dumps(payload).replace('"TARGET"', target).replace('"TOL"', tol) + "\n",
        encoding="utf-8",
    )
    row = run_suite(load_suite(path), MockProvider(default=found), "r").results[0]
    assert (row.score, row.passed) == expected


def _steps(*names: str) -> list[dict[str, str]]:
    return [{"tool": name} for name in names]


@pytest.mark.parametrize(
    "kind,targets,output",
    [
        ("levenshtein", ["axxxx", "abcdx"], "abcde"),
        (
            "trace_match",
            [_steps("A", "C", "D"), _steps("A", "B", "C")],
            json.dumps(_steps("A", "B")),
        ),
    ],
)
def test_complementary_rational_scorers_pass_at_exact_half(kind, targets, output) -> None:
    case = Case("x", "p", None, [AssertionSpec(kind, target) for target in targets])
    result = score_case(case, output)
    assert result._exact_score == result._exact_scores[kind] == Fraction(1, 2)
    assert result[0] == {kind: 0.5}
    assert result[1:3] == (0.5, True)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("token", ["0.25000000000000001", "0.49999999999999999"])
def test_saved_sample_components_keep_digits_at_every_sample_count(
    tmp_path: Path, n: int, token: str
) -> None:
    path = tmp_path / "run.json"
    path.write_text(
        '{"config_name":"r","results":[{"case_id":"x","score":'
        + token
        + ',"passed":false,"sample_scores":['
        + ",".join([token] * n)
        + '],"n_samples":'
        + str(n)
        + "}]}"
    )
    run = load_run_report(path)
    for result in (run, run_from_dict(run_to_dict(run))):
        row = json.loads(render_run_json(result), parse_float=Decimal)["results"][0]
        assert row["sample_scores"] == [Decimal(token)] * n
        assert row["passed"] is False


def _judge_run(*tokens: str) -> RunResult:
    case = Case("x", "p", None, [AssertionSpec("llm_judge", params={"rubric": "grade"})])
    outputs = [chr(ord("a") + i) for i in range(len(tokens))]
    task = MockProvider(rules=[("p", outputs)], vary=True)
    judge = MockProvider(
        rules=[(f"Output: {output}", token) for output, token in zip(outputs, tokens)]
    )
    return run_suite(
        Suite("s", [case]), task, "r", samples=len(tokens), context=ScoringContext(judge=judge)
    )


def test_live_single_sample_preserves_exact_component(tmp_path: Path) -> None:
    token = "0.25000000000000001"
    run = _judge_run(token)
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    for result in (run, load_run_report(path), run_from_dict(run_to_dict(run))):
        assert json.loads(render_run_json(result), parse_float=Decimal)["results"][0][
            "sample_scores"
        ] == [Decimal(token)]


@pytest.mark.parametrize("tokens", [("0.25", "0.25000000000000001"), ("0.1", "0.2", "0.3")])
def test_sample_sd_matches_exact_published_components(
    tmp_path: Path, tokens: tuple[str, ...]
) -> None:
    run = _judge_run(*tokens)
    path = tmp_path / "run.json"
    path.write_text(render_run_json(run), encoding="utf-8")
    components = list(map(Fraction, tokens))
    mean = sum(components) / len(components)
    variance = sum((score - mean) ** 2 for score in components) / len(components)
    context = Context(prec=80)
    expected = float(
        context.sqrt(context.divide(Decimal(variance.numerator), Decimal(variance.denominator)))
    )
    for result in (run, load_run_report(path)):
        data = json.loads(render_run_json(result), parse_float=Decimal)
        row = data["results"][0]
        assert row["sample_scores"] == list(map(Decimal, tokens))
        assert float(row["score_sd"]) == expected > 0
        assert float(data["stability"]["mean_within_case_sd"]) == expected


def test_judge_disagreement_matches_exact_components_after_reload(tmp_path: Path) -> None:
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
                        {"provider": "mock", "model": "a", "mock_default": "0.25"},
                        {"provider": "mock", "model": "b", "mock_default": "0.25000000000000001"},
                    ],
                },
            )
        ],
    )
    run = run_suite(Suite("s", [case]), MockProvider(default="ok"), "r")
    comparison = compare_runs(run, run, n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    for result in (comparison, load_comparison(path)):
        data = json.loads(render_json(result), parse_float=Decimal)
        scores = data["candidate"]["results"][0]["judge_scores"]
        assert [value for _, value in scores] == [Decimal("0.25"), Decimal("0.25000000000000001")]
        for agreement in data["judge_agreement"]:
            assert (
                agreement["mean_pairwise_abs"]
                == abs(scores[0][1] - scores[1][1])
                == Decimal("1e-17")
            )


@pytest.mark.parametrize("suffix", ["", ".0", "e0"])
@pytest.mark.parametrize("n", [2**53, 1000000000000000100])
def test_pareto_preserves_equivalent_integer_score_spellings(
    tmp_path: Path, suffix: str, n: int
) -> None:
    paths = [tmp_path / f"{name}.json" for name in "ab"]
    for path, score in zip(paths, (n, n + 1), strict=True):
        path.write_text(
            f'{{"config_name":"{path.stem}","results":[{{"case_id":"x","score":{score}{suffix},'
            '"passed":true,"latency_ms":1}]}'
        )
        run = load_run_report(path)
        assert run.results[0].score == score
        assert json.loads(render_run_json(run), parse_float=Decimal)["results"][0]["score"] == score
    report = pareto_from_files(paths)
    assert [(r.name, r.exact_score, r.on_frontier, r.dominated_by) for r in report.rows] == [
        ("b", Fraction(n + 1), True, None),
        ("a", Fraction(n), False, "b"),
    ]


def test_audit_correlates_unrounded_config_totals() -> None:
    runs = []
    for i, bit in enumerate([1] * 4 + [0] * 4):
        scores = [0.5 * bit, 0.5 * (1 - bit), 0.5 if bit else math.nextafter(0.5, 1), 0.0, 0.0]
        passed = [bool(bit), not bit, True, False, False]
        runs.append(
            RunResult(
                "s",
                str(i),
                [
                    CaseResult(str(j), "", {}, score, flag, 1)
                    for j, (score, flag) in enumerate(zip(scores, passed, strict=True))
                ],
            )
        )
    report = audit_runs(runs)
    row = next(c for c in report.cases if c.case_id == "0")
    assert row.point_biserial == -1.0
    assert "misfit" in row.flags


def _run(name: str, *scores: int) -> RunResult:
    return RunResult(
        "s", name, [CaseResult(str(i), "", {}, score, True, 1) for i, score in enumerate(scores)]
    )


def test_select_keeps_adjacent_integer_scores(tmp_path: Path) -> None:
    n = 2**53
    comparisons = [
        compare_runs(_run("b", n + 1), _run("c", score), n_boot=1) for score in (n, n + 1)
    ]
    suite = Suite("s", [Case("0", "p", None, [AssertionSpec("contains", "ok")])])
    for comparison in comparisons:
        path = tmp_path / f"comparison-{comparison.mean_diff}.json"
        path.write_text(render_json(comparison), encoding="utf-8")
    loaded = [load_comparison(path) for path in sorted(tmp_path.glob("*.json"))]
    for history in (comparisons, loaded):
        row = prioritize(suite, history, budget=1).selected[0]
        assert (
            row.candidate_variance,
            row.variance_component,
            row.mean_drop,
            row.n_regressed,
            row.priority,
        ) == (0.25, 1.0, 1.0, 1, 2 / 3)


def test_risk_keeps_strict_integer_regression_after_reload(tmp_path: Path) -> None:
    n = 2**53
    comparison = compare_runs(_run("b", n + 1), _run("c", n), n_boot=1)
    path = tmp_path / "comparison.json"
    path.write_text(render_json(comparison), encoding="utf-8")
    for result in (comparison, load_comparison(path)):
        row = result.per_case[0]
        assert (row.baseline_score, row.candidate_score, row.diff) == (n + 1, n, -1.0)
        assert labeled_cases(result)[0].label == 1


@pytest.mark.parametrize("suffix", ["", ".0", "e0"])
def test_paired_effect_and_shorthand_power_keep_integer_variance(
    tmp_path: Path, suffix: str
) -> None:
    n = 2**53
    comparison = compare_runs(_run("b", 0, 0), _run("c", n, n + 1), n_boot=1)
    full, short = tmp_path / "full.json", tmp_path / "short.json"
    full.write_text(render_json(comparison), encoding="utf-8")
    short.write_text(f'{{"per_case":[{{"diff":{n}{suffix}}},{{"diff":{n + 1}{suffix}}}]}}')
    expected = 1.2738103345051546e16
    assert cohens_dz([n, n + 1]) == comparison.cohens_dz == expected
    assert paired_ttest([n, n + 1]) == (
        comparison.ttest_stat,
        comparison.ttest_df,
        comparison.ttest_p,
    )
    assert math.isfinite(comparison.ttest_stat)
    assert load_report_effect(full)[1] == load_report_effect(short)[1] == expected
    assert load_report_effect(short)[0] == [n, n + 1]


def test_shorthand_power_keeps_extra_decimal_digits(tmp_path: Path) -> None:
    path = tmp_path / "short.json"
    path.write_text('{"per_case":[{"diff":0.25},{"diff":0.25000000000000001}]}')
    diffs, effect = load_report_effect(path)
    assert diffs == [Decimal("0.25"), Decimal("0.25000000000000001")]
    assert (
        effect == cohens_dz(diffs) == cohens_dz([Decimal("0.25"), Decimal("0.25000000000000001")])
    )
    assert math.isfinite(effect)


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200, math.ulp(0.0), 8e307])
def test_spherical_clusters_are_scale_invariant(scale: float) -> None:
    vectors = [[scale, 0], [2 * scale, 0], [0, scale], [0, 2 * scale]]
    assert cosine_similarity(vectors[0], vectors[1]) == 1.0
    assert kmeans(vectors, 2) == [1, 1, 0, 0]
