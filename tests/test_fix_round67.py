"""Score and cost units from review 67.

A float and ``Decimal.from_float`` of that float are one number. Within one
set the units are chosen once, not per pair. These tests lock the places
where a set's units were chosen once for the math but not for what is
printed or published, and where ``compare`` still chose units pair by pair.
"""

import json
import os
import random
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress._numeric import SpellingGroup, paired_score_fractions, unit_decimal
from promptregress.baseline import save_baseline
from promptregress.cli import main
from promptregress.cluster import cluster_failures
from promptregress.flaky import analyze_baselines, flaky_to_dict, format_flaky
from promptregress.irt import fit_runs
from promptregress.matrix import (
    MatrixConfig,
    matrix_to_dict,
    rank_runs,
    render_matrix_json,
    render_matrix_markdown,
)
from promptregress.models import Case, CaseResult, CostEstimate, RunResult, Suite
from promptregress.pareto import VariantPoint, format_pareto, pareto_frontier, pareto_to_dict
from promptregress.report import render_run_json
from promptregress.risk import labeled_cases
from promptregress.select import prioritize
from promptregress.stats import compare_runs

_P = float(2**60)
_EXACT = Decimal.from_float(_P)
# Nearer Decimal(str(2**60)) = ...7000 than the binary value ...6976.
_MID = Decimal("1152921504606846994")

# (float, a decimal nearer its shortest spelling) from the fix66 sets.
_REVIEWED = [
    pytest.param(1 / 3, Decimal("0.3333333333333333037074040641"), id="one-third"),
    pytest.param(_P, _MID, id="two-to-60"),
    pytest.param(float("1.0000000000000001e18"), Decimal("1000000000000000107"), id="spelling-gap"),
    pytest.param(2.0**-54, Decimal("5.551115123125782925529539585E-17"), id="two-to-minus-54"),
]


def _run(
    name: str, scores: list[float | Decimal], *, cost: CostEstimate | None = None
) -> RunResult:
    return RunResult(
        "s",
        name,
        [CaseResult(f"c{index}", "", {}, score, True, 1) for index, score in enumerate(scores, 1)],
        cost=cost,
    )


def _ranking(runs: list[RunResult]):
    configs = [(MatrixConfig(run.config_name, "mock", "{input}"), run, "mock") for run in runs]
    return rank_runs(configs, suite_name="s", n_boot=1)


def _table(text: str) -> dict[str, list[str]]:
    """Rows of a whitespace-aligned table, keyed by the first cell."""
    lines = text.split("\n\n", 1)[1].splitlines()
    return {line.split()[0]: line.split() for line in lines[1:] if line.strip()}


def _markdown_means(text: str) -> dict[str, str]:
    cells = [line.split("|") for line in text.splitlines() if line.startswith("| ")]
    return {row[2].strip(): row[3].strip() for row in cells if row[1].strip().isdigit()}


# F1: Pareto text and JSON print each cost in the units the frontier compared.


def _cost_point(name: str, cost: float | Decimal) -> VariantPoint:
    return VariantPoint(
        name=name,
        score=0.5,
        cost=cost,
        latency_ms=Fraction(1),
        exact_latency_ms=Fraction(1),
        exact_score=Fraction(1, 2),
    )


@pytest.mark.parametrize(("value", "mid"), _REVIEWED)
def test_pareto_cost_column_uses_the_frontier_units(value: float, mid: Decimal) -> None:
    report = pareto_frontier(
        [
            _cost_point("float", value),
            _cost_point("exact", Decimal.from_float(value)),
            _cost_point("mid", mid),
        ]
    )
    table = _table(format_pareto(report))
    costs = {name: Decimal(cells[2]) for name, cells in table.items()}
    assert table["float"][2] == table["exact"][2]
    # Score and latency are equal, so dominance is a strictly lower cost.
    for row in report.rows:
        if row.dominated_by is not None:
            assert costs[row.dominated_by] < costs[row.name]
    frontier = [costs[row.name] for row in report.rows if row.on_frontier]
    assert frontier == sorted(frontier)
    published = json.loads(json.dumps(pareto_to_dict(report), default=str), parse_float=Decimal)[
        "variants"
    ]
    by_name = {row["name"]: Decimal(str(row["cost"])) for row in published}
    assert by_name["float"] == by_name["exact"] == Decimal.from_float(value)


def test_pareto_ordinary_float_costs_keep_their_spelling() -> None:
    report = pareto_frontier(
        [_cost_point("a", 0.1), _cost_point("b", 0.2), _cost_point("c", 1 / 3)]
    )
    assert [variant["cost"] for variant in pareto_to_dict(report)["variants"]] == [0.1, 0.2, 1 / 3]
    table = _table(format_pareto(report))
    assert [table[name][2] for name in "abc"] == ["0.10000000", "0.20000000", "0.33333333"]


def test_pareto_cli_prints_one_cost_for_a_float_and_its_exact_decimal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _run("a", [0.5], cost=CostEstimate("m", usd=_P))
    b = _run("b", [0.5], cost=CostEstimate("m", usd=_P, exact_usd=_EXACT))
    paths = []
    for run in (a, b):
        path = tmp_path / f"{run.config_name}.json"
        path.write_text(render_run_json(run), encoding="utf-8")
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    table = _table(capsys.readouterr().out)
    assert table["a"][2] == table["b"][2] == "1152921504606846976.00000000"
    assert table["a"][4] == table["b"][4] == "yes"
    assert main(["pareto", "--json", *paths]) == 0
    variants = json.loads(capsys.readouterr().out, parse_float=Decimal)["variants"]
    assert [Decimal(variant["cost"]) for variant in variants] == [_EXACT, _EXACT]


# F2: one score alignment per comparison.


def _f2_runs() -> tuple[RunResult, RunResult]:
    return _run("base", [_P, _EXACT]), _run("cand", [_MID, _MID])


def test_compare_reads_every_case_in_one_set_of_units() -> None:
    base, cand = _f2_runs()
    forward = compare_runs(base, cand, n_boot=1)
    assert [(row.outcome, row.diff) for row in forward.per_case] == [("win", 18.0)] * 2
    assert (forward.mean_diff, forward.wins, forward.losses, forward.ties) == (18.0, 2, 0, 0)
    backward = compare_runs(cand, base, n_boot=1)
    assert [(row.outcome, row.diff) for row in backward.per_case] == [("loss", -18.0)] * 2
    assert backward.mean_diff == -18.0
    exact_gap = cand._exact_mean_score() - base._exact_mean_score()
    assert exact_gap == 18
    ranking = _ranking([base, cand])
    assert {row.name: row.diff_vs_best for row in ranking.rows} == {"cand": 0.0, "base": -18.0}


def test_single_pair_comparison_keeps_its_pairwise_units() -> None:
    comparison = compare_runs(_run("b", [_P]), _run("c", [_MID]), n_boot=1)
    assert (comparison.per_case[0].outcome, comparison.mean_diff) == ("loss", -6.0)


def test_paired_units_match_one_group_alignment() -> None:
    pairs = [(_P, _MID), (_EXACT, _MID)]
    assert paired_score_fractions(pairs) == [(Fraction(2**60), Fraction(int(_MID)))] * 2
    assert paired_score_fractions([(0.1, 0.3)]) == [(Fraction(0.1), Fraction(0.3))]
    assert paired_score_fractions([(Decimal("0.1"), 0.3)]) == [(Fraction(1, 10), Fraction(3, 10))]


def test_risk_labels_use_the_comparison_units() -> None:
    base, cand = _f2_runs()
    assert [row.label for row in labeled_cases(compare_runs(base, cand, n_boot=1))] == [0, 0]
    assert [row.label for row in labeled_cases(compare_runs(cand, base, n_boot=1))] == [1, 1]


def test_select_drop_uses_the_comparison_units() -> None:
    base, cand = _f2_runs()
    comparison = compare_runs(cand, base, n_boot=1)
    suite = Suite("s", [Case("c1", "p", None, []), Case("c2", "p", None, [])])
    selected = prioritize(suite, [comparison], budget=2).selected
    assert sorted((row.case_id, row.n_regressed, row.mean_drop) for row in selected) == [
        ("c1", 1, 18.0),
        ("c2", 1, 18.0),
    ]


def test_cluster_drop_uses_the_comparison_units() -> None:
    comparison = compare_runs(_run("b", [_MID, _EXACT]), _run("c", [_P, _EXACT]), n_boot=1)
    assert [row.outcome for row in comparison.per_case] == ["loss", "tie"]
    assert comparison.per_case[0].diff == -18.0
    group = [s for row in comparison.per_case for s in (row.baseline_score, row.candidate_score)]
    losses = [row for row in comparison.per_case if row.outcome == "loss"]
    (cluster,) = cluster_failures(losses, k=1, score_group=group)
    assert cluster.mean_score_drop == -comparison.per_case[0].diff == 18.0
    (whole,) = cluster_failures(comparison.per_case, k=1)
    assert whole.mean_score_drop == 9.0


# F3: the flaky mean prints in the same units as its min and max.


def _flaky_report(tmp_path: Path, series: dict[str, list[float | Decimal]]):
    n_runs = len(next(iter(series.values())))
    for index in range(n_runs):
        results = [
            CaseResult(case_id, "", {}, scores[index], True, 1)
            for case_id, scores in series.items()
        ]
        save_baseline(RunResult("s", f"r{index}", results), f"r{index}", tmp_path)
        stored = tmp_path / ".promptregress" / "baselines" / f"r{index}.json"
        os.utime(stored, ns=(10**9 * (index + 1),) * 2)
    return analyze_baselines("s", tmp_path)


def test_flaky_decimal_mean_prints_inside_its_min_and_max(tmp_path: Path) -> None:
    tenth = Decimal("0.1")
    report = _flaky_report(
        tmp_path,
        {
            "tenth": [tenth] * 3,
            "three": [Decimal("0.3")] * 3,
            "mixed": [0.1, tenth, 0.1],
            "spread": [tenth, tenth, Decimal("0.2")],
        },
    )
    table = {line.split()[0]: line.split() for line in format_flaky(report).splitlines()[1:5]}
    stats = {case_id: cells[4:8] for case_id, cells in table.items()}
    assert stats["tenth"] == ["0.100000", "0.000000", "0.100000", "0.100000"]
    assert stats["three"] == ["0.300000", "0.000000", "0.300000", "0.300000"]
    assert stats["mixed"] == ["0.100000", "0.000000", "0.100000", "0.100000"]
    mean, _sd, low, high = map(Decimal, stats["spread"])
    assert (mean, low, high) == (Decimal("0.133333"), tenth, Decimal("0.2"))
    published = {case["case_id"]: case for case in flaky_to_dict(report)["cases"]}
    assert (published["tenth"]["mean"], published["tenth"]["min"]) == (0.1, tenth)


def test_flaky_float_series_keep_their_digits(tmp_path: Path) -> None:
    report = _flaky_report(tmp_path, {"a": [1.0, 1 - 1e-8], "b": [0.1, 0.1]})
    rows = {line.split()[0]: line.split()[4:8] for line in format_flaky(report).splitlines()[1:3]}
    # The same text the tree printed before review 67.
    assert rows["a"] == ["0.999999995", "0.000000005000000025123796", "0.999999990", "1.000000000"]
    assert rows["b"] == ["0.100000000", "0.000000000000000000000000", "0.100000000", "0.100000000"]


# F4 and F5: matrix means show the order the ranking used, and never hide a nonzero.


def test_matrix_publishes_exact_means_when_float_means_collide() -> None:
    ranking = _ranking([_run("a", [Decimal("0.33333333333333331")]), _run("b", [1 / 3])])
    assert [row.name for row in ranking.rows] == ["b", "a"]
    means = _markdown_means(render_matrix_markdown(ranking))
    assert Decimal(means["b"]) > Decimal(means["a"])
    assert float(means["a"]) == float(means["b"]) == 1 / 3
    rows = json.loads(render_matrix_json(ranking), parse_float=Decimal)["rows"]
    published = {row["name"]: row["mean_score"] for row in rows}
    assert published == {
        "b": Decimal.from_float(1 / 3),
        "a": Decimal("0.33333333333333331"),
    }


def test_matrix_three_row_collision_prints_the_ranking() -> None:
    value = 2.0**-54
    mid = Decimal("5.551115123125782925529539585E-17")
    runs = [_run("float", [value]), _run("exact", [Decimal.from_float(value)]), _run("mid", [mid])]
    ranking = _ranking(runs)
    assert [row.name for row in ranking.rows] == ["mid", "exact", "float"]
    means = _markdown_means(render_matrix_markdown(ranking))
    assert Decimal(means["mid"]) > Decimal(means["exact"]) == Decimal(means["float"]) > 0
    rows = json.loads(render_matrix_json(ranking), parse_float=Decimal)["rows"]
    assert [row["mean_score"] for row in rows] == [
        mid,
        Decimal.from_float(value),
        Decimal.from_float(value),
    ]


def test_matrix_json_without_a_collision_is_unchanged() -> None:
    ranking = _ranking([_run("a", [0.5, 1.0]), _run("b", [1 / 3, 0.25])])
    assert (
        render_matrix_json(ranking)
        == json.dumps(matrix_to_dict(ranking), indent=2, allow_nan=False) + "\n"
    )
    assert [row["mean_score"] for row in matrix_to_dict(ranking)["rows"]] == [
        0.75,
        (1 / 3 + 0.25) / 2,
    ]


@pytest.mark.parametrize(
    ("score", "cell"),
    [(1e-9, "0.000000001"), (-1e-9, "-0.000000001"), (2.5e-7, "0.00000025"), (0.0, "0.000000")],
)
def test_matrix_equal_small_means_do_not_print_as_zero(score: float, cell: str) -> None:
    means = _markdown_means(
        render_matrix_markdown(_ranking([_run("a", [score]), _run("b", [score])]))
    )
    assert means == {"a": cell, "b": cell}
    assert float(cell) == score


# F6: the IRT clip note shows the value it clipped.


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (1 + 2**-52, "1.0000000000000002"),
        (Decimal("1.0000000001"), "1.0000000001"),
        (-1e-9, "-0.000000001"),
        (1.5, "1.500000"),
        (-0.25, "-0.250000"),
    ],
)
def test_irt_clip_note_shows_the_clipped_value(value: float | Decimal, shown: str) -> None:
    fit = fit_runs([_run("hi", [value]), _run("lo", [0.5])], iterations=1)
    assert [note for note in fit.details if note.startswith("Clipped")] == [
        f"Clipped hi case c1 from {shown} into [0, 1]."
    ]


# The batched group alignment is the per-value rule, read once.


def test_spelling_group_matches_unit_decimal() -> None:
    rng = random.Random(67)
    bases = [1 / 3, 2 / 3, 0.1, 0.3, _P, float("1.0000000000000001e18"), 2.0**-54, 0.25, 1 / 7]

    def variants(value: float) -> list[float | Decimal]:
        exact, short = Decimal.from_float(value), Decimal(str(value))
        return [value, exact, short, short + (exact - short) / 4, Decimal("0.1"), Decimal("0.25")]

    for _ in range(800):
        pool = [item for base in rng.sample(bases, 3) for item in variants(base)]
        group = rng.sample(pool, rng.randint(1, 8))
        spelling = SpellingGroup(group)
        for value in pool:
            expected = unit_decimal(value, group)
            got = spelling.unit(value)
            assert (got, str(got)) == (expected, str(expected))
