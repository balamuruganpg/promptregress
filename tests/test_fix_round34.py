"""Regression coverage for the three review 38 findings."""

import json
from pathlib import Path

import pytest

from promptregress.cli import main
from promptregress.gate import evaluate_gate
from promptregress.models import CaseResult, CostEstimate, RunResult
from promptregress.report import write_run_json
from promptregress.stats import compare_runs, paired_bootstrap_ci


def _score_run(name: str, scores: list[float]) -> RunResult:
    rows = [CaseResult(str(i), "", {}, score, True, 0) for i, score in enumerate(scores)]
    return RunResult("p", name, rows)


def test_bca_nominal_tail_stays_exact_through_the_normal_quantile() -> None:
    """A subnormal alpha must not be rounded before the inverse normal CDF."""
    x = 239556 / 2**41
    result = compare_runs(
        _score_run("b", [0.0] * 4),
        _score_run("c", [x, 0.75 * x, 0.25 * x, 0.0]),
        n_boot=53,
        seed=1,
        alpha=1e-320,
        ci_method="bca",
    )
    verdict = evaluate_gate(result, require_significant=True)
    assert result.details == []
    assert result.ci_low == 5e-324
    assert result.ci_high == x
    assert verdict.passed

    low_320, high_320 = paired_bootstrap_ci([1.0, 0.75, 0.25, 0.0], 53, 1, 1e-320, method="bca")
    low_323, high_323 = paired_bootstrap_ci([1.0, 0.75, 0.25, 0.0], 53, 1, 1e-323, method="bca")
    low_min, high_min = paired_bootstrap_ci([1.0, 0.75, 0.25, 0.0], 53, 1, 5e-324, method="bca")
    assert (low_320, high_320) == (2.2676645e-317, 1.0)
    assert (low_323, high_323) == (2.3463e-320, 1.0)
    assert (low_min, high_min) == (1.1774e-320, 1.0)
    assert low_323 != low_min

    # Controls that already agreed with the high-precision reference.
    low_290, high_290 = paired_bootstrap_ci([1.0, 0.75, 0.25, 0.0], 53, 1, 1e-290, method="bca")
    assert (low_290, high_290) == (1.5983534379779435e-287, 1.0)
    scaled = [value / 1024 for value in (1.0, 0.625, 0.375, 0.0)]
    low_309, high_309 = paired_bootstrap_ci(scaled, 53, 1, 1e-309, method="bca")
    assert (low_309, high_309) == (2.92775738049083e-309, 0.0009765625)


def test_changepoint_text_shows_an_exact_integer_mean_shift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Printed segment means stay exact when the stored floats have collapsed."""
    base = -(2**53) - 8
    rows = [
        {
            "timestamp": f"2026-01-01T00:00:{i:02}Z",
            "command": "run",
            "suite": "p",
            "metrics": {"mean_score": base - (i >= 4)},
        }
        for i in range(8)
    ]
    path = tmp_path / "change.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]

    assert main(command) == 0
    text = capsys.readouterr().out
    shown = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in text.splitlines()
        if line.startswith(("change_index=", "before_mean=", "after_mean=", "mean_shift="))
    }
    assert shown == {
        "change_index": "4",
        "before_mean": "-9007199254741000.000000",
        "after_mean": "-9007199254741001.000000",
        "mean_shift": "-1.000000",
    }

    assert main([*command, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["change_index"] == 4
    assert payload["before_mean"] == payload["after_mean"] == -9007199254741000.0
    assert payload["mean_shift"] == -1.0


def test_pareto_keeps_a_faster_paid_run_when_integer_latencies_round_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Adjacent integer latencies stay ordered after they round to one float."""
    origins = (0, 2**53)
    for origin in origins:
        for name, usd, latency in (("free", 0, origin + 1), ("paid", 1, origin)):
            run = RunResult(
                "p",
                name,
                [CaseResult("x", "", {}, 1.0, True, latency)],
                CostEstimate("m", usd),
            )
            write_run_json(run, tmp_path / f"{name}.json")
        assert (
            main(["pareto", "--json", str(tmp_path / "free.json"), str(tmp_path / "paid.json")])
            == 0
        )
        rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)["variants"]}
        assert rows["free"]["on_frontier"] is True
        assert rows["free"]["dominated_by"] is None
        assert rows["paid"]["on_frontier"] is True
        assert rows["paid"]["dominated_by"] is None
        if origin == 0:
            assert (rows["free"]["latency_ms"], rows["paid"]["latency_ms"]) == (1.0, 0.0)
        else:
            # JSON keeps the rounded float means. Dominance uses the exact integers.
            assert rows["free"]["latency_ms"] == rows["paid"]["latency_ms"] == 9007199254740992.0
