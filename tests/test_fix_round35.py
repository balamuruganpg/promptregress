"""Regression coverage for the two review 39 findings."""

import json
from pathlib import Path

import pytest

from promptregress.cli import main
from promptregress.models import CaseResult, CostEstimate, RunResult
from promptregress.report import write_run_json

# Stored floats that differ still have to print the exact segment means.
# JSON keeps the rounded floats. Each row is one review-39 probe.
_CHANGEPOINT_PROBES = (
    {
        "origin": 2**53 + 2,
        "shift": 1,
        "index": 4,
        "before": "9007199254740994.000000",
        "after": "9007199254740995.000000",
        "shift_text": "1.000000",
        "json_before": 9007199254740994.0,
        "json_after": 9007199254740996.0,
        "json_shift": 1.0,
    },
    {
        "origin": -(2**53 + 2),
        "shift": -1,
        "index": 4,
        "before": "-9007199254740994.000000",
        "after": "-9007199254740995.000000",
        "shift_text": "-1.000000",
        "json_before": -9007199254740994.0,
        "json_after": -9007199254740996.0,
        "json_shift": -1.0,
    },
    {
        "origin": -(2**53) - 8,
        "shift": -3,
        "index": 4,
        "before": "-9007199254741000.000000",
        "after": "-9007199254741003.000000",
        "shift_text": "-3.000000",
        "json_before": -9007199254741000.0,
        "json_after": -9007199254741004.0,
        "json_shift": -3.0,
    },
    {
        "origin": 2**53 + 2,
        "shift": 3,
        "index": 4,
        "before": "9007199254740994.000000",
        "after": "9007199254740997.000000",
        "shift_text": "3.000000",
        "json_before": 9007199254740994.0,
        "json_after": 9007199254740996.0,
        "json_shift": 3.0,
    },
    {
        "origin": -(2**53 + 2),
        "shift": -3,
        "index": 4,
        "before": "-9007199254740994.000000",
        "after": "-9007199254740997.000000",
        "shift_text": "-3.000000",
        "json_before": -9007199254740994.0,
        "json_after": -9007199254740996.0,
        "json_shift": -3.0,
    },
    {
        "origin": 2**54,
        "shift": 3,
        "index": 4,
        "before": "18014398509481984.000000",
        "after": "18014398509481987.000000",
        "shift_text": "3.000000",
        "json_before": 18014398509481984.0,
        "json_after": 18014398509481988.0,
        "json_shift": 3.0,
    },
    {
        "origin": 2**53 + 2,
        "shift": 1,
        "index": 3,
        "before": "9007199254740994.000000",
        "after": "9007199254740995.000000",
        "shift_text": "1.000000",
        "json_before": 9007199254740994.0,
        "json_after": 9007199254740996.0,
        "json_shift": 1.0,
    },
)


def _shown_means(text: str) -> dict[str, str]:
    return {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in text.splitlines()
        if line.startswith(("change_index=", "before_mean=", "after_mean=", "mean_shift="))
    }


def test_changepoint_text_prints_exact_means_when_floats_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Printed segment means follow the exact shift when the floats land apart."""
    for probe in _CHANGEPOINT_PROBES:
        rows = [
            {
                "timestamp": f"2026-01-01T00:00:{i:02}Z",
                "command": "run",
                "suite": "p",
                "metrics": {
                    "mean_score": probe["origin"] + (probe["shift"] if i >= probe["index"] else 0)
                },
            }
            for i in range(8)
        ]
        path = tmp_path / "change.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]

        assert main(command) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert _shown_means(captured.out) == {
            "change_index": str(probe["index"]),
            "before_mean": probe["before"],
            "after_mean": probe["after"],
            "mean_shift": probe["shift_text"],
        }

        assert main([*command, "--json"]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["change_index"] == probe["index"]
        assert payload["before_mean"] == probe["json_before"]
        assert payload["after_mean"] == probe["json_after"]
        assert payload["mean_shift"] == probe["json_shift"]


def test_pareto_text_shows_exact_latencies_the_frontier_separates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The latency column keeps exact means that dominance already treats as distinct."""
    origin = 2**54
    specs = (
        ("free", 0, origin + 4, "18014398509481988.000000", "0.00000000", "yes", "-"),
        ("fast", 1, origin + 1, "18014398509481985.000000", "1.00000000", "yes", "-"),
        ("mid", 1, origin + 2, "18014398509481986.000000", "1.00000000", "no", "fast"),
    )
    # One case, and two copies of that latency, both average to the same integer.
    for copies in (1, 2):
        paths = []
        for name, usd, latency, _text, _cost, _frontier, _dominator in specs:
            path = tmp_path / f"{name}.json"
            write_run_json(
                RunResult(
                    "p",
                    name,
                    [CaseResult(str(i), "", {}, 1.0, True, latency) for i in range(copies)],
                    CostEstimate("m", usd),
                ),
                path,
            )
            paths.append(str(path))

        assert main(["pareto", *paths]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        rendered = {}
        for line in captured.out.splitlines():
            parts = line.split()
            if parts and parts[0] in {"free", "fast", "mid"}:
                rendered[parts[0]] = parts
        for name, _usd, _latency, latency_text, cost_text, frontier, dominator in specs:
            assert rendered[name][1] == "1.000000"
            assert rendered[name][2] == cost_text
            assert rendered[name][3] == latency_text
            assert rendered[name][4] == frontier
            assert rendered[name][5] == dominator

        assert main(["pareto", "--json", *paths]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        rows = {row["name"]: row for row in json.loads(captured.out)["variants"]}
        # JSON keeps the stored float means. fast and mid share one binade rounding.
        assert rows["fast"]["latency_ms"] == rows["mid"]["latency_ms"] == 18014398509481984.0
        assert rows["free"]["latency_ms"] == 18014398509481988.0
        assert rows["free"]["on_frontier"] is True
        assert rows["free"]["dominated_by"] is None
        assert rows["fast"]["on_frontier"] is True
        assert rows["fast"]["dominated_by"] is None
        assert rows["mid"]["on_frontier"] is False
        assert rows["mid"]["dominated_by"] == "fast"
        assert rows["free"]["cost"] == 0.0
        assert rows["fast"]["cost"] == rows["mid"]["cost"] == 1.0
        assert rows["free"]["score"] == rows["fast"]["score"] == rows["mid"]["score"] == 1.0
