"""Regression coverage for the three review 40 findings."""

import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from promptregress.changepoint import CHANGEPOINT_NOTE
from promptregress.cli import main
from promptregress.loading import _dumps_with_decimals
from promptregress.pareto import PARETO_NOTE, VariantPoint, format_pareto, pareto_frontier

# Exact shifts binary64 cannot hold. Text must show that integer; JSON keeps the rounded float.
_SHIFT_PROBES = (
    {
        "shift": 2**53 + 1,
        "after": "9007199254740993.000000",
        "shift_text": "9007199254740993.000000",
        "statistic": "12738103345051546.000000",
        "json_statistic": 12738103345051546.0,
    },
    {
        "shift": -(2**53 + 1),
        "after": "-9007199254740993.000000",
        "shift_text": "-9007199254740993.000000",
        "statistic": "12738103345051546.000000",
        "json_statistic": 12738103345051546.0,
    },
    {
        "shift": 2**54 + 1,
        "after": "18014398509481985.000000",
        "shift_text": "18014398509481985.000000",
        "statistic": "25476206690103092.000000",
        "json_statistic": 25476206690103092.0,
    },
    {
        "shift": 2**54 + 3,
        "after": "18014398509481987.000000",
        "shift_text": "18014398509481987.000000",
        "statistic": "25476206690103096.000000",
        "json_statistic": 25476206690103096.0,
    },
    {
        "shift": 2**53 + 3,
        "after": "9007199254740995.000000",
        "shift_text": "9007199254740995.000000",
        "statistic": "12738103345051550.000000",
        "json_statistic": 12738103345051550.0,
    },
)


def _shown_means(text: str) -> dict[str, str]:
    return {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in text.splitlines()
        if line.startswith(
            (
                "change_index=",
                "before_mean=",
                "after_mean=",
                "mean_shift=",
                "statistic=",
                "p_value=",
            )
        )
    }


def _history(path: Path, scores: list[int] | list[float]) -> None:
    rows = [
        {
            "timestamp": f"2026-01-01T00:00:{i:02}Z",
            "command": "run",
            "suite": "p",
            "metrics": {"mean_score": Decimal(score)},
        }
        for i, score in enumerate(scores)
    ]
    path.write_text("".join(_dumps_with_decimals(row) + "\n" for row in rows), encoding="utf-8")


def _write_run(path: Path, *, name: str, cost: str, latency: str) -> None:
    path.write_text(
        f'{{"config_name":"{name}","cost":{{"model":"m","usd":{cost}}},'
        f'"results":[{{"case_id":"a","score":1,"passed":true,"latency_ms":{latency}}}]}}',
        encoding="utf-8",
    )


def _table_rows(text: str, names: set[str]) -> dict[str, list[str]]:
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] in names:
            found[parts[0]] = parts
    return found


def test_changepoint_text_prints_the_exact_mean_shift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """mean_shift follows the exact means when the stored float is off by one."""
    for probe in _SHIFT_PROBES:
        path = tmp_path / "change.jsonl"
        _history(path, [0] * 4 + [probe["shift"]] * 4)
        command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]

        assert main(command) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        shown = _shown_means(captured.out)
        assert shown["change_index"] == "4"
        assert shown["before_mean"] == "0.000000"
        assert shown["after_mean"] == probe["after"]
        assert shown["mean_shift"] == probe["shift_text"]
        assert Decimal(shown["after_mean"]) - Decimal(shown["before_mean"]) == Decimal(
            shown["mean_shift"]
        )
        assert shown["statistic"] == probe["statistic"]
        assert shown["p_value"] == "0.016667"
        assert f"note={CHANGEPOINT_NOTE}" in captured.out

        assert main([*command, "--json"]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["change_index"] == 4
        assert payload["before_mean"] == 0.0
        assert payload["after_mean"] == float(probe["shift"])
        assert payload["mean_shift"] == float(probe["shift"])
        assert payload["statistic"] == probe["json_statistic"]
        assert payload["p_value"] == 1 / 60

    # Held: a representable shift of +1 still prints that shift, not an expanded integer.
    path = tmp_path / "held.jsonl"
    origin = 2**53 + 2
    _history(path, [origin] * 4 + [origin + 1] * 4)
    command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]
    assert main(command) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert _shown_means(captured.out) == {
        "change_index": "4",
        "before_mean": "9007199254740994.000000",
        "after_mean": "9007199254740995.000000",
        "mean_shift": "1.000000",
        "statistic": "1.414214",
        "p_value": "0.016667",
    }

    # Held: the stored shift already is the float, so its longer spelling stays.
    path = tmp_path / "fraction.jsonl"
    _history(path, [1.0] * 4 + [1.0 + 1e-7] * 4)
    assert main(["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]) == 0
    shown = _shown_means(capsys.readouterr().out)
    assert shown["before_mean"] == "1.0000000"
    assert shown["after_mean"] == "1.0000001"
    assert shown["mean_shift"] == "0.00000010000000005838672"
    assert shown["statistic"] == "0.0000001414213563198808"

    # Held: subnormal means already agree with the stored shift's long expansion.
    for scores in ([5e-324] * 4 + [0.0] * 4, [-5e-324] * 4 + [5e-324] * 4):
        path = tmp_path / "sub.jsonl"
        _history(path, scores)
        command = ["changepoint", "--file", str(path), "--seed", "27", "--permutations", "59"]
        assert main(command) == 0
        shown = _shown_means(capsys.readouterr().out)
        assert len(shown["mean_shift"].split(".")[1]) > 6
        assert Decimal(shown["after_mean"]) - Decimal(shown["before_mean"]) == Decimal(
            shown["mean_shift"]
        )
        assert shown["p_value"] == "0.016667"


def test_pareto_cost_text_shows_exact_costs_the_frontier_separates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Distinct exact costs stay distinct in the text the frontier already uses."""
    probes = (
        (
            (("a", str(2**54 + 1)), ("b", str(2**54 + 2)), ("c", str(2**54 + 4))),
            {
                "a": ("18014398509481985.00000000", "yes", "-"),
                "b": ("18014398509481986.00000000", "no", "a"),
                "c": ("18014398509481988.00000000", "no", "b"),
            },
            ("18014398509481985", "18014398509481986", "1.8014398509481988e+16"),
        ),
        (
            (("a", str(2**53)), ("b", str(2**53 + 1))),
            {
                "a": ("9007199254740992.00000000", "yes", "-"),
                "b": ("9007199254740993.00000000", "no", "a"),
            },
            ("9007199254740992.0", "9007199254740993"),
        ),
        (
            (("a", str(-(2**54 + 2))), ("b", str(-(2**54 + 1)))),
            {
                "a": ("-18014398509481986.00000000", "yes", "-"),
                "b": ("-18014398509481985.00000000", "no", "a"),
            },
            ("-18014398509481986", "-18014398509481985"),
        ),
        (
            (("a", "1.000000001"), ("b", "1.000000002")),
            {
                "a": ("1.000000001", "yes", "-"),
                "b": ("1.000000002", "no", "a"),
            },
            ("1.000000001", "1.000000002"),
        ),
    )
    for index, (specs, expected, json_costs) in enumerate(probes):
        names = {name for name, _cost in specs}
        paths = []
        for name, cost in specs:
            path = tmp_path / f"c{index}-{name}.json"
            _write_run(path, name=name, cost=cost, latency="1")
            paths.append(str(path))
        assert main(["pareto", *paths]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert f"note={PARETO_NOTE}" in captured.out
        rows = _table_rows(captured.out, names)
        for name, (cost_text, frontier, dominator) in expected.items():
            assert rows[name][1] == "1.000000"
            assert rows[name][2] == cost_text
            assert rows[name][3] == "1.000000"
            assert rows[name][4] == frontier
            assert rows[name][5] == dominator

        assert main(["pareto", "--json", *paths]) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out, parse_float=Decimal)
        costs = [row["cost"] for row in payload["variants"]]
        assert costs == [Decimal(cost) for cost in json_costs]
        cursor = 0
        for token in json_costs:
            found = captured.out.find(token, cursor)
            assert found >= cursor
            cursor = found + len(token)

    # Subnormal costs print as one zero today and the frontier still splits them.
    paths = []
    for name, cost in (("a", "5e-324"), ("b", "1e-323")):
        path = tmp_path / f"sub-{name}.json"
        _write_run(path, name=name, cost=cost, latency="1")
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    rows = _table_rows(captured.out, {"a", "b"})
    assert rows["a"][1] == "1.000000"
    assert rows["a"][3] == "1.000000"
    assert rows["b"][1] == "1.000000"
    assert rows["b"][3] == "1.000000"
    low, high = rows["a"][2], rows["b"][2]
    assert low != "0.00000000"
    assert high != "0.00000000"
    assert low != high
    assert low.endswith("5")
    assert high.endswith("10")
    assert float(low) == 5e-324
    assert float(high) == 1e-323
    assert rows["a"][4:] == ["yes", "-"]
    assert rows["b"][4:] == ["no", "a"]

    assert main(["pareto", "--json", *paths]) == 0
    raw = capsys.readouterr().out
    assert raw.find("5e-324") != -1
    assert raw.find("5e-324") < raw.find("1e-323")

    # Held: eight decimals already separate these, so the column does not grow.
    paths = []
    for name, cost in (("a", "1.0000001"), ("b", "1.0000002")):
        path = tmp_path / f"near-{name}.json"
        _write_run(path, name=name, cost=cost, latency="1")
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    rows = _table_rows(capsys.readouterr().out, {"a", "b"})
    assert rows["a"][2] == "1.00000010"
    assert rows["b"][2] == "1.00000020"
    assert rows["a"][4:] == ["yes", "-"]
    assert rows["b"][4:] == ["no", "a"]


def test_pareto_latency_text_shows_a_difference_six_decimals_hide(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tied six-decimal latencies separate when the frontier already treats them as different."""
    paths = []
    for name, latency in (("low", "1.0000001"), ("high", "1.0000002")):
        path = tmp_path / f"{name}.json"
        _write_run(path, name=name, cost="1", latency=latency)
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert f"note={PARETO_NOTE}" in captured.out
    rows = _table_rows(captured.out, {"low", "high"})
    assert rows["low"][1] == "1.000000"
    assert rows["low"][2] == "1.00000000"
    assert rows["low"][3] == "1.0000001"
    assert rows["high"][3] == "1.0000002"
    assert rows["low"][4:] == ["yes", "-"]
    assert rows["high"][4:] == ["no", "low"]

    assert main(["pareto", "--json", *paths]) == 0
    raw = capsys.readouterr().out
    assert raw.find("1.0000001") != -1
    assert raw.find("1.0000001") < raw.find("1.0000002")
    payload = json.loads(raw)
    assert [row["latency_ms"] for row in payload["variants"]] == [1.0000001, 1.0000002]

    paths = []
    for name, latency in (("low", "5e-324"), ("high", "1e-323")):
        path = tmp_path / f"lat-{name}.json"
        _write_run(path, name=name, cost="1", latency=latency)
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    rows = _table_rows(capsys.readouterr().out, {"low", "high"})
    low, high = rows["low"][3], rows["high"][3]
    assert rows["low"][1] == "1.000000"
    assert rows["low"][2] == "1.00000000"
    assert low != "0.000000"
    assert high != "0.000000"
    assert low != high
    assert low.endswith("5")
    assert high.endswith("10")
    assert float(low) == 5e-324
    assert float(high) == 1e-323
    assert rows["low"][4:] == ["yes", "-"]
    assert rows["high"][4:] == ["no", "low"]

    assert main(["pareto", "--json", *paths]) == 0
    raw = capsys.readouterr().out
    assert '"latency_ms": 5e-324' in raw
    assert '"latency_ms": 1e-323' in raw

    # Held: six decimals already show which latency is smaller.
    paths = []
    for name, latency in (("low", "1.0000004"), ("high", "1.0000006")):
        path = tmp_path / f"wide-{name}.json"
        _write_run(path, name=name, cost="1", latency=latency)
        paths.append(str(path))
    assert main(["pareto", *paths]) == 0
    rows = _table_rows(capsys.readouterr().out, {"low", "high"})
    assert rows["low"][3] == "1.000000"
    assert rows["high"][3] == "1.000001"
    assert rows["low"][4:] == ["yes", "-"]
    assert rows["high"][4:] == ["no", "low"]

    report = pareto_frontier(
        [
            VariantPoint("low", 1.0, Decimal(1), 1e-7, exact_latency_ms=Fraction(1, 10**7)),
            VariantPoint("high", 1.0, Decimal(1), 2e-7, exact_latency_ms=Fraction(2, 10**7)),
        ]
    )
    rows = _table_rows(format_pareto(report), {"low", "high"})
    assert rows["low"][1] == "1.000000"
    assert rows["low"][2] == "1.00000000"
    assert rows["low"][3] == "0.0000001"
    assert rows["high"][3] == "0.0000002"
    assert rows["low"][4:] == ["yes", "-"]
    assert rows["high"][4:] == ["no", "low"]
    assert report.rows[0].latency_ms == 1e-7
    assert report.rows[1].latency_ms == 2e-7
