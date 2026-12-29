"""Fix round 68: calibration units and fail-closed configuration.

Grok burn 2026-12-29 findings, verified against the tree before each fix:

- round 2 F1-F3: split-conformal ``predict_pass``, the kappa pass cut, and
  calibration MAE read ``Decimal.from_float(0.1)`` apart from
  ``Decimal("0.1")`` while float ``0.1`` matched both.
- round 3 F1, round 6 F1/F2: a blank Anthropic key, an empty OpenAI model, or
  an empty OpenAI base URL failed every case at request time, so ``compare``
  passed its default gate on two all-error runs.
- round 3 F2, round 5 F1: an unclosed CSV quote swallowed later rows, and a
  row that stopped before ``reference`` loaded with an empty gold answer.
- round 6 F3, round 5 F6: the GitHub Action kept a UTF-8 BOM on a non-YAML
  template file and on a mock-rules file.
"""

import json
import os
import re
import textwrap
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest

from promptregress._numeric import aligned_decimals, group_spelling
from promptregress.calibration import calibrate
from promptregress.cli import main
from promptregress.conformal import calibrate_threshold, evaluate_threshold, predict_pass
from promptregress.loading import SuiteError, load_suite
from promptregress.providers import AnthropicProvider, OpenAICompatibleProvider, ProviderError

ROOT = Path(__file__).resolve().parent.parent
_BIN = Decimal.from_float(0.1)

# --- calibration units (round 2 F1-F3) ------------------------------------


def test_short_float_binary_value_reads_as_its_spelling_in_a_decimal_group() -> None:
    assert aligned_decimals([_BIN, Decimal("0.1")]) == [Decimal("0.1"), Decimal("0.1")]
    assert aligned_decimals([0.1, _BIN, Decimal("0.1")]) == [Decimal("0.1")] * 3
    assert group_spelling(_BIN) == Decimal("0.1")
    # A float whose shortest spelling drops digits keeps its binary value.
    third = Decimal.from_float(1 / 3)
    assert group_spelling(third) == third
    assert aligned_decimals([third, Decimal(str(1 / 3))])[0] != Decimal(str(1 / 3))


def test_conformal_pass_is_one_answer_for_one_number() -> None:
    scores = [0.1, Decimal("0.1"), _BIN, 0.9]
    labels = [0, 0, 0, 0]
    fit = calibrate_threshold(scores, labels, alpha=0.5)
    assert [predict_pass(s, fit.threshold) for s in (0.1, Decimal("0.1"), _BIN)] == [True] * 3
    evaluation = evaluate_threshold(scores, labels, fit.threshold)
    assert evaluation.n_false_pass == 4
    assert evaluation.false_pass_rate == 1.0
    assert predict_pass(Decimal("0.1"), _BIN) is True


def test_kappa_cut_does_not_split_a_float_from_its_decimal_spelling() -> None:
    as_float = calibrate([0.1, 0.9], [1.0, 1.0], threshold=_BIN)
    as_decimal = calibrate([Decimal("0.1"), 0.9], [1.0, 1.0], threshold=_BIN)
    assert (as_float.both_pass, as_float.kappa) == (2, 1.0)
    assert (as_decimal.both_pass, as_decimal.human_only, as_decimal.kappa) == (2, 0, 1.0)


def test_mae_is_zero_for_every_spelling_of_one_short_float() -> None:
    assert calibrate([0.1], [Decimal("0.1")]).mae == 0
    assert calibrate([_BIN], [Decimal("0.1")]).mae == 0
    assert calibrate([0.1], [_BIN]).mae == 0
    # Decimal.from_float(1/3) and Decimal(str(1/3)) are different numbers.
    assert calibrate([Decimal.from_float(1 / 3)], [Decimal(str(1 / 3))]).mae != 0


def test_large_binary_calibration_operand_keeps_its_units() -> None:
    big = 1e308
    # Floats above half the float range read as their binary value whatever
    # the other rows hold, so the Decimal.from_float spelling agrees with them.
    assert calibrate([big], [Decimal.from_float(big)]).mae == 0
    assert calibrate([Decimal.from_float(big)], [big]).mae == 0


# --- fail-closed provider configuration (round 3 F1, round 6 F1/F2) -------


def _suite(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "name": "one",
                "cases": [
                    {
                        "id": "c1",
                        "input": "q",
                        "reference": "GOOD",
                        "assertions": [{"kind": "exact_match"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("no request may be sent")

    monkeypatch.setattr("promptregress.providers.urllib.request.urlopen", refuse)


def test_openai_rejects_an_explicit_blank_model_or_base_url() -> None:
    for model in ("", "   "):
        with pytest.raises(ValueError, match="model must be a non-empty string"):
            OpenAICompatibleProvider(model=model)
    for base_url in ("", "  ", "/"):
        with pytest.raises(ValueError, match="base_url must be a non-empty URL"):
            OpenAICompatibleProvider(base_url=base_url)
    OpenAICompatibleProvider(model="m", base_url="http://127.0.0.1:9").check_config()


def test_openai_check_config_reads_blank_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMPTREGRESS_MODEL", "  ")
    with pytest.raises(ValueError, match="model must be a non-empty string"):
        OpenAICompatibleProvider().check_config()
    monkeypatch.delenv("PROMPTREGRESS_MODEL")
    monkeypatch.setenv("PROMPTREGRESS_BASE_URL", "\n")
    with pytest.raises(ValueError, match="base_url must be a non-empty URL"):
        OpenAICompatibleProvider().check_config()
    monkeypatch.delenv("PROMPTREGRESS_BASE_URL")
    OpenAICompatibleProvider().check_config()


def test_anthropic_check_config_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicProvider().check_config()
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicProvider(api_key=" \t").check_config()
    AnthropicProvider(api_key="k").check_config()
    # Construction alone still succeeds; the request-time check is unchanged.
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicProvider().complete("hi")


@pytest.mark.parametrize(
    ("flags", "env", "message"),
    [
        (["--provider", "anthropic"], {"ANTHROPIC_API_KEY": ""}, "ANTHROPIC_API_KEY is not set"),
        (["--provider", "anthropic", "--api-key", " "], {}, "ANTHROPIC_API_KEY is not set"),
        (["--provider", "openai", "--model", ""], {}, "model must be a non-empty string"),
        (["--provider", "openai", "--model", "   "], {}, "model must be a non-empty string"),
        (["--provider", "openai"], {"PROMPTREGRESS_MODEL": ""}, "model must be a non-empty"),
        (["--provider", "openai", "--base-url", ""], {}, "base_url must be a non-empty URL"),
        (["--provider", "openai"], {"PROMPTREGRESS_BASE_URL": " "}, "base_url must be a non-empty"),
    ],
)
def test_compare_exits_2_before_scoring_on_blank_provider_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    env: dict[str, str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    _no_network(monkeypatch)
    for name in ("ANTHROPIC_API_KEY", "PROMPTREGRESS_MODEL", "PROMPTREGRESS_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    suite = _suite(tmp_path / "suite.json")
    report = tmp_path / "cmp.json"
    extra = ["--api-key", "x"] if flags[1] == "openai" else []
    code = main(
        [
            "compare",
            str(suite),
            *flags,
            *extra,
            "--baseline-template",
            "{input}",
            "--candidate-template",
            "{input}",
            "--max-regression",
            "0",
            "--report-json",
            str(report),
        ]
    )
    assert code == 2
    assert message in capsys.readouterr().err
    assert not report.exists()
    assert not (tmp_path / ".promptregress").exists()


def test_run_exits_2_on_a_blank_anthropic_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _no_network(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            str(_suite(tmp_path / "s.json")),
            "--provider",
            "anthropic",
            "--config-name",
            "anth",
            "--out",
            str(out),
        ]
    )
    assert code == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
    assert not out.exists()


def test_matrix_rejects_an_openai_config_with_an_empty_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _no_network(monkeypatch)
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        json.dumps(
            [
                {"name": "remote", "provider": "openai", "model": "", "template": "{input}"},
                {"name": "local", "provider": "mock", "template": "{input}"},
            ]
        ),
        encoding="utf-8",
    )
    report = tmp_path / "m.json"
    code = main(
        ["matrix", str(_suite(tmp_path / "s.json")), str(matrix), "--report-json", str(report)]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "remote" in err and "model must be a non-empty string" in err
    assert not report.exists()


# --- CSV suites (round 3 F2, round 5 F1) ----------------------------------


def _csv(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8", newline="")
    return path


def test_csv_unclosed_quote_is_a_suite_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = _csv(tmp_path, "swallow.csv", 'id,input,reference\nc1,q1,"GOOD\nc2,q2,GOOD\n')
    with pytest.raises(SuiteError, match="malformed"):
        load_suite(bad)
    one = _csv(tmp_path, "one.csv", 'id,input,reference\nc1,q,"unterminated\n')
    with pytest.raises(SuiteError, match="malformed"):
        load_suite(one)
    assert main(["validate", str(bad)]) == 1
    assert "error" in capsys.readouterr().out
    good = _csv(tmp_path, "good.csv", 'id,input,reference\nc1,q1,"GO\nOD"\nc2,q2,GOOD\n')
    assert [case.reference for case in load_suite(good).cases] == ["GO\nOD", "GOOD"]
    trailing = _csv(tmp_path, "trailing.csv", 'id,input,reference\nc1,q,"GO"OD\n')
    with pytest.raises(SuiteError, match="malformed"):
        load_suite(trailing)
    quotes = _csv(tmp_path, "quotes.csv", 'id,input,reference\nc1,say "hi","a""b"\n')
    case = load_suite(quotes).cases[0]
    assert (case.input, case.reference) == ('say "hi"', 'a"b')


def test_csv_short_row_is_a_suite_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    short = _csv(tmp_path, "short.csv", "id,input,reference\nc1,q1\nc2,q2,GOOD\n")
    with pytest.raises(SuiteError, match=r"CSV row 1 \(c1\) is missing reference"):
        load_suite(short)
    assert main(["validate", str(short)]) == 1
    assert "missing reference" in capsys.readouterr().out
    empty = _csv(tmp_path, "empty.csv", "id,input,reference\nc1,q1,\n")
    assert load_suite(empty).cases[0].reference == ""


# --- GitHub Action BOMs (round 6 F3, round 5 F6) --------------------------


def _action_compare_script() -> str:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    match = re.search(r"python - <<'PY'\n(.*)\n        PY", text, re.S)
    assert match is not None
    lines = match.group(1).splitlines()
    return textwrap.dedent(
        "\n".join(line[8:] if line.startswith("        ") else line for line in lines)
    )


def _action_command(tmp_path: Path, baseline: Path, candidate: Path, rules: str) -> list[str]:
    captured: dict[str, list[str]] = {}

    class _Result:
        returncode = 0

    def fake_run(command: list[str], **_kwargs: object) -> _Result:
        captured["command"] = list(command)
        return _Result()

    env = {
        "SUITE": str(_suite(tmp_path / "suite.json")),
        "BASELINE_CONFIG": str(baseline),
        "CANDIDATE_CONFIG": str(candidate),
        "MAX_REGRESSION": "0",
        "PROVIDER": "mock",
        "MOCK_RULES": rules,
        "MOCK_DEFAULT": "",
        "REPORT_JSON": "",
        "REPORT_MD": "",
        "REPORT_HTML": "",
        "GITHUB_OUTPUT": str(tmp_path / "github-output.txt"),
    }
    with patch.dict(os.environ, env, clear=False):
        with patch("subprocess.run", fake_run):
            with pytest.raises(SystemExit) as exited:
                exec(
                    compile(_action_compare_script(), "action.py", "exec"), {"__name__": "__main__"}
                )
    assert exited.value.code == 0
    return captured["command"]


def test_action_strips_a_bom_from_template_and_mock_rules_files(tmp_path: Path) -> None:
    baseline = tmp_path / "bom.txt"
    baseline.write_bytes(b"\xef\xbb\xbf{input}")
    candidate = tmp_path / "plain.txt"
    candidate.write_text("{input}", encoding="utf-8")
    rules = tmp_path / "rules.json"
    rules.write_bytes(b'\xef\xbb\xbf[["q", "GOOD"]]')
    command = _action_command(tmp_path, baseline, candidate, str(rules))
    assert command[command.index("--baseline-template") + 1] == "{input}"
    assert command[command.index("--candidate-template") + 1] == "{input}"
    assert json.loads(command[command.index("--mock-rules") + 1]) == [["q", "GOOD"]]
