"""Fix round 69: duplicate JSON/YAML keys, scoring-before-validation, audit units.

Grok burn 2026-12-29 findings, verified against the tree before each fix:

- round 1 F1-F3: provider response JSON, calibration JSONL, and response-cache
  files kept the last copy of a repeated key, so a completion, its usage, a
  ``human_score``, or a cached response could silently change.
- round 3 F4: the GitHub Action's YAML config kept the last ``template``.
- round 3 F5: matrix ``timeout: .nan`` / ``.inf`` loaded and a mock matrix ranked.
- round 3 F6, round 5 F2-F5: bad gate budgets, matrix bootstrap flags,
  pairwise-judge flags, a missing embedder extra, and calibrate's
  ``--conformal-alpha`` / ``--threshold`` were rejected only after every
  case was scored (and written to ``--cache``).
- round 2 F4: suite audit refused two copies of a config whose stored
  ``0.1`` differed only as float vs ``Decimal("0.1")``.
- round 6 F5/F6: GUIDE documented the old ``%3B`` comma escape, and README /
  ``synth --help`` said every output format copies assertions and weights.
"""

import json
import os
import re
import textwrap
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from promptregress.audit import audit_runs
from promptregress.cache import ResponseCache
from promptregress.calibration import (
    CalibrationExample,
    calibrate_examples,
    load_calibration_jsonl,
)
from promptregress.cli import build_parser, main
from promptregress.matrix import MatrixConfig, MatrixError, load_matrix, run_matrix
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult, Suite
from promptregress.providers import (
    AnthropicProvider,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
)
from promptregress.runner import run_suite

ROOT = Path(__file__).resolve().parent.parent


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


def _cache_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json")) if directory.exists() else []


# --- provider response JSON (round 1 F1) ----------------------------------


class _Response:
    status = 200

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def getcode(self) -> int:
        return 200

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


def _serve(bodies: list[str]) -> Any:
    remaining = list(bodies)

    def fake_urlopen(*_args: object, **_kwargs: object) -> _Response:
        return _Response(remaining.pop(0))

    return patch.object(urllib.request, "urlopen", fake_urlopen)


def _openai(max_retries: int = 1) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        api_key="k", model="m", base_url="http://x", max_retries=max_retries, backoff_base=0.0
    )


def _anthropic(max_retries: int = 1) -> AnthropicProvider:
    return AnthropicProvider(api_key="k", model="m", max_retries=max_retries, backoff_base=0.0)


@pytest.mark.parametrize(
    ("body", "key"),
    [
        (
            '{"choices":[{"message":{"content":"GOOD"}}],'
            '"choices":[{"message":{"content":"BAD"}}]}',
            "choices",
        ),
        (
            '{"choices":[{"message":{"content":"GOOD"}}],'
            '"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},'
            '"usage":{"prompt_tokens":50,"completion_tokens":50,"total_tokens":100}}',
            "usage",
        ),
        ('{"choices":[{"message":{"content":"GOOD","content":"BAD"}}]}', "content"),
    ],
    ids=["choices", "usage", "nested-content"],
)
def test_openai_response_duplicate_key_is_a_provider_error(body: str, key: str) -> None:
    with _serve([body]):
        with pytest.raises(ProviderError, match=f"duplicate key '{key}'"):
            _openai().complete_detailed("q")


def test_openai_unique_response_still_parses_and_duplicate_is_retried() -> None:
    good = (
        '{"choices":[{"message":{"content":"GOOD"}}],'
        '"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}'
    )
    with _serve([good]):
        completion = _openai().complete_detailed("q")
    assert completion.text == "GOOD"
    assert (completion.usage.prompt_tokens, completion.usage.total_tokens) == (1, 3)
    dup = '{"choices":[{"message":{"content":"GOOD"}}],"choices":[{"message":{"content":"BAD"}}]}'
    with _serve([dup, good]):
        assert _openai(max_retries=2).complete("q") == "GOOD"


def test_anthropic_response_duplicate_key_is_a_provider_error() -> None:
    dup = '{"content":[{"type":"text","text":"GOOD"}],"content":[{"type":"text","text":"BAD"}]}'
    with _serve([dup]):
        with pytest.raises(ProviderError, match="duplicate key 'content'"):
            _anthropic().complete("q")
    with _serve(['{"content":[{"type":"text","text":"GOOD"}]}']):
        assert _anthropic().complete("q") == "GOOD"


# --- calibration JSONL (round 1 F2) ---------------------------------------


def test_calibration_jsonl_duplicate_key_names_the_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        '{"input":"q","output":"JUDGE","human_score":1}\n'
        '{"input":"q2","output":"JUDGE","human_score":1,"human_score":0}\n',
        encoding="utf-8",
    )
    message = r"dup\.jsonl:2: invalid JSON: duplicate key 'human_score'"
    with pytest.raises(ValueError, match=message):
        load_calibration_jsonl(dup)
    flags = ["--rubric", "grade", "--judge-provider", "mock", "--mock-default", "1"]
    code = main(["calibrate", str(dup), *flags])
    assert code == 2
    assert "duplicate key 'human_score'" in capsys.readouterr().err
    uniq = tmp_path / "uniq.jsonl"
    uniq.write_text('{"input":"q","output":"JUDGE","human_score":0.5}\n', encoding="utf-8")
    assert load_calibration_jsonl(uniq)[0].human_score == Decimal("0.5")


# --- response cache (round 1 F3) ------------------------------------------


def test_cache_file_with_duplicate_response_is_a_miss(tmp_path: Path) -> None:
    suite = Suite(
        name="s",
        cases=[
            Case(
                id="c1",
                input="q",
                reference="GOOD",
                assertions=[AssertionSpec(kind="exact_match")],
            )
        ],
    )
    first = MockProvider(rules=[("q", "GOOD")], default="BAD")
    run_suite(suite, first, "cfg", cache=ResponseCache(tmp_path))
    (entry,) = _cache_files(tmp_path)
    text = entry.read_text(encoding="utf-8")
    assert '"response": "GOOD"' in text
    entry.write_text(
        text.replace('"response": "GOOD"', '"response": "GOOD", "response": "BAD"'),
        encoding="utf-8",
    )
    cache = ResponseCache(tmp_path)
    assert cache.get_record("mock", "mock", "q") is None
    assert cache.misses == 1
    second = MockProvider(rules=[("q", "GOOD")], default="BAD")
    result = run_suite(suite, second, "cfg", cache=ResponseCache(tmp_path))
    assert second.call_count == 1
    assert result.results[0].output == "GOOD"
    assert result.results[0].score == 1.0
    assert result.results[0].cached is False


# --- GitHub Action YAML (round 3 F4) --------------------------------------


def _action_compare_script() -> str:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    match = re.search(r"python - <<'PY'\n(.*)\n        PY", text, re.S)
    assert match is not None
    lines = match.group(1).splitlines()
    return textwrap.dedent(
        "\n".join(line[8:] if line.startswith("        ") else line for line in lines)
    )


def _run_action(tmp_path: Path, baseline: Path, candidate: Path) -> tuple[int, list[str]]:
    captured: list[str] = []

    class _Result:
        returncode = 0

    def fake_run(command: list[str], **_kwargs: object) -> _Result:
        captured.extend(command)
        return _Result()

    env = {
        "SUITE": str(_suite(tmp_path / "suite.json")),
        "BASELINE_CONFIG": str(baseline),
        "CANDIDATE_CONFIG": str(candidate),
        "MAX_REGRESSION": "0",
        "PROVIDER": "mock",
        "MOCK_RULES": "",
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
    code = exited.value.code
    assert isinstance(code, int)
    return code, captured


def test_action_yaml_duplicate_template_fails_the_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dup = tmp_path / "base.yaml"
    dup.write_text(
        'template: "Answer completely.\\n{input}"\n'
        'template: "Answer briefly.\\n{input}"\n'
        "provider: mock\n",
        encoding="utf-8",
    )
    cand = tmp_path / "cand.yaml"
    cand.write_text('template: "Answer briefly.\\n{input}"\nprovider: mock\n', encoding="utf-8")
    code, command = _run_action(tmp_path, dup, cand)
    assert code == 2
    assert command == []
    err = capsys.readouterr().err
    assert "is not valid YAML" in err
    assert "duplicate key 'template'" in err
    assert "exit-code=2" in (tmp_path / "github-output.txt").read_text(encoding="utf-8")


def test_action_yaml_unique_keys_and_merge_still_load(tmp_path: Path) -> None:
    base = tmp_path / "base.yml"
    base.write_text(
        'defaults: &d\n  provider: mock\ntemplate: "Answer completely.\\n{input}"\n<<: *d\n',
        encoding="utf-8",
    )
    cand = tmp_path / "cand.yaml"
    cand.write_text('template: "Answer briefly.\\n{input}"\nprovider: mock\n', encoding="utf-8")
    code, command = _run_action(tmp_path, base, cand)
    assert code == 0
    assert command[command.index("--baseline-template") + 1] == "Answer completely.\n{input}"
    assert command[command.index("--candidate-template") + 1] == "Answer briefly.\n{input}"


# --- matrix timeout (round 3 F5) ------------------------------------------


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf", "0", "-1"])
def test_matrix_timeout_must_be_positive_and_finite(tmp_path: Path, value: str) -> None:
    path = tmp_path / "mx.yaml"
    path.write_text(
        "- name: a\n  provider: mock\n  template: '{input}'\n"
        f"  timeout: {value}\n"
        "- name: b\n  provider: mock\n  template: '{input}'\n",
        encoding="utf-8",
    )
    with pytest.raises(MatrixError, match="timeout must be a positive finite number"):
        load_matrix(path)


def test_matrix_finite_timeout_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "mx.yaml"
    path.write_text(
        "- name: a\n  provider: mock\n  template: '{input}'\n  timeout: 2.5\n"
        "- name: b\n  provider: mock\n  template: '{input}'\n",
        encoding="utf-8",
    )
    assert load_matrix(path)[0].timeout == 2.5


# --- validation before scoring (round 3 F6, round 5 F2-F5) ----------------


def _compare_args(tmp_path: Path, cache: Path) -> list[str]:
    return [
        "compare",
        str(_suite(tmp_path / "suite.json")),
        "--provider",
        "mock",
        "--mock-default",
        "GOOD",
        "--baseline-template",
        "{input}",
        "--candidate-template",
        "x {input}",
        "--no-history",
        "--cache",
        str(cache),
        "--report-json",
        str(tmp_path / "cmp.json"),
    ]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--max-regression", "nan"], "max_regression must be a finite number"),
        (["--max-regression", "inf"], "max_regression must be a finite number"),
        (["--min-pass-rate", "nan"], "min_candidate_pass_rate must be a finite number"),
        (["--max-mean-drift", "nan"], "max_mean_drift must be a finite number"),
        (["--max-cost-usd", "nan"], "max_cost_usd must be a finite number"),
        (["--max-p95-latency-ms", "nan"], "max_p95_latency_ms must be a finite number"),
        (["--pairwise-judge"], "--pairwise-judge requires --judge-provider"),
        (
            ["--pairwise-judge", "--judge-provider", "mock"],
            "--pairwise-judge requires --judge-rubric",
        ),
        (
            [
                "--pairwise-judge",
                "--judge-provider",
                "openai",
                "--judge-rubric",
                "grade",
                "--timeout",
                "nan",
            ],
            "timeout must be a positive finite number",
        ),
    ],
)
def test_compare_bad_flags_exit_2_before_scoring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str], message: str
) -> None:
    cache = tmp_path / "cache"
    assert main([*_compare_args(tmp_path, cache), *flags]) == 2
    assert message in capsys.readouterr().err
    assert _cache_files(cache) == []
    assert not (tmp_path / "cmp.json").exists()


def test_compare_missing_embedder_extra_exits_2_before_scoring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("promptregress.cluster")
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("sentence-transformers is installed")
    cache = tmp_path / "cache"
    code = main([*_compare_args(tmp_path, cache), "--embedder", "sentence-transformer"])
    assert code == 2
    assert "promptregress[ml]" in capsys.readouterr().err
    assert _cache_files(cache) == []


def test_compare_valid_flags_still_score_and_gate(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    code = main(
        [
            *_compare_args(tmp_path, cache),
            "--max-regression",
            "0",
            "--max-cost-usd",
            "1",
            "--max-p95-latency-ms",
            "1000",
            "--max-mean-drift",
            "2",
            "--min-pass-rate",
            "0.5",
            "--pairwise-judge",
            "--judge-provider",
            "mock",
            "--judge-rubric",
            "grade",
        ]
    )
    # The mock run has no price table, so the set cost budget fails the gate
    # (exit 1); every other check ran on real scores.
    assert code == 1
    payload = json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))
    assert payload["pairwise"] is not None
    assert len(_cache_files(cache)) == 2


def _matrix_entries() -> list[tuple[MatrixConfig, MockProvider]]:
    return [
        (MatrixConfig(name=name, provider="mock", template=template), MockProvider(default="GOOD"))
        for name, template in (("a", "{input}"), ("b", "x {input}"))
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_boot": 0}, "n_boot must be an integer >= 1"),
        ({"n_boot": -1}, "n_boot must be an integer >= 1"),
        ({"alpha": float("nan")}, r"alpha must be in \[0, 1\)"),
        ({"alpha": 1.0}, r"alpha must be in \[0, 1\)"),
        ({"ci_method": "nope"}, "method must be 'percentile' or 'bca'"),
    ],
)
def test_run_matrix_bad_bootstrap_args_raise_before_any_call(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    suite = Suite(
        name="s",
        cases=[
            Case(id="c1", input="q", reference="GOOD", assertions=[AssertionSpec("exact_match")])
        ],
    )
    entries = _matrix_entries()
    cache = ResponseCache(tmp_path / "cache")
    with pytest.raises(ValueError, match=message):
        run_matrix(suite, entries, cache=cache, **kwargs)
    assert [provider.call_count for _, provider in entries] == [0, 0]
    assert _cache_files(tmp_path / "cache") == []


def test_matrix_cli_bad_n_boot_writes_no_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mx = tmp_path / "mx.yaml"
    mx.write_text(
        "- name: a\n  provider: mock\n  template: '{input}'\n  mock_default: GOOD\n"
        "- name: b\n  provider: mock\n  template: 'x {input}'\n  mock_default: GOOD\n",
        encoding="utf-8",
    )
    suite = _suite(tmp_path / "suite.json")
    cache = tmp_path / "cache"
    assert main(["matrix", str(suite), str(mx), "--n-boot", "0", "--cache", str(cache)]) == 2
    assert "n_boot must be an integer >= 1" in capsys.readouterr().err
    assert _cache_files(cache) == []
    assert main(["matrix", str(suite), str(mx), "--cache", str(cache)]) == 0
    assert len(_cache_files(cache)) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"conformal_alpha": 0}, r"alpha must be in \(0, 1\)"),
        ({"conformal_alpha": 1}, r"alpha must be in \(0, 1\)"),
        ({"conformal_alpha": float("nan")}, r"alpha must be in \(0, 1\)"),
        ({"threshold": Decimal("NaN")}, "threshold must be a finite number"),
        ({"threshold": float("inf")}, "threshold must be a finite number"),
    ],
)
def test_calibrate_examples_bad_flags_raise_before_judging(
    kwargs: dict[str, Any], message: str
) -> None:
    examples = load_calibration_jsonl(ROOT / "examples" / "calibrate" / "labels.jsonl")
    judge = MockProvider(default="1")
    with pytest.raises(ValueError, match=message):
        calibrate_examples(examples, judge, "grade", **kwargs)
    assert judge.call_count == 0


def test_calibrate_examples_valid_flags_still_judge_every_row() -> None:
    examples = [
        CalibrationExample(input="q", output="o", human_score=1.0, reference=None),
        CalibrationExample(input="q2", output="o2", human_score=1.0, reference=None),
    ]
    judge = MockProvider(default="1")
    report = calibrate_examples(examples, judge, "grade", conformal_alpha=0.5)
    assert judge.call_count == 2
    assert report.n == 2


# --- suite audit score units (round 2 F4) ---------------------------------


def _run(name: str, scores: list[float | Decimal], passed: list[int]) -> RunResult:
    return RunResult(
        "suite",
        name,
        [
            CaseResult(f"c{i}", "out", {}, score, bool(bit), 1.0)
            for i, (score, bit) in enumerate(zip(scores, passed, strict=True))
        ],
    )


def _audit_pool(first_score: float | Decimal) -> list[RunResult]:
    return [
        _run("baseA", [0.1, 1, 1, 0, 0], [0, 1, 1, 0, 0]),
        _run("candA", [0.2, 1, 0, 0, 0], [0, 1, 0, 0, 0]),
        _run("baseA", [first_score, 1, 1, 0, 0], [0, 1, 1, 0, 0]),
        _run("baseB", [0.9, 0.8, 0.1, 0.2, 0.3], [1, 1, 0, 0, 0]),
        _run("candB", [0.7, 0.6, 0.1, 0.2, 0.4], [1, 1, 0, 0, 0]),
    ]


@pytest.mark.parametrize(
    "copy", [Decimal("0.1"), Decimal.from_float(0.1), 0.1], ids=["decimal", "from-float", "float"]
)
def test_audit_float_and_decimal_copies_of_a_config_are_one_config(copy: float | Decimal) -> None:
    report = audit_runs(_audit_pool(copy))
    assert report.n_configs == 4
    assert [item.config for item in report.duplicates_ignored] == ["baseA"]


def test_audit_different_score_for_a_config_still_raises() -> None:
    with pytest.raises(ValueError, match="different case scores or pass bits"):
        audit_runs(_audit_pool(Decimal("0.2")))


# --- docs (round 6 F5/F6) -------------------------------------------------


def test_guide_documents_the_live_comma_escape() -> None:
    guide = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    assert "`,` as `%2C`" in guide
    assert "%3B" not in guide


def test_synth_docs_state_the_csv_and_jsonl_limits() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "References, assertions, tags, and scoring weights are copied." not in readme
    assert "a `.csv` output keeps only `id`, `input`, and `reference`" in readme
    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if action.__class__.__name__ == "_SubParsersAction"
    )
    description = subparsers.choices["synth"].description or ""
    assert "A .csv output keeps only id, input, and reference" in description
    assert ".jsonl drops scoring weights" in description
