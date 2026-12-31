"""Rank two or more named configs on one suite.

The best config is the highest mean score. Equal means are broken by config
name, ascending, so the reference row is stable. Every other row reports
``mean(this - best)`` on the paired case scores, with a bootstrap confidence
interval from :func:`promptregress.stats.compare_runs`. The best row's
difference is 0 with a point interval. This is a ranking, not a gate.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from promptregress._numeric import (
    SpellingGroup,
    format_fraction,
    mean_latency_numbers,
    uses_decimal_spelling,
)
from promptregress.cache import ResponseCache
from promptregress.gate import _decision_places, _fmt_vs_zero
from promptregress.junit_xml import atomic_write_text
from promptregress.loading import (
    YAMLIntegerError,
    _dumps_with_decimals,
    _json_score_difference,
    has_line_break,
    loads_strict_yaml,
    strip_utf8_bom_text,
)
from promptregress.models import RunResult, Suite
from promptregress.providers import Provider, provider_model_name
from promptregress.runner import run_suite
from promptregress.stats import compare_runs, paired_bootstrap_ci

_PROVIDER_KINDS = {"mock", "echo", "openai"}


class MatrixError(ValueError):
    """The matrix file or the requested comparison is not usable."""


@dataclass(frozen=True)
class MatrixConfig:
    """One named config inside a matrix file.

    ``mock_rules`` and ``mock_default`` are ``None`` when the file does not
    set them, so the CLI can fall back to its own flags. An explicit empty
    rule list is an empty tuple, not ``None``.
    """

    name: str
    provider: str
    template: str
    model: str | None = None
    mock_rules: tuple[tuple[str, str], ...] | None = None
    mock_default: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None


@dataclass(frozen=True)
class MatrixRow:
    """One config after ranking, including its difference from the best.

    ``exact_mean_score`` is the exact mean the ranking sorted on, in the
    matrix's shared score units. ``mean_score`` is that mean rounded to a
    float. ``None`` on a hand-built row means ``mean_score`` is exact.
    """

    rank: int
    name: str
    provider: str
    model: str
    template: str
    mean_score: float
    pass_rate: float
    diff_vs_best: float
    ci_low: float
    ci_high: float
    exact_mean_score: Fraction | None = None


@dataclass(frozen=True)
class MatrixResult:
    """Ranking of a matrix. ``rows`` is best-first."""

    suite_name: str
    best_name: str
    rows: list[MatrixRow]
    n_boot: int
    seed: int
    alpha: float
    ci_method: str


def load_matrix(path: str | Path) -> list[MatrixConfig]:
    """Load two or more named configs from a YAML list or mapping.

    A list uses each object's ``name``. A mapping uses the keys as names.
    Provider, model, and template are the config. ``provider`` is ``mock``,
    ``echo``, or ``openai``. ``model`` may be omitted.
    """
    matrix_path = Path(path)
    if not matrix_path.is_file():
        raise MatrixError(f"Matrix file not found: {matrix_path}")
    try:
        # utf-8-sig (+ residual / per-line BOM strip) matches suite/pricing
        # YAML: a double BOM or a mid-file Windows-chunk BOM must not glue
        # onto a config name as U+FEFF.
        text = strip_utf8_bom_text(matrix_path.read_text(encoding="utf-8-sig"), yaml_comments=True)
    except UnicodeError as exc:
        raise MatrixError(f"Matrix file {matrix_path} is not valid UTF-8: {exc}") from exc
    mapping_nodes: dict[int, yaml.MappingNode] = {}
    try:
        loaded = loads_strict_yaml(text, mapping_nodes=mapping_nodes)
    except RecursionError as exc:
        raise MatrixError(f"{matrix_path}: invalid YAML: document is too deeply nested") from exc
    except YAMLIntegerError as exc:
        field = _yaml_integer_field(text, exc.node)
        where = f"{matrix_path}:{exc.node.start_mark.line + 1}"
        raise MatrixError(f"{where}: invalid YAML {field}: {exc.problem}") from exc
    except yaml.YAMLError as exc:
        raise MatrixError(f"Matrix file is not valid YAML: {exc}") from exc
    raw_items = _raw_items(loaded, matrix_path)
    if len(raw_items) < 2:
        raise MatrixError("A matrix needs at least two named configs")
    configs: list[MatrixConfig] = []
    seen: set[str] = set()
    for index, (name, body) in enumerate(raw_items):
        configs.append(_config_from_body(name, body, index, matrix_path, mapping_nodes[id(body)]))
        if name in seen:
            raise MatrixError(f"Duplicate matrix config name {name!r}")
        seen.add(name)
    return configs


def _yaml_integer_field(text: str, target: yaml.Node) -> str:
    # Compose the source again to include tagged collections and retain the
    # original field locations when construction has flattened YAML merges.
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    pending: list[tuple[yaml.Node, tuple[str, ...], bool]] = [(root, (), False)]
    seen: set[yaml.Node] = set()
    while pending:
        node, fields, is_key = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if isinstance(node, yaml.ScalarNode) and node.start_mark.index == target.start_mark.index:
            if is_key:
                return f"mapping key in field {'.'.join(fields)!r}" if fields else "mapping key"
            if fields:
                field = f"field {fields[-1]!r}"
                return f"{field} in {'.'.join(fields[:-1])!r}" if len(fields) > 1 else field
            return "integer"
        if isinstance(node, yaml.SequenceNode):
            pending.extend((item, fields, is_key) for item in reversed(node.value))
        elif isinstance(node, yaml.MappingNode):
            for key, value in reversed(node.value):
                # Skip top-level config names in the field path.
                value_fields = fields
                if node is not root and isinstance(key, yaml.ScalarNode):
                    value_fields += (key.value,)
                pending.append((value, value_fields, False))
                pending.append((key, fields, True))
    return "integer"


def run_matrix(
    suite: Suite,
    entries: Sequence[tuple[MatrixConfig, Provider]],
    *,
    cache: ResponseCache | None = None,
    max_workers: int = 1,
    n_boot: int = 2000,
    seed: int = 13,
    alpha: float = 0.05,
    ci_method: str = "percentile",
) -> MatrixResult:
    """Run every config and rank the runs by mean score.

    Bad bootstrap arguments (``n_boot``, ``seed``, ``alpha``, ``ci_method``)
    raise before any provider call or cache write, with the errors
    :func:`rank_runs` would raise after scoring every config.
    """
    if len(entries) < 2:
        raise MatrixError("A matrix needs at least two named configs")
    # Empty diffs: the shared helper validates its arguments, then returns
    # without resampling, so the check costs nothing for a large n_boot.
    paired_bootstrap_ci([], n_boot=n_boot, seed=seed, alpha=alpha, method=ci_method)
    finished: list[tuple[MatrixConfig, RunResult, str]] = []
    for config, provider in entries:
        result = run_suite(
            suite,
            provider,
            config.name,
            prompt_template=config.template,
            cache=cache,
            max_workers=max_workers,
        )
        finished.append((config, result, provider_model_name(provider)))
    return rank_runs(
        finished,
        suite_name=suite.name,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        ci_method=ci_method,
    )


def rank_runs(
    finished: Sequence[tuple[MatrixConfig, RunResult, str]],
    *,
    suite_name: str,
    n_boot: int = 2000,
    seed: int = 13,
    alpha: float = 0.05,
    ci_method: str = "percentile",
) -> MatrixResult:
    """Rank runs that have already been scored.

    ``finished`` is ``(config, run, model name)``. The best run is the
    reference for every paired difference, including its own.
    """
    if len(finished) < 2:
        raise MatrixError("A matrix needs at least two named configs")
    # Use one score unit throughout the matrix when a decimal spelling is in
    # play, including the paired comparisons. Otherwise the reference can
    # change with the numeric types of the two runs. Decimal.from_float(x)
    # whose shortest spelling differs from x is that float: rewriting it
    # through Decimal(str(x)) would split one value into two ranks.
    # Decimal("0.25") is that float's own spelling and must not do so either.
    scores = [case.score for _, run, _ in finished for case in run.results]
    if any(uses_decimal_spelling(score) for score in scores):
        spelling = SpellingGroup(scores)
        finished = [
            (
                config,
                replace(
                    run,
                    results=[
                        replace(case, score=spelling.unit(case.score)) for case in run.results
                    ],
                ),
                model,
            )
            for config, run, model in finished
        ]
    ordered = sorted(finished, key=lambda item: (-item[1]._exact_mean_score(), item[0].name))
    best_config, best_run, _best_model = ordered[0]
    rows: list[MatrixRow] = []
    for rank, (config, run, model) in enumerate(ordered, start=1):
        comparison = compare_runs(
            best_run,
            run,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
            ci_method=ci_method,
        )
        rows.append(
            MatrixRow(
                rank=rank,
                name=config.name,
                provider=config.provider,
                model=model,
                template=config.template,
                mean_score=run.mean_score,
                pass_rate=run.pass_rate,
                diff_vs_best=comparison.mean_diff,
                ci_low=comparison.ci_low,
                ci_high=comparison.ci_high,
                exact_mean_score=run._exact_mean_score(),
            )
        )
    return MatrixResult(
        suite_name=suite_name,
        best_name=best_config.name,
        rows=rows,
        n_boot=n_boot,
        seed=seed,
        alpha=float(alpha),
        ci_method=ci_method,
    )


def matrix_to_dict(result: MatrixResult) -> dict[str, Any]:
    """JSON-ready ranking.

    ``mean_score`` is the float mean. When two rows have the same float mean
    but different exact means, every ``mean_score`` is the exact mean
    instead (a float when its JSON spelling is exact, otherwise a decimal),
    so the published means show the order the ranking used.
    """
    means = _published_means(result.rows)
    return {
        "suite_name": result.suite_name,
        "best": result.best_name,
        "n_boot": result.n_boot,
        "seed": result.seed,
        "alpha": result.alpha,
        "ci_method": result.ci_method,
        "rows": [
            {
                "rank": row.rank,
                "name": row.name,
                "provider": row.provider,
                "model": row.model,
                "template": row.template,
                "mean_score": mean,
                "pass_rate": row.pass_rate,
                "diff_vs_best": _json_score_difference(row.diff_vs_best),
                "ci_low": _json_score_difference(row.ci_low),
                "ci_high": _json_score_difference(row.ci_high),
            }
            for row, mean in zip(result.rows, means, strict=True)
        ],
    }


def render_matrix_markdown(result: MatrixResult) -> str:
    """Markdown ranking table, including a trailing newline."""
    level = int(round((1.0 - result.alpha) * 100))
    lines = [
        "# PromptRegress matrix",
        "",
        f"Suite: `{_cell(result.suite_name)}`",
        "",
        f"Best: `{_cell(result.best_name)}`",
        "",
        "Diff vs best is the mean of this config's case score minus the best",
        "config's case score. The interval is a bootstrap CI for that mean.",
        "Ties on the mean score are broken by config name.",
        "",
        f"| Rank | Config | Mean score | Pass rate | Diff vs best | {level}% CI low | "
        f"{level}% CI high |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row, mean in zip(result.rows, _mean_cells(result.rows), strict=True):
        lines.append(
            f"| {row.rank} | {_cell(row.name)} | {mean} | "
            f"{row.pass_rate:.6f} | {_fmt_vs_zero(row.diff_vs_best)} | "
            f"{_fmt_vs_zero(row.ci_low)} | {_fmt_vs_zero(row.ci_high)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _exact_mean(row: MatrixRow) -> Fraction:
    return row.exact_mean_score if row.exact_mean_score is not None else Fraction(row.mean_score)


def _floats_show_ranking(rows: Sequence[MatrixRow]) -> bool:
    """True when equal float means always have equal exact means."""
    seen: dict[float, Fraction] = {}
    for row in rows:
        exact = _exact_mean(row)
        if seen.setdefault(row.mean_score, exact) != exact:
            return False
    return True


def _published_means(rows: Sequence[MatrixRow]) -> list[float | Decimal]:
    if _floats_show_ranking(rows):
        return [row.mean_score for row in rows]
    return mean_latency_numbers([_exact_mean(row) for row in rows])


def _mean_cells(rows: Sequence[MatrixRow]) -> list[str]:
    """Mean score cells: six places, more when six would hide a result.

    A nonzero mean never prints as zero, and adjacent distinct means never
    print alike. When two rows share a float mean but not an exact mean, the
    cells print the exact means at one shared precision instead.
    """
    if not _floats_show_ranking(rows):
        return _exact_mean_cells(rows)
    mean_places = {row.mean_score: _decision_places(row.mean_score, 0.0) for row in rows}
    for left, right in pairwise(rows):
        if left.mean_score != right.mean_score:
            places = _decision_places(left.mean_score, right.mean_score)
            mean_places[left.mean_score] = max(mean_places[left.mean_score], places)
            mean_places[right.mean_score] = max(mean_places[right.mean_score], places)
    return [f"{row.mean_score:.{mean_places[row.mean_score]}f}" for row in rows]


def _exact_mean_cells(rows: Sequence[MatrixRow]) -> list[str]:
    exact = [_exact_mean(row) for row in rows]
    distinct = sorted(set(exact))
    agreed: dict[Fraction, str] | None = None
    for places in range(6, 360):
        texts = {value: format_fraction(value, places) for value in distinct}
        shown = [Decimal(texts[value]) for value in distinct]
        if any(left >= right for left, right in pairwise(shown)):
            continue
        if any(
            number.is_zero() != (value == 0) for value, number in zip(distinct, shown, strict=True)
        ):
            continue
        if all(
            float(texts[value]) == row.mean_score for value, row in zip(exact, rows, strict=True)
        ):
            return [texts[value] for value in exact]
        if agreed is None:
            agreed = texts
    if agreed is not None:
        return [agreed[value] for value in exact]
    return [str(number) for number in mean_latency_numbers(exact)]


def write_matrix_json(result: MatrixResult, path: str | Path) -> None:
    """Write the ranking as indented JSON."""
    _write(path, render_matrix_json(result))


def render_matrix_json(result: MatrixResult) -> str:
    """Return the ranking as indented JSON with a trailing newline."""
    return _dumps_with_decimals(matrix_to_dict(result), indent=2, allow_nan=False) + "\n"


def write_matrix_markdown(result: MatrixResult, path: str | Path) -> None:
    """Write the Markdown ranking table."""
    _write(path, render_matrix_markdown(result))


def _raw_items(loaded: Any, path: Path) -> list[tuple[str, Any]]:
    if isinstance(loaded, list):
        items: list[tuple[str, Any]] = []
        for index, body in enumerate(loaded):
            if not isinstance(body, dict):
                raise MatrixError(f"{path}: config {index} must be a mapping")
            name = body.get("name")
            if not isinstance(name, str) or name.strip() == "":
                raise MatrixError(f"{path}: config {index} needs a non-empty name")
            if has_line_break(name):
                raise MatrixError(f"{path}: config name {name!r} must be a single line")
            items.append((name, body))
        return items
    if isinstance(loaded, dict):
        items = []
        for name, body in loaded.items():
            if not isinstance(name, str) or name.strip() == "":
                raise MatrixError(f"{path}: config names must be non-empty strings")
            if has_line_break(name):
                raise MatrixError(f"{path}: config name {name!r} must be a single line")
            if not isinstance(body, dict):
                raise MatrixError(f"{path}: config {name!r} must be a mapping")
            items.append((name, body))
        return items
    raise MatrixError(f"{path}: matrix must be a list or a mapping of configs")


def _config_from_body(
    name: str, body: dict[str, Any], index: int, path: Path, node: yaml.MappingNode
) -> MatrixConfig:
    provider = body.get("provider")
    if not isinstance(provider, str) or provider not in _PROVIDER_KINDS:
        raise MatrixError(f"Config {name!r} provider must be one of: mock, echo, openai")
    template = body.get("template")
    if not isinstance(template, str):
        raise MatrixError(f"Config {name!r} needs a string template")
    model = _optional_str(body, "model", name)
    api_key = _optional_str(body, "api_key", name)
    base_url = _optional_str(body, "base_url", name)
    mock_default = _optional_str(body, "mock_default", name)
    timeout = _optional_timeout(body, name, path, node)
    mock_rules: tuple[tuple[str, str], ...] | None
    if "mock_rules" not in body or body["mock_rules"] is None:
        mock_rules = None
    else:
        mock_rules = tuple(_rule_list(body["mock_rules"], name))
    listed_name = body.get("name", name)
    if listed_name != name:
        raise MatrixError(f"Config {index} name {listed_name!r} does not match {name!r}")
    return MatrixConfig(
        name=name,
        provider=provider,
        template=template,
        model=model,
        mock_rules=mock_rules,
        mock_default=mock_default,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )


def _optional_str(body: dict[str, Any], key: str, name: str) -> str | None:
    if key not in body or body[key] is None:
        return None
    value = body[key]
    if not isinstance(value, str):
        raise MatrixError(f"Config {name!r} field {key} must be a string")
    return value


def _optional_timeout(
    body: dict[str, Any], name: str, path: Path, node: yaml.MappingNode
) -> float | None:
    if "timeout" not in body or body["timeout"] is None:
        return None
    value = body["timeout"]
    problem = f"Config {name!r} timeout must be a positive finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MatrixError(problem)
    try:
        timeout = float(value)
    except OverflowError as exc:
        mark = next(
            value_node.start_mark
            for key, value_node in reversed(node.value)
            if isinstance(key, yaml.ScalarNode) and key.value == "timeout"
        )
        raise MatrixError(
            f"{path}:{mark.line + 1}: config {name!r} field 'timeout' must fit in a float"
        ) from exc
    # ``.nan`` / ``.inf`` pass ``<= 0``; the HTTP clients reject them, so
    # the loader does too (a mock config would otherwise rank with them).
    if not math.isfinite(timeout) or timeout <= 0:
        raise MatrixError(problem)
    return timeout


def _rule_list(raw: Any, name: str) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise MatrixError(f"Config {name!r} mock_rules must be a list of pairs")
    rules: list[tuple[str, str]] = []
    for index, item in enumerate(raw):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            raise MatrixError(f"Config {name!r} mock_rules item {index} must be a pair of strings")
        rules.append((item[0], item[1]))
    return rules


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _write(path: str | Path, text: str) -> None:
    """Write ``text`` atomically. A short write leaves the previous file in place."""
    atomic_write_text(path, text)
