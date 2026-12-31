"""JSON, Markdown, and HTML writers for a paired comparison."""

import html
import json
import math
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import pvariance
from typing import Any

from promptregress._numeric import (
    exact_decimal_number,
    fraction_to_float,
    mean_latency_number,
    mean_latency_numbers,
    population_sd,
    terminating_decimal,
)
from promptregress.calibration import JUDGE_AGREEMENT_DEFINITION, mean_pairwise_absolute
from promptregress.cluster import FailureCluster
from promptregress.drift import DRIFT_DEFINITION
from promptregress.gate import (
    GateVerdict,
    _column_places,
    _fmt_at,
    _fmt_pair,
    _fmt_precise,
    _fmt_vs_zero,
    _is_finite_number,
    evaluate_gate,
)
from promptregress.junit_xml import atomic_write_text, strip_unpaired_surrogates
from promptregress.loading import (
    _dumps_with_decimals,
    _json_exact_latency,
    _json_latency_number,
    _json_score_difference,
)
from promptregress.models import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    CaseResult,
    Comparison,
    CostEstimate,
    DriftSummary,
    JudgeAgreement,
    PairedRow,
    PairwiseSummary,
    RunResult,
    SliceSummary,
)
from promptregress.pricing import cost_delta
from promptregress.scorers import _score_at_pass_floor, _score_fraction


def write_json(
    comparison: Comparison,
    path: str | Path,
    verdict: GateVerdict | None = None,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> None:
    """Write the comparison and gate verdict as indented JSON.

    When ``verdict`` is omitted, the default gate is evaluated
    (``max_regression=0``, pass-rate floor 0, significance not required).
    ``failure_clusters`` is included only when the caller passes a list
    (including an empty list). ``None`` leaves the report unchanged.

    The report is strict JSON. Score differences that overflow are written
    as signed strings, ``"Infinity"`` or ``"-Infinity"``. Loading the report with
    :func:`promptregress.risk.load_comparison` recomputes them from the scores.
    """
    _write_text(
        path,
        render_json(comparison, verdict, failure_clusters=failure_clusters, embedder=embedder),
    )


def render_json(
    comparison: Comparison,
    verdict: GateVerdict | None = None,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> str:
    """Render the comparison and gate verdict as indented JSON."""
    resolved = verdict if verdict is not None else evaluate_gate(comparison)
    payload = comparison_to_dict(
        comparison,
        resolved,
        failure_clusters=failure_clusters,
        embedder=embedder,
        exact_costs=True,
    )
    return _dumps_report(payload, allow_nan=False) + "\n"


def write_markdown(
    comparison: Comparison,
    path: str | Path,
    verdict: GateVerdict | None = None,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> None:
    """Write a Markdown summary, per-case win/loss table, and gate verdict.

    When ``verdict`` is omitted, the default gate is evaluated.
    """
    resolved = verdict if verdict is not None else evaluate_gate(comparison)
    _write_text(
        path,
        render_markdown(
            comparison,
            resolved,
            failure_clusters=failure_clusters,
            embedder=embedder,
        ),
    )


def write_html(
    comparison: Comparison,
    path: str | Path,
    verdict: GateVerdict | None = None,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> None:
    """Write one self-contained HTML report.

    The file inlines its CSS and JavaScript. It does not reference scripts,
    stylesheets, images, or fonts from the network. When ``verdict`` is
    omitted, the default gate is evaluated (``max_regression=0``, pass-rate
    floor 0, significance not required).
    """
    resolved = verdict if verdict is not None else evaluate_gate(comparison)
    _write_text(
        path,
        render_html(
            comparison,
            resolved,
            failure_clusters=failure_clusters,
            embedder=embedder,
        ),
    )


def write_run_json(result: RunResult, path: str | Path) -> None:
    """Write one run (not a comparison) as indented JSON."""
    _write_text(path, render_run_json(result))


def render_run_json(result: RunResult) -> str:
    """Return one run as indented JSON with a trailing newline."""
    payload = run_to_dict(result, exact_costs=True, exact_latency=True)
    return _dumps_report(payload, allow_nan=False) + "\n"


def format_text(
    comparison: Comparison,
    verdict: GateVerdict | None = None,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> str:
    """Plain-text summary used by the CLI. Ends with a newline."""
    resolved = verdict if verdict is not None else evaluate_gate(comparison)
    level = int(round((1.0 - comparison.alpha) * 100))
    baseline_mean, candidate_mean = _mean_scores(comparison)
    baseline_latency, candidate_latency = _comparison_mean_latencies(comparison)
    lines = [
        f"suite={comparison.baseline.suite_name}",
        f"baseline={comparison.baseline.config_name}",
        f"candidate={comparison.candidate.config_name}",
        f"baseline_mean={baseline_mean}",
        f"candidate_mean={candidate_mean}",
        f"baseline_pass_rate={comparison.baseline.pass_rate:.6f}",
        f"candidate_pass_rate={comparison.candidate.pass_rate:.6f}",
        *_text_usage(comparison.baseline, "baseline", baseline_latency),
        *_text_usage(comparison.candidate, "candidate", candidate_latency),
        *_text_cost(comparison),
        f"mean_diff={_fmt_vs_zero(comparison.mean_diff)}",
        f"ci_low={_fmt_vs_zero(comparison.ci_low)}",
        f"ci_high={_fmt_vs_zero(comparison.ci_high)}",
        f"ci_level={level}",
        f"ci_method={comparison.ci_method}",
        f"mcnemar_p={comparison.mcnemar_p:.6f}",
        f"mcnemar_b={comparison.mcnemar_b}",
        f"mcnemar_c={comparison.mcnemar_c}",
        f"wilcoxon_p={_num(comparison.wilcoxon_p)}",
        f"ttest_p={_num(comparison.ttest_p)}",
        f"cohens_dz={_fmt_effect(comparison.cohens_dz)}",
        f"effect_size={comparison.effect_size_label}",
        f"wins={comparison.wins}",
        f"losses={comparison.losses}",
        f"ties={comparison.ties}",
        *_text_pairwise(comparison),
        *_text_judge_agreement(comparison),
        *_text_drift(comparison),
        *_text_stability(comparison),
        f"gate_passed={'true' if resolved.passed else 'false'}",
        "reasons:",
    ]
    lines.extend(f"- {reason}" for reason in resolved.reasons)
    if comparison.details:
        lines.append("details:")
        lines.extend(f"- {note}" for note in comparison.details)
    if comparison.slices:
        lines.append("slices:")
        for item in comparison.slices:
            lines.append(
                f"- {item.tag} n={item.n} mean_diff={_fmt_vs_zero(item.mean_diff)} "
                f"ci_low={_fmt_vs_zero(item.ci_low)} ci_high={_fmt_vs_zero(item.ci_high)} "
                f"wins={item.wins} losses={item.losses} ties={item.ties}"
            )
    if failure_clusters is not None:
        lines.extend(_text_failure_modes(failure_clusters, embedder))
    lines.append("per_case:")
    for row in comparison.per_case:
        baseline_score, candidate_score = _fmt_pair(row.baseline_score, row.candidate_score)
        lines.append(
            f"- {row.case_id} baseline={baseline_score} "
            f"candidate={candidate_score} diff={_fmt_vs_zero(row.diff)} "
            f"baseline_passed={'true' if row.baseline_passed else 'false'} "
            f"candidate_passed={'true' if row.candidate_passed else 'false'} "
            f"{row.outcome}"
        )
    # Strip unpaired surrogates so printing to a UTF-8 stdout cannot raise.
    return strip_unpaired_surrogates("\n".join(lines) + "\n")


def render_markdown(
    comparison: Comparison,
    verdict: GateVerdict,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> str:
    """Return the Markdown report, including a trailing newline."""
    level = int(round((1.0 - comparison.alpha) * 100))
    baseline_mean, candidate_mean = _mean_scores(comparison)
    lines = [
        "# PromptRegress comparison",
        "",
        f"Suite: `{comparison.baseline.suite_name}`",
        "",
        "| Config | Mean score | Pass rate | Total latency (ms) |",
        "| --- | ---: | ---: | ---: |",
        _run_table_row(comparison.baseline, baseline_mean),
        _run_table_row(comparison.candidate, candidate_mean),
        "",
        *_markdown_usage(comparison),
        *_markdown_cost(comparison),
        "## Paired statistics",
        "",
        "| Statistic | Value |",
        "| --- | ---: |",
        f"| Mean diff (candidate - baseline) | {_fmt_vs_zero(comparison.mean_diff)} |",
        f"| {level}% CI low | {_fmt_vs_zero(comparison.ci_low)} |",
        f"| {level}% CI high | {_fmt_vs_zero(comparison.ci_high)} |",
        f"| CI method | {comparison.ci_method} |",
        f"| McNemar p-value | {comparison.mcnemar_p:.6f} |",
        f"| McNemar b (baseline pass, candidate fail) | {comparison.mcnemar_b} |",
        f"| McNemar c (baseline fail, candidate pass) | {comparison.mcnemar_c} |",
        f"| Wilcoxon W | {_fmt_stat(comparison.wilcoxon_stat)} |",
        f"| Wilcoxon p-value | {_fmt_stat(comparison.wilcoxon_p)} |",
        f"| Paired t | {_fmt_effect(comparison.ttest_stat)} |",
        f"| t degrees of freedom | {_fmt_stat(comparison.ttest_df)} |",
        f"| Paired t p-value | {_fmt_stat(comparison.ttest_p)} |",
        f"| Cohen's dz | {_fmt_effect(comparison.cohens_dz)} |",
        f"| Effect size | {comparison.effect_size_label} |",
        f"| Wins (candidate score higher) | {comparison.wins} |",
        f"| Losses (candidate score lower) | {comparison.losses} |",
        f"| Ties | {comparison.ties} |",
        "",
        *_slice_markdown(comparison),
        *_markdown_pairwise(comparison),
        *_markdown_judge_agreement(comparison),
        *_markdown_drift(comparison),
        *_markdown_stability(comparison),
        "## Per-case results",
        "",
        "| Case | Baseline score | Candidate score | Diff | Baseline passed | "
        "Candidate passed | Outcome |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in comparison.per_case:
        lines.append(_case_row(row))
    lines.extend(_markdown_changed_outputs(comparison))
    status = "PASS" if verdict.passed else "FAIL"
    lines.extend(["", "## Gate", "", f"**{status}**", ""])
    lines.extend(f"- {reason}" for reason in verdict.reasons)
    lines.append("")
    if failure_clusters is not None:
        lines.extend(_markdown_failure_modes(failure_clusters, embedder))
    return strip_unpaired_surrogates("\n".join(lines))


def render_html(
    comparison: Comparison,
    verdict: GateVerdict,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
) -> str:
    """Return a self-contained HTML report, including a trailing newline.

    CSS and the table script are inline. The document does not load external
    assets. The per-case table is fully rendered; the script only sorts and
    filters those rows.
    """
    level = int(round((1.0 - comparison.alpha) * 100))
    status = "pass" if verdict.passed else "fail"
    label = "PASS" if verdict.passed else "FAIL"
    suite = _html(comparison.baseline.suite_name)
    mean_scores = _mean_scores(comparison)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="utf-8">',
        '  <meta name="viewport" content="width=device-width, initial-scale=1">',
        f"  <title>PromptRegress comparison — {suite}</title>",
        "  <style>",
        _HTML_CSS.rstrip("\n"),
        "  </style>",
        "</head>",
        "<body>",
        "  <main>",
        "    <header>",
        "      <h1>PromptRegress comparison</h1>",
        f'      <p class="lede">Suite <code>{suite}</code></p>',
        "    </header>",
        "    <section>",
        "      <h2>Summary</h2>",
        *_html_summary_chart(comparison, mean_scores),
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Config</th>',
        '            <th scope="col" class="num">Mean score</th>',
        '            <th scope="col" class="num">Pass rate</th>',
        '            <th scope="col" class="num">Total latency (ms)</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        f"          {_html_run_row(comparison.baseline, mean_scores[0])}",
        f"          {_html_run_row(comparison.candidate, mean_scores[1])}",
        "        </tbody>",
        "      </table>",
        "    </section>",
        *_html_usage_section(comparison),
        *_html_cost_section(comparison),
        "    <section>",
        "      <h2>Paired statistics</h2>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Statistic</th>',
        '            <th scope="col" class="num">Value</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        _html_stat_row("Mean diff (candidate - baseline)", _fmt_vs_zero(comparison.mean_diff)),
        _html_stat_row(f"{level}% CI low", _fmt_vs_zero(comparison.ci_low)),
        _html_stat_row(f"{level}% CI high", _fmt_vs_zero(comparison.ci_high)),
        _html_stat_row("CI method", comparison.ci_method),
        _html_stat_row("McNemar p-value", _num(comparison.mcnemar_p)),
        _html_stat_row(
            "McNemar b (baseline pass, candidate fail)",
            str(comparison.mcnemar_b),
        ),
        _html_stat_row(
            "McNemar c (baseline fail, candidate pass)",
            str(comparison.mcnemar_c),
        ),
        _html_stat_row("Wilcoxon W", _fmt_stat(comparison.wilcoxon_stat)),
        _html_stat_row("Wilcoxon p-value", _fmt_stat(comparison.wilcoxon_p)),
        _html_stat_row("Paired t", _fmt_effect(comparison.ttest_stat)),
        _html_stat_row("t degrees of freedom", _fmt_stat(comparison.ttest_df)),
        _html_stat_row("Paired t p-value", _fmt_stat(comparison.ttest_p)),
        _html_stat_row("Cohen's dz", _fmt_effect(comparison.cohens_dz)),
        _html_stat_row("Effect size", comparison.effect_size_label),
        _html_stat_row("Wins (candidate score higher)", str(comparison.wins)),
        _html_stat_row("Losses (candidate score lower)", str(comparison.losses)),
        _html_stat_row("Ties", str(comparison.ties)),
        "        </tbody>",
        "      </table>",
        "    </section>",
        *_html_slice_section(comparison),
        *_html_pairwise_section(comparison),
        *_html_judge_agreement_section(comparison),
        *_html_drift_section(comparison),
        *_html_stability_section(comparison),
        "    <section>",
        "      <h2>Gate</h2>",
        f'      <p><span class="verdict {status}">{label}</span></p>',
        "      <ul>",
    ]
    lines.extend(f"        <li>{_html(reason)}</li>" for reason in verdict.reasons)
    lines.extend(
        [
            "      </ul>",
            "    </section>",
        ]
    )
    lines.extend(_html_case_section(comparison))
    if failure_clusters is not None:
        lines.extend(_html_failure_modes(failure_clusters, embedder))
    lines.extend(
        [
            "  </main>",
            "  <script>",
            _HTML_JS.rstrip("\n"),
            "  </script>",
            "</body>",
            "</html>",
            "",
        ]
    )
    return strip_unpaired_surrogates("\n".join(lines))


_HTML_CSS = """
    :root {
      color-scheme: light;
      --ink: #1c1915;
      --muted: #5c564c;
      --line: #e4ddd2;
      --paper: #faf7f2;
      --card: #fffdf9;
      --pass: #1f6b45;
      --pass-bg: #e7f5ec;
      --fail: #8d2b2b;
      --fail-bg: #fdecec;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 2rem 1.25rem 3rem;
      font: 16px/1.5 "Segoe UI", Helvetica, Arial, sans-serif;
      color: var(--ink);
      background: var(--paper);
    }
    main { max-width: 1080px; margin: 0 auto; }
    h1 { font-size: 1.75rem; line-height: 1.2; margin: 0 0 0.25rem; }
    h2 { font-size: 1.1rem; margin: 0 0 0.75rem; }
    .lede { color: var(--muted); margin: 0; }
    section {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 1rem 1.1rem 1.15rem;
      margin: 1rem 0;
    }
    table { width: 100%; border-collapse: collapse; }
    th, td {
      text-align: left;
      padding: 0.4rem 0.5rem;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }
    th {
      font-size: 0.75rem;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      color: var(--muted);
    }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .verdict {
      display: inline-block;
      font-weight: 700;
      letter-spacing: 0.04em;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
    }
    .verdict.pass { color: var(--pass); background: var(--pass-bg); }
    .verdict.fail { color: var(--fail); background: var(--fail-bg); }
    .outcome-loss { color: var(--fail); font-weight: 600; }
    .outcome-win { color: var(--pass); font-weight: 600; }
    .outcome-tie { color: var(--muted); }
    ul { margin: 0.75rem 0 0; padding-left: 1.2rem; }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.92em;
    }
    .output { max-width: 18rem; word-break: break-word; color: var(--muted); }
    details.diff-row { margin-top: 0.75rem; }
    details.diff-row > summary { cursor: pointer; font-weight: 600; }
    .diff-columns {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.75rem;
      margin-top: 0.55rem;
    }
    .diff-label {
      color: var(--muted);
      font-size: 0.75rem;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .diff-columns pre,
    .case-input {
      margin: 0.3rem 0 0;
      padding: 0.55rem 0.65rem;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.85rem;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .summary-chart {
      display: flex;
      flex-wrap: wrap;
      gap: 1.25rem;
      align-items: center;
      margin: 0 0 1rem;
    }
    .donut { width: 120px; height: auto; }
    .means { width: min(100%, 340px); height: auto; }
    .seg-track { stroke: var(--line); }
    .seg-win { stroke: var(--pass); }
    .seg-loss { stroke: var(--fail); }
    .seg-tie { stroke: var(--muted); }
    .bar-track { fill: var(--line); }
    .bar-baseline { fill: var(--muted); }
    .bar-candidate { fill: var(--pass); }
    .bar-candidate.lower { fill: var(--fail); }
    .means text {
      fill: var(--ink);
      font-size: 12px;
      font-family: "Segoe UI", Helvetica, Arial, sans-serif;
    }
    .means text.label { fill: var(--muted); }
    .legend { list-style: none; margin: 0; padding: 0; }
    .legend li { display: flex; align-items: center; margin: 0.15rem 0; }
    .swatch {
      display: inline-block;
      width: 0.75rem;
      height: 0.75rem;
      border-radius: 2px;
      margin-right: 0.4rem;
    }
    .swatch-win { background: var(--pass); }
    .swatch-loss { background: var(--fail); }
    .swatch-tie { background: var(--muted); }
    .filters {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem 1rem;
      align-items: flex-end;
      margin: 0 0 0.75rem;
    }
    .filters label {
      display: flex;
      flex-direction: column;
      gap: 0.2rem;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .filters input,
    .filters select {
      font: inherit;
      color: var(--ink);
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0.3rem 0.45rem;
    }
    .case-count { margin: 0 0 0.15rem; color: var(--muted); }
    .table-scroll { overflow-x: auto; }
    th button {
      font: inherit;
      letter-spacing: inherit;
      text-transform: inherit;
      color: inherit;
      background: transparent;
      border: 0;
      padding: 0;
      cursor: pointer;
    }
    th.num button { text-align: right; }
    th button:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
    th[aria-sort="ascending"] button::after { content: " ↑"; }
    th[aria-sort="descending"] button::after { content: " ↓"; }
    tbody.case.is-hidden { display: none; }
    .case-detail td { background: var(--paper); }
    .diff-meta { margin: 0.55rem 0 0; color: var(--muted); }
"""


_HTML_JS = """
(function () {
  var section = document.getElementById("case-results");
  if (!section) {
    return;
  }
  var table = section.querySelector("table");
  var search = document.getElementById("case-search");
  var outcome = document.getElementById("case-outcome");
  var tagSelect = document.getElementById("case-tag");
  var shown = document.getElementById("case-shown");
  if (!table || !search || !outcome || !tagSelect || !shown) {
    return;
  }
  var groups = Array.prototype.slice.call(table.querySelectorAll("tbody.case"));
  var buttons = table.querySelectorAll("thead button[data-sort]");
  var sortKey = "";
  var sortDir = 1;

  function raw(group, key) {
    return group.getAttribute("data-" + key) || "";
  }

  function asNumber(text) {
    if (text === "") {
      return null;
    }
    var value = Number(text);
    if (!Number.isFinite(value)) {
      return null;
    }
    return value;
  }

  function compare(left, right) {
    var attribute = sortKey === "latency" ? "latency-rank" : sortKey;
    var av = raw(left, attribute);
    var bv = raw(right, attribute);
    var primary = 0;
    if (sortKey === "case-id") {
      if (av < bv) {
        primary = -1;
      } else if (av > bv) {
        primary = 1;
      }
    } else {
      var an = asNumber(av);
      var bn = asNumber(bv);
      if (an === null || bn === null) {
        if (an === null && bn === null) {
          primary = 0;
        } else {
          return an === null ? 1 : -1;
        }
      } else if (an < bn) {
        primary = -1;
      } else if (an > bn) {
        primary = 1;
      }
    }
    if (primary === 0) {
      return asNumber(raw(left, "index")) - asNumber(raw(right, "index"));
    }
    return primary * sortDir;
  }

  function tagList(group) {
    try {
      var parsed = JSON.parse(group.getAttribute("data-tags") || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch (err) {
      return [];
    }
  }

  function apply() {
    var query = search.value.trim().toLowerCase();
    var want = outcome.value;
    var wantTag = tagSelect.value;
    var visible = 0;
    for (var i = 0; i < groups.length; i++) {
      var group = groups[i];
      var hay = raw(group, "search").toLowerCase();
      var ok = query === "" || hay.indexOf(query) !== -1;
      if (want === "failure") {
        ok = ok && raw(group, "failure") === "true";
      } else if (want !== "all") {
        ok = ok && raw(group, "outcome") === want;
      }
      if (wantTag !== "") {
        ok = ok && tagList(group).indexOf(wantTag) !== -1;
      }
      group.classList.toggle("is-hidden", !ok);
      if (ok) {
        visible += 1;
      }
    }
    if (sortKey !== "") {
      groups.sort(compare);
      for (var j = 0; j < groups.length; j++) {
        table.appendChild(groups[j]);
      }
    }
    shown.textContent = String(visible);
  }

  for (var b = 0; b < buttons.length; b++) {
    buttons[b].addEventListener("click", function () {
      var key = this.getAttribute("data-sort") || "";
      if (sortKey === key) {
        sortDir = -sortDir;
      } else {
        sortKey = key;
        sortDir = 1;
      }
      var headers = table.querySelectorAll("thead th[aria-sort]");
      for (var h = 0; h < headers.length; h++) {
        headers[h].setAttribute("aria-sort", "none");
      }
      var th = this.closest("th");
      if (th) {
        th.setAttribute("aria-sort", sortDir > 0 ? "ascending" : "descending");
      }
      apply();
    });
  }
  search.addEventListener("input", apply);
  outcome.addEventListener("change", apply);
  tagSelect.addEventListener("change", apply);
})();
"""


def comparison_to_dict(
    comparison: Comparison,
    verdict: GateVerdict,
    *,
    failure_clusters: Sequence[FailureCluster] | None = None,
    embedder: str | None = None,
    exact_costs: bool | None = None,
) -> dict[str, Any]:
    """JSON-ready mapping of a comparison and its gate verdict.

    ``failure_clustering`` is added only when ``failure_clusters`` is not
    ``None``. An empty list records that clustering ran and found no
    score regressions.
    Costs default to unrounded amounts, which can be Decimal values.
    Exact latency inputs are preserved by default. Explicit
    ``exact_costs=True`` also requests exact float-backed run latencies.
    """
    preserve_costs = exact_costs is not False
    preserve_latencies = True if exact_costs is True else None
    baseline = run_to_dict(
        comparison.baseline, exact_costs=preserve_costs, exact_latency=preserve_latencies
    )
    candidate = run_to_dict(
        comparison.candidate, exact_costs=preserve_costs, exact_latency=preserve_latencies
    )
    baseline["mean_latency_ms"], candidate["mean_latency_ms"] = mean_latency_numbers(
        [comparison.baseline.mean_latency_ms, comparison.candidate.mean_latency_ms],
        published=[baseline["mean_latency_ms"], candidate["mean_latency_ms"]],
        exact_float_value=True,
    )
    payload = {
        "suite_name": comparison.baseline.suite_name,
        "baseline": baseline,
        "candidate": candidate,
        "mean_diff": _json_score_difference(comparison.mean_diff),
        "ci_low": _json_score_difference(comparison.ci_low),
        "ci_high": _json_score_difference(comparison.ci_high),
        "alpha": comparison.alpha,
        "ci_method": comparison.ci_method,
        "mcnemar_p": comparison.mcnemar_p,
        "mcnemar_b": comparison.mcnemar_b,
        "mcnemar_c": comparison.mcnemar_c,
        "wilcoxon_stat": _json_number(comparison.wilcoxon_stat),
        "wilcoxon_p": _json_number(comparison.wilcoxon_p),
        "ttest_stat": _json_number(comparison.ttest_stat),
        "ttest_df": _json_number(comparison.ttest_df),
        "ttest_p": _json_number(comparison.ttest_p),
        "cohens_dz": _json_number(comparison.cohens_dz),
        "effect_size_label": comparison.effect_size_label,
        "wins": comparison.wins,
        "losses": comparison.losses,
        "ties": comparison.ties,
        "slices": [_slice_to_dict(item) for item in comparison.slices],
        "details": list(comparison.details),
        "per_case": [_row_to_dict(row) for row in comparison.per_case],
        "gate": {"passed": verdict.passed, "reasons": list(verdict.reasons)},
    }
    if comparison.n_boot != DEFAULT_BOOTSTRAP_RESAMPLES:
        payload["n_boot"] = comparison.n_boot
    if comparison.seed != DEFAULT_BOOTSTRAP_SEED:
        payload["seed"] = comparison.seed
    if comparison.pairwise is not None:
        payload["pairwise"] = _pairwise_to_dict(comparison.pairwise)
    if comparison.judge_agreement:
        payload["judge_agreement"] = [
            _judge_agreement_to_dict(item) for item in comparison.judge_agreement
        ]
    if comparison.drift is not None:
        payload["drift"] = _drift_to_dict(comparison.drift)
    cost_payload = _comparison_cost_dict(comparison, exact_costs=preserve_costs)
    if cost_payload is not None:
        payload["cost"] = cost_payload
    if failure_clusters is not None:
        payload["failure_clustering"] = {
            "embedder": embedder,
            "clusters": [_failure_cluster_to_dict(item) for item in failure_clusters],
        }
    return payload


def run_to_dict(
    result: RunResult, *, exact_costs: bool = True, exact_latency: bool | None = None
) -> dict[str, Any]:
    """Map a run to report fields, preserving exact costs and latency inputs.

    By default, use exact latency serialization when the ordinary numeric
    aggregates would lose precision. Other float-backed latencies keep their
    historical JSON representation with their original numeric type recorded.
    ``exact_latency=True`` requests exact case latencies, totals and percentiles
    for all finite inputs. Exact values can be Decimal instances, supported by
    the report JSON renderer. ``exact_latency=False`` retains the historical
    aggregate formatting and binary64 case-latency marker for legacy consumers.
    """
    if exact_latency is None:
        exact_latency = _needs_exact_latency(result)
    if exact_latency and any(not _is_finite_number(case.latency_ms) for case in result.results):
        raise ValueError("non-finite case latency is not JSON compliant")
    total_latency = (
        result._total_latency_number(exact_float_value=True)
        if exact_latency
        else result.total_latency_ms
    )
    judge_scale = _component_scale(
        [score for item in result.results for score in item._exact_judge_scores]
    )
    rows = [
        _case_result_to_dict(item, exact_latency=exact_latency, judge_scale=judge_scale)
        for item in result.results
    ]
    _preserve_panel_means(result.results, rows, judge_scale)
    payload: dict[str, Any] = {
        "suite_name": result.suite_name,
        "config_name": result.config_name,
        "mean_score": result.mean_score,
        "pass_rate": result.pass_rate,
        "total_latency_ms": total_latency,
        "mean_latency_ms": _run_mean_latency(
            result, exact_latency=exact_latency, exact_float_value=exact_latency
        ),
        "p95_latency_ms": _json_latency_number(result._p95_latency_number())
        if exact_latency
        else result.p95_latency_ms,
        "total_prompt_tokens": result.total_prompt_tokens,
        "total_completion_tokens": result.total_completion_tokens,
        "total_tokens": result.total_tokens,
        "n_cached": result.n_cached,
        "stability": _stability_to_dict(result),
        "results": rows,
    }
    if result.cost is not None:
        payload["cost"] = _cost_to_dict(result.cost, exact_costs=exact_costs)
    return payload


def _needs_exact_latency(result: RunResult) -> bool:
    if any(
        isinstance(case.latency_ms, Decimal) or abs(case.latency_ms) >= 2**53
        for case in result.results
    ):
        return True
    if any(not _is_finite_number(case.latency_ms) for case in result.results):
        return False
    total = result._exact_total_latency_ms()
    mean = result.mean_latency_ms
    p95 = result._p95_latency()
    return (
        abs(total) >= 2**53
        or total != result.total_latency_ms
        or total != Fraction(str(result.total_latency_ms))
        or (
            isinstance(mean, Fraction)
            and (fraction_to_float(mean) != mean or Fraction(str(fraction_to_float(mean))) != mean)
        )
        or p95 != result.p95_latency_ms
        or Fraction(p95) != Fraction(str(result.p95_latency_ms))
    )


def _run_mean_latency(
    result: RunResult, *, exact_latency: bool, exact_float_value: bool
) -> float | Decimal:
    value = result.mean_latency_ms
    # Plain dictionaries have historically kept float-backed latencies JSON-serializable.
    if not exact_latency and not isinstance(value, float):
        latencies = [case.latency_ms for case in result.results]
        if any(isinstance(latency, float) and latency for latency in latencies) and not any(
            isinstance(latency, Decimal) or (isinstance(latency, int) and abs(latency) > 2**53)
            for latency in latencies
        ):
            rounded = fraction_to_float(value)
            if rounded and math.isfinite(rounded):
                return rounded
    return mean_latency_number(value, exact_float_value=exact_float_value)


def _pooled_config_names(reports: Sequence[Sequence[str]]) -> list[list[str]]:
    """Qualify repeated default side names by their input report number."""
    counts = Counter(name for names in reports for name in names)
    used = set(counts)
    resolved = [list(names) for names in reports]
    for number, names in enumerate(resolved, start=1):
        if len(names) != 2:
            continue
        for side, default in enumerate(("baseline", "candidate")):
            if names[side] != default or counts[default] < 2:
                continue
            label = f"{default} [report {number}]"
            name = label
            suffix = 2
            while name in used:
                name = f"{label} ({suffix})"
                suffix += 1
            names[side] = name
            used.add(name)
    return resolved


def _mean_scores(comparison: Comparison) -> tuple[str, str]:
    return _fmt_pair(comparison.baseline.mean_score, comparison.candidate.mean_score)


def _run_table_row(result: RunResult, mean_score: str) -> str:
    return (
        f"| {_cell(result.config_name)} | {mean_score} | "
        f"{result.pass_rate:.6f} | {_fmt_precise(result._total_latency_number())} |"
    )


def _score_changed(row: PairedRow) -> bool:
    """True when the paired scores are not a tie."""
    return row.outcome != "tie"


def _drift_by_case(comparison: Comparison) -> dict[str, float]:
    summary = comparison.drift
    if summary is None:
        return {}
    return {item.case_id: item.drift for item in summary.per_case}


def _quote_block(text: str) -> list[str]:
    """Markdown blockquote. An empty output is a single blank quoted line."""
    cleaned = strip_unpaired_surrogates(text)
    if cleaned == "":
        return [">"]
    return ["> " + line for line in cleaned.splitlines()]


def _markdown_changed_outputs(comparison: Comparison) -> list[str]:
    """Quoted baseline and candidate outputs for score changes only.

    Output-only differences stay out of the Markdown report so the section
    stays short. The HTML report includes those rows.
    """
    changed = [row for row in comparison.per_case if _score_changed(row)]
    if not changed:
        return []
    lines = ["", "### Changed outputs", ""]
    for row in changed:
        lines.append(f"#### `{_cell(row.case_id)}`")
        lines.append("")
        lines.append("Baseline:")
        lines.append("")
        lines.extend(_quote_block(row.baseline_output))
        lines.append("")
        lines.append("Candidate:")
        lines.append("")
        lines.extend(_quote_block(row.candidate_output))
        lines.append("")
    return lines


def _inputs_by_case(comparison: Comparison) -> dict[str, str]:
    """Case input recorded on either run. The candidate overwrites the baseline."""
    found: dict[str, str] = {}
    for run in (comparison.baseline, comparison.candidate):
        for item in run.results:
            if item.case_input:
                found[item.case_id] = item.case_input
    return found


def _sorted_tags(comparison: Comparison) -> list[str]:
    seen: set[str] = set()
    tags: list[str] = []
    for row in comparison.per_case:
        for tag in row.tags:
            if tag not in seen:
                seen.add(tag)
                tags.append(tag)
    tags.sort(key=str.casefold)
    return tags


_CASE_SORT_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("case-id", "Case", False),
    ("baseline-score", "Baseline score", True),
    ("candidate-score", "Candidate score", True),
    ("delta", "Delta", True),
    ("drift", "Drift", True),
    ("latency", "Latency (ms)", True),
)
_CASE_PLAIN_COLUMNS: tuple[str, ...] = (
    "Baseline passed",
    "Candidate passed",
    "Outcome",
    "Baseline output",
    "Candidate output",
)


def _html_summary_chart(comparison: Comparison, mean_scores: tuple[str, str]) -> list[str]:
    """Inline SVG of wins, losses, ties, and the two mean scores."""
    return [
        '      <div class="summary-chart">',
        *_html_donut(comparison),
        *_html_outcome_legend(comparison),
        *_html_mean_bars(comparison, mean_scores),
        "      </div>",
    ]


def _html_donut(comparison: Comparison) -> list[str]:
    wins = comparison.wins
    losses = comparison.losses
    ties = comparison.ties
    total = wins + losses + ties
    label = f"{wins} wins, {losses} losses, {ties} ties"
    radius = 36.0
    circ = 2.0 * math.pi * radius
    lines = [
        (
            f'        <svg class="donut" viewBox="0 0 120 120" role="img" '
            f'aria-label="{_html(label)}">'
        ),
        (
            '          <circle class="seg-track" cx="60" cy="60" r="36" fill="none" '
            'stroke-width="14"/>'
        ),
    ]
    if total > 0:
        offset = 0.0
        segments = (("seg-win", wins), ("seg-loss", losses), ("seg-tie", ties))
        for css_class, count in segments:
            if count <= 0:
                continue
            if count == total:
                lines.append(
                    f'          <circle class="{css_class}" cx="60" cy="60" r="36" '
                    'fill="none" stroke-width="14"/>'
                )
                break
            length = circ * count / total
            gap = circ - length
            lines.append(
                f'          <circle class="{css_class}" cx="60" cy="60" r="36" fill="none" '
                f'stroke-width="14" stroke-dasharray="{length:.4f} {gap:.4f}" '
                f'stroke-dashoffset="{-offset:.4f}" transform="rotate(-90 60 60)"/>'
            )
            offset += length
    lines.append("        </svg>")
    return lines


def _html_outcome_legend(comparison: Comparison) -> list[str]:
    items = (
        ("win", "Wins", comparison.wins),
        ("loss", "Losses", comparison.losses),
        ("tie", "Ties", comparison.ties),
    )
    lines = ['        <ul class="legend">']
    for kind, label, count in items:
        lines.append(
            f'          <li><span class="swatch swatch-{kind}"></span>{label} {count}</li>'
        )
    lines.append("        </ul>")
    return lines


def _bar_width(score: float, full: float = 150.0) -> float:
    if not math.isfinite(score):
        return 0.0
    return full * min(1.0, max(0.0, score))


def _html_mean_bars(comparison: Comparison, mean_scores: tuple[str, str]) -> list[str]:
    baseline = comparison.baseline
    candidate = comparison.candidate
    label = (
        f"Mean scores. Baseline {baseline.config_name} {mean_scores[0]}. "
        f"Candidate {candidate.config_name} {mean_scores[1]}."
    )
    candidate_class = "bar-candidate"
    if candidate.mean_score < baseline.mean_score:
        candidate_class = "bar-candidate lower"
    rows = (
        ("Baseline", baseline.mean_score, "bar-baseline", 20),
        ("Candidate", candidate.mean_score, candidate_class, 48),
    )
    lines = [
        f'        <svg class="means" viewBox="0 0 340 68" role="img" aria-label="{_html(label)}">',
    ]
    for (name, score, css_class, y_text), score_text in zip(rows, mean_scores, strict=True):
        y_rect = y_text - 12
        width = _bar_width(score)
        lines.append(f'          <text class="label" x="0" y="{y_text}">{name}</text>')
        lines.append(
            f'          <rect class="bar-track" x="108" y="{y_rect}" width="150" height="14" '
            'rx="2"/>'
        )
        lines.append(
            f'          <rect class="{css_class}" x="108" y="{y_rect}" '
            f'width="{width:.2f}" height="14" rx="2"/>'
        )
        lines.append(f'          <text x="266" y="{y_text}">{score_text}</text>')
    lines.append("        </svg>")
    return lines


def _html_case_section(comparison: Comparison) -> list[str]:
    """Sortable per-case table. Each row expands to the side-by-side outputs."""
    head = _html_case_table_head()
    colspan = len(_CASE_SORT_COLUMNS) + len(_CASE_PLAIN_COLUMNS)
    drifts = _drift_by_case(comparison)
    latencies = {item.case_id: item.latency_ms for item in comparison.candidate.results}
    ordered_latencies = sorted({value for value in latencies.values() if _is_finite_number(value)})
    latency_ranks = {value: rank for rank, value in enumerate(ordered_latencies)}
    inputs = _inputs_by_case(comparison)
    lines = [
        '    <section id="case-results">',
        "      <h2>Per-case results</h2>",
        *_html_case_controls(comparison, _sorted_tags(comparison)),
        '      <div class="table-scroll">',
        '      <table id="case-table">',
        *head,
    ]
    for index, row in enumerate(comparison.per_case):
        drift = drifts[row.case_id] if row.case_id in drifts else None
        latency = latencies.get(row.case_id)
        lines.extend(
            _html_case_group(
                row,
                index=index,
                drift=drift,
                latency=latency,
                latency_rank=None if latency is None else latency_ranks.get(latency),
                case_input=inputs.get(row.case_id, ""),
                colspan=colspan,
            )
        )
    lines.extend(["      </table>", "      </div>", "    </section>"])
    return lines


def _html_case_table_head() -> list[str]:
    lines = ["        <thead>", "          <tr>"]
    for key, label, numeric in _CASE_SORT_COLUMNS:
        class_attr = ' class="num"' if numeric else ""
        lines.append(
            f'            <th scope="col"{class_attr} aria-sort="none">'
            f'<button type="button" data-sort="{key}">{_html(label)}</button></th>'
        )
    for label in _CASE_PLAIN_COLUMNS:
        lines.append(f'            <th scope="col">{_html(label)}</th>')
    lines.extend(["          </tr>", "        </thead>"])
    return lines


def _html_case_controls(comparison: Comparison, tags: Sequence[str]) -> list[str]:
    count = len(comparison.per_case)
    lines = [
        '      <div class="filters">',
        "        <label>Search",
        '          <input type="search" id="case-search" placeholder="Case id or input">',
        "        </label>",
        "        <label>Outcome",
        '          <select id="case-outcome">',
        '            <option value="all" selected>all</option>',
        '            <option value="win">wins</option>',
        '            <option value="loss">losses</option>',
        '            <option value="tie">ties</option>',
        '            <option value="failure">failures</option>',
        "          </select>",
        "        </label>",
        "        <label>Tag",
        '          <select id="case-tag">',
        '            <option value="" selected>all tags</option>',
    ]
    for tag in tags:
        lines.append(f'            <option value="{_html(tag)}">{_html(tag)}</option>')
    lines.extend(
        [
            "          </select>",
            "        </label>",
            f'        <p class="case-count" id="case-count" data-shown="{count}" '
            f'data-total="{count}"><span id="case-shown">{count}</span> of '
            f'<span id="case-total">{count}</span> cases</p>',
            "      </div>",
        ]
    )
    return lines


def _html_case_group(
    row: PairedRow,
    *,
    index: int,
    drift: float | None,
    latency: int | float | Decimal | None,
    latency_rank: int | None,
    case_input: str,
    colspan: int,
) -> list[str]:
    baseline_score, candidate_score = _fmt_pair(row.baseline_score, row.candidate_score)
    diff_text = _fmt_vs_zero(row.diff)
    drift_text = "" if drift is None else _fmt_vs_zero(drift)
    drift_sort = "" if drift is None else repr(drift)
    latency_text = (
        "" if latency is None else _fmt_precise(_json_exact_latency(latency, exact_float=True))
    )
    failure = "true" if not row.candidate_passed else "false"
    tags_attr = _html(json.dumps(list(row.tags)))
    search_attr = _html(f"{row.case_id} {case_input}")
    meta = f"delta {diff_text}"
    if drift is not None:
        meta += f" · drift {drift_text}"
    lines = [
        '        <tbody class="case" '
        f'data-index="{index}" '
        f'data-case-id="{_html(row.case_id)}" '
        f'data-baseline-score="{row.baseline_score}" '
        f'data-candidate-score="{row.candidate_score}" '
        f'data-delta="{row.diff!r}" '
        f'data-drift="{drift_sort}" '
        f'data-latency="{latency_text}" '
        f'data-latency-rank="{"" if latency_rank is None else latency_rank}" '
        f'data-outcome="{_html(row.outcome)}" '
        f'data-failure="{failure}" '
        f'data-tags="{tags_attr}" '
        f'data-search="{search_attr}">',
        "          <tr>",
        f"            <td>{_html(row.case_id)}</td>",
        f'            <td class="num">{baseline_score}</td>',
        f'            <td class="num">{candidate_score}</td>',
        f'            <td class="num">{diff_text}</td>',
        f'            <td class="num">{drift_text}</td>',
        f'            <td class="num">{latency_text}</td>',
        f"            <td>{_html_bool(row.baseline_passed)}</td>",
        f"            <td>{_html_bool(row.candidate_passed)}</td>",
        f'            <td class="outcome-{_html(row.outcome)}">{_html(row.outcome)}</td>',
        f'            <td class="output">{_html_excerpt(row.baseline_output)}</td>',
        f'            <td class="output">{_html_excerpt(row.candidate_output)}</td>',
        "          </tr>",
        '          <tr class="case-detail">',
        f'            <td colspan="{colspan}">',
        '              <details class="diff-row">',
        "                <summary>Outputs</summary>",
        f'                <p class="diff-meta">{_html(meta)}</p>',
    ]
    if case_input:
        lines.extend(
            [
                "                <div>",
                '                  <div class="diff-label">Input</div>',
                f'                  <pre class="case-input">{_html(case_input)}</pre>',
                "                </div>",
            ]
        )
    lines.extend(
        [
            '                <div class="diff-columns">',
            "                  <div>",
            '                    <div class="diff-label">Baseline</div>',
            f"                    <pre>{_html(row.baseline_output)}</pre>",
            "                  </div>",
            "                  <div>",
            '                    <div class="diff-label">Candidate</div>',
            f"                    <pre>{_html(row.candidate_output)}</pre>",
            "                  </div>",
            "                </div>",
            "              </details>",
            "            </td>",
            "          </tr>",
            "        </tbody>",
        ]
    )
    return lines


def _case_row(row: PairedRow) -> str:
    baseline_passed = "true" if row.baseline_passed else "false"
    candidate_passed = "true" if row.candidate_passed else "false"
    baseline_score, candidate_score = _fmt_pair(row.baseline_score, row.candidate_score)
    return (
        f"| {_cell(row.case_id)} | {baseline_score} | "
        f"{candidate_score} | {_fmt_vs_zero(row.diff)} | {baseline_passed} | "
        f"{candidate_passed} | {row.outcome} |"
    )


def _row_to_dict(row: PairedRow) -> dict[str, Any]:
    return {
        "case_id": row.case_id,
        "baseline_output": row.baseline_output,
        "candidate_output": row.candidate_output,
        "baseline_score": row.baseline_score,
        "candidate_score": row.candidate_score,
        "diff": _json_score_difference(row.diff),
        "baseline_passed": row.baseline_passed,
        "candidate_passed": row.candidate_passed,
        "outcome": row.outcome,
        "tags": list(row.tags),
    }


def _component_scale(exact_scores: Sequence[float | Decimal | Fraction]) -> int:
    """Use a shared decimal grid fine enough for terminating score differences."""
    bits = max(
        (value.denominator.bit_length() for value in map(_score_fraction, exact_scores)), default=1
    )
    scale: int = 10 ** max(34, 2 * bits + len(str(len(exact_scores))) + 3)
    return scale


def _component_numbers(
    scores: Sequence[float],
    exact_scores: Sequence[float | Decimal | Fraction],
    *,
    scale: int | None = None,
    published: Sequence[float | Decimal] | None = None,
    preserve_sd: bool = False,
) -> list[float | Decimal]:
    """Publish the component digits used to calculate a mean and its pass bit."""
    if len(scores) != len(exact_scores):
        return list(scores)
    numbers: list[float | Decimal] = []
    repeating: dict[int, Fraction] = {}
    for index, value in enumerate(exact_scores):
        if not isinstance(value, Fraction):
            numbers.append(value)
            continue
        try:
            numbers.append(exact_decimal_number(value))
        except ValueError:
            if scale is None:
                scale = _component_scale(exact_scores)
            repeating[index] = value
            numbers.append(terminating_decimal(Fraction(round(value * scale), scale)))
    if published is not None:
        numbers = list(published)
    if repeating and scale is not None:
        # Nearest rounding cancels complementary residuals on this grid.
        # When the exact mean lies at a float midpoint or the graded floor,
        # direct all repeating components to the side that preserves it.
        exact_mean = sum(map(_score_fraction, exact_scores), Fraction()) / len(exact_scores)
        shown_mean = sum(map(_score_fraction, numbers), Fraction()) / len(numbers)
        exact_score = _score_at_pass_floor(exact_mean)
        shown_score = _score_at_pass_floor(shown_mean)
        if shown_score != exact_score:
            rounding = math.ceil if shown_score < exact_score else math.floor
            for index, value in repeating.items():
                numbers[index] = terminating_decimal(Fraction(rounding(value * scale), scale))
        if preserve_sd:
            _preserve_component_sd(numbers, exact_scores, repeating, scale)
    return numbers


def _preserve_component_sd(
    numbers: list[float | Decimal],
    exact_scores: Sequence[float | Decimal | Fraction],
    repeating: dict[int, Fraction],
    scale: int,
) -> None:
    """Correct a repeating component's SD midpoint on the shared grid."""
    exact = list(map(_score_fraction, exact_scores))
    shown = list(map(_score_fraction, numbers))
    target = population_sd(exact)
    current = population_sd(shown)
    if current == target:
        return
    difference = abs(pvariance(shown) - pvariance(exact))

    def transfer(low: int, high: int) -> bool:
        gap = shown[high] - shown[low]
        if not gap:
            return False
        # Transfer grid units between two distinct components. Their sum
        # (and thus the corrected mean) is unchanged.
        units = math.ceil(difference * len(shown) * scale / gap) + 1
        delta = Fraction(units, scale)
        if current > target:
            delta = -delta
        trial = shown.copy()
        trial[low] -= delta
        trial[high] += delta
        if (
            any(
                _score_at_pass_floor(trial[index]) != _score_at_pass_floor(exact[index])
                or (0 <= exact[index] <= 1 and not 0 <= trial[index] <= 1)
                for index in (low, high)
            )
            or population_sd(trial) != target
        ):
            return False
        numbers[low] = terminating_decimal(trial[low])
        numbers[high] = terminating_decimal(trial[high])
        return True

    if transfer(
        min(repeating, key=repeating.__getitem__), max(repeating, key=repeating.__getitem__)
    ):
        return
    # A single repeating component can also straddle a variance boundary.
    # Try directed rounding if it preserves the already published mean.
    mean = sum(exact, Fraction()) / len(exact)
    for inward in (True, False):
        trial = list(map(_score_fraction, numbers))
        for index, value in repeating.items():
            rounding = math.ceil if (value < mean) == inward else math.floor
            trial[index] = Fraction(rounding(value * scale), scale)
        if population_sd(trial) == target and _score_at_pass_floor(
            sum(trial, Fraction()) / len(trial)
        ) == _score_at_pass_floor(mean):
            for index in repeating:
                numbers[index] = terminating_decimal(trial[index])
            return

    # If the only repeating component is the exact mean, every finite decimal
    # spelling increases the variance. Try transfers between distinct scores,
    # starting with the extrema. An extremum at a float midpoint may only
    # move in one direction, so other pairs can be necessary.
    ordered = sorted(range(len(shown)), key=shown.__getitem__)
    for low in ordered:
        for high in reversed(ordered):
            if shown[high] <= shown[low]:
                break
            if transfer(low, high):
                return


def _round_panel_matrix(exact: list[list[Fraction]], scale: int) -> list[list[Fraction]]:
    """Round each component and both sets of marginal sums to the decimal grid."""
    units = [[value * scale for value in panel] for panel in exact]
    residuals = [[value % 1 for value in panel] for panel in units]
    # Add a dummy column and row so every residual row and column sums to an
    # integer. Their eventual rounding lets noninteger marginal sums round
    # to either adjacent grid value.
    for panel in residuals:
        panel.append(-sum(panel, Fraction()) % 1)
    residuals.append([-sum(col, Fraction()) % 1 for col in zip(*residuals, strict=True)])
    height, width = len(residuals), len(residuals[0])
    neighbors: list[set[int]] = [set() for _ in range(height + width)]
    for i, panel in enumerate(residuals):
        for j, value in enumerate(panel):
            if value:
                neighbors[i].add(height + j)
                neighbors[height + j].add(i)
    # Noninteger cells form edges between their row and column. Each vertex
    # with an edge has degree at least two because its sum is an integer.
    # Round along alternating cycles, preserving every sum until all edges
    # have reached zero or one.
    for start in range(height):
        while neighbors[start]:
            path = [start]
            visited = {start: 0}
            while True:
                previous = path[-2] if len(path) > 1 else -1
                vertex = min(neighbors[path[-1]] - {previous})
                if vertex in visited:
                    cycle = path[visited[vertex] :] + [vertex]
                    break
                visited[vertex] = len(path)
                path.append(vertex)
            edges = [
                (min(a, b), max(a, b) - height) for a, b in zip(cycle[:-1], cycle[1:], strict=True)
            ]
            increase, decrease = edges[::2], edges[1::2]
            step = min(
                min(1 - residuals[i][j] for i, j in increase),
                min(residuals[i][j] for i, j in decrease),
            )
            for delta, cells in ((step, increase), (-step, decrease)):
                for i, j in cells:
                    residuals[i][j] += delta
                    if residuals[i][j] in (0, 1):
                        neighbors[i].remove(height + j)
                        neighbors[height + j].remove(i)
    return [
        [(math.floor(value) + residuals[i][j]) / scale for j, value in enumerate(panel)]
        for i, panel in enumerate(units)
    ]


def _preserve_panel_disagreement(
    exact: list[list[Fraction]], numbers: list[list[float | Decimal]], scale: int
) -> None:
    """Preserve both panel means and cross-case judge statistics."""
    shown = [list(map(_score_fraction, panel)) for panel in numbers]
    if shown == exact:
        return
    target = mean_pairwise_absolute(exact)

    def projections(panels: list[list[Fraction]]) -> tuple[float, ...]:
        components = tuple(_score_at_pass_floor(value) for panel in panels for value in panel)
        means = tuple(
            _score_at_pass_floor(sum(group, Fraction()) / len(group))
            for group in (*panels, *zip(*panels, strict=True))
        )
        return components + means

    expected = projections(exact)

    def publish(trial: list[list[Fraction]]) -> bool:
        if mean_pairwise_absolute(trial) != target or projections(trial) != expected:
            return False
        for i, (before, after) in enumerate(zip(shown, trial, strict=True)):
            for j, (old, new) in enumerate(zip(before, after, strict=True)):
                if old != new:
                    numbers[i][j] = terminating_decimal(new)
        return True

    def gap_total(panels: list[list[Fraction]]) -> Fraction:
        width = len(panels[0])
        return sum(
            (
                (2 * index - width + 1) * value
                for panel in panels
                for index, value in enumerate(sorted(panel))
            ),
            Fraction(),
        )

    def correct(working: list[list[Fraction]]) -> bool:
        current = mean_pairwise_absolute(working)
        if current == target:
            return publish(working)
        trial = [panel.copy() for panel in working]
        for panel, rounded in zip(exact, trial, strict=True):
            for column, value in enumerate(panel):
                # Each score contributes positively to gaps with lower scores
                # and negatively to gaps with higher scores. Direct rounding
                # according to that balance, which can vary from case to case.
                rank = sum((value > other) - (value < other) for other in panel)
                if not rank or (value * scale).denominator == 1:
                    continue
                try:
                    terminating_decimal(value)
                except ValueError:
                    pass
                else:
                    continue
                rounding = math.floor if (rank > 0) == (current > target) else math.ceil
                rounded[column] = Fraction(rounding(value * scale), scale)

        if publish(trial):
            return True

        # A column mean can require the opposite rounding direction from the
        # disagreement. Compensate in another component, including one whose
        # exact decimal terminates, without changing its float or either mean.
        residual = gap_total(exact) - gap_total(working)
        trial = [panel.copy() for panel in working]
        for i, panel in enumerate(working):
            for j, value in enumerate(panel):
                rank = sum((value > other) - (value < other) for other in panel)
                if not rank:
                    continue
                correction = residual * scale / rank
                units = math.ceil(correction) if correction > 0 else math.floor(correction)
                revised = value + Fraction(units, scale)
                if not 0 <= revised <= 1:
                    continue
                trial[i][j] = revised
                if publish(trial):
                    return True
                trial[i][j] = value
        return False

    if correct(shown):
        return
    if projections(shown) != expected:
        # Independent column rounding can undo the previously corrected row
        # means. Balance both dimensions before correcting the disagreement.
        correct(_round_panel_matrix(exact, scale))


def _preserve_panel_means(
    results: Sequence[CaseResult], rows: Sequence[dict[str, Any]], scale: int
) -> None:
    """Round judge columns together when their cross-case mean needs correction."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for index, result in enumerate(results):
        labels = tuple(label for label, _ in result.judge_scores)
        if len(labels) >= 2:
            groups.setdefault(labels, []).append(index)
    for labels, indices in groups.items():
        exact_panels = [
            list(map(_score_fraction, results[index]._exact_judge_scores))
            if len(results[index]._exact_judge_scores) == len(labels)
            else [_score_fraction(value) for _, value in results[index].judge_scores]
            for index in indices
        ]
        for column in range(len(labels)):
            values = [results[index].judge_scores[column][1] for index in indices]
            exact = [
                results[index]._exact_judge_scores[column]
                if len(results[index]._exact_judge_scores) == len(labels)
                else value
                for index, value in zip(indices, values, strict=True)
            ]
            published = [rows[index]["judge_scores"][column][1] for index in indices]
            numbers = _component_numbers(values, exact, scale=scale, published=published)
            for index, number in zip(indices, numbers, strict=True):
                rows[index]["judge_scores"][column][1] = number
        published_panels = [
            [entry[1] for entry in rows[index]["judge_scores"]] for index in indices
        ]
        _preserve_panel_disagreement(exact_panels, published_panels, scale)
        for index, panel in zip(indices, published_panels, strict=True):
            for column, number in enumerate(panel):
                rows[index]["judge_scores"][column][1] = number


def _case_result_to_dict(
    result: CaseResult, *, exact_latency: bool, judge_scale: int
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "case_id": result.case_id,
        "output": result.output,
        "scores": dict(result.scores),
        "score": result.score,
        "passed": result.passed,
        "latency_ms": _json_exact_latency(result.latency_ms, exact_float=exact_latency),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "cached": result.cached,
        "error": result.error,
        "tags": list(result.tags),
        "sample_scores": _component_numbers(
            result.sample_scores, result._exact_sample_scores, preserve_sd=True
        ),
        "sample_outputs": list(result.sample_outputs),
        "score_sd": result.score_sd,
        "n_samples": result.n_samples,
    }
    # Explicit source units disambiguate JSON number spellings that could
    # otherwise be loaded as a different numeric type.
    if isinstance(result.score, Decimal):
        payload["score_decimal"] = True
    elif (
        isinstance(result.score, float)
        and result.score.is_integer()
        and result.score != Decimal(str(result.score))
    ):
        payload["score_binary64"] = True
    if result.n_samples > 1:
        # Older reports may contain just one of the sample lists. Preserve
        # the omission so the re-exported report still satisfies validation.
        if not result.sample_outputs and result.sample_scores:
            del payload["sample_outputs"]
        if not result.sample_scores and result.sample_outputs:
            del payload["sample_scores"]
    if result.judge_scores:
        labels, scores = zip(*result.judge_scores, strict=True)
        numbers = _component_numbers(scores, result._exact_judge_scores, scale=judge_scale)
        payload["judge_scores"] = [
            [label, number] for label, number in zip(labels, numbers, strict=True)
        ]
    if (
        not exact_latency
        and isinstance(result.latency_ms, float)
        and math.isfinite(result.latency_ms)
        and Decimal.from_float(result.latency_ms) != Decimal(str(result.latency_ms))
    ):
        # json.dumps uses the shortest float spelling. Preserve the recorded
        # binary value when this dictionary is subsequently loaded from JSON.
        payload["latency_ms_binary64"] = True
    if result.case_input:
        payload["input_length"] = len(result.case_input)
    elif result.input_length is not None:
        payload["input_length"] = result.input_length
    return payload


def _cell(text: str) -> str:
    return strip_unpaired_surrogates(text).replace("|", "\\|").replace("\n", " ")


def _html(text: object) -> str:
    return html.escape(strip_unpaired_surrogates(str(text)), quote=True)


def _num(value: float | Decimal) -> str:
    return _fmt_at(value, 6)


def _fmt_stat(value: float) -> str:
    if not math.isfinite(value):
        if value > 0:
            return "inf"
        if value < 0:
            return "-inf"
        return "nan"
    return f"{value:.6f}"


def _fmt_effect(value: float) -> str:
    """Print a signed statistic so a nonzero value never reads as zero."""
    if not math.isfinite(value):
        return _fmt_stat(value)
    return _fmt_vs_zero(value)


def _json_number(value: float) -> float | None:
    if math.isfinite(value):
        return value
    return None


def _slice_to_dict(item: SliceSummary) -> dict[str, Any]:
    return {
        "tag": item.tag,
        "n": item.n,
        "mean_diff": _json_score_difference(item.mean_diff),
        "ci_low": _json_score_difference(item.ci_low),
        "ci_high": _json_score_difference(item.ci_high),
        "wins": item.wins,
        "losses": item.losses,
        "ties": item.ties,
    }


def _failure_cluster_to_dict(cluster: FailureCluster) -> dict[str, Any]:
    return {
        "label_terms": list(cluster.label_terms),
        "case_ids": list(cluster.case_ids),
        "size": cluster.size,
        "mean_score_drop": _json_score_difference(cluster.mean_score_drop),
    }


def _text_failure_modes(
    clusters: Sequence[FailureCluster],
    embedder: str | None,
) -> list[str]:
    lines = ["failure_modes:", f"embedder={embedder or ''}"]
    if not clusters:
        lines.append("- none")
        return lines
    places = _column_places([cluster.mean_score_drop for cluster in clusters])
    for index, cluster in enumerate(clusters, start=1):
        terms = ",".join(cluster.label_terms)
        cases = ",".join(cluster.case_ids)
        lines.append(
            f"- {index} size={cluster.size} "
            f"mean_score_drop={_fmt_at(cluster.mean_score_drop, places)} "
            f"label={terms} cases={cases}"
        )
    return lines


def _markdown_failure_modes(
    clusters: Sequence[FailureCluster],
    embedder: str | None,
) -> list[str]:
    lines = ["## Failure modes", "", f"Embedder: `{embedder or ''}`", ""]
    if not clusters:
        lines.extend(["No score regressions to cluster.", ""])
        return lines
    lines.extend(
        [
            "| Cluster | Size | Mean score drop | Label | Cases |",
            "| ---: | ---: | ---: | --- | --- |",
        ]
    )
    places = _column_places([cluster.mean_score_drop for cluster in clusters])
    for index, cluster in enumerate(clusters, start=1):
        terms = ", ".join(cluster.label_terms)
        cases = ", ".join(cluster.case_ids)
        lines.append(
            f"| {index} | {cluster.size} | {_fmt_at(cluster.mean_score_drop, places)} | "
            f"{_cell(terms)} | {_cell(cases)} |"
        )
    lines.append("")
    return lines


def _html_failure_modes(
    clusters: Sequence[FailureCluster],
    embedder: str | None,
) -> list[str]:
    lines = [
        "    <section>",
        "      <h2>Failure modes</h2>",
        f"      <p>Embedder <code>{_html(embedder or '')}</code></p>",
    ]
    if not clusters:
        lines.extend(
            [
                "      <p>No score regressions to cluster.</p>",
                "    </section>",
            ]
        )
        return lines
    lines.extend(
        [
            "      <table>",
            "        <thead>",
            "          <tr>",
            '            <th scope="col" class="num">Cluster</th>',
            '            <th scope="col" class="num">Size</th>',
            '            <th scope="col" class="num">Mean score drop</th>',
            '            <th scope="col">Label</th>',
            '            <th scope="col">Cases</th>',
            "          </tr>",
            "        </thead>",
            "        <tbody>",
        ]
    )
    places = _column_places([cluster.mean_score_drop for cluster in clusters])
    for index, cluster in enumerate(clusters, start=1):
        terms = ", ".join(cluster.label_terms)
        cases = ", ".join(cluster.case_ids)
        lines.append(
            "          <tr>"
            f'<td class="num">{index}</td>'
            f'<td class="num">{cluster.size}</td>'
            f'<td class="num">{_fmt_at(cluster.mean_score_drop, places)}</td>'
            f"<td>{_html(terms)}</td>"
            f"<td>{_html(cases)}</td>"
            "</tr>"
        )
    lines.extend(["        </tbody>", "      </table>", "    </section>"])
    return lines


def _slice_markdown(comparison: Comparison) -> list[str]:
    if not comparison.slices:
        return []
    level = int(round((1.0 - comparison.alpha) * 100))
    lines = [
        "## Slices",
        "",
        f"| Tag | n | Mean diff | {level}% CI low | {level}% CI high | Wins | Losses | Ties |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in comparison.slices:
        lines.append(
            f"| {_cell(item.tag)} | {item.n} | {_fmt_vs_zero(item.mean_diff)} | "
            f"{_fmt_vs_zero(item.ci_low)} | {_fmt_vs_zero(item.ci_high)} | {item.wins} | "
            f"{item.losses} | {item.ties} |"
        )
    lines.append("")
    return lines


def _html_slice_section(comparison: Comparison) -> list[str]:
    if not comparison.slices:
        return []
    level = int(round((1.0 - comparison.alpha) * 100))
    lines = [
        "    <section>",
        "      <h2>Slices</h2>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Tag</th>',
        '            <th scope="col" class="num">n</th>',
        '            <th scope="col" class="num">Mean diff</th>',
        f'            <th scope="col" class="num">{level}% CI low</th>',
        f'            <th scope="col" class="num">{level}% CI high</th>',
        '            <th scope="col" class="num">Wins</th>',
        '            <th scope="col" class="num">Losses</th>',
        '            <th scope="col" class="num">Ties</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
    ]
    for item in comparison.slices:
        lines.append(
            "          <tr>"
            f"<td>{_html(item.tag)}</td>"
            f'<td class="num">{item.n}</td>'
            f'<td class="num">{_fmt_vs_zero(item.mean_diff)}</td>'
            f'<td class="num">{_fmt_vs_zero(item.ci_low)}</td>'
            f'<td class="num">{_fmt_vs_zero(item.ci_high)}</td>'
            f'<td class="num">{item.wins}</td>'
            f'<td class="num">{item.losses}</td>'
            f'<td class="num">{item.ties}</td>'
            "</tr>"
        )
    lines.extend(["        </tbody>", "      </table>", "    </section>"])
    return lines


def _html_bool(value: bool) -> str:
    return "true" if value else "false"


def _html_excerpt(text: str, limit: int = 160) -> str:
    compact = " ".join(text.split())
    if len(compact) > limit:
        compact = compact[: limit - 3] + "..."
    return _html(compact)


def _html_stat_row(label: str, value: str) -> str:
    return f'          <tr><td>{_html(label)}</td><td class="num">{_html(value)}</td></tr>'


def _html_run_row(result: RunResult, mean_score: str) -> str:
    return (
        "<tr>"
        f"<td>{_html(result.config_name)}</td>"
        f'<td class="num">{mean_score}</td>'
        f'<td class="num">{_num(result.pass_rate)}</td>'
        f'<td class="num">{_fmt_precise(result._total_latency_number())}</td>'
        "</tr>"
    )


def _comparison_mean_latencies(comparison: Comparison) -> list[float | Decimal]:
    return mean_latency_numbers(
        [comparison.baseline.mean_latency_ms, comparison.candidate.mean_latency_ms],
        exact_float_value=True,
    )


def _text_usage(result: RunResult, label: str, mean_latency: float | Decimal) -> list[str]:
    return [
        f"{label}_mean_latency_ms={_fmt_precise(mean_latency)}",
        f"{label}_p95_latency_ms={_fmt_precise(result._p95_latency_number())}",
        f"{label}_total_tokens={result.total_tokens}",
        f"{label}_cached_cases={result.n_cached}",
    ]


def _text_pairwise(comparison: Comparison) -> list[str]:
    summary = comparison.pairwise
    if summary is None:
        return []
    return [
        f"pairwise_win_rate={summary.win_rate:.6f}",
        f"pairwise_ci_low={summary.ci_low:.6f}",
        f"pairwise_ci_high={summary.ci_high:.6f}",
        f"pairwise_wins={summary.wins}",
        f"pairwise_losses={summary.losses}",
        f"pairwise_ties={summary.ties}",
    ]


def _text_judge_agreement(comparison: Comparison) -> list[str]:
    if not comparison.judge_agreement:
        return []
    lines = ["judge_agreement:", JUDGE_AGREEMENT_DEFINITION]
    for item in comparison.judge_agreement:
        means = ",".join(
            f"{label}:{_fmt_precise(mean)}"
            for label, mean in zip(item.labels, item.per_judge_mean, strict=True)
        )
        lines.append(
            f"- side={item.side} config={item.config_name} n_cases={item.n_cases} "
            f"n_judges={item.n_judges} mean_pairwise_abs={_fmt_precise(item.mean_pairwise_abs)} "
            f"fleiss_kappa={_fmt_kappa(item.fleiss_kappa)} "
            f"pass_threshold={_fmt_precise(item.pass_threshold)} per_judge_mean={means}"
        )
        lines.extend(f"  note: {note}" for note in item.notes)
    return lines


def _fmt_kappa(value: float | None) -> str:
    if value is None:
        return "undefined"
    return _fmt_stat(value)


def _markdown_usage(comparison: Comparison) -> list[str]:
    baseline_latency, candidate_latency = _comparison_mean_latencies(comparison)
    return [
        "## Latency and usage",
        "",
        "Latency is the provider call. A cache hit is 0 ms and is marked cached.",
        "Token totals sum the per-case usage fields.",
        "",
        "| Config | Mean latency (ms) | P95 latency (ms) | Total tokens | Cached cases |",
        "| --- | ---: | ---: | ---: | ---: |",
        _usage_row(comparison.baseline, baseline_latency),
        _usage_row(comparison.candidate, candidate_latency),
        "",
    ]


def _usage_row(result: RunResult, mean_latency: float | Decimal) -> str:
    mean_latency_text = _fmt_precise(mean_latency)
    p95_latency = _fmt_precise(result._p95_latency_number())
    return (
        f"| {_cell(result.config_name)} | {mean_latency_text} | {p95_latency} | "
        f"{result.total_tokens} | {result.n_cached} |"
    )


def _markdown_pairwise(comparison: Comparison) -> list[str]:
    summary = comparison.pairwise
    if summary is None:
        return []
    level = int(round((1.0 - summary.alpha) * 100))
    lines = [
        "## Pairwise judge",
        "",
        "Each case is judged twice, with the outputs swapped. The score is 1",
        "when the candidate wins both orders, 0.5 on a split or a tie, and 0",
        "when it loses both. The interval is a bootstrap CI for that mean.",
        "It does not change the gate.",
        "",
        f"Rubric: `{_cell(summary.rubric)}`",
        "",
        "| Statistic | Value |",
        "| --- | ---: |",
        f"| Mean pairwise score | {summary.win_rate:.6f} |",
        f"| {level}% CI low | {summary.ci_low:.6f} |",
        f"| {level}% CI high | {summary.ci_high:.6f} |",
        f"| CI method | {summary.ci_method} |",
        "| Wins (both orders) | " + str(summary.wins) + " |",
        "| Losses (both orders) | " + str(summary.losses) + " |",
        "| Splits and ties | " + str(summary.ties) + " |",
        "",
        "| Case | Score | Outcome | Baseline first | Candidate first | Error |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for case in summary.cases:
        error = "" if case.error is None else _cell(case.error)
        lines.append(
            f"| {_cell(case.case_id)} | {case.score:.1f} | {case.outcome} | "
            f"{case.order_baseline_first} | {case.order_candidate_first} | {error} |"
        )
    lines.append("")
    return lines


def _markdown_judge_agreement(comparison: Comparison) -> list[str]:
    if not comparison.judge_agreement:
        return []
    lines = [
        "## Judge ensemble agreement",
        "",
        JUDGE_AGREEMENT_DEFINITION,
        "",
        "| Side | Config | Cases | Judges | Mean pairwise abs | Fleiss' kappa | Per-judge mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in comparison.judge_agreement:
        means = "; ".join(
            f"{_cell(label)} {_fmt_precise(mean)}"
            for label, mean in zip(item.labels, item.per_judge_mean, strict=True)
        )
        lines.append(
            f"| {item.side} | {_cell(item.config_name)} | {item.n_cases} | {item.n_judges} | "
            f"{_fmt_precise(item.mean_pairwise_abs)} | {_fmt_kappa(item.fleiss_kappa)} | {means} |"
        )
    notes = [note for item in comparison.judge_agreement for note in item.notes]
    if notes:
        lines.extend(["", *[f"- {_cell(note)}" for note in notes]])
    lines.append("")
    return lines


def _html_usage_section(comparison: Comparison) -> list[str]:
    baseline_latency, candidate_latency = _comparison_mean_latencies(comparison)
    return [
        "    <section>",
        "      <h2>Latency and usage</h2>",
        "      <p>Latency is the provider call. A cache hit is 0 ms and is marked",
        "      cached. Token totals sum the per-case usage fields.</p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Config</th>',
        '            <th scope="col" class="num">Mean latency (ms)</th>',
        '            <th scope="col" class="num">P95 latency (ms)</th>',
        '            <th scope="col" class="num">Total tokens</th>',
        '            <th scope="col" class="num">Cached cases</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        f"          {_html_usage_row(comparison.baseline, baseline_latency)}",
        f"          {_html_usage_row(comparison.candidate, candidate_latency)}",
        "        </tbody>",
        "      </table>",
        "    </section>",
    ]


def _html_usage_row(result: RunResult, mean_latency: float | Decimal) -> str:
    return (
        "<tr>"
        f"<td>{_html(result.config_name)}</td>"
        f'<td class="num">{_fmt_precise(mean_latency)}</td>'
        f'<td class="num">{_fmt_precise(result._p95_latency_number())}</td>'
        f'<td class="num">{result.total_tokens}</td>'
        f'<td class="num">{result.n_cached}</td>'
        "</tr>"
    )


def _html_pairwise_section(comparison: Comparison) -> list[str]:
    summary = comparison.pairwise
    if summary is None:
        return []
    level = int(round((1.0 - summary.alpha) * 100))
    lines = [
        "    <section>",
        "      <h2>Pairwise judge</h2>",
        "      <p>Each case is judged twice, with the outputs swapped. The score is",
        "      1 when the candidate wins both orders, 0.5 on a split or a tie, and",
        "      0 when it loses both. The interval is a bootstrap CI for that mean.",
        "      It does not change the gate.</p>",
        f"      <p>Rubric <code>{_html(summary.rubric)}</code></p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Statistic</th>',
        '            <th scope="col" class="num">Value</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        _html_stat_row("Mean pairwise score", _num(summary.win_rate)),
        _html_stat_row(f"{level}% CI low", _num(summary.ci_low)),
        _html_stat_row(f"{level}% CI high", _num(summary.ci_high)),
        _html_stat_row("CI method", summary.ci_method),
        _html_stat_row("Wins (both orders)", str(summary.wins)),
        _html_stat_row("Losses (both orders)", str(summary.losses)),
        _html_stat_row("Splits and ties", str(summary.ties)),
        "        </tbody>",
        "      </table>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Case</th>',
        '            <th scope="col" class="num">Score</th>',
        '            <th scope="col">Outcome</th>',
        '            <th scope="col">Baseline first</th>',
        '            <th scope="col">Candidate first</th>',
        '            <th scope="col">Error</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
    ]
    for case in summary.cases:
        lines.append(
            "          <tr>"
            f"<td>{_html(case.case_id)}</td>"
            f'<td class="num">{case.score:.1f}</td>'
            f"<td>{_html(case.outcome)}</td>"
            f"<td>{_html(case.order_baseline_first)}</td>"
            f"<td>{_html(case.order_candidate_first)}</td>"
            f"<td>{_html(case.error or '')}</td>"
            "</tr>"
        )
    lines.extend(["        </tbody>", "      </table>", "    </section>"])
    return lines


def _html_judge_agreement_section(comparison: Comparison) -> list[str]:
    if not comparison.judge_agreement:
        return []
    lines = [
        "    <section>",
        "      <h2>Judge ensemble agreement</h2>",
        f"      <p>{_html(JUDGE_AGREEMENT_DEFINITION)}</p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Side</th>',
        '            <th scope="col">Config</th>',
        '            <th scope="col" class="num">Cases</th>',
        '            <th scope="col" class="num">Judges</th>',
        '            <th scope="col" class="num">Mean pairwise abs</th>',
        '            <th scope="col" class="num">Fleiss\' kappa</th>',
        '            <th scope="col">Per-judge mean</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
    ]
    for item in comparison.judge_agreement:
        means = "; ".join(
            f"{label} {_fmt_precise(mean)}"
            for label, mean in zip(item.labels, item.per_judge_mean, strict=True)
        )
        lines.append(
            "          <tr>"
            f"<td>{_html(item.side)}</td>"
            f"<td>{_html(item.config_name)}</td>"
            f'<td class="num">{item.n_cases}</td>'
            f'<td class="num">{item.n_judges}</td>'
            f'<td class="num">{_fmt_precise(item.mean_pairwise_abs)}</td>'
            f'<td class="num">{_html(_fmt_kappa(item.fleiss_kappa))}</td>'
            f"<td>{_html(means)}</td>"
            "</tr>"
        )
    lines.extend(["        </tbody>", "      </table>"])
    notes = [note for item in comparison.judge_agreement for note in item.notes]
    if notes:
        lines.append("      <ul>")
        lines.extend(f"        <li>{_html(note)}</li>" for note in notes)
        lines.append("      </ul>")
    lines.extend(["    </section>"])
    return lines


def _judge_agreement_to_dict(item: JudgeAgreement) -> dict[str, Any]:
    return {
        "side": item.side,
        "config_name": item.config_name,
        "n_cases": item.n_cases,
        "n_judges": item.n_judges,
        "mean_pairwise_abs": _json_score_difference(item.mean_pairwise_abs),
        "fleiss_kappa": item.fleiss_kappa,
        "pass_threshold": item.pass_threshold,
        "per_judge_mean": [
            {"label": label, "mean": mean}
            for label, mean in zip(item.labels, item.per_judge_mean, strict=True)
        ],
        "notes": list(item.notes),
        "definition": JUDGE_AGREEMENT_DEFINITION,
    }


def _pairwise_to_dict(summary: PairwiseSummary) -> dict[str, Any]:
    return {
        "rubric": summary.rubric,
        "wins": summary.wins,
        "losses": summary.losses,
        "ties": summary.ties,
        "win_rate": summary.win_rate,
        "ci_low": summary.ci_low,
        "ci_high": summary.ci_high,
        "alpha": summary.alpha,
        "ci_method": summary.ci_method,
        "n_boot": summary.n_boot,
        "seed": summary.seed,
        "cases": [
            {
                "case_id": case.case_id,
                "outcome": case.outcome,
                "score": case.score,
                "order_baseline_first": case.order_baseline_first,
                "order_candidate_first": case.order_candidate_first,
                "error": case.error,
            }
            for case in summary.cases
        ],
    }


def _dumps_report(payload: dict[str, Any], *, allow_nan: bool) -> str:
    """Emit Decimals as JSON numbers with their original precision."""
    return _dumps_with_decimals(payload, indent=2, allow_nan=allow_nan)


def _write_text(path: str | Path, text: str) -> None:
    # Surrogates are stripped so UTF-8 write cannot raise UnicodeEncodeError
    # when model output or case ids carry a lone \\ud800-style character.
    # The write is atomic: a partial write never truncates the previous file.
    atomic_write_text(path, strip_unpaired_surrogates(text))


def _fmt_usd(value: Decimal | float | None) -> str:
    if value is None:
        return "unknown"
    exact = Decimal(str(value))
    text = f"{exact:.8f}"
    if not exact.is_finite() or Decimal(text) == exact:
        return text
    return str(exact)


def _multi_sample(result: RunResult) -> bool:
    return any(item.n_samples > 1 for item in result.results)


def _least_stable(result: RunResult, limit: int = 5) -> list[CaseResult]:
    ranked = sorted(result.results, key=lambda item: (-item.score_sd, item.case_id))
    return ranked[:limit]


def _stability_to_dict(result: RunResult) -> dict[str, Any]:
    return {
        "mean_within_case_sd": result.mean_within_case_sd,
        "least_stable": [
            {"case_id": item.case_id, "score_sd": item.score_sd} for item in _least_stable(result)
        ],
    }


def _cost_to_dict(estimate: CostEstimate, *, exact_costs: bool) -> dict[str, Any]:
    usd = estimate.exact_usd if exact_costs and estimate.exact_usd is not None else estimate.usd
    return {"model": estimate.model, "usd": usd, "note": estimate.note}


def _comparison_cost_dict(comparison: Comparison, *, exact_costs: bool) -> dict[str, Any] | None:
    baseline = comparison.baseline.cost
    candidate = comparison.candidate.cost
    if baseline is None and candidate is None:
        return None
    if baseline is None or candidate is None:
        return {
            "baseline": None
            if baseline is None
            else _cost_to_dict(baseline, exact_costs=exact_costs),
            "candidate": None
            if candidate is None
            else _cost_to_dict(candidate, exact_costs=exact_costs),
            "delta_usd": None,
            "note": "cost was estimated for only one run",
        }
    delta, note = cost_delta(baseline, candidate, exact_costs=exact_costs)
    return {
        "baseline": _cost_to_dict(baseline, exact_costs=exact_costs),
        "candidate": _cost_to_dict(candidate, exact_costs=exact_costs),
        "delta_usd": delta,
        "note": note,
    }


def _drift_to_dict(summary: DriftSummary) -> dict[str, Any]:
    return {
        "embedder": summary.embedder,
        "definition": DRIFT_DEFINITION,
        "mean_drift": summary.mean_drift,
        "max_drift": summary.max_drift,
        "top": [{"case_id": item.case_id, "drift": item.drift} for item in summary.top],
        "per_case": [{"case_id": item.case_id, "drift": item.drift} for item in summary.per_case],
    }


def _text_cost(comparison: Comparison) -> list[str]:
    payload = _comparison_cost_dict(comparison, exact_costs=True)
    if payload is None:
        return []
    baseline = payload["baseline"]
    candidate = payload["candidate"]
    lines = [
        "baseline_cost_usd=" + _fmt_usd(None if baseline is None else baseline["usd"]),
        "candidate_cost_usd=" + _fmt_usd(None if candidate is None else candidate["usd"]),
        "cost_delta_usd=" + _fmt_usd(payload["delta_usd"]),
    ]
    if payload["note"]:
        lines.append(f"cost_note={payload['note']}")
    return lines


def _text_drift(comparison: Comparison) -> list[str]:
    summary = comparison.drift
    if summary is None:
        return []
    lines = [
        f"drift_embedder={summary.embedder}",
        f"drift_definition={DRIFT_DEFINITION}",
        f"mean_drift={_fmt_vs_zero(summary.mean_drift)}",
        f"max_drift={_fmt_vs_zero(summary.max_drift)}",
        "top_drift:",
    ]
    if not summary.top:
        lines.append("- none")
        return lines
    for item in summary.top:
        lines.append(f"- {item.case_id} {_fmt_vs_zero(item.drift)}")
    return lines


def _text_stability(comparison: Comparison) -> list[str]:
    if not (_multi_sample(comparison.baseline) or _multi_sample(comparison.candidate)):
        return []
    lines = ["stability:"]
    for result in (comparison.baseline, comparison.candidate):
        label = result.config_name
        lines.append(f"{label}_mean_within_case_sd={_fmt_precise(result.mean_within_case_sd)}")
        lines.append(f"{label}_least_stable:")
        ranked = _least_stable(result)
        if not ranked:
            lines.append("- none")
            continue
        for item in ranked:
            lines.append(f"- {item.case_id} {_fmt_precise(item.score_sd)}")
    return lines


def _markdown_cost(comparison: Comparison) -> list[str]:
    payload = _comparison_cost_dict(comparison, exact_costs=True)
    if payload is None:
        return []
    lines = [
        "## Estimated cost",
        "",
        "USD from the pricing file: prompt tokens / 1000 * prompt_per_1k",
        "+ completion tokens / 1000 * completion_per_1k.",
        "The delta is candidate minus baseline. An unknown model is not a number.",
        "Zero token counts cost 0.",
        "",
        "| Config | Model | USD | Note |",
        "| --- | --- | ---: | --- |",
    ]
    for label, estimate in (
        ("baseline", payload["baseline"]),
        ("candidate", payload["candidate"]),
    ):
        if estimate is None:
            lines.append(f"| {label} |  | unknown |  |")
            continue
        note = "" if estimate["note"] is None else _cell(str(estimate["note"]))
        lines.append(
            f"| {label} | {_cell(str(estimate['model']))} | {_fmt_usd(estimate['usd'])} | {note} |"
        )
    lines.append(f"| delta (candidate - baseline) |  | {_fmt_usd(payload['delta_usd'])} |  |")
    if payload["note"]:
        lines.extend(["", _cell(str(payload["note"]))])
    lines.append("")
    return lines


def _markdown_drift(comparison: Comparison) -> list[str]:
    summary = comparison.drift
    if summary is None:
        return []
    lines = [
        "## Semantic drift",
        "",
        DRIFT_DEFINITION + ".",
        "Identical output strings have drift 0.",
        f"Embedder: `{summary.embedder}`",
        "",
        "| Statistic | Value |",
        "| --- | ---: |",
        f"| Mean drift | {_fmt_vs_zero(summary.mean_drift)} |",
        f"| Max drift | {_fmt_vs_zero(summary.max_drift)} |",
        "",
        "| Case | Drift |",
        "| --- | ---: |",
    ]
    if not summary.top:
        lines.append("| none |  |")
    for item in summary.top:
        lines.append(f"| {_cell(item.case_id)} | {_fmt_vs_zero(item.drift)} |")
    lines.append("")
    return lines


def _markdown_stability(comparison: Comparison) -> list[str]:
    if not (_multi_sample(comparison.baseline) or _multi_sample(comparison.candidate)):
        return []
    lines = [
        "## Stability",
        "",
        "Within-case sd is the population standard deviation of that case's",
        "sample scores (divide by N). The suite figure is the mean of those",
        "sds. The lists are the five least stable cases, highest sd first,",
        "then case id.",
        "",
        "| Config | Mean within-case sd |",
        "| --- | ---: |",
        f"| {_cell(comparison.baseline.config_name)} | "
        f"{_fmt_precise(comparison.baseline.mean_within_case_sd)} |",
        f"| {_cell(comparison.candidate.config_name)} | "
        f"{_fmt_precise(comparison.candidate.mean_within_case_sd)} |",
        "",
    ]
    for result in (comparison.baseline, comparison.candidate):
        lines.extend(
            [
                f"### {_cell(result.config_name)}",
                "",
                "| Case | SD |",
                "| --- | ---: |",
            ]
        )
        ranked = _least_stable(result)
        if not ranked:
            lines.append("| none |  |")
        for item in ranked:
            lines.append(f"| {_cell(item.case_id)} | {_fmt_precise(item.score_sd)} |")
        lines.append("")
    return lines


def _html_cost_section(comparison: Comparison) -> list[str]:
    payload = _comparison_cost_dict(comparison, exact_costs=True)
    if payload is None:
        return []
    lines = [
        "    <section>",
        "      <h2>Estimated cost</h2>",
        "      <p>USD from the pricing file: prompt tokens / 1000 * prompt_per_1k",
        "      + completion tokens / 1000 * completion_per_1k.",
        "      The delta is candidate minus baseline. An unknown model is not a number.",
        "      Zero token counts cost 0.</p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Config</th>',
        '            <th scope="col">Model</th>',
        '            <th scope="col" class="num">USD</th>',
        '            <th scope="col">Note</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
    ]
    for label, estimate in (
        ("baseline", payload["baseline"]),
        ("candidate", payload["candidate"]),
    ):
        if estimate is None:
            lines.append(
                f'          <tr><td>{label}</td><td></td><td class="num">unknown</td><td></td></tr>'
            )
            continue
        note = "" if estimate["note"] is None else _html(str(estimate["note"]))
        lines.append(
            "          <tr>"
            f"<td>{label}</td>"
            f"<td>{_html(str(estimate['model']))}</td>"
            f'<td class="num">{_html(_fmt_usd(estimate["usd"]))}</td>'
            f"<td>{note}</td>"
            "</tr>"
        )
    lines.append(
        "          <tr><td>delta (candidate - baseline)</td><td></td>"
        f'<td class="num">{_html(_fmt_usd(payload["delta_usd"]))}</td><td></td></tr>'
    )
    lines.extend(["        </tbody>", "      </table>"])
    if payload["note"]:
        lines.append(f"      <p>{_html(str(payload['note']))}</p>")
    lines.append("    </section>")
    return lines


def _html_drift_section(comparison: Comparison) -> list[str]:
    summary = comparison.drift
    if summary is None:
        return []
    lines = [
        "    <section>",
        "      <h2>Semantic drift</h2>",
        f"      <p>{_html(DRIFT_DEFINITION)}. Identical output strings have drift 0.</p>",
        f"      <p>Embedder <code>{_html(summary.embedder)}</code></p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Statistic</th>',
        '            <th scope="col" class="num">Value</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        _html_stat_row("Mean drift", _fmt_vs_zero(summary.mean_drift)),
        _html_stat_row("Max drift", _fmt_vs_zero(summary.max_drift)),
        "        </tbody>",
        "      </table>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Case</th>',
        '            <th scope="col" class="num">Drift</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
    ]
    if not summary.top:
        lines.append('          <tr><td>none</td><td class="num"></td></tr>')
    for item in summary.top:
        lines.append(
            "          <tr>"
            f"<td>{_html(item.case_id)}</td>"
            f'<td class="num">{_fmt_vs_zero(item.drift)}</td>'
            "</tr>"
        )
    lines.extend(["        </tbody>", "      </table>", "    </section>"])
    return lines


def _html_stability_section(comparison: Comparison) -> list[str]:
    if not (_multi_sample(comparison.baseline) or _multi_sample(comparison.candidate)):
        return []
    lines = [
        "    <section>",
        "      <h2>Stability</h2>",
        "      <p>Within-case sd is the population standard deviation of that case's",
        "      sample scores (divide by N). The suite figure is the mean of those",
        "      sds. The lists are the five least stable cases, highest sd first,",
        "      then case id.</p>",
        "      <table>",
        "        <thead>",
        "          <tr>",
        '            <th scope="col">Config</th>',
        '            <th scope="col" class="num">Mean within-case sd</th>',
        "          </tr>",
        "        </thead>",
        "        <tbody>",
        "          <tr>"
        f"<td>{_html(comparison.baseline.config_name)}</td>"
        f'<td class="num">{_fmt_precise(comparison.baseline.mean_within_case_sd)}</td>'
        "</tr>",
        "          <tr>"
        f"<td>{_html(comparison.candidate.config_name)}</td>"
        f'<td class="num">{_fmt_precise(comparison.candidate.mean_within_case_sd)}</td>'
        "</tr>",
        "        </tbody>",
        "      </table>",
    ]
    for result in (comparison.baseline, comparison.candidate):
        lines.extend(
            [
                f"      <h3>{_html(result.config_name)}</h3>",
                "      <table>",
                "        <thead>",
                "          <tr>",
                '            <th scope="col">Case</th>',
                '            <th scope="col" class="num">SD</th>',
                "          </tr>",
                "        </thead>",
                "        <tbody>",
            ]
        )
        ranked = _least_stable(result)
        if not ranked:
            lines.append('          <tr><td>none</td><td class="num"></td></tr>')
        for item in ranked:
            lines.append(
                "          <tr>"
                f"<td>{_html(item.case_id)}</td>"
                f'<td class="num">{_fmt_precise(item.score_sd)}</td>'
                "</tr>"
            )
        lines.extend(["        </tbody>", "      </table>"])
    lines.append("    </section>")
    return lines
