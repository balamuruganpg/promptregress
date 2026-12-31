"""Fix round 71: IRT a/b digits beside flags; nonzero Cohen's dz / paired t never print as zero."""

from __future__ import annotations

import re

from promptregress.gate import evaluate_gate
from promptregress.irt import CaseIRT, IRTResult, ModelAbility, format_irt
from promptregress.models import CaseResult, RunResult
from promptregress.report import format_text, render_html, render_markdown
from promptregress.stats import compare_runs


def _irt_result() -> IRTResult:
    return IRTResult(
        cases=[
            CaseIRT("low", 0.4999996, 0.0, True, False, False),
            CaseIRT("hard", 1.0, 0.9999996, False, False, False),
            CaseIRT("hard2", 1.0, 1.0000004, False, True, False),
            CaseIRT("easy", 1.0, -0.9999996, False, False, False),
            CaseIRT("easy2", 1.0, -1.0000004, False, False, True),
        ],
        abilities=[ModelAbility("m", 0.0, 1)],
        iterations=1,
        seed=13,
        learning_rate=0.35,
        prior_l2=0.02,
        min_discrimination=0.5,
        hard_threshold=1.0,
        easy_threshold=-1.0,
    )


def _case_rows(text: str) -> dict[str, tuple[float, float, str]]:
    rows: dict[str, tuple[float, float, str]] = {}
    for line in text.splitlines():
        match = re.fullmatch(r"\| (\w+) \| (\S+) \| (\S+) \| (\S+) \|", line)
        if match and match.group(1) not in {"case", "rank"}:
            rows[match.group(1)] = (float(match.group(2)), float(match.group(3)), match.group(4))
    return rows


def test_irt_text_values_sit_on_the_flag_side() -> None:
    rows = _case_rows(format_irt(_irt_result()))
    assert rows["low"][0] == 0.4999996 and "low_discrimination" in rows["low"][2]
    assert rows["hard"][1] < 1.0 and rows["hard"][2] == "-"
    assert rows["hard2"][1] > 1.0 and rows["hard2"][2] == "very_hard"
    assert rows["easy"][1] > -1.0 and rows["easy"][2] == "-"
    assert rows["easy2"][1] < -1.0 and rows["easy2"][2] == "very_easy"


def test_irt_text_keeps_six_places_away_from_thresholds() -> None:
    result = _irt_result()
    result.cases[:] = [CaseIRT("x", 1.25, 0.3, False, False, False)]
    assert "| x | 1.250000 | 0.300000 | - |" in format_irt(result)


def _tiny_dz_comparison():
    bs = [-1e308, 1e307, 1e307, 0.0]
    cs = [1e307, 0.5476374649428868, 1e307, -1e308]
    base = RunResult(
        "s", "baseline", [CaseResult(f"c{i}", "", {}, s, True, 1) for i, s in enumerate(bs)]
    )
    cand = RunResult(
        "s", "candidate", [CaseResult(f"c{i}", "", {}, s, True, 1) for i, s in enumerate(cs)]
    )
    return compare_runs(base, cand, n_boot=32, seed=13)


def test_nonzero_cohens_dz_parses_back_in_every_human_report() -> None:
    cmp = _tiny_dz_comparison()
    assert 0.0 < cmp.cohens_dz < 1e-300
    verdict = evaluate_gate(cmp, max_regression=0.0)
    text = format_text(cmp, verdict)
    assert float(re.search(r"cohens_dz=(\S+)", text).group(1)) == cmp.cohens_dz
    md = render_markdown(cmp, verdict)
    md_dz = re.search(r"\| Cohen's dz \| (\S+) \|", md).group(1)
    assert float(md_dz) == cmp.cohens_dz
    md_t = re.search(r"\| Paired t \| (\S+) \|", md).group(1)
    assert float(md_t) == cmp.ttest_stat
    html_text = render_html(cmp, verdict)
    assert re.search(r"Cohen&#x27;s dz</t[dh]>\s*<td[^>]*>" + re.escape(md_dz), html_text) or (
        md_dz in html_text
    )
