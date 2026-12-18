"""Lint suite files, and audit comparison reports for weak cases.

``promptregress audit`` has two modes. Suite files are linted, as described
below. When every path is a comparison report from ``compare --report-json``,
:func:`audit_comparison_files` pools the configs and reports non-discriminating,
misfitting, redundant, and dead cases. That report is advisory. Flags are
advisory — the command exits 0 with a report and never changes the gate.

Suite lint loads each path with :func:`promptregress.loading.load_suite`.
A file that fails to load is one error finding. The command keeps going
and does not raise. The loader rejects a duplicate case id at the first
repeat, so that file contributes the duplicate finding and is not linted
further. Other files are still checked.

Checks, in case order after a successful load:

- ``no_assertions`` (error). The loader allows an empty assertion list.
  ``score_case`` then returns score 0 and ``passed`` false on every output,
  so the case never checks the model text.
- ``unknown_scorer`` (error). An assertion ``kind`` is missing from
  :data:`promptregress.scorers.SCORERS`. :func:`load_scorer_plugins` runs
  first, so entry-point scorers count as known. Built-ins are not replaced.
- ``duplicate_case_id`` (error). Reported from the loader's
  ``Duplicate case id`` error, with the id on the finding.
- ``identical_input`` (warning). Two cases in the same file have the same
  ``input`` string, including whitespace. The later case is the finding and
  names the earlier id. This is the usual copy-paste.
- ``empty_reference`` (warning). A scorer that needs a reference has no
  usable target text.

The registry does not say which kinds need a reference. ``SCORERS`` and
``EXACT_KINDS`` only record the callable and the exact-type pass rule.
:data:`REFERENCE_KINDS` is therefore hardcoded from ``scorers.py``: the
kinds whose target is ``assertion.value`` when it is set, and otherwise
``case.reference`` (``exact_match``, ``contains``, ``levenshtein``,
``tfidf_cosine``). Plugins are not on that list. A blank ``value`` is
empty even when the reference is not, because a set value replaces the
reference. ``None`` falls through to the reference. A missing reference
and a missing value are both empty. Unknown kinds are not given this
warning. Kinds that do not need a reference (``regex``, ``json_valid``,
``json_schema``, ``numeric_tolerance``, ``llm_judge``, ``trace_match``)
are not warned.

Tags that appear once, including suites that would slice on them, are not
checked.

Text output is grouped by file. Each finding line has the case id (``-``
when the finding is about the file), the severity, and the message.
``--json`` prints the same findings as JSON instead of that text. The
process exits 1 when any finding is an error. Warnings alone exit 0.
"""

import heapq
import json
import math
import os
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from decimal import MAX_EMAX, Decimal, InvalidOperation, localcontext
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Literal

from promptregress.irt import _report_score, fit_runs
from promptregress.junit_xml import strip_unpaired_surrogates
from promptregress.loading import (
    SuiteError,
    _JSONFloat,
    _read_score_overflow,
    load_suite,
    strip_utf8_bom_text,
)
from promptregress.models import AssertionSpec, Case, CaseResult, RunResult
from promptregress.report import _pooled_config_names
from promptregress.risk import _comparison_from_payload, _parse_comparison_json
from promptregress.scorers import (
    EXACT_KINDS,
    EXACT_PASS_FLOOR,
    GRADED_MEAN_FLOOR,
    SCORERS,
    load_scorer_plugins,
)
from promptregress.stats import _CI_METHODS

Severity = Literal["error", "warning"]

# Kinds that read assertion.value, else case.reference. See scorers._target.
# The registry has no flag for this. Plugins are graded-or-exact only.
REFERENCE_KINDS: frozenset[str] = frozenset(
    {"exact_match", "contains", "levenshtein", "tfidf_cosine"}
)

_DUPLICATE_PREFIX = "Duplicate case id: "


@dataclass(frozen=True)
class Finding:
    """One lint result. ``case`` is empty when the finding is about the file."""

    file: str
    case: str
    severity: Severity
    check: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Findings in file order, then case order."""

    findings: tuple[Finding, ...]

    @property
    def error_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == "warning")


def audit_paths(paths: Sequence[str]) -> AuditReport:
    """Lint each path. Load errors become findings. Nothing here raises ``SuiteError``."""
    load_scorer_plugins()
    findings: list[Finding] = []
    for path in paths:
        findings.extend(_audit_path(path))
    return AuditReport(findings=tuple(findings))


def format_audit(report: AuditReport) -> str:
    """Grouped text report. Ends with a newline.

    The summary is ``errors=N warnings=M``. An empty report says
    ``no findings`` before that line. Messages are single-spaced so each
    finding stays one line.
    """
    lines: list[str] = []
    current: str | None = None
    if not report.findings:
        lines.append("no findings")
    for finding in report.findings:
        if finding.file != current:
            if current is not None:
                lines.append("")
            current = finding.file
            # Surrogates in paths / case ids (e.g. from a \\ud800 JSON escape)
            # must be stripped so printing to UTF-8 stdout cannot raise.
            lines.append(f"file: {strip_unpaired_surrogates(finding.file)}")
        case = strip_unpaired_surrogates(finding.case) if finding.case else "-"
        message = " ".join(strip_unpaired_surrogates(finding.message).split())
        lines.append(f"  case: {case}  severity: {finding.severity}  message: {message}")
    lines.append(f"errors={report.error_count} warnings={report.warning_count}")
    return "\n".join(lines) + "\n"


def audit_to_dict(report: AuditReport) -> dict[str, object]:
    """JSON-ready mapping. ``errors`` and ``warnings`` are counts."""
    return {
        "findings": [
            {
                "file": finding.file,
                "case": finding.case,
                "severity": finding.severity,
                "check": finding.check,
                "message": finding.message,
            }
            for finding in report.findings
        ],
        "errors": report.error_count,
        "warnings": report.warning_count,
    }


def _audit_path(path: str) -> list[Finding]:
    try:
        suite = load_suite(path)
    except SuiteError as exc:
        return [_load_finding(path, exc)]
    except OSError as exc:
        return [
            Finding(
                file=path,
                case="",
                severity="error",
                check="load",
                message=f"{exc.__class__.__name__}: {exc}",
            )
        ]
    return _audit_suite(path, suite.cases)


def _load_finding(path: str, exc: SuiteError) -> Finding:
    text = str(exc)
    if text.startswith(_DUPLICATE_PREFIX):
        case_id = text.removeprefix(_DUPLICATE_PREFIX)
        return Finding(
            file=path,
            case=case_id,
            severity="error",
            check="duplicate_case_id",
            message=f"duplicate case id {case_id!r}",
        )
    return Finding(file=path, case="", severity="error", check="load", message=text)


def _audit_suite(path: str, cases: Sequence[Case]) -> list[Finding]:
    findings: list[Finding] = []
    first_input: dict[str, str] = {}
    for case in cases:
        if not case.assertions:
            findings.append(
                Finding(
                    file=path,
                    case=case.id,
                    severity="error",
                    check="no_assertions",
                    message="case has no assertions; score is 0 and passed is false",
                )
            )
        else:
            findings.extend(_assertion_findings(path, case))
        previous = first_input.get(case.input)
        if previous is None:
            first_input[case.input] = case.id
        else:
            findings.append(
                Finding(
                    file=path,
                    case=case.id,
                    severity="warning",
                    check="identical_input",
                    message=f"identical input text to case {previous!r}",
                )
            )
    return findings


def _assertion_findings(path: str, case: Case) -> list[Finding]:
    findings: list[Finding] = []
    for assertion in case.assertions:
        if assertion.kind not in SCORERS:
            known = ", ".join(sorted(SCORERS))
            findings.append(
                Finding(
                    file=path,
                    case=case.id,
                    severity="error",
                    check="unknown_scorer",
                    message=f"unknown scorer kind {assertion.kind!r}. Known scorers: {known}.",
                )
            )
            continue
        if assertion.kind in REFERENCE_KINDS and _reference_blank(case, assertion):
            findings.append(
                Finding(
                    file=path,
                    case=case.id,
                    severity="warning",
                    check="empty_reference",
                    message=_empty_reference_message(assertion),
                )
            )
    return findings


def _empty_reference_message(assertion: AssertionSpec) -> str:
    if isinstance(assertion.value, str) and assertion.value.strip() == "":
        return f"{assertion.kind} value is empty"
    return f"{assertion.kind} has an empty reference and no value"


def _reference_blank(case: Case, assertion: AssertionSpec) -> bool:
    """True when the text ``_target`` would score is missing or whitespace.

    A ``value`` that is not ``None`` wins, including a blank string, so a
    blank value is empty even if the reference is filled in. ``None`` uses
    the reference.
    """
    if assertion.value is None:
        reference = case.reference
        return reference is None or reference.strip() == ""
    if isinstance(assertion.value, str):
        return assertion.value.strip() == ""
    return False


# Below this size the 2PL fit and the item correlations are not stable.
MIN_CONFIGS = 4
MIN_CASES = 5
# Fitted discrimination at or below this is "near zero". The 2PL fit clips
# ``a`` to [0.05, 5] and pulls it toward 1, so a non-separating item sits on
# the floor. This is not the IRT ``low_discrimination`` cut of 0.5.
NEAR_ZERO_DISCRIMINATION = 0.15
# Pearson point-biserial at or below this is "strongly negative".
STRONG_NEGATIVE_POINT_BISERIAL = -0.2
# Pass/fail vectors with at most this many disagreements are one redundant pair.
MAX_REDUNDANT_DISAGREEMENTS = 1
# The text and JSON list at most this many pairs. The count is still the true number.
MAX_LISTED_REDUNDANT_PAIRS = 1024
# The audit calls ``fit_runs`` with this seed. It is the project IRT default.
AUDIT_SEED = 13
AUDIT_RESPONSE = "passed"

SUITE_AUDIT_LIMIT = (
    "Flags are advisory — the command exits 0 with a report and never changes the gate."
)

_NOTE_SENTENCES: tuple[str, ...] = (
    "Suite audit reads comparison reports from compare --report-json and pools each config.",
    "A config is the baseline run or the candidate run, in file order, baseline first.",
    "Repeated default baseline and candidate labels are qualified by input report number.",
    "The same config name with the same case scores and pass bits is one config.",
    "A later copy is ignored and counted.",
    "The same name with a different score or pass bit raises ValueError.",
    "Case ids must match across configs. Missing cases are not imputed.",
    "The pass bit is the stored passed field.",
    "A config's total score is math.fsum of its case scores.",
    "The point-biserial of a case is the Pearson correlation of its pass vector with the totals.",
    "The pass vector is 1 when the case passed and 0 when it failed.",
    "Pearson divides the centered sum of products by the square root of the two sums of squares.",
    "The correlation is undefined when either sum of squares is 0. Undefined is not a misfit.",
    (
        "A misfit is a defined point-biserial at or below "
        f"{STRONG_NEGATIVE_POINT_BISERIAL}, which is strongly negative."
    ),
    "The case score is inside the total, so that part-whole effect pulls the correlation up.",
    (
        "Discrimination is the project's 2PL fit on pass/fail "
        f"(fit_runs response {AUDIT_RESPONSE}, seed {AUDIT_SEED}), not on graded scores."
    ),
    (
        "A non-discriminating case has fitted discrimination at or below "
        f"{NEAR_ZERO_DISCRIMINATION}."
    ),
    "The fit clips discrimination to [0.05, 5] and pulls it toward 1.",
    "A non-separating item sits near 0.05.",
    "This cut is not the IRT low_discrimination flag, which uses 0.5.",
    "A redundant pair is two cases whose pass bits match, or differ on at most one config.",
    "They cost runtime and add no signal.",
    "A dead case passed on every config, or failed on every config, so it has no variance.",
    "That is distinct from non-discrimination.",
    "Non-discrimination is a fitted value and can occur when the case still varies.",
    (
        f"Fewer than {MIN_CONFIGS} configs or fewer than {MIN_CASES} cases raises ValueError, "
        "as do non-finite scores and unpairable inputs."
    ),
    SUITE_AUDIT_LIMIT,
    "A flagged case is a property of these configs.",
    "A case that is dead here can still separate a config that was not in the files.",
    "The fit is not a standard error, and a flag is not by itself a reason to delete a case.",
    "Text rounds fitted values to 6 decimals. JSON keeps the stored floats.",
)

SUITE_AUDIT_NOTE = " ".join(_NOTE_SENTENCES)

FlagName = Literal["non_discriminating", "misfit", "redundant", "dead"]


@dataclass(frozen=True)
class AuditedCase:
    """One case after the fit. ``passes`` is ``1``/``0`` in config order."""

    case_id: str
    discrimination: float
    difficulty: float
    point_biserial: float | None
    n_pass: int
    passes: str
    flags: tuple[FlagName, ...]


@dataclass(frozen=True)
class RedundantPair:
    """Two cases whose pass bits differ in at most one config.

    ``case_a`` is the earlier case in the first config's order.
    """

    case_a: str
    case_b: str
    disagreements: int


@dataclass(frozen=True)
class IgnoredConfig:
    """A repeated config name whose scores and pass bits matched the copy that was kept."""

    config: str
    path: str
    kept_path: str


@dataclass(frozen=True)
class ConfigFit:
    """One config's total score and its fitted ability. ``rank`` 1 is the highest theta."""

    config: str
    total_score: float
    theta: float
    rank: int


@dataclass(frozen=True)
class SuiteAuditReport:
    """Advisory suite-quality report. It does not carry a gate verdict."""

    comparison_paths: tuple[str, ...]
    configs: tuple[str, ...]
    cases: tuple[AuditedCase, ...]
    redundant_pairs: tuple[RedundantPair, ...]
    config_fits: tuple[ConfigFit, ...]
    duplicates_ignored: tuple[IgnoredConfig, ...]
    seed: int
    iterations: int
    redundant_pair_count: int = 0
    note: str = SUITE_AUDIT_NOTE

    @property
    def n_comparisons(self) -> int:
        return len(self.comparison_paths)

    @property
    def n_configs(self) -> int:
        return len(self.configs)

    @property
    def n_cases(self) -> int:
        return len(self.cases)

    def cases_with(self, flag: FlagName) -> tuple[AuditedCase, ...]:
        return tuple(case for case in self.cases if flag in case.flags)


def is_comparison_report(path: str | Path) -> bool:
    """True when ``path`` looks like ``compare --report-json``.

    A read error, invalid JSON, or any other shape is False. The suite
    linter then owns the path. This does not fully validate the runs.
    """
    payload = _read_json_value(path)
    if not isinstance(payload, dict):
        return False
    return _is_run_side(payload.get("baseline")) and _is_run_side(payload.get("candidate"))


def audit_comparison_files(paths: Sequence[str | Path]) -> SuiteAuditReport:
    """Load comparison reports and audit the pooled configs.

    Uses the same parser as :func:`promptregress.risk.load_comparison`. A file that
    is not a comparison, a non-finite score, or unpairable cases raises
    ``ValueError``. Fewer than :data:`MIN_CONFIGS` distinct configs or
    :data:`MIN_CASES` cases raises ``ValueError``. Each report counts once,
    including copies with identical decoded JSON and multiple paths to the same file.
    """
    if isinstance(paths, (str, bytes)):
        raise ValueError("paths must be a sequence of comparison files")
    if not paths:
        raise ValueError("suite audit needs at least one comparison report")
    listed: list[str] = []
    seen: set[tuple[int, int]] = set()
    seen_contents: set[bytes] = set()
    reports = []
    for path in paths:
        target = Path(path)
        with target.open("rb") as handle:
            info = os.fstat(handle.fileno())
            identity = (info.st_dev, info.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            data = handle.read()
        payload = _parse_comparison_json(target, data, parse_float=_audit_float)
        # Audit pools run rows and validates stored summaries at their original precision.
        comparison = _comparison_from_payload(target, payload, restore_settings=False)
        _validate_summary_fields(target, payload)
        canonical = _canonical_json(payload)
        digest = sha256(canonical.encode("ascii")).digest()
        if digest in seen_contents:
            continue
        seen_contents.add(digest)
        listed.append(str(path))
        reports.append((comparison.baseline, comparison.candidate))
    names = _pooled_config_names([[run.config_name for run in runs] for runs in reports])
    entries = [
        (replace(run, config_name=name), path)
        for path, runs, report_names in zip(listed, reports, names, strict=True)
        for run, name in zip(runs, report_names, strict=True)
    ]
    return _audit(entries, comparison_paths=tuple(listed))


def _validate_summary_fields(path: Path, payload: dict[str, object]) -> None:
    """Check stored counts and intervals that contribute to the digest."""
    outcomes = ("wins", "losses", "ties")
    _validate_counts(payload, (*outcomes, "mcnemar_b", "mcnemar_c"), f"{path}: ")
    _validate_ci_settings(payload, f"{path}: ")
    _validate_ci_endpoints(payload, f"{path}: ")
    for side in ("baseline", "candidate"):
        run = payload.get(side)
        if isinstance(run, dict):
            _validate_counts(
                run,
                ("total_prompt_tokens", "total_completion_tokens", "total_tokens", "n_cached"),
                f"{path}: {side}.",
            )
    pairwise = payload.get("pairwise")
    if isinstance(pairwise, dict):
        _validate_counts(pairwise, (*outcomes, "n_boot"), f"{path}: pairwise.")
        if pairwise.get("n_boot") == 0:
            raise ValueError(f"{path}: pairwise.n_boot must be an integer >= 1")
        if "seed" in pairwise:
            seed = pairwise["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"{path}: pairwise.seed must be an integer")
        _validate_ci_settings(pairwise, f"{path}: pairwise.")
        _validate_ci_endpoints(pairwise, f"{path}: pairwise.")
    _validate_count_rows(payload.get("slices"), ("n", *outcomes), f"{path}: slices", intervals=True)
    _validate_count_rows(
        payload.get("judge_agreement"), ("n_cases", "n_judges"), f"{path}: judge_agreement"
    )
    clustering = payload.get("failure_clustering")
    if isinstance(clustering, dict):
        _validate_count_rows(
            clustering.get("clusters"), ("size",), f"{path}: failure_clustering.clusters"
        )


def _validate_ci_settings(fields: dict[str, object], label: str) -> None:
    if "alpha" in fields:
        alpha_value = fields["alpha"]
        if isinstance(alpha_value, bool) or not isinstance(alpha_value, (int, float, str)):
            raise ValueError(f"{label}alpha must be in [0, 1)")
        try:
            alpha = float(alpha_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}alpha must be in [0, 1)") from exc
        in_range = 0 <= alpha < 1
        if alpha == 1:
            if isinstance(alpha_value, _RoundedNumber):
                exact = alpha_value.exact
                in_range = isinstance(exact, Decimal) and exact < 1
            elif isinstance(alpha_value, str):
                in_range = Decimal(alpha_value) < 1
        # A string's significand gives its exact sign even if its exponent
        # is too large for Decimal to represent.
        if not in_range or (
            alpha == 0
            and (
                (
                    isinstance(alpha_value, _RoundedNumber)
                    and _canonical_decimal(alpha_value).startswith("-")
                )
                or (
                    isinstance(alpha_value, str)
                    and Decimal(alpha_value.lower().partition("e")[0]) < 0
                )
            )
        ):
            raise ValueError(f"{label}alpha must be in [0, 1)")
    if "ci_method" in fields:
        method = fields["ci_method"]
        if not isinstance(method, str) or method not in _CI_METHODS:
            raise ValueError(f"{label}ci_method must be 'percentile' or 'bca'")


def _validate_ci_endpoints(fields: dict[str, object], label: str) -> None:
    bounds = []
    for key in ("ci_low", "ci_high"):
        if key in fields:
            value = _read_score_overflow(fields[key])
            if isinstance(value, (int, _RoundedNumber)) and not isinstance(value, bool):
                bounds.append(_decimal_order_key(value))
            elif isinstance(value, float) and math.isinf(value):
                # Signed infinities sort beyond every exact finite JSON number.
                bounds.append((-1 if value < 0 else 1, Decimal(value), Decimal(0)))
            else:
                raise ValueError(f"{label}{key} must be a number")
    if len(bounds) == 2 and bounds[0] > bounds[1]:
        raise ValueError(f"{label}ci_low must be <= ci_high")


def _validate_count_rows(
    rows: object, keys: tuple[str, ...], label: str, *, intervals: bool = False
) -> None:
    if isinstance(rows, list):
        for index, row in enumerate(rows):
            if isinstance(row, dict):
                row_label = f"{label}[{index}]."
                _validate_counts(row, keys, row_label)
                if intervals:
                    _validate_ci_endpoints(row, row_label)


def _validate_counts(fields: dict[str, object], keys: tuple[str, ...], label: str) -> None:
    for key in keys:
        if key in fields:
            value = fields[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label}{key} must be a non-negative integer")


class _RoundedNumber(_JSONFloat):
    exact: Decimal | str

    def case_latency_number(self) -> float | Decimal:
        # Canonicalization keeps exponents beyond Decimal's range as text.
        # The comparison used by the audit only needs the scores and pass bits.
        if isinstance(self.exact, str):
            return float(self)
        return super().case_latency_number()


def _audit_float(token: str) -> float:
    """Keep the exact JSON number alongside its binary64 conversion."""
    number = _RoundedNumber(token)
    try:
        number.exact = Decimal(token)
    except InvalidOperation:
        number.exact = _canonical_extreme_decimal(token)
    return number


def _canonical_extreme_decimal(token: str) -> str:
    """Normalize an exponent too large to store in Decimal's exponent field."""
    coefficient, _, exponent = token.lower().partition("e")
    whole, _, fraction = coefficient.lstrip("-").partition(".")
    digits = whole + fraction
    significant = digits.lstrip("0")
    if not significant:
        return "0"
    offset = len(whole) - (len(digits) - len(significant)) - 1
    # Treat the exponent itself as an integer of arbitrary precision.
    with localcontext() as context:
        context.prec = max(len(exponent), len(str(offset))) + 1
        context.Emax = MAX_EMAX
        adjusted = Decimal(exponent) + offset
    mantissa = (significant[0] + "." + significant[1:].rstrip("0")).rstrip(".")
    sign = "-" if coefficient.startswith("-") else ""
    return f"{sign}{mantissa}e{adjusted:f}"


def _canonical_decimal(value: int | _RoundedNumber) -> str:
    exact = value.exact if isinstance(value, _RoundedNumber) else Decimal(value)
    if isinstance(exact, str):
        return exact
    if exact.is_zero():
        return "0"
    coefficient, exponent = format(exact, "e").split("e")
    return f"{coefficient.rstrip('0').rstrip('.')}e{int(exponent)}"


def _decimal_order_key(value: int | _RoundedNumber) -> tuple[int, Decimal, Decimal]:
    """Order exact endpoints even when they round to the same binary64 value."""
    coefficient, _, exponent = _canonical_decimal(value).partition("e")
    mantissa = Decimal(coefficient)
    if not mantissa:
        return 0, Decimal(0), mantissa
    magnitude = Decimal(exponent)
    if mantissa.is_signed():
        return -1, magnitude.copy_negate(), mantissa
    return 1, magnitude, mantissa


def _canonical_json(value: object, *, path: tuple[str | None, ...] = ()) -> str:
    """Serialize sorted JSON with a common spelling for equivalent numbers."""
    key = path[-1] if path else None
    if isinstance(value, _RoundedNumber) and path[:1] in (("baseline",), ("candidate",)):
        if path[1:3] == ("results", None):
            score_path = path[3:]
            if score_path in (("score",), ("sample_scores", None), ("judge_scores", None, None)):
                floor = GRADED_MEAN_FLOOR
            elif len(score_path) == 2 and score_path[0] == "scores":
                floor = EXACT_PASS_FLOOR if key in EXACT_KINDS else GRADED_MEAN_FLOOR
            else:
                floor = None
            if floor is not None and value == floor:
                return json.dumps(_report_score(value, "score", floor=floor))
    if isinstance(value, (int, _RoundedNumber)) and not isinstance(value, bool):
        if key is not None and key.endswith("latency_ms"):
            return _canonical_decimal(value)
        if path in (
            ("baseline", "cost", "usd"),
            ("candidate", "cost", "usd"),
            ("cost", "baseline", "usd"),
            ("cost", "candidate", "usd"),
            ("cost", "delta_usd"),
            ("alpha",),
            ("pairwise", "alpha"),
        ) or (key in ("ci_low", "ci_high") and path[:-1] in ((), ("pairwise",), ("slices", None))):
            return _canonical_decimal(value)
    if isinstance(value, _RoundedNumber) and math.isfinite(value) and abs(value) >= 2**52:
        assert isinstance(value.exact, Decimal)
        if value.exact == value.exact.to_integral_value():
            return str(int(value.exact))
        coefficient, exponent = format(value.exact, "e").split("e")
        return f"{coefficient.rstrip('0').rstrip('.')}e{exponent}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, list):
        return "[" + ",".join(_canonical_json(item, path=(*path, None)) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                f"{json.dumps(key)}:" + _canonical_json(value[key], path=(*path, key))
                for key in sorted(value)
            )
            + "}"
        )
    return json.dumps(value)


def audit_runs(runs: Sequence[RunResult]) -> SuiteAuditReport:
    """Audit runs that are already loaded. One run is one config.

    The same rules as :func:`audit_comparison_files` apply. Source paths
    are empty because the caller did not pass files.
    """
    if isinstance(runs, (str, bytes)):
        raise ValueError("runs must be a sequence of run results")
    entries = [(run, "") for run in runs]
    return _audit(entries, comparison_paths=())


def format_suite_audit(report: SuiteAuditReport) -> str:
    """Text report. Ends with a newline.

    Fitted numbers use 6 decimals. The thresholds are printed in short
    form, the same values as the named constants.
    """
    lines = [
        "suite audit",
        f"n_comparisons={report.n_comparisons}",
        f"n_configs={report.n_configs}",
        f"n_cases={report.n_cases}",
        f"configs={','.join(_cell(name) for name in report.configs)}",
        f"seed={report.seed}",
        f"iterations={report.iterations}",
        f"response={AUDIT_RESPONSE}",
        f"near_zero_discrimination={_plain(NEAR_ZERO_DISCRIMINATION)}",
        f"strong_negative_point_biserial={_plain(STRONG_NEGATIVE_POINT_BISERIAL)}",
        f"min_configs={MIN_CONFIGS}",
        f"min_cases={MIN_CASES}",
        f"max_redundant_disagreements={MAX_REDUNDANT_DISAGREEMENTS}",
        f"non_discriminating={len(report.cases_with('non_discriminating'))}",
        f"misfit={len(report.cases_with('misfit'))}",
        f"redundant_pairs={report.redundant_pair_count}",
    ]
    if report.redundant_pair_count != len(report.redundant_pairs):
        lines.append(f"redundant_pairs_listed={len(report.redundant_pairs)}")
    lines.extend(
        [
            f"dead={len(report.cases_with('dead'))}",
            f"duplicates_ignored={len(report.duplicates_ignored)}",
            f"note={_cell(report.note)}",
            "",
            "comparisons:",
        ]
    )
    if report.comparison_paths:
        lines.extend(f"- {_cell(path)}" for path in report.comparison_paths)
    else:
        lines.append("- none")
    lines.extend(["", "non_discriminating:"])
    _extend_cases(
        lines,
        report.cases_with("non_discriminating"),
        lambda case: f"- case={_cell(case.case_id)} discrimination={case.discrimination:.6f}",
    )
    lines.extend(["", "misfit:"])
    _extend_cases(
        lines,
        report.cases_with("misfit"),
        lambda case: (
            f"- case={_cell(case.case_id)} point_biserial={_optional(case.point_biserial)}"
        ),
    )
    lines.extend(["", "redundant:"])
    if report.redundant_pairs:
        for pair in report.redundant_pairs:
            lines.append(
                f"- case_a={_cell(pair.case_a)} case_b={_cell(pair.case_b)} "
                f"disagreements={pair.disagreements}"
            )
    else:
        lines.append("- none")
    lines.extend(["", "dead:"])
    _extend_cases(
        lines,
        report.cases_with("dead"),
        lambda case: f"- case={_cell(case.case_id)} passed={'true' if case.n_pass else 'false'}",
    )
    lines.extend(
        [
            "",
            "| case | passes | a | b | point_biserial | n_pass | flags |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for case in report.cases:
        flags = ",".join(case.flags) if case.flags else "-"
        lines.append(
            "| "
            f"{_table(case.case_id)} | {case.passes} | {case.discrimination:.6f} | "
            f"{case.difficulty:.6f} | {_optional(case.point_biserial)} | "
            f"{case.n_pass} | {flags} |"
        )
    lines.append("")
    if _abilities_uninformative(report.config_fits):
        lines.append("abilities=uninformative")
    lines.extend(
        [
            "| rank | config | theta | total_score |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for fit in sorted(report.config_fits, key=lambda item: (item.rank, item.config)):
        lines.append(
            f"| {fit.rank} | {_table(fit.config)} | {fit.theta:.6f} | {fit.total_score:.6f} |"
        )
    lines.extend(["", "duplicates_ignored:"])
    if report.duplicates_ignored:
        for item in report.duplicates_ignored:
            lines.append(
                f"- config={_cell(item.config)} path={_cell(item.path)} "
                f"kept={_cell(item.kept_path)}"
            )
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def suite_audit_to_dict(report: SuiteAuditReport) -> dict[str, object]:
    """JSON-ready suite audit. ``point_biserial`` is null when it is undefined."""
    return {
        "n_comparisons": report.n_comparisons,
        "n_configs": report.n_configs,
        "n_cases": report.n_cases,
        "configs": list(report.configs),
        "comparison_paths": list(report.comparison_paths),
        "seed": report.seed,
        "iterations": report.iterations,
        "response": AUDIT_RESPONSE,
        "near_zero_discrimination": NEAR_ZERO_DISCRIMINATION,
        "strong_negative_point_biserial": STRONG_NEGATIVE_POINT_BISERIAL,
        "min_configs": MIN_CONFIGS,
        "min_cases": MIN_CASES,
        "max_redundant_disagreements": MAX_REDUNDANT_DISAGREEMENTS,
        "duplicates_ignored": [
            {"config": item.config, "path": item.path, "kept_path": item.kept_path}
            for item in report.duplicates_ignored
        ],
        "non_discriminating": [
            {"case_id": case.case_id, "discrimination": case.discrimination}
            for case in report.cases_with("non_discriminating")
        ],
        "misfit": [
            {"case_id": case.case_id, "point_biserial": case.point_biserial}
            for case in report.cases_with("misfit")
        ],
        "redundant_pair_count": report.redundant_pair_count,
        "redundant_pairs": [
            {
                "case_a": pair.case_a,
                "case_b": pair.case_b,
                "disagreements": pair.disagreements,
            }
            for pair in report.redundant_pairs
        ],
        "abilities_informative": not _abilities_uninformative(report.config_fits),
        "dead": [
            {"case_id": case.case_id, "passed": case.n_pass > 0}
            for case in report.cases_with("dead")
        ],
        "cases": [_case_to_dict(case) for case in report.cases],
        "abilities": [
            {
                "config": fit.config,
                "theta": fit.theta,
                "rank": fit.rank,
                "total_score": fit.total_score,
            }
            for fit in sorted(report.config_fits, key=lambda item: (item.rank, item.config))
        ],
        "note": report.note,
    }


def _case_to_dict(case: AuditedCase) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "discrimination": case.discrimination,
        "difficulty": case.difficulty,
        "point_biserial": case.point_biserial,
        "n_pass": case.n_pass,
        "passes": case.passes,
        "flags": list(case.flags),
    }


def _abilities_uninformative(fits: Sequence[ConfigFit]) -> bool:
    """True when every model shares rank 1, so the table is not an ordering."""
    return len(fits) > 1 and all(fit.rank == 1 for fit in fits)


def _redundant_pairs(
    case_ids: Sequence[str],
    pass_columns: Sequence[Sequence[int]],
) -> tuple[list[RedundantPair], int, set[str]]:
    """Count redundant pairs from pass-bit signatures and list at most the cap.

    Cases that share a signature disagree nowhere. Signatures one bit apart
    disagree once, which is the ``MAX_REDUNDANT_DISAGREEMENTS`` limit. The
    returned list is the same case-index order as a full pair scan, stopped
    at :data:`MAX_LISTED_REDUNDANT_PAIRS`. The count is the true number.
    """
    n_cases = len(case_ids)
    signatures = [tuple(column[index] for column in pass_columns) for index in range(n_cases)]
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, signature in enumerate(signatures):
        groups.setdefault(signature, []).append(index)
    limit = MAX_REDUNDANT_DISAGREEMENTS
    n_bits = len(pass_columns)
    neighbor_of: dict[tuple[int, ...], list[tuple[tuple[int, ...], int]]] = {
        signature: [] for signature in groups
    }
    between = 0
    if isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1 and n_bits:
        for signature in groups:
            for distance in range(1, limit + 1):
                for bits in combinations(range(n_bits), distance):
                    flipped = list(signature)
                    for bit in bits:
                        flipped[bit] = 1 - flipped[bit]
                    other = tuple(flipped)
                    if other not in groups:
                        continue
                    neighbor_of[signature].append((other, distance))
                    if signature < other:
                        between += len(groups[signature]) * len(groups[other])
    within = 0
    redundant_indexes: set[int] = set()
    for signature, members in groups.items():
        size = len(members)
        if size >= 2:
            within += size * (size - 1) // 2
            redundant_indexes.update(members)
        if neighbor_of[signature]:
            redundant_indexes.update(members)
    count = within + between
    cap = MAX_LISTED_REDUNDANT_PAIRS
    listed: list[RedundantPair] = []
    if count > 0 and isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
        for left in range(n_cases):
            if len(listed) >= cap:
                break
            signature = signatures[left]
            streams: list[tuple[list[int], int]] = [(groups[signature], 0)]
            streams.extend((groups[other], distance) for other, distance in neighbor_of[signature])
            heap: list[tuple[int, int, int]] = []
            for stream_id, (indexes, _distance) in enumerate(streams):
                position = bisect_right(indexes, left)
                if position < len(indexes):
                    heapq.heappush(heap, (indexes[position], stream_id, position))
            while heap and len(listed) < cap:
                right, stream_id, position = heapq.heappop(heap)
                indexes, distance = streams[stream_id]
                listed.append(RedundantPair(case_ids[left], case_ids[right], distance))
                next_position = position + 1
                if next_position < len(indexes):
                    heapq.heappush(heap, (indexes[next_position], stream_id, next_position))
    redundant_ids = {case_ids[index] for index in redundant_indexes}
    return listed, count, redundant_ids


def _audit(
    entries: Sequence[tuple[RunResult, str]],
    *,
    comparison_paths: tuple[str, ...],
) -> SuiteAuditReport:
    if not entries:
        raise ValueError(
            "suite audit needs at least "
            f"{MIN_CONFIGS} configs and {MIN_CASES} cases for a stable 2PL fit; "
            "got 0 configs and 0 cases"
        )
    kept, ignored = _dedupe_configs(entries)
    _reject_unpairable(kept)
    n_configs = len(kept)
    n_cases = len(kept[0].results) if kept else 0
    if n_configs < MIN_CONFIGS or n_cases < MIN_CASES:
        raise ValueError(_size_message(n_configs, n_cases, len(ignored)))
    aligned = _align_runs(kept)
    totals = [_config_total(run) for run in aligned]
    outcome = fit_runs(aligned, response=AUDIT_RESPONSE, seed=AUDIT_SEED)
    fitted_names = {item.model for item in outcome.abilities}
    if fitted_names != {run.config_name for run in aligned}:
        raise ValueError("IRT fit renamed a config. Suite audit refuses that matrix.")
    by_case = {item.case_id: item for item in outcome.cases}
    by_model = {item.model: item for item in outcome.abilities}
    pass_columns = [tuple(1 if result.passed else 0 for result in run.results) for run in aligned]
    cases: list[AuditedCase] = []
    case_ids = [result.case_id for result in aligned[0].results]
    pairs, pair_count, redundant_ids = _redundant_pairs(case_ids, pass_columns)
    for index, case_id in enumerate(case_ids):
        item = by_case[case_id]
        if not math.isfinite(item.a) or not math.isfinite(item.b):
            raise ValueError(f"case {case_id!r} has a non-finite IRT parameter")
        passes = "".join(str(column[index]) for column in pass_columns)
        column = [float(bits[index]) for bits in pass_columns]
        correlation = _pearson(column, totals)
        if correlation is not None and not math.isfinite(correlation):
            raise ValueError(f"case {case_id!r} has a non-finite point-biserial")
        n_pass = sum(bits[index] for bits in pass_columns)
        flags: list[FlagName] = []
        if item.a <= NEAR_ZERO_DISCRIMINATION:
            flags.append("non_discriminating")
        if correlation is not None and correlation <= STRONG_NEGATIVE_POINT_BISERIAL:
            flags.append("misfit")
        if case_id in redundant_ids:
            flags.append("redundant")
        if n_pass == 0 or n_pass == n_configs:
            flags.append("dead")
        cases.append(
            AuditedCase(
                case_id=case_id,
                discrimination=item.a,
                difficulty=item.b,
                point_biserial=correlation,
                n_pass=n_pass,
                passes=passes,
                flags=tuple(flags),
            )
        )
    config_fits: list[ConfigFit] = []
    for run, total in zip(aligned, totals, strict=True):
        ability = by_model[run.config_name]
        if not math.isfinite(ability.theta):
            raise ValueError(f"config {run.config_name!r} has a non-finite ability")
        config_fits.append(
            ConfigFit(
                config=run.config_name,
                total_score=total,
                theta=ability.theta,
                rank=ability.rank,
            )
        )
    return SuiteAuditReport(
        comparison_paths=comparison_paths,
        configs=tuple(run.config_name for run in aligned),
        cases=tuple(cases),
        redundant_pairs=tuple(pairs),
        config_fits=tuple(config_fits),
        duplicates_ignored=tuple(ignored),
        seed=outcome.seed,
        iterations=outcome.iterations,
        redundant_pair_count=pair_count,
    )


def _dedupe_configs(
    entries: Sequence[tuple[RunResult, str]],
) -> tuple[list[RunResult], list[IgnoredConfig]]:
    kept: dict[str, tuple[RunResult, str]] = {}
    order: list[RunResult] = []
    ignored: list[IgnoredConfig] = []
    for index, (run, path) in enumerate(entries):
        if not isinstance(run, RunResult):
            raise ValueError("runs must be RunResult values")
        signature = _signature(run)
        label = path if path else f"run {index}"
        previous = kept.get(run.config_name)
        if previous is None:
            kept[run.config_name] = (run, label)
            order.append(run)
            continue
        previous_run, previous_label = previous
        if _signature(previous_run) != signature:
            raise ValueError(
                f"config {run.config_name!r} in {label} does not match {previous_label}: "
                "the same config name has different case scores or pass bits"
            )
        ignored.append(IgnoredConfig(config=run.config_name, path=label, kept_path=previous_label))
    return order, ignored


def _signature(run: RunResult) -> tuple[tuple[str, float, bool], ...]:
    indexed = _index_cases(run)
    return tuple(
        (case_id, indexed[case_id].score, indexed[case_id].passed) for case_id in sorted(indexed)
    )


def _index_cases(run: RunResult) -> dict[str, CaseResult]:
    if not isinstance(run.config_name, str):
        raise ValueError("config_name must be a string")
    found: dict[str, CaseResult] = {}
    for result in run.results:
        if not isinstance(result.case_id, str):
            raise ValueError(f"config {run.config_name!r} has a case id that is not a string")
        if result.case_id in found:
            raise ValueError(f"config {run.config_name!r} repeats case id {result.case_id!r}")
        if not isinstance(result.passed, bool):
            raise ValueError(
                f"config {run.config_name!r} case {result.case_id!r} passed must be a boolean"
            )
        score = result.score
        message = (
            f"config {run.config_name!r} case {result.case_id!r} score must be a finite number"
        )
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(message)
        try:
            number = float(score)
        except OverflowError as exc:
            raise ValueError(message) from exc
        if not math.isfinite(number):
            raise ValueError(message)
        found[result.case_id] = result
    return found


def _reject_unpairable(runs: Sequence[RunResult]) -> None:
    if not runs:
        return
    anchor = runs[0]
    expected = {result.case_id for result in anchor.results}
    for run in runs[1:]:
        found = {result.case_id for result in run.results}
        if found == expected:
            continue
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise ValueError(
            f"config {run.config_name!r} case ids do not match {anchor.config_name!r}. "
            f"Missing: {missing}. Extra: {extra}. "
            "Suite audit does not impute missing cases."
        )


def _align_runs(runs: Sequence[RunResult]) -> list[RunResult]:
    case_ids = [result.case_id for result in runs[0].results]
    aligned: list[RunResult] = []
    for run in runs:
        by_id = _index_cases(run)
        aligned.append(
            RunResult(
                suite_name=run.suite_name,
                config_name=run.config_name,
                results=[by_id[case_id] for case_id in case_ids],
                cost=run.cost,
            )
        )
    return aligned


def _size_message(n_configs: int, n_cases: int, n_ignored: int) -> str:
    message = (
        "suite audit needs at least "
        f"{MIN_CONFIGS} configs and {MIN_CASES} cases for a stable 2PL fit; "
        f"got {n_configs} configs and {n_cases} cases"
    )
    if n_ignored == 1:
        return message + ". 1 duplicate config matched an earlier copy and was not counted"
    if n_ignored > 1:
        return (
            message
            + f". {n_ignored} duplicate configs matched an earlier copy and were not counted"
        )
    return message


def _config_total(run: RunResult) -> float:
    """Sum of case scores using ``math.fsum`` with an exact fallback.

    A partial sum can overflow even when the final sum fits. A total
    outside the finite float range raises ``ValueError``.
    """
    scores = [result.score for result in run.results]
    try:
        total = math.fsum(scores)
    except OverflowError:
        total = _wide_sum(scores)
    if not math.isfinite(total):
        raise ValueError(f"config {run.config_name!r} total score is not a finite number")
    return total


def _wide_sum(values: Sequence[float]) -> float:
    """Accumulate exact binary fractions and round only the final total."""
    # Large terms can cancel completely. Exact accumulation keeps even a
    # residual that would underflow if scaled by the largest term.
    total = sum(Fraction(float(value)) for value in values)
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Pearson correlation. ``None`` when either side has no variance.

    The value is the centered sum of products divided by the square root of
    the two sums of squares. Squares near ``1e200`` overflow, a product of
    two finite sums of squares can overflow, and squares near ``1e-200``
    underflow to 0. Any of those collapses a correlation of -1 to 0 or to
    "undefined", so a misfit is missed. The retry centers and scales each
    side before squaring. Scaling does not change the correlation. A retry
    that still has no variance is undefined, not a misfit.
    """
    if len(left) != len(right) or len(left) < 2:
        return None
    try:
        sum_left, sum_right, product = _pearson_parts(left, right)
    except OverflowError:
        return _pearson_scaled(left, right)
    if not (math.isfinite(sum_left) and math.isfinite(sum_right) and math.isfinite(product)):
        return _pearson_scaled(left, right)
    if sum_left == 0.0 or sum_right == 0.0:
        return _pearson_scaled(left, right)
    denominator = math.sqrt(sum_left * sum_right)
    if not math.isfinite(denominator) or denominator == 0.0:
        return _pearson_scaled(left, right)
    value = product / denominator
    if not math.isfinite(value):
        return _pearson_scaled(left, right)
    return value


def _pearson_parts(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    mean_left = math.fsum(left) / len(left)
    mean_right = math.fsum(right) / len(right)
    delta_left = [value - mean_left for value in left]
    delta_right = [value - mean_right for value in right]
    sum_left = math.fsum(value * value for value in delta_left)
    sum_right = math.fsum(value * value for value in delta_right)
    product = math.fsum(a * b for a, b in zip(delta_left, delta_right, strict=True))
    return sum_left, sum_right, product


def _pearson_scaled(left: Sequence[float], right: Sequence[float]) -> float | None:
    left_unit = _unit_deviations(left)
    right_unit = _unit_deviations(right)
    if left_unit is None or right_unit is None:
        return None
    sum_left = math.fsum(value * value for value in left_unit)
    sum_right = math.fsum(value * value for value in right_unit)
    if sum_left == 0.0 or sum_right == 0.0:
        return None
    product = math.fsum(a * b for a, b in zip(left_unit, right_unit, strict=True))
    return product / math.sqrt(sum_left * sum_right)


def _unit_deviations(values: Sequence[float]) -> list[float] | None:
    """Centered values scaled so the largest absolute deviation is 1."""
    deviations = _centered(values)
    if deviations is None:
        return None
    peak = max(abs(value) for value in deviations)
    if peak == 0.0 or not math.isfinite(peak):
        return None
    return [value / peak for value in deviations]


def _centered(values: Sequence[float]) -> list[float] | None:
    """Deviations from the mean. ``None`` when every value is equal.

    Shift by the first value so a tiny gap between large values stays
    exact. If that shift is not finite, scale by the largest magnitude
    first. The two steps are an affine transform with positive scale.
    """
    ref = float(values[0])
    shifted = [float(value) - ref for value in values]
    if all(math.isfinite(item) for item in shifted):
        center = _mean(shifted)
        if math.isfinite(center):
            deviations = [item - center for item in shifted]
            if all(math.isfinite(item) for item in deviations):
                if all(item == 0.0 for item in deviations):
                    return None
                return deviations
    try:
        peak = max(abs(float(value)) for value in values)
    except OverflowError:
        return None
    if peak == 0.0 or not math.isfinite(peak):
        return None
    scaled = [float(value) / peak for value in values]
    center = math.fsum(scaled) / len(scaled)
    deviations = [item - center for item in scaled]
    if not all(math.isfinite(item) for item in deviations):
        return None
    if all(item == 0.0 for item in deviations):
        return None
    return deviations


def _mean(values: Sequence[float]) -> float:
    """``math.fsum(values) / len(values)``, dividing first if ``fsum`` overflows."""
    count = len(values)
    try:
        return math.fsum(values) / count
    except OverflowError:
        first = values[0]
        if all(value == first for value in values):
            return float(first)
        try:
            return math.fsum(value / count for value in values)
        except OverflowError:
            return math.inf


def _read_json_value(path: str | Path) -> object | None:
    try:
        text = strip_utf8_bom_text(Path(path).read_text(encoding="utf-8-sig"))
        value: object = json.loads(text)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value


def _is_run_side(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if not isinstance(value.get("config_name"), str):
        return False
    results = value.get("results")
    if not isinstance(results, list):
        return False
    if results and not isinstance(results[0], dict):
        return False
    return True


def _extend_cases(
    lines: list[str],
    cases: Sequence[AuditedCase],
    render: Callable[[AuditedCase], str],
) -> None:
    if not cases:
        lines.append("- none")
        return
    for case in cases:
        lines.append(render(case))


def _optional(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.6f}"


def _plain(value: float) -> str:
    return format(value, "g")


def _cell(value: str) -> str:
    """One output field. Newlines and unpaired surrogates cannot break the line."""
    return " ".join(strip_unpaired_surrogates(value).split())


def _table(value: str) -> str:
    return _cell(value).replace("|", "/")
