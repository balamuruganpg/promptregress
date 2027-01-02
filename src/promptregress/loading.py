"""Load eval suites from JSON, YAML, JSONL, and CSV."""

import csv
import io
import json
import math
import re
import sys
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from promptregress._numeric import (
    MAX_DECIMAL_PLACES,
    decimal_from_json_number,
    terminating_decimal,
    too_many_places,
)
from promptregress.models import AssertionSpec, Case, ScoringConfig, Suite


class SuiteError(ValueError):
    """A suite file is missing, empty, or malformed."""


def has_line_break(text: str) -> bool:
    """Return whether ``text`` holds a line boundary (``str.splitlines``).

    Suite names, case ids and config names are printed on one line in the
    ``run`` / ``compare`` text summaries, so a name that breaks a line would
    split the record a log parser reads.
    """
    return text.splitlines() != [text]


def suite_schema_path() -> Path:
    """JSON Schema (draft 2020-12) for the JSON/YAML suite document.

    The file is package data (``data/*.json``). ``promptregress schema``
    prints it. ``promptregress validate`` does not apply the schema; it
    loads each suite with :func:`load_suite`.
    """
    return Path(__file__).resolve().parent / "data" / "suite_schema.json"


def load_suite(path: str | Path) -> Suite:
    """Load a suite from ``.json``, ``.yaml``/``.yml``, ``.jsonl``, or ``.csv``.

    JSON and YAML documents are objects with ``name``, optional ``description``,
    optional ``scoring.weights``, and ``cases``. JSONL is one case object per
    line; the suite name is the file stem. CSV requires columns ``id``,
    ``input``, and ``reference`` and attaches an ``exact_match`` assertion
    against the reference.

    Raises ``SuiteError`` on a missing file, an unsupported suffix, malformed
    content (including invalid UTF-8, documents nested past the parser stack,
    integers the JSON parser refuses, and a repeated key in a JSON or YAML
    object), a duplicate case id, a repeated CSV column, or an empty suite.
    A CSV column that matches another after stripping surrounding whitespace
    is a repeat; a different case is a different column. YAML merge aliases
    that disagree on a key are rejected too. A single merge plus an explicit
    key still uses the explicit value.

    Each case records ``source_line`` when the file locates it: the JSONL
    line, the CSV record's last physical line, or (for JSON and YAML) the
    compose-mark line of that case's ``id`` key so nested ``id`` fields and
    block-scalar text cannot steal another case's line. A case whose id
    field is not found keeps ``source_line`` unset.
    """
    suite_path = Path(path)
    if not suite_path.is_file():
        raise SuiteError(f"Suite file not found: {suite_path}")
    suffix = suite_path.suffix.lower()
    if suffix == ".json":
        return _load_json(suite_path)
    if suffix in {".yaml", ".yml"}:
        return _load_yaml(suite_path)
    if suffix == ".jsonl":
        return _load_jsonl(suite_path)
    if suffix == ".csv":
        return _load_csv(suite_path)
    raise SuiteError(
        f"Unsupported suite format '{suffix}'. Use .json, .yaml, .yml, .jsonl, or .csv."
    )


def suite_from_mapping(data: Any, default_name: str) -> Suite:
    """Build a suite from a decoded JSON/YAML object."""
    if not isinstance(data, dict):
        raise SuiteError("Suite must be an object with a cases list")
    name = data.get("name", default_name)
    if not isinstance(name, str) or not name.strip():
        raise SuiteError("Suite name must be a non-empty string")
    if has_line_break(name):
        raise SuiteError(f"Suite name {name!r} must be a single line")
    description_raw = data.get("description", "")
    if description_raw is None:
        description = ""
    elif isinstance(description_raw, str):
        description = description_raw
    else:
        raise SuiteError("Suite description must be a string")
    cases_raw = data.get("cases")
    if not isinstance(cases_raw, list):
        raise SuiteError("Suite is missing a cases list")
    cases = [_parse_case(item, index) for index, item in enumerate(cases_raw, start=1)]
    scoring = _parse_scoring(data.get("scoring"), cases)
    return _finish(name, description, cases, scoring)


_CHUNK_BOM = re.compile(r"(?<=[\r\n])\ufeff+")


def strip_utf8_bom_text(
    text: str, *, backslash_escapes: bool = True, yaml_comments: bool = False
) -> str:
    """Remove residual BOMs at the start of CR, LF, or CRLF lines.

    JSON strings cannot span physical lines. CSV (``backslash_escapes=False``)
    and YAML (``yaml_comments=True``) preserve BOMs inside quoted fields.
    """
    text = text.lstrip("\ufeff")
    if "\ufeff" not in text:
        return text
    if yaml_comments:
        return _strip_yaml_chunk_boms(text)
    if not backslash_escapes:
        return _strip_csv_chunk_boms(text)
    return _CHUNK_BOM.sub("", text)


def _strip_csv_chunk_boms(text: str) -> str:
    parts: list[str] = []
    quoted = False
    for line in io.StringIO(text, newline=""):
        field_start = not quoted
        if field_start:
            line = line.lstrip("\ufeff")
        index = 0
        while index < len(line):
            char = line[index]
            if quoted and char == '"':
                if line.startswith('""', index):
                    index += 2
                    continue
                quoted = False
            elif not quoted:
                quoted = field_start and char == '"'
                field_start = char == ","
            index += 1
        parts.append(line)
    return "".join(parts)


def _strip_yaml_chunk_boms(text: str) -> str:
    removed: dict[int, str] = {}
    offset = 0

    def remove(match: re.Match[str]) -> str:
        nonlocal offset
        removed[match.start() - offset] = match[0]
        offset += len(match[0])
        return ""

    cleaned = _CHUNK_BOM.sub(remove, text)
    if not removed:
        return text

    # Scan with chunk BOMs removed so keys, indentation, and separators tokenize
    # normally. Only single- and double-quoted scalar tokens keep their BOMs.
    scan_text = cleaned
    while True:
        quoted_spans: list[tuple[int, int]] = []
        try:
            for token in yaml.scan(scan_text, Loader=yaml.SafeLoader):
                if isinstance(token, yaml.ScalarToken) and token.style in {"'", '"'}:
                    quoted_spans.append((token.start_mark.index, token.end_mark.index))
            break
        except yaml.scanner.ScannerError as exc:
            if exc.problem != "found unexpected document separator" or exc.problem_mark is None:
                break  # The loader will report the syntax error.
            position = exc.problem_mark.index
            if position not in removed:
                break
            # A BOM can shield --- or ... inside a quoted scalar. Mask the
            # separator for scanning only and keep offsets into cleaned intact.
            scan_text = scan_text[:position] + "_" + scan_text[position + 1 :]
        except yaml.YAMLError:
            break

    starts = [start for start, _ in quoted_spans]
    parts: list[str] = []
    last = 0
    for position, bom in removed.items():
        span = bisect_left(starts, position) - 1
        if span >= 0 and position < quoted_spans[span][1]:
            parts.extend((cleaned[last:position], bom))
            last = position
    return "".join(parts) + cleaned[last:]


def _read_text(
    path: Path,
    *,
    backslash_escapes: bool = True,
    newline: str | None = None,
    yaml_comments: bool = False,
) -> str:
    """Read a suite file as UTF-8, or raise ``SuiteError``.

    ``utf-8-sig`` strips a leading BOM so JSON/JSONL suites saved from
    Windows editors load the same way YAML already did under plain
    ``utf-8`` (PyYAML tolerates ``U+FEFF``; ``json.loads`` does not).
    A residual leading ``U+FEFF`` (double BOM from a utf-8-sig re-save)
    and mid-file line-leading BOMs (concatenated Windows chunks) are
    stripped too so ``json.loads`` / CSV headers / YAML keys stay clean.

    CSV callers select its quote dialect with ``backslash_escapes=False``
    and use ``newline=""`` to preserve CR and CRLF inside quoted fields.
    """
    try:
        with path.open(encoding="utf-8-sig", newline=newline) as handle:
            text = handle.read()
        return strip_utf8_bom_text(
            text,
            backslash_escapes=backslash_escapes,
            yaml_comments=yaml_comments,
        )
    except UnicodeError as exc:
        raise SuiteError(f"Suite file {path} is not valid UTF-8: {exc}") from exc


_MERGE_TAG = "tag:yaml.org,2002:merge"


class _StrictLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys and ambiguous merges."""

    mapping_nodes: dict[int, yaml.MappingNode] | None = None


class YAMLIntegerError(yaml.constructor.ConstructorError):
    """A YAML integer could not be decoded at its scalar's source location."""

    def __init__(self, node: yaml.Node, reason: str) -> None:
        super().__init__(problem=reason, problem_mark=node.start_mark)
        self.node = node


def _construct_yaml_int(loader: yaml.SafeLoader, node: yaml.Node) -> int:
    try:
        value: int = loader.construct_yaml_int(node)
    except ValueError as exc:
        raise YAMLIntegerError(node, str(exc)) from exc
    return value


def _construct_strict_map(loader: _StrictLoader, node: yaml.Node) -> Iterator[Any]:
    """Build a mapping, yielding the dict before its children exist.

    The empty dict is published first so a cyclic anchor (``&m`` / ``*m``)
    resolves to that object instead of recursing. Duplicate keys are
    rejected on the explicit pairs, before ``<<`` is flattened, so a body
    key that overrides one merge is not itself a duplicate. A merge
    sequence, or several ``<<`` keys, is rejected when the aliases disagree
    on a key: PyYAML would otherwise keep the first alias for ``<<: [*a, *b]``
    and the last alias for a repeated ``<<`` key.
    """
    data: dict[Any, Any] = {}
    if loader.mapping_nodes is not None and isinstance(node, yaml.MappingNode):
        loader.mapping_nodes[id(data)] = node
    yield data
    _reject_duplicate_and_ambiguous_merge(loader, node)
    # deep=False matches SafeConstructor: an alias back to this node returns
    # the dict yielded above instead of raising a recursive-node error.
    constructed = loader.construct_mapping(node)
    data.update(constructed)


def _reject_duplicate_and_ambiguous_merge(loader: yaml.SafeLoader, node: yaml.Node) -> None:
    if not isinstance(node, yaml.MappingNode):
        return
    seen: set[Any] = set()
    merge_nodes: list[yaml.Node] = []
    for key_node, value_node in node.value:
        if key_node.tag == _MERGE_TAG:
            merge_nodes.append(value_node)
            continue
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError:
            return
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    _reject_ambiguous_merges(loader, node, merge_nodes)


def _reject_ambiguous_merges(
    loader: yaml.SafeLoader,
    node: yaml.MappingNode,
    merge_nodes: list[yaml.Node],
) -> None:
    sequence = any(isinstance(item, yaml.SequenceNode) for item in merge_nodes)
    if len(merge_nodes) <= 1 and not sequence:
        return
    sources = _merge_source_dicts(loader, merge_nodes)
    if sources is None or len(sources) < 2:
        return
    merged: dict[Any, Any] = {}
    for source in sources:
        for key, value in source.items():
            try:
                conflict = key in merged and merged[key] != value
            except RecursionError:
                raise
            except TypeError:
                return
            if conflict:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"ambiguous YAML merge: aliases disagree on key {key!r}",
                    node.start_mark,
                )
            if key not in merged:
                merged[key] = value


def _constructed_merge(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    """The mapping a merge alias names, or ``None`` when it is cyclic.

    A cyclic alias is left to ``construct_mapping``, which already accepts
    the same anchor ``safe_load`` accepts. Returning ``None`` skips the
    disagreement check for that merge instead of raising a second error.
    """
    try:
        return loader.construct_object(node, deep=True)
    except yaml.constructor.ConstructorError as exc:
        if "recursive" in str(exc):
            return None
        raise


def _merge_source_dicts(
    loader: yaml.SafeLoader,
    merge_nodes: list[yaml.Node],
) -> list[dict[Any, Any]] | None:
    """Resolved mappings named by ``<<``, or ``None`` to let PyYAML report a bad merge."""
    sources: list[dict[Any, Any]] = []
    for merge_node in merge_nodes:
        if isinstance(merge_node, yaml.MappingNode):
            constructed = _constructed_merge(loader, merge_node)
            if not isinstance(constructed, dict):
                return None
            sources.append(constructed)
            continue
        if not isinstance(merge_node, yaml.SequenceNode):
            return None
        for sub in merge_node.value:
            if not isinstance(sub, yaml.MappingNode):
                return None
            constructed = _constructed_merge(loader, sub)
            if not isinstance(constructed, dict):
                return None
            sources.append(constructed)
    return sources


_StrictLoader.add_constructor("tag:yaml.org,2002:map", _construct_strict_map)
_StrictLoader.add_constructor("tag:yaml.org,2002:int", _construct_yaml_int)


class DuplicateJSONKeyError(ValueError):
    """A JSON object contains the same member more than once."""


def _strict_object_pairs(pairs: list[tuple[Any, Any]]) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key, value in pairs:
        if key in mapping:
            raise DuplicateJSONKeyError(f"duplicate key {key!r}")
        mapping[key] = value
    return mapping


def loads_strict_json(text: str, *, parse_float: Callable[[str], object] = float) -> Any:
    """Parse JSON, rejecting a repeated object key instead of keeping the last."""
    return json.loads(text, object_pairs_hook=_strict_object_pairs, parse_float=parse_float)


def _loads_suite_json(text: str, *, jsonl: bool = False) -> Any:
    """Retain source numbers for weights, tolerances and JSON Schema."""
    sources: dict[int, tuple[float, str]] = {}

    def parse_float(token: str) -> float:
        value = float(token)
        # Keep the float alive even if a parsed field is discarded.
        sources[id(value)] = (value, token)
        return value

    data = loads_strict_json(text, parse_float=parse_float)
    _restore_suite_numbers(data, sources, jsonl=jsonl)
    return data


def _restore_suite_numbers(
    data: Any, sources: dict[int, tuple[float, str]], *, jsonl: bool = False
) -> None:
    if not jsonl and isinstance(data, dict):
        scoring = data.get("scoring")
        if isinstance(scoring, dict) and isinstance(scoring.get("weights"), dict):
            weights = scoring["weights"]
            for kind in weights:
                weights[kind] = _restore_number(weights[kind], sources)
    cases = [data] if jsonl else data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list):
        return
    for case in cases:
        assertions = case.get("assertions") if isinstance(case, dict) else None
        if not isinstance(assertions, list):
            continue
        for assertion in assertions:
            if not isinstance(assertion, dict):
                continue
            if "weight" in assertion:
                assertion["weight"] = _restore_number(assertion["weight"], sources)
            if assertion.get("kind") == "json_schema":
                _restore_schema_floats(assertion.get("value"), sources)
            elif assertion.get("kind") == "numeric_tolerance":
                if "value" in assertion:
                    assertion["value"] = _restore_number(assertion["value"], sources)
                params = assertion.get("params")
                if isinstance(params, dict) and "tol" in params:
                    params["tol"] = _restore_number(params["tol"], sources)


def _restore_number(value: Any, sources: dict[int, tuple[float, str]]) -> Any:
    if isinstance(value, float) and id(value) in sources:
        try:
            exact = decimal_from_json_number(sources[id(value)][1])
        except InvalidOperation as exc:
            raise ValueError("number is outside Decimal's exponent range") from exc
        if exact != Decimal(str(value)):
            return exact
    return value


def _restore_schema_floats(schema: Any, sources: dict[int, tuple[float, str]]) -> None:
    """Restore nested schema numbers, including enum objects and arrays."""
    # json.loads accepts schemas deeper than a recursive Python walk.
    pending = [schema]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if not isinstance(node, (dict, list)):
            continue
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, value in items:
            if isinstance(value, (dict, list)):
                pending.append(value)
            else:
                node[key] = _restore_number(value, sources)


class _SuiteYAMLLoader(_StrictLoader):
    """Keep decimal scalar spellings for exact arithmetic fields."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.float_sources: dict[int, tuple[float, str]] = {}

    def construct_suite_float(self, node: yaml.ScalarNode) -> float:
        value: float = self.construct_yaml_float(node)
        token = node.value.replace("_", "")
        if ":" in token:
            # Expand the base-60 spelling exactly, including the fractional
            # seconds. Decimal arithmetic with the default context can lose digits.
            exact = Fraction()
            for part in token.lstrip("+-").split(":"):
                exact = exact * 60 + Fraction(part)
            token = str(terminating_decimal(-exact if token.startswith("-") else exact))
        # Special infinity/NaN tokens have no finite decimal spelling.
        if token.lower().lstrip("+-") not in {".inf", ".nan"}:
            self.float_sources[id(value)] = (value, token)
        return value


_SuiteYAMLLoader.add_constructor("tag:yaml.org,2002:float", _SuiteYAMLLoader.construct_suite_float)


def _loads_suite_yaml(text: str) -> Any:
    loader = _SuiteYAMLLoader(text)
    try:
        data = loader.get_single_data()
        _restore_suite_numbers(data, loader.float_sources)
        return data
    finally:
        loader.dispose()


def _represent_decimal(dumper: yaml.SafeDumper, data: Decimal) -> yaml.Node:
    return dumper.represent_scalar("tag:yaml.org,2002:float", str(data))


_EXACT_LATENCY_EXPONENT = "e+0"
_DECIMAL_MARKER = re.compile(r'"[0-9a-f]{32}"')


class _JSONFloat(float):
    """A JSON float that retains its source digits for exact numeric fields."""

    source: str

    def __new__(cls, text: str) -> "_JSONFloat":
        number = super().__new__(cls, text)
        number.source = text
        return number

    def case_latency_number(self) -> float | Decimal:
        """Keep source digits exact when recomputing aggregates from case rows."""
        return decimal_from_json_number(self.source)

    def latency_number(self) -> float | Decimal:
        """Restore exact latency spellings that would change in binary64."""
        exact = decimal_from_json_number(self.source)
        if not self.has_exact_latency() and exact == Decimal.from_float(self):
            return float(self)
        return exact

    def has_exact_latency(self) -> bool:
        return self.source.endswith(_EXACT_LATENCY_EXPONENT)


class _ExactLatency(Decimal):
    """A latency whose full decimal precision must survive a reload."""


def _json_latency_number(value: int | float | Decimal) -> int | float | Decimal:
    """Use the decimal encoder when a latency integer exceeds the JSON digit limit."""
    limit = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0
    if limit and isinstance(value, int) and value.bit_length() > 3 * limit:
        exact = Decimal(value)
        if exact.adjusted() >= limit:
            return exact
    return value


def _json_exact_latency(
    value: int | float | Decimal, *, exact_float: bool = False
) -> int | float | Decimal:
    if exact_float and isinstance(value, float) and math.isfinite(value):
        exact = Decimal.from_float(value)
        if exact != Decimal(str(value)):
            return _ExactLatency(exact)
    number = _json_latency_number(value)
    return _ExactLatency(number) if isinstance(number, Decimal) else number


def _json_score_difference(value: float) -> float | str:
    """Represent a signed overflow in a derived score as a JSON string."""
    if math.isinf(value):
        return "-Infinity" if value < 0 else "Infinity"
    return value


def _read_score_overflow(value: object) -> object:
    if isinstance(value, str) and value in ("Infinity", "-Infinity"):
        return float(value)
    return value


def _dumps_with_decimals(
    payload: dict[str, Any],
    *,
    indent: int | None = None,
    ensure_ascii: bool = True,
    allow_nan: bool = True,
) -> str:
    """Emit Decimals as JSON numbers with their original precision."""
    amounts: dict[str, str] = {}
    limit = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0

    def encode_amount(value: object) -> str:
        if not isinstance(value, Decimal) or not value.is_finite():
            raise TypeError(f"Object of type {type(value).__name__} is not a finite JSON number")
        # Random markers keep the replacement independent of report content.
        marker = uuid4().hex
        number = (
            format(value, "f") + _EXACT_LATENCY_EXPONENT
            if isinstance(value, _ExactLatency)
            else str(value)
        )
        digits = number.lstrip("-")
        # An exponent preserves the number while routing around parse_int's digit cap.
        if limit and len(digits) > limit and digits.isdigit():
            number += "e0"
        amounts[json.dumps(marker)] = number
        return marker

    text = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        allow_nan=allow_nan,
        default=encode_amount,
    )
    if not amounts:
        return text
    # A report can have a marker for each case, so scan the JSON once.
    return _DECIMAL_MARKER.sub(lambda match: amounts.get(match[0], match[0]), text)


def loads_strict_yaml(
    text: str, *, mapping_nodes: dict[int, yaml.MappingNode] | None = None
) -> Any:
    """Parse one YAML document, rejecting duplicate keys and ambiguous merges.

    Non-conflicting merges and a single ``<<`` overridden by a later key
    match ``yaml.safe_load``. An empty document is ``None``. Callers can
    collect source nodes keyed by each constructed mapping's identity.
    """
    loader = _StrictLoader(text)
    loader.mapping_nodes = mapping_nodes
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _load_json(path: Path) -> Suite:
    text = _read_text(path)
    try:
        data = _loads_suite_json(text)
    except RecursionError as exc:
        raise SuiteError(f"Malformed JSON in {path}: document is too deeply nested") from exc
    except ValueError as exc:
        # JSONDecodeError, a duplicate key, and ValueError when an integer
        # exceeds the interpreter's string-digit limit.
        raise SuiteError(f"Malformed JSON in {path}: {exc}") from exc
    suite = suite_from_mapping(data, default_name=path.stem)
    # Same compose-mark attachment as YAML: a regex scan of the raw text
    # false-matches ``"id": …`` inside metadata, schemas, and other nested
    # objects, so annotation lines would point at the wrong case.
    return _attach_compose_source_lines(suite, text)


def _load_yaml(path: Path) -> Suite:
    text = _read_text(path, yaml_comments=True)
    try:
        data = _loads_suite_yaml(text)
    except RecursionError as exc:
        raise SuiteError(f"Malformed YAML in {path}: document is too deeply nested") from exc
    except yaml.YAMLError as exc:
        raise SuiteError(f"Malformed YAML in {path}: {exc}") from exc
    except ValueError as exc:
        raise SuiteError(f"Malformed YAML in {path}: {exc}") from exc
    suite = suite_from_mapping(data, default_name=path.stem)
    # Regex scanning of the raw text false-matches ``id: …`` inside block
    # scalars (case input). Compose-node marks point at the real id fields.
    return _attach_compose_source_lines(suite, text)


def _load_jsonl(path: Path) -> Suite:
    text = _read_text(path)
    cases: list[Case] = []
    for line_number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            raw = _loads_suite_json(line, jsonl=True)
        except RecursionError as exc:
            raise SuiteError(
                f"Malformed JSONL in {path} at line {line_number}: document is too deeply nested"
            ) from exc
        except ValueError as exc:
            raise SuiteError(f"Malformed JSONL in {path} at line {line_number}: {exc}") from exc
        cases.append(_parse_case(raw, line_number, source_line=line_number))
    return _finish(path.stem, "", cases)


def _load_csv(path: Path) -> Suite:
    # Reuse ``_read_text`` (utf-8-sig + residual BOM strip) so a leading or
    # double BOM does not glue onto the ``id`` header. Plain utf-8 made the
    # first column ``\\ufeffid`` and reported "missing id". CSV must not
    # treat ``\\`` as an escape: a quoted Windows directory path ending in
    # ``\\`` would keep a later chunk BOM on the next row's id.
    text = _read_text(path, backslash_escapes=False, newline="")
    # strict: a quoted field still open at the end of the file is an error.
    # The lenient reader folds every later record into that field, so a
    # truncated file would load as a smaller suite with a rewritten reference.
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    try:
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise SuiteError(f"CSV suite {path} is missing a header row")
        _reject_duplicate_csv_columns(path, fieldnames)
        fields = {(name or "").strip() for name in fieldnames}
        missing = {"id", "input", "reference"} - fields
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise SuiteError(
                f"CSV suite {path} must have columns id, input, reference; missing {missing_list}"
            )
        cases: list[Case] = []
        for index, row in enumerate(reader, start=1):
            normalized = {(key or "").strip(): value for key, value in row.items()}
            cases.append(_case_from_csv_row(normalized, index, source_line=reader.line_num))
    except csv.Error as exc:
        raise SuiteError(
            f"CSV suite {path} is malformed near line {reader.line_num}: {exc}"
        ) from exc
    return _finish(path.stem, "", cases)


def _reject_duplicate_csv_columns(path: Path, fieldnames: Sequence[str | None]) -> None:
    """Reject a header that repeats after stripping surrounding whitespace.

    Comparison is case-sensitive, so ``Input`` does not repeat ``input``.
    ``input`` and ``input `` are the same column. ``csv.DictReader`` would
    keep the last value; that last-wins read is what this rejects.
    """
    seen: set[str] = set()
    for name in fieldnames:
        key = "" if name is None else name.strip()
        if key in seen:
            raise SuiteError(f"CSV suite {path} has a duplicate column {key!r}")
        seen.add(key)


def _case_from_csv_row(
    row: dict[str, str | None],
    index: int,
    *,
    source_line: int | None = None,
) -> Case:
    case_id = (row.get("id") or "").strip()
    if not case_id:
        raise SuiteError(f"CSV row {index} is missing id")
    if has_line_break(case_id):
        raise SuiteError(f"CSV row {index} id {case_id!r} must be a single line")
    if "input" not in row or row.get("input") is None:
        raise SuiteError(f"CSV row {index} ({case_id}) is missing input")
    question = row.get("input") or ""
    reference = row.get("reference")
    if reference is None:
        # A row that stops before the reference cell. An explicit empty cell
        # (``c1,q1,``) is an empty reference.
        raise SuiteError(f"CSV row {index} ({case_id}) is missing reference")
    assertion = AssertionSpec(kind="exact_match", value=reference)
    return Case(
        id=case_id,
        input=question,
        reference=reference,
        assertions=[assertion],
        source_line=source_line,
    )


def _finish(
    name: str,
    description: str,
    cases: list[Case],
    scoring: ScoringConfig | None = None,
) -> Suite:
    if not cases:
        raise SuiteError(f"Suite '{name}' is empty")
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise SuiteError(f"Duplicate case id: {case.id}")
        seen.add(case.id)
    return Suite(
        name=name,
        description=description,
        cases=cases,
        scoring=ScoringConfig() if scoring is None else scoring,
    )


def _parse_scoring(raw: Any, cases: list[Case]) -> ScoringConfig:
    """Read ``scoring.weights``. An omitted block is equal weights.

    Each weight multiplies the assertion weights of that scorer kind. Missing
    kinds use 1, so a partial map only changes the kinds it names. Unknown
    kinds, negative weights, and a map whose every weight is 0 are errors.
    """
    if raw is None:
        return ScoringConfig()
    if not isinstance(raw, dict):
        raise SuiteError("Suite scoring must be an object")
    if "weights" not in raw or raw["weights"] is None:
        return ScoringConfig()
    weights_raw = raw["weights"]
    if not isinstance(weights_raw, dict):
        raise SuiteError("scoring.weights must be an object mapping scorer names to numbers")
    weights: dict[str, float | Decimal] = {}
    for key, value in weights_raw.items():
        if not isinstance(key, str) or not key.strip():
            raise SuiteError("scoring.weights keys must be non-empty scorer names")
        number = _as_number(value, f"scoring weight for {key!r}")
        if number < 0:
            raise SuiteError(
                f"scoring weight for {key!r} is negative ({number}); weights must be non-negative"
            )
        weights[key] = number
    if weights and all(weight == 0.0 for weight in weights.values()):
        raise SuiteError(
            "scoring.weights are all zero; at least one scorer weight must be positive"
        )
    used = {assertion.kind for case in cases for assertion in case.assertions}
    unknown = sorted(set(weights) - used)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        known = ", ".join(sorted(used)) if used else "(none)"
        label = "scorer" if len(unknown) == 1 else "scorers"
        raise SuiteError(f"Unknown {label} {names} in scoring.weights. Suite scorers: {known}.")
    return ScoringConfig(weights=weights)


def _attach_compose_source_lines(suite: Suite, text: str) -> Suite:
    """Set ``source_line`` from compose marks on each case's ``id`` key.

    Used for JSON and YAML. Compose walks the structural tree, so an ``id``
    inside a nested object (metadata, schema) or a literal/folded block
    scalar (case input) is not treated as a case id field. When the tree
    shape does not match the loaded suite, or compose raises (including
    ``RecursionError`` on nesting ``json.loads`` still accepts), lines stay
    unset.
    """
    try:
        root = yaml.compose(text)
    except (yaml.YAMLError, RecursionError):
        # ``json.loads`` tolerates deeper nesting than pure-Python compose.
        # A valid suite with a deep ``json_schema`` (or similar) must still
        # load; skip marks instead of aborting with RecursionError.
        return suite
    marks = _compose_case_id_lines(root)
    if marks is None or len(marks) != len(suite.cases):
        return suite
    located = [
        replace(case, source_line=line) for case, line in zip(suite.cases, marks, strict=True)
    ]
    return replace(suite, cases=located)


def _compose_case_id_lines(root: object) -> list[int | None] | None:
    """1-based line of each case's ``id`` key, or ``None`` when shape mismatches."""
    if not isinstance(root, yaml.MappingNode):
        return None
    cases_node: object | None = None
    # Duplicate keys are rejected before this scan. The last mark is kept
    # only as a defensive match to a last-wins parse.
    for key, value in root.value:
        if isinstance(key, yaml.ScalarNode) and key.value == "cases":
            cases_node = value
    if not isinstance(cases_node, yaml.SequenceNode):
        return None
    lines: list[int | None] = []
    for case_node in cases_node.value:
        if not isinstance(case_node, yaml.MappingNode):
            lines.append(None)
            continue
        found: int | None = None
        # Duplicate keys are rejected before this scan. The last mark is kept
        # only as a defensive match to a last-wins parse.
        for key, _value in case_node.value:
            if isinstance(key, yaml.ScalarNode) and key.value == "id":
                found = key.start_mark.line + 1
        lines.append(found)
    return lines


def _parse_case(raw: Any, index: int, *, source_line: int | None = None) -> Case:
    if not isinstance(raw, dict):
        raise SuiteError(f"Case {index} is not an object")
    if "id" not in raw:
        raise SuiteError(f"Case {index} is missing id")
    case_id = raw["id"]
    if not isinstance(case_id, str) or not case_id.strip():
        raise SuiteError(f"Case {index} id must be a non-empty string")
    if has_line_break(case_id):
        raise SuiteError(f"Case {index} id {case_id!r} must be a single line")
    if "input" not in raw:
        raise SuiteError(f"Case {case_id} is missing input")
    question = raw["input"]
    if not isinstance(question, str):
        raise SuiteError(f"Case {case_id} input must be a string")
    if "reference" not in raw or raw["reference"] is None:
        reference: str | None = None
    elif isinstance(raw["reference"], str):
        reference = raw["reference"]
    else:
        raise SuiteError(f"Case {case_id} reference must be a string or null")
    assertions_raw = raw.get("assertions", [])
    if assertions_raw is None:
        assertions_raw = []
    if not isinstance(assertions_raw, list):
        raise SuiteError(f"Case {case_id} assertions must be a list")
    assertions = [
        _parse_assertion(item, case_id, position)
        for position, item in enumerate(assertions_raw, start=1)
    ]
    tags = _parse_tags(raw.get("tags", []), case_id)
    metadata = _parse_metadata(raw.get("metadata", {}), case_id)
    return Case(
        id=case_id,
        input=question,
        reference=reference,
        assertions=assertions,
        tags=tags,
        metadata=metadata,
        source_line=source_line,
    )


def _parse_assertion(raw: Any, case_id: str, index: int) -> AssertionSpec:
    if not isinstance(raw, dict):
        raise SuiteError(f"Case {case_id} assertion {index} is not an object")
    kind = raw.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        raise SuiteError(f"Case {case_id} assertion {index} is missing kind")
    if "weight" in raw and raw["weight"] is not None:
        weight = _as_number(raw["weight"], f"Case {case_id} assertion {index} weight")
    else:
        weight = 1.0
    params_raw = raw.get("params", {})
    if params_raw is None:
        params_raw = {}
    if not isinstance(params_raw, dict):
        raise SuiteError(f"Case {case_id} assertion {index} params must be an object")
    return AssertionSpec(kind=kind, value=raw.get("value"), weight=weight, params=dict(params_raw))


def _parse_tags(raw: Any, case_id: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise SuiteError(f"Case {case_id} tags must be a list of strings")
    return list(raw)


def _parse_metadata(raw: Any, case_id: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SuiteError(f"Case {case_id} metadata must be an object")
    return dict(raw)


def _as_number(value: object, label: str) -> int | float | Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise SuiteError(f"{label} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise SuiteError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise SuiteError(f"{label} must be finite")
    if isinstance(value, Decimal) and too_many_places(value):
        # Exact weighting would build a 10**places denominator.
        raise SuiteError(f"{label} has more than {MAX_DECIMAL_PLACES} decimal places")
    return value
