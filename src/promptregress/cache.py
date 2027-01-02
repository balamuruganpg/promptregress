"""Content-addressed file cache for provider responses."""

import hashlib
import json
import os
import stat
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from promptregress.junit_xml import paths_same_file
from promptregress.loading import loads_strict_json


@dataclass(frozen=True)
class CachedResponse:
    """A cache hit: the stored text and the token counts saved with it."""

    response: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ResponseCache:
    """JSON-file cache keyed by provider name, model, and prompt.

    The key is the hex SHA-256 of the UTF-8 bytes of
    ``provider_name + "\\0" + model + "\\0" + prompt``. NUL separators keep
    the three fields from running together (``ab`` + ``c`` would otherwise
    hash the same as ``a`` + ``bc``). A field that contains ``\\`` or NUL is
    escaped first (``\\`` → ``\\\\``, NUL → ``\\0``) so an embedded NUL cannot
    shift those separators. Fields without ``\\`` or NUL are unchanged, and
    their hashes stay the same.

    ``put`` writes a temp file in the cache directory and renames it into
    place so readers never see a partial JSON document. ``get`` increments
    ``hits`` or ``misses``.

    Token counts are stored beside the response. A file written before
    those fields existed still hits; the counts are read as zero. Invalid
    token fields are also read as zero and do not turn a good response
    into a miss.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        history_path: Path | None = None,
        protected_paths: Sequence[tuple[str, Path]] = (),
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._protected_paths = tuple(protected_paths)
        if history_path is not None:
            self._protected_paths = (("the history file", history_path), *self._protected_paths)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def key(self, provider_name: str, model: str, prompt: str) -> str:
        """Return the cache key for one provider call."""
        material = (
            f"{_escape_cache_field(provider_name)}\0"
            f"{_escape_cache_field(model)}\0"
            f"{_escape_cache_field(prompt)}"
        ).encode()
        return hashlib.sha256(material).hexdigest()

    def get(self, provider_name: str, model: str, prompt: str) -> str | None:
        """Return the cached response, or ``None`` on a miss or a bad file.

        A missing file, an unreadable file, invalid UTF-8, invalid JSON, or a
        document without a string ``response`` is a miss. Callers then treat
        it like a cache miss and may overwrite the file. A directory at the
        key path cannot be overwritten, so it raises ``ValueError`` before
        any provider call. Hit and miss counts are updated once; this
        delegates to :meth:`get_record`.
        """
        record = self.get_record(provider_name, model, prompt)
        if record is None:
            return None
        return record.response

    def get_record(self, provider_name: str, model: str, prompt: str) -> CachedResponse | None:
        """Return the cached response and its stored token counts.

        Increments ``hits`` or ``misses`` exactly once. Token fields that
        are missing or not non-negative integers are returned as zero.
        """
        path = self._path(provider_name, model, prompt)
        with self._lock:
            _reject_directory_entry(path)
            if not path.is_file():
                self.misses += 1
                return None
            try:
                # A repeated key (DuplicateJSONKeyError, a ValueError) is a
                # miss: last-wins could swap the cached ``response``. A
                # document nested past the recursion limit is a miss too.
                data = loads_strict_json(path.read_text(encoding="utf-8"))
                response = data["response"]
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                self.misses += 1
                return None
            if not isinstance(data, dict) or not isinstance(response, str):
                self.misses += 1
                return None
            self.hits += 1
            return CachedResponse(
                response=response,
                prompt_tokens=_cached_tokens(data, "prompt_tokens"),
                completion_tokens=_cached_tokens(data, "completion_tokens"),
                total_tokens=_cached_tokens(data, "total_tokens"),
            )

    def put(
        self,
        provider_name: str,
        model: str,
        prompt: str,
        response: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        """Store ``response`` atomically under the content key.

        Token counts are keyword-only and default to zero so existing
        callers that store only the text keep working.
        """
        prompt_tokens = _require_tokens(prompt_tokens, "prompt_tokens")
        completion_tokens = _require_tokens(completion_tokens, "completion_tokens")
        total_tokens = _require_tokens(total_tokens, "total_tokens")
        path = self._path(provider_name, model, prompt)
        payload = {
            "provider": provider_name,
            "model": model,
            "prompt": prompt,
            "response": response,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        descriptor, tmp_name = tempfile.mkstemp(
            prefix=f".{path.stem[:12]}.",
            suffix=".tmp",
            dir=self.directory,
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            with self._lock:
                try:
                    mode = path.lstat().st_mode
                except FileNotFoundError:
                    mode = 0
                if stat.S_ISDIR(mode):
                    raise ValueError(_directory_entry_message(path))
                if stat.S_ISREG(mode):
                    tmp_path.chmod(stat.S_IMODE(mode))
                os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _path(self, provider_name: str, model: str, prompt: str) -> Path:
        path = self.directory / f"{self.key(provider_name, model, prompt)}.json"
        symlink_entry = None
        if self._protected_paths:
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    symlink_entry = (_directory_entry(path), info)
            except FileNotFoundError:
                pass
        for label, protected in self._protected_paths:
            uses_entry, has_alias = (
                _symlink_route(protected, *symlink_entry) if symlink_entry else (False, False)
            )
            if uses_entry or (paths_same_file(path, protected) and not has_alias):
                raise ValueError(f"--cache entry {path} must be a different path from {label}")
        return path


def _reject_directory_entry(path: Path) -> None:
    """Raise when a real directory sits at a cache key path.

    ``os.replace`` cannot overwrite a directory, so treating it as a miss
    would spend a provider call and then fail in :meth:`ResponseCache.put`.
    A symlink at the key path is not a directory entry: ``put`` replaces the
    link itself, so it stays a miss.
    """
    try:
        mode = path.lstat().st_mode
    except OSError:
        return
    if stat.S_ISDIR(mode):
        raise ValueError(_directory_entry_message(path))


def _directory_entry_message(path: Path) -> str:
    return f"--cache entry {path} is a directory, not a cache file; remove it and rerun"


def _directory_entry(path: Path) -> tuple[int, int, str]:
    """Identify the parent directory and entry name, even through a parent alias."""
    parent = path.parent.stat()
    return parent.st_dev, parent.st_ino, os.path.normcase(path.name)


def _symlink_route(
    path: Path, entry: tuple[int, int, str], symlink: os.stat_result
) -> tuple[bool, bool]:
    """Check whether the route traverses the cache entry or a hard link to it."""
    pending = [path]
    seen: set[tuple[int, int, str]] = set()
    has_alias = False
    while pending:
        path = pending.pop()
        for prefix in (path, *path.parents):
            try:
                info = prefix.lstat()
                if not stat.S_ISLNK(info.st_mode):
                    continue
                identity = _directory_entry(prefix)
                if identity == entry:
                    return True, has_alias
                if symlink.st_nlink > 1 and os.path.samestat(info, symlink):
                    has_alias = True
                if identity not in seen:
                    seen.add(identity)
                    pending.append(prefix.parent / prefix.readlink())
            except OSError:
                continue
    return False, has_alias


def _escape_cache_field(value: str) -> str:
    """Escape ``\\`` and NUL so only the field separators are raw NULs.

    Strings that contain neither are returned unchanged, which keeps the
    historical hash for ordinary provider names, models, and prompts.
    """
    if "\\" not in value and "\0" not in value:
        return value
    return value.replace("\\", "\\\\").replace("\0", "\\0")


def _cached_tokens(data: dict[Any, Any], key: str) -> int:
    value = data.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return int(value)


def _require_tokens(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value
