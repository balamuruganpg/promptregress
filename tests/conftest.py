"""Shared pytest guards."""

from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_HISTORY = Path(__file__).resolve().parent.parent / ".promptregress" / "history.jsonl"


def _history_state() -> tuple[int, int] | None:
    try:
        stat = _REPO_HISTORY.stat()
    except FileNotFoundError:
        return None
    return stat.st_size, stat.st_mtime_ns


@pytest.fixture(autouse=True)
def _repo_history_untouched() -> Iterator[None]:
    """Fail a test that writes the repository's own history file.

    ``run`` and ``compare`` append ``.promptregress/history.jsonl`` under the
    working directory. A test that calls them must run from ``tmp_path``
    (``monkeypatch.chdir(tmp_path)``) or pass ``--no-history``, so running
    the suite does not add records to this checkout's history.
    """
    before = _history_state()
    yield
    assert _history_state() == before, (
        f"test wrote {_REPO_HISTORY}; run the command from tmp_path or pass --no-history"
    )
