"""Fix round 70: a directory at a response-cache key path.

Grok burn 2026-12-29 round 2 F5, verified against the tree before the fix: a
directory at ``<cache>/<key>.json`` was a miss, so the runner spent a provider
call and then ``put`` raised a bare ``IsADirectoryError`` from ``os.replace``.
It is now a named ``ValueError`` before any provider call.
"""

import json
import os
from pathlib import Path

import pytest

from promptregress.cache import ResponseCache
from promptregress.cli import main
from promptregress.models import AssertionSpec, Case, Suite
from promptregress.providers import MockProvider, provider_model_name
from promptregress.runner import run_suite


def _suite() -> Suite:
    return Suite(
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


def _entry(cache: ResponseCache, provider: MockProvider, prompt: str = "q") -> Path:
    key = cache.key(provider.name, provider_model_name(provider), prompt)
    return cache.directory / f"{key}.json"


def _leftovers(directory: Path) -> list[str]:
    return sorted(name for name in os.listdir(directory) if name.endswith(".tmp"))


def test_directory_at_cache_key_is_named_error_before_provider_call(tmp_path: Path) -> None:
    provider = MockProvider(default="GOOD")
    cache = ResponseCache(tmp_path)
    _entry(cache, provider).mkdir()
    with pytest.raises(ValueError, match="is a directory, not a cache file"):
        run_suite(_suite(), provider, "cfg", cache=cache)
    assert provider.call_count == 0
    assert cache.hits == 0
    assert cache.misses == 0
    assert _leftovers(tmp_path) == []


def test_cache_get_on_directory_entry_raises(tmp_path: Path) -> None:
    provider = MockProvider(default="GOOD")
    cache = ResponseCache(tmp_path)
    entry = _entry(cache, provider)
    entry.mkdir()
    with pytest.raises(ValueError, match=str(entry.name)):
        cache.get(provider.name, provider_model_name(provider), "q")


def test_cache_put_onto_directory_entry_is_named_error(tmp_path: Path) -> None:
    provider = MockProvider(default="GOOD")
    cache = ResponseCache(tmp_path)
    entry = _entry(cache, provider)
    entry.mkdir()
    with pytest.raises(ValueError, match="is a directory, not a cache file"):
        cache.put(provider.name, provider_model_name(provider), "q", "GOOD")
    assert entry.is_dir()
    assert _leftovers(tmp_path) == []


def test_symlink_to_directory_at_cache_key_stays_a_miss(tmp_path: Path) -> None:
    # ``put`` replaces the link itself, so only a real directory is refused.
    cache_dir = tmp_path / "cache"
    target = tmp_path / "elsewhere"
    target.mkdir()
    provider = MockProvider(default="GOOD")
    cache = ResponseCache(cache_dir)
    entry = _entry(cache, provider)
    entry.symlink_to(target, target_is_directory=True)
    result = run_suite(_suite(), provider, "cfg", cache=cache)
    assert provider.call_count == 1
    assert result.results[0].output == "GOOD"
    assert entry.is_file() and not entry.is_symlink()
    assert target.is_dir()
    assert ResponseCache(cache_dir).get(provider.name, provider_model_name(provider), "q") == (
        "GOOD"
    )


def test_missing_and_corrupt_entries_are_still_misses(tmp_path: Path) -> None:
    provider = MockProvider(default="GOOD")
    cache = ResponseCache(tmp_path)
    assert cache.get(provider.name, provider_model_name(provider), "q") is None
    _entry(cache, provider).write_text("{not json", encoding="utf-8")
    assert cache.get(provider.name, provider_model_name(provider), "q") is None
    assert cache.misses == 2
    result = run_suite(_suite(), provider, "cfg", cache=cache)
    assert provider.call_count == 1
    assert result.results[0].score == 1.0


def test_run_cli_directory_at_cache_key_exits_2_with_named_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "name": "s",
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
    cache_dir = tmp_path / "cache"
    entry = _entry(ResponseCache(cache_dir), MockProvider(default="GOOD"))
    entry.mkdir()
    out = tmp_path / "out.json"
    argv = [
        "run",
        str(suite),
        "--provider",
        "mock",
        "--mock-default",
        "GOOD",
        "--cache",
        str(cache_dir),
        "--no-history",
        "--config-name",
        "cfg",
        "--out",
        str(out),
    ]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "is a directory, not a cache file" in err
    assert "Errno 21" not in err
    assert not out.exists()
    assert _leftovers(cache_dir) == []
    entry.rmdir()
    assert main(argv) == 0
    assert out.exists()
