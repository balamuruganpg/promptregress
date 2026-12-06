"""Regressions for stale permissions on staged reports."""

import json
import os
import stat
from pathlib import Path
from xml.etree import ElementTree

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from test_fix_round10 import COMPARE, RUN, _suite


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires named pipes")
@pytest.mark.parametrize(
    "command",
    [
        pytest.param([*RUN, "--out", "out.json"], id="run"),
        pytest.param([*COMPARE, "--report-json", "out.json"], id="compare"),
    ],
)
@pytest.mark.parametrize(
    "destination",
    [pytest.param("out.json", id="primary"), pytest.param("out.xml", id="secondary")],
)
def test_install_uses_mode_of_fresh_replacement(
    command: list[str],
    destination: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    backup = junit_xml._backup_output
    install = junit_xml._install_staged_output
    target = Path(destination)

    for case, transient_regular, fifo, expected_mode in (
        ("fifo-only", False, True, 0o600),
        ("regular-then-regular", True, False, 0o640),
        ("regular-then-fifo", True, True, 0o600),
    ):
        directory = tmp_path / case
        directory.mkdir()
        with monkeypatch.context() as patch:
            patch.chdir(directory)
            _suite(1)
            original = Path("original")
            original.write_bytes(b"untouched")
            target.symlink_to(original)

            def stage(path: Path, *args, **kwargs) -> Path:
                if path == target and transient_regular:
                    path.unlink()
                    path.write_bytes(b"transient regular file")
                    path.chmod(0o666)
                return backup(path, *args, **kwargs)

            def install_with_replacement(source: Path, path: Path, **kwargs) -> None:
                if path == target:
                    incoming = Path("incoming")
                    if fifo:
                        os.mkfifo(incoming)
                    else:
                        incoming.write_bytes(b"final regular replacement")
                    incoming.chmod(0o640)
                    os.replace(incoming, path)
                    assert stat.S_ISFIFO(path.lstat().st_mode) == fifo
                install(source, path, **kwargs)

            patch.setattr(junit_xml, "_backup_output", stage)
            patch.setattr(junit_xml, "_install_staged_output", install_with_replacement)
            code = main([*command, "--no-history", "--junit-xml", "out.xml"])

            assert code == 0, capsys.readouterr().err
            actual = target.lstat().st_mode
            assert stat.S_ISREG(actual)
            assert original.read_bytes() == b"untouched"
            assert json.loads(Path("out.json").read_bytes())["suite_name"] == "tiny"
            assert ElementTree.parse("out.xml").find(".//testcase[@name='c0']") is not None
            assert oct(stat.S_IMODE(actual)) == oct(expected_mode), case
