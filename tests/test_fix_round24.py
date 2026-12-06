"""Regressions for the round-24 install-mode and publication findings."""

import json
import os
import stat
from pathlib import Path
from threading import Event, current_thread
from time import sleep
from xml.etree import ElementTree

import pytest

from promptregress import junit_xml
from promptregress.cli import main
from test_fix_round10 import COMPARE, MATRIX, RUN, _suite, _write
from test_fix_round19 import _join, _writers
from test_fix_round20 import _write_run

MODES = (0o600, 0o777, 0o4755, 0o2755)
WRITERS = ("run", "compare", "matrix", "init")


def _invoke_writer(writer: str, target: Path) -> int:
    if writer == "run":
        return main([*RUN, "--out", str(target), "--no-history"])
    if writer == "compare":
        return main([*COMPARE, "--report-json", str(target), "--no-history"])
    if writer == "matrix":
        _write(
            "matrix.json",
            [
                {"name": "one", "provider": "echo", "template": "YES"},
                {"name": "two", "provider": "echo", "template": "YES"},
            ],
        )
        return main(
            [*MATRIX, "--n-boot", "20", "--report-json", str(target), "--report-md", "out.md"]
        )
    return main(["init", str(target.parent)])


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("requested_mode", MODES)
def test_install_preserves_mode_when_symlink_changes_after_final_stat(
    writer: str,
    requested_mode: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _suite(1)
    target = Path("scaffold/suite.json") if writer == "init" else Path("out.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    old = target.with_name("old.json")
    old.write_bytes(b"original symlink target")
    target.symlink_to(old.name)

    replacement = b"third-timing replacement"
    replaced = False

    def replace_target() -> None:
        nonlocal replaced
        target.unlink()
        target.write_bytes(replacement)
        target.chmod(requested_mode)
        replaced = True

    install = getattr(junit_xml, "_install_staged_output", None)
    if install is None:
        replace = os.replace

        def replace_after_stat(source: str | Path, destination: str | Path) -> None:
            if Path(destination) == target and Path(source).name == "pending" and not replaced:
                replace_target()
            replace(source, destination)

        monkeypatch.setattr(junit_xml.os, "replace", replace_after_stat)
    else:

        def install_after_stat(
            source: str | Path,
            destination: str | Path,
            *,
            staged_mode: int,
            copy_replacement_mode: bool,
            observed: os.stat_result | None,
        ) -> None:
            if Path(destination) == target and Path(source).name == "pending" and not replaced:
                replace_target()
            install(
                source,
                destination,
                staged_mode=staged_mode,
                copy_replacement_mode=copy_replacement_mode,
                observed=observed,
            )

        monkeypatch.setattr(junit_xml, "_install_staged_output", install_after_stat)

    code = _invoke_writer(writer, target)
    captured = capsys.readouterr()

    assert replaced
    assert code == 0, captured.err
    assert stat.S_IMODE(target.stat().st_mode) == requested_mode
    assert target.read_bytes() != replacement
    payload = json.loads(target.read_bytes())
    if writer == "run":
        assert payload["config_name"] == "echo"
    elif writer == "compare":
        assert payload["baseline"]["config_name"] == "baseline"
    elif writer == "matrix":
        assert [row["name"] for row in payload["rows"]] == ["one", "two"]
    else:
        assert payload["cases"]
    assert old.read_bytes() == b"original symlink target"


_THREE_PAIR_ORDERS = (
    pytest.param(("Xm", "Zm", "Wm", "Y", "A", "B"), "pre", id="rollbacks-first-pre"),
    pytest.param(("B", "Wm", "A", "Zm", "Y", "Xm"), "post", id="reverse-post"),
    pytest.param(("Y", "A", "B", "Wm", "Zm", "Xm"), "mixed", id="successes-first-mixed"),
)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("y_fails", [False, True], ids=["all-success", "delayed-y-failure"])
@pytest.mark.parametrize(("order", "pause_mode"), _THREE_PAIR_ORDERS)
def test_three_detach_rollbacks_preserve_newest_success(
    writer: str,
    y_fails: bool,
    order: tuple[str, ...],
    pause_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _suite(1)
    report = Path("scaffold/suite.json") if writer == "init" else Path("out.json")
    if writer == "matrix":
        for name in "CXYZAWB":
            _write(
                f"matrix-{name}.json",
                [
                    {"name": name, "provider": "echo", "template": "YES"},
                    {"name": "reference", "provider": "echo", "template": "YES"},
                ],
            )

    replace, restore = os.replace, junit_xml._restore_output
    keys = ("X", "Xm", "YS", "Yd", "Z", "Zm", "AS", "W", "Wm", "BS")
    arrived, resume = ({key: Event() for key in keys} for _ in range(2))
    failures = "XZW" + ("Y" if y_fails else "")
    codes: dict[str, int] = {}
    stamps: dict[str, int] = {}
    saved: dict[str, tuple[int, bytes]] = {}
    secondary_saved: dict[str, tuple[int, bytes]] = {}

    def secondary(name: str) -> Path:
        if writer == "init":
            return report.with_name("promptregress.yaml")
        extension = "md" if writer == "matrix" else "xml"
        return Path(f"{name}.{extension}")

    def write(name: str) -> None:
        output = str(secondary(name))
        if writer == "run":
            codes[name] = _write_run(name, report, xml=name != "C")
        elif writer == "compare":
            extra = ["--junit-xml", output] if name != "C" else []
            codes[name] = main(
                [
                    *COMPARE,
                    "--no-history",
                    "--candidate-name",
                    name,
                    "--report-json",
                    str(report),
                    *extra,
                ]
            )
        elif writer == "matrix":
            extra = ["--report-md", output] if name != "C" else []
            codes[name] = main(
                [
                    "matrix",
                    "suite.json",
                    f"matrix-{name}.json",
                    "--n-boot",
                    "20",
                    "--report-json",
                    str(report),
                    *extra,
                ]
            )
        else:
            codes[name] = main(["init", str(report.parent)])

    def snapshot(path: Path) -> tuple[int, bytes]:
        return path.stat().st_ino, path.read_bytes()

    def pause(key: str) -> None:
        arrived[key].set()
        assert resume[key].wait(10), key

    def secondary_pauses_before_install(name: str) -> bool:
        if pause_mode in ("pre", "post"):
            return True
        return name in ("Y", "A")

    def install_output(source: str | Path, destination: str | Path) -> None:
        name = current_thread().name
        source_path, destination_path = Path(source), Path(destination)
        name = "C" if name == "MainThread" else name
        if destination_path == secondary(name):
            if name == "C":
                replace(source_path, destination_path)
                secondary_saved[name] = snapshot(destination_path)
                return
            if name in failures:
                if name == "Y":
                    pause("YS")
                raise PermissionError(f"{name} secondary install failed")
            if secondary_pauses_before_install(name):
                pause(name + "S")
            replace(source_path, destination_path)
            secondary_saved[name] = snapshot(destination_path)
            if pause_mode == "post" or (pause_mode == "mixed" and name == "B"):
                pause(name + "S")
        elif source_path == report and name in ("X", "Z", "W"):
            pause(name)
            replace(source_path, destination_path)
            expected = {"X": "Y", "Z": "A", "W": "B"}[name]
            assert snapshot(destination_path) == saved[expected]
            pause(name + "m")
        elif destination_path == report and source_path.name == "pending":
            sleep(0.004)
            replace(source_path, destination_path)
            stamps[name] = source_path.parent.stat().st_mtime_ns
            saved[name] = snapshot(report)
        else:
            replace(source_path, destination_path)

    def restore_then_pause(target: Path, *args: object, **kwargs: object) -> None:
        restore(target, *args, **kwargs)
        if y_fails and target == report and current_thread().name == "Y":
            pause("Yd")

    monkeypatch.setattr(junit_xml.os, "replace", install_output)
    monkeypatch.setattr(junit_xml, "_restore_output", restore_then_pause)
    with _writers("CXYZA WB".replace(" ", ""), write, *resume.values()) as threads:
        write("C")
        for rollback, detached, secondary_key in (
            ("X", "Y", "YS"),
            ("Z", "A", "AS"),
            ("W", "B", "BS"),
        ):
            threads[rollback].start()
            assert arrived[rollback].wait(10), rollback
            threads[detached].start()
            assert arrived[secondary_key].wait(10), secondary_key
            resume[rollback].set()
            assert arrived[rollback + "m"].wait(10), rollback + "m"
        if y_fails:
            resume["YS"].set()
            assert arrived["Yd"].wait(10)
        completion_order = tuple(
            "Yd" if y_fails and key == "Y" else (key + "S" if key in "YAB" else key)
            for key in order
        )
        for key in completion_order:
            resume[key].set()
            _join(threads[key[0]])

    captured = capsys.readouterr()
    assert [stamps[name] for name in "CXYZAWB"] == sorted(set(stamps.values()))
    assert codes == {name: (2 if name in failures else 0) for name in "CXYZAWB"}, captured.err
    assert sorted(captured.err.splitlines()) == sorted(
        f"error: {name} secondary install failed" for name in failures
    )
    if writer == "init":
        assert report.exists() and json.loads(report.read_bytes())["cases"]
        assert secondary("B").exists() and secondary("B").stat().st_size > 0
    else:
        winners = "AB" if y_fails else "YAB"
        for name in winners:
            output = secondary(name)
            assert snapshot(output) == secondary_saved[name]
            if writer == "matrix":
                assert output.read_text(encoding="utf-8").startswith("# PromptRegress matrix\n")
            else:
                assert ElementTree.parse(output).getroot().tag == "testsuites"

    final = snapshot(report)
    assert final in saved.values()
    assert final == saved["B"]
    assert not list(Path(".").glob(f".{report.name}.rollback.*"))
    assert not list(Path(".").rglob("*.tmp"))
