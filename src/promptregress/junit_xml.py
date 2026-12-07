"""JUnit XML for one run or a paired comparison.

Mapping
-------

The document is a ``<testsuites>`` root. ``run`` writes one ``<testsuite>``.
``compare`` writes two, baseline first and candidate second. ``name`` is that
run's config label (``--config-name``, ``--baseline-config-name``, or
``--candidate-name``), not the words "baseline" and "candidate".

Each suite carries:

- ``tests``: number of cases
- ``failures``: cases whose ``passed`` bit is false
- ``errors``: always ``0``. A provider exception is a failed case, so it is
  a ``<failure>``, not a JUnit ``<error>``
- ``time``: ``total_latency_ms / 1000`` (suite latency in seconds)

Each case is a ``<testcase>``:

- ``classname``: the eval suite name (``RunResult.suite_name``)
- ``name``: the case id
- ``time``: that case's ``latency_ms / 1000``

JUnit failure means the case failed (``CaseResult.passed`` is false). The
gate is a separate decision and still owns the process exit code. A
candidate case that still passes, but whose score dropped versus the
baseline, is not a failure. "Dropped" is the paired outcome ``loss``: the
candidate score is lower by more than the tie epsilon (``1e-12``). That
case gets a ``<system-out>`` note and nothing else::

    regressed: baseline 1.000000 -> candidate 0.709297

Scores in the note use six decimal places unless more are needed to show
the drop. The note is only attached to
the candidate suite. A case that failed keeps the ``<failure>`` even when
its score also dropped; it does not get the regression note.

The failure ``message`` attribute, and the same string as the element
text, names the case score and the first failing score detail::

    score=0.500000; contains=0.000000

Score details are ``CaseResult.scores``: one subscore per scorer kind, in
the order kinds were first seen on the case. A kind fails when it misses
its pass rule. Exact kinds (``EXACT_KINDS``, including plugins registered
with ``exact=True``) fail below ``0.999``. Every other kind fails below
``0.5``. Subscores are the unweighted mean of that kind, so two assertions
of one kind share a detail. When no kind fails that rule, the message uses
``CaseResult.error`` if it is set (a provider exception or a judge note),
and otherwise ``no assertion detail``.

A failed case with a non-empty output also gets ``<system-out>`` set to
that output, so the model text is in the file. Passing cases that did not
regress have no ``<system-out>``. The regression note replaces the output
on a regressed-but-passing candidate case.

Attribute and text values are written with ``xml.etree.ElementTree``, which
escapes ``&``, ``<``, and ``>`` (and quotes in attributes). ElementTree
escapes CR in attributes as ``&#13;`` but writes a raw CR in element text.
An XML 1.0 parser turns that raw CR, and CR+LF, into LF before parsing, so
the serializer rewrites any CR still in the document to ``&#13;`` after
``ElementTree.write``. The failure ``message`` attribute and the element
text therefore stay the same string, and ``<system-out>`` keeps carriage
returns. Characters XML 1.0 forbids (most C0 controls, C1 controls other
than NEL U+0085, unpaired surrogates U+D800–U+DFFF, U+FFFE, and U+FFFF) are
removed before writing, so a completion cannot crash the export or emit
illegal Char values. Removing them can glue a case id to a different id;
those characters are not meaningful in JUnit names. Non-finite or negative
latency is exported as ``time="0.000000"``.
"""

import errno
import math
import os
import re
import stat
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from fractions import Fraction
from glob import escape
from io import BytesIO
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent

from promptregress.gate import _fmt_pair
from promptregress.models import CaseResult, Comparison, RunResult
from promptregress.scorers import EXACT_KINDS, EXACT_PASS_FLOOR, GRADED_MEAN_FLOOR

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

_BACKUP_LOCK = threading.Lock()

# XML 1.0 Char production excludes these. C0 controls (except TAB/LF/CR),
# DEL and C1 controls except NEL (U+0085), surrogates, and FFFE/FFFF.
# ElementTree turns surrogates into numeric character references that every
# strict parser then rejects.
_ILLEGAL_XML = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F\uD800-\uDFFF\uFFFE\uFFFF]"
)
_UNPAIRED_SURROGATES = re.compile(r"[\uD800-\uDFFF]")


def strip_unpaired_surrogates(text: str) -> str:
    """Remove lone UTF-16 surrogates that UTF-8 cannot encode.

    Model output and suite case ids can carry these (for example from a
    ``\\ud800`` JSON escape). ``Path.write_text(..., encoding="utf-8")`` and
    writing to a UTF-8 stdout raise ``UnicodeEncodeError`` on them. JUnit
    export already drops them as XML 1.0-forbidden; HTML, Markdown, and
    plain-text reports need the same treatment before they hit the wire.
    """
    return _UNPAIRED_SURROGATES.sub("", text)


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    newline: str | None = None,
    create_parents: bool = True,
) -> None:
    """Write ``text`` to ``path`` atomically.

    The text goes to a temporary file in the same directory and is moved
    over the target with :func:`os.replace`, the pattern
    ``ResponseCache.put`` already uses. A partial or interrupted write
    leaves the previous file intact instead of a truncated one, and a
    concurrent reader never sees an empty or half-written file.

    ``newline`` is passed to the temporary file. ``None`` is the usual
    text-mode translation. ``""`` writes ``\\n`` and ``\\r`` unchanged,
    which CSV output needs. ``create_parents`` is false for writers that
    refuse to create a missing directory.
    """
    atomic_write_texts({Path(path): text}, newline=newline, create_parents=create_parents)


def atomic_write_texts(
    files: Mapping[Path, str],
    *,
    newline: str | None = None,
    create_parents: bool = True,
) -> None:
    """Stage every file, restoring earlier destinations if a replacement fails."""
    with ExitStack() as cleanup, ExitStack() as discard_backups:
        staged: dict[Path, tuple[Path, os.stat_result, bool]] = {}
        backups: dict[Path, Path] = {}
        can_rollback = len(files) > 1
        for target, text in files.items():
            if create_parents:
                target.parent.mkdir(parents=True, exist_ok=True)
            try:
                mode = target.lstat().st_mode
            except FileNotFoundError:
                mode = 0
            if stat.S_ISDIR(mode):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(target))
            copy_replacement_mode = stat.S_ISLNK(mode)
            descriptor, tmp_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
            )
            tmp_path = Path(tmp_name)
            cleanup.callback(tmp_path.unlink, missing_ok=True)
            with os.fdopen(descriptor, "w", encoding="utf-8", newline=newline) as handle:
                handle.write(text)
                handle.flush()
                if stat.S_ISREG(mode):
                    tmp_path.chmod(stat.S_IMODE(mode))
                os.fsync(handle.fileno())
                staged[target] = (tmp_path, os.fstat(handle.fileno()), copy_replacement_mode)
            try:
                backups[target] = _backup_output(
                    target,
                    tmp_path,
                    staged[target][1],
                    discard_backups,
                    snapshot=can_rollback,
                    copy_replacement_mode=copy_replacement_mode,
                )
            except OSError:
                # Single-output writers can still install on filesystems without hard links.
                if can_rollback:
                    raise
        installed: list[Path] = []
        try:
            for target, (tmp_path, info, copy_replacement_mode) in staged.items():
                original = backups.get(target)
                source = tmp_path if original is None else original.parent / "rename" / "pending"
                current = _output_stat(target) if copy_replacement_mode else None
                _install_staged_output(
                    source,
                    target,
                    staged_mode=info.st_mode,
                    copy_replacement_mode=copy_replacement_mode,
                    observed=current,
                )
                installed.append(target)
                if original is not None:
                    _record_install_time(target, original.parent)
                    with suppress(OSError), _lock_backups(target.parent):
                        _observe_install(target)
        except BaseException as exc:
            rollback_errors = []
            for target in reversed(installed):
                original = backups.get(target)
                try:
                    if original is not None:
                        _rebase_backups(target, staged[target][1], original, discard_backups)
                    detached = None if original is None else original.parent / "rename" / "detached"
                    _restore_output(
                        target, staged[target][1], original, discard_backups, detached=detached
                    )
                except OSError as restore_error:
                    rollback_errors.append(f"{target} (backup {original}): {restore_error}")
            if rollback_errors:
                discard_backups.pop_all()
                raise OSError(f"{exc}; could not restore {', '.join(rollback_errors)}") from exc
            raise
        else:
            for target, original in backups.items():
                # Bookkeeping can race with a destination being removed after commit.
                with suppress(OSError):
                    _rebase_backups(
                        target, staged[target][1], original, discard_backups, committed=True
                    )


def _output_stat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _install_staged_output(
    source: Path,
    target: Path,
    *,
    staged_mode: int,
    copy_replacement_mode: bool,
    observed: os.stat_result | None,
) -> None:
    """Install through ``os.replace``, preserving a recently replaced mode.

    For symlink destinations, inspect the entry immediately before the rename
    and copy a raced-in regular file's mode onto the staged inode. A non-regular
    entry restores the staged mode from before backup staging. A writer can
    still replace the entry in the tiny interval inside the OS rename call; the
    displaced entry is no longer available to inspect after ``os.replace``.
    """
    if copy_replacement_mode:
        current = _output_stat(target)
        if current is not None:
            mode = current.st_mode if stat.S_ISREG(current.st_mode) else staged_mode
            source.chmod(stat.S_IMODE(mode))
        elif observed is not None and stat.S_ISREG(observed.st_mode):
            # Preserve the last known regular-file mode if another writer
            # removed the target between the outer stat and this install.
            source.chmod(stat.S_IMODE(observed.st_mode))
    os.replace(source, target)


def _record_install_time(target: Path, directory: Path) -> None:
    """Keep install ordering while outputs and their backups are later detached."""
    stamp = (directory / "rename").stat().st_mtime_ns
    marker = directory / "installed-at"
    marker.touch(exist_ok=True)
    os.utime(marker, ns=(stamp, stamp))
    order = directory / "order"
    order.mkdir(exist_ok=True)
    for owner in _backup_directories(target, _backup_prefix(target)):
        staged = _output_stat(owner / "staged")
        owner_stamp = _install_timestamp(owner)
        if staged is None or owner_stamp is None:
            continue
        retained = order / str(staged.st_ino)
        retained.touch(exist_ok=True)
        os.utime(retained, ns=(owner_stamp, owner_stamp))


def _restore_output(
    target: Path,
    expected: os.stat_result,
    original: Path | None,
    cleanup: ExitStack,
    *,
    detached: Path | None = None,
) -> None:
    current = _output_stat(target)
    if current is None or not os.path.samestat(current, expected):
        return
    # Move the entry aside so we can verify the inode we actually removed.
    managed = detached is not None
    if detached is None:
        descriptor, moved_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        detached = Path(moved_name)
        cleanup.callback(detached.unlink, missing_ok=True)
        os.close(descriptor)
    try:
        os.replace(target, detached)
    except FileNotFoundError:
        return
    moved = detached.lstat()
    if not os.path.samestat(moved, expected):
        if managed:
            with _lock_backups(target.parent):
                saved = _detached_snapshot(target, detached, moved.st_ino)
                try:
                    _link_backup(saved, target)
                except FileExistsError:
                    if saved == detached:
                        # The displaced writer can outlive this rollback's backup.
                        owner = target.with_name(f"{_backup_prefix(target)}{moved.st_ino}")
                        if _unpublished_install(owner):
                            with suppress(OSError):
                                (owner / "displaced").touch()
                else:
                    if saved != detached:
                        with suppress(OSError):
                            _record_retained_recovery(target, saved)
            return
        original = detached
    if original is not None:
        # Install only if no writer has filled the destination since the move.
        with suppress(FileExistsError):
            _link_backup(original, target)


@contextmanager
def _lock_backups(parent: Path) -> Iterator[None]:
    """Coordinate backup bookkeeping without holding a lock during report installs."""
    with _BACKUP_LOCK, ExitStack() as close:
        if fcntl is not None:
            try:
                descriptor = os.open(parent, os.O_RDONLY)
            except PermissionError:
                pass  # A write/search-only directory can still accept reports.
            else:
                close.callback(os.close, descriptor)
                fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield


def _backup_prefix(target: Path) -> str:
    return f".{target.name}.rollback."


def _backup_output(
    target: Path,
    staged: Path,
    info: os.stat_result,
    cleanup: ExitStack,
    *,
    snapshot: bool,
    copy_replacement_mode: bool,
) -> Path:
    backup_dir = target.with_name(f"{_backup_prefix(target)}{info.st_ino}")
    original = backup_dir / "original"
    with _lock_backups(target.parent):
        _observe_install(target)
        backup_dir.mkdir(mode=0o700)
        cleanup.callback(_discard_backup, target, backup_dir)
        # Keep the staged inode reserved while other writers can back it up.
        os.link(staged, backup_dir / "staged")
        while (current := _output_stat(target)) is not None:
            if stat.S_ISLNK(current.st_mode):
                if snapshot:
                    try:
                        link_target = os.readlink(target)
                    except FileNotFoundError:
                        copy_replacement_mode = True
                        continue
                    except OSError as exc:
                        if exc.errno != errno.EINVAL:
                            raise
                        # A writer replaced the symlink after lstat.
                        copy_replacement_mode = True
                        continue
                    original.symlink_to(link_target, target_is_directory=target.is_dir())
                break
            if snapshot:
                try:
                    os.link(target, original)
                except FileNotFoundError:
                    # Rollback can move the target between stat and link.
                    if not backup_dir.is_dir():
                        raise
                    continue
                current = original.lstat()
            if copy_replacement_mode and stat.S_ISREG(current.st_mode):
                staged.chmod(stat.S_IMODE(current.st_mode))
            earlier = target.with_name(f"{_backup_prefix(target)}{current.st_ino}")
            previous = earlier / "staged"
            if previous.is_file() and not (earlier / "rename" / "pending").exists():
                # Keep install order independent of the mutable rollback snapshot.
                if (earlier / "failed").is_file():
                    previous = earlier / "predecessor"
                _link_backup(previous, backup_dir / "predecessor")
            if snapshot and (earlier / "failed").is_file():
                original.unlink()
                _link_backup(earlier / "original", original)
            break
        else:
            if snapshot:
                displaced = _displaced_output(target)
                if displaced is not None:
                    _link_backup(displaced, original)
        # Keep the rename in its own directory so its mtime records when the
        # pending name was consumed, even before this writer can publish.
        rename = backup_dir / "rename"
        rename.mkdir()
        staged.rename(rename / "pending")
    return original


def _discard_backup(target: Path, directory: Path) -> None:
    with _lock_backups(directory.parent):
        if (directory / "failed").is_file():
            installed = (directory / "staged").lstat()
            for entry in _backup_directories(target, _backup_prefix(target)):
                if entry == directory:
                    continue
                moved = _output_stat(entry / "rename" / "detached")
                if moved is not None and os.path.samestat(moved, installed):
                    # The other rollback may outlive this writer's backup.
                    failure = entry / "detached-failure"
                    failure.mkdir(exist_ok=True)
                    _link_backup(directory / "original", failure / "original")
        rename = directory / "rename"
        if rename.is_dir():
            (rename / "pending").unlink(missing_ok=True)
            (rename / "detached").unlink(missing_ok=True)
            rename.rmdir()
        recovery = directory / "recovery"
        if recovery.is_dir():
            (recovery / "original").unlink(missing_ok=True)
            (recovery / "previous").unlink(missing_ok=True)
            recovery.rmdir()
        order = directory / "order"
        if order.is_dir():
            for marker in order.iterdir():
                marker.unlink(missing_ok=True)
            order.rmdir()
        failure = directory / "detached-failure"
        if failure.is_dir():
            (failure / "original").unlink(missing_ok=True)
            failure.rmdir()
        for name in (
            "original",
            "staged",
            "predecessor",
            "observed",
            "failed",
            "committed",
            "superseded",
            "retained-recovery",
            "displaced",
            "installed-at",
        ):
            (directory / name).unlink(missing_ok=True)
        directory.rmdir()


def _link_backup(original: Path, backup: Path) -> None:
    try:
        os.link(original, backup, follow_symlinks=False)
    except FileNotFoundError:
        if original.exists() or original.is_symlink():
            raise


def _replace_backup(source: Path, backup: Path, replacement: Path) -> None:
    try:
        _link_backup(source, replacement)
        if replacement.exists() or replacement.is_symlink():
            os.replace(replacement, backup)
        else:
            backup.unlink(missing_ok=True)
    finally:
        replacement.unlink(missing_ok=True)


def _predecessor_backups(directory: Path, prefix: str) -> Iterator[Path]:
    """Follow the in-flight installs that preceded this one."""
    while directory.is_dir():
        previous = _output_stat(directory / "predecessor")
        if previous is None:
            break
        directory = directory.with_name(f"{prefix}{previous.st_ino}")
        yield directory


def _is_newer_install(info: os.stat_result | None, directory: Path, prefix: str) -> bool:
    if info is None:
        return False
    other = directory.with_name(f"{prefix}{info.st_ino}")
    return directory in _predecessor_backups(other, prefix)


def _install_timestamp(directory: Path, inode: int | None = None) -> int | None:
    marker = directory / "installed-at" if inode is None else directory / "order" / str(inode)
    info = _output_stat(marker)
    return None if info is None else info.st_mtime_ns


def _publish_committed_success(
    target: Path,
    current: os.stat_result,
    directory: Path,
    prefix: str,
    cleanup: ExitStack,
) -> bool:
    """Replace an older committed report with this later successful install."""
    candidate_time = _install_timestamp(directory)
    if candidate_time is None:
        return False
    owner = target.with_name(f"{prefix}{current.st_ino}")
    previous_time = _install_timestamp(directory, current.st_ino)
    if previous_time is None:
        previous = _output_stat(owner / "staged")
        if previous is None or not os.path.samestat(previous, current):
            return False
        previous_time = _install_timestamp(owner)
    if previous_time is None or candidate_time <= previous_time:
        return False
    _restore_output(target, current, directory / "staged", cleanup)
    return True


def _is_later_install(left: Path, right: Path) -> bool:
    left_time, right_time = _install_timestamp(left), _install_timestamp(right)
    return left_time is not None and right_time is not None and left_time > right_time


def _backup_directories(target: Path, prefix: str) -> Iterator[Path]:
    for entry in target.parent.glob(f"{escape(prefix)}*"):
        if entry.name[len(prefix) :].isdigit() and not entry.is_symlink() and entry.is_dir():
            yield entry


def _displaced_output(target: Path) -> Path | None:
    """Find the output to snapshot while a rollback has emptied the slot."""
    prefix = _backup_prefix(target)
    displaced = []
    for directory in _backup_directories(target, prefix):
        detached = directory / "rename" / "detached"
        info = _output_stat(detached)
        if info is not None:
            displaced.append((detached.parent.stat().st_mtime_ns, detached, info.st_ino))
    if not displaced:
        return None
    _, detached, inode = max(displaced)
    return _detached_snapshot(target, detached, inode)


def _detached_snapshot(target: Path, detached: Path, inode: int) -> Path:
    failure = detached.parent.parent / "detached-failure"
    if failure.is_dir():
        return failure / "original"
    owner = target.with_name(f"{_backup_prefix(target)}{inode}")
    # A failed writer's snapshot is the surviving output, whether it was
    # moved aside by its own rollback or by another writer's rollback.
    return owner / "original" if (owner / "failed").is_file() else detached


def _unpublished_install(directory: Path) -> bool:
    return (directory / "staged").is_file() and not any(
        (directory / name).exists()
        for name in ("rename/pending", "failed", "committed", "superseded")
    )


def _record_retained_recovery(target: Path, snapshot: Path) -> None:
    """Remember a restored snapshot for unpublished installs held by other rollbacks."""
    saved = _output_stat(snapshot)
    if saved is None:
        return
    prefix = _backup_prefix(target)
    for directory in _backup_directories(target, prefix):
        detached = _output_stat(directory / "rename" / "detached")
        if detached is None:
            continue
        owner = target.with_name(f"{prefix}{detached.st_ino}")
        if _unpublished_install(owner):
            original = _output_stat(owner / "original")
            if original is not None and os.path.samestat(original, saved):
                _replace_backup(snapshot, owner / "retained-recovery", owner / "replacement")


def _recover_detached_install(
    target: Path,
    current: os.stat_result | None,
    directory: Path,
    prefix: str,
    cleanup: ExitStack,
) -> None:
    """Publish a detached winner over an older install brought back by rollback."""
    predecessors = set(_predecessor_backups(directory, prefix))
    if not predecessors:
        return
    detached = {
        target.with_name(f"{prefix}{info.st_ino}")
        for entry in _backup_directories(target, prefix)
        if (info := _output_stat(entry / "rename" / "detached")) is not None
    }
    source = directory / "staged"
    if current is None:
        if directory in detached and predecessors & detached:
            with suppress(FileExistsError):
                _link_backup(source, target)
    elif target.with_name(f"{prefix}{current.st_ino}") in predecessors and (
        directory in detached or (directory / "displaced").is_file()
    ):
        _restore_output(target, current, source, cleanup)


def _observe_install(target: Path) -> None:
    """Fill in the predecessor when a rename happened after staging."""
    current = _output_stat(target)
    if current is None:
        return
    prefix = _backup_prefix(target)
    directory = target.with_name(f"{prefix}{current.st_ino}")
    observed = directory / "observed"
    if not _unpublished_install(directory) or observed.is_file():
        return

    # A consumed pending name proves that the other rename has run. The
    # current owner comes after those installs unless it has been restored.
    chains = {
        entry: set(_predecessor_backups(entry, prefix))
        for entry in _backup_directories(target, prefix)
        if entry != directory and _unpublished_install(entry)
    }
    earlier = {entry for entry, chain in chains.items() if directory not in chain}
    latest = earlier.difference(*(chains[entry] for entry in earlier))
    owner = _output_stat(target)
    if owner is None or not os.path.samestat(owner, current):
        return
    if len(latest) > 1:
        # Several renames can finish before any writer observes the destination.
        # Recover the missing links from their rename directories.
        order = sorted(((entry / "rename").stat().st_mtime_ns, entry) for entry in earlier)
        if len({stamp for stamp, _ in order}) == len(order):
            positions = {entry: index for index, (_, entry) in enumerate(order)}
            if all(
                positions[previous] < index
                for index, (_, entry) in enumerate(order)
                for previous in chains[entry] & earlier
            ):
                for (_, predecessor), (_, successor) in zip(order, order[1:]):
                    _replace_backup(
                        predecessor / "staged", successor / "predecessor", directory / "replacement"
                    )
                latest = {order[-1][1]}
    if len(latest) == 1:
        (predecessor,) = latest
        _replace_backup(
            predecessor / "staged", directory / "predecessor", directory / "replacement"
        )
    # A subsequent rollback may put this inode back at the destination.
    observed.touch()


def _rebase_backups(
    target: Path,
    installed: os.stat_result,
    original: Path,
    cleanup: ExitStack,
    *,
    committed: bool = False,
) -> None:
    """Update concurrent writers' rollback snapshots after commit or failure."""
    prefix = _backup_prefix(target)
    directory = original.parent
    replacement = directory / "replacement"
    with _lock_backups(target.parent):
        _observe_install(target)
        current = _output_stat(target)
        owns_target = current is not None and os.path.samestat(current, installed)
        predecessor = None
        if committed:
            (directory / "committed").touch()
            if (directory / "superseded").is_file():
                return
            source = directory / "staged"
            if not owns_target:
                if current is not None and _publish_committed_success(
                    target, current, directory, prefix, cleanup
                ):
                    current = _output_stat(target)
                    owns_target = current is not None and os.path.samestat(current, installed)
                # A rollback can finish before this writer publishes. Recover only
                # over a snapshot that rollback restored, or into its empty slot.
                if not owns_target:
                    recovery = directory / "recovery"
                    retained = directory / "retained-recovery"
                    if recovery.is_dir() or (
                        current is not None and _output_stat(retained) is not None
                    ):
                        if current is None:
                            saved = _output_stat(recovery / "original")
                            if not _is_newer_install(saved, directory, prefix):
                                with suppress(FileExistsError):
                                    _link_backup(source, target)
                        else:
                            for path in (recovery / "original", recovery / "previous", retained):
                                saved = _output_stat(path)
                                if saved is not None and os.path.samestat(current, saved):
                                    if not _is_newer_install(saved, directory, prefix):
                                        _restore_output(target, saved, source, cleanup)
                                    break
                    else:
                        _recover_detached_install(target, current, directory, prefix, cleanup)
                    current = _output_stat(target)
                    if current is None:
                        # An in-flight rollback still needs this commit even when the
                        # install-order guard prevents restoring into the empty slot.
                        if _displaced_output(target) is None:
                            return
                    elif not os.path.samestat(current, installed):
                        owner = target.with_name(f"{prefix}{current.st_ino}")
                        # An unfinished writer can still need this commit for rollback.
                        if not (owner / "staged").is_file() or (owner / "committed").is_file():
                            return
                for earlier in _predecessor_backups(directory, prefix):
                    if (earlier / "staged").is_file():
                        (earlier / "superseded").touch()
        else:
            if owns_target:
                previous_writer = next(_predecessor_backups(directory, prefix), None)
                if previous_writer is not None and _unpublished_install(previous_writer):
                    # The predecessor may have installed after our snapshot.
                    # Restore its inode so earlier writers cannot recover over it.
                    predecessor = previous_writer
                    _replace_backup(predecessor / "staged", original, replacement)
            (directory / "failed").touch()
            source = original
        for entry in _backup_directories(target, prefix):
            if entry == directory:
                continue
            if not committed:
                previous = _output_stat(entry / "predecessor")
                if previous is not None and os.path.samestat(previous, installed):
                    # Keep the install chain intact when this backup is discarded.
                    _replace_backup(directory / "predecessor", entry / "predecessor", replacement)
            if owns_target and _unpublished_install(entry):
                # The other rename already happened. Recheck ownership before
                # recording a later commit or a recoverable rollback.
                with suppress(OSError):
                    observed = _output_stat(target)
                    if observed is not None and os.path.samestat(observed, installed):
                        if committed:
                            # A rollback can have restored this older inode.
                            if not _is_newer_install(
                                _output_stat(entry / "staged"), directory, prefix
                            ) and not _is_later_install(entry, directory):
                                (entry / "superseded").touch()
                        else:
                            recovery = entry / "recovery"
                            recovery.mkdir(exist_ok=True)
                            _replace_backup(original, recovery / "original", replacement)
                            # An older rollback can restore the predecessor's
                            # snapshot while this rollback has left the slot empty.
                            if predecessor is not None and entry in _predecessor_backups(
                                predecessor, prefix
                            ):
                                _replace_backup(
                                    predecessor / "original", recovery / "previous", replacement
                                )
                            else:
                                (recovery / "previous").unlink(missing_ok=True)
            if not committed:
                for backup in (entry / "original", entry / "detached-failure" / "original"):
                    try:
                        saved = backup.lstat()
                    except (FileNotFoundError, NotADirectoryError, PermissionError):
                        continue
                    if os.path.samestat(saved, installed):
                        _replace_backup(source, backup, replacement)
            else:
                for backup in (entry / "original", entry / "detached-failure" / "original"):
                    with suppress(OSError):
                        if backup.parent.is_dir() and (
                            owns_target
                            or not _is_newer_install(_output_stat(backup), directory, prefix)
                        ):
                            _replace_backup(source, backup, replacement)


def paths_same_file(left: str | Path, right: str | Path) -> bool:
    """True when two paths name the same file, through links or directly.

    ``os.path.samefile`` covers symlinks and hard links when both paths
    exist. When it cannot answer (a path is missing), the resolved names
    are compared instead. Mirrors the ``_same_path`` checks in
    ``select``/``synth``.
    """
    left_path, right_path = Path(left), Path(right)
    try:
        return os.path.samefile(left_path, right_path)
    except OSError:
        pass
    try:
        return left_path.resolve() == right_path.resolve()
    except (OSError, RuntimeError):
        return left_path.absolute() == right_path.absolute()


def write_run_junit(path: str | Path, result: RunResult) -> None:
    """Write one ``<testsuite>`` for a single run."""
    write_junit_xml(path, [result])


def write_compare_junit(path: str | Path, comparison: Comparison) -> None:
    """Write baseline and candidate suites, with regression notes on the candidate.

    A note is added only when the paired outcome is a loss and the candidate
    case still passed. See the module docstring for the exact text.
    """
    atomic_write_text(path, render_compare_junit(comparison))


def render_compare_junit(comparison: Comparison) -> str:
    """Render the baseline and candidate suites as one JUnit document."""
    notes = {}
    for row in comparison.per_case:
        if row.outcome == "loss" and row.candidate_passed:
            baseline, candidate = _fmt_pair(row.baseline_score, row.candidate_score)
            notes[row.case_id] = f"regressed: baseline {baseline} -> candidate {candidate}"
    return render_junit_xml(
        [comparison.baseline, comparison.candidate],
        regression_notes=notes,
        candidate=comparison.candidate,
    )


def write_junit_xml(
    path: str | Path,
    runs: Sequence[RunResult],
    *,
    regression_notes: Mapping[str, str] | None = None,
    candidate: RunResult | None = None,
) -> None:
    """Write ``runs`` as JUnit XML, creating parent directories.

    ``regression_notes`` maps a case id to a ``<system-out>`` string. The
    notes are applied only to the ``candidate`` object, compared by identity,
    so a baseline case with the same id is left alone.
    """
    text = render_junit_xml(runs, regression_notes=regression_notes, candidate=candidate)
    atomic_write_text(path, text)


def render_junit_xml(
    runs: Sequence[RunResult],
    *,
    regression_notes: Mapping[str, str] | None = None,
    candidate: RunResult | None = None,
) -> str:
    """Return the JUnit document described in the module docstring."""
    notes = {} if regression_notes is None else regression_notes
    root = Element("testsuites")
    for run in runs:
        applied = notes if run is candidate else {}
        root.append(_suite_element(run, applied))
    return _serialize(root)


def format_score(value: float) -> str:
    """Format a score the way failure text and annotations print it."""
    return _format_score(value)


def failing_assertion(result: CaseResult) -> str:
    """Name the first failing score detail, or the case error, or a fallback.

    Exact kinds fail below ``0.999``. Other kinds fail below ``0.5``. The
    caller decides that the case failed. See the module docstring.
    """
    detail = _first_failing_detail(result)
    if detail is not None:
        return detail
    if result.error:
        return result.error
    return "no assertion detail"


def failure_message(result: CaseResult) -> str:
    """Failure text for a case that did not pass.

    The caller decides that the case failed. This function only names the
    score and the first failing detail. See the module docstring.
    """
    return f"score={format_score(result.score)}; {failing_assertion(result)}"


def _first_failing_detail(result: CaseResult) -> str | None:
    for kind, value in result.scores.items():
        if _kind_failed(kind, value):
            return f"{kind}={_format_score(value)}"
    return None


def _kind_failed(kind: str, value: float) -> bool:
    if kind in EXACT_KINDS:
        return value < EXACT_PASS_FLOOR
    return value < GRADED_MEAN_FLOOR


def _format_score(value: float) -> str:
    if not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    return f"{value:.6f}"


def _seconds(latency_ms: float) -> float:
    """Convert milliseconds to seconds, normalizing negative and non-finite times."""
    if latency_ms <= 0:
        return 0.0
    try:
        # An integer divisor keeps integer milliseconds exact until after division.
        seconds = latency_ms / 1000
    except OverflowError:
        return 0.0
    return seconds if math.isfinite(seconds) else 0.0


def _xml_text(value: object) -> str:
    return _ILLEGAL_XML.sub("", str(value))


def _suite_element(run: RunResult, notes: Mapping[str, str]) -> Element:
    failures = sum(1 for result in run.results if not result.passed)
    case_times = [_seconds(result.latency_ms) for result in run.results]
    # Keep integer and float latencies exact until after summing and
    # converting units. Tiny positive floats can add up even when their
    # individual times underflow. Out-of-range integer times are clamped.
    total_ms = Fraction()
    for result, seconds in zip(run.results, case_times, strict=True):
        latency = result.latency_ms
        if seconds > 0.0 or 0.0 < latency < 1.0:
            total_ms += Fraction(latency)
    try:
        total_time = float(total_ms / 1000)
    except OverflowError:
        total_time = 0.0
    suite = Element(
        "testsuite",
        {
            "name": _xml_text(run.config_name),
            "tests": str(len(run.results)),
            "failures": str(failures),
            "errors": "0",
            "time": f"{total_time:.6f}",
        },
    )
    for result, seconds in zip(run.results, case_times, strict=True):
        suite.append(_case_element(run, result, notes.get(result.case_id), seconds))
    return suite


def _case_element(run: RunResult, result: CaseResult, note: str | None, seconds: float) -> Element:
    case = Element(
        "testcase",
        {
            "classname": _xml_text(run.suite_name),
            "name": _xml_text(result.case_id),
            "time": f"{seconds:.6f}",
        },
    )
    if not result.passed:
        message = _xml_text(failure_message(result))
        failure = SubElement(case, "failure", {"message": message})
        failure.text = message
        output = _xml_text(result.output)
        if output:
            system_out = SubElement(case, "system-out")
            system_out.text = output
    elif note:
        system_out = SubElement(case, "system-out")
        system_out.text = _xml_text(note)
    return case


def _serialize(root: Element) -> str:
    indent(root, space="  ")
    buffer = BytesIO()
    ElementTree(root).write(buffer, encoding="utf-8", xml_declaration=True)
    text = buffer.getvalue().decode("utf-8")
    # ElementTree already wrote attribute CR as ``&#13;``. A raw CR left in
    # element text is user content (``indent`` inserts LF only). Rewriting it
    # here, rather than storing the entity on the element, avoids ElementTree
    # escaping the entity's ``&`` into ``&amp;#13;``.
    text = text.replace("\r", "&#13;")
    if not text.endswith("\n"):
        text += "\n"
    return text
