"""Daily SQLite backups kept by the server, and restoring a project database from a backup file.

The daily backup has its own slots (``sova.db.daily``, ``sova.db.daily.1``, ...), so it never rotates the
pre-migration ``sova.db.bak`` pair ``_run_migrations()`` keeps. Both use the SQLite Online Backup API
(``session._write_backup_sync``): a plain copy of the main file can miss pages still in the ``-wal`` sidecar.
PostgreSQL has neither: a non-SQLite database is reported and skipped.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from sova.db.session import (
    _SQLITE_SIDECAR_SUFFIXES,
    _get_database_url,
    _get_db_path_from_url,
    _migration_lock,
    _secure_db_file,
    _write_backup_sync,
    forget_migration_pending,
)
from sova.utils.logging import get_logger

log = get_logger(component="db.backup")

DAILY_BACKUP_SUFFIX = ".db.daily"
DAILY_BACKUP_INTERVAL_SECONDS = 24 * 60 * 60
PRE_RESTORE_SUFFIX = ".db.pre-restore"
# Earlier pre-restore copies kept beside the newest one (renamed with a timestamp), oldest pruned past this.
_KEPT_PRE_RESTORE_COPIES = 5
_SQLITE_HEADER = b"SQLite format 3\x00"


def _daily_slot(db_path: Path, index: int) -> Path:
    """Slot 0 is the newest daily backup (``sova.db.daily``), slot N the Nth older one (``sova.db.daily.N``)."""
    return db_path.with_suffix(DAILY_BACKUP_SUFFIX if index == 0 else f"{DAILY_BACKUP_SUFFIX}.{index}")


def daily_backups(db_path: Path) -> list[Path]:
    """The project's daily backups that exist, newest first."""
    newest = _daily_slot(db_path, 0)
    numbered = sorted(
        (int(path.name.rsplit(".", 1)[1]), path)
        for path in db_path.parent.glob(f"{newest.name}.*")
        if path.name.rsplit(".", 1)[1].isdigit()
    )
    return ([newest] if newest.exists() else []) + [path for _, path in numbered]


def write_daily_backup_sync(db_path: Path, generations: int) -> Path:
    """Write a new daily backup and keep *generations* of them; returns the new backup's path.

    The backup is written to a temporary name first and the slots rotate only after it succeeded, so a failed
    write (a full disk, a locked file) leaves every earlier generation in place. Slots at or past *generations*
    are removed afterwards, so lowering the setting drops the surplus at the next run.
    """
    if generations < 1:
        raise ValueError(f"generations must be at least 1, got {generations}")
    tmp = db_path.with_suffix(f"{DAILY_BACKUP_SUFFIX}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        _write_backup_sync(db_path, tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    for index in range(generations - 2, -1, -1):
        slot = _daily_slot(db_path, index)
        if slot.exists():
            slot.replace(_daily_slot(db_path, index + 1))
    newest = _daily_slot(db_path, 0)
    tmp.replace(newest)
    for path in daily_backups(db_path)[generations:]:
        path.unlink(missing_ok=True)
    return newest


def _backup_is_fresh(newest: Path) -> bool:
    """True when the newest daily backup is under a day old by its mtime (a restart must not back up again).

    A modification time in the future (the clock was set back) counts as stale, so a backup still happens.
    """
    try:
        age = time.time() - newest.stat().st_mtime
    except FileNotFoundError:
        return False
    return 0 <= age < DAILY_BACKUP_INTERVAL_SECONDS


async def run_daily_backup(project_dir: Path, generations: int) -> Path | None:
    """Back up *project_dir*'s SQLite database when its newest daily backup is a day old or missing.

    Returns the new backup's path, or None when nothing was written: a non-SQLite database, a missing or empty
    file, or a backup that is still fresh. The last-run time is the newest backup's mtime, not a stored date, so a
    restart loop backs up at most once a day and a server that was down for days backs up on its first pass. A
    failed write raises; the caller logs it and the next pass tries again, since no fresh backup exists.
    """
    url = _get_database_url(project_dir, create_dirs=False)
    db_path = _get_db_path_from_url(url)
    if db_path is None:
        log.info("daily_backup.skipped", project=str(project_dir), reason="not_sqlite")
        return None
    if not db_path.exists() or db_path.stat().st_size == 0:
        log.info("daily_backup.skipped", project=str(project_dir), reason="no_database")
        return None
    if _backup_is_fresh(_daily_slot(db_path, 0)):
        return None
    async with _migration_lock(url):
        backup = await asyncio.to_thread(write_daily_backup_sync, db_path, generations)
    log.info("daily_backup.written", project=str(project_dir), path=str(backup), generations=generations)
    return backup


class RestoreError(Exception):
    """A backup file that cannot be restored (missing, not SQLite, damaged, or the live database itself)."""


@dataclass(frozen=True)
class BackupInfo:
    """A validated backup file: its resolved path and the migration revision it was written at (None if unversioned)."""

    path: Path
    revision: str | None


def inspect_backup(source: Path) -> BackupInfo:
    """Resolve *source* (a symlink or relative path) and check it is a readable, intact SQLite database.

    A path outside the project is fine: backups may be kept anywhere. Opened read-only, so the check never
    changes the file. Raises ``RestoreError`` with a message for the user otherwise.
    """
    path = source.expanduser().resolve()
    if not path.is_file():
        raise RestoreError(f"{path} is not a regular file")
    try:
        with path.open("rb") as handle:
            header = handle.read(len(_SQLITE_HEADER))
    except OSError as exc:
        raise RestoreError(f"{path} cannot be read: {exc.strerror or exc}") from exc
    if header != _SQLITE_HEADER:
        raise RestoreError(f"{path} is not a SQLite database")
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)
        try:
            check = conn.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok":
                raise RestoreError(f"{path} failed SQLite's integrity check: {check[0] if check else 'no result'}")
            has_version = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'alembic_version'"
            ).fetchone()
            row = conn.execute("SELECT version_num FROM alembic_version").fetchone() if has_version else None
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise RestoreError(f"{path} cannot be opened as a SQLite database: {exc}") from exc
    return BackupInfo(path=path, revision=row[0] if row else None)


def classify_revision(revision: str | None) -> str:
    """Where a backup's migration revision sits against this code: ``head``, ``older``, ``newer`` or ``unversioned``.

    ``older`` is a revision this code's migrations know: the next server start upgrades the restored database.
    ``newer`` is one they do not, so the backup was written by newer code than this checkout, which cannot
    migrate it and may not read it.
    """
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    if revision is None:
        return "unversioned"
    script = ScriptDirectory.from_config(Config(str(Path(__file__).parent / "alembic.ini")))
    if revision == script.get_current_head():
        return "head"
    known = {rev.revision for rev in script.walk_revisions()}
    return "older" if revision in known else "newer"


def restore_backup_sync(db_path: Path, source: Path) -> Path | None:
    """Replace the live database at *db_path* with a copy of the validated backup *source*.

    The caller has made sure no server runs and holds the migration lock. Steps, in this order so a crash at any
    point leaves a usable file: copy the backup to a temporary file beside the database (through the Online Backup
    API, opened read-only, so *source* may even be the ``.db.pre-restore`` copy written next and is never
    changed); set an earlier ``sova.db.pre-restore`` aside under a timestamped name, so a second restore never
    loses the database the first one kept; keep the live database as ``sova.db.pre-restore`` (a byte copy, with
    its sidecars, when SQLite cannot read it); remove its ``-wal`` and ``-shm`` sidecars, so SQLite cannot replay a
    stale log onto the restored file; then ``os.replace`` the temporary file into place, and forget a pending
    migration recorded for the replaced database (``forget_migration_pending()``). Returns the pre-restore
    copy's path, or None when there was no live database to keep.
    """
    if source.resolve() == db_path.resolve():
        raise RestoreError(f"{source} is the live database; name a backup file instead")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".restore.tmp")
    tmp.unlink(missing_ok=True)
    try:
        _write_backup_sync(source, tmp, read_only_source=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        pre_restore: Path | None = None
        if db_path.exists() and db_path.stat().st_size > 0:
            pre_restore = db_path.with_suffix(PRE_RESTORE_SUFFIX)
            set_aside = _set_aside(pre_restore)
            try:
                _keep_live_database(db_path, pre_restore)
            except BaseException:
                _put_back(pre_restore, set_aside)
                raise
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)
        os.replace(tmp, db_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    # The swap is done: housekeeping from here on must not turn a completed restore into a reported failure,
    # which would invite a retry that overwrites the pre-restore copy with the restored database.
    # A migration that failed on the replaced database left its pending record: the restored data must be backed
    # up afresh before the next migration, not answered by the copy that attempt took (issue #1675).
    forget_migration_pending(db_path)
    try:
        _secure_db_file(db_path)
        if pre_restore is not None:
            _prune_set_aside(pre_restore)
    except OSError as exc:
        log.warning("restore.housekeeping_failed", path=str(db_path), error=str(exc), exc_info=True)
    return pre_restore


def _refuse_if_held(db_path: Path) -> None:
    """Raise ``RestoreError`` when another connection holds a write transaction on the live database.

    ``BEGIN EXCLUSIVE`` with no wait fails when a standalone agent is mid-write, whose connection would keep the
    replaced (unlinked) file and lose every write it makes after the swap. It cannot see an idle connection, so
    the CLI's server check and the advice to stop agents still apply. Any other error (a damaged file) is left to
    the pre-restore copy, which handles damaged databases.
    """
    conn = sqlite3.connect(db_path, timeout=0)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        conn.rollback()
    except sqlite3.OperationalError as exc:
        if (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise RestoreError(
                f"{db_path} is in use by another process (a running agent is writing to it). "
                "Stop any agent using it and retry."
            ) from exc
    except sqlite3.DatabaseError:
        pass
    finally:
        conn.close()


def _sidecars(path: Path) -> list[Path]:
    return [path.with_name(path.name + suffix) for suffix in _SQLITE_SIDECAR_SUFFIXES]


def _set_aside(pre_restore: Path) -> Path | None:
    """Rename an existing *pre_restore* copy, and its sidecars, to a timestamped name beside it.

    A user who restores the wrong backup and then restores another must not lose the database the first restore
    kept. Any stray sidecar is moved with it, so SQLite never replays one onto the next pre-restore copy.
    Returns the new name, or None when there was no copy to move (``_put_back`` undoes the move).
    """
    if not pre_restore.exists():
        for sidecar in _sidecars(pre_restore):
            sidecar.unlink(missing_ok=True)
        return None
    stamp = datetime.fromtimestamp(pre_restore.stat().st_mtime, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = pre_restore.with_name(f"{pre_restore.name}.{stamp}")
    counter = 1
    while target.exists():
        target = pre_restore.with_name(f"{pre_restore.name}.{stamp}-{counter}")
        counter += 1
    pre_restore.rename(target)
    for sidecar, moved in zip(_sidecars(pre_restore), _sidecars(target), strict=True):
        if sidecar.exists():
            sidecar.rename(moved)
    log.info("restore.pre_restore_kept", path=str(target))
    return target


def _put_back(pre_restore: Path, set_aside: Path | None) -> None:
    """Undo ``_set_aside`` after the new pre-restore copy failed, so ``sova.db.pre-restore`` is the copy it was.

    Whatever the failed copy left under the live name (a partial file, a sidecar) goes first.
    """
    if set_aside is None:
        return
    for leftover in (pre_restore, *_sidecars(pre_restore)):
        leftover.unlink(missing_ok=True)
    set_aside.rename(pre_restore)
    for sidecar, moved in zip(_sidecars(pre_restore), _sidecars(set_aside), strict=True):
        if moved.exists():
            moved.rename(sidecar)


def _prune_set_aside(pre_restore: Path) -> None:
    """Keep the newest ``_KEPT_PRE_RESTORE_COPIES`` timestamped copies beside *pre_restore*, with their sidecars.

    Every restore keeps another full copy of a database that holds secrets, so they are capped, not kept forever.
    """
    pattern = re.compile(rf"^{re.escape(pre_restore.name)}\.\d{{8}}T\d{{6}}Z(-\d+)?$")
    copies = sorted((path for path in pre_restore.parent.iterdir() if pattern.match(path.name)), reverse=True)
    for stale in copies[_KEPT_PRE_RESTORE_COPIES:]:
        for path in (stale, *_sidecars(stale)):
            path.unlink(missing_ok=True)
        log.info("restore.pre_restore_pruned", path=str(stale))


def _copy_private(src: Path, dest: Path) -> None:
    """Byte-copy *src* to *dest*, created at 0600 before any byte lands in it, since the content holds secrets."""
    fd = os.open(dest, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as out, src.open("rb") as handle:
        shutil.copyfileobj(handle, out)


def _keep_live_database(db_path: Path, pre_restore: Path) -> None:
    """Copy the live database to *pre_restore*, byte for byte when SQLite says it is not a readable database.

    A damaged database is the usual reason to restore, and the Online Backup API refuses one ("file is not a
    database", ``SQLITE_NOTADB``, or "database disk image is malformed", ``SQLITE_CORRUPT``, which a truncated file
    reports), so only those cases fall back to a plain copy at 0600: it keeps the damaged
    bytes for inspection rather than blocking the restore that replaces them. The ``-wal`` and ``-shm`` sidecars
    are kept too (as ``sova.db.pre-restore-wal`` and ``-shm``, where SQLite looks for them), since the caller
    deletes the live ones next and committed transactions may still be in the log. They are copied before SQLite
    first opens the file, because a failed open can discard a log it cannot use, under a holding name SQLite never
    reads, and renamed into place only for the byte copy (the Online Backup API's copy already holds the log's
    pages). Any other SQLite error (the database is locked, a disk I/O error) is raised, so the restore aborts with
    the live database untouched.
    """
    held: list[tuple[Path, Path]] = []
    for sidecar, kept in zip(_sidecars(db_path), _sidecars(pre_restore), strict=True):
        if sidecar.exists():
            holding = kept.with_name(kept.name + ".held")
            _copy_private(sidecar, holding)
            held.append((holding, kept))
    try:
        # After the sidecars are held: opening a damaged file can discard a log SQLite cannot use.
        _refuse_if_held(db_path)
        try:
            _write_backup_sync(db_path, pre_restore)
        except sqlite3.DatabaseError as exc:
            code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF
            if code not in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT):
                pre_restore.unlink(missing_ok=True)
                raise
            log.warning("restore.pre_restore_raw_copy", path=str(db_path))
            _copy_private(db_path, pre_restore)
            for holding, kept in held:
                holding.replace(kept)
    finally:
        for holding, _ in held:
            holding.unlink(missing_ok=True)


async def restore_backup(project_dir: Path, source: Path) -> Path | None:
    """Restore *project_dir*'s SQLite database from *source* under the migration lock (see ``restore_backup_sync``)."""
    url = _get_database_url(project_dir, create_dirs=False)
    db_path = _get_db_path_from_url(url)
    if db_path is None:
        raise RestoreError("Restore is only supported for SQLite; this project's database uses a different backend.")
    async with _migration_lock(url):
        return await asyncio.to_thread(restore_backup_sync, db_path, source)
