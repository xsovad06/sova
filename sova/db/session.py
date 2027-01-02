"""Async database session factory for SOVA.

Supports multi-project mode with per-project DB sessions.
Uses Alembic migrations for schema changes (not create_all).
Backs up SQLite databases before migrations apply DDL (not on every restart).
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

from sqlalchemy import Connection, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from sova.db.models import Base
from sova.utils.logging import get_logger

_engine = None
_session_factory = None
_engines: dict[str, tuple] = {}

_DB_FILENAME = "sova.db"
# A project's state directory, where its SQLite database lives.
_PROJECT_STATE_DIR = ".claude"
log = get_logger(component="db.session")
_init_locks: dict[str, asyncio.Lock] = {}

_LOCK_POLL_INTERVAL_S = 0.5
_LOCK_WARN_AFTER_S = 5.0
_LOCK_TIMEOUT_S = 120.0


def _get_init_lock(url: str) -> asyncio.Lock:
    """Lazily create a per-URL init lock (must be called inside a running event loop).

    Per URL, not global: one project's migration can hold the cross-process flock for tens of seconds and must not stall
    ``init_db_for_project()`` for another.
    """
    lock = _init_locks.get(url)
    if lock is None:
        lock = asyncio.Lock()
        _init_locks[url] = lock
    return lock


# Alembic config attribute carrying the project's `.claude/` to migration 044 (shared by name, never retyped).
MEMORIES_EXPORT_DIR_ATTRIBUTE = "memories_export_dir"


class ProjectNotResolvedError(RuntimeError):
    """No project names the database to open: no argument, context, earlier ``init_db()`` or ``SOVA_DATABASE_URL``.

    Opening the home-directory default (``~/.config/sova/sova.db``) instead would silently mix rows of unrelated
    projects in one file. A dashboard route turns this into a 404.
    """


# The pre-migration restore point ``_run_migrations()`` keeps (``sova.db.bak`` and ``sova.db.bak.1``), and the
# separate slots ``sova db backup`` writes, so a manual backup never rotates a pre-migration copy out.
PRE_MIGRATION_BACKUP_SUFFIX = ".db.bak"
MANUAL_BACKUP_SUFFIX = ".db.manual"
# Appended to the database's name (``sova.db.migrate.pending``): the stored revision of a migration that started
# and has not finished, so only a retry of that failed attempt reuses the copy taken before it.
MIGRATION_PENDING_SUFFIX = ".migrate.pending"


class UnknownRevisionError(RuntimeError):
    """The database's stored migration revision is one this code's migrations do not know.

    A newer SOVA migrated the database; this checkout can neither upgrade nor downgrade it. Raised before any
    backup is written, so a pre-migration slot is never filled with a copy this code cannot use.
    """


def _get_database_url(project_dir: Path | None = None, *, create_dirs: bool = True) -> str:
    """Resolve the database URL: ``SOVA_DATABASE_URL``, the project's ``.claude`` file, then the default location.

    The default location is named for read-only diagnostics only: ``init_db()`` and ``get_session()`` refuse to open it
    (``ProjectNotResolvedError``). ``create_dirs=False`` is for a read-only caller (``sova db status``, ``backup``),
    which must not create ``.claude/`` in a directory it only looks at.
    """
    env_url = os.environ.get("SOVA_DATABASE_URL")
    if env_url:
        if env_url.startswith("postgresql://"):
            return env_url.replace("postgresql://", "postgresql+asyncpg://", 1)
        return env_url

    if project_dir:
        if not isinstance(project_dir, Path):
            raise TypeError(f"project_dir must be a Path, got {type(project_dir).__name__}")
        db_path = project_dir / _PROJECT_STATE_DIR / _DB_FILENAME
    else:
        db_path = Path.home() / ".config" / "sova" / _DB_FILENAME

    if create_dirs:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path}"


# Word, not "***": render_as_string percent-encodes a query value, so "***" would print as "%2A%2A%2A".
_REDACTED = "redacted"
# Substrings of a URL query key whose value is a credential (password, passwd, pwd, sslpassword, auth_token,
# api_key, credentials, ...). A non-secret key they also match (sslkey, a file path) is masked harmlessly.
_SECRET_QUERY_MARKERS = ("pass", "pwd", "secret", "token", "key", "auth", "cred")
_UNPARSEABLE_URL = "<unparseable database URL>"


def redact_database_url(url: str) -> str:
    """Render a database URL for a log line or an error message, with its password hidden.

    A URL without a password (SQLite, a trust-authenticated PostgreSQL) comes back unchanged, and a
    URL that does not parse is replaced by a placeholder, since its text may still hold a password.
    A bare file path (no scheme and no userinfo) holds no credentials and is returned as is.
    """
    if "://" not in url and "@" not in url:
        return url
    # make_url ends the password at its first "@", so with an unencoded "@" in the password the rest of
    # it would render as part of the host. A second "@" before the query cannot be split safely.
    if url.partition("://")[2].split("?", 1)[0].count("@") > 1:
        return _UNPARSEABLE_URL
    try:
        parsed = make_url(url)
        # The host group of make_url's regex accepts "@", so a password holding "@" after a "?" or "/" parses
        # with the rest of the password as part of the host and would render unmasked.
        if parsed.host is not None and "@" in parsed.host:
            return _UNPARSEABLE_URL
        # hide_password masks only the userinfo password; a driver also takes one as a query argument
        # (`?password=...`), so a credential-bearing query value is masked the same way.
        masked_query = {
            key: (_REDACTED if any(marker in key.lower() for marker in _SECRET_QUERY_MARKERS) else value)
            for key, value in parsed.query.items()
        }
        return parsed.set(query=masked_query).render_as_string(hide_password=True)
    except (ArgumentError, ValueError):
        return _UNPARSEABLE_URL


def _get_db_path_from_url(url: str) -> Path | None:
    """Extract the file path from a SQLite URL, or None for non-SQLite/in-memory."""
    if not url.startswith("sqlite"):
        return None
    path_str = url.split("///", 1)[-1] if "///" in url else None
    if not path_str:
        return None
    path_str = path_str.split("?", 1)[0]
    if path_str == ":memory:" or "mode=memory" in url:
        return None
    return Path(path_str)


def database_exists(project_dir: Path) -> bool:
    """False for a SQLite file that is not there yet, which ``get_session()`` would create and migrate."""
    db_path = _get_db_path_from_url(_get_database_url(project_dir, create_dirs=False))
    return db_path is None or db_path.exists()


_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm")


def _secure_db_file(db_path: Path) -> None:
    """Restrict a SQLite database file, and any active WAL/SHM sidecar, to owner read/write only.

    It holds secrets (``project_settings``), so access must not depend on the umask. SQLite gives a sidecar the main
    file's permissions at the time it creates it, so one older than this call can still be readable by others. Called
    once per file creation, never per ``get_session()``. A failed chmod is raised, not logged and ignored: the callers
    would go on as if the file were secured.
    """
    paths = (db_path, *(db_path.with_name(db_path.name + suffix) for suffix in _SQLITE_SIDECAR_SUFFIXES))
    for path in paths:
        if not path.exists():
            continue
        try:
            os.chmod(path, 0o600)
        except OSError:
            log.exception("db.chmod_failed", path=str(path))
            raise


def _ensure_db_file_secured_before_open(db_path: Path) -> None:
    """Secure a SQLite database file before any engine connects to it.

    SQLite creates a file with the umask's permissions, and it would keep them until the migrations are done. A missing
    file is pre-created at 0600, so SQLite's own open() reuses it and there is no exposed moment; one created
    concurrently is treated as an existing file.
    """
    if db_path.exists():
        _secure_db_file(db_path)
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(db_path, os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        _secure_db_file(db_path)


def _backup_db_sync(db_path: Path, *, backup_suffix: str = PRE_MIGRATION_BACKUP_SUFFIX) -> Path:
    """Write a WAL-consistent backup, keeping one prior generation.

    Goes through the SQLite Online Backup API: a plain copy of the main file can miss pages still in the ``-wal`` file.
    An existing backup first moves to ``<backup_suffix>.1``, so a complete one survives a crash during the write. A
    caller with another backup to keep (``sova db backup``) passes its own suffix, or it would push out the
    pre-migration one.
    """
    backup = db_path.with_suffix(backup_suffix)
    previous = db_path.with_suffix(f"{backup_suffix}.1")
    if backup.exists():
        backup.replace(previous)
    _write_backup_sync(db_path, backup)
    return backup


def _write_backup_sync(db_path: Path, dest_path: Path, *, read_only_source: bool = False) -> None:
    """Copy *db_path* into *dest_path* through the SQLite Online Backup API, the destination at 0600.

    *read_only_source* opens the source with ``mode=ro``, so copying a backup file never checkpoints a stray ``-wal``
    into it. The destination is created at 0600 before SQLite opens it, so its secrets are never in a file others can
    read; one that already exists is chmod'ed and overwritten.
    """
    try:
        os.close(os.open(dest_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        os.chmod(dest_path, 0o600)

    if read_only_source:
        source = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    else:
        source = sqlite3.connect(str(db_path), timeout=30)
    try:
        dest = sqlite3.connect(str(dest_path), timeout=30)
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()


async def _backup_db(url: str, *, backup_suffix: str = PRE_MIGRATION_BACKUP_SUFFIX) -> Path | None:
    """Back up a SQLite database before migrations (or other destructive writes) apply."""
    db_path = _get_db_path_from_url(url)
    if db_path is None or not db_path.exists() or db_path.stat().st_size == 0:
        return None
    # The copy holds the same secrets as the live database.
    backup = await asyncio.to_thread(_backup_db_sync, db_path, backup_suffix=backup_suffix)
    _secure_db_file(backup)
    return backup


def _pre_migration_slot_at(db_path: Path, revision: str) -> Path | None:
    """The pre-migration slot (``sova.db.bak``, then ``.bak.1``) holding a copy taken at *revision*, if any.

    The revision is read from the backup itself (``inspect_backup()``), not from a sidecar record, so a slot
    someone copied over or restored from is judged by what it holds. An unreadable or damaged slot never matches.
    """
    from sova.db.backup import RestoreError, inspect_backup

    newest = db_path.with_suffix(PRE_MIGRATION_BACKUP_SUFFIX)
    for slot in (newest, db_path.with_suffix(f"{PRE_MIGRATION_BACKUP_SUFFIX}.1")):
        if not slot.exists():
            continue
        try:
            if inspect_backup(slot).revision == revision:
                return slot
        except RestoreError:
            log.warning("db.pre_migration_backup_unreadable", path=str(slot), exc_info=True)
    return None


def _migration_pending_path(db_path: Path) -> Path:
    return db_path.with_name(db_path.name + MIGRATION_PENDING_SUFFIX)


def _database_identity(db_path: Path) -> str | None:
    """The file identity (device and inode) of the database at *db_path*, or None when it cannot be read.

    A database replaced by another file (``sova db restore``, a backup moved into place) has a new identity, so a
    pending record written for the file it replaced no longer matches it.
    """
    try:
        st = db_path.stat()
    except OSError:
        return None
    return f"{st.st_dev}:{st.st_ino}"


def _pending_migration_revision(db_path: Path) -> str | None:
    """The stored revision of a migration that started on this database file and never finished, else None.

    The record holds the revision and the identity of the database file it was written for. A record written for
    another file (the database was replaced since), or one without an identity, is not this database's.
    """
    from sova.utils.files import read_text_or_none

    text = read_text_or_none(_migration_pending_path(db_path))
    if text is None:
        return None
    revision, _, identity = text.strip().partition("\n")
    identity = identity.strip()
    if not revision.strip() or not identity or identity != _database_identity(db_path):
        return None
    return revision.strip()


def _mark_migration_pending(db_path: Path, revision: str) -> None:
    identity = _database_identity(db_path)
    if identity is None:
        return
    try:
        _migration_pending_path(db_path).write_text(f"{revision}\n{identity}\n", encoding="utf-8")
    except OSError:
        # Non-fatal: without the record a retry takes a fresh backup instead of reusing this one.
        log.warning("db.migration_pending_unwritable", path=str(db_path), exc_info=True)


def forget_migration_pending(db_path: Path) -> None:
    """Remove *db_path*'s pending-migration record, so the next migration backs the database up afresh."""
    try:
        _migration_pending_path(db_path).unlink(missing_ok=True)
    except OSError:
        log.warning("db.migration_pending_unremovable", path=str(db_path), exc_info=True)


def _clear_migration_pending(url: str) -> None:
    """Forget a pending migration: the database now runs at this code's head, after an upgrade or a rollback."""
    db_path = _get_db_path_from_url(url)
    if db_path is not None:
        forget_migration_pending(db_path)


async def _pre_migration_backup(url: str, revision: str | None) -> Path | None:
    """Back up before migrations run, unless this is a retry of a failed migration from *revision*.

    Retries would otherwise rotate the clean copy out and keep copies of what the failed attempts left behind. While
    ``sova.db.migrate.pending`` names the revision the unfinished attempt started from and a slot holds a copy at it,
    nothing is written, even when the database now stands at a later revision. The record is bound to its database file
    and removed at head and by ``sova db restore``, so a database that returns to *revision* later is backed up afresh.
    A release older than the record cannot remove it: rows it writes at *revision* are then missing from the reused
    copy.

    An unversioned database (*revision* None) is always backed up. None for a non-SQLite database or an empty file.
    """
    db_path = _get_db_path_from_url(url)
    if db_path is None:
        return None
    pending = await asyncio.to_thread(_pending_migration_revision, db_path) if revision is not None else None
    if pending is not None:
        # The unfinished attempt may have applied some of its steps, so *revision* can be past *pending*: the copy
        # at *pending* is still the clean one, and the record stays at it until the database reaches head.
        kept = await asyncio.to_thread(_pre_migration_slot_at, db_path, pending)
        if kept is not None:
            log.info("db.pre_migration_backup_kept", path=str(kept), revision=revision, pending_revision=pending)
            return kept
    backup = await _backup_db(url)
    if backup is not None:
        log.info("db.pre_migration_backup_written", path=str(backup), revision=revision)
    if revision is not None:
        await asyncio.to_thread(_mark_migration_pending, db_path, revision)
    return backup


def _refuse_unknown_revision(url: str, revision: str, head: str | None, project_dir: Path | None = None) -> None:
    """Raise ``UnknownRevisionError`` when this code's migrations do not know *revision*.

    Alembic would fail with a bare "Can't locate revision", after a backup had already rotated a slot, so this runs
    first and names both revisions and the way back. The restore command names its project, since ``sova db restore``
    otherwise picks the database of the directory it is run from.
    """
    import shlex

    from sova.db.backup import classify_revision

    if classify_revision(revision) != "newer":
        return
    db_path = _get_db_path_from_url(url)
    if db_path is not None:
        if project_dir is None and db_path.name == _DB_FILENAME and db_path.parent.name == _PROJECT_STATE_DIR:
            project_dir = db_path.parent.parent
        command = f"sova db restore {shlex.quote(str(db_path.with_suffix(PRE_MIGRATION_BACKUP_SUFFIX)))}"
        if project_dir is not None:
            command += f" --project {shlex.quote(str(project_dir))}"
        way_back = (
            "Run the SOVA release that migrated it, or stop the server and restore a backup taken before that "
            f"upgrade: {command}"
        )
    else:
        way_back = "Run the SOVA release that migrated it, or restore the database from a backup taken before it."
    raise UnknownRevisionError(
        f"The database is at migration {revision}, which this SOVA does not know (its newest migration is "
        f"{head}): a newer SOVA migrated it. {way_back}"
    )


_ALEMBIC_HEAD_CACHE: str | None = None


def _get_alembic_head(alembic_cfg) -> str | None:
    """Return the current head revision from migration scripts, or None on error.

    Result is cached for the process lifetime: the head revision never changes
    while the server is running, so repeated restarts only pay the I/O cost once.
    """
    global _ALEMBIC_HEAD_CACHE
    if _ALEMBIC_HEAD_CACHE is not None:
        return _ALEMBIC_HEAD_CACHE
    try:
        from alembic.script import ScriptDirectory

        script = ScriptDirectory.from_config(alembic_cfg)
        result = script.get_current_head()
        if result is not None:
            _ALEMBIC_HEAD_CACHE = result
        return result
    except Exception:  # noqa: BLE001 (alembic surfaces arbitrary errors; head detection is advisory)
        log.debug("alembic.head_cache_failed", exc_info=True)
        return None


def _find_missing_columns(sync_conn) -> list[str]:
    """Return "table.column" entries the ORM declares but the database lacks.

    Alembic tracks only which revisions ran, so a column added to a model without a migration shows only in the live
    schema. Compares names only (not types or nullability), cheap enough for the startup path of a database already at
    head.
    """
    inspector = inspect(sync_conn)
    live_tables = set(inspector.get_table_names())
    missing: list[str] = []
    for table_name, table in Base.metadata.tables.items():
        if table_name not in live_tables:
            missing.append(f"{table_name} (entire table)")
            continue
        live_columns = {c["name"] for c in inspector.get_columns(table_name)}
        missing.extend(f"{table_name}.{c.name}" for c in table.columns if c.name not in live_columns)
    return sorted(missing)


@dataclass(frozen=True)
class SchemaInspection:
    """Read-only snapshot of one project database's migration state.

    ``no_file``: the database file does not exist yet. ``no_tables``: it holds no tables. Only ``ready`` carries
    meaningful ``current``, ``head`` and ``missing``: the defaults of the other two must not be read as "at head with no
    drift".
    """

    state: Literal["no_file", "no_tables", "ready"]
    legacy: bool = False
    current: str | None = None
    head: str | None = None
    missing: tuple[str, ...] = ()

    @property
    def at_head(self) -> bool:
        return self.current is not None and self.head is not None and self.current == self.head


async def inspect_schema(project_dir: Path) -> SchemaInspection:
    """Report where a project's database sits relative to the migration head.

    Strictly read-only (no ``.claude/`` created, no migration, no stamp), so ``sova db status`` and ``sova doctor`` can
    call it on any path. A database that cannot be read raises; each caller decides whether that is fatal.
    """
    from alembic.config import Config

    url = _get_database_url(project_dir, create_dirs=False)
    db_path = _get_db_path_from_url(url)
    if db_path is not None and not db_path.exists():
        return SchemaInspection(state="no_file")

    connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
    engine = create_async_engine(url, connect_args=connect_args)
    try:
        async with engine.connect() as conn:
            table_names = await conn.run_sync(lambda c: inspect(c).get_table_names())
        if not table_names:
            return SchemaInspection(state="no_tables")

        legacy = "alembic_version" not in table_names
        current: str | None = None
        if not legacy:
            async with engine.connect() as conn:
                row = (await conn.execute(text("SELECT version_num FROM alembic_version"))).fetchone()
            current = row[0] if row else None

        head = _get_alembic_head(Config(str(Path(__file__).parent / "alembic.ini")))

        async with engine.connect() as conn:
            missing = await conn.run_sync(_find_missing_columns)
    finally:
        await engine.dispose()

    return SchemaInspection(state="ready", legacy=legacy, current=current, head=head, missing=tuple(missing))


async def _read_alembic_version(engine, table_names: list[str]) -> str | None:
    """Return the stored Alembic revision, or None when the database has none.

    A corrupt ``alembic_version`` (no row, or an empty version_num) is dropped and reported as None, so the caller
    handles the database as unversioned (stamped at head when it has tables, else built from scratch): Alembic itself
    crashes on one with a bare AssertionError.
    """
    if "alembic_version" not in table_names:
        return None
    async with engine.begin() as conn:
        row = await conn.run_sync(lambda c: c.execute(text("SELECT version_num FROM alembic_version")).fetchone())
        version_value = (row[0] or "").strip() if row is not None else ""
        if version_value:
            return version_value
        await conn.run_sync(lambda c: c.execute(text("DROP TABLE alembic_version")))
    return None


async def _report_schema_drift(engine, head: str) -> None:
    """Log any ORM column missing from a database already at migration head.

    Being at head proves every revision ran, not that the schema matches the ORM, and no upgrade repairs it. Reporting
    it here names the cause before an unrelated query fails with OperationalError. Fails open: a database this cannot
    inspect must still start the server.
    """
    try:
        async with engine.connect() as conn:
            missing = await conn.run_sync(_find_missing_columns)
    except Exception:  # noqa: BLE001 (diagnostic check must fail open; schema drift is reported, not fatal)
        log.warning("db.schema_verify_failed", exc_info=True)
        return
    if missing:
        log.error(
            "db.schema_drift",
            head=head,
            missing_count=len(missing),
            missing_columns=", ".join(missing),
            hint=(
                "a model column was added without a migration; queries touching these tables "
                "will fail; add a migration that creates them"
            ),
        )


async def _upgrade_or_create(engine, alembic_cfg, *, has_tables: bool, has_alembic: bool) -> None:
    """Stamp a pre-Alembic DB, else upgrade to head; self-heal only an empty DB.

    A failure on a database that has tables propagates: stamping it at head would hide a partly applied migration. Only
    one with no tables falls back to create_all + stamp.
    """
    from alembic import command

    def _do_upgrade(sync_conn: Connection) -> None:
        alembic_cfg.attributes["connection"] = sync_conn
        command.upgrade(alembic_cfg, "head")

    def _do_stamp(sync_conn: Connection) -> None:
        alembic_cfg.attributes["connection"] = sync_conn
        command.stamp(alembic_cfg, "head")

    try:
        async with engine.begin() as conn:
            await conn.run_sync(_do_stamp if has_tables and not has_alembic else _do_upgrade)
    except Exception:  # noqa: BLE001 (alembic surfaces arbitrary errors; re-raised below unless the DB was empty)
        if has_tables:
            raise
        log.warning("db.alembic_migration_failed_fallback_create_all", exc_info=True)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        try:
            async with engine.begin() as conn:
                await conn.run_sync(lambda c: c.execute(text("DROP TABLE IF EXISTS alembic_version")))
                await conn.run_sync(_do_stamp)
        except Exception:  # noqa: BLE001 (tables exist either way; stamping is advisory)
            log.warning("db.alembic_stamp_failed_tables_untracked", exc_info=True)


async def _run_migrations(engine, project_dir: Path | None = None) -> bool:
    """Run Alembic migrations programmatically; True when DDL was executed, False when the DB was at head.

    1. Fresh DB (no tables): run all migrations, falling back to create_all + stamp
    2. Tables but no alembic_version (pre-Alembic DB): stamp at current head
    3. At head: verify no ORM column is missing, then skip the upgrade
    4. Behind head: upgrade to head

    Only case 1 has the fallback: on a database with tables it would stamp past a migration that never ran, so a failure
    there propagates. A SQLite backup is taken right before any DDL.

    ``project_dir`` tells a migration that writes a file where the project's ``.claude/`` is (044 exports the removed
    memory tables before dropping them). A caller that goes on to ``_enable_sqlite_wal()`` disposes the pool first,
    whatever this returns (see there).
    """
    from alembic.config import Config

    alembic_cfg = Config(str(Path(__file__).parent / "alembic.ini"))
    if project_dir is not None:
        alembic_cfg.attributes[MEMORIES_EXPORT_DIR_ATTRIBUTE] = project_dir / _PROJECT_STATE_DIR

    async with engine.connect() as conn:
        table_names = await conn.run_sync(lambda c: inspect(c).get_table_names())

    current_version = await _read_alembic_version(engine, table_names)
    has_alembic = current_version is not None

    # Without alembic_version: a database holding only that table counts as empty and takes the self-healing path.
    has_tables = bool(set(table_names) - {"alembic_version"})

    # Fast path: DB is already at migration head, skip the upgrade entirely.
    # This saves ~300ms of Alembic script loading on every server restart.
    if current_version is not None:
        head = _get_alembic_head(alembic_cfg)
        if head is not None and current_version == head:
            _clear_migration_pending(str(engine.url))
            await _report_schema_drift(engine, head)
            return False  # Already at head, no DDL needed
        # Before any backup: a revision from newer code cannot be migrated, and must not rotate a slot either.
        # A database with no other table holds no data to protect and still self-heals (case 1).
        if has_tables:
            _refuse_unknown_revision(str(engine.url), current_version, head, project_dir)

    # A database with no tables (case 1) holds nothing a backup could restore.
    if has_tables:
        await _pre_migration_backup(str(engine.url), current_version)

    await _upgrade_or_create(engine, alembic_cfg, has_tables=has_tables, has_alembic=has_alembic)
    _clear_migration_pending(str(engine.url))
    return True  # DDL was executed


def _register_sqlite_pragmas(engine) -> None:
    """Apply per-connection SQLite PRAGMAs to every new connection.

    ``synchronous`` and ``foreign_keys`` are per connection, unlike ``journal_mode``. NORMAL never risks corruption
    under WAL (only the latest transactions on an OS crash or power loss) and avoids an fsync per commit: with FULL,
    several agents spend so long in commits that other writers exhaust the 30 s busy timeout ("database is locked").
    Without ``foreign_keys=ON``, ``ondelete="CASCADE"`` never cascades.
    """
    from typing import Any

    from sqlalchemy import event
    from sqlalchemy.pool import ConnectionPoolEntry

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: ConnectionPoolEntry) -> None:
        try:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
        except Exception:  # noqa: BLE001 (sqlite3 DB-API connection is opaque; pragma failure is advisory)
            log.warning("db.sqlite_pragmas_failed", exc_info=True)


async def _enable_sqlite_wal(engine) -> None:
    """Enable WAL journal mode and register per-connection pragmas.

    Only after ``_run_migrations()`` has completed on this engine: Alembic's SQLite batch mode drops and renames the
    original table, and ``PRAGMA foreign_keys=ON`` turns that DROP into an ``IntegrityError`` when other populated
    tables reference it. The caller disposes the engine in between, so a connection opened during the migration is not
    reused without the pragmas.

    WAL mode persists in the database file. The busy timeout comes from ``connect_args={"timeout": 30}``.
    """
    _register_sqlite_pragmas(engine)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
    except Exception:  # noqa: BLE001 (WAL mode is an optimization; non-SQLite backends and locked DBs both fail here)
        log.warning("db.sqlite_wal_mode_failed", exc_info=True)


def _acquire_migration_lock_sync(lock_path: Path) -> IO[str]:
    """Open and flock() the migration lock file.

    Polls instead of blocking, so a hung holder (a crashed one releases its flock) is diagnosable: a warning names the
    lock path after ``_LOCK_WARN_AFTER_S``, and acquisition fails with a clear error after ``_LOCK_TIMEOUT_S``.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = open(lock_path, "w")
    waited = 0.0
    warned = False
    while True:
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if waited >= _LOCK_TIMEOUT_S:
                fd.close()
                raise TimeoutError(
                    f"Timed out after {_LOCK_TIMEOUT_S:.0f}s waiting for migration lock at {lock_path}; "
                    "another process may be hung while holding it"
                ) from None
            if not warned and waited >= _LOCK_WARN_AFTER_S:
                log.warning("db.migration_lock_wait", path=str(lock_path))
                warned = True
            time.sleep(_LOCK_POLL_INTERVAL_S)
            waited += _LOCK_POLL_INTERVAL_S


def _release_migration_lock_sync(fd: IO[str]) -> None:
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
    finally:
        fd.close()


@asynccontextmanager
async def _migration_lock(url: str) -> AsyncIterator[None]:
    """Serialize the migration-and-backup section across processes.

    ``_get_init_lock()`` covers only this process, while the CLI, the server and every `sova run` subprocess can
    initialize the same .claude/sova.db at once. flock() is released when its holder crashes, so no staleness timeout is
    needed. A no-op for a non-file database.
    """
    db_path = _get_db_path_from_url(url)
    if db_path is None:
        yield
        return

    # with_name (append), not with_suffix (replace): with_suffix would turn
    # "sova.db" into "sova.migrate.lock", dropping the ".db" and colliding with
    # any sibling SQLite file sharing that stem.
    lock_path = db_path.with_name(db_path.name + ".migrate.lock")
    fd = await asyncio.to_thread(_acquire_migration_lock_sync, lock_path)
    try:
        yield
    finally:
        await asyncio.to_thread(_release_migration_lock_sync, fd)


def _ambient_project_owning(url: str) -> Path | None:
    """The ambient project context's directory when ``url`` is that project's own SQLite database, else None.

    Migration 044 writes a file into the project's ``.claude/``. A database outside the project, or a shared PostgreSQL
    one, holds rows of other projects too, so their export never goes into one project's working tree.
    """
    from sova.config.context import get_project_dir

    ambient = get_project_dir()
    db_path = _get_db_path_from_url(url)
    if ambient is None or db_path is None:
        return None
    # The file itself, not _get_database_url(ambient): that returns SOVA_DATABASE_URL for every project.
    return ambient if db_path == ambient / _PROJECT_STATE_DIR / _DB_FILENAME else None


def _prepare_connect_args(url: str, db_path: Path | None) -> dict:
    """Return the engine ``connect_args`` for ``url``, securing a SQLite file before its first open.

    check_same_thread: aiosqlite runs in its own thread, not the caller's.
    timeout: busy-wait up to 30 s when another connection holds the write lock. Without this, concurrent
    access raises "database is locked" after 5 s (the sqlite3 default) and crashes the request.
    """
    if not url.startswith("sqlite"):
        return {}
    if db_path is not None:
        _ensure_db_file_secured_before_open(db_path)
    return {"check_same_thread": False, "timeout": 30}


async def init_db(project_dir: Path | None = None, *, run_migrations: bool = True) -> None:
    """Initialize the database engine and ensure schema is current.

    The whole body runs under ``_get_init_lock()``, as ``init_db_for_project()`` does: two concurrent callers would
    otherwise each install an engine, the second disposing the first's while it may still be migrating. This function
    never calls ``init_db_for_project()``, so it cannot deadlock.

    ``run_migrations=False`` uses create_all, for tests with in-memory databases. Raises ``ProjectNotResolvedError``
    when neither ``project_dir`` nor ``SOVA_DATABASE_URL`` names a database.
    """
    global _engine, _session_factory

    if project_dir is None and not os.environ.get("SOVA_DATABASE_URL"):
        # Not the get_session() message: init_db() ignores the request's project context.
        raise ProjectNotResolvedError("init_db() needs project_dir or SOVA_DATABASE_URL to name a database")
    url = _get_database_url(project_dir)
    db_path = _get_db_path_from_url(url)
    connect_args = _prepare_connect_args(url, db_path)

    async with _get_init_lock(url):
        previous_engine = _engine
        _engine = create_async_engine(url, connect_args=connect_args)
        _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)
        _engines[url] = (_engine, _session_factory)
        if (
            previous_engine is not None
            and _get_db_path_from_url(url) is not None
            and not any(e is previous_engine for e, _ in _engines.values())
        ):
            # Only an engine that is unreachable and file-backed is disposed. One still in _engines (another project's
            # url) has factories bound to it. An in-memory SQLite engine's pool *is* the database (see
            # tests/conftest.py), so disposing it would destroy data a concurrent caller may still be using.
            await previous_engine.dispose()

        if run_migrations:
            is_sqlite_file = db_path is not None

            migration_project_dir = project_dir if project_dir is not None else _ambient_project_owning(url)
            async with _migration_lock(url):
                await _run_migrations(_engine, migration_project_dir)
                if is_sqlite_file:
                    # Pragmas only once migrations are done: see _enable_sqlite_wal(). Dispose first, so no connection
                    # opened without them is reused and no stale schema cache survives the DDL.
                    await _engine.dispose()
                    await _enable_sqlite_wal(_engine)

            if is_sqlite_file and db_path is not None and db_path.exists():
                _secure_db_file(db_path)
        else:
            async with _engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)


async def init_db_for_project(project_dir: Path) -> None:
    """Initialize a project-specific DB engine (multi-project mode)."""
    url = _get_database_url(project_dir)
    if url in _engines:
        return

    async with _get_init_lock(url):
        if url in _engines:
            return

        db_path = _get_db_path_from_url(url)
        engine = create_async_engine(url, connect_args=_prepare_connect_args(url, db_path))

        is_sqlite_file = db_path is not None

        async with _migration_lock(url):
            await _run_migrations(engine, project_dir)
            if is_sqlite_file:
                await engine.dispose()
                await _enable_sqlite_wal(engine)

        if is_sqlite_file and db_path is not None and db_path.exists():
            _secure_db_file(db_path)

        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        _engines[url] = (engine, factory)


async def get_session(project_dir: Path | None = None) -> AsyncSession:
    """Get an async database session.

    Resolution order: the explicit ``project_dir``, the ambient project context, the database an earlier ``init_db()``
    bound, then ``SOVA_DATABASE_URL``; ``ProjectNotResolvedError`` when none names one.
    """
    if project_dir is not None:
        url = _get_database_url(project_dir)
        if url in _engines:
            _, factory = _engines[url]
            return factory()
        await init_db_for_project(project_dir)
        _, factory = _engines[url]
        return factory()

    from sova.config.context import get_project_dir

    ctx_dir = get_project_dir()
    if ctx_dir is not None:
        return await get_session(project_dir=ctx_dir)

    if _session_factory is None:
        if not os.environ.get("SOVA_DATABASE_URL"):
            raise ProjectNotResolvedError(
                "No project resolved for this database session: pass project_dir, set the project context, "
                "call init_db(project_dir) first, or set SOVA_DATABASE_URL"
            )
        await init_db()
    assert _session_factory is not None
    return _session_factory()


async def get_session_factory(project_dir: Path) -> async_sessionmaker:
    """Return the async_sessionmaker for a project (initializes DB if needed)."""
    url = _get_database_url(project_dir)
    if url not in _engines:
        await init_db_for_project(project_dir)
    _, factory = _engines[url]
    return factory


async def close_db() -> None:
    """Close all database engines."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None

    for engine, _ in list(_engines.values()):
        await engine.dispose()
    _engines.clear()
