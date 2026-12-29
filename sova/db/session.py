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

    Per-URL rather than global: a project A migration holding the cross-process
    flock for tens of seconds must not stall every concurrent
    ``init_db_for_project()`` call for an unrelated project B behind this
    asyncio-level guard too.
    """
    lock = _init_locks.get(url)
    if lock is None:
        lock = asyncio.Lock()
        _init_locks[url] = lock
    return lock


# Alembic config attribute carrying the project's `.claude/` to migration 044 (shared by name, never retyped).
MEMORIES_EXPORT_DIR_ATTRIBUTE = "memories_export_dir"


class ProjectNotResolvedError(RuntimeError):
    """No project names the database to open.

    Raised by ``init_db()`` and ``get_session()`` when there is no explicit ``project_dir``, no ambient
    project context, no database an earlier ``init_db(project_dir)`` bound, and no ``SOVA_DATABASE_URL``.
    Opening the home-directory default (``~/.config/sova/sova.db``) instead would silently mix rows of
    unrelated projects into one file. A dashboard route turns this into a 404 for an unknown project.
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
    """Resolve the database URL.

    Priority:
    1. SOVA_DATABASE_URL env var (for PostgreSQL team deployments)
    2. SQLite file in project's .claude directory
    3. SQLite file in default location, named here for read-only diagnostics only: ``init_db()`` and
       ``get_session()`` refuse to open it (``ProjectNotResolvedError``)

    ``create_dirs=False`` skips the mkdir side effect, for a read-only caller
    (``sova db status``/``backup``) that must not create ``.claude/`` on a
    directory merely because the user pointed a diagnostic command at it.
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
    """Restrict a SQLite database file, and any active WAL/SHM sidecar, to
    owner read/write only.

    The file holds secrets (provider API keys, Jira/webhook tokens, etc. in
    `project_settings`), so group/world access must be denied regardless of
    the process umask. Called once per file creation (startup, and once per
    backup copy), mirroring the existing one-time `mkdir(parents=True,
    exist_ok=True)` pattern in `_get_database_url`, never on every
    `get_session()` call.

    A WAL-mode database under an open connection keeps committed rows in a
    `-wal` sidecar (and a `-shm` index) rather than the main file, created
    with the main file's permissions at the time SQLite first opened it; a
    main file secured after the fact leaves a stale, more permissive sidecar
    behind, so both are chmod'd here alongside the main path. A chmod failure
    is propagated rather than logged-and-ignored: silently continuing past it
    would leave a secrets-bearing file at its prior, possibly world-readable
    permissions while callers proceed as though it were secured.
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

    SQLite creates a new file honoring the process umask (typically world- or
    group-readable), and the file sits at that permissive mode for however
    long migrations take to run before the post-migration `_secure_db_file()`
    call. For an existing file, chmod it now rather than after connecting.
    For a missing one, pre-create it at 0600 so SQLite's own open() reuses
    that file instead of creating a new, more permissive one, closing the
    exposure window instead of merely narrowing it. A concurrent creator
    racing this process is handled the same as an existing file.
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

    Uses ``sqlite3.Connection.backup()`` (the SQLite Online Backup API) rather
    than copying file bytes: a plain copy of the main file can miss pages still
    sitting in the ``-wal`` file, producing a backup that silently predates the
    last committed transactions. Rotates any existing backup at
    ``<backup_suffix>`` to ``<backup_suffix>.1`` (overwriting a prior ``.1``)
    first, so at least two generations survive a crash during the write.
    ``backup_suffix`` defaults to the pre-migration restore point
    (``.db.bak``); callers with a different restore point to protect (e.g. the
    orphan-edge cleanup sweep) pass a distinct suffix so they rotate their own
    slots instead of demoting the pre-migration backup.
    """
    backup = db_path.with_suffix(backup_suffix)
    previous = db_path.with_suffix(f"{backup_suffix}.1")
    if backup.exists():
        backup.replace(previous)
    _write_backup_sync(db_path, backup)
    return backup


def _write_backup_sync(db_path: Path, dest_path: Path, *, read_only_source: bool = False) -> None:
    """Copy *db_path* into *dest_path* through the SQLite Online Backup API, the destination at 0600.

    *read_only_source* opens the source with ``mode=ro``, so copying a backup file (a restore) never
    checkpoints a stray ``-wal`` into it or otherwise writes to it.

    The destination is pre-created at 0600 before SQLite opens it, so the backup's secret-bearing content is
    never written through a umask-derived, possibly world-readable mode. A destination that already exists
    (a caller's rotation normally moved it aside; a concurrent creator may race it) is chmod'ed instead and
    overwritten by the backup.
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
    # _backup_db_sync writes a WAL-consistent copy via SQLite's Online Backup
    # API (a plain file copy can miss pages still in the -wal sidecar). The
    # backup holds the same secrets as the live DB, so secure it afterwards:
    # sqlite3 creates the destination honoring the process umask.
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

    A start that fails mid-upgrade rolls back to the revision it started from, so the next start would otherwise
    rotate the clean copy to ``.bak.1`` and then out, two failed starts later, replacing it with copies of
    whatever the failed attempts left behind. While ``sova.db.migrate.pending`` records that unfinished attempt's
    starting revision and a pre-migration slot holds a copy at it, retries write nothing, even when the failed
    attempt applied some of its steps and the database now stands at a later revision (the clean copy is the one
    taken before the first attempt, not one of the partly migrated states after it). The record is removed once the
    database runs at this code's head, and is bound to the database file it was written for and removed by ``sova db
    restore``, so a database that comes back to *revision* later (a restore, or a rollback to the older release) is
    backed up afresh instead of trusting a copy that predates everything written since. A release older than the
    record cannot remove it, so rows that release writes at *revision* before the next upgrade are not in the reused
    copy. A start at a different revision rotates the earlier copy to ``.bak.1`` rather than overwriting it. An
    unversioned (pre-Alembic) database is always backed up before its stamp. None for a non-SQLite database or
    an empty file.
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

    Upgrading from it would fail inside Alembic with a bare "Can't locate revision", after a backup had already
    rotated a pre-migration slot, so the check runs first and names both revisions and the way back. The restore
    command names the project it restores into (*project_dir*, else the project whose ``.claude/`` holds the
    database), since ``sova db restore`` otherwise picks the database of the directory it is run from.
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

    Alembic tracks only which revisions ran, so a column added to a model without
    a migration leaves the database permanently stamped at head yet missing that
    column. Nothing in the revision number can reveal that; only the live schema
    can. Compares names only (not types or nullability) to stay cheap enough for
    the already-at-head startup path.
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

    ``state`` separates "nothing to inspect" from "inspected": ``no_file`` is a
    project whose database file does not exist yet, ``no_tables`` is a file with
    no tables in it. Only ``ready`` carries meaningful ``current``/``head``/
    ``missing`` values, so a caller never reads the defaults of the other two as
    "at head with no drift".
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

    Strictly read-only: it never creates the project's ``.claude/`` directory,
    runs a migration, or stamps a revision, so ``sova db status`` and ``sova
    doctor`` can both call it against any path. A database that cannot be read
    raises; each caller decides whether that is fatal for itself.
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

    A present but corrupt ``alembic_version`` (no row, or a NULL/empty/whitespace
    version_num) is dropped and reported as None, so the caller falls through to
    case 1 (fresh DB) instead of handing Alembic's own MigrationContext an
    unparseable revision that crashes with a bare AssertionError.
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

    Being at head proves every revision ran, not that the schema matches the
    ORM: a model column added without a migration is invisible to Alembic and
    cannot be repaired by it either (upgrade is a no-op at head, and create_all
    never alters an existing table). Verify and report so the cause is named
    here rather than surfacing later as OperationalError on an unrelated query.
    Purely diagnostic, so it fails open: a database this cannot inspect must
    still start the server, exactly as it did before the check existed.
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

    A failure on a database that already has tables propagates: stamping it at
    head here would hide a partially-applied (or entirely unapplied) migration
    as if it had succeeded. Only a database with no tables falls back to
    create_all + stamp.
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
    """Run Alembic migrations programmatically.

    Handles four cases:
    1. Fresh DB (no tables): run all migrations from scratch
    2. Existing DB without alembic_version: stamp at current head (pre-Alembic DB)
    3. Existing DB with alembic_version at head: verify no ORM column is missing,
       then skip the upgrade (fast path)
    4. Existing DB with alembic_version behind head: upgrade to head

    Falls back to create_all + stamp only for case 1 (a database with no tables
    at all): that is the one case where stamping over whatever create_all
    produces cannot silently mask missing DDL on real data. Any failure on a
    database that already has tables (cases 2 and 4) propagates instead of
    being swallowed, so init_db() fails loudly rather than leaving
    alembic_version stamped past a migration that never actually ran. A SQLite
    backup is taken (consistent under WAL) immediately before DDL executes.

    ``project_dir`` tells a migration that writes a file where the project's ``.claude/`` is
    (migration 044 exports the removed memory tables there before dropping them).

    Returns True if DDL was executed, False if the DB was already at head.
    Callers that go on to call _enable_sqlite_wal() must dispose the pool
    first regardless of this return value: see that function's docstring.
    """
    from alembic.config import Config

    alembic_cfg = Config(str(Path(__file__).parent / "alembic.ini"))
    if project_dir is not None:
        alembic_cfg.attributes[MEMORIES_EXPORT_DIR_ATTRIBUTE] = project_dir / _PROJECT_STATE_DIR

    async with engine.connect() as conn:
        table_names = await conn.run_sync(lambda c: inspect(c).get_table_names())

    current_version = await _read_alembic_version(engine, table_names)
    has_alembic = current_version is not None

    # Counts only real tables, never alembic_version itself: a database whose only
    # table is alembic_version (case 5, dropped by _read_alembic_version) must be
    # treated as "no tables at all" so it falls into the self-healing path instead
    # of propagating a real-data failure in _upgrade_or_create.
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

    ``journal_mode`` persists in the database file, but ``synchronous`` and
    ``foreign_keys`` are per-connection, so they have to be set on each connect
    rather than once at startup. NORMAL is the correct setting under WAL: it
    never risks corruption (only the most recent transactions on an OS crash or
    power loss) and avoids an fsync on every commit. With FULL, a machine
    running several agents spends long enough inside each commit that other
    writers exhaust the 30 s busy timeout and fail with "database is locked".
    SQLite ignores foreign key constraints unless ``PRAGMA foreign_keys=ON`` is
    set on the connection; without it, ``ondelete="CASCADE"`` foreign keys
    never actually cascade.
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

    Must be called only after ``_run_migrations()`` has completed on this
    engine, never before: Alembic's SQLite batch mode (``move-and-copy``,
    required for any ``ALTER``/``DROP COLUMN``) does CREATE tmp / INSERT /
    DROP TABLE <orig> / RENAME, and ``PRAGMA foreign_keys=ON`` turns that DROP
    of a table other populated tables reference into an ``IntegrityError``.
    The caller is responsible for disposing the engine between
    ``_run_migrations()`` and this call, so that any connection opened during
    migration (before the pragma listener below existed) is evicted from the
    pool rather than reused pragma-less for the rest of the engine's
    lifetime. WAL mode persists in the database file after the first set.
    Subsequent connections automatically use WAL without re-running the
    PRAGMA. The busy timeout is handled per-connection via
    connect_args={"timeout": 30}.
    """
    _register_sqlite_pragmas(engine)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
    except Exception:  # noqa: BLE001 (WAL mode is an optimization; non-SQLite backends and locked DBs both fail here)
        log.warning("db.sqlite_wal_mode_failed", exc_info=True)


def _acquire_migration_lock_sync(lock_path: Path) -> IO[str]:
    """Open and flock() the migration lock file.

    Polls with a non-blocking LOCK_EX rather than blocking indefinitely, so a
    hung holder (as opposed to a crashed one, which flock already releases
    automatically) is diagnosable: a warning names the lock path after
    ``_LOCK_WARN_AFTER_S``, and acquisition gives up with a clear error after
    ``_LOCK_TIMEOUT_S`` instead of wedging the caller forever.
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

    asyncio.Lock (_get_init_lock) only protects coroutines within this
    process; the CLI, the dashboard/scheduler server, and every `sova run`
    subprocess are separate processes that can all call init_db()/
    init_db_for_project() against the same .claude/sova.db at once, with only
    SQLite's busy timeout between them. flock() is released automatically if
    the holding process crashes, so there is no separate staleness timeout to
    implement. A no-op for non-file databases (in-memory tests, Postgres).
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

    Migration 044 writes a file into the project's ``.claude/``; a bare ``init_db()`` (one naming its database
    through ``SOVA_DATABASE_URL``) may only send it there when the database belongs to that project. A
    database outside the project and a shared PostgreSQL one hold rows of every project, so they export next
    to the database file or into the state directory instead, never into one project's working tree.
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

    The whole body runs under the same per-url ``_get_init_lock()`` guard
    ``init_db_for_project()`` uses: two concurrent callers for the same url
    (e.g. two requests racing ``get_session()`` right after startup, both
    finding ``_session_factory`` still None) would otherwise each create and
    install their own engine, with the second disposing the first's engine
    while it could still be mid-migration. There is no deadlock risk since
    this function never calls ``init_db_for_project()``.

    Args:
        project_dir: Project directory for DB path resolution. Required unless
            ``SOVA_DATABASE_URL`` names the database.
        run_migrations: If True, run Alembic migrations. If False, use
            create_all (for tests with in-memory DBs).

    Raises:
        ProjectNotResolvedError: neither ``project_dir`` nor ``SOVA_DATABASE_URL`` names a database.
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
            # Only dispose when genuinely unreachable AND file-backed: if
            # previous_engine is still a value in _engines (a different
            # project's url), get_session(project_dir=...) and
            # get_session_factory() still hold a factory bound to it, so
            # disposing here would pull the pool out from under them. An
            # in-memory SQLite engine's connection pool *is* the database
            # (see tests/conftest.py), so disposing it would destroy data a
            # concurrent caller may still be using rather than merely close a
            # reclaimable pool; only a file-backed engine has a pool worth
            # reclaiming this way.
            await previous_engine.dispose()

        if run_migrations:
            is_sqlite_file = db_path is not None

            migration_project_dir = project_dir if project_dir is not None else _ambient_project_owning(url)
            async with _migration_lock(url):
                await _run_migrations(_engine, migration_project_dir)
                if is_sqlite_file:
                    # Pragmas (foreign_keys in particular) must not be registered
                    # until migrations are done: see _enable_sqlite_wal's docstring.
                    # Dispose first so any connection migrations opened pre-registration
                    # is evicted rather than reused pragma-less for this engine's
                    # lifetime; this also covers the old "stale schema cache after DDL"
                    # concern, so it is unconditional rather than gated on DDL having run.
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

    Resolution order: the explicit ``project_dir``, the ambient project context, the database an earlier
    ``init_db()`` bound, then ``SOVA_DATABASE_URL``.

    Raises:
        ProjectNotResolvedError: none of those names a database.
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
