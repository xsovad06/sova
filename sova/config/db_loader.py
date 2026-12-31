"""Database-backed configuration persistence for SOVA.

Provides async CRUD functions for storing project settings in the DB
(key-value with JSON-serialized values and dot-notation keys), plus a
sync bridge for use inside the synchronous ``load_config()`` path.

Priority chain: env vars > DB > defaults.
"""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import json
import os
import threading
import time
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, NamedTuple, get_origin

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError, OperationalError, ProgrammingError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from sova.config.legacy_toml import IMPORT_MARKER_KEY
from sova.config.loader import invalidate_config_cache, load_config
from sova.config.models import ProjectConfig
from sova.db.models import ProjectSetting
from sova.db.session import _get_database_url, get_session
from sova.utils.logging import get_logger

log = get_logger(component="config.db_loader")

# The hub telemetry's settings, matched as migration 053 matches the rows it deletes; until a database has run it,
# they read as absent.
_RETIRED_KEY_PREFIX = "telemetry."
_RETIRED_KEY = "fleet.telemetry_window_days"

# Rows SOVA keeps for itself beside the settings (the import marker of ``legacy_toml``). No reader of settings returns
# them, so the config, the Settings page, a reset and a leftover listing never see one.
INTERNAL_KEY_PREFIX = "internal."

# The failures load_config() is expected to raise, its database read included; anything else is a bug and goes to
# the dashboard's catch-all handler. A caller that handles a load failure itself catches this tuple, never a bare
# ``Exception``. It lives here rather than in ``loader`` so importing the loader does not load SQLAlchemy.
CONFIG_LOAD_ERRORS = (ValidationError, FileNotFoundError, ValueError, KeyError, OSError, SQLAlchemyError)


async def save_setting(session: AsyncSession, key: str, value: Any) -> None:
    """Upsert a single setting (dot-notation key, any JSON-serializable value)."""
    from sqlalchemy.exc import IntegrityError

    json_value = json.dumps(value)
    existing = await session.execute(select(ProjectSetting).where(ProjectSetting.key == key))
    row = existing.scalar_one_or_none()
    if row is not None:
        row.value = json_value
    else:
        try:
            async with session.begin_nested():
                session.add(ProjectSetting(key=key, value=json_value))
                await session.flush()
            return
        except IntegrityError:
            result = await session.execute(select(ProjectSetting).where(ProjectSetting.key == key))
            row = result.scalar_one_or_none()
            if row is not None:
                row.value = json_value
    await session.flush()


async def insert_setting_if_absent(session: AsyncSession, key: str, value: Any) -> bool:
    """Insert a setting row for *key* unless one exists; never updates. True when a row was inserted.

    A row another process commits in between counts as present (False). An integrity failure that leaves no
    such row (a NOT NULL or CHECK violation) is re-raised, so it is never mistaken for a lost race.
    """
    from sqlalchemy.exc import IntegrityError

    if (await session.execute(select(ProjectSetting.key).where(ProjectSetting.key == key))).first() is not None:
        return False
    try:
        async with session.begin_nested():
            session.add(ProjectSetting(key=key, value=json.dumps(value)))
            await session.flush()
        return True
    except IntegrityError:
        if (await session.execute(select(ProjectSetting.key).where(ProjectSetting.key == key))).first() is None:
            raise
        return False


async def delete_setting(session: AsyncSession, key: str, *, with_children: bool = False) -> int:
    """Delete the row for *key* and, with *with_children*, every ``key.<child>`` row under it.

    An object-valued setting such as ``llm.routing`` is stored one row per entry (``llm.routing.develop``),
    so removing it has to remove those rows too. Returns how many rows were deleted.
    """
    from sqlalchemy import delete, or_

    table = ProjectSetting.__table__
    condition = table.c.key == key
    if with_children:
        escaped = key.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        condition = or_(condition, table.c.key.like(f"{escaped}.%", escape="\\"))
    result = await session.execute(delete(table).where(condition))
    await session.flush()
    return int(result.rowcount or 0)


async def get_setting(session: AsyncSession, key: str) -> Any | None:
    """Get a single setting value by dot-notation key. Returns None if missing."""
    try:
        result = await session.execute(select(ProjectSetting).where(ProjectSetting.key == key))
        row = result.scalar_one_or_none()
    except (OperationalError, ProgrammingError):
        await session.rollback()
        return None
    if row is None:
        return None
    try:
        return json.loads(row.value)
    except (json.JSONDecodeError, TypeError):
        return None


def _rows_to_nested(rows: Any) -> dict[str, Any] | None:
    """Build a nested dict from key/JSON-value rows. Returns None when nothing is usable."""
    nested: dict[str, Any] = {}
    for row in rows:
        try:
            value = json.loads(row.value)
        except (json.JSONDecodeError, TypeError):
            # Rendered text is documented user-facing troubleshooting guidance
            # (CLAUDE.md, docs/troubleshooting-config.md): keep it verbatim.
            log.warning(f"Skipping setting {row.key!r}: invalid JSON value")
            continue
        _set_nested(nested, row.key, value)
    return nested if nested else None


def _set_nested(d: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a value in a nested dict using a dot-notation key.

    Example: _set_nested({}, "pipeline.auto_handoff", True)
             -> {"pipeline": {"auto_handoff": True}}
    """
    parts = dotted_key.split(".")
    current = d
    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


TASK_QUEUE_KEY = "supervisor.task_queue"
HIDDEN_ISSUES_KEY = "dashboard.hidden_issues"

# Compare-and-swap rounds a merged queue write gets before giving up: each lost round means another writer
# saved the queue in between, so running out takes a sustained burst of writes from other processes.
_QUEUE_SWAP_ATTEMPTS = 8


class TaskQueueConflictError(RuntimeError):
    """The stored queue is not the expected one, or every compare-and-swap round was lost. Nothing was saved."""


def merge_task_queue(stored: Sequence[Any], based_on: Sequence[Any], queue: Sequence[Any]) -> list[Any]:
    """Rebase a writer's ``queue`` (computed from ``based_on``) onto the queue now ``stored``.

    The writer's order and its own removals and additions win. An entry another writer removed since
    ``based_on`` stays removed, and an entry another writer added since then is kept, after the writer's own.
    """
    merged = [entry for entry in queue if entry in stored or entry not in based_on]
    merged += [entry for entry in stored if entry not in based_on and entry not in queue]
    return merged


async def _swap_task_queue(project_dir: Path | None, rebuild: Callable[[Any], list[Any] | None]) -> list[Any] | None:
    """Save ``rebuild(stored)`` over the stored queue only if nobody wrote it since it was read; retry otherwise.

    The write is a conditional UPDATE matching the exact stored text (or an INSERT that the unique key rejects
    when another writer created the row first), so a writer in another process (the CLI's post-merge prune, the
    daemon, a second dashboard) can never be overwritten from a stale read: the losing writer re-reads and
    rebuilds. ``rebuild`` gets the decoded stored value (``None`` when unset, the raw text when it is not JSON) and
    returns the new queue, or ``None`` to write nothing. Returns what was saved, or ``None`` when nothing was. Raises
    ``TaskQueueConflictError`` after ``_QUEUE_SWAP_ATTEMPTS`` lost rounds, and on a persistence failure.
    """
    from datetime import datetime, timezone

    from sqlalchemy import update
    from sqlalchemy.exc import IntegrityError

    for _attempt in range(_QUEUE_SWAP_ATTEMPTS):
        async with await get_session(project_dir=project_dir) as session:
            result = await session.execute(select(ProjectSetting.value).where(ProjectSetting.key == TASK_QUEUE_KEY))
            raw = result.scalar_one_or_none()
        try:
            stored = json.loads(raw) if raw is not None else None
        except (json.JSONDecodeError, TypeError):
            stored = raw
        updated = rebuild(stored)
        if updated is None:
            return None
        new_raw = json.dumps(updated)
        async with await get_session(project_dir=project_dir) as session, session.begin():
            if raw is None:
                try:
                    async with session.begin_nested():
                        session.add(ProjectSetting(key=TASK_QUEUE_KEY, value=new_raw))
                        await session.flush()
                    swapped = True
                except IntegrityError:
                    swapped = False
            else:
                statement = (
                    update(ProjectSetting)
                    .where(ProjectSetting.key == TASK_QUEUE_KEY, ProjectSetting.value == raw)
                    .values(value=new_raw, updated_at=datetime.now(timezone.utc))
                    .execution_options(synchronize_session=False)
                )
                swapped = (await session.execute(statement)).rowcount == 1
        if swapped:
            invalidate_config_cache(project_dir or Path.cwd())
            return updated
        log.info("db_loader.task_queue_swap_lost", attempt=_attempt + 1)
    raise TaskQueueConflictError(f"supervisor.task_queue changed concurrently {_QUEUE_SWAP_ATTEMPTS} times")


def _rebuild_task_queue(
    stored: Any, *, queue: Sequence[int], based_on: Sequence[int] | None, expected: Sequence[int] | None
) -> list[Any]:
    """The queue ``save_task_queue()`` writes over ``stored``; raises when that is not the ``expected`` one."""
    if expected is not None:
        current = _usable_queue(stored)
        # A malformed queue reads as [], which must not pass for the expected empty one.
        malformed = stored is not None and stored != current
        if malformed or current != list(expected):
            raise TaskQueueConflictError("supervisor.task_queue is not the expected queue")
    if based_on is None or not isinstance(stored, list):
        # No stored queue (never saved, or unreadable) means no other writer removed anything: merging
        # against [] would read every based_on entry as a removal and save an empty queue.
        return list(queue)
    return merge_task_queue(stored, list(based_on), list(queue))


async def save_task_queue(
    project_dir: Path | None,
    queue: list[int],
    *,
    based_on: Sequence[int] | None = None,
    expected: Sequence[int] | None = None,
) -> list[int]:
    """Persist the supervisor task_queue to the DB and return what was saved.

    Without ``based_on`` the stored queue is replaced outright (a deliberate full replace, such as the
    dashboard's reorder or clear). With ``based_on``, the queue the caller read before computing ``queue``,
    the write is rebased onto whatever is stored now (``merge_task_queue()``) and saved by compare-and-swap,
    so a concurrent writer's change, in this process or another, is kept rather than overwritten. With
    ``expected``, a stored queue that is not exactly that one raises ``TaskQueueConflictError`` instead. Shared by
    the dashboard API and the daemon's queue maintenance. Raises on failure so callers can handle rollback or
    HTTP errors.
    """
    if based_on is not None or expected is not None:
        rebuild = functools.partial(_rebuild_task_queue, queue=queue, based_on=based_on, expected=expected)
        saved = await _swap_task_queue(project_dir, rebuild)
        return saved if saved is not None else list(queue)

    async with await get_session(project_dir=project_dir) as session, session.begin():
        await save_setting(session, TASK_QUEUE_KEY, queue)

    invalidate_config_cache(project_dir or Path.cwd())
    return list(queue)


async def load_task_queue(project_dir: Path | None) -> list[int]:
    """Load the supervisor task_queue from the DB without the sync load_config(); [] when unset or malformed."""
    async with await get_session(project_dir=project_dir) as session:
        return _usable_queue(await get_setting(session, TASK_QUEUE_KEY))


def _usable_queue(queue: Any) -> list[int]:
    """The decoded stored value as a queue; [] when it is unset or an entry is not a positive int (a bool is not)."""
    if not isinstance(queue, list):
        return []
    if not all(type(x) is int and x > 0 for x in queue):
        log.warning("db_loader.task_queue_corrupted", queue=repr(queue))
        return []
    return queue


# Serializes the supervisor routes' read-modify-write of `supervisor.task_queue` in this process, so two route
# calls do not race each other. Writers that can run in another process (the CLI's post-merge prune, the
# daemon's maintenance) do not rely on it: they save through the compare-and-swap path (`_swap_task_queue()`),
# which needs no lock, so it is safe to call while holding this one.
task_queue_lock = asyncio.Lock()
_hidden_issues_lock = asyncio.Lock()


async def remove_from_task_queue(project_dir: Path | None, issue_ids: Collection[int]) -> list[int]:
    """Drop `issue_ids` from the stored `supervisor.task_queue`, keeping the order of the rest.

    Rebuilt from the stored queue and saved by compare-and-swap (``_swap_task_queue()``), so a caller with a
    stale view, in this process or another, can neither re-add an entry nor overwrite a concurrent edit, and
    a read that removes nothing never writes. An entry that is not an int is left alone rather than failing
    the prune. Returns the ids removed. Raises on a persistence failure.
    """
    wanted = {i for i in issue_ids if type(i) is int}
    if not wanted:
        return []
    removed: list[int] = []

    def rebuild(stored: Any) -> list[Any] | None:
        if not isinstance(stored, list):
            return None
        removed[:] = [entry for entry in stored if type(entry) is int and entry in wanted]
        if not removed:
            return None
        return [entry for entry in stored if not (type(entry) is int and entry in wanted)]

    kept = await _swap_task_queue(project_dir, rebuild)
    if kept is None:
        return []
    log.info("db_loader.task_queue_pruned", removed=removed, queue_size=len(kept))
    return removed


def _positive_ids(stored: Any) -> list[int]:
    if not isinstance(stored, list):
        return []
    return list(dict.fromkeys(i for i in stored if type(i) is int and i > 0))


async def load_hidden_issues(project_dir: Path | None) -> list[int]:
    """The effective ``dashboard.hidden_issues`` (env, then DB, then default), positive ints only.

    Read through ``load_config()`` rather than the DB alone, so a list set by an environment override hides issues
    too. The load is synchronous (a DB read on a cache miss), so it runs in a thread.
    """
    config = await asyncio.to_thread(load_config, project_dir)
    return _positive_ids(config.dashboard.hidden_issues)


async def set_issue_hidden(project_dir: Path | None, issue_number: int, *, hidden: bool) -> list[int]:
    """Add or remove one issue in `dashboard.hidden_issues` and return the new list.

    Idempotent: hiding a hidden issue or unhiding a visible one changes and saves nothing. The current list is
    read and written in one transaction, and a failed read raises rather than reading as an empty list, so a
    database error can never replace the stored list with only this issue. Raises on a persistence failure.
    """
    async with _hidden_issues_lock:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            result = await session.execute(select(ProjectSetting.value).where(ProjectSetting.key == HIDDEN_ISSUES_KEY))
            raw = result.scalar_one_or_none()
            try:
                current = _positive_ids(json.loads(raw)) if raw is not None else []
            except (json.JSONDecodeError, TypeError):
                current = []  # an unreadable value holds no issue to keep
            if (issue_number in current) == hidden:
                return current
            updated = [*current, issue_number] if hidden else [i for i in current if i != issue_number]
            await save_setting(session, HIDDEN_ISSUES_KEY, updated)
        invalidate_config_cache(project_dir or Path.cwd())
    return updated


async def save_config_to_db(session: AsyncSession, config: dict[str, Any]) -> None:
    """Bulk-save a flat config dict to the DB as ProjectSetting rows.

    Keys use dot-notation (e.g. ``task_source.type``).  Values are
    JSON-serialized.  Uses ``save_setting`` (upsert) so existing rows
    are updated and new rows are inserted.

    Stale keys under replaced sections are deleted: switching from Jira
    to GitHub removes orphaned ``task_source.jira_*`` rows.
    """
    flat = _flatten_config_dict(config)
    section_prefixes = [f"{k}." for k, v in config.items() if isinstance(v, dict)]
    if section_prefixes:
        result = await session.execute(select(ProjectSetting))
        for row in result.scalars().all():
            if any(row.key.startswith(p) for p in section_prefixes) and row.key not in flat:
                await session.delete(row)
        await session.flush()
    for key, value in flat.items():
        await save_setting(session, key, value)


class SetupSave(NamedTuple):
    """The setting keys ``save_setup_config()`` stored, and those whose different stored value it left alone."""

    written: tuple[str, ...]
    kept: tuple[str, ...]


def _is_mapping_setting(section: str, name: str) -> bool:
    """Whether ``section.name`` holds free-form entries (a ``dict`` field), as opposed to a nested settings model."""
    field = ProjectConfig.model_fields.get(section)
    fields = getattr(field.annotation, "model_fields", {}) if field is not None else {}
    return name in fields and get_origin(fields[name].annotation) is dict


async def _delete_replaced_mappings(session: AsyncSession, config: dict[str, Any]) -> None:
    """Delete each mapping *config* names: it is one setting, so an entry the new value lacks must not stay."""
    for section, fields in config.items():
        if not isinstance(fields, dict):
            continue
        for name in fields:
            if _is_mapping_setting(section, name):
                await delete_setting(session, f"{section}.{name}", with_children=True)


async def save_setup_config(session: AsyncSession, config: dict[str, Any], *, stored_wins: bool) -> SetupSave:
    """Save what a setup wizard detected or was given, without losing what an old config file set.

    ``save_config_to_db()`` for a project that never had such a file. One that had (its import marker is stored,
    whichever call did the import) keeps every row *config* does not name, and with *stored_wins* those it names too.
    The marker is read in the caller's transaction, so a database that cannot be read raises and nothing is saved.
    """
    rows = await session.execute(select(ProjectSetting.key, ProjectSetting.value))
    stored: dict[str, str] = {row.key: row.value for row in rows}
    flat = _flatten_config_dict(config)
    if IMPORT_MARKER_KEY not in stored:
        await save_config_to_db(session, config)
        return SetupSave(tuple(flat), ())
    if not stored_wins:
        await _delete_replaced_mappings(session, config)
    winning = stored if stored_wins else {}
    written: list[str] = []
    kept: list[str] = []
    for key, value in flat.items():
        row = next((name for name in winning if key == name or key.startswith(f"{name}.")), None)
        if row is None:
            await save_setting(session, key, value)
            written.append(key)
        elif stored[row] != json.dumps(value):
            kept.append(key)
    return SetupSave(tuple(written), tuple(kept))


def _write_flat_config(conn: Any, config: dict[str, Any], flat: dict[str, Any], *, insert_only: bool = False) -> None:
    """Write flat config entries into DB, deleting stale keys under replaced sections.

    With *insert_only* a key that already has a row is left as it is, so the existence check and the insert
    share one transaction and a value stored by someone else is never overwritten.
    """
    from sqlalchemy import text

    section_prefixes = [f"{k}." for k, v in config.items() if isinstance(v, dict)]
    if section_prefixes:
        existing_rows = conn.execute(text("SELECT key FROM project_settings")).fetchall()
        for row in existing_rows:
            if any(row[0].startswith(p) for p in section_prefixes) and row[0] not in flat:
                conn.execute(text("DELETE FROM project_settings WHERE key = :key"), {"key": row[0]})

    for key, value in flat.items():
        json_value = json.dumps(value)
        row = conn.execute(
            text("SELECT id FROM project_settings WHERE key = :key"),
            {"key": key},
        ).fetchone()
        if row is not None:
            if insert_only:
                continue
            conn.execute(
                text("UPDATE project_settings SET value = :value WHERE key = :key"),
                {"key": key, "value": json_value},
            )
        else:
            conn.execute(
                text("INSERT INTO project_settings (key, value) VALUES (:key, :value)"),
                {"key": key, "value": json_value},
            )


def _save_within_transaction(
    engine: Any, config: dict[str, Any], flat: dict[str, Any], *, insert_only: bool = False
) -> None:
    """Standard save path using SQLAlchemy's managed transaction."""
    from sqlalchemy import text

    with engine.begin() as conn:
        try:
            conn.execute(text("SELECT 1 FROM project_settings LIMIT 0"))
        except (OperationalError, ProgrammingError):
            log.debug("db_loader.project_settings_table_missing")
            return

        _write_flat_config(conn, config, flat, insert_only=insert_only)


def _save_config_to_db_sync(project_dir: Path, config: dict[str, Any], *, insert_only: bool = False) -> None:
    """Sync bridge: save config dict to DB using a sync engine.

    Follows the same pattern as ``_try_load_from_db`` to avoid
    forcing ``asyncio.run()`` into CLI callers.

    Args:
        project_dir: Project directory containing the DB.
        config: Nested config dict to flatten and save.
        insert_only: When True, a key that already has a row is not overwritten (checked in the same transaction).
    """
    try:
        url = _sync_url_for(project_dir)
    except UnsupportedDatabaseError as exc:
        _warn_once(f"Configuration was not saved: {exc}")
        return
    db_file = _sqlite_file(url)
    if url.get_backend_name() == "sqlite" and (db_file is None or not db_file.exists()):
        log.debug("db_loader.db_file_missing", project_dir=str(project_dir))
        return
    flat = _flatten_config_dict(config)
    if not flat:
        return

    try:
        from sqlalchemy import create_engine

        engine = create_engine(url, **_engine_kwargs(url))
        try:
            _save_within_transaction(engine, config, flat, insert_only=insert_only)
        finally:
            engine.dispose()
        touch_settings_stamp(project_dir)
    except Exception:  # noqa: BLE001 (config save is best-effort; the caller re-reads what was stored)
        log.warning("db_loader.save_sync_failed", exc_info=True)


def _flatten_config_dict(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into dot-notation keys for DB storage.

    Example: {"task_source": {"type": "github"}} -> {"task_source.type": "github"}
    Scalar top-level values are stored as-is: {"github_repo": "a/b"} -> {"github_repo": "a/b"}
    """
    flat: dict[str, Any] = {}
    for key, value in config.items():
        full_key = key if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(_flatten_config_dict(value, full_key))
        else:
            flat[full_key] = value
    return flat


class UnsupportedDatabaseError(RuntimeError):
    """The configured database cannot be read by the synchronous config bridge.

    The message names the dialect or the missing package, never the URL, so it
    is safe to log and to return to a caller (the URL may carry a password).
    """


# Async driver name (as `sova.db.session._get_database_url` returns it) to the
# sync driver the config bridge opens. PostgreSQL names `psycopg` explicitly
# rather than relying on SQLAlchemy's default driver for a bare `postgresql://`.
_PG_SYNC_DRIVERNAME = "postgresql+psycopg"
_SYNC_DRIVERNAMES = {
    "sqlite": "sqlite",
    "sqlite+aiosqlite": "sqlite",
    "postgresql": _PG_SYNC_DRIVERNAME,
    "postgresql+asyncpg": _PG_SYNC_DRIVERNAME,
    _PG_SYNC_DRIVERNAME: _PG_SYNC_DRIVERNAME,
}

# PostgreSQL has no cheap file stamp, so a cached config is trusted for this long.
# In-process writers invalidate explicitly; a write from another process shows up
# within this window (docs/database-guidelines.md, "Config Cache").
PG_CONFIG_CACHE_TTL_S = 5.0

# A SQLite database is stamped by a small settings stamp file (see ``touch_settings_stamp``), which
# only a settings writer touches, so run output, TaskRun and cost writes to the same WAL database do
# not invalidate the cache. A writer that never touches it (the ``sqlite3`` shell) is picked up
# by this TTL instead.
SQLITE_CONFIG_CACHE_TTL_S = 60.0

# Suffix of the stamp file kept beside a SQLite database (``sova.db.settings-stamp``).
SETTINGS_STAMP_SUFFIX = ".settings-stamp"

# After a failed database read, the config served in its place is reused for a window before
# the next read attempt (one failed read per window, not one per call, during an outage). The
# window starts at the base, doubles with each consecutive failure up to the maximum, and
# resets on the first successful read. The base is longer than the sync connect timeout, so
# the event loop is blocked for a small fraction of the outage rather than about half of it.
DB_FAILURE_BACKOFF_S = 15.0
DB_FAILURE_BACKOFF_MAX_S = 120.0
PG_CONNECT_TIMEOUT_S = 2


def db_failure_backoff(consecutive_failures: int) -> float:
    """The backoff window after *consecutive_failures* failed reads in a row (1 for the first)."""
    exponent = max(consecutive_failures - 1, 0)
    return min(DB_FAILURE_BACKOFF_S * (2**exponent), DB_FAILURE_BACKOFF_MAX_S)


_warned_once: set[str] = set()
_warned_lock = threading.Lock()
_read_state = threading.local()


def _warn_once(message: str) -> None:
    """Log *message* at error level once per process (the same problem recurs on every load)."""
    with _warned_lock:
        if message in _warned_once:
            return
        _warned_once.add(message)
    log.error(message)


@functools.lru_cache(maxsize=1)
def _psycopg_available() -> bool:
    """Whether the PostgreSQL sync driver is installed (cached: ``config_fingerprint`` asks on every load)."""
    return importlib.util.find_spec("psycopg") is not None


def _async_to_sync_url(url: str) -> URL:
    """Map a database URL from ``_get_database_url`` to the URL the sync bridge opens.

    Returns a ``URL`` object rather than a string so a password never has to be
    rendered into text. Raises ``UnsupportedDatabaseError`` for a dialect with
    no mapping, or for PostgreSQL when the sync driver is not installed.
    """
    try:
        parsed = make_url(url)
    except ArgumentError as exc:
        raise UnsupportedDatabaseError("SOVA_DATABASE_URL is not a valid database URL") from exc
    drivername = _SYNC_DRIVERNAMES.get(parsed.drivername)
    if drivername is None:
        raise UnsupportedDatabaseError(
            f"Database dialect {parsed.drivername!r} is not supported for configuration; "
            "settings stored there cannot be read back"
        )
    if drivername == _PG_SYNC_DRIVERNAME and not _psycopg_available():
        raise UnsupportedDatabaseError(
            "The PostgreSQL sync driver 'psycopg' is not installed, so settings stored in "
            "PostgreSQL cannot be read back. Install it with: pip install 'sova[postgres]'"
        )
    if drivername == _PG_SYNC_DRIVERNAME:
        parsed = _asyncpg_query_to_libpq(parsed)
    return parsed.set(drivername=drivername)


# asyncpg-only URL query keys: libpq (behind psycopg) rejects them, and they tune the async
# driver (statement cache, timeouts), not which database is read, so the sync URL drops them.
_ASYNCPG_ONLY_QUERY_KEYS = (
    "prepared_statement_cache_size",
    "prepared_statement_name_func",
    "statement_cache_size",
    "max_cached_statement_lifetime",
    "max_cacheable_statement_size",
    "command_timeout",
)

# asyncpg's ``ssl=<value>`` spelled as libpq's ``sslmode``.
_ASYNCPG_SSL_TO_SSLMODE = {
    "true": "require",
    "false": "disable",
    "disable": "disable",
    "allow": "allow",
    "prefer": "prefer",
    "require": "require",
    "verify-ca": "verify-ca",
    "verify-full": "verify-full",
}


def _asyncpg_query_to_libpq(url: URL) -> URL:
    """Rewrite an asyncpg URL's query string into one libpq accepts.

    Translates ``ssl=<mode>`` to ``sslmode`` and drops asyncpg-only keys. A value that
    cannot be translated raises ``UnsupportedDatabaseError`` naming the parameter only
    (never the URL, which may carry a password).
    """
    query = dict(url.query)
    ssl = query.get("ssl")
    if ssl is not None:
        mode = _ASYNCPG_SSL_TO_SSLMODE.get(ssl.lower()) if isinstance(ssl, str) else None
        if mode is None:
            raise UnsupportedDatabaseError(
                "The 'ssl' parameter of SOVA_DATABASE_URL has a value that cannot be translated "
                "for the sync PostgreSQL driver; use sslmode=<mode> instead"
            )
        url = url.difference_update_query(["ssl"])
        if "sslmode" not in query:
            url = url.update_query_dict({"sslmode": mode})
    dropped = [key for key in _ASYNCPG_ONLY_QUERY_KEYS if key in query]
    return url.difference_update_query(dropped) if dropped else url


def _sync_url_for(project_dir: Path | None) -> URL:
    """The sync URL for the database ``get_session()`` writes to (same resolution, no mkdir)."""
    return _async_to_sync_url(_get_database_url(project_dir, create_dirs=False))


def _sqlite_file(url: URL) -> Path | None:
    """The file a sync SQLite URL names, or None for an in-memory database."""
    if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:"):
        return None
    return Path(url.database)


def config_db_unreadable_reason(project_dir: Path | None) -> str | None:
    """Why settings written to this project's database could not be read back, else None.

    A write path calls this first: persisting a value that ``load_config()`` will
    never see must fail loudly rather than report success.
    """
    try:
        _sync_url_for(project_dir)
    except UnsupportedDatabaseError as exc:
        return str(exc)
    return None


def _file_stamp(path: Path) -> tuple[int, int, int] | None:
    """(mtime_ns, size, inode) of *path*, or None when it is absent (not an error)."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


def settings_stamp_file(project_dir: Path | None) -> Path | None:
    """The settings stamp file beside the project's SQLite database, or None (remote or in-memory database)."""
    try:
        url = _sync_url_for(project_dir)
    except UnsupportedDatabaseError:
        return None
    db_file = _sqlite_file(url)
    if db_file is None:
        return None
    return db_file.with_name(db_file.name + SETTINGS_STAMP_SUFFIX)


def touch_settings_stamp(project_dir: Path | None) -> None:
    """Mark the settings in a SQLite database as changed, so other processes rebuild their cached config.

    Call after the settings write has committed (``invalidate_config_cache`` does). The stamp is
    replaced rather than rewritten, so its inode changes even on a filesystem with coarse
    timestamps. A failure is logged and left to ``SQLITE_CONFIG_CACHE_TTL_S`` to heal.
    """
    stamp = settings_stamp_file(project_dir)
    if stamp is None or not stamp.parent.is_dir():
        return
    tmp = stamp.with_name(f"{stamp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(str(time.time_ns()), encoding="utf-8")
        os.replace(tmp, stamp)
    except OSError:
        log.warning("db_loader.settings_stamp_failed", exc_info=True)
        tmp.unlink(missing_ok=True)


def config_fingerprint(project_dir: Path) -> tuple[tuple[Any, ...], float | None]:
    """A cheap staleness stamp for ``load_config(project_dir)``, plus a cache TTL (None for no limit).

    Covers every input of the load that can change without this process knowing:
    the ``SOVA_*`` environment and the settings. A SQLite database is
    stamped by its inode (a replaced file) and its settings stamp file, never by the
    database or its ``-wal`` sidecar: in WAL mode every run-output, TaskRun or cost write
    changes those, which would make nearly every call on a busy server a cache miss.
    A remote database has no file to stamp, so it returns a short TTL instead; a SQLite
    database gets a long one as a backstop for a writer that does not touch the stamp.
    """
    env = hash(tuple(sorted((key, val) for key, val in os.environ.items() if key.upper().startswith("SOVA_"))))
    try:
        url = _sync_url_for(project_dir)
    except UnsupportedDatabaseError:
        return (env, "unsupported"), None
    if url.get_backend_name() != "sqlite":
        return (env, "remote", url.render_as_string(hide_password=True)), PG_CONFIG_CACHE_TTL_S
    db_file = _sqlite_file(url)
    if db_file is None:
        return (env, "memory"), None
    db_stamp = _file_stamp(db_file)
    stamp = _file_stamp(db_file.with_name(db_file.name + SETTINGS_STAMP_SUFFIX))
    return (env, str(db_file), db_stamp[2] if db_stamp else None, stamp), SQLITE_CONFIG_CACHE_TTL_S


def reset_db_read_failure() -> None:
    """Forget a previous failed DB read on this thread (call before a fresh config build)."""
    _read_state.failed = False


def db_read_failed() -> bool:
    """True when a DB read on this thread since the last reset hit an unexpected error.

    Missing database, missing table and an empty table are not failures: they
    mean "no stored settings". A locked or unreachable database is.
    """
    return bool(getattr(_read_state, "failed", False))


def _settings_rows_only() -> tuple[Any, ...]:
    """The conditions that leave the retired and internal rows out of a ``project_settings`` query."""
    key = ProjectSetting.__table__.c.key
    return (~key.startswith(_RETIRED_KEY_PREFIX), key != _RETIRED_KEY, ~key.startswith(INTERNAL_KEY_PREFIX))


def stored_row_text(project_dir: Path, key: str) -> tuple[bool, str | None]:
    """Whether a settings table exists, and the JSON text of *key*'s row in it (None without that row).

    Raises instead of answering for a database it cannot read: ``UnsupportedDatabaseError``, ``SQLAlchemyError``.
    """
    from sqlalchemy import create_engine, inspect

    url = _sync_url_for(project_dir)
    db_file = _sqlite_file(url)
    if url.get_backend_name() == "sqlite" and (db_file is None or not db_file.exists()):
        return False, None
    engine = create_engine(url, **_engine_kwargs(url))
    try:
        with engine.connect() as conn:
            if not inspect(conn).has_table(ProjectSetting.__tablename__):
                return False, None
            return True, conn.execute(select(ProjectSetting.value).where(ProjectSetting.key == key)).scalar()
    finally:
        engine.dispose()


def insert_missing_settings(
    project_dir: Path, marker_key: str, marker: Any, build: Callable[[dict[str, str]], dict[str, Any]]
) -> bool:
    """Store *marker* and the rows *build* returns in one transaction; no existing row is changed or deleted.

    False, with nothing written, when *marker_key* is already stored. *build* gets the stored settings as ``{key: JSON
    text}`` and returns ``{key: value}``; an exception from it rolls everything back. The marker goes in first: its
    unique key is what makes a second process wait for this transaction, and then lose. Raises on any failure.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.dialects import postgresql, sqlite

    url = _sync_url_for(project_dir)
    dialect_insert = sqlite.insert if url.get_backend_name() == "sqlite" else postgresql.insert
    table = ProjectSetting.__table__

    def insert_row(conn: Any, key: str, value: Any) -> bool:
        statement = dialect_insert(table).values(key=key, value=json.dumps(value)).on_conflict_do_nothing()
        return conn.execute(statement.returning(table.c.id)).first() is not None

    engine = create_engine(url, **_engine_kwargs(url))
    try:
        with engine.begin() as conn:
            if not insert_row(conn, marker_key, marker):
                return False
            rows = conn.execute(select(table.c.key, table.c.value).where(*_settings_rows_only()))
            for key, value in build({row.key: row.value for row in rows}).items():
                insert_row(conn, key, value)
        return True
    finally:
        engine.dispose()


def _read_setting_rows(project_dir: Path | str | None, *, flag_failure: bool) -> list[Any] | None:
    """Every ``project_settings`` row but the retired and internal ones, or None when they could not be read.

    A missing database file and a pre-migration database without the table hold no rows (``[]``). None is an
    unsupported dialect (logged once) or a read error, which *flag_failure* also records for ``db_read_failed()``.
    """
    try:
        url = _sync_url_for(Path(project_dir) if project_dir is not None else None)
    except UnsupportedDatabaseError as exc:
        _warn_once(str(exc))
        return None
    db_file = _sqlite_file(url)
    if url.get_backend_name() == "sqlite" and (db_file is None or not db_file.exists()):
        return []

    try:
        from sqlalchemy import create_engine, inspect
        from sqlalchemy import select as sa_select

        engine = create_engine(url, **_engine_kwargs(url))
        try:
            with engine.connect() as conn:
                # has_table, not a probe SELECT caught as OperationalError: a locked or dropped
                # connection must reach the handler below and be flagged, not read as "no table".
                if not inspect(conn).has_table(ProjectSetting.__tablename__):
                    return []

                statement = sa_select(ProjectSetting.__table__).where(*_settings_rows_only())
                return list(conn.execute(statement.order_by(ProjectSetting.__table__.c.key)))
        finally:
            engine.dispose()
    except Exception:  # noqa: BLE001 (any DB failure degrades to the other layers; flagged for the cache)
        if flag_failure:
            _read_state.failed = True
        log.debug("db_loader.load_skipped", exc_info=True)
        return None


def _try_load_from_db(project_dir: Path | str | None) -> dict[str, Any] | None:
    """Sync bridge: load config from DB if possible.

    Reads the database ``get_session()`` writes to (``SOVA_DATABASE_URL`` first).
    Returns None (fallback to the non-DB layers) when:
    - The DB file does not exist on disk
    - The table does not exist (pre-migration DB)
    - The DB dialect or sync driver is unsupported (logged once as an error)
    - The DB is unreachable (flagged via ``db_read_failed()``)
    - Any other error
    """
    rows = _read_setting_rows(project_dir, flag_failure=True)
    if not rows:
        return None
    return _rows_to_nested(rows)


def read_stored_settings(project_dir: Path | str | None) -> dict[str, Any] | None:
    """The settings stored for this project as ``{dotted key: value}``, one entry per row, or None if unreadable.

    A row whose value is not valid JSON is kept with its raw text, since it is still stored. An empty table is
    ``{}``; a missing database or table is ``{}`` too (nothing is stored).
    """
    rows = _read_setting_rows(project_dir, flag_failure=False)
    if rows is None:
        return None
    stored: dict[str, Any] = {}
    for row in rows:
        try:
            stored[row.key] = json.loads(row.value)
        except (json.JSONDecodeError, TypeError):
            stored[row.key] = row.value
    return stored


def _engine_kwargs(url: URL) -> dict[str, Any]:
    """Keyword arguments for the sync bridge's engine (SQLite needs a thread and lock timeout)."""
    if url.get_backend_name() == "sqlite":
        return {"connect_args": {"check_same_thread": False, "timeout": 5}}
    if "connect_timeout" in url.query:
        return {}  # an explicit operator value is not clamped to the default
    return {"connect_args": {"connect_timeout": PG_CONNECT_TIMEOUT_S}}
