"""The one-time import of a project's old ``sova.toml`` into its settings database.

SOVA keeps its settings in the database. This module is the only reader of the file that used to hold them: the
first use of a project that still has it inserts the values the database lacks, stores a marker in the same
transaction, and then moves the file to ``.claude/sova.toml.old``, which nothing reads. Once the marker is stored the
file is never read for values again, whether or not it could be moved.

Errors and log lines name the file, the kind of failure and setting keys, never a value: a parser message or a
database error can quote one.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
import threading
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from sova.config.commit_lists import _has_git_ancestor, _run_git
from sova.config.models import ProjectConfig
from sova.config.root import owning_config_dir
from sova.utils.git_exclude import append_exclude_entries, escape_gitignore
from sova.utils.logging import get_logger

log = get_logger(component="config.legacy_toml")

LEGACY_CONFIG_FILE = "sova.toml"
ARCHIVE_PATH = ".claude/sova.toml.old"

# Stored with the imported values, holding the project's directory. The ``internal.`` prefix keeps the row out of the
# config, Settings and Reset (``db_loader.INTERNAL_KEY_PREFIX``).
IMPORT_MARKER_KEY = "internal.legacy_config_import"
# Why the import could not move the file, so that a later process (``sova doctor``) can still name the failure.
MOVE_FAILURE_KEY = "internal.legacy_config_not_moved"

_PARSE_POSITION_RE = re.compile(r"\(at (line \d+, column \d+|end of document)\)$")


class LegacyConfigError(RuntimeError, ValueError):
    """The file's values could not be imported, so the project has no complete config to load.

    A ``RuntimeError`` as every rejected config is, and a ``ValueError`` as a malformed file has always been, so each
    caller that handles either keeps handling it. The message is safe to log and to print: the file, the kind of
    failure and setting keys. ``unavailable`` is True when the database is what failed, so a retry can succeed with
    nothing edited.
    """

    def __init__(self, path: Path, reason: str, *, unavailable: bool = False) -> None:
        super().__init__(f"Could not import {path} into the settings database: {reason}")
        self.path = path
        self.reason = reason
        self.unavailable = unavailable


class ImportStatus(StrEnum):
    ABSENT = "absent"
    # Nothing to import into yet: ``values`` holds what the file sets, and the file stays for a later call.
    NO_DATABASE = "no_database"
    IMPORTED = "imported"
    # An earlier call imported it (or another process just did) and the file is still there.
    ALREADY_IMPORTED = "already_imported"


@dataclass(frozen=True)
class ImportResult:
    status: ImportStatus
    values: dict[str, Any] = field(default_factory=dict)


# Imports of this process are serialized, so a second thread never sees the file between the commit and the move.
# Re-entrant, so a config read from inside the import could not deadlock.
_import_lock = threading.RLock()
# Projects whose marker this process has seen: a database outage must not turn their leftover file into an error.
_known_imported: set[Path] = set()
_logged: set[tuple[str, str]] = set()


def has_legacy_config(project_dir: Path) -> bool:
    """Whether the file is there, readable or not (a dangling link counts: it must fail, not read as absent)."""
    return os.path.lexists(project_dir / LEGACY_CONFIG_FILE)


def import_legacy_config(project_dir: Path) -> ImportResult:
    """Import *project_dir*'s old config file into its settings database, once.

    Call it before anything reads stored settings; without the file it costs one ``lstat``. A linked worktree uses
    the main project root's file, never its own checkout's copy. A file that cannot be moved after the import is
    logged, not an error. Raises ``LegacyConfigError`` when the values could not be imported: nothing is stored then,
    and the file stays.
    """
    root = owning_config_dir(project_dir)
    if not has_legacy_config(root):
        return ImportResult(ImportStatus.ABSENT)
    with _import_lock:
        try:
            return _import(root, root / LEGACY_CONFIG_FILE)
        except LegacyConfigError as exc:
            if _first_time("failed", str(exc)):
                log.error("legacy_config.import_failed", path=str(exc.path), reason=exc.reason)
            # The frames below hold the parsed file: a traceback renderer that prints locals must not reach them.
            raise exc.with_traceback(None) from None


def left_in_place_reason(project_dir: Path) -> str | None:
    """Why the imported file is still there: what stops a move, else the failure the import met; None if unknown."""
    root = owning_config_dir(project_dir)
    return _move_obstacle(root) or _recorded_move_failure(root)


def _recorded_move_failure(root: Path) -> str | None:
    from sqlalchemy.exc import SQLAlchemyError

    from sova.config.db_loader import UnsupportedDatabaseError, stored_row_text

    try:
        text = stored_row_text(root, MOVE_FAILURE_KEY)[1]
        reason = json.loads(text) if text is not None else None
    except (UnsupportedDatabaseError, SQLAlchemyError, sqlite3.Error, OSError, json.JSONDecodeError) as exc:
        log.debug("legacy_config.move_failure_unreadable", error=type(exc).__name__)
        return None
    return reason if isinstance(reason, str) else None


def _move_obstacle(root: Path) -> str | None:
    """Why the file must not or cannot be moved to the archive, or None when nothing known stops it."""
    if os.path.lexists(root / ARCHIVE_PATH):
        return f"{ARCHIVE_PATH} already exists"
    if not _has_git_ancestor(root):
        return None
    try:
        listed = _run_git(root, ["ls-files", "--", LEGACY_CONFIG_FILE])
    except OSError:
        return "git could not say whether it is tracked"
    if not listed.success:
        return "git could not say whether it is tracked"
    return "it is tracked by git" if listed.stdout.strip() else None


def _import(root: Path, path: Path) -> ImportResult:
    from sqlalchemy.exc import SQLAlchemyError

    from sova.config.db_loader import UnsupportedDatabaseError, insert_missing_settings, stored_row_text

    database_errors = (SQLAlchemyError, sqlite3.Error, OSError)
    try:
        has_table, marker = stored_row_text(root, IMPORT_MARKER_KEY)
    except UnsupportedDatabaseError as exc:
        raise LegacyConfigError(path, str(exc), unavailable=True) from None
    except database_errors as exc:
        if root in _known_imported:
            return ImportResult(ImportStatus.ALREADY_IMPORTED)
        raise LegacyConfigError(path, f"the database cannot be read ({type(exc).__name__})", unavailable=True) from None

    if marker is not None:
        _refuse_another_projects_marker(root, path, marker)
        _known_imported.add(root)
        _log_left_in_place(path, "this project's settings were already imported")
        return ImportResult(ImportStatus.ALREADY_IMPORTED)

    values = _read_values(path)
    if values is None:
        return ImportResult(ImportStatus.ABSENT)
    if not has_table:
        log.debug("legacy_config.no_database_yet", path=str(path))
        return ImportResult(ImportStatus.NO_DATABASE, values)

    inserted: list[str] = []

    def build(stored: dict[str, str]) -> dict[str, Any]:
        rows = _missing_rows(path, values, stored)
        inserted.extend(rows)
        return rows

    try:
        won = insert_missing_settings(root, IMPORT_MARKER_KEY, str(root), build)
        if not won:
            _refuse_another_projects_marker(root, path, stored_row_text(root, IMPORT_MARKER_KEY)[1])
    except database_errors as exc:
        raise LegacyConfigError(
            path, f"the database cannot be written ({type(exc).__name__})", unavailable=True
        ) from None
    _known_imported.add(root)
    if not won:
        # Another process stored the marker first; moving the file is its job.
        return ImportResult(ImportStatus.ALREADY_IMPORTED if has_legacy_config(root) else ImportStatus.ABSENT)

    from sova.config.loader import invalidate_config_cache

    invalidate_config_cache(root)
    log.info("legacy_config.imported", path=str(path), settings=len(inserted))
    reason = _archive(root, path)
    if reason is not None:
        _log_left_in_place(path, reason)
    return ImportResult(ImportStatus.IMPORTED)


def _refuse_another_projects_marker(root: Path, path: Path, marker: str | None) -> None:
    """Raise when the database holds the import of another project, so this file was never imported.

    Only a database ``SOVA_DATABASE_URL`` names can be shared, which SOVA does not support. A marker naming a
    directory that is gone is this project's own from before it was moved.
    """
    if marker is None or not os.environ.get("SOVA_DATABASE_URL"):
        return
    try:
        owner = json.loads(marker)
    except json.JSONDecodeError:
        return
    if isinstance(owner, str) and owner != str(root) and os.path.isdir(owner):
        raise LegacyConfigError(
            path,
            f"the database SOVA_DATABASE_URL names already holds the settings of {owner}; "
            "each project needs its own database",
        )


def _archive(root: Path, path: Path) -> str | None:
    """Move the imported file to the archive path; the reason it stays when it could not or must not be moved."""
    from sova.config.db_loader import _save_config_to_db_sync

    reason = _move_obstacle(root)
    if reason is not None:
        return reason
    archive = root / ARCHIVE_PATH
    try:
        archive.parent.mkdir(exist_ok=True)
        path.rename(archive)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not has_legacy_config(root):
            return None
        reason = f"it could not be moved to {ARCHIVE_PATH} ({type(exc).__name__})"
        _save_config_to_db_sync(root, {MOVE_FAILURE_KEY: reason})
        return reason
    log.info("legacy_config.archived", path=str(path), archive=str(archive))
    _exclude_archive(root)
    return None


def _exclude_archive(root: Path) -> None:
    """Keep the archive, which can hold a plaintext token, out of the operator's own ``git add``.

    Only ``sova install`` lists SOVA's runtime files, and a project installed earlier may ignore just ``sova.toml``.
    """
    if not _has_git_ancestor(root):
        return
    try:
        result = _run_git(root, ["rev-parse", "--git-path", "info/exclude", "--show-prefix"])
        lines = result.stdout.splitlines() if result.success else []
        if lines and lines[0].strip():
            prefix = escape_gitignore(lines[1]) if len(lines) > 1 else ""
            if append_exclude_entries(root / lines[0].strip(), [f"/{prefix}{ARCHIVE_PATH}"]) is not None:
                return
    except OSError as exc:
        log.debug("legacy_config.exclude_failed", error=type(exc).__name__)
    log.warning("legacy_config.archive_not_excluded", archive=str(root / ARCHIVE_PATH))


def _log_left_in_place(path: Path, reason: str) -> None:
    if _first_time("left_in_place", str(path)):
        log.warning(
            "legacy_config.no_longer_read",
            path=str(path),
            reason=reason,
            hint="SOVA reads settings from the database only; the file can be deleted",
        )


def _first_time(kind: str, subject: str) -> bool:
    if (kind, subject) in _logged:
        return False
    _logged.add((kind, subject))
    return True


def _read_values(path: Path) -> dict[str, Any] | None:
    """The settings the file holds, nested and under their current names; None when another process just moved it."""
    try:
        data = tomllib.loads(path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        if not os.path.lexists(path):
            return None
        raise LegacyConfigError(path, "it is a link to a file that does not exist") from None
    except OSError as exc:
        raise LegacyConfigError(path, f"the file cannot be read ({type(exc).__name__})") from None
    except UnicodeDecodeError:
        raise LegacyConfigError(path, "the file is not valid UTF-8 (UnicodeDecodeError)") from None
    except (tomllib.TOMLDecodeError, RecursionError) as exc:
        position = _PARSE_POSITION_RE.search(str(exc))
        where = f" at {position.group(1)}" if position else ""
        raise LegacyConfigError(path, f"the file is not valid TOML ({type(exc).__name__}{where})") from None
    if not isinstance(data.get("project", {}), dict):
        raise LegacyConfigError(path, "'project' is not a table")
    values = _flatten_toml(data)
    _migrate_deprecated_keys(values)
    # An unknown root key and an empty section set nothing, so neither may become a row.
    return {key: value for key, value in values.items() if key in ProjectConfig.model_fields and value != {}}


def _missing_rows(path: Path, values: dict[str, Any], stored: dict[str, str]) -> dict[str, Any]:
    """The rows to insert so that the database alone gives the config that file and database give together.

    *stored* maps each stored key to its JSON text. Refuses, naming the keys, when the merged config is one
    ``load_config()`` rejects, or when a value has no row it could be stored in without changing an existing one.
    """
    from sova.config.loader import blocking_config_errors

    decoded: dict[str, Any] = {}
    unreadable: set[str] = set()
    for key, raw in stored.items():
        try:
            decoded[key] = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            unreadable.add(key)
    in_database = _nest(decoded)
    errors = blocking_config_errors(_deep_merge(values, in_database))
    if errors:
        raise LegacyConfigError(path, f"the configuration is invalid: {', '.join(errors)}")

    # The text the rows will hold, so a TOML date compares equal to what is read back.
    values = json.loads(json.dumps(values, default=str))
    rows: dict[str, Any] = {}
    _collect_missing(values, in_database, "", rows)
    writable = {key: value for key, value in rows.items() if key not in unreadable}
    wanted = _leaves(_deep_merge(values, in_database))
    result = _leaves(_nest({**writable, **decoded}))
    lost = sorted(key for key in wanted.keys() | result.keys() if wanted.get(key) != result.get(key))
    if lost:
        raise LegacyConfigError(path, f"a stored row is in the way of: {', '.join(lost)}")
    return rows


def _collect_missing(values: dict[str, Any], in_database: dict[str, Any], prefix: str, rows: dict[str, Any]) -> None:
    """Add to *rows* what *values* sets and *in_database* does not, one row per entry as settings are stored."""
    dotted: dict[str, Any] = {}
    for key, value in values.items():
        if key in in_database:
            if isinstance(value, dict) and isinstance(in_database[key], dict):
                _collect_missing(value, in_database[key], f"{prefix}{key}.", rows)
        elif "." in key:
            dotted[key] = value
        else:
            rows.update(_rows_for(f"{prefix}{key}", value))
    if dotted:
        # A dot in the row key would read back as nesting, so these entries go into the mapping's own row.
        rows[prefix.removesuffix(".")] = dotted


def _rows_for(key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not value or any("." in name for name in value):
        return {key: value}
    rows: dict[str, Any] = {}
    for name, item in value.items():
        rows.update(_rows_for(f"{key}.{name}", item))
    return rows


def _nest(rows: dict[str, Any]) -> dict[str, Any]:
    """The nested settings the loader builds from *rows*: a mapping's own row first, then the rows under it."""
    from sova.config.db_loader import _set_nested

    nested: dict[str, Any] = {}
    for key in sorted(rows):
        _set_nested(nested, key, copy.deepcopy(rows[key]))
    return nested


def _leaves(nested: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Each leaf (an empty mapping included) as JSON text under its dotted key; text, so NaN equals NaN."""
    leaves: dict[str, str] = {}
    for key, value in nested.items():
        if isinstance(value, dict) and value:
            leaves.update(_leaves(value, f"{prefix}{json.dumps(key) if '.' in key else key}."))
        else:
            leaves[f"{prefix}{json.dumps(key) if '.' in key else key}"] = json.dumps(value, sort_keys=True)
    return leaves


# Frozen: the sections an old file can hold. One added since was never written to such a file, so it stays out.
_NESTED_SECTIONS = (
    "llm",
    "task_source",
    "agent",
    "codex",
    "review",
    "develop",
    "validation",
    "ci",
    "confidence",
    "watch",
    "worktree",
    "commit",
    "triage",
    "roles",
    "pipeline",
    "pipelines",
    "spec",
    "notification",
    "server",
    "external_reviews",
    "ldap",
    "egress",
    "security",
    "dashboard",
    "mcp",
    "testing",
    "output",
    "feed",
    "conversation",
    "monitoring",
    "knowledge",
    "integration",
    "rtk",
    "compression",
    "coderabbit_quota",
    "pr_monitor",
    "supervisor",
    "runaway",
    "memory_guard",
    "network_guard",
    "recovery",
    "watchdog",
    "fleet",
    "awareness",
    "oversight",
    "a2a",
    "conflict_resolution",
    "dependency_health",
)


_RESOURCES_TO_MEMORY_GUARD = {
    "memory_block_threshold_gb": "block_threshold_gb",
    "memory_warn_threshold_gb": "warn_threshold_gb",
}


def _migrate_resources_section(data: dict[str, Any], result: dict[str, Any]) -> None:
    """Migrate the deprecated [resources] section into [memory_guard], whose own values win."""
    resources = data.get("resources")
    if not isinstance(resources, dict):
        return
    guard = result.setdefault("memory_guard", {})
    if not isinstance(guard, dict):
        return
    for old_key, new_key in _RESOURCES_TO_MEMORY_GUARD.items():
        if old_key in resources and new_key not in guard:
            guard[new_key] = resources[old_key]


def _root_level_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Keys outside any [section], limited to known fields so a typo or custom key cannot fail validation."""
    sections = {*_NESTED_SECTIONS, "project"}
    return {key: value for key, value in data.items() if key in ProjectConfig.model_fields and key not in sections}


def _flatten_toml(data: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested TOML sections into ProjectConfig fields.

    Maps TOML sections like [task_source], [agent], [review] to their
    corresponding nested Pydantic models.
    """
    # Top-level [project] section maps to root fields
    result: dict[str, Any] = dict(data.get("project", {}).items())
    result.update({section: data[section] for section in _NESTED_SECTIONS if section in data})
    _migrate_resources_section(data, result)
    for key, value in _root_level_fields(data).items():
        result.setdefault(key, value)
    return result


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge overrides into base. Lists are replaced wholesale, not merged."""
    result = dict(base)
    for key, override_val in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(override_val, dict):
            result[key] = _deep_merge(result[key], override_val)
        else:
            result[key] = override_val
    return result


def _migrate_deprecated_keys(flat: dict[str, Any]) -> None:
    """Migrate deprecated config keys to their replacements."""
    commit = flat.get("commit")
    if isinstance(commit, dict) and "no_ai_coauthor" in commit:
        old_val = commit.pop("no_ai_coauthor")
        if "ai_coauthor" not in commit:
            commit["ai_coauthor"] = not old_val

    spec = flat.get("spec")
    if isinstance(spec, dict) and "auto_approve_threshold" in spec:
        old_val = spec.pop("auto_approve_threshold")
        if "auto_approve_simple" not in spec:
            spec["auto_approve_simple"] = old_val not in ("never", "none")

    pipeline = flat.get("pipeline")
    if isinstance(pipeline, dict):
        # Removed: the auto-retry system these fields configured was deleted in
        # v0.x. No replacement; a stale value is simply dropped.
        pipeline.pop("max_retries", None)
        pipeline.pop("retry_delay_seconds", None)

    fleet = flat.get("fleet")
    if isinstance(fleet, dict):
        # Removed with the hub telemetry. Its [telemetry] section never gets here: no config field has that name.
        fleet.pop("telemetry_window_days", None)
