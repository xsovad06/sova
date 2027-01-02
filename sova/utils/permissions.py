"""Agent permission management for .claude/settings.json."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from sova.utils.logging import get_logger

log = get_logger(component="utils.permissions")
# No warning in this module passes ``exc_info=True``: settings.json can hold an ``env`` block with credentials, and a
# renderer that shows frame locals would print the raw text these frames hold. A ``UnicodeDecodeError`` also carries the
# whole file in ``.object``. ``str(exc)`` names the cause without those values (docs/error-handling-guidelines.md).

_REQUIRED_PERMISSIONS = ["Bash(*)", "Read(*)", "Edit(*)", "Write(*)"]
_SETTINGS_FILENAME = "settings.json"
_ADDED_MARKER_FILENAME = ".sova-added-permissions.json"
_ALLOW_NOT_HASHABLE_EVENT = "permissions.allow_not_hashable"


class PermissionRemovalResult(str, Enum):
    """Outcome of an attempted removal of SOVA-added permission entries.

    A bare bool would make a settings.json read/write failure indistinguishable
    from "nothing recorded as added", so a caller checking only truthiness could
    report uninstall cleanup as complete when the file was never touched.
    """

    CHANGED = "changed"
    UNCHANGED = "unchanged"
    ERROR = "error"


def inject_agent_permissions(claude_dir: Path) -> bool:
    """Add agent permission entries to .claude/settings.json, keeping the user's own.

    The entries that were new are recorded in a marker file, so remove_agent_permissions() leaves an identical one that
    predates SOVA. Returns True if permissions were added, False if already present or on error.
    """
    settings_path = claude_dir / _SETTINGS_FILENAME

    try:
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            log.warning("permissions.settings_malformed", path=str(settings_path))
            return False

        if not isinstance(data, dict):
            log.warning("permissions.settings_malformed", path=str(settings_path))
            return False

        permissions = data.setdefault("permissions", {})
        if not isinstance(permissions, dict):
            log.warning("permissions.permissions_type_unexpected", path=str(settings_path))
            return False

        allow = permissions.setdefault("allow", [])
        if not isinstance(allow, list):
            log.warning("permissions.allow_type_unexpected", path=str(settings_path))
            return False

        try:
            existing_set = set(allow)
        except TypeError:
            log.warning(_ALLOW_NOT_HASHABLE_EVENT, path=str(settings_path))
            return False
        required_set = set(_REQUIRED_PERMISSIONS)
        if required_set.issubset(existing_set):
            log.debug("permissions.already_present", path=str(settings_path))
            return False

        added = [perm for perm in _REQUIRED_PERMISSIONS if perm not in existing_set]
        allow.extend(added)

        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        _record_added_permissions(claude_dir, added)
        return True
    except OSError as exc:
        log.warning("permissions.inject_failed", path=str(settings_path), error=str(exc))
        return False


def _record_added_permissions(claude_dir: Path, added: list[str]) -> None:
    """Persist exactly which permission entries this install added."""
    marker_path = claude_dir / _ADDED_MARKER_FILENAME
    try:
        combined = sorted(set(_read_added_permissions(marker_path)) | set(added))
        marker_path.write_text(json.dumps({"added": combined}, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        log.warning("permissions.record_added_failed", path=str(marker_path), error=str(exc))


def _read_added_permissions(marker_path: Path) -> list[str]:
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    added = data.get("added", [])
    if not isinstance(added, list):
        return []
    return [perm for perm in added if isinstance(perm, str)]


def _unlink_marker(marker_path: Path) -> None:
    try:
        marker_path.unlink(missing_ok=True)
    except OSError:
        log.debug("Failed to remove the agent permissions marker file", exc_info=True)


def check_agent_permissions(claude_dir: Path) -> tuple[bool, list[str]]:
    """Check if .claude/settings.json has all required agent permissions.

    Returns (has_all, missing) where:
    - has_all: True if all required permissions are present
    - missing: list of missing permission entries
    """
    settings_path = claude_dir / _SETTINGS_FILENAME

    try:
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return (False, _REQUIRED_PERMISSIONS.copy())

        if not isinstance(data, dict):
            return (False, _REQUIRED_PERMISSIONS.copy())

        permissions = data.get("permissions", {})
        if not isinstance(permissions, dict):
            return (False, _REQUIRED_PERMISSIONS.copy())

        allow = permissions.get("allow", [])
        if not isinstance(allow, list):
            return (False, _REQUIRED_PERMISSIONS.copy())

        try:
            existing_set = set(allow)
        except TypeError:
            log.warning(_ALLOW_NOT_HASHABLE_EVENT, path=str(settings_path))
            return (False, _REQUIRED_PERMISSIONS.copy())
        required_set = set(_REQUIRED_PERMISSIONS)
        missing = sorted(required_set - existing_set)

        return (len(missing) == 0, missing)
    except OSError:
        return (False, _REQUIRED_PERMISSIONS.copy())


def remove_agent_permissions(claude_dir: Path) -> PermissionRemovalResult:
    """Remove the agent permission entries SOVA itself added to .claude/settings.json.

    Only what inject_agent_permissions() recorded in its marker file goes; without a record this is a no-op rather than
    a guess. That is deliberately permanent for a project installed before the marker existed: its permissions are
    already present, so no later install records them, and uninstall leaves them in place.
    """
    marker_path = claude_dir / _ADDED_MARKER_FILENAME
    added = _read_added_permissions(marker_path)
    if not added:
        return PermissionRemovalResult.UNCHANGED

    settings_path = claude_dir / _SETTINGS_FILENAME

    try:
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            _unlink_marker(marker_path)
            return PermissionRemovalResult.UNCHANGED
        except UnicodeDecodeError as exc:
            # Undecodable is not the same as absent or malformed: the entries SOVA added are
            # probably still in the file, so keep the marker that records them and report the
            # failure instead of letting every later uninstall become a no-op.
            log.warning("permissions.remove_unreadable", path=str(settings_path), error=str(exc))
            return PermissionRemovalResult.ERROR

        if not isinstance(data, dict):
            return PermissionRemovalResult.UNCHANGED

        permissions = data.get("permissions", {})
        if not isinstance(permissions, dict):
            return PermissionRemovalResult.UNCHANGED

        allow = permissions.get("allow", [])
        if not isinstance(allow, list):
            return PermissionRemovalResult.UNCHANGED

        original_len = len(allow)
        try:
            added_set = set(added)
            allow[:] = [p for p in allow if p not in added_set]
        except TypeError:
            log.warning(_ALLOW_NOT_HASHABLE_EVENT, path=str(settings_path))
            return PermissionRemovalResult.ERROR

        if len(allow) == original_len:
            _unlink_marker(marker_path)
            return PermissionRemovalResult.UNCHANGED

        # Clean up empty structures
        if not allow:
            del permissions["allow"]
        if not permissions:
            del data["permissions"]

        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        log.warning("permissions.remove_failed", path=str(settings_path), error=str(exc))
        return PermissionRemovalResult.ERROR

    _unlink_marker(marker_path)
    return PermissionRemovalResult.CHANGED
