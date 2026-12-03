"""Dependency health for the dashboard: resolve the request's project and serialize its scan snapshot.

The scanner (manifests, registry and OSV lookups, urgency scoring and the per-project cache) is
``sova.awareness.dependency_scan``, which the awareness briefing reads too. This module adds the dashboard's
project resolution, the once-per-version warning for an unreadable manifest, and the JSON shapes.
"""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

from sova.awareness.dependency_scan import (
    DependencyHealthSnapshot,
    ManifestUnreadableError,
    PackageHealth,
    get_snapshot,
)
from sova.config import loader
from sova.config.context import resolve_project_dir_or_none
from sova.runs.pool import get_default_project_dir
from sova.utils.dedup_log import FileVersion, forget_under, warn_once_per_version
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.dependency_health")

# resolved path -> (mtime, size) of the unreadable manifest version already warned about
_warned_manifests: dict[str, FileVersion] = {}


class NoProjectSelectedError(Exception):
    """No project is selected for this request, so there is no manifest to scan."""


def _note_unreadable_manifest(path: Path) -> None:
    """Warn once per version of an undecodable manifest, then log at debug on repeats.

    The failure is not cached, so every page load rescans and reaches this again for the same file.
    A new save is a new version (mtime and size), so a still-broken re-save warns again. No traceback: the
    path and the exception's message already say everything, and the frames hold the manifest text.
    """
    warn_once_per_version(log, "dependency_health.manifest_unreadable", path, _warned_manifests)


async def get_project_snapshot(*, force_refresh: bool = False) -> DependencyHealthSnapshot:
    """Resolve the request's project, load its config and return its snapshot.

    The per-request project is only set by the multi-project middleware from a `/p/{slug}/`
    prefix; in single-project mode the single-project default (set at startup) is the fallback
    before treating this as "no project selected".

    Raises ``NoProjectSelectedError`` when no project resolves, and ``ManifestUnreadableError``
    (after noting it once per manifest version) when a manifest is not valid UTF-8. Any other failure
    propagates to the app's catch-all handler.
    """
    project_dir = resolve_project_dir_or_none(default_project_dir=get_default_project_dir())
    if project_dir is None:
        raise NoProjectSelectedError
    dh_cfg = loader.load_config(project_dir).dependency_health
    try:
        snapshot = await get_snapshot(
            project_dir,
            enabled=dh_cfg.enabled,
            cache_ttl_minutes=dh_cfg.cache_ttl_minutes,
            registry_timeout_seconds=dh_cfg.registry_timeout_seconds,
            force_refresh=force_refresh,
        )
    except ManifestUnreadableError as exc:
        _note_unreadable_manifest(exc.path)
        raise
    # Every manifest scanned cleanly, so none of this project's warned versions is current any more.
    forget_under(project_dir, _warned_manifests)
    return snapshot


def snapshot_to_dict(snapshot: DependencyHealthSnapshot) -> dict:
    """Serialize the summary fields only; packages are served by their own endpoint."""
    return {f.name: getattr(snapshot, f.name) for f in fields(snapshot) if f.name != "packages"}


def package_to_dict(pkg: PackageHealth) -> dict:
    return asdict(pkg)
