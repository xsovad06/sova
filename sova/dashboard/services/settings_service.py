"""Settings service: what a saved setting does to this server, plus the installation diff, invariants and stack.

Reads and validated writes live in ``sova.settings.store``, shared with ``sova config``. This module keeps what only
a server process can do: dispatch a saved key's reload to the running daemons, the LLM provider and the agent
runtime, and build the Models view payload.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from sova.config.context import resolve_project_dir_or_none
from sova.config.loader import load_config
from sova.config.settings_meta import key_requires_restart, match_reload_target
from sova.dashboard.services import daemon_registry
from sova.runs.pool import get_default_project_dir
from sova.settings.store import reload_key
from sova.utils import daemon_health
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sova.commands.distribution import DiffResult, ReverseDiffResult
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.settings")


def list_invariants(project_dir: Path | None = None) -> list[dict]:
    """List invariant scripts in the project."""
    if project_dir is None:
        project_dir = Path.cwd()

    inv_dir = project_dir / "invariants"
    if not inv_dir.is_dir():
        return []

    result = []
    for f in sorted(inv_dir.iterdir()):
        if f.is_file() and not f.name.startswith("."):
            result.append(
                {
                    "name": f.name,
                    "path": str(f),
                    "executable": f.stat().st_mode & 0o111 != 0,
                }
            )
    return result


def get_detected_persona(project_dir: Path | None = None) -> str | None:
    """Detect the project's persona based on tech stack."""
    if project_dir is None:
        project_dir = Path.cwd()

    try:
        from sova.knowledge.personas import detect_persona

        return detect_persona(project_dir)
    except (OSError, ValueError):
        log.warning("settings.persona_detect_failed", project_dir=str(project_dir), exc_info=True)
        return None


# Installation diff (review-changes modal) ----------------------------------


@dataclass
class FileDiff:
    """A single file's drift status for the installation review modal."""

    filename: str
    category: str  # "command" | "guideline"
    status: str  # conflict, local_modified, upstream_only, new, removed, local_only
    canonical_content: str | None = None
    local_content: str | None = None


@dataclass
class InstallationDiff:
    """Combined forward + reverse diff, ready for the settings review modal."""

    source_available: bool = True
    files: list[FileDiff] = field(default_factory=list)


def _read_rendered_or_none(path: Path, variables: dict[str, str]) -> str | None:
    """Read and render a canonical source file, returning None if missing/unreadable."""
    from sova.commands.templates import render_command

    text = read_text_or_none(path)
    if text is None:
        return None
    return render_command(text, variables)


def _build_category_diffs(
    category: str,
    source_dir: Path,
    target_dir: Path,
    diff: DiffResult,
    reverse: ReverseDiffResult,
    variables: dict[str, str],
) -> list[FileDiff]:
    """Merge a forward DiffResult and reverse ReverseDiffResult into FileDiff entries.

    Each filename appears at most once in the result, in priority order:
    reverse.modified (conflict/local_modified/removed) > diff.changed
    (upstream_only) > diff.new (new, or conflict on a name collision) >
    diff.removed (removed) > reverse.unmanaged (local_only) >
    reverse.deleted (local_only). The forward diff and reverse diff are
    computed independently and can name the same file for unrelated reasons
    (an unmanaged local file sharing a name with a newly-added canonical
    file; a tracked file the upstream changed that the user also deleted
    locally; a file both removed upstream and deleted locally), so later
    branches skip any filename already handled. Without this, the same
    filename could appear twice with conflicting statuses, and a name
    collision between a brand-new canonical file and a pre-existing
    unmanaged local file would be reported as a safe "new" install
    (``local_content=None``, checked by default) even though applying it
    would silently overwrite the local file.

    A reverse.modified entry whose canonical file was removed upstream
    (``canonical_removed=True``) is classified as "removed", not "conflict":
    the file no longer exists in ``source_files``, so ``_update_files()``'s
    allow-list filter would silently no-op if it were presented as a
    checkable, syncable conflict.
    """
    entries: list[FileDiff] = []
    handled: set[str] = set()
    unmanaged_local = set(reverse.unmanaged)

    def _add(filename: str, status: str, canonical_content: str | None, local_content: str | None) -> None:
        handled.add(filename)
        entries.append(
            FileDiff(
                filename=filename,
                category=category,
                status=status,
                canonical_content=canonical_content,
                local_content=local_content,
            )
        )

    for drift in reverse.modified:
        handled.add(drift.filename)
        if drift.canonical_removed:
            # The canonical file was removed upstream (not just changed), so it is
            # no longer present in source_files: presenting this as a syncable
            # "conflict" would be a silent no-op if the user applied it. Match the
            # diff.removed shape instead (informational, canonical_content=None).
            # Checked before the equal-content shortcut below: an empty local file
            # and the placeholder canonical_content="" both compare equal, which
            # would otherwise mask a real upstream removal as "clean".
            status = "removed"
            canonical_content = None
        elif drift.local_content == drift.canonical_content:
            # Hash-based drift detection fired, but the rendered canonical content is
            # byte-identical to what's on disk: a sync would be a no-op, so this is
            # clean rather than a conflict.
            continue
        else:
            status = "conflict" if drift.upstream_also_changed else "local_modified"
            canonical_content = drift.canonical_content
        _add(drift.filename, status, canonical_content, drift.local_content)

    def _rendered_content(filename: str) -> str | None:
        # diff.rendered is populated by _diff_files() as a byproduct of the hash
        # comparison it already performs, so this avoids a second read+render of
        # the canonical file. Fall back to a direct read for callers (tests, or a
        # DiffResult built by hand) that don't populate it.
        cached = diff.rendered.get(filename)
        if cached is not None:
            return cached
        return _read_rendered_or_none(source_dir / filename, variables)

    for filename in diff.changed:
        if filename in handled:
            continue
        _add(
            filename,
            "upstream_only",
            _rendered_content(filename),
            read_text_or_none(target_dir / filename),
        )

    for filename in diff.new:
        if filename in handled:
            continue
        if filename in unmanaged_local or (target_dir / filename).is_file():
            # A local file with this name already exists but was never
            # installed by SOVA: syncing it would silently overwrite the
            # local file, so this is a conflict, not a clean "new" install.
            # The direct is_file() check covers the no-manifest case, where
            # reverse.unmanaged is always empty (_reverse_diff_files() returns
            # early without a manifest) but a same-named local file can still
            # exist on disk.
            rendered_canonical = _rendered_content(filename)
            local_content = read_text_or_none(target_dir / filename)
            if rendered_canonical is not None and rendered_canonical == local_content:
                # The unmanaged local file is byte-identical to the rendered
                # canonical content: a sync would be a no-op, so this is clean
                # rather than a conflict, mirroring the reverse.modified check above.
                handled.add(filename)
                continue
            _add(filename, "conflict", rendered_canonical, local_content)
            continue
        _add(filename, "new", _rendered_content(filename), None)

    for filename in diff.removed:
        if filename in handled:
            continue
        _add(filename, "removed", None, read_text_or_none(target_dir / filename))

    for filename in reverse.unmanaged:
        if filename in handled:
            continue
        _add(filename, "local_only", None, read_text_or_none(target_dir / filename))

    for filename in reverse.deleted:
        if filename in handled:
            continue
        _add(filename, "local_only", None, None)

    return entries


def build_installation_diff(project_dir: Path, cfg: ProjectConfig) -> InstallationDiff:
    """Build a per-file diff merging upstream changes and local drift.

    Read-only: computes status for every non-clean command and guideline file
    without writing anything. Returns ``source_available=False`` when the
    canonical commands source directory doesn't exist (e.g. a non-editable
    pip install), since every file would otherwise misleadingly look drifted.
    """
    from sova.agents.claude_code import ClaudeCodeAdapter
    from sova.commands.catalog import get_canonical_dir, get_guidelines_dir
    from sova.commands.distribution import (
        diff_commands,
        diff_guidelines,
        reverse_diff_commands,
        reverse_diff_guidelines,
    )
    from sova.commands.manifest import read_manifest
    from sova.commands.templates import build_variables

    canonical_dir = get_canonical_dir()
    if not canonical_dir.is_dir():
        log.warning("settings.installation_diff.no_canonical_dir", path=str(canonical_dir))
        return InstallationDiff(source_available=False, files=[])

    variables = build_variables(cfg)
    files: list[FileDiff] = []

    claude_adapter = ClaudeCodeAdapter()
    commands_dir = claude_adapter.commands_dir(project_dir)
    files.extend(
        _build_category_diffs(
            "command",
            canonical_dir,
            commands_dir,
            diff_commands(canonical_dir, commands_dir, cfg, adapter=claude_adapter),
            reverse_diff_commands(canonical_dir, commands_dir, cfg, adapter=claude_adapter),
            variables,
        )
    )

    # Only diff guidelines if they were previously installed (manifest exists),
    # matching the guard in POST /setup/commands/sync.
    rules_dir = project_dir / ".claude" / "rules"
    if rules_dir.is_dir() and read_manifest(rules_dir) is not None:
        guidelines_dir = get_guidelines_dir()
        files.extend(
            _build_category_diffs(
                "guideline",
                guidelines_dir,
                rules_dir,
                diff_guidelines(guidelines_dir, rules_dir, cfg),
                reverse_diff_guidelines(guidelines_dir, rules_dir, cfg),
                variables,
            )
        )

    return InstallationDiff(source_available=True, files=files)


# Config reload dispatch: what a saved setting does to the running components.


async def _start_pr_throttle_if_enabled(cfg: ProjectConfig, project_dir: Path | None) -> None:
    """Start the PR throttle loop for *project_dir* once the quota is enabled at runtime.

    Enabling the quota after the server started leaves no loop to reload; without one, create_pr's
    heartbeat check sends every PR down the direct path. *project_dir* and *cfg* are the ones
    ``reload_all_configs`` resolved (a request scope, else the single-project default ``create_app()``
    was given, which need not be the working directory), so the start, the reload and the daemon
    components lookup all act on the same project. ``None`` is multi-project mode with no request scope:
    the root config decides nothing there, so nothing starts (a loop already registered under the working
    directory is still reloaded by the caller, since that is the config the request just wrote).
    """
    from sova.dashboard.services.daemon_registry import ensure_pr_throttle_loop

    if project_dir is None:
        log.debug("settings.pr_throttle_start_skipped", reason="no project in scope")
        return
    await ensure_pr_throttle_loop(project_dir, cfg)


async def dispatch_config_reload(
    target: str,
    cfg: ProjectConfig,
    components: dict,
    project_dir: Path | None,
) -> None:
    """Execute the reload for a single target. Raises on failure."""
    if target == "supervisor":
        await daemon_registry.reload_daemon_config(project_dir)
    elif target == "oversight":
        await reload_oversight_config_with_cfg(cfg)
    elif target == "watchdog":
        wd = components.get("watchdog")
        if wd is not None:
            wd.reload_config(cfg.watchdog, cfg.memory_guard)
    elif target == "pr_monitor":
        for mon in components.get("pr_monitors", []):
            mon.reload_config(cfg.pr_monitor, cfg.notification)
    elif target == "coderabbit_quota":
        # Reloading acts on whatever loop *components* holds, which the caller looked up under the resolved
        # project (the working directory when no project is in scope, as for every other target). Starting
        # a new loop is a decision about a named project, so it needs one.
        for throttle in components.get("pr_throttles", []):
            throttle.reload_config(cfg.coderabbit_quota)
        await _start_pr_throttle_if_enabled(cfg, project_dir)
    elif target == "integration":
        for mqm in components.get("merge_queue_monitors", []):
            mqm.reload_config(cfg.integration, cfg.notification)
    elif target == "llm":
        from sova.llm.client import clear_project_providers, project_scoped_providers_enabled, reload_provider_async

        # On a multi-project server the global provider belongs to the server's own project: a save for any
        # other project must not replace it, only drop that project's provider so it is rebuilt. A save for
        # the server's own project does both, since callers with no project in scope still use the global one.
        if project_scoped_providers_enabled():
            clear_project_providers(project_dir)
            if _is_server_project(project_dir):
                await reload_provider_async(cfg, project_dir)
        else:
            await reload_provider_async(cfg, project_dir)
    elif target == "runtime":
        from sova.ipc.runtime import clear_project_runtimes, project_scoped_runtimes_enabled, reload_runtime

        if project_scoped_runtimes_enabled():
            clear_project_runtimes(project_dir)
            if _is_server_project(project_dir):
                reload_runtime(cfg)
        else:
            reload_runtime(cfg)


def _is_server_project(project_dir: Path | None) -> bool:
    """Whether *project_dir* is the project the server started in (None: the working directory's, the same).

    The comparison goes through each side's owning checkout, so a save scoped to a worktree of the server's
    project counts as that project.
    """
    from sova.config.root import owning_config_dir
    from sova.runs.pool import get_server_project_dir

    server = get_server_project_dir()
    if server is None:
        return False
    target = project_dir if project_dir is not None else Path.cwd()
    return owning_config_dir(target) == owning_config_dir(server)


async def reload_all_configs(project_dir: Path | None, key: str) -> str | None:
    """Dispatch config reload to the appropriate daemons based on key prefix.

    Returns a lifecycle error message string, or None on success.
    """
    from sova.dashboard.services.daemon_registry import get_daemon_components

    matched = match_reload_target(key)
    if matched is None:
        return None

    try:
        # Resolve the target once, the way the lifespan keyed its loops at startup, so the config, the
        # daemon components lookup and the dispatch all name the same project. Without a request scope
        # that is the single-project default, which need not be the working directory.
        target_dir = resolve_project_dir_or_none(project_dir, default_project_dir=get_default_project_dir())
        cfg = await asyncio.to_thread(load_config, target_dir)
        resolved_key = str(target_dir.resolve()) if target_dir else str(Path.cwd().resolve())
        components = get_daemon_components().get(resolved_key, {})
        await dispatch_config_reload(matched, cfg, components, target_dir)
    except Exception:  # noqa: BLE001 (reload spans config load, daemon lookup and per-component dispatch)
        log.warning("settings.reload_failed", target=matched, exc_info=True)
        return f"Config saved but {matched} reload failed"

    return None


async def reload_oversight_config_with_cfg(cfg: ProjectConfig) -> None:
    """Trigger a config reload on the oversight agent using a pre-loaded config.

    Manages lifecycle: stops when disabled, starts when enabled.
    """
    from sova.dashboard.services.daemon_registry import get_oversight_agent, get_oversight_lifecycle_lock

    async with get_oversight_lifecycle_lock():
        agent = get_oversight_agent()
        if agent is not None:
            agent.reload_config(cfg)
            if not agent.enabled:
                # Also when it is not running: a loop that died must stop reading as stalled.
                daemon_health.mark_off(None, daemon_health.OVERSIGHT)
                if agent.running:
                    await agent.stop()
                    log.info("settings.oversight_stopped_on_disable")
            elif not agent.running:
                agent.start()


async def apply_config_update(project_dir: Path, key: str, result: dict) -> None:
    """Propagate a saved setting to running components and annotate *result*."""
    if key == "max_parallel_agents":
        from sova.runs.pool import sync_max_concurrent

        sync_max_concurrent(project_dir)
    lifecycle_error = await reload_all_configs(project_dir, key)
    if lifecycle_error:
        result["lifecycle_error"] = lifecycle_error
    if key_requires_restart(key):
        result["restart_required"] = True


_SHARED_KEY_RELOAD_FAILED = "Key saved but the llm reload failed"


async def reload_after_shared_key_save(project_dir: Path, result: dict) -> None:
    """Drop every cached LLM provider, so each project using the shared key reads the new one on its next call.

    The global provider is rebuilt from the project it belongs to: the server's own on a multi-project server,
    which need not be the one the save came from.
    """
    from sova.llm.client import clear_project_providers, project_scoped_providers_enabled, reload_provider_async
    from sova.runs.pool import get_server_project_dir

    clear_project_providers()
    target: Path | None = project_dir
    if project_scoped_providers_enabled():
        target = get_server_project_dir()
    if target is None:
        return
    try:
        cfg = await asyncio.to_thread(load_config, target)
        await reload_provider_async(cfg, target)
    except ValidationError as exc:
        # No traceback: a validation error echoes the rejected input, which can be a plaintext key.
        fields = [".".join(str(part) for part in error["loc"]) for error in exc.errors()]
        log.warning("settings.shared_key_reload_failed", error_type=type(exc).__name__, fields=fields)
        result["lifecycle_error"] = _SHARED_KEY_RELOAD_FAILED
    except Exception:  # noqa: BLE001 (the key is saved; an unloadable server project must not read as a failed save)
        log.warning("settings.shared_key_reload_failed", exc_info=True)
        result["lifecycle_error"] = _SHARED_KEY_RELOAD_FAILED


async def reload_pinned(project_dir: Path, keys: Iterable[str], result: dict) -> None:
    """Apply the config update for each reload target the pinned *keys* belong to, once per target."""
    reloaded: set[str] = set()
    for key in keys:
        setting = reload_key(key)
        target = match_reload_target(setting) or setting
        if target not in reloaded:
            reloaded.add(target)
            await apply_config_update(project_dir, setting, result)


# Model map helpers.


async def llm_catalog(project_dir: Path) -> list[str] | None:
    """The LLM-layer model IDs ``GET /models/available`` lists, or None when there is no real list (the curated
    fallback stands in for an unreachable provider, so it does not name this deployment's models)."""
    from sova.settings import model_catalog

    try:
        data = await model_catalog.get_available_models(project_dir, layer="llm")
    except Exception:  # noqa: BLE001 (no list means Pin leaves an ambiguous short name alone)
        log.debug("settings.models.catalog_unavailable", exc_info=True)
        return None
    if data.get("source") == "curated":
        return None
    return [m["id"] for m in data.get("models", []) if isinstance(m, dict) and m.get("id")]


async def catalog_if_needed(short_names: list[dict], project_dir: Path | None) -> list[str] | None:
    """The model list, fetched only when one of *short_names* (``short_name_settings()`` without a list) is left
    unresolved by ``resolve_alias()``: enumerating can take seconds, and on the usual first-party setup every short
    name resolves without it."""
    if all(item["pin_to"] is not None or item["env_var"] for item in short_names):
        return None
    return await llm_catalog(project_dir or Path.cwd())


def runtime_honours_model(cfg: ProjectConfig) -> bool:
    """Whether the configured agent runtime runs the model a step passes (Codex does not)."""
    from sova.ipc.runtime import create_runtime

    try:
        return create_runtime(cfg.agent.runtime, codex=cfg.codex).honours_model_override
    except Exception:  # noqa: BLE001 (an unbuildable runtime is reported elsewhere; assume the default behavior)
        return True


async def get_model_map_payload(project_dir: Path | None) -> dict:
    """Which model each role and step runs on and why, with fallbacks, and the settings stored as a short name."""
    from sova.dashboard.services.model_map_service import build_model_map
    from sova.settings.short_names import short_name_settings

    cfg = await asyncio.to_thread(load_config, project_dir)
    honours = runtime_honours_model(cfg)
    payload = build_model_map(cfg, runtime_honours_model=honours)
    payload["runtime"] = {"name": cfg.agent.runtime, "honours_model": honours}
    short_names = short_name_settings(cfg)
    catalog = await catalog_if_needed(short_names, project_dir)
    payload["short_names"] = short_names if catalog is None else short_name_settings(cfg, catalog)
    return payload


async def pin_catalog(project_dir: Path | None) -> list[str] | None:
    """The model list ``pin_short_names()`` needs to resolve an ambiguous short name, or None.

    None also covers a config that cannot be loaded (logged here): ``pin_short_names()`` reports that as its own
    refusal, a 503 since a config the server cannot read is not a fault in the request.
    """
    from sova.config.db_loader import CONFIG_LOAD_ERRORS
    from sova.settings.short_names import short_name_settings

    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
    except CONFIG_LOAD_ERRORS:  # pin_short_names() reports an unloadable config as a 503
        log.warning("settings.pin.catalog_config_unloadable", exc_info=True)
        return None
    return await catalog_if_needed(short_name_settings(cfg), project_dir)
