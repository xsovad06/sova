"""Syncs canonical skills into the configured runtime's own directory, beside the always-on Claude Code install.

``.claude/`` is always rendered, since the interactive session reads it too. This module adds the mirror a non-Claude
adapter needs (Codex's ``.agents/skills/``) and warns, never deletes, about a previously configured runtime's directory
left behind after a switch.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from sova.agents.base import RuntimeAdapter
from sova.agents.claude_code import ClaudeCodeAdapter
from sova.agents.registry import ADAPTERS, create_runtime_adapter
from sova.commands.catalog import get_canonical_dir
from sova.commands.distribution import UpdateResult, update_skills
from sova.commands.manifest import MANIFEST_FILENAME, read_manifest
from sova.commands.skill_render import materialize_combined_skill_sources
from sova.config.models import ProjectConfig
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from rich.console import Console

log = get_logger(component="agents.sync")

# Directories an adapter used before its skills_dir() moved. warn_orphaned_runtime_artifacts() scans only the registered
# adapters' current directories, so content left in an old one by an upgrade would go unnoticed.
_LEGACY_SKILL_DIRS: dict[str, Path] = {"codex": Path(".codex") / "skills"}


def _non_default_adapters(project_dir: Path) -> dict[str, type[RuntimeAdapter]]:
    """Adapters whose skills directory isn't the always-installed Claude Code one.

    Read from ``ADAPTERS`` on every call, so a runtime registered later is covered, and compared by directory, so an
    adapter that shares Claude Code's by subclassing is excluded.
    """
    claude_target = ClaudeCodeAdapter().skills_dir(project_dir)
    return {name: cls for name, cls in ADAPTERS.items() if cls().skills_dir(project_dir) != claude_target}


def sync_runtime_skills(
    skills_src_dir: Path, project_dir: Path, cfg: ProjectConfig, *, force: bool = False
) -> UpdateResult | None:
    """Install or update skills in the configured runtime's own directory.

    ``None`` when that directory is the ``.claude/skills/`` the caller maintains already, or when the runtime has none.
    Goes through ``update_skills()``, so hand-written content in the target is reported as a conflict even on the first
    sync.

    The adapter's ``extra_skill_sources()`` and *skills_src_dir* are merged into a scratch directory first, so one call
    writes one manifest for both; the entries are already named there as they must land, so no ``name_prefix`` is passed
    on.

    ``prune_stale`` removes unmodified manifest-tracked entries absent from the scratch tree, such as a skill SOVA
    renamed. Only when the canonical commands directory exists: ``extra_skill_sources()`` fails open to ``{}`` without
    it (a broken package install), and a prune against that truncated source would delete every command-derived entry.
    """
    adapter = create_runtime_adapter(cfg.agent.runtime)
    target = adapter.skills_dir(project_dir)
    if target is None or target == ClaudeCodeAdapter().skills_dir(project_dir):
        return None

    canonical_dir = get_canonical_dir()
    extra = adapter.extra_skill_sources(canonical_dir)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        materialize_combined_skill_sources(
            skills_src_dir, extra, scratch, name_prefix=adapter.skill_name_prefix, existing_target_dir=target
        )
        return update_skills(scratch, target, cfg, force=force, prune_stale=canonical_dir.is_dir())


def report_runtime_skills_sync(
    console: Console, result: UpdateResult | None, cfg: ProjectConfig, warnings: list[str], *, indent: str = ""
) -> None:
    """Print a runtime-skills sync result and any orphan warnings, one way, everywhere.

    Shared by the install path (``project.py``) and the sync commands (``commands.py``), so both report
    ``result.conflicts``: a bare updated count would read as success when a locally modified skill was left untouched.
    """
    if result is not None:
        console.print(f"{indent}[green]Skills synced for runtime {cfg.agent.runtime!r}: {result.updated}[/green]")
        if result.removed:
            console.print(f"{indent}[dim]Removed {len(result.removed)} entr(ies) no longer provided by SOVA:[/dim]")
            for name in result.removed:
                console.print(f"{indent}  - {name}")
        if result.conflicts:
            console.print(f"{indent}[yellow]Conflicts ({len(result.conflicts)}):[/yellow]")
            for name in result.conflicts:
                console.print(f"{indent}  ! {name}: locally modified, skipped")
            console.print(f"{indent}[dim]Use --force to overwrite, or manually merge.[/dim]")
    for warning in warnings:
        console.print(f"{indent}[yellow]Warning: {warning}[/yellow]")


def warn_orphaned_runtime_artifacts(project_dir: Path, cfg: ProjectConfig) -> list[str]:
    """Warn about SOVA-managed skill entries from a no-longer-configured runtime, never deleting anything.

    Names the manifest-tracked (``managed: true``) entries, never the directory: Codex's ``.agents/skills`` also holds
    hand-written skills, and "remove it manually" would point at content SOVA never installed. Silent when the directory
    holds anything SOVA did not install: this repository's own ``sova-*`` render sits beside hand-written skills and is
    build output, no leftover. Only directories with a ``SKILL.md`` count, so a stray folder cannot widen that check.

    Also reports an adapter's previous skills directory (``_LEGACY_SKILL_DIRS``) that still holds a SOVA manifest.
    """
    active_name = create_runtime_adapter(cfg.agent.runtime).name
    warnings: list[str] = []
    for runtime_name, adapter_cls in _non_default_adapters(project_dir).items():
        if runtime_name == active_name:
            continue
        adapter = adapter_cls()
        target = adapter.skills_dir(project_dir)
        if target is None:
            continue
        manifest = read_manifest(target)
        if manifest is None:
            continue
        managed = {name for name, entry in manifest.commands.items() if entry.managed}
        if not managed:
            continue
        on_disk = {f"{p.name}/SKILL.md" for p in target.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()}
        if on_disk - managed:
            continue
        warnings.append(
            f"{target} still holds {len(managed)} SOVA-managed skill entries for runtime {runtime_name!r}, "
            f"which is no longer configured (agent.runtime={cfg.agent.runtime!r}); remove those entries "
            f"and {MANIFEST_FILENAME} manually if unneeded, but leave any other content in that directory alone"
        )
    for runtime_name, legacy_rel in _LEGACY_SKILL_DIRS.items():
        if runtime_name == active_name:
            continue
        legacy_dir = project_dir / legacy_rel
        manifest = read_manifest(legacy_dir)
        if manifest is None:
            continue
        managed = {name for name, entry in manifest.commands.items() if entry.managed}
        if not managed:
            continue
        current_target = ADAPTERS[runtime_name]().skills_dir(project_dir) if runtime_name in ADAPTERS else None
        moved_note = f" it has since moved to {current_target}; " if current_target is not None else " "
        warnings.append(
            f"{legacy_dir} still holds {len(managed)} SOVA-managed skill entries from an earlier version of the "
            f"{runtime_name!r} runtime;{moved_note}remove those entries and {MANIFEST_FILENAME} manually if unneeded"
        )
    return warnings
