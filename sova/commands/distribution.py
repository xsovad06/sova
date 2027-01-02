"""Command distribution: install, update, diff, and list operations.

Handles the full lifecycle of deploying canonical SOVA commands into target
projects, including template adaptation, manifest tracking, merge conflict
detection, and incremental updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from sova.commands.catalog import CommandEntry, discover
from sova.commands.manifest import (
    Manifest,
    ManifestEntry,
    create_manifest,
    file_hash,
    read_manifest,
    write_manifest,
)
from sova.commands.templates import build_variables, render_command, split_fenced_lines, workflow_reference_re
from sova.config.models import ProjectConfig
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.agents.base import RuntimeAdapter

log = get_logger(component="commands.distribution")


@dataclass
class InstallResult:
    """Result of an install_commands() operation."""

    installed: int = 0
    skipped: int = 0
    installed_files: list[str] = field(default_factory=list)


@dataclass
class UpdateResult:
    """Result of an update_commands() operation."""

    updated: int = 0
    skipped: int = 0
    conflicts: list[str] = field(default_factory=list)
    # Manifest entries whose source is gone: dropped because the file is gone too, or, under ``prune_stale``, deleted
    # because the file was still as installed (see ``_update_files()``).
    removed: list[str] = field(default_factory=list)
    updated_files: list[str] = field(default_factory=list)
    # True when ``.sova-manifest.json`` itself was rewritten. A manifest repair counts as ``skipped`` and writes no
    # command file, yet it dirties the target's working tree.
    manifest_written: bool = False


@dataclass
class DiffResult:
    """Result of a diff_commands() operation."""

    changed: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    # Rendered canonical content of every `changed`/`new` entry by filename, so a caller that displays it (the settings
    # review modal) need not render it again.
    rendered: dict[str, str] = field(default_factory=dict)
    # Filenames compared and found matching. An unreadable source is in none of the lists, so a caller that needs
    # positive evidence of a match reads this one.
    unchanged: list[str] = field(default_factory=list)


@dataclass
class DriftEntry:
    """A single file with local modifications detected by reverse diff."""

    filename: str
    canonical_content: str
    local_content: str
    upstream_also_changed: bool = False
    canonical_removed: bool = False


@dataclass
class ReverseDiffResult:
    """Result of a reverse diff (drift detection) operation."""

    modified: list[DriftEntry] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unmanaged: list[str] = field(default_factory=list)


@dataclass
class ListEntry:
    """A command in the listing."""

    filename: str
    managed: bool
    name: str = ""
    description: str = ""


@dataclass
class ListResult:
    """Result of a list_commands() operation."""

    managed: list[ListEntry] = field(default_factory=list)
    local: list[ListEntry] = field(default_factory=list)


def _log_install(event: str, target_dir: Path, result: InstallResult) -> None:
    """Log one structured event naming every file an install wrote.

    An install's ``result.skipped`` counts only files excluded upfront, so it is reported as ``filtered``, comparable
    with ``_log_update()``'s field.
    """
    log.info(
        event,
        target_dir=str(target_dir),
        written=result.installed,
        skipped=0,
        filtered=result.skipped,
        files=result.installed_files,
    )


def _log_update(event: str, target_dir: Path, result: UpdateResult, *, filtered: int = 0) -> None:
    """Log one structured event naming every file an update wrote, conflicted on, or pruned.

    ``result.skipped`` mixes files never examined (excluded by the runtime adapter or ``include_autonomous``) with files
    found current; ``filtered`` reports the first group on its own.
    """
    log.info(
        event,
        target_dir=str(target_dir),
        updated=result.updated,
        written=result.updated,
        skipped=result.skipped - filtered,
        filtered=filtered,
        files=result.updated_files,
        conflicts=result.conflicts,
        removed=result.removed,
        manifest_written=result.manifest_written,
    )


def _render_workflow_references(content: str, workflow_names: list[str] | None) -> str:
    """Rewrite a `name` workflow cross-reference back to Claude's `/name` slash syntax, in prose lines only.

    ``workflow_names`` is ``None`` for guidelines and skills, which need no slash syntax.
    """
    if not workflow_names:
        return content
    lines: list[str] = []
    for fenced, line in split_fenced_lines(content):
        if not fenced:
            for name in workflow_names:
                line = workflow_reference_re(name).sub(f"`/{name}` workflow", line)
        lines.append(line)
    return "\n".join(lines)


def _write_rendered(target_dir: Path, target_path: Path, rendered: str) -> None:
    """Write *rendered* to *target_path* inside *target_dir*, replacing a symlink instead of writing through it.

    Projects symlink commands to share them, and a write through the link would overwrite the shared file. The entry
    becomes a regular file, which is logged (docs/architecture/command-sync-no-symlink-writes.md).
    """
    if target_path.is_symlink():
        try:
            resolved = target_path.resolve()
        except OSError:
            resolved = target_path
        log.warning("commands.symlink_replaced", path=str(target_path), pointed_at=str(resolved))
        target_path.unlink()

    # Checked after the unlink, so the destination itself is validated and not a symlink's target. A violation means a
    # collector emits a traversal: that must fail loudly, or the manifest would record a hash for something never
    # written.
    base = target_dir.resolve()
    destination = target_path.resolve()
    if destination != base and not destination.is_relative_to(base):
        log.error("commands.write.path_traversal", path=str(target_path), base=str(base))
        raise ValueError(f"refusing to write outside {base}: {target_path}")

    # Write through the validated path, so the check above and the use below are the same variable.
    #
    # NOSONAR: S2083 flags this as path traversal because `rendered` (the command
    # body) is tainted, not the destination: it reaches this call as file *content*, never as a path segment. Same rule
    # as the marker in sova/utils/mcp_config.py.
    destination.write_text(rendered, encoding="utf-8")  # NOSONAR


def _install_files(
    source_files: list[tuple[str, Path]],
    target_dir: Path,
    variables: dict[str, str],
    *,
    workflow_names: list[str] | None = None,
    result: InstallResult | None = None,
) -> InstallResult:
    """Render and install source files into a target directory with manifest tracking.

    ``result``, when given, is mutated in place, so the caller still sees every file written so far if this raises
    partway (a non-UTF-8 source, a path traversal).
    """
    if result is None:
        result = InstallResult()
    hashes: dict[str, str] = {}

    target_dir.mkdir(parents=True, exist_ok=True)

    for filename, source_path in source_files:
        content = _render_workflow_references(source_path.read_text(encoding="utf-8"), workflow_names)
        rendered = render_command(content, variables)

        target_path = target_dir / filename
        target_path.parent.mkdir(parents=True, exist_ok=True)
        _write_rendered(target_dir, target_path, rendered)
        hashes[filename] = file_hash(rendered)
        result.installed += 1
        result.installed_files.append(filename)

    create_manifest(target_dir, hashes)
    return result


def _log_overwrite(target_dir: Path, filename: str, old_hash: str | None, new_hash: str) -> None:
    """Record that a sync replaced an installed file, so the overwrite is traceable afterwards.

    ``old_hash`` is the replaced on-disk content's hash (None when it was
    unreadable), not the manifest's: that is what the project actually lost.
    """
    log.info(
        "commands.sync.overwritten",
        target_dir=str(target_dir),
        filename=filename,
        old_hash=old_hash,
        new_hash=new_hash,
    )


def _manifest_key_inside(target_dir: Path, filename: str) -> bool:
    """Whether manifest key *filename* names a path inside *target_dir*.

    A cloned repository controls the keys of its committed ``.sova-manifest.json``, and ``_update_files()`` unlinks
    retired ones: a key such as ``../../some/file`` would delete a file elsewhere. The final component is not resolved,
    so a symlinked entry is judged by where it sits (unlinking it removes only the link).
    """
    key = Path(filename)
    if not filename or key.is_absolute() or ".." in key.parts:
        return False
    try:
        base = target_dir.resolve()
        parent = (target_dir / key).parent.resolve()
    except OSError:
        return False
    return parent == base or parent.is_relative_to(base)


def _update_files(
    source_files: list[tuple[str, Path]],
    target_dir: Path,
    variables: dict[str, str],
    *,
    force: bool = False,
    filenames: list[str] | None = None,
    workflow_names: list[str] | None = None,
    prune_stale: bool = False,
    prune_force: bool | None = None,
    canonical_names: set[str] | None = None,
    result: UpdateResult | None = None,
) -> UpdateResult:
    """Incrementally update installed files with conflict detection.

    ``result``, when given, is mutated in place, so the caller still sees what was done so far if this raises partway.

    ``filenames``, when not ``None``, restricts the update to that subset (an empty list updates nothing).

    ``prune_stale``, ignored when ``filenames`` is given (a subset says nothing about the rest), also removes every
    managed manifest entry absent from ``source_files``. A locally modified one is reported in ``result.conflicts`` and
    removed only with ``force``, or with ``prune_force``, which replaces ``force`` for this decision when not ``None``.
    An unmanaged entry is never touched.

    ``canonical_names`` is the caller's complete set of canonical names, since ``source_files`` may already be narrowed.
    It replaces ``source_files`` as the prune set and, on every non-empty sync, drops a managed entry that is neither in
    it nor on disk; that deletes no file, so it needs no ``prune_stale``. Both passes skip a key outside ``target_dir``
    (see ``_manifest_key_inside()``).
    """
    if result is None:
        result = UpdateResult()

    if filenames is not None:
        if not filenames:
            return result
        allowed = set(filenames)
        source_files = [(filename, path) for filename, path in source_files if filename in allowed]
        if not source_files and canonical_names is None:
            # Nothing to update and no drop pass requested (no canonical_names,
            # as for skills): keep the pre-#1350 return before the manifest read.
            return result

    manifest = read_manifest(target_dir)
    working = manifest if manifest is not None else Manifest()
    manifest_dirty = False

    unsafe_keys: set[str] = set()
    if canonical_names is not None:
        for filename in sorted(working.commands):
            entry = working.commands[filename]
            if not entry.managed or filename in canonical_names:
                continue
            if not _manifest_key_inside(target_dir, filename):
                unsafe_keys.add(filename)
                log.warning("commands.prune.unsafe_manifest_key", target_dir=str(target_dir), filename=filename)
                continue
            if not (target_dir / filename).is_file():
                del working.commands[filename]
                manifest_dirty = True
                result.removed.append(filename)

    for filename, source_path in source_files:
        content = _render_workflow_references(source_path.read_text(encoding="utf-8"), workflow_names)
        rendered = render_command(content, variables)
        new_hash = file_hash(rendered)

        target_path = target_dir / filename
        manifest_entry = working.commands.get(filename)

        if manifest_entry is None:
            # SOVA never installed this filename here, or the manifest was lost after an install.
            if target_path.is_file():
                local_text = read_text_or_none(target_path)
                installed_hash = file_hash(local_text) if local_text is not None else None
                if installed_hash == new_hash:
                    # Already canonical: recovery after a missing manifest entry. Adopt it instead of reporting a
                    # conflict that only --force could clear, since --force would also overwrite the divergent case just
                    # below.
                    working.commands[filename] = ManifestEntry(hash=new_hash, managed=True)
                    manifest_dirty = True
                    result.skipped += 1
                    continue
                # Divergent or unreadable content is the project's own, not a stale install: never overwrite it without
                # --force.
                if not force:
                    result.conflicts.append(filename)
                    continue
                _log_overwrite(target_dir, filename, installed_hash, new_hash)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            _write_rendered(target_dir, target_path, rendered)
            working.commands[filename] = ManifestEntry(hash=new_hash, managed=True)
            manifest_dirty = True
            result.updated += 1
            result.updated_files.append(filename)
            continue

        if not force and manifest_entry.hash == new_hash:
            # Canonical hasn't changed since the manifest was written. Checked before the local file is touched, so a
            # 'Sync All' reads only files whose source changed. A forced sync goes on: it restores a locally edited or
            # deleted file even when canonical is unchanged.
            result.skipped += 1
            continue

        file_exists = target_path.is_file()
        local_text = read_text_or_none(target_path)
        installed_hash = file_hash(local_text) if local_text is not None else None

        if installed_hash == new_hash:
            # The local file already matches canonical, so only a stale manifest hash needs repair: a later non-force
            # sync would derive a false conflict from it.
            if working.records_hashes and manifest_entry.hash != new_hash:
                working.commands[filename] = ManifestEntry(hash=new_hash, managed=True)
                manifest_dirty = True
            result.skipped += 1
            continue

        if not force:
            # An existing file that can't be verified against the manifest (unreadable
            # encoding, permission error, no recorded hash) must be treated as a conflict, not silently
            # overwritten: only a genuinely missing file falls through to a clean write.
            if file_exists and (installed_hash is None or installed_hash != manifest_entry.hash):
                result.conflicts.append(filename)
                continue

        if file_exists:
            _log_overwrite(target_dir, filename, installed_hash, new_hash)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        _write_rendered(target_dir, target_path, rendered)
        working.commands[filename] = ManifestEntry(hash=new_hash, managed=True)
        manifest_dirty = True
        result.updated += 1
        result.updated_files.append(filename)

    if prune_stale and filenames is None:
        prune_keep = canonical_names if canonical_names is not None else {filename for filename, _ in source_files}
        delete_edited = force if prune_force is None else prune_force
        for filename in sorted(working.commands):
            if filename in prune_keep:
                continue
            entry = working.commands[filename]
            if not entry.managed:
                continue
            if not _manifest_key_inside(target_dir, filename):
                if filename not in unsafe_keys:
                    log.warning("commands.prune.unsafe_manifest_key", target_dir=str(target_dir), filename=filename)
                continue
            target_path = target_dir / filename
            if not target_path.is_file():
                # Already gone (manually deleted, or never written); just drop
                # the now-meaningless manifest entry.
                del working.commands[filename]
                manifest_dirty = True
                result.removed.append(filename)
                continue
            local_text = read_text_or_none(target_path)
            local_hash = file_hash(local_text) if local_text is not None else None
            if (local_hash is None or local_hash != entry.hash) and not delete_edited:
                # Reported like any other conflict, so a locally modified retired copy is not kept forever with no way
                # to clear it: an explicit --force deletes it.
                result.conflicts.append(filename)
                continue
            try:
                target_path.unlink()
            except OSError:
                log.warning("commands.prune.unlink_failed", filename=filename)
                result.conflicts.append(filename)
                continue
            parent = target_path.parent
            if parent != target_dir:
                try:
                    parent.rmdir()
                except OSError:
                    pass
            del working.commands[filename]
            manifest_dirty = True
            result.removed.append(filename)

    if manifest_dirty:
        write_manifest(target_dir, working)
        result.manifest_written = True

    return result


def _runtime_filter(adapter: RuntimeAdapter | None) -> Callable[[CommandEntry], bool]:
    """Build the per-command predicate for an optional target runtime.

    ``adapter=None`` (every call site that doesn't yet care about runtime
    restriction) keeps every command, matching pre-existing behavior exactly.
    """
    if adapter is None:
        return lambda _cmd: True
    return adapter.supports_command


def canonical_command_names(canonical_dir: Path, adapter: RuntimeAdapter | None = None) -> set[str]:
    """Filenames of the canonical commands ``adapter`` supports, before any autonomous filter.

    The one definition of "still current" for retired-command pruning: ``update_commands()``
    prunes against it and the CLI labels a retired conflict by it.
    """
    supports = _runtime_filter(adapter)
    return {cmd.path.name for cmd in discover(canonical_dir) if supports(cmd)}


def render_canonical_command(canonical_dir: Path, filename: str, cfg: ProjectConfig) -> str:
    """One canonical command rendered exactly as an install or sync writes it into ``.claude/commands/``.

    The same two passes as :func:`_install_files`, so a recipe inlined into a prompt matches an installed copy byte for
    byte. Raises ``FileNotFoundError`` when ``canonical_dir`` has no such file, and ``OSError`` or
    ``UnicodeDecodeError`` when it cannot be read.
    """
    source_path = canonical_dir / filename
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    workflow_names = [cmd.name for cmd in discover(canonical_dir)]
    content = _render_workflow_references(source_path.read_text(encoding="utf-8"), workflow_names)
    return render_command(content, build_variables(cfg))


def install_commands(
    canonical_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    include_autonomous: bool = True,
    adapter: RuntimeAdapter | None = None,
) -> InstallResult:
    """Install canonical commands into a target project directory.

    ``adapter``, when given, additionally restricts installation to commands
    whose frontmatter ``runtimes`` list (if any) names that adapter's runtime.
    """
    commands = discover(canonical_dir)
    supports = _runtime_filter(adapter)
    files = [
        (cmd.path.name, cmd.path)
        for cmd in commands
        if (include_autonomous or cmd.category != "autonomous") and supports(cmd)
    ]
    skipped = len(commands) - len(files)

    result = InstallResult()
    result.skipped = skipped
    try:
        _install_files(
            files,
            target_dir,
            build_variables(cfg),
            workflow_names=[cmd.name for cmd in commands],
            result=result,
        )
    finally:
        _log_install("commands.installed", target_dir, result)
    return result


def update_commands(
    canonical_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    include_autonomous: bool = True,
    force: bool = False,
    filenames: list[str] | None = None,
    adapter: RuntimeAdapter | None = None,
    prune_stale: bool = False,
    prune_force: bool | None = None,
) -> UpdateResult:
    """Update installed commands incrementally.

    ``filenames`` restricts the update to that subset (an empty list updates nothing), and ``adapter`` to commands its
    runtime supports. ``prune_stale`` and ``prune_force`` are ``_update_files()``'s; only a full sync should prune.

    Pruning and the manifest drop compare with the runtime-supported commands before the ``include_autonomous`` filter,
    so a sync without autonomous commands never prunes installed ones. Both are off when no command is supported (a
    missing source): that must not read as "everything was retired".
    """
    commands = discover(canonical_dir)
    supports = _runtime_filter(adapter)
    supported = [cmd for cmd in commands if supports(cmd)]
    files = [(cmd.path.name, cmd.path) for cmd in supported if include_autonomous or cmd.category != "autonomous"]
    skipped = len(commands) - len(files)
    canonical_names = {cmd.path.name for cmd in supported} or None

    result = UpdateResult()
    try:
        _update_files(
            files,
            target_dir,
            build_variables(cfg),
            force=force,
            filenames=filenames,
            workflow_names=[cmd.name for cmd in commands],
            prune_stale=prune_stale and canonical_names is not None,
            prune_force=prune_force,
            canonical_names=canonical_names,
            result=result,
        )
    finally:
        result.skipped += skipped
        _log_update("commands.updated", target_dir, result, filtered=skipped)
    return result


def _installed_hash(entry: ManifestEntry, path: Path) -> str | None:
    """The hash of what SOVA last installed at *path*: the recorded one, or the file's own when none is recorded."""
    if entry.hash is not None:
        return entry.hash
    content = read_text_or_none(path)
    return file_hash(content) if content is not None else None


def _diff_files(
    source_files: list[tuple[str, Path]],
    target_dir: Path,
    variables: dict[str, str],
    *,
    workflow_names: list[str] | None = None,
) -> DiffResult:
    """Compare source files against installed manifest to find changes."""
    manifest = read_manifest(target_dir)
    result = DiffResult()

    if not source_files:
        return result

    if manifest is None:
        result.new = [filename for filename, _ in source_files]
        return result

    canonical_names = set()
    for filename, source_path in source_files:
        canonical_names.add(filename)

        content = read_text_or_none(source_path)
        if content is None:
            # One unreadable canonical file must not abort the whole diff. It is already in canonical_names, so it is
            # not misreported as "removed" either.
            log.warning("commands.diff.unreadable_canonical_file", filename=filename)
            continue

        content = _render_workflow_references(content, workflow_names)
        rendered = render_command(content, variables)
        new_hash = file_hash(rendered)

        entry = manifest.commands.get(filename)
        if entry is None:
            result.new.append(filename)
            result.rendered[filename] = rendered
        elif _installed_hash(entry, target_dir / filename) != new_hash:
            result.changed.append(filename)
            result.rendered[filename] = rendered
        else:
            result.unchanged.append(filename)

    for filename, entry in manifest.commands.items():
        if entry.managed and filename not in canonical_names:
            result.removed.append(filename)

    return result


def _reverse_diff_files(
    source_files: list[tuple[str, Path]],
    target_dir: Path,
    variables: dict[str, str],
    *,
    workflow_names: list[str] | None = None,
) -> ReverseDiffResult:
    """Compare installed files against canonical source to find local modifications.

    The reverse of _diff_files(): finds local changes that could be back-ported
    to the canonical source rather than upstream changes not yet installed.
    """
    manifest = read_manifest(target_dir)
    result = ReverseDiffResult()

    if manifest is None:
        return result

    canonical_lookup: dict[str, Path] = dict(source_files)

    for filename, entry in manifest.commands.items():
        if not entry.managed:
            continue

        target_path = target_dir / filename

        if not target_path.is_file():
            result.deleted.append(filename)
            continue

        local_content = read_text_or_none(target_path)
        if local_content is None:
            log.warning("commands.reverse_diff.unreadable_local_file", filename=filename)
            continue
        local_hash = file_hash(local_content)

        if local_hash == entry.hash:
            continue

        canonical_path = canonical_lookup.get(filename)
        canonical_removed = canonical_path is None or not canonical_path.is_file()
        canonical_content = ""
        upstream_also_changed = True
        if not canonical_removed:
            raw_canonical = read_text_or_none(canonical_path)
            if raw_canonical is None:
                # Nothing to diff against, so it counts as removed instead of aborting the whole reverse diff.
                log.warning("commands.reverse_diff.unreadable_canonical_file", filename=filename)
                canonical_removed = True
            else:
                raw_canonical = _render_workflow_references(raw_canonical, workflow_names)
                canonical_content = render_command(raw_canonical, variables)
                canonical_hash = file_hash(canonical_content)
                if entry.hash is None and local_hash == canonical_hash:
                    continue
                upstream_also_changed = canonical_hash != entry.hash

        result.modified.append(
            DriftEntry(
                filename=filename,
                canonical_content=canonical_content,
                local_content=local_content,
                upstream_also_changed=upstream_also_changed,
                canonical_removed=canonical_removed,
            )
        )

    if target_dir.is_dir():
        managed_names = {name for name, e in manifest.commands.items() if e.managed}
        for path in sorted(target_dir.glob("*.md")):
            if path.name not in managed_names:
                result.unmanaged.append(path.name)
        for path in sorted(target_dir.glob("*/SKILL.md")):
            rel_key = f"{path.parent.name}/SKILL.md"
            if rel_key not in managed_names:
                result.unmanaged.append(rel_key)

    return result


def diff_commands(
    canonical_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    adapter: RuntimeAdapter | None = None,
) -> DiffResult:
    """Show what changed between canonical source and installed commands.

    ``adapter`` restricts the comparison to commands its runtime supports, as an install or update does: a Codex-only
    command would otherwise read as "new" for a Claude Code target.
    """
    commands = discover(canonical_dir)
    supports = _runtime_filter(adapter)
    files = [(cmd.path.name, cmd.path) for cmd in commands if supports(cmd)]
    return _diff_files(files, target_dir, build_variables(cfg), workflow_names=[cmd.name for cmd in commands])


def reverse_diff_commands(
    canonical_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    adapter: RuntimeAdapter | None = None,
) -> ReverseDiffResult:
    """Show local modifications to installed commands that could be back-ported.

    ``adapter`` has the same meaning as in :func:`diff_commands`.
    """
    commands = discover(canonical_dir)
    supports = _runtime_filter(adapter)
    files = [(cmd.path.name, cmd.path) for cmd in commands if supports(cmd)]
    return _reverse_diff_files(files, target_dir, build_variables(cfg), workflow_names=[cmd.name for cmd in commands])


def diff_guidelines(
    guidelines_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
) -> DiffResult:
    """Show what changed between canonical guidelines and installed ones."""
    files = _collect_guidelines(guidelines_dir)
    return _diff_files(files, target_dir, build_variables(cfg))


def reverse_diff_guidelines(
    guidelines_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
) -> ReverseDiffResult:
    """Show local modifications to installed guidelines that could be back-ported."""
    files = _collect_guidelines(guidelines_dir)
    return _reverse_diff_files(files, target_dir, build_variables(cfg))


def canonical_guideline_names(guidelines_dir: Path) -> set[str]:
    """Filenames of the canonical guidelines: what ``update_guidelines()`` treats as still current."""
    return {filename for filename, _ in _collect_guidelines(guidelines_dir)}


def _collect_guidelines(guidelines_dir: Path) -> list[tuple[str, Path]]:
    """Collect markdown files from a guidelines directory."""
    if not guidelines_dir.is_dir():
        return []
    return [(p.name, p) for p in sorted(guidelines_dir.glob("*.md"))]


def install_guidelines(
    guidelines_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
) -> InstallResult:
    """Install guideline templates into a target project's rules directory."""
    files = _collect_guidelines(guidelines_dir)
    if not files:
        result = InstallResult()
        _log_install("guidelines.installed", target_dir, result)
        return result

    result = InstallResult()
    try:
        _install_files(files, target_dir, build_variables(cfg), result=result)
    finally:
        _log_install("guidelines.installed", target_dir, result)
    return result


def update_guidelines(
    guidelines_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    force: bool = False,
    filenames: list[str] | None = None,
    prune_stale: bool = False,
) -> UpdateResult:
    """Update installed guidelines incrementally.

    ``filenames`` and pruning work as in ``update_commands()``; an empty ``guidelines_dir`` returns before either.
    """
    files = _collect_guidelines(guidelines_dir)
    if not files:
        result = UpdateResult()
        _log_update("guidelines.updated", target_dir, result)
        return result

    result = UpdateResult()
    try:
        _update_files(
            files,
            target_dir,
            build_variables(cfg),
            force=force,
            filenames=filenames,
            prune_stale=prune_stale,
            canonical_names={filename for filename, _ in files},
            result=result,
        )
    finally:
        _log_update("guidelines.updated", target_dir, result)
    return result


def _collect_skills(skills_dir: Path) -> list[tuple[str, Path]]:
    """Collect SKILL.md files from subdirectories of a skills directory.

    No prefixing here: ``materialize_combined_skill_sources()`` has done it for a runtime that needs it.
    """
    if not skills_dir.is_dir():
        return []
    result: list[tuple[str, Path]] = []
    for skill_dir in sorted(skills_dir.iterdir()):
        if not skill_dir.is_dir():
            continue
        skill_file = skill_dir / "SKILL.md"
        if skill_file.is_file():
            result.append((f"{skill_dir.name}/SKILL.md", skill_file))
    return result


def install_skills(skills_dir: Path, target_dir: Path, cfg: ProjectConfig) -> InstallResult:
    """Install skill templates into a target project's skills directory."""
    files = _collect_skills(skills_dir)
    if not files:
        result = InstallResult()
        _log_install("skills.installed", target_dir, result)
        return result

    result = InstallResult()
    try:
        _install_files(files, target_dir, build_variables(cfg), result=result)
    finally:
        _log_install("skills.installed", target_dir, result)
    return result


def update_skills(
    skills_dir: Path,
    target_dir: Path,
    cfg: ProjectConfig,
    *,
    force: bool = False,
    prune_stale: bool = False,
) -> UpdateResult:
    """Update installed skills incrementally.

    ``prune_stale`` deletes every managed skill absent from ``skills_dir`` (a locally modified one is kept and reported
    as a conflict without ``force``, see ``_update_files()``), so opt in only when ``skills_dir`` is known to be
    complete: this function cannot tell a retired skill from an enumeration that came up short.
    ``sova.agents.sync.sync_runtime_skills()``, the one caller that opts in, first confirms that its canonical commands
    directory resolved.
    """
    files = _collect_skills(skills_dir)
    if not files:
        result = UpdateResult()
        _log_update("skills.updated", target_dir, result)
        return result

    result = UpdateResult()
    try:
        _update_files(files, target_dir, build_variables(cfg), force=force, prune_stale=prune_stale, result=result)
    finally:
        _log_update("skills.updated", target_dir, result)
    return result


def diff_skills(skills_dir: Path, target_dir: Path, cfg: ProjectConfig) -> DiffResult:
    """Show what changed between canonical skills and installed ones."""
    files = _collect_skills(skills_dir)
    return _diff_files(files, target_dir, build_variables(cfg))


def reverse_diff_skills(skills_dir: Path, target_dir: Path, cfg: ProjectConfig) -> ReverseDiffResult:
    """Show local modifications to installed skills that could be back-ported."""
    files = _collect_skills(skills_dir)
    return _reverse_diff_files(files, target_dir, build_variables(cfg))


def find_skill_debris(target_dir: Path) -> dict[str, list[str]]:
    """Leftover files beside ``SKILL.md`` in a SOVA-managed skill directory, keyed by skill name.

    A skill installs only ``SKILL.md``; anything else is left from an older layout, and no installer removes it.
    Unmanaged skill directories are never reported.
    """
    manifest = read_manifest(target_dir)
    if manifest is None:
        return {}
    managed_names = {
        name.removesuffix("/SKILL.md")
        for name, entry in manifest.commands.items()
        if entry.managed and name.endswith("/SKILL.md")
    }
    debris: dict[str, list[str]] = {}
    for name in sorted(managed_names):
        skill_dir = target_dir / name
        if not skill_dir.is_dir():
            continue
        extras = sorted(p.name for p in skill_dir.iterdir() if p.name != "SKILL.md")
        if extras:
            debris[name] = extras
    return debris


def list_commands(target_dir: Path) -> ListResult:
    """List all commands in a target directory, grouped by managed vs local."""
    manifest = read_manifest(target_dir)
    result = ListResult()

    if not target_dir.is_dir():
        return result

    managed_names = set()
    if manifest is not None:
        managed_names = {name for name, entry in manifest.commands.items() if entry.managed}

    for path in sorted(target_dir.glob("*.md")):
        filename = path.name
        if filename in managed_names:
            result.managed.append(ListEntry(filename=filename, managed=True))
        else:
            result.local.append(ListEntry(filename=filename, managed=False))

    return result
