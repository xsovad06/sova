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
    # A manifest-tracked path whose source entry is gone entirely (see
    # ``_update_files()``): either a file-less entry dropped on any sync that
    # passes ``canonical_names``, or, under ``prune_stale``, a file deleted
    # because its on-disk content still matched the last-installed hash.
    removed: list[str] = field(default_factory=list)
    updated_files: list[str] = field(default_factory=list)
    # True when ``.sova-manifest.json`` itself was rewritten. A manifest repair
    # (adopting an already-canonical file, or refreshing a stale recorded hash)
    # counts as ``skipped`` and writes no command file, yet still dirties the
    # target's working tree, so an event reporting only ``updated``/``files``
    # would read as a pure no-op (issue #1139).
    manifest_written: bool = False


@dataclass
class DiffResult:
    """Result of a diff_commands() operation."""

    changed: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    # Rendered canonical content for every entry in `changed`/`new`, keyed by
    # filename. Populated as a byproduct of the hash comparison this function
    # already performs, so callers that need the content for display (e.g. the
    # settings review modal) don't have to read and render the file a second
    # time.
    rendered: dict[str, str] = field(default_factory=dict)
    # Every filename whose rendered hash was compared with the manifest and
    # matched. A source file that could not be read is skipped and appears in
    # none of `changed`/`new`/`unchanged`, so "absent from changed and new"
    # alone cannot tell "matches" from "was never compared"; a caller that
    # must have positive evidence of a match checks this list.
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

    ``result.skipped`` here is always an upfront exclusion count (an install
    never examines-then-skips a file the way an update does), so it is
    reported as ``filtered`` to stay directly comparable with
    ``_log_update()``'s ``filtered`` field, and ``skipped`` is a literal 0
    since that population doesn't exist on the install side.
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

    ``result.skipped`` conflates two different populations for commands: files
    excluded upfront by the runtime adapter or ``include_autonomous`` (never
    examined), and files ``_update_files()`` examined but found unchanged or
    adopted as managed. ``filtered`` carries the former as its own field so a
    log line can distinguish "excluded before inspection" from "inspected and
    found current" instead of folding both into one ``skipped`` count.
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
    """Rewrite a `name` workflow cross-reference back to Claude's `/name` slash syntax.

    ``workflow_names`` is ``None`` for every non-command target (guidelines,
    skills): only the commands_dir() render path needs this, since Claude's
    actual slash-command mechanics belong there, not baked into a generic
    helper every caller pays for. Scoped to prose lines the same way the
    Codex-side equivalent is (``sova.commands.skill_render``), so a reference
    inside a shell fence is left untouched.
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
    """Write *rendered* into *target_dir* at *target_path*, never through a symlink.

    ``Path.write_text`` follows symlinks, so an installed entry that is a symlink
    sent the render to the link's target instead of into the target directory.
    Projects do symlink commands to share them (see ``_copy2_skip_identical`` in
    ``sova/git/worktree.py``, which documents a command "kept in sync across
    projects via a symlink into ``~/.claude/commands``"), and those shared files
    were silently overwritten by any install or sync, with the symlink left in
    place pointing at corrupted content and the manifest recording success.

    Unlinking first guarantees the write lands inside the target directory. The
    entry becomes a regular file, so the sharing is undone rather than honoured;
    that is logged, since the alternative is destroying a file the caller never
    named. Issue #1094.
    """
    if target_path.is_symlink():
        try:
            resolved = target_path.resolve()
        except OSError:
            resolved = target_path
        log.warning("commands.symlink_replaced", path=str(target_path), pointed_at=str(resolved))
        target_path.unlink()

    # Enforce the containment this function exists to guarantee, rather than
    # leaving it as an assumption about the callers. Checked after the unlink so
    # the literal destination is validated, not a symlink's target. A filename
    # here is always a single path component from a directory listing, so a
    # violation means a collector was changed to emit a traversal; that is a
    # programming error and must fail loudly rather than skip the file and leave
    # the manifest recording a hash for something never written. Mirrors the
    # is_relative_to guard in _copy_worktree_files (sova/git/worktree.py).
    base = target_dir.resolve()
    destination = target_path.resolve()
    if destination != base and not destination.is_relative_to(base):
        log.error("commands.write.path_traversal", path=str(target_path), base=str(base))
        raise ValueError(f"refusing to write outside {base}: {target_path}")

    # Write through the validated path rather than the original argument, so the
    # check above and the use below are the same variable.
    #
    # NOSONAR: S2083 flags this as path traversal because `rendered` (the command
    # body) is tainted, not the destination. Sonar's own flow names `rendered` as
    # the malicious value, and it reaches this call as file *content*, never as a
    # path segment. The destination is a single path component from a directory
    # listing, joined to an operator-chosen target directory and checked against
    # it by is_relative_to() immediately above, so writing tainted payload bytes
    # to it cannot traverse paths. Same reasoning and same rule as the marker in
    # sova/utils/mcp_config.py.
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

    ``result``, when given, is mutated in place and also returned, so a
    caller can hold a reference to it before calling and still see every file
    written so far if this function raises partway through the loop (e.g. a
    non-UTF-8 canonical source, or a path-traversal write). Without this, a
    caller's own exception handling would lose the very "what already
    happened" information it needs to log accurately.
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

    ``.sova-manifest.json`` lives in directories projects commit to git, so a
    cloned repository controls its keys. The retired-entry passes in
    ``_update_files()`` stat and unlink ``target_dir / filename`` for keys no
    canonical source vouches for, and a key such as ``../../some/file`` with
    that file's hash would otherwise delete a file outside the managed
    directory. A key is accepted only when it is relative, has no ``..``
    component, and its parent directory resolves inside ``target_dir``. The
    final component is not resolved, so a symlinked entry is judged by where
    it sits, not by where it points (unlinking it removes only the link).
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

    ``result``, when given, is mutated in place and also returned, so a
    caller can hold a reference to it before calling and still see every
    file updated, conflicted, or pruned so far if this function raises
    partway through the loop (e.g. a non-UTF-8 canonical source, or a
    path-traversal write). Without this, a caller's own exception handling
    would lose the very "what already happened" information it needs to log
    accurately.

    ``filenames``, when not ``None``, restricts the update to that explicit
    subset of ``source_files`` (an empty list means "update nothing").

    ``prune_stale``, only honored when ``filenames`` is ``None`` (a
    caller-restricted subset is never the full canonical set, so it must
    never be read as "everything else is gone"), additionally removes any
    manifest entry absent from ``source_files`` entirely. This covers a
    source renamed or retired out from under an existing install (e.g. a
    standalone skill losing its ``sova-`` prefix, issue #1136): without it,
    the old installed path survives forever alongside the new one, since the
    main loop above only ever touches filenames it was actually given. Only
    a ``managed`` entry whose on-disk content still matches the recorded
    hash is removed unconditionally; a locally-modified managed entry is
    reported via ``result.conflicts`` instead (same list the main loop above
    already uses for "needs a human") unless ``force=True``, in which case
    the explicit override is read as the user asking for the retired copy
    to go regardless of the local edit. An unmanaged entry is never touched
    at all, so project-owned content can't be silently deleted no matter
    what ``force`` is. ``prune_force``, when not ``None``, replaces ``force``
    for that one decision, so a caller can force-overwrite current files
    while still only reporting a locally-modified retired one.

    ``canonical_names``, when given, is the caller's complete, un-narrowed
    set of canonical names (``source_files`` may already be narrowed by
    ``include_autonomous`` and ``filenames``, so it cannot stand in for it).
    It replaces the names of ``source_files`` as the prune set, and also
    enables a drop pass on every non-empty sync, selective ones included: a
    managed entry absent from ``canonical_names`` whose file is also gone
    from ``target_dir`` is removed from the manifest. That pass deletes no
    file, so it needs no ``prune_stale`` opt-in (issue #1350). Both passes
    skip a manifest key that does not name a path inside ``target_dir`` (see
    ``_manifest_key_inside()``).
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
            # No manifest entry means SOVA never installed this filename here,
            # which includes the "no manifest at all yet" case (a target
            # directory that pre-dates SOVA managing it, e.g. a hand-authored
            # tree a runtime adapter mirrors into, or whose manifest was
            # deleted/corrupted after a prior install).
            if target_path.is_file():
                local_text = read_text_or_none(target_path)
                installed_hash = file_hash(local_text) if local_text is not None else None
                if installed_hash == new_hash:
                    # Content already matches canonical: this is recovery after a
                    # missing manifest entry, not unmanaged content. Adopt it as
                    # managed rather than reporting a conflict that --force would
                    # be needed to clear, since --force here would also overwrite
                    # the genuinely divergent, unmanaged case just below.
                    working.commands[filename] = ManifestEntry(hash=new_hash, managed=True)
                    manifest_dirty = True
                    result.skipped += 1
                    continue
                # Genuinely divergent (or unreadable) pre-existing content is
                # therefore unmanaged content, not a stale install, and must not
                # be silently overwritten; only a genuinely missing path is safe
                # to write without asking.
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
            # Canonical hasn't changed since the manifest was last written, and this
            # isn't a forced (explicitly selected) sync: nothing to update, and
            # nothing to repair (the manifest already reflects canonical). Checked
            # before touching the local file at all, so a 'Sync All' (force=False)
            # only reads/hashes local files whose canonical source actually changed,
            # matching the pre-repair fast path. A forced sync (the review-modal's
            # selective restore of a locally-modified or locally-deleted file) still
            # needs to check local drift even when canonical is unchanged, since
            # force means "restore this file" regardless of whether canonical moved.
            result.skipped += 1
            continue

        file_exists = target_path.is_file()
        local_text = read_text_or_none(target_path)
        installed_hash = file_hash(local_text) if local_text is not None else None

        if installed_hash == new_hash:
            # Local file already matches the new canonical content (e.g. the user
            # applied the upstream change by hand, or there's no local drift for
            # this forced sync to restore): nothing to write, but repair the stale
            # manifest hash so a future non-force sync doesn't derive a false
            # conflict from it.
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
                # An explicit --force is the user asking for the retired copy to go even
                # though it was locally modified; without it, a locally-modified retired
                # entry is reported exactly like any other conflict above, rather than
                # being silently kept forever with no way to clear it.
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

    The same two passes as :func:`_install_files` (workflow references back to
    Claude's slash syntax, then the project's template variables), so a recipe
    inlined into a prompt matches, byte for byte, the copy a sync would install.
    Raises ``FileNotFoundError`` when ``canonical_dir`` has no such file, and
    ``OSError`` or ``UnicodeDecodeError`` when it cannot be read.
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

    ``filenames``, when not ``None``, restricts the update to that explicit
    subset of discovered commands (an empty list means "update nothing").
    ``adapter``, when given, additionally restricts the update to commands
    whose frontmatter ``runtimes`` list (if any) names that adapter's runtime.

    Every sync drops a managed manifest entry that is gone from both the
    canonical set and the project. ``prune_stale`` additionally deletes a
    retired command whose content still matches its recorded hash (see
    ``_update_files()``); only a full sync should opt in. Both use the
    runtime-supported commands before the ``include_autonomous`` filter, so
    a sync without autonomous commands never prunes installed ones, and both
    are disabled when no discovered command is supported by ``adapter`` (a
    missing source, or one whose commands all target another runtime), so
    that never reads as "everything was retired". ``prune_force`` is passed
    through to ``_update_files()``.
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
            # An unreadable canonical file (corrupted install, bad checkout, a
            # non-UTF-8 edit) must not abort the whole diff. Skip it: it's
            # already in canonical_names, so it won't be misreported as
            # "removed" either. It simply doesn't appear as changed/new until
            # it becomes readable again.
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
                # An unreadable canonical file degrades the same way a removed
                # one does: there's nothing to diff it against, so treat it as
                # "removed" rather than letting the exception abort the whole
                # reverse diff.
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

    ``adapter``, when given, restricts the comparison to commands whose
    frontmatter ``runtimes`` list (if any) names that adapter's runtime,
    matching the same restriction ``update_commands()``/``install_commands()``
    apply. Without it, a command installed only for a different runtime (e.g.
    Codex-only) would be reported as "new" against a Claude Code target it
    was never meant to reach.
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

    ``filenames``, when not ``None``, restricts the update to that explicit
    subset of collected guidelines (an empty list means "update nothing").
    Retired guidelines are dropped or pruned as ``update_commands()``
    describes; an empty ``guidelines_dir`` returns before either runs.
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

    No prefixing: a runtime that needs a collision-safe target (e.g.
    Codex's ``.agents/skills/``, which pre-existing hand-authored content
    under plain names already occupies) handles that upstream of this
    function, in ``materialize_combined_skill_sources()``, which bakes the
    prefix directly into the scratch directory it hands this one (issue
    #1136).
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

    ``prune_stale`` removes any manifest entry absent from ``skills_dir``
    entirely (see ``_update_files()``), so the caller is responsible for
    guaranteeing ``skills_dir`` is a trustworthy, *complete* enumeration of
    everything that should exist at ``target_dir`` before opting in:
    whatever name is missing from it is read as "retired" and deleted,
    with no way for this function to tell "genuinely retired" apart from
    "the caller's own source enumeration silently came up short." It
    defaults to off, and only ``sova.agents.sync.sync_runtime_skills()``
    opts in today. A runtime-support filter narrowing ``skills_dir`` is an
    intended, desirable prune trigger there (a command that stops
    supporting the runtime should be removed); an enumeration that fails
    open to an empty or partial view because its own source directory is
    missing or unreadable is not, which is exactly why that caller only
    passes ``prune_stale=True`` after confirming its canonical commands
    directory actually resolved (see its own docstring, issue #1136).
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
    """Leftover sibling files inside a SOVA-managed skill directory, keyed by skill name.

    A skill installs exactly one file, ``SKILL.md`` (see ``_collect_skills()``);
    anything else sitting alongside it is content orphaned by a prior on-disk
    layout (e.g. a three-file ``README.md``/``design-standards.md`` shape
    folded into a single ``SKILL.md``, issue #1136) that neither the manifest
    nor any installer ever cleans up on its own. Scoped to manifest-tracked
    (``managed: true``) skill directories only, so project-owned content
    sharing the same parent directory is never reported.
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
