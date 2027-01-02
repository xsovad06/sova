"""Clear untracked files that a branch switch or reset to ``ref`` would refuse to overwrite.

A stash that leaves SOVA's runtime files in place cannot move an untracked file out of git's way, and git aborts when
the target ref tracks the same path. That happens to a spec, which SpecStep writes into the primary checkout and the PR
commits from a worktree, and to a runtime file a PR leaked into history. A stashed spec would make ``git stash pop``
abort and strand the entry, so it is cleared first (docs/architecture/rebase-sync-branch-stash.md).

``runtime_stash_pathspecs()`` and ``stage_all_except()`` build the stashes' and the ``git add -A``'s pathspecs without
the excludes git would refuse. Both raise when their probe fails: a stash or an add on guessed pathspecs can fail
halfway or stage a runtime file. The collision helpers are best effort on git failures, and raise only where an operator
has to decide something.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from sova.git.artifact_exclusions import (
    AGENT_NOTE_PREFIXES,
    MIRRORED_PREFIXES,
    RUNTIME_STATE_PATHS,
    SOVA_STATE_DIR,
    exclude_pathspecs,
    is_under_any,
    pathspec_include,
    unstage_command,
)
from sova.utils.logging import get_logger
from sova.utils.shell import run, run_checked

log = get_logger(component="git.untracked_collisions")

SPECS_DIR = ".claude/specs/"
# Where a local spec that differs from the upstream copy is moved: under the runtime state dir, so it is neither
# stashed nor committed, and nothing that globs `.claude/specs/` mistakes it for a live spec.
DISPLACED_SPECS_DIR = f"{SOVA_STATE_DIR}displaced-specs/"


async def _untracked(paths: tuple[str, ...], cwd: Path | None, *, include_ignored: bool) -> list[str] | None:
    """Untracked paths under *paths* (relative to *cwd*), or ``None`` when git failed."""
    args = ["git", "ls-files", "-z", "--others"]
    if not include_ignored:
        args.append("--exclude-standard")
    result = await run(*args, "--", *paths, cwd=cwd)
    if not result.success:
        log.warning("git.untracked_collisions.scan_failed", stderr=(result.stderr or "")[:200])
        return None
    return [p for p in result.stdout.split("\0") if p]


async def tracked_blobs(ref: str, dirs: tuple[str, ...], cwd: Path | None) -> dict[str, str] | None:
    """Map each path under the directories *dirs* (all when empty) that *ref* tracks to its blob id, or ``None`` when
    git failed.

    ``git ls-tree`` pathspecs are literal prefixes (no wildcards), so callers filter the result themselves.
    """
    result = await run("git", "ls-tree", "-r", "-z", ref, "--", *dirs, cwd=cwd)
    if not result.success:
        log.warning("git.untracked_collisions.ls_tree_failed", ref=ref, stderr=(result.stderr or "")[:200])
        return None
    blobs: dict[str, str] = {}
    for entry in filter(None, result.stdout.split("\0")):
        meta, _, path = entry.partition("\t")
        blobs[path] = meta.split()[2] if len(meta.split()) >= 3 else ""
    return blobs


async def _hash_files(paths: list[str], cwd: Path | None) -> list[str] | None:
    """Blob ids of *paths* from one ``git hash-object`` call, in order, or ``None`` when git failed."""
    result = await run("git", "hash-object", "--", *paths, cwd=cwd)
    hashes = result.stdout.split()
    if not result.success or len(hashes) != len(paths):
        log.warning("git.untracked_collisions.hash_failed", stderr=(result.stderr or "")[:200])
        return None
    return hashes


def _displaced_name(rel: str, blob: str) -> str:
    """A destination file name for the local copy of *rel*, unique per path and content."""
    path = Path(rel)
    digest = hashlib.sha1(rel.encode("utf-8"), usedforsecurity=False).hexdigest()[:6]
    return f"{path.stem}.{digest}.local-{blob[:8]}{path.suffix}"


async def set_aside_conflicting_specs(ref: str, cwd: Path | None = None) -> list[str]:
    """Clear each untracked ``.claude/specs/`` file that *ref* tracks, so a later stash and pop cannot collide.

    An identical copy is deleted, since the checkout restores it. One that differs, usual for a reviewed spec, is moved
    to ``.sova/displaced-specs/``, so the operator's text stays recoverable. Returns where the moved copies went
    (relative to *cwd*).
    """
    local_paths = await _untracked((SPECS_DIR,), cwd, include_ignored=False)
    if not local_paths:
        return []
    upstream = await tracked_blobs(ref, (SPECS_DIR,), cwd)
    if not upstream:
        return []
    colliding = [rel for rel in local_paths if rel in upstream]
    if not colliding:
        return []
    local_blobs = await _hash_files(colliding, cwd)
    if local_blobs is None:
        return []

    base = Path(cwd) if cwd is not None else Path.cwd()
    moved: list[str] = []
    for rel, blob in zip(colliding, local_blobs, strict=True):
        if blob == upstream[rel]:
            (base / rel).unlink(missing_ok=True)
            log.info("git.untracked_collisions.spec_already_upstream", path=rel)
            continue
        dest = base / DISPLACED_SPECS_DIR / _displaced_name(rel, blob)
        dest.parent.mkdir(parents=True, exist_ok=True)
        (base / rel).replace(dest)
        moved.append(str(dest.relative_to(base)))
        log.warning("git.untracked_collisions.spec_displaced", path=rel, moved_to=moved[-1], ref=ref)
    return moved


async def clear_conflicting_runtime_files(ref: str, cwd: Path | None = None) -> list[str]:
    """Delete untracked ``.sova/`` files that *ref* tracks, and raise for any other untracked runtime path it tracks.

    A ``.sova/`` file (the test baseline) is recomputed on the next run, so deleting it is safe. Any other
    runtime path (the live database, the log, ``mcp_secret``) is never overwritten or deleted here: the error
    names it so the operator can decide. Returns the deleted paths.
    """
    runtime_specs = tuple(pathspec_include(prefix) for prefix in RUNTIME_STATE_PATHS)
    local_paths = await _untracked(runtime_specs, cwd, include_ignored=True)
    if not local_paths:
        return []
    upstream = await tracked_blobs(ref, (".claude/", SOVA_STATE_DIR), cwd)
    if not upstream:
        return []
    colliding = [rel for rel in local_paths if rel in upstream]

    protected = [rel for rel in colliding if not rel.startswith(SOVA_STATE_DIR)]
    if protected:
        raise RuntimeError(
            f"Cannot switch to {ref}: it tracks SOVA runtime file(s) that exist locally as untracked files: "
            f"{', '.join(protected)}. SOVA will not overwrite them. Move or remove them (back up the database "
            "first if you need it), then retry."
        )

    base = Path(cwd) if cwd is not None else Path.cwd()
    for rel in colliding:
        (base / rel).unlink(missing_ok=True)
        log.warning("git.untracked_collisions.runtime_file_removed", path=rel, ref=ref)
    return colliding


_IGNORED_HEADER = "The following paths are ignored"


def _reported_ignored_paths(stderr: str) -> frozenset[str]:
    """The paths ``git add`` lists under its "The following paths are ignored" header (``LC_ALL=C`` output)."""
    lines = stderr.splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if line.startswith(_IGNORED_HEADER)), len(lines))
    paths: set[str] = set()
    for line in lines[start:]:
        if not line.strip() or line.startswith("hint:"):
            break
        paths.add(line.strip())
    return frozenset(paths)


async def _probe_exclude_pathspecs(
    excluded: tuple[str, ...],
    cwd: Path | None,
    *,
    extra: tuple[str, ...] = (),
    timeout: float = 300,  # NOSONAR(S7483) a cancelled git is killed and leaves index.lock behind
    env: dict[str, str] | None = None,
) -> tuple[tuple[str, ...], frozenset[str], tuple[str, ...]]:
    """Pathspecs for a whole-tree ``git add`` or stash that skips the runtime path prefixes *excluded*.

    Such a command exits 1 when an exclude names an ignored path that exists, ``git add -A`` after staging everything
    else, a stash after writing its entry. ``git add --dry-run`` fails the same way without side effects, and the paths
    it lists decide which excludes to drop: both commands skip ignored files on their own. Files a dropped name-prefix
    exclude still covers that are not ignored (``.claude/sova.db-wal`` when only ``.claude/sova.db`` is) are excluded
    one by one. A tracked file under an ignored directory cannot be excluded at all; the callers handle it.

    Returns the pathspecs, the ignored paths git listed, and the include pathspecs of the dropped excludes. Raises
    ``RuntimeError`` when the probe or the scan failed: that is not "nothing ignored", and the full excludes could fail
    halfway.
    """
    pathspecs = exclude_pathspecs(excluded, extra=extra)
    probe_env = {**(os.environ if env is None else env), "LC_ALL": "C"}
    probe = await run("git", "add", "--dry-run", "--", *pathspecs, cwd=cwd, timeout=timeout, env=probe_env)
    if probe.success:
        return pathspecs, frozenset(), ()
    ignored = _reported_ignored_paths(probe.stderr or "")
    if not ignored:
        raise RuntimeError(
            f"Cannot build the runtime-path excludes: the git add probe failed: {(probe.stderr or '')[:300]}"
        )
    includes = tuple(pathspec_include(prefix) for prefix in excluded if is_under_any(prefix.rstrip("/"), ignored))
    listing = ("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *includes)
    listed = await run(*listing, cwd=cwd, timeout=timeout, env=env)
    if not listed.success:
        raise RuntimeError(
            f"Cannot build the runtime-path excludes: the git ls-files scan failed: {(listed.stderr or '')[:300]}"
        )
    keep = tuple(rel for rel in listed.stdout.split("\0") if rel and not is_under_any(rel, ignored))
    return exclude_pathspecs(excluded, ignored, keep, extra), ignored, includes


async def runtime_stash_pathspecs(
    excluded: tuple[str, ...], cwd: Path | None = None, *, timeout: float = 300
) -> tuple[str, ...]:
    """Pathspecs for a ``git stash --include-untracked`` that leaves the runtime path prefixes *excluded* in place.

    A tracked file under an ignored directory cannot be excluded: the ``.sova/`` baseline is stashed and restored with
    the operator's work. Any other modified one (the live database, the log) raises ``RuntimeError`` before anything is
    stashed, as a failed probe does. *timeout* bounds each git call, for a caller on a request path.
    """
    pathspecs, ignored, includes = await _probe_exclude_pathspecs(excluded, cwd, timeout=timeout)
    if ignored:
        await _refuse_modified_tracked_runtime_files(includes, ignored, cwd, timeout)
    return pathspecs


async def stage_all_except(
    excluded: tuple[str, ...],
    cwd: Path | None = None,
    *,
    extra: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
) -> None:
    """``git add -A`` over the whole tree, leaving the path prefixes *excluded* (and the *extra* pathspecs) unstaged.

    Afterwards *excluded* is unstaged, which drops a tracked file under an ignored directory that no exclude can keep
    out, and anything staged there earlier. Contents stay on disk. When any of this fails, *excluded* is dropped from
    the index and a ``RuntimeError`` raised, so no later commit picks up a runtime file. *env* can name another index
    (``GIT_INDEX_FILE``).
    """
    try:
        pathspecs, _ignored, _includes = await _probe_exclude_pathspecs(excluded, cwd, extra=extra, env=env)
        await run_checked("git", "add", "-A", "--", *pathspecs, cwd=cwd, env=env)
        await run_checked(*unstage_command(excluded), cwd=cwd, env=env)
    except (RuntimeError, OSError) as exc:
        await _unstage_after_failure(excluded, cwd, env)
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Cannot stage the work: git could not run: {exc}") from exc


async def staged_removals(cwd: Path | None) -> frozenset[str]:
    """Paths staged for removal: an untracked file at one of them replaces a tracked file, so it is no agent note.

    Relative to *cwd*, like the ``git ls-files`` listings they are compared with.
    """
    result = await run_checked(
        "git", "diff", "--cached", "--relative", "--no-renames", "--diff-filter=D", "--name-only", "-z", cwd=cwd
    )
    return frozenset(path for path in result.stdout.split("\0") if path)


async def untracked_note_excludes(cwd: Path | None) -> tuple[str, ...]:
    """Literal exclude pathspecs for the untracked agent notes, so a whole-tree ``git add`` leaves them out."""
    listed = await run_checked("git", "ls-files", "--others", "--exclude-standard", "-z", cwd=cwd)
    notes = [path for path in listed.stdout.split("\0") if path.startswith(tuple(AGENT_NOTE_PREFIXES))]
    if not notes:
        return ()
    replaced = await staged_removals(cwd)
    return tuple(f":(exclude,literal){path}" for path in notes if path not in replaced)


def _is_note_only_path(path: str) -> bool:
    return path.startswith(tuple(AGENT_NOTE_PREFIXES)) and not path.startswith(tuple(MIRRORED_PREFIXES))


async def staged_moves_into_note_paths(cwd: Path | None, excludes: tuple[str, ...]) -> tuple[str, ...]:
    """Destinations of staged moves into an agent note prefix, read before ``stage_all_except()`` unstages them."""
    result = await run_checked(
        "git",
        "diff",
        "--cached",
        "--find-renames",
        "--diff-filter=R",
        "--name-status",
        "-z",
        "--",
        ":/",
        *excludes,
        cwd=cwd,
    )
    # One status, source and destination field per move.
    return tuple(path for path in result.stdout.split("\0")[2::3] if _is_note_only_path(path))


async def stage_tracked_note_edits(cwd: Path, moved: tuple[str, ...], excludes: tuple[str, ...]) -> None:
    """Stage what ``stage_all_except()`` left out under an agent note prefix although it is work.

    That is the edits to tracked files and the *moved* destinations. *excludes* keeps suspicious files out. Compares
    with the index, which ``stage_all_except()`` reset to ``HEAD`` for these paths, so an unborn ``HEAD`` works too.
    """
    result = await run_checked(
        "git",
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        "--",
        *(pathspec_include(prefix) for prefix in sorted(AGENT_NOTE_PREFIXES)),
        *excludes,
        cwd=cwd,
    )
    edited = [path for path in result.stdout.split("\0") if path and _is_note_only_path(path)]
    if edited:
        await run_checked("git", "add", "-u", "--", *(f":(literal){path}" for path in edited), cwd=cwd)
    present = [path for path in moved if os.path.lexists(cwd / path)]
    if present:
        # -f: the move was staged already, so an ignore rule must not drop its destination now.
        await run_checked("git", "add", "-f", "--", *(f":(literal){path}" for path in present), cwd=cwd)


async def _unstage_after_failure(
    excluded: tuple[str, ...], cwd: Path | None, env: dict[str, str] | None = None
) -> None:
    """Best-effort rollback of a failed ``stage_all_except()``: leave no excluded path in the index.

    Tries the targeted reset of *excluded* first, then a plain ``git reset -q`` (which unstages the work too, but
    contents stay on disk), and logs an error when neither succeeds. Never raises: the caller re-raises the original
    failure.
    """
    attempts = (unstage_command(excluded), ("git", "reset", "-q"))
    for command in attempts:
        try:
            result = await run(*command, cwd=cwd, env=env)
        except OSError:
            log.warning("git.untracked_collisions.unstage_after_failure_error", command=command[:3], exc_info=True)
            continue
        if result.success:
            return
        log.warning(
            "git.untracked_collisions.unstage_after_failure_failed",
            command=command[:3],
            error=(result.stderr or "")[:300],
        )
    log.error("git.untracked_collisions.index_unsafe", excluded=list(excluded))


async def _refuse_modified_tracked_runtime_files(
    includes: tuple[str, ...], ignored: frozenset[str], cwd: Path | None, timeout: float
) -> None:
    """Raise when a modified tracked runtime file lies under an ignored path, so the stash would move it.

    Git refuses an exclude for such a file, so the stash would replace the live database or log under the running
    server. Staged-only changes count too: the callers unstage first, but a failed unstage must not let one through.
    The ``.sova/`` baseline is recomputed on the next run and is stashed and restored like operator work.
    """
    changed: list[str] = []
    for scan in (("ls-files", "-z", "--modified"), ("diff", "-z", "--name-only", "--cached")):
        result = await run("git", *scan, "--", *includes, cwd=cwd, timeout=timeout)
        if not result.success:
            raise RuntimeError(
                f"Cannot build the stash pathspecs: the git {scan[0]} scan failed: {(result.stderr or '')[:300]}"
            )
        changed.extend(result.stdout.split("\0"))
    protected = sorted(
        {rel for rel in changed if rel and is_under_any(rel, ignored) and not rel.startswith(SOVA_STATE_DIR)}
    )
    if protected:
        raise RuntimeError(
            f"Cannot stash: SOVA runtime file(s) are tracked and modified, and git cannot leave them in place: "
            f"{', '.join(protected)}. SOVA will not stash them. Commit or restore them (back up the database first "
            "if you need it), then retry."
        )
