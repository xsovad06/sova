"""Reuse of a check-command run across pipeline call sites.

A later call site of one autonomous cycle skips a check that already passed for the identical worktree content and
command. Reuse is keyed to content (merge base, every changed or untracked file, the command) and works only under
``PIPELINE_STAGE_ENV_KEY``, so a standalone ``/develop`` or ``/pr`` always runs its check. DevelopStep's inner loop is
the one in-process caller, through ``has_recorded_pass()``.

A call site records its result only inside the ``<check> && sova checks record`` chain: an agent in a fix loop re-runs
just the failing tests, so a later record would claim a full pass for content the full check never saw.

A check's own untracked outputs (coverage reports, build artifacts) are not content it read: ``record_result()`` notes
them as ``excluded`` and later lookups leave them out, until one is staged or committed and so is content again. The
marker is a JSON file under the worktree's ``.claude/agent-control/`` (docs/architecture/check-reuse-marker.md).
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sova.core.new_code_coverage import report_stamp
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="core.check_cache")

MARKER_FILENAME = "check-state.json"

# Written by should_skip() on a miss and consumed by the record_result() call chained after the check:
# the untracked paths from just before the check ran, so its own outputs can be told apart afterwards.
PENDING_FILENAME = "check-pending.json"

# The marker keeps the latest record plus this many earlier ones, each keyed to its own content hash
# and command text. One record would let a fast check recorded after the inner loop's full check
# overwrite it, so a later call site could never reuse the full pass.
EARLIER_RECORDS_KEPT = 3

# Set by sova.core.agent_dispatch on a pipeline step's agent, and nowhere else: a person's own session and the
# dashboard's start_command() never see it.
PIPELINE_STAGE_ENV_KEY = "SOVA_PIPELINE_STAGE"


def _marker_path(cwd: Path) -> Path:
    return cwd / ".claude" / "agent-control" / MARKER_FILENAME


def _pending_path(cwd: Path) -> Path:
    return cwd / ".claude" / "agent-control" / PENDING_FILENAME


async def _diff_base(cwd: Path) -> str | None:
    """Resolve the commit the worktree diff is taken against, or None if git cannot answer.

    The merge base with the base branch, not HEAD, which moves the moment CommitStep commits checked work although no
    file changed. HEAD is used when no base-branch ref is reachable, which only narrows reuse.
    """
    head = await run("git", "rev-parse", "HEAD", cwd=cwd)
    if not head.success or not head.stdout.strip():
        return None
    candidates: list[str] = []
    symref = await run("git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD", cwd=cwd)
    if symref.success and symref.stdout.strip():
        candidates.append(symref.stdout.strip())
    candidates += ["origin/main", "origin/master"]
    for ref in candidates:
        merge_base = await run("git", "merge-base", ref, "HEAD", cwd=cwd)
        if merge_base.success and merge_base.stdout.strip():
            return merge_base.stdout.strip()
    return head.stdout.strip()


async def _locate(cwd: Path) -> Path | None:
    """The repository top level, or None when git cannot answer.

    Every path in the key is relative to the top level, not to *cwd*: a check run from a
    subdirectory still reads files elsewhere in the repository (a root ``pyproject.toml``, a
    sibling package), and an edit there must change the key.
    """
    located = await run("git", "rev-parse", "--show-toplevel", cwd=cwd)
    if not located.success or not located.stdout.strip():
        return None
    return Path(located.stdout.strip())


# Advisory state this module writes. Matched at any depth: a call made from a subdirectory writes
# its marker under that subdirectory's ``.claude/agent-control/``, and the top-level listing must
# not see it as a worktree change.
_CONTROL_EXCLUDE = ":(exclude,glob)**/.claude/agent-control/**"


async def _untracked_paths(top: Path) -> set[str] | None:
    """The untracked, non-ignored paths in the repository (relative to *top*), or None when git cannot answer."""
    untracked = await run(
        "git", "ls-files", "-z", "--others", "--exclude-standard", "--", ".", _CONTROL_EXCLUDE, cwd=top
    )
    if not untracked.success:
        return None
    return {p for p in untracked.stdout.split("\0") if p}


async def _nested_repo_state(full: Path) -> str | None:
    """The state of a nested repository or submodule at *full*: its commit, or None when it is not provably clean.

    A commit alone would miss an uncommitted edit or a new file inside it, so a dirty nested
    repository reads as unhashable (no reuse) rather than as its commit.
    """
    if not (full / ".git").exists():
        # A submodule directory that was never checked out holds nothing a check could read.
        return "uninitialized"
    head = await run("git", "rev-parse", "HEAD", cwd=full)
    if not head.success or not head.stdout.strip():
        return None
    status = await run("git", "status", "--porcelain=v1", "-z", "--untracked-files=all", cwd=full)
    if not status.success or status.stdout.strip("\0\n "):
        return None
    return head.stdout.strip()


async def _unhashed_state(full: Path) -> str | None:
    """The state of a path that takes no hash-object, or None when it cannot be read (see _path_states())."""
    if full.is_symlink():
        return f"link:{os.readlink(full)}"
    if full.is_dir():
        head = await _nested_repo_state(full)
        return None if head is None else f"repo:{head}"
    # What exists here is a locked file, a socket or a fifo.
    return None if full.exists() else "absent"


async def _path_states(top: Path, paths: list[str], unreadable: str | None = None) -> dict[str, str] | None:
    """Each path's state by what the file holds now, or None when any state cannot be read.

    *unreadable*, when given, is the state of such a path instead, so the other paths' states are still returned. Each
    path gets an explicit state, never a default:

    - a regular file: its ``git hash-object`` blob plus the executable bit, which a check can test; no other stat data
    - a symlink: its target (``link:<target>``), since hash-object follows it: that fails on a link to a directory and
      misses a retarget to a file with the same bytes
    - a submodule or nested repository: ``repo:<checked-out commit>``, or None when it has uncommitted changes (see
      _nested_repo_state())
    - a path missing from the worktree: ``absent``
    - anything else (a socket, a fifo): None, so it never hashes like another path
    """
    states: dict[str, str] = {}
    to_hash: list[str] = []
    for path in paths:
        full = top / path.rstrip("/")
        if not full.is_symlink() and full.is_file() and (unreadable is None or os.access(full, os.R_OK)):
            to_hash.append(path)
            continue
        # One file git cannot open fails the whole hash-object batch, so it never gets there when *unreadable*.
        state = await _unhashed_state(full)
        if state is None:
            state = unreadable
        if state is None:
            return None
        states[path] = state
    if to_hash:
        hashed = await run("git", "hash-object", "--stdin-paths", cwd=top, stdin="\n".join(to_hash) + "\n")
        blobs = hashed.stdout.split()
        if not hashed.success or len(blobs) != len(to_hash):
            return None
        for path, blob in zip(to_hash, blobs):
            states[path] = f"{blob}{'x' if os.access(top / path, os.X_OK) else ''}"
    return states


async def _untracked_now(cwd: Path) -> set[str] | None:
    """Every untracked path in the repository, or None when git cannot answer."""
    top = await _locate(cwd)
    if top is None:
        return None
    return await _untracked_paths(top)


async def snapshot_untracked(cwd: Path) -> set[str] | None:
    """The untracked paths just before a check runs, to hand to record_result() as ``pre_untracked``.

    Only a path that did not exist then, or that an earlier record or seed_outputs() noted, counts as a check's output.
    Changed content alone never excludes a path that was already there. None when git cannot answer, which only disables
    that exclusion.
    """
    return await _untracked_now(cwd)


async def _changed_paths(top: Path, base: str) -> set[str] | None:
    """The paths that differ from *base* in commits, the index or the worktree, or None when git cannot answer."""
    changed = await run("git", "diff", "--name-only", "--no-renames", "-z", base, "--", ".", _CONTROL_EXCLUDE, cwd=top)
    if not changed.success:
        return None
    return {p for p in changed.stdout.split("\0") if p}


async def _tracked_fingerprint(cwd: Path) -> str | None:
    """Fingerprint of the merge base and every changed (not untracked) path, or None when git cannot answer.

    Ties a pending note to the moment it was written: an edit to tracked content since then
    means the note no longer describes what ran.
    """
    top = await _locate(cwd)
    base = await _diff_base(cwd)
    if top is None or base is None:
        return None
    changed = await _changed_paths(top, base)
    if changed is None:
        return None
    paths = sorted(changed)
    states = await _path_states(top, paths)
    if states is None:
        return None
    return "\n".join([base, *(f"{path}\x01{states[path]}" for path in paths)])


async def _content_fingerprint(cwd: Path, base: str, exclude_paths: frozenset[str] = frozenset()) -> str | None:
    """Fingerprint every file that differs from *base* or is untracked, by path and content hash.

    One set for committed, staged, unstaged and untracked paths: a new file moves from one listing to another when
    CommitStep runs ``git add``, and the same bytes must hash the same on both sides. It covers the whole repository,
    not *cwd*'s subtree. ``.claude/agent-control/`` is left out, or writing the marker would invalidate its own hash.

    *exclude_paths* are outputs of a recorded check (see record_result()), left out only while still untracked.
    """
    states = await _content_states(cwd, base, exclude_paths)
    if states is None:
        return None
    return "\n".join(f"{path}\x01{states[path]}" for path in sorted(states))


async def _content_states(
    cwd: Path, base: str, exclude_paths: frozenset[str] = frozenset(), unreadable: str | None = None
) -> dict[str, str] | None:
    """The path to content map behind _content_fingerprint(), or None when git cannot answer."""
    top = await _locate(cwd)
    if top is None:
        return None
    changed = await _changed_paths(top, base)
    untracked = await _untracked_paths(top)
    if changed is None or untracked is None:
        return None
    return await _path_states(top, sorted({*changed, *(untracked - exclude_paths)}), unreadable)


UNREADABLE = "unreadable"


async def worktree_path_states(cwd: Path) -> dict[str, str] | None:
    """What every path that is untracked or differs from the merge base holds now, or None when git cannot answer.

    Comparing two reads names the files a command changed in between. A path that cannot be read (a dirty nested
    repository) is UNREADABLE rather than hiding every other path.
    """
    base = await _diff_base(cwd)
    return None if base is None else await _content_states(cwd, base, unreadable=UNREADABLE)


async def _compute_hash(cwd: Path, check_cmd: str, exclude_paths: frozenset[str] = frozenset()) -> str | None:
    """Hash the worktree's content and check_cmd, or None when git cannot report the state.

    The merge base is part of the key, so a rebase invalidates reuse; origin/main's own position is not. None rather
    than a hash of a partial answer, which could match another worktree's: "could not determine the state" must never
    read as "the state matches".
    """
    base = await _diff_base(cwd)
    if base is None:
        log.warning("check_cache.hash_unavailable", reason="no_head")
        return None
    fingerprint = await _content_fingerprint(cwd, base, exclude_paths)
    if fingerprint is None:
        log.warning("check_cache.hash_unavailable", reason="git_failed", base=base)
        return None
    payload = "\x00".join([base, fingerprint, check_cmd])
    return hashlib.sha256(payload.encode("utf-8", errors="surrogateescape")).hexdigest()


def _read_marker(cwd: Path) -> dict | None:
    content = read_text_or_none(_marker_path(cwd))
    if content is None:
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _entries(marker: dict) -> list[dict]:
    """The latest record followed by the earlier ones the marker keeps (see EARLIER_RECORDS_KEPT).

    A marker that only carries seeded outputs (see seed_outputs()) holds no record yet.
    """
    earlier = marker.get("earlier")
    entries = [marker, *(e for e in earlier if isinstance(e, dict))] if isinstance(earlier, list) else [marker]
    return [e for e in entries if isinstance(e.get("hash"), str)]


def _seeded_of(marker: dict | None) -> frozenset[str]:
    raw = marker.get("seeded") if marker is not None else None
    return frozenset(p for p in raw if isinstance(p, str)) if isinstance(raw, list) else frozenset()


def is_pipeline_dispatch() -> bool:
    """Whether this process was spawned as a tool-using autonomous pipeline step.

    See PIPELINE_STAGE_ENV_KEY.
    """
    return os.environ.get(PIPELINE_STAGE_ENV_KEY, "").strip() == "1"


async def should_skip(cwd: Path, check_cmd: str) -> bool:
    """Return True when an identical check already passed earlier in this cycle; always False outside the pipeline.

    On a miss the caller is about to run the check, so the untracked paths are noted first (see PENDING_FILENAME) for
    the record call chained after it.
    """
    if not is_pipeline_dispatch():
        return False
    # An older note describes a run that is over: never let it outlive this call.
    _pending_path(cwd).unlink(missing_ok=True)
    if await has_recorded_pass(cwd, check_cmd):
        return True
    await _write_pending(cwd, check_cmd)
    return False


async def has_recorded_pass(cwd: Path, check_cmd: str) -> bool:
    """Return True when a pass is recorded for this exact worktree content and check command.

    should_skip()'s lookup without its pipeline gate, for DevelopStep's own process, which never has
    PIPELINE_STAGE_ENV_KEY. Each record's ``excluded`` outputs are left out of the current content too, so a rewritten
    coverage report does not turn a hit into a miss.
    """
    return await _matching_pass(cwd, check_cmd) is not None


async def recorded_report_stamp(cwd: Path, check_cmd: str) -> str | None:
    """The coverage report stamp stored with the pass :func:`has_recorded_pass` matches.

    ``None`` when no pass matches, ``""`` when the matching record stored no
    stamp (it predates the field, or the run wrote no report).
    """
    entry = await _matching_pass(cwd, check_cmd)
    if entry is None:
        return None
    stamp = entry.get("report_stamp")
    return stamp if isinstance(stamp, str) else ""


async def _matching_pass(cwd: Path, check_cmd: str) -> dict | None:
    """The recorded pass for this exact worktree content and check command, or ``None``."""
    marker = _read_marker(cwd)
    if marker is None:
        return None
    # The command text is part of every hash, so a record for another command can never match.
    passed = [
        entry for entry in _entries(marker) if entry.get("passed") is True and entry.get("check_cmd") == check_cmd
    ]
    hash_by_exclusion: dict[frozenset[str], str | None] = {}
    for entry in passed:
        excluded = _excluded_of(entry)
        if excluded not in hash_by_exclusion:
            hash_by_exclusion[excluded] = await _compute_hash(cwd, check_cmd, excluded)
        current = hash_by_exclusion[excluded]
        if current is not None and current == entry.get("hash"):
            return entry
    return None


async def _write_pending(cwd: Path, check_cmd: str) -> None:
    """Note the untracked paths before a check runs. Advisory: a failure only costs a later hit.

    The note also carries a fingerprint of the tracked state (see _tracked_fingerprint()), so a record
    taken after that state changed (a failed check, then a code fix) does not trust it.
    """
    untracked = await _untracked_now(cwd)
    tracked = await _tracked_fingerprint(cwd)
    if untracked is None or tracked is None:
        _pending_path(cwd).unlink(missing_ok=True)
        return
    try:
        path = _pending_path(cwd)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"check_cmd": check_cmd, "tracked": tracked, "untracked": sorted(untracked)}), encoding="utf-8"
        )
    except OSError as exc:
        log.warning("check_cache.pending_failed", error=str(exc), check_cmd=check_cmd)


async def _take_pending(cwd: Path, check_cmd: str) -> set[str] | None:
    """Consume the pending note: the pre-check untracked state when it is still valid for *check_cmd*, else None.

    Single use, so a later record call never inherits an old note and takes a file an agent created since for a check
    output. Valid only while the tracked state is the one it was written under: a code fix after a failed run discards
    it.
    """
    content = read_text_or_none(_pending_path(cwd))
    try:
        _pending_path(cwd).unlink(missing_ok=True)
    except OSError:
        return None
    if content is None:
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("check_cmd") != check_cmd or not isinstance(data.get("untracked"), list):
        return None
    tracked = data.get("tracked")
    if not isinstance(tracked, str) or tracked != await _tracked_fingerprint(cwd):
        return None
    return {p for p in data["untracked"] if isinstance(p, str)}


def _excluded_of(entry: dict) -> frozenset[str]:
    raw = entry.get("excluded")
    return frozenset(p for p in raw if isinstance(p, str)) if isinstance(raw, list) else frozenset()


async def record_result(
    cwd: Path,
    check_cmd: str,
    *,
    passed: bool,
    pre_untracked: set[str] | None = None,
    use_pending: bool = True,
) -> bool:
    """Persist the outcome of a check run, keyed to the worktree state that produced it.

    *pre_untracked* is the set of untracked paths from just before the run. A path untracked now that is not in it was
    created by the check and is recorded as ``excluded``, with the paths earlier records and seed_outputs() noted. A
    path that existed before is never excluded for its changed content: a formatter that rewrites a source file the
    agent created must not take it out of the key. Without a snapshot nothing is excluded, which only narrows reuse.

    *use_pending* is True only for the CLI call, which reads the note should_skip() left. An in-process caller whose own
    snapshot failed means "exclude nothing" and must not consume another call's note.

    A new entry replaces every earlier one for the same command whose content hash it matches, so an older pass never
    outvotes a later failure. Returns whether the marker was written. Recording is advisory and never raises:
    ``sova checks record`` runs chained after the real check, and a failure there would report a passing check as a
    failing one.
    """
    if pre_untracked is None and use_pending:
        pre_untracked = await _take_pending(cwd, check_cmd)
    previous = _read_marker(cwd)
    earlier_entries = _entries(previous) if previous is not None else []
    excluded: frozenset[str] = frozenset()
    if pre_untracked is not None:
        now = await _untracked_now(cwd)
        if now is not None:
            known = frozenset().union(_seeded_of(previous), *(_excluded_of(e) for e in earlier_entries))
            carried = known & now
            created = frozenset(p for p in now if p not in pre_untracked)
            excluded = carried | created
    state_hash = await _compute_hash(cwd, check_cmd, excluded)
    if state_hash is None:
        log.warning("check_cache.record_skipped", reason="hash_unavailable", check_cmd=check_cmd)
        return False
    entry = {
        "hash": state_hash,
        "passed": passed,
        "check_cmd": check_cmd,
        "excluded": sorted(excluded),
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if passed and (stamp := report_stamp(cwd)):
        # The coverage report this run wrote: a reader reusing the pass can tell whether a later run replaced it.
        entry["report_stamp"] = stamp
    current_by_exclusion: dict[frozenset[str], str | None] = {}
    earlier: list[dict] = []
    for e in earlier_entries:
        if e.get("hash") == state_hash:
            continue
        if e.get("check_cmd") == check_cmd:
            own = _excluded_of(e)
            if own not in current_by_exclusion:
                current_by_exclusion[own] = await _compute_hash(cwd, check_cmd, own)
            if current_by_exclusion[own] is not None and current_by_exclusion[own] == e.get("hash"):
                continue
        earlier.append({key: e[key] for key in entry if key in e})
    payload = {**entry, "earlier": earlier[:EARLIER_RECORDS_KEPT]}
    seeded = _seeded_of(previous)
    if seeded:
        payload["seeded"] = sorted(seeded)
    marker_path = _marker_path(cwd)
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("check_cache.record_failed", error=str(exc), check_cmd=check_cmd)
        return False
    log.info("check_cache.recorded", passed=passed, check_cmd=check_cmd)
    return True


async def seed_outputs(cwd: Path, pre_untracked: set[str] | None) -> bool:
    """Note the untracked paths a run created since *pre_untracked*, as outputs every later record carries.

    For CaptureBaselineStep's test run, which comes before any record: what it leaves (a coverage report) would
    otherwise sit in every key and change with each check run. Advisory: returns whether anything was written, and a
    failure only costs a later reuse.
    """
    if pre_untracked is None:
        return False
    now = await _untracked_now(cwd)
    if now is None:
        return False
    created = sorted(now - pre_untracked)
    if not created:
        return False
    previous = _read_marker(cwd) or {}
    payload = {**previous, "seeded": sorted(_seeded_of(previous) | set(created))}
    try:
        _marker_path(cwd).parent.mkdir(parents=True, exist_ok=True)
        _marker_path(cwd).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("check_cache.seed_failed", error=str(exc))
        return False
    return True


def clear_marker(cwd: Path) -> None:
    """Remove a worktree's marker and pending note, so a worktree reused across cycles never inherits a stale one.

    Non-fatal: both callers are steps whose own job must not fail over an advisory marker, and a surviving one still has
    to match the content hash.
    """
    try:
        _marker_path(cwd).unlink(missing_ok=True)
        _pending_path(cwd).unlink(missing_ok=True)
    except OSError as exc:
        log.warning("check_cache.clear_failed", error=str(exc), cwd=str(cwd))
