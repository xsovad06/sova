"""Pure git/text analysis guard against silent reverts and dependency pin downgrades; no LLM call.

A command that rewrites a branch's history (address-pr, rearrange-commits) can silently discard a change a sibling PR
landed on the base since the fork point (AGENTS.md, "Silent Reverts"). Pipeline validators and command recipes use this
one; it does not replace `invariants/silent-revert-guard.sh` (docs/architecture/git-diff-guard-scope.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sova.utils.logging import get_logger
from sova.utils.shell import run as run_shell

log = get_logger(component="core.pr_diff_guard")

# Generous, because a timeout here makes the whole guard inconclusive. No setting exists: raise it directly.
_FETCH_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class GuardResult:
    """Outcome of a guard check; ``ok=False`` always carries a human-readable ``reason``.

    ``inconclusive=True`` is "could not verify", not "verified bad": the caller must not record it as a confirmed revert
    (`sova/runs/outcome.py::_check_pr_diff_guard` maps it to "interrupted", not "failed").
    """

    ok: bool
    reason: str | None = None
    files: frozenset[str] = frozenset()
    inconclusive: bool = False
    # The branch's fork point from the base before and after the run. A second guard (the pin-downgrade scan) diffs each
    # side from its own, since the run may have rebased onto a newer base, and so tells "already there" from "introduced
    # by this run".
    pre_merge_base: str | None = None
    post_merge_base: str | None = None


@dataclass(frozen=True)
class PinDowngrade:
    """A dependency pin that moved backward in the diff."""

    file: str
    package: str
    from_version: str
    to_version: str


async def get_merge_base(repo_dir: Path | str, base_ref: str, head_ref: str = "HEAD") -> str | None:
    """Return the fork point SHA between ``base_ref`` and ``head_ref``, or None if unresolvable."""
    result = await run_shell("git", "merge-base", base_ref, head_ref, cwd=repo_dir)
    if not result.success:
        log.debug("pr_diff_guard.merge_base_failed", base_ref=base_ref, head_ref=head_ref, stderr=result.stderr[:200])
        return None
    return result.stdout.strip() or None


async def diff_file_set(repo_dir: Path | str, from_ref: str, to_ref: str) -> frozenset[str] | None:
    """Return the set of files that differ between two refs, or None on git failure."""
    result = await run_shell("git", "diff", "--name-only", from_ref, to_ref, cwd=repo_dir)
    if not result.success:
        log.debug("pr_diff_guard.diff_failed", from_ref=from_ref, to_ref=to_ref, stderr=result.stderr[:200])
        return None
    return frozenset(line.strip() for line in result.stdout.splitlines() if line.strip())


def detect_reverted_files(
    pre_run_files: frozenset[str],
    post_run_files: frozenset[str],
    base_changed_files: frozenset[str],
) -> frozenset[str]:
    """Return candidate files the command touched that are not this PR's own business.

    A file counts when it is new to the diff and the base changed it since the fork. Only a cheap pre-filter on paths:
    the branch may have made its own edit to it, so ``check_silent_revert`` confirms each candidate's content.
    """
    return (post_run_files - pre_run_files) & base_changed_files


async def _blob_sha(repo_dir: Path | str, ref: str, path: str) -> str | None:
    """Return the git blob SHA for ``path`` at ``ref``, or None if unresolvable."""
    result = await run_shell("git", "rev-parse", f"{ref}:{path}", cwd=repo_dir)
    if not result.success:
        return None
    return result.stdout.strip() or None


async def _confirm_content_reverted(
    repo_dir: Path | str, path: str, head_ref: str, pre_merge_base: str, base_ref: str
) -> tuple[bool, bool]:
    """Confirm a set-identity candidate actually carries reverted content, as ``(reverted, inconclusive)``.

    A revert is the branch head's blob being identical to the pre-run one while the base's differs: content from before
    the sibling's fix survived the rebase. A branch's own new edit gives a different blob and is none.

    No blob at the head is a deletion by the branch, which may be deliberate: inconclusive. No blob before the run means
    the base added the file after the fork, so there was nothing to revert. An unresolvable base blob stays fail-closed
    as a confirmed revert.
    """
    head_blob = await _blob_sha(repo_dir, head_ref, path)
    if head_blob is None:
        return False, True
    pre_blob = await _blob_sha(repo_dir, pre_merge_base, path)
    if pre_blob is None:
        return False, False
    base_blob = await _blob_sha(repo_dir, base_ref, path)
    if base_blob is None:
        return True, False
    return head_blob == pre_blob and head_blob != base_blob, False


async def _commit_present_locally(repo_dir: Path | str, sha: str) -> bool:
    """Check whether ``sha`` resolves to a commit object already in the local repo."""
    result = await run_shell("git", "cat-file", "-e", f"{sha}^{{commit}}", cwd=repo_dir)
    return result.success


async def check_silent_revert(
    repo_dir: Path | str,
    base_branch: str,
    pre_run_sha: str,
    head_ref: str = "HEAD",
) -> GuardResult:
    """Check that a squash-capable command did not silently revert a sibling PR's change.

    ``base_branch`` is fetched first: a stale ``origin/<base_branch>`` would miss a sibling PR that landed just now. The
    PR's file set before (``pre_run_sha``) and after (``head_ref``) is each taken against its own fork point, since the
    command may have rebased in between.

    ``pre_run_sha`` may be a commit pushed from elsewhere that this repo never fetched. That is "cannot verify", not
    "verified bad", so a baseline still missing after a fetch of ``head_ref`` skips the check with ``ok=True``.
    """
    base_ref = f"origin/{base_branch}"

    fetch_result = await run_shell("git", "fetch", "origin", base_branch, cwd=repo_dir, timeout=_FETCH_TIMEOUT_SECONDS)
    if not fetch_result.success:
        log.debug("pr_diff_guard.fetch_base_failed", base_branch=base_branch, stderr=fetch_result.stderr[:200])
        return GuardResult(ok=False, reason=f"could not fetch {base_ref} to verify the diff", inconclusive=True)

    if not await _commit_present_locally(repo_dir, pre_run_sha):
        if head_ref != "HEAD":
            await run_shell("git", "fetch", "origin", head_ref, cwd=repo_dir, timeout=_FETCH_TIMEOUT_SECONDS)
        if not await _commit_present_locally(repo_dir, pre_run_sha):
            log.info("pr_diff_guard.baseline_unavailable", pre_run_sha=pre_run_sha[:12])
            return GuardResult(ok=True)

    pre_merge_base = await get_merge_base(repo_dir, base_ref, pre_run_sha)
    if pre_merge_base is None:
        return GuardResult(
            ok=False,
            reason=f"could not resolve fork point for pre-run commit {pre_run_sha[:12]}",
            inconclusive=True,
        )

    post_merge_base = await get_merge_base(repo_dir, base_ref, head_ref)
    if post_merge_base is None:
        return GuardResult(ok=False, reason=f"could not resolve fork point for {head_ref}", inconclusive=True)

    pre_run_files = await diff_file_set(repo_dir, pre_merge_base, pre_run_sha)
    if pre_run_files is None:
        return GuardResult(
            ok=False,
            reason=f"could not diff pre-run commit {pre_run_sha[:12]} against its fork point",
            inconclusive=True,
        )

    post_run_files = await diff_file_set(repo_dir, post_merge_base, head_ref)
    if post_run_files is None:
        return GuardResult(ok=False, reason=f"could not diff {head_ref} against its fork point", inconclusive=True)

    # From pre_merge_base, not post_merge_base: after a rebase onto the current base the latter is the base tip and this
    # diff would be empty.
    base_changed_files = await diff_file_set(repo_dir, pre_merge_base, base_ref)
    if base_changed_files is None:
        return GuardResult(ok=False, reason=f"could not diff {base_ref} against its fork point", inconclusive=True)

    candidates = detect_reverted_files(pre_run_files, post_run_files, base_changed_files)
    confirmed: list[str] = []
    deleted: list[str] = []
    for path in sorted(candidates):
        reverted, inconclusive = await _confirm_content_reverted(repo_dir, path, head_ref, pre_merge_base, base_ref)
        if inconclusive:
            deleted.append(path)
        elif reverted:
            confirmed.append(path)

    # A confirmed revert wins over an inconclusive deletion, so every candidate is judged first: otherwise a deletion
    # that happens to sort first would hide the revert.
    if confirmed:
        return GuardResult(
            ok=False,
            reason=(
                f"possible silent revert: {', '.join(confirmed)} "
                f"{'was' if len(confirmed) == 1 else 'were'} not part of this PR but "
                f"changed by {base_branch} since the fork point"
            ),
            files=frozenset(confirmed),
            pre_merge_base=pre_merge_base,
            post_merge_base=post_merge_base,
        )

    if deleted:
        return GuardResult(
            ok=False,
            reason=(f"branch deleted {', '.join(deleted)}, which {base_branch} also changed"),
            inconclusive=True,
            pre_merge_base=pre_merge_base,
            post_merge_base=post_merge_base,
        )

    return GuardResult(ok=True, pre_merge_base=pre_merge_base, post_merge_base=post_merge_base)


# Dependency files eligible for pin-downgrade detection, mapped to their parser.
_PYTHON_REQUIREMENT_RE = re.compile(
    r"^(?P<marker>[+-])\s*[\"']?(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>[A-Za-z0-9.!+*-]+)"
)
_NPM_LOCK_RE = re.compile(r'^(?P<marker>[+-])\s*"version":\s*"(?P<version>[^"]+)"')
_PACKAGE_JSON_DEP_RE = re.compile(r'^(?P<marker>[+-])\s*"(?P<name>[^"]+)":\s*"\^?~?(?P<version>\d[^"]*)"')

_PYTHON_DEP_FILES = ("requirements.txt", "requirements-dev.txt", "pyproject.toml")
_NPM_DEP_FILES = ("package.json", "package-lock.json")

# package.json's own metadata keys, which match _PACKAGE_JSON_DEP_RE too. A project that lowers its own version or an
# engines range downgrades no dependency.
_PACKAGE_JSON_METADATA_KEYS = frozenset(
    {"name", "version", "engines", "node", "npm", "main", "module", "license", "private", "packageManager"}
)


def _is_python_dep_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name in _PYTHON_DEP_FILES or name.startswith("requirements")


def _is_npm_dep_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name in _NPM_DEP_FILES


# The line that opens a lockfile package entry: `"node_modules/requests": {` (npm v2/v3, keyed by path) or
# `"requests": {` (v1, by bare name). Matched on context lines too, since only the key is needed.
_LOCKFILE_KEY_OPEN_RE = re.compile(r'^[ +-]\s*"(?P<key>[^"]+)":\s*\{\s*$')

# Containers of package entries, not entries themselves. A v2/v3 lockfile keys its root entry "", which
# _LOCKFILE_KEY_OPEN_RE never matches, so that version line would be reported as a downgrade of a package named
# "packages". A real entry sets `current_key` to its own name first.
_LOCKFILE_CONTAINER_KEYS = frozenset(
    {"packages", "dependencies", "devDependencies", "optionalDependencies", "peerDependencies", "engines"}
)


def _lockfile_package_name(key: str) -> str:
    """The package name in a lockfile key: what follows the last "node_modules/", or the whole key in a v1 file."""
    return key.rsplit("node_modules/", 1)[-1]


def _parse_pin_lines_positional(
    diff_text: str, pattern: re.Pattern[str]
) -> list[tuple[str | None, str | None, str | None]]:
    """Pair removed/added versions by their enclosing lockfile package key.

    A lockfile's "version" line does not name its package, and adjacency alone mispairs a replacement: when
    `npm install` swaps A for B, git prints A's removed entry right before B's added one. So a removal is paired with
    the next addition under the same key, and dropped when that key never recurs. Without any key line (a hand-built
    fragment) pairing falls back to adjacency.
    """
    pairs: list[tuple[str | None, str | None, str | None]] = []
    pending: dict[str | None, str] = {}
    current_key: str | None = None
    for line in diff_text.splitlines():
        key_match = _LOCKFILE_KEY_OPEN_RE.match(line)
        if key_match:
            current_key = key_match.group("key")
            continue
        m = pattern.match(line)
        if not m:
            continue
        if current_key in _LOCKFILE_CONTAINER_KEYS:
            continue
        version = m.group("version")
        if m.group("marker") == "-":
            pending[current_key] = version
        else:
            removed = pending.pop(current_key, None)
            if removed is not None:
                name = _lockfile_package_name(current_key) if current_key is not None else None
                pairs.append((name, removed, version))
    return pairs


def _parse_pin_lines_named(diff_text: str, pattern: re.Pattern[str]) -> list[tuple[str | None, str | None, str | None]]:
    """Pair removed/added versions by captured package name, per occurrence.

    A package can be pinned twice in one file (``dependencies`` and ``devDependencies``), and one slot per name would
    pair a removal from one section with an addition from the other. So the Nth removal of a name pairs with its Nth
    addition, and an unmatched one is dropped.
    """
    removed_by_name: dict[str, list[str]] = {}
    added_by_name: dict[str, list[str]] = {}
    name_order: list[str] = []
    for line in diff_text.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        groups = m.groupdict()
        name = groups["name"]
        version = groups["version"]
        if name not in removed_by_name and name not in added_by_name:
            name_order.append(name)
        bucket = removed_by_name if groups["marker"] == "-" else added_by_name
        bucket.setdefault(name, []).append(version)

    pairs: list[tuple[str | None, str | None, str | None]] = []
    for name in name_order:
        for removed, added in zip(removed_by_name.get(name, []), added_by_name.get(name, [])):
            pairs.append((name, removed, added))
    return pairs


def _parse_pin_lines(
    path: str, diff_text: str, pattern: re.Pattern[str]
) -> list[tuple[str | None, str | None, str | None]]:
    """Return a list of (package, removed_version, added_version) from a unified diff body.

    A pattern without a ``name`` group (``_NPM_LOCK_RE``) is paired by position, since grouping by name would collapse
    the whole file into one key. package.json's own metadata fields are dropped.
    """
    if "name" not in pattern.groupindex:
        pins = _parse_pin_lines_positional(diff_text, pattern)
    else:
        pins = _parse_pin_lines_named(diff_text, pattern)
    if path.endswith("package.json"):
        pins = [(name, removed, added) for name, removed, added in pins if name not in _PACKAGE_JSON_METADATA_KEYS]
    return pins


def _compare_versions(removed: str, added: str) -> bool | None:
    """Return True if ``added`` is older than ``removed``, None if unparseable."""
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        InvalidVersion = None  # noqa: N806 (mirrors the import name, both None means "not importable")
        Version = None  # noqa: N806

    if Version is not None:
        try:
            return Version(added) < Version(removed)
        except InvalidVersion:
            pass
        # A PEP 440 parse failure falls through to the coarser tuple-based comparison
        # below, not straight to "unknown": only that fallback's own unparseable
        # result means unknown.
        except Exception:  # noqa: BLE001 (unparseable version string must fall through to tuple comparison, not raise)
            pass

    def _tuple(v: str) -> tuple[int, ...] | None:
        parts = re.split(r"[.+-]", v)
        try:
            return tuple(int(p) for p in parts if p.isdigit())
        except ValueError:
            return None

    removed_t, added_t = _tuple(removed), _tuple(added)
    if removed_t is None or added_t is None or not removed_t or not added_t:
        return None
    return added_t < removed_t


def _pattern_for_dep_file(path: str) -> re.Pattern[str] | None:
    """Return the pin-matching pattern for a dependency file, or None if it isn't one."""
    if _is_python_dep_file(path):
        return _PYTHON_REQUIREMENT_RE
    if _is_npm_dep_file(path):
        return _PACKAGE_JSON_DEP_RE if path.endswith("package.json") else _NPM_LOCK_RE
    return None


def _downgrades_in_pins(path: str, pins: list[tuple[str | None, str | None, str | None]]) -> list[PinDowngrade]:
    """Filter parsed (name, removed, added) pins down to actual downgrades.

    Only flags a package that appears on both a removed and an added line:
    a pin appearing solely as added (new dependency) or solely as removed
    (deleted dependency) is never a downgrade.
    """
    downgrades: list[PinDowngrade] = []
    for name, removed, added in pins:
        if removed is None or added is None or removed == added:
            continue
        is_downgrade = _compare_versions(removed, added)
        if is_downgrade is None:
            log.info("pr_diff_guard.pin_version_unparseable", file=path, package=name, removed=removed, added=added)
            continue
        if is_downgrade:
            downgrades.append(
                PinDowngrade(file=path, package=name or "<lockfile entry>", from_version=removed, to_version=added)
            )
    return downgrades


async def _pin_downgrades_for_file(
    repo_dir: Path | str, from_ref: str, to_ref: str, path: str, pattern: re.Pattern[str]
) -> tuple[list[PinDowngrade], bool]:
    """Return ``(downgrades, inconclusive)`` for one dependency file's diff."""
    result = await run_shell("git", "diff", from_ref, to_ref, "--", path, cwd=repo_dir)
    if not result.success:
        log.warning("pr_diff_guard.pin_diff_failed", path=path, stderr=result.stderr[:200])
        return [], True
    return _downgrades_in_pins(path, _parse_pin_lines(path, result.stdout, pattern)), False


async def check_pin_downgrades(repo_dir: Path | str, from_ref: str, to_ref: str) -> tuple[list[PinDowngrade], bool]:
    """Detect dependency pins that moved to an older version, as ``(downgrades, inconclusive)``.

    ``inconclusive`` means a diff failed and the scan cannot be trusted; "no downgrades" would silently turn the check
    off on a git failure.
    """
    changed = await diff_file_set(repo_dir, from_ref, to_ref)
    if changed is None:
        log.warning("pr_diff_guard.pin_scan_diff_failed", from_ref=from_ref, to_ref=to_ref)
        return [], True
    if not changed:
        return [], False

    downgrades: list[PinDowngrade] = []
    inconclusive = False
    for path in sorted(changed):
        pattern = _pattern_for_dep_file(path)
        if pattern is None:
            continue
        file_downgrades, file_inconclusive = await _pin_downgrades_for_file(repo_dir, from_ref, to_ref, path, pattern)
        downgrades.extend(file_downgrades)
        inconclusive = inconclusive or file_inconclusive

    return downgrades, inconclusive
