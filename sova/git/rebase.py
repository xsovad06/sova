"""Rebase with LLM-assisted conflict resolution."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypedDict, Unpack

from sova.config.loader import load_config
from sova.git.artifact_exclusions import WORKTREE_STASH_EXCLUDED_PATHS, unstage_command
from sova.git.snapshot import WorktreeSnapshot, capture_snapshot, pin_snapshot, restore_snapshot, unpin_snapshot
from sova.git.untracked_collisions import clear_conflicting_runtime_files, runtime_stash_pathspecs, tracked_blobs
from sova.git.worktree import branch_can_move, unfinished_operation
from sova.llm.models import LLMResult
from sova.utils.aio import uninterrupted
from sova.utils.env import scrub_orchestrator_env
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run, run_checked

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.llm.provider import LLMProvider

log = get_logger(component="git.rebase")

_CONFLICT_MARKER_RE = re.compile(r"^(?:[<>|]{7}(?: .*)?|={7})$", re.MULTILINE)
# Omits the `=======` separator that _CONFLICT_MARKER_RE accepts: a bare seven-equals
# line is a valid markdown setext underline, and flagging one would abort a rebase
# that was resolved correctly.
_CONFLICT_FENCE_RE = re.compile(r"^(?:<{7}|>{7})(?: .*)?$", re.MULTILINE)

_DEFAULT_RESOLUTION_PROMPT = (
    "The following file has git merge conflicts. The file uses diff3 conflict style "
    "with three sections: ours (<<<<<<< HEAD), base (||||||| merged common ancestors), "
    "and theirs (>>>>>>> branch).\n\n"
    "Resolve all conflicts by producing the COMPLETE file content with no conflict markers. "
    "Return ONLY the file content, no explanations, no markdown fences.\n\n"
    "File: {filename}\n\n"
    "```\n{content}\n```"
)


class RebaseFailure(StrEnum):
    """Why a rebase-with-conflict-resolution attempt failed, for a caller that must explain it.

    ``RebaseResult.error`` can carry git or resolver output, so a caller that shows the failure to a user
    reads this instead, and never ``error``.
    """

    FETCH = "fetch"  # the base branch could not be fetched
    WORKTREE_FILES = "worktree_files"  # files in the worktree block the rebase (untracked runtime collisions)
    UNCOMMITTED = "uncommitted"  # the uncommitted changes conflict with the new base; all was put back as it was
    STASH = "stash"  # the worktree's uncommitted changes could not be put back and are kept in git stash
    RESOLVER = "resolver"  # the conflict resolver (an LLM call) failed
    CONFLICTS = "conflicts"  # conflicts remain after every resolution attempt
    COMMIT_CAP = "commit_cap"  # the branch has more commits than one attempt replays
    GIT = "git"  # git itself failed (a non-conflict rebase error, a failed continue or conflict check)
    UNRESTORED = "unrestored"  # the failed rebase could not be undone; ``RebaseResult.recovery_ref`` keeps the work
    RESTORE_POINT = "restore_point"  # the state to go back to could not be recorded, so nothing was attempted


@dataclass
class RebaseResult:
    """Outcome of a rebase-with-conflict-resolution attempt.

    A failure carries ``cause`` and, when files conflicted, their names in ``unresolved_files``. ``recovery_ref`` names
    the commit that keeps the work when a failed rebase could not be undone.
    ``recovery_branch`` is the branch that work belongs on.
    """

    success: bool
    conflicts_resolved: int = 0
    error: str = ""
    cause: RebaseFailure | None = None
    unresolved_files: tuple[str, ...] = ()
    recovery_ref: str = ""
    recovery_branch: str = ""


def _normalize_resolution(text: str) -> str:
    """Normalize text for consensus comparison."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    lines = [line.rstrip() for line in lines]
    return "\n".join(lines).rstrip("\n")


def _has_conflict_markers(text: str) -> bool:
    return bool(_CONFLICT_MARKER_RE.search(text))


def _has_unresolved_conflict(text: str) -> bool:
    """Detect conflict fences in on-disk file content."""
    return bool(_CONFLICT_FENCE_RE.search(text))


def _is_valid_resolution(text: str, *, original_non_marker_lines: int) -> bool:
    if _has_conflict_markers(text):
        return False
    if original_non_marker_lines > 0:
        result_lines = len(text.strip().splitlines()) if text.strip() else 0
        if result_lines < original_non_marker_lines * 0.5:
            return False
    return True


def _count_non_marker_lines(content: str) -> int:
    return sum(1 for line in content.splitlines() if not _CONFLICT_MARKER_RE.match(line))


def _select_consensus(resolutions: list[str], *, threshold: float) -> str | None:
    if len(resolutions) < 2:
        return None
    normalized = [_normalize_resolution(r) for r in resolutions]
    groups: dict[str, list[int]] = {}
    for i, norm in enumerate(normalized):
        if norm not in groups:
            groups[norm] = []
        groups[norm].append(i)

    total = len(normalized)
    for _norm_text, indices in sorted(groups.items(), key=lambda x: -len(x[1])):
        count = len(indices)
        if count >= total * threshold:
            return resolutions[indices[0]]
    return None


def _update_error_tracking(stderr: str | None, current_error: str) -> str:
    """Update error tracking, filtering out 'no rebase in progress' noise."""
    if stderr and "no rebase in progress" not in stderr.lower():
        return stderr[:300]
    return current_error


def _build_file_resolution_prompt(
    filename: str,
    content: str,
    *,
    template: str | None,
) -> str:
    template = template or _DEFAULT_RESOLUTION_PROMPT
    return template.format(filename=filename, content=content)


def _find_prompt_template(model: str, templates: dict[str, str]) -> str | None:
    for prefix in sorted(templates, key=len, reverse=True):
        if model.startswith(prefix) or f"/{prefix}" in model:
            return templates[prefix]
    return None


async def _configure_diff3(cwd: Path) -> None:
    result = await run("git", "config", "--local", "merge.conflictstyle", "diff3", cwd=cwd)
    if not result.success:
        log.warning("git.rebase.diff3_config_failed", stderr=(result.stderr or "")[:200])


async def _resolve_file_with_consensus(
    filename: str,
    file_content: str,
    *,
    models: list[str],
    providers: dict[str, LLMProvider],
    consensus_threshold: float,
    prompt_templates: dict[str, str],
    max_budget_usd: Decimal | None,
) -> tuple[str | None, Decimal]:
    """Fan out a single file to multiple models and attempt consensus.

    Returns (resolved_text, total_cost). resolved_text is None if no consensus.
    """
    cost = Decimal("0")
    if len(models) < 2:
        return None, cost

    original_non_marker = _count_non_marker_lines(file_content)
    # Advisory only: LiteLLM providers track cost but cannot enforce a cap.
    per_model_budget = max_budget_usd / len(models) if max_budget_usd else None

    async def _invoke_model(model_id: str) -> tuple[str | None, Decimal]:
        provider = providers[model_id]
        try:
            template = _find_prompt_template(model_id, prompt_templates)
            prompt = _build_file_resolution_prompt(filename, file_content, template=template)
            result = await provider.invoke(
                prompt,
                model=model_id,
                max_budget_usd=per_model_budget,
            )
            return result.text, result.cost_usd
        except Exception:  # noqa: BLE001 (one model failing must not abort the consensus round)
            log.warning("git.rebase.consensus_model_failed", model=model_id, file=filename, exc_info=True)
            return None, Decimal("0")

    tasks = [_invoke_model(m) for m in models]
    results = await asyncio.gather(*tasks)

    valid_resolutions: list[str] = []
    for text, model_cost in results:
        cost += model_cost
        if text is None:
            continue
        if not _is_valid_resolution(text, original_non_marker_lines=original_non_marker):
            log.info("git.rebase.invalid_resolution_filtered", file=filename)
            continue
        valid_resolutions.append(text)

    if not valid_resolutions:
        return None, cost

    winner = _select_consensus(valid_resolutions, threshold=consensus_threshold)
    return winner, cost


async def _get_conflicted_files(cwd: Path | None = None) -> list[str] | None:
    """Return files with merge conflicts, or None when the check could not run.

    None is distinct from an empty list: a failed check leaves the conflict
    state unknown and must never be read as "everything is resolved".
    """
    result = await run("git", "diff", "--name-only", "--diff-filter=U", cwd=cwd)
    if not result.success:
        log.warning("git.rebase.conflict_check_failed", stderr=(result.stderr or "")[:200])
        return None
    return [f.strip() for f in result.stdout.strip().splitlines() if f.strip()]


def _file_has_conflict(path: Path) -> bool:
    """Check on-disk content for conflict fences.

    A missing file is a valid resolution (deletion), and a binary or unreadable
    file cannot be scanned; both defer to the git-level unmerged check.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return _has_unresolved_conflict(content)


async def _unresolved_paths(files: list[str], *, cwd: Path) -> list[str] | None:
    """Verify that *files* were really resolved, returning those that were not.

    Returns None when the git-level check could not run. Git treats a file
    staged with conflict markers still inside it as resolved, so `rebase
    --continue` would happily commit those markers; the content check is what
    catches that.
    """
    unmerged = await _get_conflicted_files(cwd=cwd)
    if unmerged is None:
        return None
    unresolved = list(unmerged)
    for rel_path in files:
        if rel_path not in unresolved and _file_has_conflict(cwd / rel_path):
            unresolved.append(rel_path)
    return unresolved


def _load_consensus_config(
    cwd: Path,
) -> tuple[list[str], float, dict[str, str], float | None]:
    """Load conflict resolution config. Returns (models, threshold, templates, timeout).

    ``cr.models`` are invoked directly via ``LiteLLMProvider`` (see
    ``_create_providers``), with no vendor and no dialect prefix, which
    litellm routes straight to the Anthropic direct API against
    ``ANTHROPIC_API_KEY``. They are Anthropic model IDs by convention (the
    consensus feature was designed around Claude), so when the *actual*
    active backend is not ``Backend.FIRSTPARTY`` (``sova.llm.backends.
    detect_backend()``), those entries are dropped here rather than silently
    reaching Anthropic. This is deliberately a route check, not just a vendor
    check (``is_anthropic_capable()`` alone): ``llm.provider="claude-code"``
    is Anthropic-capable unconditionally, but ``CLAUDE_CODE_USE_VERTEX``/
    ``CLAUDE_CODE_USE_BEDROCK`` redirect it off FIRSTPARTY, and
    ``llm.provider="vertex"``/``"litellm"``/``"hybrid"`` route through
    LiteLLM under a backend that is never FIRSTPARTY either, even when
    ``cfg.llm.model`` itself names an Anthropic model (#924). Entries naming
    some other vendor are kept: an explicitly listed ``"gpt-5"`` under
    ``llm.provider="openai"`` is a coherent operator choice, not the implicit
    Anthropic assumption this guards. If fewer than two entries survive, the
    caller's existing ``use_consensus = len(cr_models) >= 2`` check degrades
    to the single-model path, which is already provider-routed through
    ``dispatch_runtime_prompt()``.
    """
    try:
        from sova.llm.backends import Backend, detect_backend, is_anthropic_model_id

        cfg = load_config(cwd)
        cr = cfg.conflict_resolution
        timeout = float(cfg.llm.cli_timeout) if cfg.llm.cli_timeout else None
        models = list(cr.models)
        if models and detect_backend(cfg.llm) is not Backend.FIRSTPARTY:
            kept = [model_id for model_id in models if not is_anthropic_model_id(model_id)]
            if kept != models:
                log.info(
                    "git.rebase.consensus_anthropic_models_dropped",
                    provider=cfg.llm.provider,
                    dropped=len(models) - len(kept),
                    msg="The active backend cannot serve the Anthropic consensus models "
                    "without a route bypass; dropping those entries.",
                )
                models = kept
        return models, cr.consensus_threshold, dict(cr.prompt_templates), timeout
    except Exception:  # noqa: BLE001 (conflict resolution falls back to defaults when config is unavailable)
        log.debug("git.rebase.config_load_failed", exc_info=True)
        from sova.config.models import ConflictResolutionConfig

        return [], ConflictResolutionConfig().consensus_threshold, {}, None


def _create_providers(
    models: list[str],
    timeout: float | None = None,
) -> dict[str, LLMProvider] | None:
    """Create LiteLLM providers for consensus models. Returns None if unavailable."""
    try:
        from sova.llm.litellm_provider import _HAS_LITELLM, LiteLLMProvider

        if not _HAS_LITELLM:
            log.warning(
                "git.rebase.litellm_unavailable",
                msg="Multi-model conflict resolution requires litellm. Falling back to single-model.",
            )
            return None
        providers: dict[str, LLMProvider] = {}
        for model_id in models:
            providers[model_id] = LiteLLMProvider(model=model_id, timeout=timeout)
        return providers
    except Exception:  # noqa: BLE001 (LiteLLM init surfaces arbitrary provider errors; consensus is then skipped)
        log.warning("git.rebase.litellm_provider_init_failed", exc_info=True)
        return None


async def _resolve_conflicts_with_llm(
    conflicted_files: list[str],
    *,
    cwd: Path,
    project_dir: Path | None = None,
    run_config: ProjectConfig | None = None,
    model: str | None = None,
    max_budget_usd: Decimal | None = None,
) -> LLMResult:
    """Start an agent that resolves the merge conflicts in the given files, as ``RebaseStep`` starts one."""
    from sova.core.agent_dispatch import dispatch_runtime_prompt
    from sova.core.steps.rebase import RebaseStep

    file_list = "\n".join(f"- `{f}`" for f in conflicted_files)
    prompt = (
        "The following files have git merge conflicts (<<<<<<< / ======= / >>>>>>> markers). "
        "Resolve each conflict by choosing the correct code or merging both sides as appropriate. "
        "Keep the code correct and all tests passing. Do NOT leave any conflict markers.\n\n"
        f"Conflicted files:\n{file_list}\n\n"
        "After resolving, leave the files unstaged. SOVA stages verified resolutions."
    )
    return await dispatch_runtime_prompt(
        RebaseStep(),
        prompt,
        model=model,
        task_type="rebase",
        cwd=cwd,
        config_dir=project_dir if project_dir is not None else cwd,
        run_config=run_config,
        max_budget_usd=max_budget_usd,
        renders=False,  # the sources are half-rebased
    )


def _read_conflicted(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


async def _stage_resolved_conflicts(files: list[str], *, cwd: Path, before: dict[str, bytes | None]) -> None:
    """Stage the resolutions the agent actually made, from SOVA's host process.

    A file it left as git did (*before*) stays unmerged: a binary or modify/delete conflict carries no markers, so
    staging it would keep one side and silently drop the other.
    """
    for rel_path in files:
        content = _read_conflicted(cwd / rel_path)
        if _file_has_conflict(cwd / rel_path) or (content is not None and content == before.get(rel_path)):
            continue
        result = await run("git", "add", "--", rel_path, cwd=cwd)
        if not result.success:
            log.warning("git.rebase.stage_failed", file=rel_path, stderr=(result.stderr or "")[:200])


async def _try_consensus_resolution(
    conflicted_files: list[str],
    *,
    cwd: Path,
    models: list[str],
    providers: dict[str, LLMProvider],
    consensus_threshold: float,
    prompt_templates: dict[str, str],
    max_budget_usd: Decimal | None,
) -> tuple[bool, Decimal]:
    """Attempt multi-model consensus resolution for all conflicted files.

    Returns (all_resolved, total_cost). When False is returned, earlier files
    may already be written and staged; the caller falls back to single-model.
    """
    total_cost = Decimal("0")
    per_file_budget = max_budget_usd / len(conflicted_files) if max_budget_usd and conflicted_files else None

    for filepath in conflicted_files:
        abs_path = cwd / filepath
        try:
            file_content = abs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            log.warning("git.rebase.file_read_failed", file=filepath, exc_info=True)
            return False, total_cost

        resolved, cost = await _resolve_file_with_consensus(
            filepath,
            file_content,
            models=models,
            providers=providers,
            consensus_threshold=consensus_threshold,
            prompt_templates=prompt_templates,
            max_budget_usd=per_file_budget,
        )
        total_cost += cost

        if resolved is None:
            log.info("git.rebase.no_consensus", file=filepath)
            return False, total_cost

        abs_path.write_text(resolved, encoding="utf-8")
        stage = await run("git", "add", filepath, cwd=cwd)
        if not stage.success:
            log.warning("git.rebase.stage_failed", file=filepath, stderr=(stage.stderr or "")[:200])
            return False, total_cost

    return True, total_cost


async def commits_behind(base: str, *, cwd: Path) -> int | None:
    """How many commits ``origin/<base>`` gained since the branch left it, or None when git cannot tell."""
    try:
        fork_point = (await run_checked("git", "merge-base", "HEAD", f"origin/{base}", cwd=cwd)).stdout.strip()
        gained = await run_checked("git", "rev-list", "--count", f"{fork_point}..origin/{base}", cwd=cwd)
        return int(gained.stdout)
    except (RuntimeError, OSError, ValueError) as exc:
        log.warning("git.rebase.base_position_unknown", base=base, error=str(exc)[:300])
        return None


async def blocking_git_state(cwd: Path, *, rebase_needed: bool) -> str:
    """What someone left unfinished in the worktree that has to be settled before going on, in words, or "".

    Unresolved conflicts and a rebase, which keeps HEAD off the branch, always do. Any other unfinished operation is
    only in the way of a rebase.
    """
    operation = await unfinished_operation(cwd)
    if operation and not rebase_needed and (await run("git", "symbolic-ref", "-q", "HEAD", cwd=cwd)).success:
        operation = ""
    conflicted = await _get_conflicted_files(cwd=cwd)
    found = [f"an unfinished git {operation}"] if operation else []
    if conflicted:
        found.append(f"unresolved conflicts in {', '.join(conflicted)}")
    if operation is None or conflicted is None:
        found.append("a state git could not read, which may be a conflict or an unfinished operation")
    return " and ".join(found)


async def _git(*args: str, cwd: Path, env: dict[str, str] | None = None) -> ShellResult:
    """Run a git command that changes the repository to its end: one killed by a cancellation leaves a lock behind."""
    return await uninterrupted(run("git", *args, cwd=cwd, env=env))


@dataclass
class _Attempt:
    """What one rebase has done so far, so that a failure or a cancellation at any point can undo it."""

    cwd: Path
    on_unrestored: Callable[[str], None] | None = None
    snapshot: WorktreeSnapshot | None = None
    pin: str = ""
    # All worktrees of a project share one stash list: the entry is found by this text, never by its position.
    stash_tag: str = ""
    stash_sha: str = ""
    replaying: bool = False
    reapplied: bool = False


async def _record_restore_point(attempt: _Attempt, base: str) -> None:
    """Record the state to go back to, or leave ``attempt.snapshot`` None with a warning."""
    try:
        snapshot = await capture_snapshot(attempt.cwd) if await branch_can_move(attempt.cwd) else None
    except OSError:
        snapshot = None
    pin = await pin_snapshot(attempt.cwd, snapshot, f"before the rebase onto {base}") if snapshot else None
    if snapshot is None or pin is None:
        log.warning("git.rebase.no_restore_point", cwd=str(attempt.cwd), base=base)
        return
    attempt.snapshot, attempt.pin = snapshot, pin


async def _stash_list(cwd: Path) -> list[tuple[str, str]] | None:
    """The commit and message of every stash entry, newest first, or None when git cannot list them."""
    listed = await run("git", "stash", "list", "--format=%H%x00%gs", cwd=cwd)
    if not listed.success:
        log.warning("git.rebase.stash_list_failed", stderr=(listed.stderr or "")[:200])
        return None
    entries = [line.partition("\0") for line in listed.stdout.splitlines()]
    return [(sha, message) for sha, _, message in entries]


async def _own_stash(attempt: _Attempt) -> str | None:
    """The commit of the stash entry this attempt pushed, "" when it pushed none, None when git cannot tell."""
    if attempt.stash_tag and not attempt.stash_sha:
        entries = await _stash_list(attempt.cwd)
        if entries is None:
            return None
        attempt.stash_sha = next((sha for sha, message in entries if attempt.stash_tag in message), "")
    return attempt.stash_sha


async def _set_work_aside(attempt: _Attempt, base: str) -> RebaseResult:
    """Stash the uncommitted changes; the result only says whether the rebase can start."""
    cwd = attempt.cwd
    # Only SOVA's runtime state stays out of this stash. `.claude/specs/` is stashed with the rest: a tracked spec
    # with uncommitted edits left in place would make `git rebase` refuse to run. Staged runtime files are
    # unstaged first (contents stay on disk), or restoring the stash would collide with them.
    unstage = await _git(*unstage_command(WORKTREE_STASH_EXCLUDED_PATHS)[1:], cwd=cwd)
    if not unstage.success:
        log.warning("git.rebase.unstage_failed", stderr=(unstage.stderr or "")[:200])
    # An untracked runtime file that origin/<base> tracks (a leaked `.sova/test-baseline.json`) stays in place through
    # the stash and would make `git rebase` abort with a bare git error: clear it, or fail naming the path.
    try:
        await clear_conflicting_runtime_files(f"origin/{base}", cwd)
    except RuntimeError as exc:
        return RebaseResult(success=False, error=str(exc)[:300], cause=RebaseFailure.WORKTREE_FILES)
    try:
        pathspecs = await runtime_stash_pathspecs(WORKTREE_STASH_EXCLUDED_PATHS, cwd)
    except RuntimeError as exc:
        return RebaseResult(success=False, error=str(exc)[:300], cause=RebaseFailure.GIT)

    attempt.stash_tag = f"sova-rebase-{uuid.uuid4().hex}"
    push = ("stash", "--include-untracked", "-m", attempt.stash_tag, "--", *pathspecs)
    # In the C locale, so that "nothing to stash" is a reliable signal.
    env = scrub_orchestrator_env({**os.environ, "LC_ALL": "C"})
    stash = await _git(*push, cwd=cwd, env=env)
    if not stash.success and attempt.snapshot is not None:
        # git stash refuses a file marked with `git add -N`; the recorded index holds everything but that mark.
        await _git("read-tree", "--reset", attempt.snapshot.index, cwd=cwd)
        stash = await _git(*push, cwd=cwd, env=env)
    if not stash.success:
        log.warning("git.rebase.stash_failed", stderr=(stash.stderr or "")[:200])
        if attempt.snapshot is not None:
            return RebaseResult(
                success=False, error="The uncommitted changes could not be stashed", cause=RebaseFailure.GIT
            )
        attempt.stash_tag = ""
    elif "No local changes to save" in stash.stdout:
        attempt.stash_tag = ""
    elif not await _own_stash(attempt):
        return RebaseResult(success=False, error="The new stash entry could not be read", cause=RebaseFailure.GIT)
    return RebaseResult(success=True)


async def _clashing_untracked_files(stash_sha: str, cwd: Path) -> tuple[list[str], list[str]] | None:
    """The stashed untracked files whose place the rebased branch takes: those that differ, and those that do not.

    None when git cannot tell.
    """
    untracked_parent = f"{stash_sha}^3"
    if not (await run("git", "rev-parse", "-q", "--verify", untracked_parent, cwd=cwd)).success:
        return [], []
    stashed = await tracked_blobs(untracked_parent, (), cwd)
    branch = await tracked_blobs("HEAD", (), cwd)
    if stashed is None or branch is None:
        return None
    folders = {str(parent) for path in branch for parent in PurePosixPath(path).parents}
    same = [path for path, blob in stashed.items() if branch.get(path) == blob]
    different = [
        path
        for path in stashed.keys() - set(same)
        if path in branch or path in folders or any(str(parent) in branch for parent in PurePosixPath(path).parents)
    ]
    return sorted(different), same


async def _apply_stash(attempt: _Attempt, different: list[str], same: list[str]) -> tuple[list[str], str] | None:
    """Apply the stashed changes. Returns None when all are back, else the files that conflict and git's own error.

    What was staged is staged again, unless it no longer applies to the new base: the changes then come back unstaged.
    *different* and *same* come from ``_clashing_untracked_files()``.
    """
    cwd = attempt.cwd
    # git stash refuses to write over a file, even one with the same content.
    for path in same:
        (cwd / path).unlink(missing_ok=True)
    # In the C locale, whose text says that only the index is in the way; nothing was applied then.
    env = scrub_orchestrator_env({**os.environ, "LC_ALL": "C"})
    applied = await _git("stash", "apply", "--index", attempt.stash_sha, cwd=cwd, env=env)
    if not applied.success and "conflicts in index" in (applied.stderr or "").lower():
        log.warning("git.rebase.index_not_reapplied", stash=attempt.stash_sha, stderr=applied.stderr[:200])
        applied = await _git("stash", "apply", attempt.stash_sha, cwd=cwd, env=env)
    if applied.success and not different:
        return None
    conflicted = await _get_conflicted_files(cwd=cwd) or []
    if attempt.snapshot is None and same:
        await _git("checkout", "HEAD", "--", *same, cwd=cwd)
    return sorted({*different, *conflicted}), (applied.stderr or "")[:200]


async def _reapply_work(attempt: _Attempt, rebased: RebaseResult) -> RebaseResult:
    """Put the stashed changes back on the rebased branch. Returns *rebased*, or the failure."""
    if not attempt.stash_sha:
        return rebased
    attempt.reapplied = True
    clashes = await _clashing_untracked_files(attempt.stash_sha, attempt.cwd)
    if clashes is None:
        different, detail = [], "the untracked files could not be compared"
    elif clashes[0] and attempt.snapshot is None:
        different, detail = clashes[0], ""
    else:
        # With a clash it is tried only to name the other conflicts too, which needs a way back.
        conflict = await _apply_stash(attempt, *clashes)
        if conflict is None:
            return rebased
        different, detail = conflict
    log.warning("git.rebase.stash_apply_failed", files=different, stderr=detail)
    return RebaseResult(
        success=False,
        conflicts_resolved=rebased.conflicts_resolved,
        error=f"Stash restore failed after the rebase: {', '.join(different) or detail}",
        cause=RebaseFailure.UNCOMMITTED if attempt.snapshot is not None else RebaseFailure.STASH,
        unresolved_files=tuple(different),
    )


async def _drop_stash(attempt: _Attempt) -> None:
    """Drop this attempt's stash entry. git drops by position only, which another worktree's push can shift."""
    sha = await _own_stash(attempt)
    for _ in range(3 if sha else 0):
        entries = await _stash_list(attempt.cwd)
        if entries is None:
            break
        position = next((i for i, (commit, _) in enumerate(entries) if commit == sha), None)
        if position is None:
            return
        dropped = await _git("stash", "drop", f"stash@{{{position}}}", cwd=attempt.cwd)
        if dropped.success and sha in dropped.stdout:
            return
        # The list moved in between and another run's entry was dropped: put that one back and look again.
        other = re.search(r"\b[0-9a-f]{40,64}\b", dropped.stdout) if dropped.success else None
        if other is None:
            break
        message = await run("git", "log", "-1", "--format=%s", other[0], cwd=attempt.cwd)
        await _git("stash", "store", "-m", message.stdout.strip() or "restored", other[0], cwd=attempt.cwd)
    if sha:
        log.warning("git.rebase.stash_drop_failed", stash=sha)


async def _forget(attempt: _Attempt) -> None:
    """Remove the copies of the uncommitted changes, which are back in the worktree."""
    await _drop_stash(attempt)
    if attempt.pin:
        await unpin_snapshot(attempt.cwd, attempt.pin)


async def _undo(attempt: _Attempt, failure: RebaseResult) -> RebaseResult:
    """Put everything back as it was before the attempt. Returns *failure*, amended when that is not possible."""
    cwd = attempt.cwd
    aborted = not attempt.replaying or (await _git("rebase", "--abort", cwd=cwd)).success
    if attempt.snapshot is None:
        return await _undo_without_snapshot(attempt, failure, aborted=aborted)
    if not aborted:
        # Forget the rebase; the snapshot puts the branch and the files back.
        await _git("rebase", "--quit", cwd=cwd)
    reason = await restore_snapshot(cwd, attempt.snapshot)
    if not reason:
        await _forget(attempt)
        return failure
    reason = f"{reason} after a failed rebase; the work is kept in {attempt.pin}"
    log.error("git.rebase.restore_failed", cwd=str(cwd), reason=reason)
    if attempt.on_unrestored is not None:
        attempt.on_unrestored(reason)
    return RebaseResult(
        success=False,
        conflicts_resolved=failure.conflicts_resolved,
        error=f"{failure.error}; {reason}",
        cause=RebaseFailure.UNRESTORED,
        unresolved_files=failure.unresolved_files,
        recovery_ref=attempt.pin,
        recovery_branch=attempt.snapshot.branch.removeprefix("refs/heads/"),
    )


async def _undo_without_snapshot(attempt: _Attempt, failure: RebaseResult, *, aborted: bool) -> RebaseResult:
    """Unstash after an abort. Returns *failure*, saying so when the rebase or the stashed work is left over."""
    if not aborted:
        # Nothing is applied onto a half-rebased worktree.
        failure = replace(failure, error=f"{failure.error}; git rebase --abort failed, the rebase is unfinished")
    sha = await _own_stash(attempt)
    if sha == "" and not attempt.stash_tag:
        return failure
    if sha and aborted and not attempt.reapplied:
        if (await _reapply_work(attempt, RebaseResult(success=True))).success:
            await _drop_stash(attempt)
            return failure
    kept = f"the uncommitted changes are kept in git stash ({sha or attempt.stash_tag})"
    log.error("git.rebase.work_left_in_stash", cwd=str(attempt.cwd), stash=sha or attempt.stash_tag)
    return replace(  # NOSONAR (replace keeps the dataclass type)
        failure, error=f"{failure.error}; {kept}", cause=RebaseFailure.STASH
    )


def _unverifiable(resolved: int, conflicted: list[str]) -> RebaseResult:
    """Give up when a conflict check could not run, rather than guessing.

    Every site that reads a conflict check routes its None case here, so the
    "a failed check is not a resolved conflict" invariant cannot be dropped
    by normalizing None to an empty list at one of them.
    """
    return RebaseResult(
        success=False,
        conflicts_resolved=resolved,
        error="Could not verify conflict resolution: the git conflict check failed",
        cause=RebaseFailure.GIT,
        unresolved_files=tuple(conflicted),
    )


@dataclass(frozen=True)
class _Consensus:
    """The models that vote on a conflict's resolution. Without *providers* a single model resolves it instead."""

    models: list[str]
    threshold: float
    templates: dict[str, str]
    providers: dict[str, LLMProvider] | None = None


async def _prepare_consensus(cwd: Path, project_dir: Path | None) -> _Consensus:
    models, threshold, templates, timeout = _load_consensus_config(project_dir or cwd)
    if len(models) < 2:
        return _Consensus(models, threshold, templates)
    await _configure_diff3(cwd)
    return _Consensus(models, threshold, templates, _create_providers(models, timeout=timeout))


@dataclass
class _Replay:
    """A rebase that stopped at a conflicting commit: how to resolve one, and how far it got."""

    cwd: Path
    consensus: _Consensus
    # Starts the single-model resolver on the conflicted files, within the budget it is given.
    resolve: Callable[..., Awaitable[LLMResult]]
    max_budget_usd: Decimal | None
    max_attempts: int
    conflicted: list[str]
    last_error: str
    resolved: int = 0
    cost: Decimal = Decimal("0")
    on_cost: Callable[[Decimal], None] | None = None

    def spend(self, cost: Decimal) -> None:
        self.cost += cost
        if self.on_cost is not None:
            self.on_cost(cost)

    @property
    def budget_left(self) -> Decimal | None:
        return None if self.max_budget_usd is None else self.max_budget_usd - self.cost

    @property
    def out_of_budget(self) -> bool:
        return self.budget_left is not None and self.budget_left <= 0

    def failure(self, error: str, cause: RebaseFailure) -> RebaseResult:
        return RebaseResult(
            success=False,
            conflicts_resolved=self.resolved,
            error=error,
            cause=cause,
            unresolved_files=tuple(self.conflicted),
        )


async def _continue_rebase(replay: _Replay) -> ShellResult:
    env = scrub_orchestrator_env({**os.environ, "GIT_EDITOR": "true"})
    continued = await _git("rebase", "--continue", cwd=replay.cwd, env=env)
    if not continued.success:
        replay.last_error = _update_error_tracking(continued.stderr, replay.last_error)
    return continued


def _log_continue_failed(continued: ShellResult, commit: int, **details: object) -> None:
    log.warning(
        "git.rebase.continue_failed",
        commit=commit,
        stdout=(continued.stdout or "")[:200],
        stderr=(continued.stderr or "")[:200],
        **details,
    )


async def _resolve_by_consensus(replay: _Replay, providers: dict[str, LLMProvider], commit: int) -> list[str] | None:
    """Let the models vote on the conflicted files. Returns those still in conflict, None when git cannot tell."""
    log.info("git.rebase.trying_consensus", files=replay.conflicted, commit=commit, models=replay.consensus.models)
    agreed, cost = await _try_consensus_resolution(
        replay.conflicted,
        cwd=replay.cwd,
        models=replay.consensus.models,
        providers=providers,
        consensus_threshold=replay.consensus.threshold,
        prompt_templates=replay.consensus.templates,
        max_budget_usd=replay.budget_left,
    )
    replay.spend(cost)
    if agreed:
        remaining = await _unresolved_paths(replay.conflicted, cwd=replay.cwd)
        if remaining is None:
            log.warning("git.rebase.verification_unavailable", commit=commit)
        if not remaining:
            return remaining
    return await _get_conflicted_files(cwd=replay.cwd) or replay.conflicted


async def _resolve_with_model(replay: _Replay, commit: int) -> RebaseResult | None:
    """Let the single-model resolver try up to ``max_attempts`` times. Returns the failure, None once resolved."""
    cwd = replay.cwd
    for attempt in range(1, replay.max_attempts + 1):
        conflicted = replay.conflicted
        if replay.out_of_budget:
            return replay.failure("No budget left to resolve the conflicts", RebaseFailure.RESOLVER)
        log.info("git.rebase.resolving_conflicts", files=conflicted, commit=commit, attempt=attempt)
        before = {rel_path: _read_conflicted(cwd / rel_path) for rel_path in conflicted}
        try:
            llm_result = await replay.resolve(conflicted, max_budget_usd=replay.budget_left)
            replay.spend(llm_result.cost_usd)
        except RuntimeError as exc:
            log.warning("git.rebase.llm_failed", commit=commit, attempt=attempt, error=str(exc))
            return replay.failure(str(exc), RebaseFailure.RESOLVER)

        await _stage_resolved_conflicts(conflicted, cwd=cwd, before=before)
        remaining = await _unresolved_paths(conflicted, cwd=cwd)
        if remaining is None:
            # A failed check means a structural fault (missing worktree, unreadable
            # index), which another resolution pass cannot fix and would pay for.
            log.warning("git.rebase.verification_unavailable", commit=commit, attempt=attempt)
            return _unverifiable(replay.resolved, conflicted)
        if not remaining:
            return None
        replay.conflicted = remaining

    log.warning("git.rebase.unresolved", remaining=replay.conflicted, commit=commit)
    return replay.failure(
        f"Unresolved conflicts after {replay.max_attempts} attempts: {', '.join(replay.conflicted)}",
        RebaseFailure.CONFLICTS,
    )


async def _continue_resolved(replay: _Replay, commit: int, *, by_consensus: bool) -> RebaseResult | None:
    """Continue after resolving a commit, noting the next commit's conflicts. Returns like ``_replay_commit()``."""
    replay.resolved += len(replay.conflicted)
    continued = await _continue_rebase(replay)
    if continued.success:
        return RebaseResult(success=True, conflicts_resolved=replay.resolved)
    if by_consensus:
        upcoming = await _get_conflicted_files(cwd=replay.cwd)
    else:
        upcoming = await _unresolved_paths(replay.conflicted, cwd=replay.cwd)
        _log_continue_failed(continued, commit, unresolved=upcoming)
    if upcoming is None:
        return _unverifiable(replay.resolved, replay.conflicted)
    replay.conflicted = upcoming
    return None


async def _replay_commit(replay: _Replay, commit: int) -> RebaseResult | None:
    """Resolve the commit the rebase stopped at and continue. Returns the result once the rebase is over, else None."""
    if not replay.conflicted:
        continued = await _continue_rebase(replay)
        if continued.success:
            return RebaseResult(success=True, conflicts_resolved=replay.resolved)
        _log_continue_failed(continued, commit)
        error = f"Rebase could not be completed: {replay.last_error[:200]}".rstrip(": ")
        return replay.failure(error, RebaseFailure.GIT)

    remaining: list[str] | None = replay.conflicted
    if replay.consensus.providers is not None and not replay.out_of_budget:
        remaining = await _resolve_by_consensus(replay, replay.consensus.providers, commit)
        if remaining is None:
            return _unverifiable(replay.resolved, replay.conflicted)
    if remaining:
        replay.conflicted = remaining
        failure = await _resolve_with_model(replay, commit)
        if failure is not None:
            return failure
    return await _continue_resolved(replay, commit, by_consensus=not remaining)


async def _replay_commits(
    base: str,
    consensus: _Consensus,
    resolve: Callable[..., Awaitable[LLMResult]],
    *,
    cwd: Path,
    max_budget_usd: Decimal | None,
    max_attempts: int,
    max_commits: int,
    on_cost: Callable[[Decimal], None] | None,
) -> tuple[RebaseResult, Decimal]:
    """Replay the branch's commits onto ``origin/<base>``; a failure can leave the rebase stopped halfway.

    *resolve* starts the single-model resolver on the conflicted files.

    *max_commits* caps the conflicting commits and *max_attempts* the resolver's tries at each one, so a
    multi-commit rebase cannot use up every try on its first commit.
    """
    started = await _git("rebase", f"origin/{base}", cwd=cwd)
    if started.success:
        return RebaseResult(success=True), Decimal("0")

    error = (started.stderr or started.stdout or "")[:300]
    conflicted = await _get_conflicted_files(cwd=cwd)
    if not conflicted:
        return RebaseResult(success=False, error=f"Rebase failed: {error}", cause=RebaseFailure.GIT), Decimal("0")

    replay = _Replay(
        cwd, consensus, resolve, max_budget_usd, max_attempts, conflicted, last_error=error, on_cost=on_cost
    )
    for commit in range(1, max_commits + 1):
        result = await _replay_commit(replay, commit)
        if result is not None:
            return result, replay.cost
    error = f"Exceeded max commits cap ({max_commits}, processed {max_commits} commits) during rebase"
    return replay.failure(error, RebaseFailure.COMMIT_CAP), replay.cost


class _ResolverOptions(TypedDict, total=False):
    """What only ``_resolve_conflicts_with_llm()`` reads."""

    run_config: ProjectConfig | None
    model: str | None


async def rebase_with_conflict_resolution(
    base: str,
    *,
    cwd: Path,
    project_dir: Path | None = None,
    max_budget_usd: Decimal | None = None,
    max_attempts: int = 3,
    max_commits: int = 5,
    require_restore_point: bool = False,
    on_unrestored: Callable[[str], None] | None = None,
    on_cost: Callable[[Decimal], None] | None = None,
    **resolver: Unpack[_ResolverOptions],
) -> tuple[RebaseResult, Decimal]:
    """Rebase onto *base*, using the LLM to resolve conflicts if needed.

    When multiple models are configured via ``[conflict_resolution]`` in
    SOVA config, files are resolved using multi-model consensus before falling
    back to the single-model interactive path.

    Stashes any uncommitted changes before rebasing and restores them after,
    so the worktree does not need to be clean before calling this function.
    Staged changes stay staged, unless they no longer apply to the new base.

    Returns a (RebaseResult, cost_usd) tuple. On a failure, or a cancellation, the branch, the index and every file
    git does not ignore are put back as they were. *on_unrestored* is told why when even that fails, and *on_cost* each
    resolver cost as it is spent, since a cancelled caller gets no result. Where the state to go back to cannot be
    recorded (no branch checked out, another git operation unfinished), the rebase runs without it and only aborts and
    unstashes, unless *require_restore_point*.
    """
    consensus = await _prepare_consensus(cwd, project_dir)
    fetch = await run("git", "fetch", "origin", base, cwd=cwd)
    if not fetch.success:
        return RebaseResult(
            success=False, error=f"Fetch failed: {fetch.stderr[:200]}", cause=RebaseFailure.FETCH
        ), Decimal("0")

    attempt = _Attempt(cwd=cwd, on_unrestored=on_unrestored)
    cost = Decimal("0")
    try:
        await uninterrupted(_record_restore_point(attempt, base))
        if attempt.snapshot is None and require_restore_point:
            return RebaseResult(
                success=False, error="The worktree's state could not be recorded", cause=RebaseFailure.RESTORE_POINT
            ), cost
        result = await _set_work_aside(attempt, base)
        if result.success:
            attempt.replaying = True
            resolve = partial(_resolve_conflicts_with_llm, cwd=cwd, project_dir=project_dir, **resolver)
            result, cost = await _replay_commits(
                base,
                consensus,
                resolve,
                cwd=cwd,
                max_budget_usd=max_budget_usd,
                max_attempts=max_attempts,
                max_commits=max_commits,
                on_cost=on_cost,
            )
            attempt.replaying = not result.success
        if result.success:
            result = await _reapply_work(attempt, result)
    except BaseException:
        await uninterrupted(_undo(attempt, RebaseResult(success=False)))
        raise
    if result.success:
        await uninterrupted(_forget(attempt))
        return result, cost
    return await uninterrupted(_undo(attempt, result)), cost
