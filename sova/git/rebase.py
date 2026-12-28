"""Rebase with LLM-assisted conflict resolution."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.loader import load_config
from sova.git.artifact_exclusions import WORKTREE_STASH_EXCLUDED_PATHS, unstage_command
from sova.git.untracked_collisions import clear_conflicting_runtime_files, runtime_stash_pathspecs
from sova.llm.models import LLMResult
from sova.utils.env import scrub_orchestrator_env
from sova.utils.logging import get_logger
from sova.utils.shell import run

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
    STASH = "stash"  # the worktree's uncommitted changes could not be restored after the rebase
    RESOLVER = "resolver"  # the conflict resolver (an LLM call) failed
    CONFLICTS = "conflicts"  # conflicts remain after every resolution attempt
    COMMIT_CAP = "commit_cap"  # the branch has more commits than one attempt replays
    GIT = "git"  # git itself failed (a non-conflict rebase error, a failed continue or conflict check)


@dataclass
class RebaseResult:
    """Outcome of a rebase-with-conflict-resolution attempt.

    A failure carries ``cause``, and for ``CONFLICTS`` the files still conflicted in ``unresolved_files``.
    """

    success: bool
    conflicts_resolved: int = 0
    error: str = ""
    cause: RebaseFailure | None = None
    unresolved_files: tuple[str, ...] = ()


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


async def rebase_with_conflict_resolution(
    base: str,
    *,
    cwd: Path,
    project_dir: Path | None = None,
    run_config: ProjectConfig | None = None,
    model: str | None = None,
    max_budget_usd: Decimal | None = None,
    max_attempts: int = 3,
    max_commits: int = 5,
) -> tuple[RebaseResult, Decimal]:
    """Rebase onto *base*, using the LLM to resolve conflicts if needed.

    Uses a two-level loop: the outer loop iterates over conflicting commits
    (capped by *max_commits*), while the inner loop retries LLM resolution
    for each commit (capped by *max_attempts*). This prevents a multi-commit
    rebase from exhausting all retry attempts on the first commit.

    When multiple models are configured via ``[conflict_resolution]`` in
    SOVA config, files are resolved using multi-model consensus before falling
    back to the single-model interactive path.

    Stashes any uncommitted changes before rebasing and restores them after,
    so the worktree does not need to be clean before calling this function.

    Returns a (RebaseResult, cost_usd) tuple.  On unrecoverable failure the
    rebase is aborted so the worktree is never left in a broken state.
    """
    cost = Decimal("0")

    cr_models, cr_threshold, cr_templates, cr_timeout = _load_consensus_config(project_dir or cwd)
    use_consensus = len(cr_models) >= 2
    providers: dict[str, LLMProvider] | None = None

    if use_consensus:
        await _configure_diff3(cwd)
        providers = _create_providers(cr_models, timeout=cr_timeout)
        if providers is None:
            use_consensus = False

    fetch = await run("git", "fetch", "origin", base, cwd=cwd)
    if not fetch.success:
        return RebaseResult(success=False, error=f"Fetch failed: {fetch.stderr[:200]}", cause=RebaseFailure.FETCH), cost

    # Only SOVA's runtime state stays out of this stash. `.claude/specs/` is stashed with the rest: a tracked spec
    # with uncommitted edits left in place would make `git rebase` refuse to run. Staged runtime files are
    # unstaged first (contents stay on disk), or the stash pop would collide with them.
    unstage = await run(*unstage_command(WORKTREE_STASH_EXCLUDED_PATHS), cwd=cwd)
    if not unstage.success:
        log.warning("git.rebase.unstage_failed", stderr=(unstage.stderr or "")[:200])
    # An untracked runtime file that origin/<base> tracks (a leaked `.sova/test-baseline.json`) stays in place through
    # the stash and would make `git rebase` abort with a bare git error: clear it, or fail naming the path.
    try:
        await clear_conflicting_runtime_files(f"origin/{base}", cwd)
    except RuntimeError as exc:
        return RebaseResult(success=False, error=str(exc)[:300], cause=RebaseFailure.WORKTREE_FILES), cost
    try:
        stash_pathspec_args = await runtime_stash_pathspecs(WORKTREE_STASH_EXCLUDED_PATHS, cwd)
    except RuntimeError as exc:
        return RebaseResult(success=False, error=str(exc)[:300], cause=RebaseFailure.GIT), cost
    stash_result = await run("git", "stash", "--include-untracked", "--", *stash_pathspec_args, cwd=cwd)
    stashed = stash_result.success and "No local changes to save" not in stash_result.stdout
    if not stash_result.success:
        log.warning("git.rebase.stash_failed", stderr=(stash_result.stderr or "")[:200])

    async def _pop_stash() -> bool:
        """Restore stashed changes. Returns False if the pop failed."""
        if not stashed:
            return True
        pop = await run("git", "stash", "pop", cwd=cwd)
        if not pop.success:
            log.warning("git.rebase.stash_pop_failed", stderr=(pop.stderr or "")[:200])
            return False
        return True

    async def _abort_unverifiable(resolved: int) -> tuple[RebaseResult, Decimal]:
        """Give up when a conflict check could not run, rather than guessing.

        Every site that reads a conflict check routes its None case here, so the
        "a failed check is not a resolved conflict" invariant cannot be dropped
        by normalizing None to an empty list at one of them.
        """
        await run("git", "rebase", "--abort", cwd=cwd)
        await _pop_stash()
        return RebaseResult(
            success=False,
            conflicts_resolved=resolved,
            error="Could not verify conflict resolution: the git conflict check failed",
            cause=RebaseFailure.GIT,
        ), cost

    result = await run("git", "rebase", f"origin/{base}", cwd=cwd)
    if result.success:
        if not await _pop_stash():
            return RebaseResult(
                success=False, error="Stash restore failed after clean rebase", cause=RebaseFailure.STASH
            ), cost
        return RebaseResult(success=True), cost

    initial_error = (result.stderr or result.stdout or "")[:300]
    last_meaningful_error = initial_error
    conflicted = await _get_conflicted_files(cwd=cwd)
    if not conflicted:
        await run("git", "rebase", "--abort", cwd=cwd)
        await _pop_stash()
        return RebaseResult(success=False, error=f"Rebase failed: {initial_error}", cause=RebaseFailure.GIT), cost

    conflicts_resolved = 0
    hit_commit_cap = False
    for commit_idx in range(max_commits):
        if not conflicted:
            env = scrub_orchestrator_env({**os.environ, "GIT_EDITOR": "true"})
            cont = await run("git", "rebase", "--continue", cwd=cwd, env=env)
            if cont.success:
                if not await _pop_stash():
                    return RebaseResult(
                        success=False, error="Stash restore failed after rebase", cause=RebaseFailure.STASH
                    ), cost
                return RebaseResult(success=True, conflicts_resolved=conflicts_resolved), cost
            last_meaningful_error = _update_error_tracking(cont.stderr, last_meaningful_error)
            log.warning(
                "git.rebase.continue_failed",
                commit=commit_idx + 1,
                stdout=(cont.stdout or "")[:200],
                stderr=(cont.stderr or "")[:200],
            )
            break

        consensus_resolved = False
        if use_consensus and providers is not None:
            log.info(
                "git.rebase.trying_consensus",
                files=conflicted,
                commit=commit_idx + 1,
                models=cr_models,
            )
            consensus_resolved, consensus_cost = await _try_consensus_resolution(
                conflicted,
                cwd=cwd,
                models=cr_models,
                providers=providers,
                consensus_threshold=cr_threshold,
                prompt_templates=cr_templates,
                max_budget_usd=max_budget_usd,
            )
            cost += consensus_cost

            if consensus_resolved:
                remaining = await _unresolved_paths(conflicted, cwd=cwd)
                if remaining is None:
                    log.warning("git.rebase.verification_unavailable", commit=commit_idx + 1)
                    return await _abort_unverifiable(conflicts_resolved)
                if not remaining:
                    conflicts_resolved += len(conflicted)
                    env = scrub_orchestrator_env({**os.environ, "GIT_EDITOR": "true"})
                    cont = await run("git", "rebase", "--continue", cwd=cwd, env=env)
                    if cont.success:
                        if not await _pop_stash():
                            return RebaseResult(
                                success=False, error="Stash restore failed after rebase", cause=RebaseFailure.STASH
                            ), cost
                        return RebaseResult(success=True, conflicts_resolved=conflicts_resolved), cost
                    last_meaningful_error = _update_error_tracking(cont.stderr, last_meaningful_error)
                    next_conflicted = await _get_conflicted_files(cwd=cwd)
                    if next_conflicted is None:
                        return await _abort_unverifiable(conflicts_resolved)
                    conflicted = next_conflicted
                    continue
                consensus_resolved = False

        if not consensus_resolved:
            if use_consensus and providers is not None:
                still_conflicted = await _get_conflicted_files(cwd=cwd)
                if still_conflicted:
                    conflicted = still_conflicted
            remaining_list: list[str] = []
            for attempt in range(1, max_attempts + 1):
                log.info("git.rebase.resolving_conflicts", files=conflicted, commit=commit_idx + 1, attempt=attempt)
                before = {rel_path: _read_conflicted(cwd / rel_path) for rel_path in conflicted}
                try:
                    llm_result = await _resolve_conflicts_with_llm(
                        conflicted,
                        cwd=cwd,
                        project_dir=project_dir,
                        run_config=run_config,
                        model=model,
                        max_budget_usd=max_budget_usd,
                    )
                    cost += llm_result.cost_usd
                except RuntimeError as exc:
                    log.warning("git.rebase.llm_failed", commit=commit_idx + 1, attempt=attempt, error=str(exc))
                    await run("git", "rebase", "--abort", cwd=cwd)
                    await _pop_stash()
                    return RebaseResult(
                        success=False,
                        conflicts_resolved=conflicts_resolved,
                        error=str(exc),
                        cause=RebaseFailure.RESOLVER,
                    ), cost

                await _stage_resolved_conflicts(conflicted, cwd=cwd, before=before)
                verified = await _unresolved_paths(conflicted, cwd=cwd)
                if verified is None:
                    # A failed check means a structural fault (missing worktree, unreadable
                    # index), which another resolution pass cannot fix and would pay for.
                    log.warning(
                        "git.rebase.verification_unavailable",
                        commit=commit_idx + 1,
                        attempt=attempt,
                    )
                    return await _abort_unverifiable(conflicts_resolved)
                remaining_list = verified
                if not remaining_list:
                    break
                conflicted = remaining_list

            if remaining_list:
                log.warning("git.rebase.unresolved", remaining=remaining_list, commit=commit_idx + 1)
                await run("git", "rebase", "--abort", cwd=cwd)
                await _pop_stash()
                return RebaseResult(
                    success=False,
                    conflicts_resolved=conflicts_resolved,
                    error=f"Unresolved conflicts after {max_attempts} attempts: {', '.join(remaining_list)}",
                    cause=RebaseFailure.CONFLICTS,
                    unresolved_files=tuple(remaining_list),
                ), cost

        conflicts_resolved += len(conflicted)
        env = scrub_orchestrator_env({**os.environ, "GIT_EDITOR": "true"})
        cont = await run("git", "rebase", "--continue", cwd=cwd, env=env)
        if cont.success:
            if not await _pop_stash():
                return RebaseResult(
                    success=False, error="Stash restore failed after rebase", cause=RebaseFailure.STASH
                ), cost
            return RebaseResult(success=True, conflicts_resolved=conflicts_resolved), cost
        last_meaningful_error = _update_error_tracking(cont.stderr, last_meaningful_error)
        next_conflicted = await _unresolved_paths(conflicted, cwd=cwd)
        log.warning(
            "git.rebase.continue_failed",
            commit=commit_idx + 1,
            stdout=(cont.stdout or "")[:200],
            stderr=(cont.stderr or "")[:200],
            unresolved=next_conflicted,
        )
        if next_conflicted is None:
            return await _abort_unverifiable(conflicts_resolved)
        conflicted = next_conflicted
    else:
        hit_commit_cap = True

    await run("git", "rebase", "--abort", cwd=cwd)
    await _pop_stash()
    if hit_commit_cap:
        error = f"Exceeded max commits cap ({max_commits}, processed {commit_idx + 1} commits) during rebase"
        cause = RebaseFailure.COMMIT_CAP
    else:
        error = f"Rebase could not be completed: {last_meaningful_error[:200]}".rstrip(": ")
        cause = RebaseFailure.GIT
    return RebaseResult(success=False, conflicts_resolved=conflicts_resolved, error=error, cause=cause), cost
