"""Agent context resolution: worktree lookup, command prompts, GH env, PR-to-issue.

Separated from agent_lifecycle to isolate context/environment resolution logic.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from sova.commands.catalog import get_canonical_dir
from sova.commands.recipes import RecipeUnavailable, build_inline_recipe, follows_safety_critical_recipe, inline_prompt
from sova.commands.staleness import SAFETY_CRITICAL_COMMANDS
from sova.config.loader import load_config, stored_settings_unavailable
from sova.config.models import ProjectConfig
from sova.git.artifact_exclusions import STASH_EXCLUDED_PATHS, unstage_command
from sova.git.pr_checkout import PRCheckout, current_branch, free_worktree_id, verify_checkout
from sova.git.untracked_collisions import (
    clear_conflicting_runtime_files,
    runtime_stash_pathspecs,
    set_aside_conflicting_specs,
)
from sova.git.worktree import WORKTREE_DIR, ensure_worktree_usable, find_worktree_by_branch
from sova.utils.gh import choose_pr_issue, github_title_or_branch_issue
from sova.utils.logging import get_logger
from sova.utils.shell import run as run_shell

log = get_logger(component="dashboard.control.context")


class LaunchCredentialError(RuntimeError):
    """A configured credential required by the run could not be resolved."""


def jira_credential_error(config: ProjectConfig) -> str | None:
    if config.task_source.type == "jira" and not config.task_source.jira_api_token.strip():
        return (
            "SOVA could not read the Jira API token. Save it in Settings or unlock the Keychain for "
            "the account running the SOVA server. You can also set SOVA_TASK_JIRA_API_TOKEN for the server."
        )
    return None


_CLAUDE_DIR = ".claude"

# Repo root of this SOVA checkout (sova/runs/ -> two levels up).
# Only meaningful for an editable install; a wheel install has no `.claude/` there.
_SOVA_ROOT = Path(__file__).resolve().parents[2]

# The only command arguments start_command() accepts. Each becomes a ``key=value`` token in the
# agent's prompt (``_resolve_command_prompt()``), so neither key nor value may be free text. Every
# producer sends only these two: the supervisor, the ``claude-command`` handoff actions
# (``handoff_to_user``, ``handoff_to_reviewer``, the reviewer role) and workflow nodes (empty
# ``params``). A ``role`` key appears only on ``mode="agent"`` actions, which go to start_agent().
COMMAND_ARG_KEYS = frozenset({"issue", "pr"})
# ``operator`` is not an accepted argument either: ``SOVA_OPERATOR_START`` (``sova.core.ownership.OPERATOR_START_ENV``)
# is set by the start paths themselves in the child's environment, and ``tests/test_ownership.py`` pins that no caller
# can send an ``operator`` argument in any spelling.

# An issue key or PR number (``42``, ``#42``, ``PROJ-123``, ``owner/repo#42``): nothing that can
# carry a space or a newline. An ``owner/repo`` prefix must end in ``#``, so each part is delimited
# by a character the part before it cannot contain and the match never backtracks.
_COMMAND_ARG_VALUE_RE = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+#|#)?[A-Za-z0-9][A-Za-z0-9_.-]*")


async def _resolve_branch_name(pr_number: int | None, project_dir: Path) -> str:
    """Look up the head branch name for a PR via the GitHub CLI.

    Returns an empty string on failure or when *pr_number* is ``None``.
    """
    if not pr_number:
        return ""
    try:
        from sova.git.pr import get_pr_branch

        cfg = load_config(project_dir)
        if cfg.github_repo:
            branch = await get_pr_branch(
                pr_number,
                repo=cfg.github_repo,
                github_user=cfg.github_user,
            )
            if not branch:
                log.debug("pr_branch_empty", pr=pr_number)
                return ""
            return branch
    except (RuntimeError, KeyError, subprocess.CalledProcessError, FileNotFoundError):
        log.debug("pr_branch_lookup_failed", pr=pr_number, exc_info=True)
    return ""


async def _resolve_issue_worktree(
    issue: str,
    project_dir: Path,
    *,
    branch_name: str = "",
    pr_number: int | None = None,
    reasons: list[str] | None = None,
) -> Path:
    """Return the worktree path for an issue, creating one if needed; see ``_locate_issue_worktree()``.

    For a PR, the worktree found must also hold the PR's branch with commits ahead of the base
    and a pushed head it is not behind or diverged from (``verify_checkout()``, which fast-forwards a clean
    strictly-behind one), so a base-only or stale checkout never reaches an editing agent, including a command
    run that never passes ``EnsureWorktreeStep`` (issue #1666). Any other answer returns project_dir, which a PR
    start refuses, and appends the cause to *reasons* for that refusal.
    """
    found_reasons: list[str] = []
    path = await _locate_issue_worktree(
        issue, project_dir, branch_name=branch_name, pr_number=pr_number, reasons=found_reasons
    )
    if pr_number is not None and branch_name and path != project_dir:
        check = await verify_checkout(path, branch_name, _configured_base_branch(project_dir))
        if check.state is not PRCheckout.READY:
            log.warning("command.worktree_not_on_pr", pr=pr_number, state=check.state.value, reason=check.reason)
            found_reasons.append(f"{check.reason}; SOVA left it untouched, fix the checkout by hand")
            path = project_dir
    if reasons is not None:
        reasons.extend(found_reasons)
    return path


def _configured_base_branch(project_dir: Path) -> str:
    try:
        return load_config(project_dir).base_branch
    except Exception:  # noqa: BLE001 (an unreadable config falls back to the shipped default base)
        log.debug("command.base_branch_config_failed", exc_info=True)
        return ProjectConfig.model_fields["base_branch"].default


@dataclass(frozen=True)
class _IssueDirProbe:
    """What probing the issue-named worktree directory found.

    ``usable`` is the worktree to run in; ``probed`` a directory checked and found unusable (never rebuilt over);
    ``taken`` that the directory holds another branch, or might, and is left untouched.
    """

    usable: Path | None = None
    probed: Path | None = None
    taken: bool = False


async def _locate_issue_worktree(
    issue: str,
    project_dir: Path,
    *,
    branch_name: str = "",
    pr_number: int | None = None,
    reasons: list[str] | None = None,
) -> Path:
    """Return the worktree path for an issue, creating one if needed.

    Tries issue-based directory first, then branch-based lookup. When a branch
    is known but no worktree exists yet (common for issue-less PRs), creates a
    worktree so the agent never runs in the main project directory. Falls back
    to project_dir only when no branch is known.

    With a known branch the issue-named directory is used only while it holds
    that branch: with two PRs on one issue it may hold the other PR's, and is
    then left untouched for a PR-keyed worktree. A PR whose branch could not be
    read never gets a worktree picked by directory name alone.
    """
    issue_id = issue.lstrip("#").strip()
    probe = _IssueDirProbe()
    if issue_id.isdigit() and not (pr_number is not None and not branch_name):
        probe = await _probe_issue_dir(project_dir, issue_id, branch_name)
        if probe.usable is not None:
            return probe.usable
    if not branch_name:
        return project_dir
    found, branch_on_main = await _find_branch_worktree(project_dir, branch_name, probe.probed)
    if found is not None:
        return found
    return await _create_branch_worktree(
        project_dir, issue_id, branch_name, pr_number, probe, branch_on_main=branch_on_main, reasons=reasons
    )


async def _issue_dir_state(candidate: Path, issue_id: str, branch_name: str) -> tuple[bool, bool]:
    """Return ``(is_dir, taken)`` for the issue-named worktree directory *candidate*."""
    try:
        candidate_is_dir = candidate.is_dir()
    except OSError:
        log.debug("command.worktree_candidate_probe_failed", issue=issue_id, exc_info=True)
        candidate_is_dir = False
    # A directory without its .git marker is no live worktree (ensure_worktree_usable() rebuilds it on the
    # branch); a live one holding another branch, or a detached HEAD, is never reused.
    try:
        live = candidate_is_dir and (candidate / ".git").exists()
    except OSError:
        # Fail closed: a worktree whose marker cannot be read may hold another branch.
        log.debug("command.worktree_marker_probe_failed", issue=issue_id, exc_info=True)
        return candidate_is_dir, bool(branch_name)
    if not (live and branch_name):
        return candidate_is_dir, False
    held = await current_branch(candidate)
    if held == branch_name:
        return candidate_is_dir, False
    log.warning(
        "command.worktree_on_other_branch",
        issue=issue_id,
        path=str(candidate),
        branch=branch_name,
        checked_out=held,
    )
    return candidate_is_dir, True


async def _probe_issue_dir(project_dir: Path, issue_id: str, branch_name: str) -> _IssueDirProbe:
    """Probe ``.claude/worktrees/<issue_id>`` and return it when usable for *branch_name*."""
    candidate = project_dir / _CLAUDE_DIR / "worktrees" / issue_id
    candidate_is_dir, taken = await _issue_dir_state(candidate, issue_id, branch_name)
    if not candidate_is_dir or taken:
        return _IssueDirProbe(taken=taken)
    try:
        usable = await ensure_worktree_usable(project_dir, candidate, branch=branch_name)
    except OSError:
        log.warning("command.worktree_usable_check_failed", issue=issue_id, exc_info=True)
        usable = None
    if usable is not None:
        log.info("command.using_worktree", issue=issue_id, path=str(usable))
        return _IssueDirProbe(usable=usable)
    log.warning("command.worktree_unusable", issue=issue_id, path=str(candidate))
    return _IssueDirProbe(probed=candidate)


async def _find_branch_worktree(
    project_dir: Path, branch_name: str, probed_path: Path | None
) -> tuple[Path | None, bool]:
    """Look up the worktree already holding *branch_name*.

    Returns ``(path, branch_on_main)``: *path* is the directory to run in (project_dir when the branch's worktree
    is unusable), or None when a new worktree should be created; *branch_on_main* says the branch is checked out
    in the main project directory.
    """
    try:
        wt_path = await find_worktree_by_branch(branch_name, cwd=project_dir)
        if wt_path is None:
            return None, False
        # Already probed via the issue-id directory and found unusable (or its probe failed): re-running
        # ensure_worktree_usable() would duplicate the git subprocess, any repopulate attempt and the log event.
        already_probed = probed_path is not None and wt_path.resolve() == probed_path.resolve()
        if not already_probed:
            if wt_path.resolve() == project_dir.resolve():
                return None, True
            usable = await ensure_worktree_usable(project_dir, wt_path, branch=branch_name)
            if usable is not None:
                log.info("command.using_branch_worktree", branch=branch_name, path=str(usable))
                return usable, False
            log.warning("command.branch_worktree_unusable", branch=branch_name, path=str(wt_path))
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError, OSError):
        log.debug("command.branch_worktree_lookup_failed", branch=branch_name, exc_info=True)
        return None, False
    # The branch is still checked out at wt_path, which ensure_worktree_usable() could not repair. Creating a
    # fresh worktree would compute a new identity (issue_id / pr-{N} / sanitized branch name) that generally does
    # not match wt_path.name, so create_worktree() would try to add a second worktree for a branch already
    # checked out elsewhere (git refuses), and degrade to project_dir anyway via a confusing git error.
    log.error("command.worktree_unusable_fallback_to_project_dir", branch=branch_name)
    return project_dir, False


async def _pick_worktree_id(
    project_dir: Path,
    issue_id: str,
    branch_name: str,
    pr_number: int | None,
    issue_dir_taken: bool,
    reasons: list[str] | None,
) -> str | None:
    """Return the worktree ID to create for *branch_name*, or None (with a reason appended) when none is free."""
    if issue_id.isdigit() and not issue_dir_taken:
        return issue_id
    # A fallback directory holding another branch is never picked: create_worktree() would force-remove it,
    # uncommitted work included. An empty ID (the worktrees directory itself) is skipped too, and with no free ID
    # the run falls back to project_dir.
    fallbacks: list[str] = []
    if pr_number is not None:
        fallbacks.append(f"pr-{pr_number}")
    fallbacks.append(branch_name.replace("/", "-").replace(" ", "-")[:50])
    wt_id = await free_worktree_id(project_dir, branch_name, fallbacks)
    if wt_id.strip("-"):
        return wt_id
    occupied = [str(project_dir / WORKTREE_DIR / c) for c in fallbacks if c.strip("-")]
    if issue_dir_taken:
        occupied.insert(0, str(project_dir / WORKTREE_DIR / issue_id))
    log.warning("command.worktree_skipped_no_id", branch=branch_name, pr=pr_number, occupied=occupied)
    if occupied and reasons is not None:
        reasons.append(
            f"every worktree directory for {branch_name} ({', '.join(occupied)}) holds another branch "
            "and was left untouched; free one of them and retry"
        )
    return None


async def _stash_main_changes(default_branch: str, project_dir: Path) -> bool | None:
    """Stash the main checkout's changes before a switch to *default_branch*.

    Returns whether anything was stashed, or None when the runtime-file guard refused (nothing stashed).
    """
    # SOVA's runtime files (the live database the dashboard holds open) stay in place. Staged ones are unstaged
    # first (contents stay on disk), or the stash pop would collide with them.
    unstage = await run_shell(*unstage_command(STASH_EXCLUDED_PATHS), cwd=project_dir, timeout=10)
    if not unstage.success:
        log.warning("command.unstage_failed", stderr=(unstage.stderr or "")[:200])
    # Untracked files the default branch also tracks would abort the checkout (runtime files) or the stash pop
    # (specs): clear them first, as sync_branch does. Raises before anything is stashed. Unstaging can turn a
    # staged runtime file into an untracked one, so check again.
    if not await _runtime_files_clear(default_branch, project_dir):
        return None
    await set_aside_conflicting_specs(default_branch, project_dir)
    stash_result = await run_shell(
        "git",
        "stash",
        "--include-untracked",
        "--",
        *await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, project_dir, timeout=10),
        cwd=project_dir,
        timeout=10,
    )
    return stash_result.success and "No local changes to save" not in stash_result.stdout


async def _free_branch_from_main(project_dir: Path, branch_name: str) -> bool | None:
    """Switch the main checkout to the default branch so git allows a worktree for *branch_name*.

    Stashes uncommitted changes first (mirrors sync_branch in sova/git/branch.py). Returns whether anything was
    stashed (the caller pops it once the worktree exists), or None when the switch was refused or failed, with
    any stash already popped. An exception pops the stash before it propagates.
    """
    default_branch = await _get_default_branch(project_dir)
    # Unconditional: `git status` ignores ignored files, and `sova install` ignores the runtime files, so a
    # clean-looking tree can still hold the live database that the default branch tracks. Git would overwrite an
    # ignored untracked file on checkout without a word.
    if not await _runtime_files_clear(default_branch, project_dir):
        return None
    stashed = False
    try:
        dirty_check = await run_shell("git", "status", "--porcelain", cwd=project_dir, timeout=10)
        if dirty_check.success and dirty_check.stdout.strip():
            stash_outcome = await _stash_main_changes(default_branch, project_dir)
            if stash_outcome is None:
                return None
            stashed = stash_outcome
        switch = await run_shell("git", "checkout", default_branch, cwd=project_dir, timeout=10)
    except (RuntimeError, OSError):
        await _pop_stash(stashed, project_dir)
        raise
    if switch.success:
        log.info("command.freed_branch_for_worktree", branch=branch_name, target=default_branch)
        return stashed
    log.warning("command.branch_switch_failed", branch=branch_name, stderr=switch.stderr[:200])
    await _pop_stash(stashed, project_dir)
    return None


async def _create_branch_worktree(
    project_dir: Path,
    issue_id: str,
    branch_name: str,
    pr_number: int | None,
    probe: _IssueDirProbe,
    *,
    branch_on_main: bool,
    reasons: list[str] | None,
) -> Path:
    """Create a worktree for *branch_name*, so the agent doesn't run in (and pollute) the main project directory."""
    stashed = False
    try:
        from sova.git.worktree import create_worktree

        wt_id = await _pick_worktree_id(project_dir, issue_id, branch_name, pr_number, probe.taken, reasons)
        if wt_id is None:
            return project_dir
        existing = project_dir / WORKTREE_DIR / wt_id
        if probe.probed is not None and existing == probe.probed:
            # Probed above and found unusable: never rebuilt over, since that would discard its work.
            log.error("command.worktree_unusable_fallback_to_project_dir", branch=branch_name, path=str(existing))
            return project_dir
        if existing.exists() and await current_branch(existing) == branch_name:
            # Already on the branch (the lookup by branch missed it): creating over it would force-remove it,
            # uncommitted work included.
            log.info("command.using_free_worktree", branch=branch_name, path=str(existing))
            return existing
        if branch_on_main:
            freed = await _free_branch_from_main(project_dir, branch_name)
            if freed is None:
                return project_dir
            stashed = freed

        start = await _branch_start_point(project_dir, branch_name, pr_number)
        if start is None:
            if reasons is not None:
                reasons.append(f"PR branch {branch_name} exists neither locally nor on origin; SOVA created nothing")
            await _pop_stash(stashed, project_dir)
            return project_dir
        wt_info = await create_worktree(
            issue_id=wt_id,
            branch=branch_name,
            base_branch=start,
            project_dir=project_dir,
        )
        log.info("command.created_worktree", branch=branch_name, wt_id=wt_id, path=str(wt_info.path))
        await _pop_stash(stashed, project_dir)
        return wt_info.path
    except (RuntimeError, OSError):
        log.warning("command.create_worktree_failed", branch=branch_name, exc_info=True)
        await _pop_stash(stashed, project_dir)
    return project_dir


async def _branch_start_point(project_dir: Path, branch_name: str, pr_number: int | None) -> str | None:
    """The ref a new worktree for *branch_name* starts from.

    The local branch, else ``origin/<branch>`` (fetched when not yet known), the same order as
    ``EnsureWorktreeStep``: a PR branch pushed from another machine must never be recreated from the primary
    checkout's HEAD, which leaves a bogus base-commit branch that every later start refuses. A PR whose branch
    exists nowhere returns None; without a PR, HEAD stays the start point of a new branch.
    """
    for ref in (branch_name, f"origin/{branch_name}"):
        if (await run_shell("git", "rev-parse", "--verify", "--quiet", ref, cwd=project_dir, timeout=10)).success:
            return ref
    fetched = await run_shell(
        "git", "fetch", "origin", f"+refs/heads/{branch_name}:refs/remotes/origin/{branch_name}",
        cwd=project_dir, timeout=60,
    )  # fmt: skip
    if fetched.success:
        return f"origin/{branch_name}"
    return None if pr_number is not None else "HEAD"


async def _runtime_files_clear(default_branch: str, project_dir: Path) -> bool:
    """Run the runtime-file collision guard; False (after logging the guard's message) when it refuses.

    The guard raises RuntimeError naming the protected file so the operator can decide; log that under its own
    event rather than letting the broad create-worktree handler bury it. Nothing is stashed yet at either call.
    """
    try:
        await clear_conflicting_runtime_files(default_branch, project_dir)
    except RuntimeError as exc:
        log.error("command.runtime_file_collision", branch=default_branch, error=str(exc))
        return False
    return True


async def _pop_stash(stashed: bool, project_dir: Path) -> None:
    """Pop the stash if we stashed earlier; log a warning on failure."""
    if not stashed:
        return
    pop = await run_shell("git", "stash", "pop", cwd=project_dir, timeout=10)
    if not pop.success:
        log.warning("command.stash_pop_failed", stderr=(pop.stderr or "")[:200])


async def _get_default_branch(project_dir: Path) -> str:
    """Return the default branch name (main/master) for the repo."""
    result = await run_shell(
        "git",
        "symbolic-ref",
        "refs/remotes/origin/HEAD",
        "--short",
        cwd=project_dir,
        timeout=5,
    )
    ref = result.stdout.strip() if result.success else ""
    if ref:
        return ref.removeprefix("origin/")
    for branch in ("main", "master"):
        exists = await run_shell(
            "git",
            "rev-parse",
            "--verify",
            "--quiet",
            f"refs/heads/{branch}",
            cwd=project_dir,
            timeout=5,
        )
        if exists.success:
            return branch
    return "main"


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter (--- ... ---) from command file content."""
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            return content[end + 3 :].lstrip("\n")
    return content


def known_command_names(project_dir: Path) -> frozenset[str]:
    """Collect command names `_resolve_command_prompt` can actually resolve.

    Covers every place it resolves from (project's own `.claude/commands/`,
    SOVA's packaged canonical commands directory, then the SOVA root's
    `.claude/commands/` for a command with no packaged template) and its exact
    match criterion, file existence by filename stem (`target_cmd.is_file()`),
    so a validator built from this set never rejects a command
    `_resolve_command_prompt` would have found, and never accepts one it would
    silently stringify as a bare `/command` with no backing file (the fallback
    at the end of that function). Deliberately does not use
    `sova.commands.catalog.discover()`: that filters to files with a valid
    frontmatter `name:` field, which is a stricter criterion than
    `_resolve_command_prompt`'s and would reject a real, resolvable command
    file that happens to lack one (e.g. `agent-resume.md`, `request-review.md`).
    """
    dirs = (
        project_dir / _CLAUDE_DIR / "commands",
        _SOVA_ROOT / _CLAUDE_DIR / "commands",
        get_canonical_dir(),
    )
    names: set[str] = set()
    for d in dirs:
        if d.is_dir():
            names.update(p.stem for p in d.glob("*.md") if p.is_file())
    return frozenset(names)


def command_args_error(args: dict | None) -> str | None:
    """Why *args* cannot be passed to a command, or None when every entry is allowed.

    A key must be in ``COMMAND_ARG_KEYS``. A value must be None, empty, an int (not a bool),
    or a string matching ``_COMMAND_ARG_VALUE_RE``: a handoff file or workflow node supplies
    these, and anything else would reach the agent's prompt verbatim.
    """
    for key, value in (args or {}).items():
        if key not in COMMAND_ARG_KEYS:
            return f"Unsupported command argument: {str(key)[:40]!r}"
        if value is None or value == "":
            continue
        if isinstance(value, bool) or not isinstance(value, int | str):
            return f"Command argument {key!r} must be a string or an integer"
        if isinstance(value, str) and not _COMMAND_ARG_VALUE_RE.fullmatch(value):
            return f"Command argument {key!r} is not an issue key or number"
    return None


@dataclass(frozen=True)
class CommandPrompt:
    """The prompt a command run receives, and whether it carries SOVA's current recipe instead of ``/<command>``.

    ``attached`` names the recipes appended after it (see
    :func:`sova.commands.recipes.build_inline_recipe`), for the run output.
    """

    text: str
    inlined: bool = False
    attached: tuple[str, ...] = ()


def _recipe_config(command: str, project_dir: Path) -> ProjectConfig:
    """The config a recipe is rendered with: the project's own.

    A safety-critical recipe rendered with defaults could name the wrong base
    branch in a squash or merge, so for one of those, or for a command that
    follows one (``/develop-full`` attaches ``/rearrange-commits``), an
    unloadable config is a :class:`RecipeUnavailable`, and so is one that loaded
    without the project's stored settings (the database was unreadable, so a
    stored ``base_branch`` would read as its default). Any other command still
    beats leaking the template's placeholders with ``ProjectConfig()``'s defaults.
    """
    unreadable = RecipeUnavailable(
        "This project's config could not be read (run `sova config` to see why), and the recipe needs "
        "its base branch and check commands."
    )
    try:
        cfg = load_config(project_dir)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        if command in SAFETY_CRITICAL_COMMANDS or follows_safety_critical_recipe(command):
            raise unreadable from exc
        log.debug("command.canonical_config_load_failed", project_dir=str(project_dir), exc_info=True)
        return ProjectConfig()
    if stored_settings_unavailable(project_dir) and (
        command in SAFETY_CRITICAL_COMMANDS or follows_safety_critical_recipe(command)
    ):
        raise unreadable
    return cfg


def _resolve_command_prompt(
    command: str,
    args: dict | None,
    project_dir: Path,
    *,
    run_dir: Path | None = None,
    use_current_recipe: bool = False,
) -> CommandPrompt:
    """Build the prompt for a Claude Code command.

    With an installed copy in ``project_dir`` and no ``use_current_recipe``, the
    prompt is ``/<command>`` and the project's copy runs. Otherwise it carries
    SOVA's current recipe rendered with this project's config
    (:mod:`sova.commands.recipes`), never SOVA's own rendered
    ``.claude/commands/`` copy, which was rendered with SOVA's config. Only a
    command with no packaged template (``agent-resume``) is inlined from that
    copy, and only when the caller did not ask for the current recipe.
    ``use_current_recipe`` is set when the copy the run would read is stale;
    ``run_dir`` is where the run reads the recipes it follows.

    Raises :class:`sova.commands.recipes.RecipeUnavailable` when the current
    recipe cannot be rendered; the caller refuses the run rather than send the
    slash command to a copy it was told not to trust.
    """
    arg_str = ""
    if args:
        arg_str = " ".join(f"{k}={v}" for k, v in args.items())
    slash = f"/{command} {arg_str}" if arg_str else f"/{command}"

    target_cmd = project_dir / _CLAUDE_DIR / "commands" / f"{command}.md"
    if target_cmd.is_file() and not use_current_recipe:
        return CommandPrompt(slash)

    if (get_canonical_dir() / f"{command}.md").is_file():
        cfg = _recipe_config(command, project_dir)
        recipe = build_inline_recipe(command, project_dir, run_dir or project_dir, cfg)
        log.info("command.resolved_from_canonical", command=command, attached=list(recipe.attached_names))
        return CommandPrompt(inline_prompt(recipe, arg_str), inlined=True, attached=recipe.attached_names)
    if use_current_recipe:
        raise RecipeUnavailable(f"SOVA has no packaged recipe for /{command}.")

    sova_cmd = _SOVA_ROOT / _CLAUDE_DIR / "commands" / f"{command}.md"
    if sova_cmd.is_file():
        content = _strip_frontmatter(sova_cmd.read_text(encoding="utf-8")).replace("$ARGUMENTS", arg_str)
        log.info("command.resolved_from_sova", command=command, source=str(sova_cmd))
        return CommandPrompt(content, inlined=True)

    return CommandPrompt(slash)


async def _resolve_command_context(safe_args: dict, command: str, project_dir: Path) -> tuple[int | None, str]:
    """Extract PR number and issue identifier from command args."""
    raw_pr = safe_args.get("pr")
    try:
        pr_number = int(raw_pr) if raw_pr is not None else None
    except (ValueError, TypeError):
        pr_number = None
        raw_pr = None

    issue = str(safe_args.get("issue", "")).strip()
    if not issue:
        if raw_pr is not None:
            issue = await _resolve_issue_from_pr(raw_pr, project_dir)
    return pr_number, issue


async def _resolve_issue_from_pr(pr_number: int | str, project_dir: Path) -> str:
    """Resolve the issue a PR is for via gh CLI (best-effort).

    The choice is made by :func:`sova.utils.gh.choose_pr_issue`, the same rules the dashboard
    rows use, then by a GitHub-syntax title-or-branch fallback when the selector finds nothing, so
    the run's recorded issue cannot disagree with them. Candidates are tried in
    order and the first that is actually an issue (not another PR, checked against the GitHub
    Issues API) is returned. When GitHub lists closing references only the primary is tried, and a
    listed one is returned without the check. Any failure to fetch or parse the PR resolves to ``""``.

    Every ``gh`` call runs as the project's ``github_user`` (a ``--multi`` hub's own login may not see the repo).
    """
    try:
        pr_str = str(int(pr_number))
        env = await _resolve_project_gh_env(project_dir)
        result = await run_shell(
            "gh",
            "pr",
            "view",
            pr_str,
            "--json",
            "body,title,headRefName,closingIssuesReferences",
            cwd=project_dir,
            timeout=10,
            env=env,
        )
        if result.success and result.stdout:
            payload = json.loads(result.stdout)
            if not isinstance(payload, dict):
                return ""
            refs = [
                r["number"]
                for r in payload.get("closingIssuesReferences") or []
                if isinstance(r, dict) and r.get("number") is not None
            ]
            choice = choose_pr_issue(payload.get("body") or "", payload.get("headRefName") or "", refs)
            candidates = choice.candidates
            if refs and candidates:
                # GitHub lists closing issues only (never PRs), so a listed primary needs no
                # _is_issue() check, and a failed check must not fall back to another listed
                # reference: the run would then disagree with the dashboard's primary.
                if choice.primary in {str(n) for n in refs}:
                    return candidates[0]
                candidates = candidates[:1]
            if not candidates:
                # GitHub-syntax-only last resort (title "(#N)", then branch "issue-N"): a Jira key
                # in the title or branch must never be read as a GitHub issue number.
                fallback = github_title_or_branch_issue(payload.get("title") or "", payload.get("headRefName") or "")
                candidates = (fallback,) if fallback is not None else ()
            for candidate in candidates:
                if await _is_issue(candidate, project_dir, env=env):
                    return candidate
                log.debug("resolve_issue_from_pr.not_issue", pr=pr_number, ref=candidate)
    except (RuntimeError, OSError, ValueError):
        log.debug("resolve_issue_from_pr.failed", pr=pr_number, exc_info=True)
    return ""


async def _is_issue(number: str, project_dir: Path, *, env: dict[str, str] | None) -> bool:
    """Return True if the GitHub number is an issue (not a PR).

    *env* is the project's ``gh`` environment (``_resolve_project_gh_env``), required so no caller can fall
    back to the server's ambient login by omission.
    """
    try:
        result = await run_shell(
            "gh",
            "api",
            f"repos/{{owner}}/{{repo}}/issues/{number}",
            "--jq",
            ".pull_request // empty",
            cwd=project_dir,
            timeout=10,
            env=env,
        )
        return result.success and not result.stdout.strip()
    except (RuntimeError, OSError):
        log.debug("is_issue.failed", number=number, exc_info=True)
        return True


def _resolve_mcp_env(run_id: int, project_dir: Path) -> dict[str, str]:
    """Generate MCP token and URL for the agent subprocess."""
    from sova.runs.mcp_token import generate_mcp_token, get_or_generate_secret

    try:
        cfg = load_config(project_dir)
        if not cfg.mcp.enabled:
            return {}

        secret = get_or_generate_secret(project_dir)
        token = generate_mcp_token(run_id, secret, cfg.mcp.token_expiry_hours)
        url = f"http://127.0.0.1:{cfg.server.port}/mcp"

        return {
            "SOVA_MCP_TOKEN": token,
            "SOVA_MCP_URL": url,
        }
    except Exception:  # noqa: BLE001 (MCP wiring is optional; the agent runs without those env vars)
        log.debug("mcp_env.resolve_failed", exc_info=True)
        return {}


def merge_mcp_env(gh_env: dict[str, str] | None, run_id: int, project_dir: Path) -> dict[str, str] | None:
    """Merge MCP env vars into the subprocess environment.

    ``gh_env`` is ``None`` when ``resolve_gh_env`` could not mint a token (e.g.
    the configured ``github_user`` does not match the active ``gh`` login). In
    that case the subprocess must still inherit the parent process environment,
    most importantly ``PATH``; otherwise the ``sova`` executable is not found
    and the spawn fails with a bare FileNotFoundError. Never return a partial
    env dict that lacks the base environment.
    """
    mcp_env = _resolve_mcp_env(run_id, project_dir)
    if not mcp_env:
        return gh_env

    base = gh_env if gh_env is not None else dict(os.environ)
    base.update(mcp_env)
    return base


def with_check_worker_cap(env: dict[str, str] | None, project_dir: Path) -> dict[str, str]:
    """Return *env* (or a copy of the parent environment when None) with the pytest worker cap applied.

    For a command agent (address-pr, pr, review-full, integrate-pr) that runs the project's own
    ``make check``: without the cap it starts one xdist worker per core on top of every other agent.
    An operator-set PYTEST_XDIST_AUTO_NUM_WORKERS is left alone, and the cap is read from the config
    of *project_dir*, never the server's working directory.
    """
    from sova.utils.env import with_pytest_worker_cap

    return with_pytest_worker_cap(dict(env) if env is not None else dict(os.environ), project_dir=project_dir)


async def _resolve_project_gh_env(
    project_dir: Path, *, required: bool = False, config: ProjectConfig | None = None
) -> dict[str, str] | None:
    """Resolve the configured account's environment, refusing ambient auth for a required account."""
    from sova.utils.gh import resolve_gh_env

    try:
        cfg = config if config is not None else await asyncio.to_thread(load_config, project_dir)
    except Exception:  # noqa: BLE001 (optional command launches retain their inherited environment)
        log.warning("gh_env.config_load_failed", project_dir=str(project_dir), exc_info=True)
        if required:
            raise LaunchCredentialError(
                "SOVA could not load the GitHub account settings. Check the server log."
            ) from None
        return None

    github_user = cfg.github_user
    if not github_user:
        return None
    try:
        async with asyncio.timeout(15 if required else None):
            env = await resolve_gh_env(github_user)
        if env is not None:
            return env
    except Exception:  # noqa: BLE001 (optional auth is best-effort; required auth returns a launch error)
        log.warning("gh_env.resolve_failed", user=github_user, exc_info=True)

    if required:
        raise LaunchCredentialError(
            f"SOVA could not resolve the GitHub token for {github_user!r}. "
            "Run gh auth login for that account as the user running the SOVA server, then retry."
        )
    return None
