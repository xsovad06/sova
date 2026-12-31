"""CLI commands: sova pr wait-ci, mergeability, revert-gate, revert-audit, dropped-files, change-requests, merge,
post-merge, base, check-text, title-scope, set-body.

The mechanical phases of `/pr` and `/integrate-pr` (issue #1337). Each prints its evidence, then one verdict line
from ``sova.git.pr_phases.VERDICTS`` and exits with that token's code; a failed lookup prints an ``ERROR:`` line
and exits 1, never a pass. The judgment (conflicts, CI diagnosis, PR text) stays in the prompts.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn, Optional, TypeVar

import typer
from rich.console import Console

from sova.config.loader import load_config
from sova.config.models import ProjectConfig
from sova.utils.version import read_code_sha

if TYPE_CHECKING:
    from sova.git.pr_phases import Verdict

app = typer.Typer(name="pr", help="Mechanical PR phases for /pr and /integrate-pr: one verdict line each.")
console = Console(stderr=True)
_T = TypeVar("_T")

# Bounds on the child processes a phase starts, so a blocked hook or git operation still ends in a verdict or ERROR.
_HOOK_TIMEOUT_SECONDS = 120.0
_SCRIPT_TIMEOUT_SECONDS = 300.0

_PR_ARG = typer.Argument(help="PR number.")
_PROJECT_OPT = typer.Option("--project", "-p", help="Project directory (defaults to the primary checkout).")


@dataclass
class _Context:
    root: Path
    config: ProjectConfig
    env: dict[str, str] | None

    @property
    def repo(self) -> str:
        return self.config.github_repo


async def _context(project: Path | None) -> _Context:
    from sova.git.pr_phases import PhaseError
    from sova.git.worktree import get_primary_worktree_root
    from sova.utils.gh import resolve_gh_env

    # A linked worktree has no sova.db, so read the primary checkout's config, as `sova linked-issues` does.
    root = project or await get_primary_worktree_root()
    config = load_config(root)
    try:
        env = await resolve_gh_env(config.github_user)
    except OSError as exc:
        raise PhaseError(f"Unable to start gh: {exc}") from exc
    return _Context(root=root, config=config, env=env)


def _run(coro: Awaitable[_T]) -> _T:
    """Run *coro*; a failed lookup prints one ERROR line and exits 1, so it can never read as a verdict."""
    from sova.git.pr_phases import ERROR_EXIT, PhaseError

    try:
        return asyncio.run(coro)  # type: ignore[arg-type]
    except PhaseError as exc:
        typer.echo(f"ERROR: {exc}")
        raise typer.Exit(code=ERROR_EXIT) from None


def _finish(command: str, verdict: Verdict) -> NoReturn:
    from sova.git.pr_phases import exit_code

    typer.echo(verdict.line)
    raise typer.Exit(code=exit_code(command, verdict.token))


async def _current_pr(cwd: Path, env: dict[str, str] | None) -> int:
    from sova.git.pr_phases import PhaseError
    from sova.utils.shell import run

    result = await run("gh", "pr", "view", "--json", "number", "--jq", ".number", cwd=cwd, env=env)
    if not result.success or not result.stdout.strip().isdigit():
        raise PhaseError(f"Unable to resolve the PR of the current branch: {result.stderr.strip()}")
    return int(result.stdout.strip())


@app.command("wait-ci")
def wait_ci_cmd(
    pr: Annotated[Optional[int], typer.Argument(help="PR number (default: the current branch's PR).")] = None,
    failure_logs: Annotated[
        bool, typer.Option("--failure-logs", help="Print the failing checks' evidence instead of waiting.")
    ] = False,
    push_checks: Annotated[
        bool,
        typer.Option("--push-checks", help="Judge only what the push ran: never add ci.full_suite_label."),
    ] = False,
    project: Annotated[Optional[Path], _PROJECT_OPT] = None,
) -> None:
    """Wait up to 540 s for the head's checks; ends with CI PASSED, CI FAILED, CI CANCELED, CI PENDING,
    NO CI TRIGGERED or NO CHECKS. Re-run it on CI PENDING or NO CHECKS. With ci.full_suite_label set it adds that
    label when the PR lacks it, and only the run that starts decides, unless path filters skip every changed file."""
    _run(_wait_ci(pr, failure_logs, project, push_checks=push_checks))


async def _wait_ci(pr: int | None, failure_logs: bool, project: Path | None, *, push_checks: bool = False) -> None:
    from sova.git.pr_phases import FullSuiteLabel, wait_ci

    ctx = await _context(project)
    # With --project the PR is the selected project's: the caller's own branch number could name another repo's PR.
    number = pr if pr is not None else await _current_pr(ctx.root if project else Path.cwd(), ctx.env)
    if failure_logs:
        await _print_failure_logs(number, ctx)
        return
    ci = ctx.config.ci
    full_suite = FullSuiteLabel(ci.full_suite_label, request=not push_checks, grace=ci.no_checks_grace_period)
    _finish(
        "wait-ci",
        await wait_ci(
            number,
            repo=ctx.repo,
            env=ctx.env,
            github_user=ctx.config.github_user,
            full_suite=full_suite,
            emit=typer.echo,
        ),
    )


async def _print_failure_logs(pr: int, ctx: _Context) -> None:
    """The project's `.claude/scripts/ci-failures.sh` hook when it is executable and prints text, else the logs."""
    from sova.git.pr import get_ci_failure_logs
    from sova.git.pr_phases import failed_checks
    from sova.utils.shell import run

    hook = ctx.root / ".claude" / "scripts" / "ci-failures.sh"
    if hook.is_file() and hook.stat().st_mode & 0o111:
        # Bounded, and a launch error (a missing interpreter) is "no evidence" too: both fall back to the logs.
        try:
            result = await run(str(hook), str(pr), cwd=ctx.root, env=ctx.env, timeout=_HOOK_TIMEOUT_SECONDS)
        except OSError as exc:
            typer.echo(f"{hook} could not run ({exc}); reading the GitHub Actions logs")
        else:
            if result.success and result.stdout.strip():
                typer.echo(result.stdout.rstrip())
                return
            why = "timed out" if result.timed_out else f"exit {result.returncode}"
            typer.echo(f"{hook} gave no evidence ({why}); reading the GitHub Actions logs")
    failed = await failed_checks(pr, repo=ctx.repo, env=ctx.env, github_user=ctx.config.github_user)
    logs = await get_ci_failure_logs(failed, repo=ctx.repo, github_user=ctx.config.github_user) if failed else ""
    if logs.strip():
        typer.echo(logs)
        return
    for check in failed:
        typer.echo(f"{check.name}: {check.details_url} (no log available from this source)")
    typer.echo("NO EVIDENCE: no failure text could be read")
    raise typer.Exit(code=1)


@app.command("mergeability")
def mergeability_cmd(pr: Annotated[int, _PR_ARG], project: Annotated[Optional[Path], _PROJECT_OPT] = None) -> None:
    """MERGED, CLOSED, CONFLICTING, UPDATE_REQUIRED (behind under a strict policy) or MERGEABLE."""
    _run(_mergeability(pr, project))


async def _mergeability(pr: int, project: Path | None) -> None:
    from sova.git.pr_phases import mergeability

    ctx = await _context(project)
    _finish("mergeability", await mergeability(pr, repo=ctx.repo, env=ctx.env))


async def _run_script(command: str, script: str, args: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    """Run a packaged phase script, echo its output, and exit with the code of the last verdict token it printed."""
    from sova.git.pr_phases import ERROR_EXIT, VERDICTS
    from sova.utils.shell import run

    with as_file(files("sova.git") / "scripts" / script) as path:
        # `2>&1` inside the shell folds stderr into stdout in the script's own order, so its verdict stays last.
        result = await run(
            "bash",
            "-c",
            'exec bash "$0" "$@" 2>&1',
            str(path),
            *args,
            cwd=cwd,
            env=env,
            timeout=_SCRIPT_TIMEOUT_SECONDS,
        )
    if result.timed_out:
        typer.echo(f"ERROR: {script} did not finish within {_SCRIPT_TIMEOUT_SECONDS:.0f} s")
        raise typer.Exit(code=ERROR_EXIT)
    if result.stdout:
        typer.echo(result.stdout, nl=False)
    tokens = VERDICTS[command]
    found = [
        token
        for line in result.stdout.splitlines()
        for token in tokens
        if line == token or line.startswith((f"{token} ", f"{token}:"))
    ]
    if not found:
        typer.echo(f"ERROR: {script} printed no verdict (exit {result.returncode})")
        raise typer.Exit(code=ERROR_EXIT)
    raise typer.Exit(code=tokens[found[-1]])


def _gh_scope(ctx: _Context) -> dict[str, str]:
    """The environment a `gh` call inside a phase script needs to act as the account and repository of the Python
    phases (the resolved login's token, and the configured repository), not whatever the ambient shell holds."""
    scope = {**os.environ, **(ctx.env or {})}
    if ctx.repo:
        scope["GH_REPO"] = ctx.repo
    return scope


async def _gated_script(command: str, script: str, pr: int, project: Path | None) -> None:
    from sova.core.steps.commit_convention import rank_scopes

    ctx = await _context(project)
    # The configured scopes, narrowest first, are the ones the gate may suggest for a title (GATE_TITLE_SCOPE).
    scope = {**_gh_scope(ctx), "SOVA_TITLE_SCOPES": " ".join(rank_scopes(ctx.config.commit.scopes))}
    if command == "revert-gate":
        # SOVA_MERGE_METHOD and SOVA_MERGE_METHOD_ERROR are read by revert-gate.sh only; no other script uses them.
        method, refusal = await _gate_merge_method(ctx, pr)
        # An unresolved method is the script's to report, after its guard check, so a base without the guard still
        # ends GATE_SKIPPED rather than on a method it never needs.
        # Both keys are always set, so a value inherited from the parent environment never reaches the script.
        scope["SOVA_MERGE_METHOD"] = method
        scope["SOVA_MERGE_METHOD_ERROR"] = refusal
    await _run_script(command, script, [str(pr)], ctx.root, scope)


async def _gate_merge_method(ctx: _Context, pr: int) -> tuple[str, str]:
    """The method Phase 5 will merge with, decided in the order `sova pr merge` decides it, so the gate judges what
    lands.

    A PR the merge would enqueue is ``queue`` whatever the configured method (the queue's own method decides), so it
    is judged as one merged result; otherwise ``auto`` is resolved to the repository's one allowed method. Returns
    ``(method, "")``, or ``("", refusal)`` where the merge would refuse or could not be judged (the base branch or
    queue cannot be read, ``auto`` on a repository allowing several methods, or allowed methods that cannot be read):
    the gate then ends GATE_ERROR once it knows the guard applies, rather than pick a replay of its own.
    """
    from sova.git.merge import resolve_merge_method, should_use_merge_queue
    from sova.git.pr_phases import PhaseError, pr_view

    cfg = ctx.config.integration
    try:
        base = str((await pr_view(pr, "baseRefName", repo=ctx.repo, env=ctx.env)).get("baseRefName", ""))
        use_queue = await should_use_merge_queue(
            cfg, repo=ctx.repo, base_branch=base, github_user=ctx.config.github_user
        )
    except (PhaseError, OSError, ValueError) as exc:
        # One line: the script prints the refusal after `GATE_ERROR: `, and gh stderr can span several lines, which
        # would leave the last line of the output something other than the verdict.
        return "", f"cannot tell whether the merge enqueues PR #{pr}: {' '.join(str(exc).split())}"
    if use_queue:
        return "queue", ""
    choice = await resolve_merge_method(cfg, repo=ctx.repo, env=ctx.env)
    if choice.method:
        return choice.method, ""
    return "", choice.refusal(ctx.repo)


@app.command("revert-gate")
def revert_gate_cmd(pr: Annotated[int, _PR_ARG], project: Annotated[Optional[Path], _PROJECT_OPT] = None) -> None:
    """Phase 2b: judge what the merge would land with the base branch's silent-revert guard."""
    _run(_gated_script("revert-gate", "revert-gate.sh", pr, project))


@app.command("revert-audit")
def revert_audit_cmd(pr: Annotated[int, _PR_ARG], project: Annotated[Optional[Path], _PROJECT_OPT] = None) -> None:
    """Phase 6: judge what the merge landed with the base branch's silent-revert guard."""
    _run(_gated_script("revert-audit", "revert-audit.sh", pr, project))


@app.command("dropped-files")
def dropped_files_cmd(
    pr: Annotated[int, _PR_ARG], base: Annotated[str, typer.Argument(help="The PR's base branch.")]
) -> None:
    """Update step 4b, run in the PR worktree: did the rebase drop content the backup ref holds?"""
    _run(_run_script("dropped-files", "dropped-file-check.sh", [str(pr), base], Path.cwd()))


@app.command("change-requests")
def change_requests_cmd(
    pr: Annotated[int, _PR_ARG],
    head: Annotated[str, typer.Option("--head", help="The head SHA `wait-ci` gated.")],
    project: Annotated[Optional[Path], _PROJECT_OPT] = None,
) -> None:
    """Phase 4 after CI passed: dismiss stale bot change requests, or report the ones that still block.

    It dismisses only while CI on --head passed or never ran. Ends with NO_CHANGE_REQUESTS, STALE_DISMISSED,
    CHANGES_REQUESTED, CI_NOT_PASSED, DISMISS_FAILED or HEAD_CHANGED.
    """
    sha = head.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise typer.BadParameter("must be the full 40-character commit SHA wait-ci gated", param_hint="--head")
    _run(_change_requests(pr, sha, project))


async def _change_requests(pr: int, head: str, project: Path | None) -> None:
    from sova.git.pr_phases import change_requests

    ctx = await _context(project)
    verdict = await change_requests(
        pr,
        head=head,
        repo=ctx.repo,
        env=ctx.env,
        github_user=ctx.config.github_user,
        full_suite_label=ctx.config.ci.full_suite_label,
    )
    _finish("change-requests", verdict)


@app.command("merge")
def merge_cmd(
    pr: Annotated[int, _PR_ARG],
    match_head: Annotated[str, typer.Option("--match-head", help="The head SHA the revert gate passed.")],
    issue: Annotated[str, typer.Option("--issue", help="Linked issue, recorded in a merge-queue marker.")] = "",
    allow_red_main: Annotated[
        bool,
        typer.Option(
            "--allow-red-main",
            help="Merge although the `main is red` alert issue is open: for the PR that fixes main, on a person's say.",
        ),
    ] = False,
    project: Annotated[Optional[Path], _PROJECT_OPT] = None,
) -> None:
    """Merge with integration.merge_method at exactly --match-head, or enqueue.

    Ends with MERGED, ENQUEUED, HEAD_CHANGED, POLICY_BLOCKED, MAIN_RED or MERGE_FAILED <reason>.
    """
    _run(_merge(pr, match_head, issue, project, allow_red_main=allow_red_main))


async def _merge(pr: int, match_head: str, issue: str, project: Path | None, *, allow_red_main: bool = False) -> None:
    from sova.cli.commands.pr import MERGE_SUBJECT_INVALID_TITLE, _merge_subject
    from sova.git.merge import should_use_merge_queue
    from sova.git.pr_phases import PhaseError, Verdict, direct_merge_config, merge, pr_view

    ctx = await _context(project)
    cfg = ctx.config.integration
    base = str((await pr_view(pr, "baseRefName", repo=ctx.repo, env=ctx.env)).get("baseRefName", ""))
    use_queue = await should_use_merge_queue(cfg, repo=ctx.repo, base_branch=base, github_user=ctx.config.github_user)
    unresolved = False
    if not use_queue:
        # Resolve auto before the title check, so unreadable allowed methods end as a lookup error and several as
        # MERGE_FAILED naming them, never as a title verdict; the subject check and the merge share the answer.
        # An unresolved method skips the title check and goes on to `merge()`, which holds a PR into a red main
        # (MAIN_RED, #1704) before it resolves the method again and reports the same refusal.
        try:
            resolved = await direct_merge_config(pr, cfg, repo=ctx.repo, env=ctx.env)
        except PhaseError:
            unresolved = True
        else:
            if isinstance(resolved, Verdict):
                unresolved = True
            else:
                cfg = resolved
    try:
        subject = (
            ""
            if unresolved
            else await _merge_subject(
                pr=pr, project_dir=ctx.root, validate_only=use_queue, method="" if use_queue else cfg.merge_method
            )
        )
    except typer.Exit as exc:
        if exc.exit_code == MERGE_SUBJECT_INVALID_TITLE:
            _finish("merge", Verdict("MERGE_FAILED", "title invalid (see above): edit the PR title, then re-run"))
        _finish("merge", Verdict("MERGE_FAILED", "the title could not be checked (see above)"))
    verdict = await merge(
        pr,
        match_head=match_head,
        subject=subject,
        cfg=cfg,
        use_queue=use_queue,
        repo=ctx.repo,
        env=ctx.env,
        queue_marker_dir=ctx.root / ".claude" / "agent-control",
        issue_number=issue,
        allow_red_main=allow_red_main,
        title_checked=not unresolved,
    )
    _finish("merge", verdict)


@app.command("post-merge")
def post_merge_cmd(pr: Annotated[int, _PR_ARG], project: Annotated[Optional[Path], _PROJECT_OPT] = None) -> None:
    """Clean up after a merge: one OK, KEPT, SKIPPED or FAILED line per action; any FAILED exits 90."""
    from sova.git.pr_phases import POST_MERGE_FAILED_EXIT

    if not _run(_post_merge(pr, project)):
        raise typer.Exit(code=POST_MERGE_FAILED_EXIT)


async def _git(root: Path, *args: str) -> tuple[bool, str]:
    from sova.utils.shell import run

    result = await run("git", *args, cwd=root)
    return result.success, (result.stdout if result.success else result.stderr).strip()


async def _post_merge(pr: int, project: Path | None) -> bool:
    from sova.git.pr_phases import PhaseError, pr_view

    # Read before the lookups: another process can move the checkout while they wait for GitHub.
    loaded_code = read_code_sha()
    ctx = await _context(project)
    fields = "state,baseRefName,headRefName,headRefOid,isCrossRepository,mergeCommit"
    data = await pr_view(pr, fields, repo=ctx.repo, env=ctx.env)
    if data.get("state") != "MERGED":
        raise PhaseError(f"PR #{pr} is not merged ({data.get('state')}): nothing cleaned up")
    return await _PostMerge(pr, ctx, data).run(loaded_code)


class _PostMerge:
    """The post-merge cleanup actions; one failed action never stops the others."""

    def __init__(self, pr: int, ctx: _Context, data: dict) -> None:
        self.pr = pr
        self.ctx = ctx
        self.root = ctx.root
        self.base = str(data["baseRefName"])
        self.branch = str(data["headRefName"])
        self.head_oid = str(data.get("headRefOid", ""))
        self.cross_repository = bool(data.get("isCrossRepository"))
        self.merge_sha = str((data.get("mergeCommit") or {}).get("oid", ""))

    async def run(self, loaded_code: str | None) -> bool:
        """Run every action; *loaded_code* is the HEAD of SOVA's own checkout that this process was loaded from."""
        synced = await self._lines("sync", self.sync)
        if read_code_sha() != loaded_code:
            return await self._run_in_new_process(synced)
        ok = self._report(synced)
        for name, step in (
            ("worktrees", self.worktrees),
            ("local branch", self.local_branch),
            ("remote branch", self.remote_branch),
            ("linked issues", self.issues),
            ("stashes", self.stashes),
            ("cleanup", self.cleanup),
        ):
            ok = self._report(await self._lines(name, step)) and ok
        return ok

    async def _lines(self, name: str, step: Callable[[], Awaitable[list[str]]]) -> list[str]:
        try:
            return await step()
        except Exception as exc:  # noqa: BLE001 (one failed action must not stop the others)
            return [f"FAILED {name}: {exc}"]

    def _report(self, lines: list[str]) -> bool:
        for line in lines:
            typer.echo(line)
        return not any(line.startswith("FAILED") for line in lines)

    async def _run_in_new_process(self, synced: list[str]) -> bool:
        """The sync replaced SOVA's own files: one imported from here on would not match the modules already loaded."""
        from sova.git.pr_phases import POST_MERGE_FAILED_EXIT
        from sova.utils.shell import run

        command = (sys.executable, "-P", "-m", "sova", "pr", "post-merge", str(self.pr), "--project", str(self.root))
        # The child inherits stdout and prints every line, its own sync included; HEAD stays put there.
        try:
            code = (await run(*command, capture=False, timeout=None)).returncode
        except OSError as exc:
            ended = str(exc)
        else:
            if code in (0, POST_MERGE_FAILED_EXIT):
                return code == 0
            ended = f"exit {code}"
        retry = f"fix the cause, then run `sova pr post-merge {self.pr}` again"
        died = f"the new process for the merged code died ({ended}), an action with no line above did not run or finish"
        return self._report([*synced, f"FAILED other actions: {died}; {retry}"])

    async def sync(self) -> list[str]:
        for args in (("checkout", self.base), ("pull", "--ff-only", "origin", self.base)):
            done, out = await _git(self.root, *args)
            if not done:
                return [f"FAILED sync {self.base}: git {' '.join(args)}: {out}"]
        return [f"OK sync: the primary checkout is on an up-to-date {self.base}"]

    async def worktrees(self) -> list[str]:
        from sova.git.worktree import check_worktree_active_agent

        if self.cross_repository:
            # A fork's branch name says nothing about a local checkout: this project may have its own branch of it.
            return [f"SKIPPED worktrees: fork PR, {self.branch} is not verified to be this PR's checkout"]
        lines = []
        for path in await _branch_worktrees(self.root, self.branch):
            try:
                pid = await check_worktree_active_agent(path, project_dir=self.root)
            except RuntimeError as exc:
                lines.append(f"KEPT worktree {path}: {exc}")
                continue
            if pid is not None:
                lines.append(f"KEPT worktree {path}: an agent (pid {pid}) is running in it")
                continue
            done, out = await _git(self.root, "worktree", "remove", str(path))
            lines.append(f"OK worktree removed: {path}" if done else f"KEPT worktree {path}: {out}")
        await _git(self.root, "worktree", "prune")
        return lines or [f"OK worktrees: none on {self.branch}"]

    async def _tip_landed(self, tip: str) -> bool:
        """Whether *tip* (one resolved commit) is part of what the PR merged (never `branch -d`'s upstream test)."""
        if (await _git(self.root, "merge-base", "--is-ancestor", tip, f"origin/{self.base}"))[0]:
            return True
        # After a rebase or squash merge the tip is no ancestor, though the content landed: accept an empty diff.
        for ref in (f"origin/{self.base}", self.merge_sha):
            if ref and (await _git(self.root, "diff", "--quiet", ref, tip))[0]:
                return True
        return False

    async def local_branch(self) -> list[str]:
        branch = self.branch
        if self.cross_repository:
            return [f"SKIPPED local branch: fork PR, {branch} is not verified to be this PR's branch"]
        ref = f"refs/heads/{branch}"
        if not (await _git(self.root, "show-ref", "--verify", "--quiet", ref))[0]:
            return [f"OK local branch: {branch} is already gone"]
        # Resolve the tip once: the check and the delete both name this commit, so a branch moved in between is kept.
        resolved, tip = await _git(self.root, "rev-parse", "--verify", f"{ref}^{{commit}}")
        if not resolved:
            return [f"FAILED local branch {branch}: {tip}"]
        if not await self._tip_landed(tip):
            return [f"KEPT local branch {branch}: its tip is not in origin/{self.base} or the merge commit"]
        # `update-ref -d` does not refuse a checked-out branch the way `branch -D` does, so look first.
        if await _branch_worktrees(self.root, branch, include_root=True):
            return [f"KEPT local branch {branch}: it is checked out in a worktree"]
        done, out = await _git(self.root, "update-ref", "-d", ref, tip)
        if not done:
            return [f"FAILED local branch {branch}: {out}"]
        await _git(self.root, "config", "--remove-section", f"branch.{branch}")  # `branch -D` drops it too
        return [f"OK local branch deleted: {branch}"]

    async def remote_branch(self) -> list[str]:
        from sova.utils.shell import run

        branch = self.branch
        if self.cross_repository:
            return [f"SKIPPED remote branch: fork PR, {branch} names no branch of origin"]
        if not self.ctx.config.integration.delete_branch:
            return ["SKIPPED remote branch: integration.delete_branch is false"]
        listed = await run("git", "ls-remote", "--exit-code", "--heads", "origin", branch, cwd=self.root)
        if listed.returncode == 2:
            return [f"OK remote branch: {branch} is already gone"]
        if not listed.success:
            return [f"FAILED remote branch {branch}: {listed.stderr.strip()}"]
        remote_oid = listed.stdout.split()[0] if listed.stdout.split() else ""
        if not self.head_oid or remote_oid != self.head_oid:
            return [f"KEPT remote branch {branch}: it is at {remote_oid or 'an unknown commit'}, not the merged head"]
        # The lease names the exact commit, so a push between the comparison and the deletion keeps the branch.
        lease = f"--force-with-lease=refs/heads/{branch}:{self.head_oid}"
        done, out = await _git(self.root, "push", "origin", lease, "--delete", branch)
        return [f"OK remote branch deleted: {branch}" if done else f"FAILED remote branch {branch}: {out}"]

    async def issues(self) -> list[str]:
        from sova.cli.commands.pr import apply_merged_pr_issues

        if self.ctx.config.task_source.type != "github":
            return ["SKIPPED linked issues: not a GitHub project, move the ticket through its own workflow"]
        lines, applied = await apply_merged_pr_issues(self.pr, self.ctx.config, self.root)
        prefix = "OK" if applied else "FAILED"
        return [f"{prefix} linked issues: {line}" for line in lines]

    async def stashes(self) -> list[str]:
        done, out = await _git(self.root, "stash", "list")
        if not done:
            return [f"FAILED stashes: {out}"]
        named = [line for line in out.splitlines() if self.branch in line]
        return [f"KEPT stash (drop only after a person confirms): {line}" for line in named] or ["OK stashes: none"]

    async def cleanup(self) -> list[str]:
        from sova.git.worktree import cleanup_by_issue_state

        gc = await cleanup_by_issue_state(project_dir=self.root, dry_run=False, include_branches=True)
        summary = f"removed {gc.worktrees_removed} worktree(s) and {gc.branches_removed} branch(es) of closed issues"
        return [f"OK cleanup --all: {summary}"] + [f"FAILED cleanup --all: {err}" for err in gc.errors]


async def _branch_worktrees(root: Path, branch: str, *, include_root: bool = False) -> list[Path]:
    """The linked worktrees that have *branch* checked out (the checkout at *root* too with *include_root*)."""
    done, out = await _git(root, "worktree", "list", "--porcelain")
    if not done:
        raise RuntimeError(f"git worktree list failed: {out}")
    paths, current = [], None
    for line in out.splitlines():
        if line.startswith("worktree "):
            current = Path(line.removeprefix("worktree "))
        elif (
            line == f"branch refs/heads/{branch}"
            and current is not None
            and (include_root or current.resolve() != root.resolve())
        ):
            paths.append(current)
    return paths


@app.command("base")
def base_cmd() -> None:
    """Print the current branch's PR base, or the repository default only when the branch has no PR."""
    typer.echo(_run(_base()))


async def _base() -> str:
    from sova.git.pr_phases import resolve_base

    ctx = await _context(None)
    return await resolve_base(Path.cwd(), env=ctx.env)


@app.command("check-text")
def check_text_cmd(
    body_file: Annotated[Path, typer.Option("--body-file", exists=True, dir_okay=False, help="The PR body file.")],
    issue: Annotated[str, typer.Option("--issue", help="The one issue the body may close (empty: none).")] = "",
) -> None:
    """/pr step 9 over the branch's commits and the body: AI attribution, author identity, double dash, and
    closing links to any issue but --issue. Prints one line per hit and exits 1 on any."""
    hits = _run(_check_text(body_file, issue))
    for hit in hits:
        typer.echo(f"HIT {hit}")
    if hits:
        raise typer.Exit(code=1)
    typer.echo("TEXT_OK")


async def _check_text(body_file: Path, issue: str) -> list[str]:
    from sova.git.pr_phases import check_text, resolve_base

    ctx = await _context(None)
    cwd = Path.cwd()
    base = await resolve_base(cwd, env=ctx.env)
    return await check_text(cwd, base, body_file.read_text(encoding="utf-8"), issue=issue)


@app.command("set-body")
def set_body_cmd(
    pr: Annotated[int, _PR_ARG],
    file: Annotated[Path, typer.Option("--file", dir_okay=False, help="The file holding the complete new body.")],
    project: Annotated[Optional[Path], _PROJECT_OPT] = None,
) -> None:
    """The one way a command changes a PR body: refuses an empty file or a body that drops a closing link, writes,
    reads the body back. Ends with BODY_SET, BODY_FILE_INVALID, CLOSING_LINK_DROPPED, WRITE_FAILED, READBACK_FAILED
    or READBACK_MISMATCH."""
    _run(_set_body(pr, file, project))


async def _set_body(pr: int, file: Path, project: Path | None) -> None:
    from sova.git.pr_phases import set_body

    ctx = await _context(project)
    _finish("set-body", await set_body(pr, file, repo=ctx.repo, env=ctx.env, github_user=ctx.config.github_user))


@app.command("title-scope")
def title_scope_cmd(title: Annotated[str, typer.Argument(help="The PR title /pr chose.")]) -> None:
    """/pr step 7: print the title with the narrowest configured scope that covers every file the branch deletes
    50 or more lines from, or unchanged when its scope already does (issue #1650) or the checkout's guard does not have
    SOVA's scope map (issue #1723)."""
    typer.echo(_run(_title_scope(title)))


async def _title_scope(title: str) -> str:
    from sova.core.steps.commit_convention import (
        apply_covering_scope,
        deletions_from_numstat,
        numstat_command,
        runs_scope_guard,
    )
    from sova.git.pr_phases import PhaseError, resolve_base
    from sova.utils.shell import run

    ctx = await _context(None)
    cwd = Path.cwd()
    # The guard lives in the checkout being diffed: `ctx.root` (config) can be a subdirectory when git reports a
    # relative common dir, so ask git for the checkout's own top level.
    top = await run("git", "rev-parse", "--show-toplevel", cwd=cwd)
    checkout = Path(top.stdout.strip()) if top.success and top.stdout.strip() else cwd
    if not runs_scope_guard(checkout):
        return title
    base = await resolve_base(cwd, env=ctx.env)
    result = await run(*numstat_command(f"origin/{base}"), cwd=cwd)
    if not result.success:
        raise PhaseError(f"Unable to diff the branch against origin/{base}: {result.stderr.strip()}")
    commit = ctx.config.commit
    return apply_covering_scope(title, deletions_from_numstat(result.stdout), types=commit.types, scopes=commit.scopes)
