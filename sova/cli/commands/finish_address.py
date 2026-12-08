"""``sova finish-address``: the only writer of an /address-pr round's replies, resolutions, summary and dismissals.

The agent lists the PR's findings (``--list``), verifies each at the current head and writes a dispositions file.
``--list`` also records each finding's claim and follow-up fingerprints in this checkout's git dir, and phase 1
applies a disposition only while its claim and thread still match that listing (``check_listed_claims()``, the
same rule the pipeline's ``verify_decisions()`` applies): a claim edited, or a thread followed up, between the
listing and the dispositions call stays open for re-assessment, as does a ``fixed`` or ``already_fixed``
disposition whose evidence names no file, test or commit.
The listing is the shared collector's (``review_threads.read_review_snapshot``, what the address-review pipeline
reads too): every page of the threads, reviews and conversation comments, plus the reviewer handoff's entries
GitHub does not show. A source that cannot be read in full fails the call, never a shorter list.
Phase 1 (the default) applies it once the remote head is verified, whatever the CI state: replies to and
resolves the verified threads and posts the ``sova-addressed`` summary (a rerun on the same head rewrites that
summary; ``--amend-round``, after a CI fix pushed a new head, moves this round's summary to it rather than
counting another round). Phase 2 (``--wait-ci``) is a separate call that waits on the head's checks.
Dismissing a bot's formal review needs ``--allow-dismiss <review id>``, passing CI on the verified head and every
finding of that review verified: an open one by its disposition, a resolved thread by a SOVA reply on it (phase 1
posts one on a resolved thread it verifies) or its reviewer's own resolution.

``--allow-dismiss`` only narrows the pipeline's own policy, never widens it: whoever passes it (the /address-pr
agent chooses the ids), the command itself refuses a human review, a red or pending head, a moved head, and any
review with a declined, unverified or person-closed finding, the same gate ``ResolveExternalReviewsStep`` applies.

Exit codes: 0 done, 1 a write failed, the head is stale or unpushed, CI failed, or an internal error, 2 a usage
error (a malformed file). Stdout carries one JSON object, even for an internal error; diagnostics go to stderr.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape

from sova.config.loader import load_config
from sova.git.head_ci import CI_WAIT_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from sova.adapters.review_threads import Disposition, ReviewSnapshot
    from sova.config.models import ProjectConfig
    from sova.git.head_ci import HeadCiState

console = Console(stderr=True)


class _UsageError(Exception):
    """A problem with the call itself (exit code 2)."""


# Option types with long help text, kept out of the signature so it stays readable.
_DispositionsOption = Annotated[
    Optional[Path],
    typer.Option("--dispositions", help="JSON file with one verified disposition per finding (phase 1)."),
]
_AllowDismissOption = Annotated[
    Optional[list[int]],
    typer.Option(
        "--allow-dismiss",
        help="Authorize dismissing this bot review id (repeatable). Needs passing CI and verified findings.",
    ),
]
_AmendRoundOption = Annotated[
    bool,
    typer.Option(
        "--amend-round",
        help="Phase 1 after a CI fix pushed a new head: update this round's summary instead of starting a round.",
    ),
]
_TimeoutOption = Annotated[
    int,
    typer.Option(
        "--timeout",
        min=1,
        max=CI_WAIT_TIMEOUT_SECONDS,
        help="Seconds --wait-ci waits in this call (default and maximum 1800), to wait in slices.",
    ),
]


def finish_address(
    pr: Annotated[int, typer.Argument(help="PR number.")],
    dispositions: _DispositionsOption = None,
    allow_dismiss: _AllowDismissOption = None,
    wait_ci: Annotated[
        bool, typer.Option("--wait-ci", help="Phase 2: wait up to 30 minutes for the head's checks.")
    ] = False,
    timeout: _TimeoutOption = CI_WAIT_TIMEOUT_SECONDS,
    amend_round: _AmendRoundOption = False,
    list_findings: Annotated[
        bool, typer.Option("--list", help="Print the PR's open findings and current head as JSON.")
    ] = False,
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Apply an /address-pr round's dispositions: replies, resolutions, the summary and authorized dismissals.

    Dispositions file: {"pr": N, "dispositions": [{"ref": "<finding ref from --list>", "status":
    "fixed|already_fixed|declined|needs_input", "checked_head": "<sha>", "evidence": "<file, test, commit or
    reason>", "reply": "<optional short note>"}]}. A disposition checked at another head than the PR's current
    one rejects the whole batch before any write.
    """
    try:
        code = asyncio.run(
            _finish_address(
                pr=pr,
                dispositions_path=dispositions,
                allow_dismiss=tuple(allow_dismiss or ()),
                wait_ci=wait_ci,
                wait_seconds=timeout,
                list_findings=list_findings,
                project_dir=project,
                amend_round=amend_round,
            )
        )
    except _UsageError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc
    except Exception as exc:  # noqa: BLE001 (gh or network errors or bad API data; stdout must still carry one JSON object)
        console.print(escape(traceback.format_exc()), highlight=False)
        code = _fail(None, "internal", f"finish-address stopped on an internal error: {exc}", detail=str(exc))
    raise typer.Exit(code=code)


def _emit(data: dict) -> None:
    typer.echo(json.dumps(data, indent=2))


def _load(path: Path | None, pr: int) -> list[Disposition] | None:
    from sova.adapters.review_threads import DispositionsError, load_dispositions

    if path is None:
        return None
    try:
        return load_dispositions(path, pr_number=pr)
    except DispositionsError as exc:
        raise _UsageError(str(exc)) from exc


def _check_options(
    *,
    list_findings: bool,
    wait_ci: bool,
    dispositions_path: Path | None,
    allow_dismiss: tuple[int, ...],
    amend_round: bool = False,
) -> None:
    """Reject an option combination that has no meaning (a usage error)."""
    if amend_round and (list_findings or wait_ci or dispositions_path is None):
        raise _UsageError("--amend-round is a phase 1 option: it needs --dispositions and no --list or --wait-ci")
    if list_findings and (wait_ci or dispositions_path or allow_dismiss):
        raise _UsageError("--list takes no other option")
    if not list_findings and not wait_ci and dispositions_path is None:
        raise _UsageError("phase 1 needs --dispositions <file> (or pass --list or --wait-ci)")
    if allow_dismiss and dispositions_path is None:
        raise _UsageError("--allow-dismiss needs --dispositions: dismissal requires every finding verified")


def _fail(head: str | None, error: str, message: str, **extra: object) -> int:
    """Report a failure on stderr and as the JSON result on stdout; return exit code 1."""
    console.print(f"[red]{escape(message)}[/red]")
    _emit({"ok": False, "head": head, "error": error, **extra})
    return 1


async def _read_head(config: ProjectConfig, pr: int) -> str | None:
    from sova.git.pr import get_pr_head_sha

    return await get_pr_head_sha(pr, repo=config.github_repo, github_user=config.github_user)


async def _head_moved(config: ProjectConfig, pr: int, head: str) -> str | None:
    """The PR's current head when it is no longer ``head`` (or cannot be read: ``""``); None while unchanged.

    GitHub offers no head precondition on a thread resolution or a review dismissal, so this re-read, made
    right before a write, is what keeps a write from resting on evidence for a commit the PR has left.
    """
    current = await _read_head(config, pr)
    if current and current.lower() == head.lower():
        return None
    return current or ""


async def _finish_address(
    *,
    pr: int,
    dispositions_path: Path | None,
    allow_dismiss: tuple[int, ...],
    wait_ci: bool,
    list_findings: bool,
    project_dir: Path | None,
    wait_seconds: int = CI_WAIT_TIMEOUT_SECONDS,
    amend_round: bool = False,
) -> int:
    from sova.git.worktree import get_primary_worktree_root

    _check_options(
        list_findings=list_findings,
        wait_ci=wait_ci,
        dispositions_path=dispositions_path,
        allow_dismiss=allow_dismiss,
        amend_round=amend_round,
    )
    dispositions = _load(dispositions_path, pr)

    # A linked worktree has no sova.db of its own: read the configuration (and the handoff) from the primary checkout,
    # also when --project names a linked worktree.
    root = await get_primary_worktree_root(project_dir)
    config = load_config(root)
    if not config.github_repo:
        raise _UsageError("no github_repo configured")
    head = await _read_head(config, pr)
    if not head:
        return _fail(None, "head_unreadable", f"Could not read the head commit of PR #{pr}; nothing was written.")

    if list_findings:
        return await _list(config, pr, head, root)
    if dispositions is not None:
        from sova.adapters.review_threads import stale_dispositions

        stale = stale_dispositions(dispositions, head)
        if stale:
            message = f"Head is now {head[:7]}: re-verify {', '.join(stale)}. Nothing was written."
            return _fail(head, "stale", message, stale=stale)
    if wait_ci or dispositions is None:
        return await _wait_ci(config, pr, head, dispositions, allow_dismiss, wait_seconds, root=root)
    return await _phase_one(config, pr, head, dispositions, allow_dismiss, amend_round=amend_round, root=root)


async def _snapshot(config: ProjectConfig, pr: int, head: str, root: Path | None = None) -> ReviewSnapshot:
    """The PR's findings at ``head``, plus its reviewer handoff's entries GitHub does not show (with ``root``).

    The same loader the address-review pipeline's step reads (:func:`sova.core.review_findings.read_address_snapshot`),
    so both routes list the same refs.
    """
    from sova.core.review_findings import read_address_snapshot

    return await read_address_snapshot(
        config.github_repo, pr, github_user=config.github_user, head_sha=head, project_dir=root
    )


async def _unpushed(head: str, pr_branch: str = "") -> bool:
    """True when this checkout holds a version of the PR that its remote head does not.

    A fix that exists only locally must not be reported as addressed at the remote head. On the PR's own branch
    (``pr_branch``), any HEAD other than the remote head is that case unless HEAD is merely behind it: the
    rebase before the push rewrites the branch, so after a failed force push the remote head is no ancestor of
    HEAD, yet the fixes still exist only here. Off that branch (a detached HEAD), local commits stacked on the
    remote head are the case. Another branch's checkout, or one that cannot be read, is not.
    """
    from sova.utils.shell import run

    cwd = Path.cwd()
    try:
        local = await run("git", "rev-parse", "HEAD", cwd=cwd)
        local_head = local.stdout.strip().lower() if local.success else ""
        if not local_head or local_head == head.lower():
            return False
        branch = await run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=cwd)
        if pr_branch and branch.success and branch.stdout.strip() == pr_branch:
            behind = await run("git", "merge-base", "--is-ancestor", "HEAD", head, cwd=cwd)
            return behind.returncode != 0
        ancestor = await run("git", "merge-base", "--is-ancestor", head, "HEAD", cwd=cwd)
    except OSError:
        return False
    return ancestor.returncode == 0


async def _pr_branch(config: ProjectConfig, pr: int) -> str:
    """The PR's head branch name, or "" when it cannot be read."""
    from sova.git.pr import get_pr_branch_and_head_sha

    branch, _ = await get_pr_branch_and_head_sha(pr, repo=config.github_repo, github_user=config.github_user)
    return branch


async def _listing_path(pr: int) -> Path | None:
    """Where ``--list`` records the fingerprints phase 1 checks: this checkout's git dir, or None outside one."""
    from sova.utils.shell import run

    try:
        result = await run("git", "rev-parse", "--absolute-git-dir", cwd=Path.cwd())
    except OSError:
        return None
    git_dir = result.stdout.strip() if result.success else ""
    return Path(git_dir) / f"sova-findings-{pr}.json" if git_dir else None


async def _save_listing(pr: int, head: str, listed: dict[str, dict]) -> None:
    """Record the listed fingerprints for phase 1, merged into the earlier listing (a failed write: pending)."""
    path = await _listing_path(pr)
    if path is None:
        console.print("[yellow]Not in a git checkout: phase 1 will leave every disposition pending.[/yellow]")
        return
    # Merge into the earlier listing: a finding a later --list no longer shows (a thread this round closed, a claim
    # retired by a summary) keeps the fingerprints its disposition was decided on, so a rerun still verifies it.
    merged = {**await _load_listing(pr), **listed}
    try:
        path.write_text(json.dumps({"pr": pr, "head": head, "findings": merged}), encoding="utf-8")
    except OSError as exc:
        console.print(f"[yellow]Could not record the listing ({escape(str(exc))}).[/yellow]")


async def _load_listing(pr: int) -> dict[str, dict]:
    """The fingerprints the last ``--list`` recorded for ``pr``, or {} (every disposition then stays pending)."""
    path = await _listing_path(pr)
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return {}
    findings = data.get("findings") if isinstance(data, dict) and data.get("pr") == pr else None
    return {str(k): v for k, v in findings.items() if isinstance(v, dict)} if isinstance(findings, dict) else {}


def _snapshot_failed(pr: int, head: str, source: str, done: str = "nothing was written") -> int:
    message = f"Could not read every page of the review {source} of PR #{pr}; {done}."
    return _fail(head, "reviews_unreadable", message, unreadable=source)


async def _list(config: ProjectConfig, pr: int, head: str, root: Path | None = None) -> int:
    from sova.adapters.review_threads import listed_fingerprints

    snapshot = await _snapshot(config, pr, head, root)
    if not snapshot.complete:
        return _snapshot_failed(pr, head, snapshot.unreadable, "nothing was listed")
    listed = listed_fingerprints(snapshot.findings)
    await _save_listing(pr, head, listed)
    change_requests = [
        {
            "review_id": r["id"],
            "author": (r.get("user") or {}).get("login"),
            "bot": (r.get("user") or {}).get("type") == "Bot",
        }
        for r in snapshot.reviews
        if r.get("state") == "CHANGES_REQUESTED"
    ]
    _emit(
        {
            "pr": pr,
            "head": head,
            "findings": [{**f.to_dict(), **listed[f.ref]} for f in snapshot.findings],
            "change_requests": change_requests,
        }
    )
    return 0


async def _phase_one(
    config: ProjectConfig,
    pr: int,
    head: str,
    dispositions: list[Disposition],
    allow_dismiss: tuple[int, ...],
    *,
    amend_round: bool = False,
    root: Path | None = None,
) -> int:
    from sova.adapters import create_adapter
    from sova.adapters.review_threads import RoundContext, apply_dispositions, check_listed_claims, unknown_refs
    from sova.git.head_ci import read_head_ci_state

    async def still_head() -> bool:
        return await _head_moved(config, pr, head) is None

    if await _unpushed(head, await _pr_branch(config, pr)):
        message = f"This checkout's HEAD has changes that PR #{pr} (at {head[:7]}) does not: push them first."
        return _fail(head, "unpushed", message)
    snapshot = await _snapshot(config, pr, head, root)
    if not snapshot.complete:
        return _snapshot_failed(pr, head, snapshot.unreadable)
    unknown = unknown_refs(dispositions, snapshot)
    if unknown:
        message = f"No finding or thread matches {', '.join(unknown)}; nothing was written."
        return _fail(head, "unknown", message, unknown=unknown)
    # A claim edited or a thread followed up since the listing the agent decided on stays open, as in the pipeline.
    dispositions, pending = check_listed_claims(dispositions, snapshot, await _load_listing(pr))
    ci = await read_head_ci_state(head, repo=config.github_repo, github_user=config.github_user)
    moved = await _head_moved(config, pr, head)
    if moved is not None:
        message = f"The head of PR #{pr} moved from {head[:7]} while it was read; nothing was written."
        return _fail(head, "head_moved", message, current_head=moved)
    outcome = await apply_dispositions(
        adapter=create_adapter(config),
        repo=config.github_repo,
        pr_number=pr,
        github_user=config.github_user,
        head_sha=head,
        snapshot=snapshot,
        dispositions=dispositions,
        ci_line=ci.describe(head),
        ci=ci.to_dict(),
        ci_passing=ci.passing,
        allow_dismiss=allow_dismiss,
        still_head=still_head,
        round_ctx=RoundContext(amend_round=amend_round, pending=pending),
    )
    _emit(outcome.to_dict())
    if not outcome.ok:
        console.print("[red]Some writes failed; rerun the same call to retry only what is missing.[/red]")
    return 0 if outcome.ok else 1


def _report_ci(ci: HeadCiState, head: str, wait_seconds: int) -> int:
    """Print the waited CI state; return 1 for a failing or unreadable head, 0 otherwise."""
    from sova.git.head_ci import FAILING, NO_CHECKS, PENDING

    if ci.head_moved:
        console.print(f"[red]The PR head moved off {head[:7]} during the wait: re-verify at the new head.[/red]")
        return 1
    if ci.state == FAILING:
        console.print(f"[red]CI failed on {head[:7]}: {escape(', '.join(ci.failing))}[/red]")
        return 1
    if ci.state == PENDING:
        pending = ", ".join(ci.pending) or "no checks reported yet"
        console.print(f"[yellow]CI still pending on {head[:7]} after {wait_seconds} s: {escape(pending)}[/yellow]")
        return 0
    if ci.state == NO_CHECKS:
        console.print(f"[yellow]No checks registered on {head[:7]}: no CI runs here, so nothing is dismissed.[/yellow]")
        return 0
    if not ci.passing:
        console.print(f"[red]Could not read the checks of {head[:7]}.[/red]")
        return 1
    return 0


async def _wait_ci(
    config: ProjectConfig,
    pr: int,
    head: str,
    dispositions: list[Disposition] | None,
    allow_dismiss: tuple[int, ...],
    wait_seconds: int,
    *,
    root: Path | None = None,
) -> int:
    from sova.adapters.review_threads import dismiss_verified_reviews
    from sova.git.head_ci import wait_for_head_ci

    async def still_head() -> bool:
        return await _head_moved(config, pr, head) is None

    ci = await wait_for_head_ci(
        head,
        repo=config.github_repo,
        github_user=config.github_user,
        wait_seconds=wait_seconds,
        still_head=still_head,
    )
    result: dict = {"head": head, "ci": ci.to_dict()}
    code = _report_ci(ci, head, wait_seconds)
    if ci.head_moved:
        result["error"] = "head_moved"
    if allow_dismiss and not ci.passing:
        reason = "the PR head moved during the wait" if ci.head_moved else "CI is not passing on the verified head"
        result["kept_reviews"] = [{"review_id": review_id, "reason": reason} for review_id in allow_dismiss]
    elif allow_dismiss and dispositions is not None:
        from sova.adapters.review_threads import check_listed_claims

        # The same list phase 1 applied, handoff entries included, so the dismissal gate reads what was verified.
        snapshot = await _snapshot(config, pr, head, root)
        if not snapshot.complete:
            return _snapshot_failed(pr, head, snapshot.unreadable, "no review was dismissed")
        dispositions, pending = check_listed_claims(dispositions, snapshot, await _load_listing(pr))
        moved = await _head_moved(config, pr, head)
        if moved is not None:
            message = f"The head of PR #{pr} moved from {head[:7]}; no review was dismissed."
            return _fail(head, "head_moved", message, ci=ci.to_dict(), current_head=moved)
        dismissal = await dismiss_verified_reviews(
            config.github_repo,
            pr,
            github_user=config.github_user,
            snapshot=snapshot,
            dispositions=dispositions,
            ci_passing=True,
            allow_dismiss=allow_dismiss,
            # Phase 1 resolved every thread it verified; a thread still open now (its resolve failed, or it
            # was reopened) is no verified finding, whatever its disposition says.
            failed_refs={f.ref for f in snapshot.findings if f.kind == "thread"},
            pending=pending,
        )
        result.update(dismissed=dismissal.dismissed, kept_reviews=dismissal.kept, dismiss_failed=dismissal.failed)
        if dismissal.failed:
            code = 1
    result["ok"] = code == 0
    _emit(result)
    return code
