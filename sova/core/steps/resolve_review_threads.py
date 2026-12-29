"""Step: Resolve review threads (apply the cycle's per-finding decisions, post the address summary after push).

Runs directly after ``push`` and before CI, never waits on CI (it reads the head's CI state only to state it in
the summary) and calls no LLM. The agent's verified decision on a finding (fixed or already fixed, with
evidence) is what answers it, not a push or a green build: a push that fixed one claim closes no other, and an
already-fixed thread closes with no push at all, as does a declined thread, answered with its reason (never
counted as fixed). ``resolve_next_action()`` ranks ``ci_failed`` above every thread and verdict rule, so
resolving early cannot make a red PR look ready, and putting the step ahead of ``monitor_ci`` means a CI
timeout can no longer strand the threads or the cycle record. The replies,
resolutions and summary go through ``apply_dispositions()`` in ``sova.adapters.review_threads``, the writer
``sova finish-address`` uses, so the Claude and Codex runtimes and the ``/address-pr`` command write alike.
"""

from __future__ import annotations

import asyncio
import secrets

from sova.adapters.review_threads import (
    OPEN_KINDS,
    SUMMARY_FAILED,
    FinishOutcome,
    ReviewSnapshot,
    RoundContext,
    TreeDrift,
    apply_dispositions,
    cycle_start_sha,
    post_address_summary,
    resolve_sova_login,
    verify_decisions,
)
from sova.core.context import ExecutionContext
from sova.core.review_findings import read_address_snapshot
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git.diff import PatchChanges, PatchUnreadable, compare_pr_patches
from sova.git.head_ci import read_head_ci_state
from sova.git.pr import get_pr_head_sha
from sova.git.required_checks import RequiredChecks
from sova.ipc.notifications import NotificationKind, notify
from sova.utils.gh import resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.shell import run
from sova.work.state import waiting_clause

log = get_logger(component="step.resolve_review_threads")

# Seconds between reads of the PR head through the GitHub API after a push, which can lag the ref ``ls-remote`` has
# already seen; about half a minute in all before the step gives up and fails retryably.
_HEAD_POLL_DELAYS = (1.0, 2.0, 4.0, 8.0, 15.0)


async def _local_head(ctx: ExecutionContext, rev: str = "HEAD") -> str | None:
    """The worktree's HEAD (or another ``rev``, such as HEAD's tree), or None when it cannot be read.

    A pruned or never-created ``working_dir`` makes the spawn itself raise (FileNotFoundError on the
    cwd), which would abort the step entirely. No decision holds against an unreadable head, so the caller
    keeps every finding open instead of losing the cycle.
    """
    try:
        head = await run("git", "rev-parse", rev, cwd=ctx.working_dir)
    except OSError:
        log.warning("step.resolve_review_threads.head_lookup_failed", cwd=str(ctx.working_dir), exc_info=True)
        return None
    return (head.stdout.strip() or None) if head.success else None


async def _diff_paths(ctx: ExecutionContext, old: str, new: str) -> frozenset[str] | None:
    """The paths that differ between two commits or trees, or None when git cannot tell."""
    try:
        result = await run("git", "diff", "--name-only", "--no-renames", "-z", old, new, cwd=ctx.working_dir)
    except OSError:
        log.warning("step.resolve_review_threads.diff_failed", exc_info=True)
        return None
    if not result.success:
        log.warning("step.resolve_review_threads.diff_failed", stderr=result.stderr[:200])
        return None
    return frozenset(path for path in result.stdout.split("\0") if path)


async def _cycle_changes(
    ctx: ExecutionContext, local_head: str | None, remote_head: str
) -> PatchChanges | PatchUnreadable:
    """How the cycle changed the PR's own patch, from the head it started on to the PR's head (#1736).

    A cycle that pushed nothing (every finding declined) reads as no change only while the checkout is at the PR's
    head, so a fix that did not reach the branch is never taken for one that was not needed.
    """
    base = ctx.address_cycle_base_head
    if not base or not local_head:
        return PatchUnreadable("the cycle's base head or local head is unknown")
    if local_head.lower() != remote_head.lower():
        return PatchUnreadable("the checkout is not at the PR head")
    changes = await compare_pr_patches(ctx.working_dir, f"origin/{ctx.base_branch}", base, local_head)
    if isinstance(changes, PatchUnreadable):
        log.info("step.resolve_review_threads.cycle_changes_unreadable", pr=ctx.pr_number, reason=changes.reason)
    return changes


async def _pass_lines(
    ctx: ExecutionContext, snapshot: ReviewSnapshot, changes: PatchChanges | PatchUnreadable, head: str
) -> int | None:
    """The lines the PR's own patch changed since the commit SOVA's previous marker names, or None when unknown.

    The cycle's recorded base is its local head after the rebase step, so what a conflict resolution changed there
    would go uncounted, and a final fix pass that small merges without a re-review.
    """
    if isinstance(changes, PatchUnreadable):
        return None
    start = cycle_start_sha(snapshot.reviews, snapshot.sova_login, head, cycle_id=ctx.address_cycle_id)
    if not start:
        return None
    if ctx.address_cycle_base_head.lower().startswith(start.lower()):
        return changes.line_count
    whole = await compare_pr_patches(ctx.working_dir, f"origin/{ctx.base_branch}", start, head)
    if isinstance(whole, PatchUnreadable):
        log.info("step.resolve_review_threads.pass_size_unreadable", pr=ctx.pr_number, reason=whole.reason)
        return None
    return whole.line_count


async def _tree_drift(ctx: ExecutionContext, local_tree: str | None) -> dict[str, TreeDrift]:
    """What a later step of the cycle changed since each tree the decisions were checked at (:class:`TreeDrift`).

    Read only when a later step recorded leaving HEAD at ``local_tree`` (``address_tree_changes``): any other tree
    change is unexplained and keeps invalidating every decision. A tree git cannot diff gets no entry, which
    invalidates its decisions as before; an unknown cycle base leaves the fix's own files unknown.
    """
    if not local_tree or local_tree not in ctx.address_tree_changes:
        return {}
    base = ctx.address_cycle_base_head
    drift: dict[str, TreeDrift] = {}
    for checked in {str(d.get("checked_tree") or "") for d in ctx.address_decisions} - {"", local_tree}:
        later = await _diff_paths(ctx, checked, local_tree)
        if later is None:
            continue
        drift[checked] = TreeDrift(later=later, fix=await _diff_paths(ctx, base, checked) if base else None)
    return drift


async def _remote_tip(ctx: ExecutionContext) -> str | None:
    """The tip of the PR branch on origin, or None when it cannot be determined."""
    if not ctx.branch_name:
        return None
    try:
        # The same identity push() authenticates as; a bare ls-remote on a private HTTPS remote can fail or
        # use another account's credentials, which would read as "not moved" and strand every thread.
        github_user = ctx.config.github_user
        env = await resolve_gh_env(github_user) if github_user else None
        result = await run("git", "ls-remote", "origin", f"refs/heads/{ctx.branch_name}", cwd=ctx.working_dir, env=env)
    except OSError:
        log.warning("step.resolve_review_threads.remote_lookup_failed", exc_info=True)
        return None
    if not result.success:
        log.warning("step.resolve_review_threads.remote_lookup_failed", stderr=result.stderr[:200])
        return None
    fields = result.stdout.split()
    return fields[0] if fields else None


async def _content_changed(ctx: ExecutionContext, base: str) -> bool:
    """True when HEAD's tree differs from the cycle base's tree. A failed lookup counts as unchanged.

    ``rearrange_commits`` runs between ``address_review`` and ``push`` and can reword, squash or re-sign
    commits, which gives HEAD a new SHA over the identical tree. Only a different tree shows a fix landed.
    """
    try:
        result = await run("git", "diff", "--quiet", base, "HEAD", cwd=ctx.working_dir)
    except OSError:
        log.warning("step.resolve_review_threads.diff_failed", exc_info=True)
        return False
    # git diff --quiet: 0 = identical, 1 = differs, anything else = the comparison itself failed.
    return result.returncode == 1


async def _head_moved(ctx: ExecutionContext, head_sha: str | None) -> bool:
    """True when this cycle's fixes are on the remote branch: HEAD's content left the cycle's base and origin has it.

    A successful ``push`` is not proof, because pushing an unchanged branch also succeeds. Only a HEAD that
    differs from the one ``address_review`` started from, whose tree differs too (a history rewrite alone
    changes the SHA but no code), and that the remote branch now points at, shows the cycle's fixes were
    published. A rebase before ``address_review`` is already part of the base.
    """
    base = ctx.address_cycle_base_head
    if not head_sha or not base or head_sha == base:
        return False
    if not await _content_changed(ctx, base):
        return False
    return await _remote_tip(ctx) == head_sha


async def _ci_line(ctx: ExecutionContext, head_sha: str | None) -> str | None:
    """The summary's sentence on the pushed head's CI state at posting time, or None when the head is unknown.

    Called only for a head the remote branch points at (``_head_moved``), the verified head of the cycle.
    """
    if not head_sha:
        return None
    try:
        required = RequiredChecks(ctx.pr_number, repo=ctx.repo, ci=ctx.config.ci, github_user=ctx.config.github_user)
        state = await read_head_ci_state(head_sha, required)
    except Exception:  # noqa: BLE001 (the CI line is informational; the summary must still post)
        log.warning("step.resolve_review_threads.ci_state_failed", exc_info=True)
        return None
    return state.describe(head_sha)


async def _summary_ci_line(ctx: ExecutionContext, head_sha: str, pushed: bool) -> str:
    """The CI line for the cycle's summary, or an empty string when there is none to state.

    The summary states the CI of a pushed head only; an unchanged one is no newly verified head. A rerun rewrites
    the head's summary, so it reads the CI again rather than drop the line.
    """
    if not pushed:
        return ""
    return await _ci_line(ctx, head_sha) or ""


async def _pr_head(ctx: ExecutionContext, pushed_head: str | None) -> str | None:
    """The PR head as GitHub's API reports it, or None when it cannot be read.

    Right after a push (``pushed_head``, the tip ``ls-remote`` already sees), the API can still report the old
    head for a few seconds; it is read again with a short backoff until it catches up, and the last answer is
    returned either way so the caller can tell a lagging API from a moved head.
    """
    github_user = ctx.config.github_user or ""
    head = await get_pr_head_sha(ctx.pr_number, repo=ctx.repo, github_user=github_user)
    if not pushed_head:
        return head
    for delay in _HEAD_POLL_DELAYS:
        if head and head.lower() == pushed_head.lower():
            break
        await asyncio.sleep(delay)
        head = await get_pr_head_sha(ctx.pr_number, repo=ctx.repo, github_user=github_user)
    return head


async def finish_cycle_for_context(ctx: ExecutionContext) -> StepResult:
    """Apply the cycle's recorded decisions through the shared ``apply_dispositions()`` writer.

    Shared by ``ResolveReviewThreadsStep`` (right after ``push``) and ``ResolveExternalReviewsStep``, which
    runs it as a fallback for a persisted ``[pipelines] address_review`` override that predates this step.
    The findings and the PR head are read fresh first: a decision holds only while the checked-out commit is still
    the PR's head, its tree is the one the agent checked, and its claim is unchanged (:func:`verify_decisions`).
    An incomplete read writes no reply, resolution or dismissal, but still counts the cycle with a marker-only
    summary (:func:`_count_unapplied_cycle`). Each verified thread, and each declined one with its reason, gets one
    reply and its resolution whether or not anything was pushed; every other finding (needs input, stale,
    unprocessed, newly arrived, a declined summary-only claim) stays open with its reason in the summary. A thread
    a person resolved meanwhile is recorded as already resolved and not written to. Dismissal stays with
    ``ResolveExternalReviewsStep``, after CI.
    """
    skipped = _skip_result(ctx)
    if skipped is not None:
        return skipped

    log.info("step.resolve_review_threads", pr=ctx.pr_number, decisions=len(ctx.address_decisions))
    _ensure_cycle_id(ctx)
    github_user = ctx.config.github_user
    local_head = await _local_head(ctx)
    local_tree = await _local_head(ctx, "HEAD^{tree}") if local_head else None
    fresh_push = await _head_moved(ctx, local_head)
    pushed_head = local_head if fresh_push else _recorded_push(ctx)
    pushed = bool(pushed_head)
    code = "pushed" if pushed else "unchanged"
    remote_head = await _pr_head(ctx, local_head if fresh_push else None)
    if not remote_head:
        # A pushed head is the branch tip ls-remote confirmed, so the marker can still name it.
        return await _write_failed(ctx, code, pushed_head, "Could not read the PR head")
    if fresh_push and local_head and remote_head.lower() != local_head.lower():
        message = (
            f"GitHub still reports the PR head at {remote_head[:7]}, not the pushed {local_head[:7]}; "
            "nothing was written"
        )
        return await _write_failed(ctx, code, local_head, message)
    snapshot = await read_address_snapshot(
        ctx.repo, ctx.pr_number, github_user=github_user, head_sha=remote_head, project_dir=ctx.project_dir
    )
    if not snapshot.complete:
        message = f"Could not read the PR's review {snapshot.unreadable} in full; nothing was resolved"
        return await _write_failed(ctx, code, remote_head, message)

    changes = await _cycle_changes(ctx, local_head, remote_head)
    readable = isinstance(changes, PatchChanges)
    dispositions, pending = verify_decisions(
        ctx.address_decisions,
        snapshot,
        head_sha=remote_head,
        local_head=local_head,
        local_tree=local_tree,
        pushed=pushed,
        tree_changes=ctx.address_tree_changes,
        tree_drift=await _tree_drift(ctx, local_tree),
        cycle_files=changes.files if readable and pushed else None,
    )
    assessment = _assessment_reasons(ctx)
    pending = {**assessment, **pending}
    if not pushed:
        log.info("step.resolve_review_threads.head_unmoved", pr=ctx.pr_number, head=remote_head[:7])
    outcome = await apply_dispositions(
        adapter=ctx.adapter,
        repo=ctx.repo,
        pr_number=ctx.pr_number,
        github_user=github_user,
        head_sha=remote_head,
        snapshot=snapshot,
        dispositions=dispositions,
        ci_line=await _summary_ci_line(ctx, remote_head, pushed),
        ci={},
        round_ctx=_round_context(
            ctx, pending, pushed, frozenset(assessment), await _pass_lines(ctx, snapshot, changes, remote_head)
        ),
    )
    _record_outcome(ctx, code, remote_head, outcome, pushed_head)
    _notify_left_for_operator(ctx, outcome)
    return _cycle_result(ctx, outcome)


def _notify_left_for_operator(ctx: ExecutionContext, outcome: FinishOutcome) -> None:
    """Tell a person that the cycle left them findings to decide, once its writes are done (a failed one is retried)."""
    if not outcome.waiting or not outcome.ok:
        return
    notify(
        ctx.config.notification,
        "SOVA",
        f"{ctx.project_dir.name} | PR #{ctx.pr_number}: {waiting_clause(len(outcome.waiting))}",
        kind=NotificationKind.NEEDS_HUMAN,
        subtitle=f"Address review needs you on {ctx.display_label}",
        group=ctx.notification_group,
        **ctx.notification_item,
    )


def _skip_result(ctx: ExecutionContext) -> StepResult | None:
    """The result of a run with no address cycle to finish, or ``None`` when there is one."""
    if ctx.pipeline_variant != "address_review":
        # A non-default configured pipeline can include this step outside the address-review pipeline;
        # posting sova-addressed there would let review history count a cycle that never ran the
        # address-review flow and could mark an older verdict as addressed.
        return StepResult(success=True, summary="Not an address-review run")
    if ctx.pr_number is None:
        return StepResult(success=True, summary="No PR to resolve review threads for")
    if not ctx.address_cycle_recorded:
        # A resume that skipped address_review with no persisted record (a run that predates the record):
        # an empty summary here would claim "no findings were pending" over fixes made before the resume.
        log.info("step.resolve_review_threads.no_cycle_recorded", pr=ctx.pr_number)
        return StepResult(success=True, summary="No address cycle recorded; nothing to resolve")
    return None


def _ensure_cycle_id(ctx: ExecutionContext) -> None:
    """Name a cycle recorded before the cycle id existed, when its summary is not on the PR yet.

    Its summary (even a marker-only one) is then found and rewritten by a retry instead of posted twice or not at all.
    """
    if not ctx.address_cycle_id and not ctx.address_summary_posted:
        ctx.address_cycle_id = secrets.token_hex(8)


def _recorded_push(ctx: ExecutionContext) -> str | None:
    """The head an earlier attempt of this cycle pushed, or None.

    Once the branch moved on (a person's push after a failed attempt), the remote tip no longer shows the push,
    yet SOVA's fix did reach the branch: the code result stays ``pushed`` rather than turning into no change.
    """
    outcome = ctx.address_outcome
    if outcome.get("code") != "pushed" or outcome.get("cycle_id") != ctx.address_cycle_id:
        return None
    return str(outcome.get("pushed_head") or "") or None


def _round_context(
    ctx: ExecutionContext,
    pending: dict[str, str],
    pushed: bool,
    assessment: frozenset[str] = frozenset(),
    pass_lines: int | None = None,
) -> RoundContext:
    """The round this cycle's summary states, from what it pushed, what stays pending and its size."""
    return RoundContext(
        pending=pending,
        assessment=assessment,
        pushed=pushed,
        # Only a cycle that drained the pending-docs queue knows its push carried documentation.
        docs_only=pushed and not ctx.addressed_review_findings and ctx.address_docs_drained,
        # A cycle that pushed nothing is still a round of the budget, even on a head an earlier cycle's summary
        # names; its own summary (found by the cycle id) is rewritten on a retry or resume, never posted twice.
        # A record from before the cycle id falls back to the local flag.
        new_round=not pushed and (bool(ctx.address_cycle_id) or not ctx.address_summary_posted),
        cycle_id=ctx.address_cycle_id,
        reply_on_closed=False,
        pass_lines=pass_lines,
    )


def _record_outcome(
    ctx: ExecutionContext, code: str, remote_head: str, outcome: FinishOutcome, pushed_head: str | None = None
) -> None:
    """Persist what the cycle wrote on the context: whether its summary landed and every finding left open."""
    if outcome.summary != SUMMARY_FAILED:
        ctx.address_summary_posted = True
    ctx.address_outcome = {
        "code": code,
        **_push_record(ctx, pushed_head),
        "head": remote_head,
        "github": "ok" if outcome.ok else "failed",
        "failed": outcome.failed,
        **_open_by_kind(outcome),
        "summary": outcome.summary,
    }


def _push_record(ctx: ExecutionContext, pushed_head: str | None) -> dict:
    """The outcome keys that keep this cycle's pushed head for a rerun (:func:`_recorded_push`)."""
    return {"cycle_id": ctx.address_cycle_id, "pushed_head": pushed_head} if pushed_head else {}


def _open_by_kind(outcome: FinishOutcome) -> dict[str, list[dict]]:
    """Each open finding as ``{ref, reason}``, grouped by the ``kind`` the writer gave it (:data:`OPEN_KINDS`)."""
    grouped: dict[str, list[dict]] = {kind: [] for kind in OPEN_KINDS}
    for item in outcome.remaining:
        kind = item.get("kind")
        grouped[kind if kind in grouped else "unprocessed"].append(
            {"ref": item["ref"], "reason": str(item.get("reason") or "unprocessed")}
        )
    return grouped


def _assessment_reasons(ctx: ExecutionContext) -> dict[str, str]:
    """Why each finding this cycle set aside (author not trusted, text withheld) is open, as the step recorded it.

    A record from before ``assessment_reason`` was kept falls back to its row's action text.
    """
    return {
        str(f["ref"]): str(f.get("assessment_reason") or "")
        or str(f.get("action") or "").removeprefix("Open: ").rstrip(".")
        or "needs operator assessment"
        for f in ctx.addressed_review_findings
        if f.get("needs_assessment") and f.get("ref")
    }


async def _count_unapplied_cycle(ctx: ExecutionContext, head: str | None, why: str) -> bool:
    """Post a marker-only summary for a cycle whose decisions could not be applied; True when it is on the PR.

    The ``sova-addressed`` marker is what ``pipeline.max_address_review_cycles`` counts, so a cycle that stops
    before its writes must still post it, or an unresumed run would escape the budget. It closes nothing and names
    no verified claim. It carries the cycle id, so it is posted once however often this is retried, and the
    resumed cycle rewrites it with its rows; a failed review lookup posts nothing (it could post it twice).
    """
    if not ctx.address_cycle_id or ctx.address_summary_posted:
        return ctx.address_summary_posted
    status = await post_address_summary(
        ctx.adapter,
        ctx.pr_number,
        rows=[],
        head_sha=head,
        round_ctx=RoundContext(cycle_id=ctx.address_cycle_id, pushed=ctx.address_outcome.get("code") == "pushed"),
        sova_login=await resolve_sova_login(ctx.config.github_user),
        notice=f"This cycle's decisions could not be applied yet ({why}); every finding stays open.",
    )
    return status != SUMMARY_FAILED


async def _write_failed(ctx: ExecutionContext, code: str, head: str | None, message: str) -> StepResult:
    """A step result for a cycle whose GitHub writes did not happen, its code result recorded apart.

    The cycle is still counted (:func:`_count_unapplied_cycle`), and the step fails so a rerun applies it.
    """
    ctx.address_outcome = {
        "code": code,
        **_push_record(ctx, head if code == "pushed" else None),
        "github": "failed",
        "error": message,
    }
    counted = await _count_unapplied_cycle(ctx, head, message)
    ctx.address_outcome["counted"] = counted
    message = f"{message} (a rerun retries it; the cycle {'was' if counted else 'was not'} counted)"
    ctx.address_outcome["error"] = message
    return StepResult(success=False, summary=message, error=message)


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


_OPEN_LABELS = {
    "declined": "declined",
    "needs_input": "needing input",
    "pending": "pending re-assessment",
    "needs_assessment": "awaiting operator assessment",
    "unprocessed": "unprocessed",
    "write_failed": "open after a failed write",
}


def _cycle_result(ctx: ExecutionContext, outcome: FinishOutcome) -> StepResult:
    """The step result: the code result and the GitHub write result stated apart, failing on any failed write.

    For example ``Code: fixes pushed. GitHub: 1 thread resolved, 1 declined thread answered and resolved, 1 finding
    left open (1 unprocessed), address summary posted``: a declined thread this call answered and resolved is counted
    apart from the fixes, and the open findings are split by why, so unprocessed work never reads as a deliberate
    decline. Only an entry this call resolved counts: a declined summary claim or a thread closed earlier does not.
    """
    closed = [h for h in outcome.handled if h.get("resolved")]
    resolved = sum(1 for h in closed if h.get("status") != "declined")
    declined = sum(1 for h in closed if h.get("status") == "declined" and h.get("thread"))
    code = "fixes pushed" if ctx.address_outcome["code"] == "pushed" else "no change pushed"
    parts = [f"{_plural(resolved, 'thread')} resolved"] if resolved else []
    if declined:
        # A declined thread closed with its reason is no fix: it is counted apart from the resolved ones.
        parts.append(f"{_plural(declined, 'declined thread')} answered and resolved")
    if outcome.remaining:
        kinds = ", ".join(
            f"{len(ctx.address_outcome[kind])} {label}"
            for kind, label in _OPEN_LABELS.items()
            if ctx.address_outcome.get(kind)
        )
        parts.append(f"{_plural(len(outcome.remaining), 'finding')} left open ({kinds})")
    if ctx.address_decision_errors:
        parts.append(_plural(len(ctx.address_decision_errors), "invalid decision"))
    if outcome.failed:
        writes = ", ".join(f"{f['action']} of {f['ref']}" for f in outcome.failed)
        parts.append(f"failed: {writes} (a rerun retries only these)")
    parts.append("address summary not posted" if outcome.summary == SUMMARY_FAILED else "address summary posted")
    summary = f"Code: {code}. GitHub: {', '.join(parts)}"
    return StepResult(success=outcome.ok, summary=summary, error=None if outcome.ok else summary)


class ResolveReviewThreadsStep(BaseStep):
    name = "resolve_review_threads"
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        return await finish_cycle_for_context(ctx)

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: a cycle this step finished recorded every GitHub write and its address summary as done."""
        if _skip_result(ctx) is not None:
            return GateCheckResult(passed=True)
        if ctx.address_outcome.get("github") != "ok":
            return GateCheckResult(passed=False, reason="The address cycle's GitHub writes are not recorded as done")
        if not ctx.address_summary_posted:
            return GateCheckResult(passed=False, reason="The address summary is not recorded as posted")
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not ctx.pr_number
