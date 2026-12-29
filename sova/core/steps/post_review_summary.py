"""Step: Post Review Summary. Tell the new PR what the pre-push review found and what was done about it.

One ``sova-addressed`` summary, the form an address cycle posts, so the reviewer after CI runs as a re-review of the
commit the pre-push review read.
"""

from __future__ import annotations

from dataclasses import dataclass

from sova.adapters.review_threads import (
    QUESTION_WRITE_MAX_CHARS,
    SUMMARY_FAILED,
    RoundContext,
    TreeDrift,
    _decision_pending_reason,
    _is_sova_summary,
    fetch_pr_reviews,
    handoff_finding,
    inert_excerpt,
    post_address_summary,
    resolve_sova_login,
)
from sova.core.context import ExecutionContext
from sova.core.pre_push_review import PrePushReview
from sova.core.review.formatting import clamp_severity
from sova.core.steps._commit_fold import _head_sha, _resolve_base_ref
from sova.core.steps.base import BaseStep, StepResult
from sova.core.steps.resolve_review_threads import _diff_paths
from sova.git.diff import PatchUnreadable, compare_pr_patches
from sova.git.pr import get_pr_branch_and_head_sha
from sova.utils.logging import get_logger
from sova.utils.review_markers import PIPELINE_QUESTION_LEAD, parse_cycle_id, parse_summary_rows
from sova.utils.shell import run

log = get_logger(component="step.post_review_summary")

_NOTICE = "Found and handled by SOVA's review of the local diff, before this PR's first push."


class PostReviewSummaryStep(BaseStep):
    name = "post_review_summary"
    no_artifact = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if await post_pre_push_summary(ctx):
            return StepResult(success=True, summary=f"Posted the pre-push review's summary on PR #{ctx.pr_number}")
        return StepResult(success=True, summary="Pre-push review summary not posted; the next review is a first review")

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        return self.name in ctx.completed_steps or not summary_due(ctx)


def summary_due(ctx: ExecutionContext) -> bool:
    review = ctx.pre_push_review
    return ctx.pr_number is not None and review is not None and review.has_findings and not review.summary_posted


async def post_pre_push_summary(ctx: ExecutionContext) -> bool:
    """Post the pending summary once. True when it is on the PR, also when an earlier attempt put it there.

    Never raises and never posts blind: without SOVA's own login, or when the PR's reviews cannot be read, an earlier
    post cannot be ruled out, so nothing is posted. Rows are reported only for the commit the PR has as its head.
    """
    review = ctx.pre_push_review
    if review is not None and review.summary_posted:
        return True
    if review is None or not summary_due(ctx):
        return False
    try:
        actions = await _publish(ctx, review)
    except Exception:  # noqa: BLE001 (the summary only informs the next review; the run goes on without it)
        log.warning("step.post_review_summary.failed", pr=ctx.pr_number, exc_info=True)
        return False
    if actions is None:
        return False
    review.summary_posted = True
    # One row per finding, in their order.
    review.addressed_refs = [
        finding["ref"]
        for finding, action in zip(review.findings, actions)
        if action.startswith(("Fixed", "Already fixed"))
    ]
    return True


async def _publish(ctx: ExecutionContext, review: PrePushReview) -> list[str] | None:
    """Each finding's action as the PR's summary states it, posting the summary first when it is not there yet.

    None when it is not on the PR.
    """
    login = await resolve_sova_login(ctx.config.github_user)
    reviews = await fetch_pr_reviews(ctx.repo, ctx.pr_number, github_user=ctx.config.github_user)
    if not login or reviews is None:
        log.warning("step.post_review_summary.skipped", pr=ctx.pr_number, login_known=bool(login))
        return None
    cycle_id = f"pre-push-{review.run_id or 0}-{review.reviewed_sha[:12]}"
    for posted in reviews:
        body = str(posted.get("body") or "")
        if _is_sova_summary(posted, login) and parse_cycle_id(body) == cycle_id:
            # What GitHub holds, not what the worktree would say now.
            return [action for _, action in parse_summary_rows(body)]
    head = await _head_sha(ctx.working_dir)
    # A resume can carry a PR override: the findings and commits of one branch never go to another's PR.
    branch, pr_head = await get_pr_branch_and_head_sha(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
    if not head or branch != review.branch or pr_head != head:
        log.warning("step.post_review_summary.other_head", pr=ctx.pr_number, pr_branch=branch or None, head=head)
        return None
    rows = await _rows(ctx, review, head)
    # A later round may lower a finding on code unchanged since the named commit, which an open one must not be.
    unreviewed = review.partial or _leaves_blocking_open(rows, ctx.config.review.revise_severity)
    outcome = await post_address_summary(
        ctx.adapter,
        ctx.pr_number,
        rows=rows,
        head_sha=head,
        round_ctx=RoundContext(
            cycle_id=cycle_id, pre_push=(review.run_id or 0, "" if unreviewed else review.reviewed_sha)
        ),
        prior_reviews=reviews,
        sova_login=login,
        notice=_NOTICE,
    )
    return None if outcome == SUMMARY_FAILED else [row["action"] for row in rows]


def _leaves_blocking_open(rows: list[dict], revise_at: int) -> bool:
    return any(row["action"].startswith("Open") and clamp_severity(row.get("severity")) >= revise_at for row in rows)


async def _rows(ctx: ExecutionContext, review: PrePushReview, head: str) -> list[dict]:
    base_ref = await _resolve_base_ref(ctx.working_dir, ctx.base_branch)
    changes = await compare_pr_patches(ctx.working_dir, base_ref or ctx.base_branch, review.reviewed_sha, head)
    if isinstance(changes, PatchUnreadable):
        log.warning("step.post_review_summary.changes_unreadable", reason=changes.reason)
    changed = None if isinstance(changes, PatchUnreadable) else changes.files
    decisions = {d.get("ref"): d for d in review.decisions}
    pushed = _Pushed(head[:7], *await _tree_and_drift(ctx, review, head), changed)
    return [
        {**finding, "action": _action(finding, decisions.get(finding.get("ref")), review.withheld, pushed)}
        for finding in review.findings
    ]


@dataclass(frozen=True)
class _Pushed:
    """The pushed head the decisions are held against."""

    short: str
    tree: str
    # Per tree a decision was checked at, what changed between it and ``tree`` (the second validation's fixes).
    drift: dict[str, TreeDrift]
    # Files the fix changed since the reviewed commit; None when that could not be read.
    changed: frozenset[str] | None


async def _tree_and_drift(ctx: ExecutionContext, review: PrePushReview, head: str) -> tuple[str, dict[str, TreeDrift]]:
    result = await run("git", "rev-parse", f"{head}^{{tree}}", cwd=ctx.working_dir)
    tree = result.stdout.strip() if result.success else ""
    drift: dict[str, TreeDrift] = {}
    for checked in {str(d.get("checked_tree") or "") for d in review.decisions} - {"", tree} if tree else ():
        later = await _diff_paths(ctx, checked, tree)
        if later is not None:
            drift[checked] = TreeDrift(later=later, fix=await _diff_paths(ctx, review.reviewed_sha, checked))
    return tree, drift


def _action(finding: dict, decision: dict | None, withheld: list[str], pushed: _Pushed) -> str:
    """One finding's row: fixed or declined as decided, or open with the reason when the decision does not hold."""
    ref = str(finding.get("ref") or "")
    if ref in withheld:
        return "Open: needs operator assessment (text withheld by the prompt guard)."
    if decision is None:
        return "Open: the fix agent gave no valid decision on it."
    status, reply = decision.get("status"), str(decision.get("reply") or "")
    if status == "needs_input":
        # Not "Declined": later reviews are told not to raise a declined finding again, and this one is undecided.
        return f"{PIPELINE_QUESTION_LEAD}: {inert_excerpt(reply, QUESTION_WRITE_MAX_CHARS)}"
    if status == "fixed" and not pushed.changed:
        return "Open: no file the fix changed could be read: re-assess."
    pending = _decision_pending_reason(
        decision,
        handoff_finding(finding, ref),
        local_tree=pushed.tree,
        pushed=True,
        tree_drift=pushed.drift,
        cycle_files=pushed.changed,
    )
    if pending:
        return f"Open: {pending}."
    if status == "declined":
        return f"Declined: {reply}"
    return f"Fixed in {pushed.short}." if status == "fixed" else f"Already fixed at {pushed.short}."
