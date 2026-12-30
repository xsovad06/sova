"""Reviewer role: review PRs and provide feedback.

Reads IN_REVIEW issues with linked PRs, reviews the code changes
via LLM, and posts scored review findings on the PR. Writes a handoff
with actionable findings for the Developer to address.

The review itself (prompts, model calls, parsing, markdown) lives in
``sova.core.review``, shared with the developer pipeline's ``review`` step.
This module re-exports some of its names for backward compatibility and
contains the ``ReviewerRole`` orchestration class.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import IN_REVIEW_FROM, Task, TaskState
from sova.core.context import ExecutionContext
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.git.diff import (
    LocalDiffUnreadable,
    PatchUnreadable,
    compare_pr_patches,
    parse_diff_lines,
    read_local_pr_diff,
)
from sova.git.operations import (
    PRDiffTooLargeError,
    find_pr_for_issue,
    get_pr_base_branch,
    get_pr_branch_and_head_sha,
    get_pr_diff,
    get_pr_files,
    get_pr_head_sha,
    get_pr_title_body_state,
)
from sova.ipc.codex_runtime import _codex_exec_args, _resolve_codex_api_key, build_codex_parser, warm_codex_pricing
from sova.ipc.handoff import (
    AgentHandoff,
    DashboardHandoff,
    HandoffAction,
    read_all_handoff_files,
    read_handoff_file,
    write_handoff,
    write_handoff_file,
)
from sova.llm.client import runs_as_role
from sova.llm.errors import ConfigurationError
from sova.llm.models import CostSource, accumulate_llm_result

if TYPE_CHECKING:
    from sova.llm.models import LLMResult

from sova.core.review.comments import (
    _MAX_COMPACT_SPEC_CHARS,
    _SPEC_SECTIONS,
    _VERDICT_TO_LABEL,
    DIFF_CHUNK_SIZE,
    ReviewFinding,
    ReviewResult,
    _build_review_comments,
    _build_review_prompt,
    _chunk_diff,
    _compact_spec_ref,
    _extract_spec_sections,
    _format_addressed_findings,
    _format_findings_body,
    _format_findings_comment,
    _format_inline_comment,
    _format_review_body,
    _make_protected_path_finding,
    _parse_findings,
    _safe_severity,
    _severity_label,
    _sova_verdict_label_name,
    _verdict_label,
    lower_unchanged_findings,
)
from sova.core.review.formatting import _SEVERITY_HIGH
from sova.core.review.run import run_review
from sova.roles.base import AgentRole, RoleResult, TaskAssessment
from sova.utils.gh import parse_issue_links
from sova.utils.logging import get_logger
from sova.utils.shell import run as run_shell

# Re-exported from sova.core.review.comments for backward compatibility.
# Do NOT remove these imports; external modules depend on them.
__all__ = [
    "DIFF_CHUNK_SIZE",
    "ReviewFinding",
    "ReviewResult",
    "ReviewerRole",
    "_build_review_comments",
    "_build_review_prompt",
    "_chunk_diff",
    "_compact_spec_ref",
    "_extract_spec_sections",
    "_format_addressed_findings",
    "_format_findings_body",
    "_format_findings_comment",
    "_format_inline_comment",
    "_format_review_body",
    "_make_protected_path_finding",
    "_MAX_COMPACT_SPEC_CHARS",
    "_parse_findings",
    "_safe_severity",
    "_severity_label",
    "_sova_verdict_label_name",
    "_SPEC_SECTIONS",
    "_verdict_label",
    "_VERDICT_TO_LABEL",
]

log = get_logger(component="role.reviewer")

# Pause before the one retry of a review post that failed every method (see ReviewerRole._post_review). A module
# constant rather than a setting: no operator needs to tune it, and tests patch it to zero.
_POST_RETRY_DELAY_SECONDS = 5.0

# Explicit allowlist for the optional repo-context sub-call's environment
# (see ReviewerRole._gather_repo_context). Built up from scratch rather than
# derived from the reviewer's own trusted ``gh_env`` (which carries a GitHub
# token and DB connection string, precisely because the reviewer process
# itself is trusted): a denylist over gh_env would silently re-admit a future
# gh_env field nobody remembered to strip. This sub-call only reads files
# under a read-only Codex sandbox, so it never needs either. CODEX_HOME and
# XDG_CONFIG_HOME are included because a project that relocates Codex's
# config/credential directory needs them to authenticate; the proxy/TLS
# names let the sub-call reach Codex's API from behind a corporate proxy or
# custom CA bundle, same requirement a Claude Code spawn covers via
# ``agent.env_passthrough``. None of these carry a GitHub token or DB URL,
# so the allowlist's safety property is unaffected by any of them.
_REPO_CONTEXT_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "CODEX_HOME",
    "XDG_CONFIG_HOME",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
)
_REPO_CONTEXT_MAX_FILES = 30


def _build_finding_summary(review: ReviewResult) -> dict:
    """Build a severity-bucketed summary of review findings for handoff metadata."""
    all_findings = review.findings
    actionable = review.actionable
    by_severity: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for f in actionable:
        by_severity[_severity_label(f.severity).lower()] += 1
    return {
        "total": len(all_findings),
        "actionable": len(actionable),
        "by_severity": by_severity,
    }


def _check_protected_paths(files: list[str], protected_paths: list[str]) -> list[str]:
    """Return *files* whose path starts with any entry in *protected_paths*.

    Performs case-sensitive prefix matching. Pattern ``.github/`` matches
    ``.github/workflows`` but not ``.GitHub/`` or ``github/``.
    """
    if not protected_paths:
        return []
    return [f for f in files if any(f.startswith(p) for p in protected_paths)]


class ReviewerRole(AgentRole):
    name = "reviewer"
    description = "Review PRs and provide feedback"
    allowed_input_states = frozenset({TaskState.IN_REVIEW})
    output_state = TaskState.IN_REVIEW

    async def assess_task(self, task: Task) -> TaskAssessment:
        return TaskAssessment(
            suitability="ready",
            confidence=0.7,
            reasoning="Task has a linked PR ready for review.",
            estimated_complexity="moderate",
            suggested_role="reviewer",
        )

    @runs_as_role("reviewer")
    async def execute(self, ctx: ExecutionContext) -> RoleResult:
        try:
            return await self._execute(ctx)
        finally:
            if ctx.task_run_id:
                await self._clear_current_step(ctx)

    async def _execute(self, ctx: ExecutionContext) -> RoleResult:
        task = await self._resolve_task(ctx)
        if isinstance(task, RoleResult):
            return task

        error_msg, head_sha = await self._discover_pr(ctx)
        if error_msg:
            return RoleResult(success=False, summary=error_msg, error=error_msg)

        log.info("reviewer.start", issue=ctx.issue_number, pr=ctx.pr_number, branch=ctx.branch_name)

        if not head_sha:
            try:
                head_sha = await get_pr_head_sha(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
            except (RuntimeError, OSError):
                log.warning("reviewer.head_sha_fetch_failed", pr=ctx.pr_number, exc_info=True)
                head_sha = ""

        try:
            diff, files = await self._read_pr_diff(ctx, head_sha)
        except (RuntimeError, OSError) as exc:
            log.warning("reviewer.pr_fetch_failed", issue=ctx.issue_number, pr=ctx.pr_number, exc_info=True)
            return RoleResult(
                success=False,
                summary=f"Failed to fetch PR #{ctx.pr_number} diff",
                error=str(exc),
            )

        addressed = await self._load_addressed_findings(ctx)
        if addressed:
            log.info("reviewer.addressed_findings_loaded", count=len(addressed))
        # Panel review keeps its own thresholds: the re-review adjustment is the single-reviewer path's.
        rereview = not ctx.config.review.panel.enabled and await self._is_rereview(ctx, addressed)
        # What earlier cycles declined or left for the operator rides along, so both review paths show it.
        earlier = addressed + await self._load_settled_or_waiting_findings(ctx, head_sha)
        if rereview:
            # Every threshold reader below (prompt, verdict, label, incomplete-review finding) takes
            # review.revise_severity from ctx.config, so raising it for this run keeps them in agreement.
            # model_copy leaves the cached config other runs share untouched.
            revise_at = ctx.config.review.revise_at(rereview=True)
            log.info("reviewer.rereview", pr=ctx.pr_number, revise_at=revise_at)
            ctx.config = ctx.config.model_copy(
                update={"review": ctx.config.review.model_copy(update={"revise_severity": revise_at})}
            )

        # The panel path never consumes repo_context (see run_review's panel
        # branch), so skip paying for the sub-call's wall clock and Codex
        # turn entirely when panel review is enabled.
        repo_context = "" if ctx.config.review.panel.enabled else await self._gather_repo_context(ctx, files)

        # The calls made so far survive a cancellation (SIGTERM) or an error mid-review: each completed
        # LLMResult is appended here as it returns, so its CostRecord is still written.
        accumulator = ReviewResult()
        try:
            review = await self._run_review(
                ctx,
                task,
                diff,
                files,
                addressed_findings=earlier,
                repo_context=repo_context,
                result=accumulator,
                rereview=rereview,
                # Only the prompt gets function context: inline comments are placed from *diff* (_post_review).
                head_sha=head_sha,
            )
        except ConfigurationError as exc:
            await self._record_review_costs(ctx, accumulator)
            error = f"Review of PR #{ctx.pr_number} could not run: {exc}"
            log.error("reviewer.configuration_error", issue=ctx.issue_number, pr=ctx.pr_number, error=str(exc)[:300])
            return RoleResult(success=False, summary=error, error=error)
        except BaseException:
            await asyncio.shield(self._record_review_costs(ctx, accumulator))
            raise
        await self._record_review_costs(ctx, review)
        if rereview:
            await self._lower_unchanged(ctx, review, head_sha)

        protected = _check_protected_paths(files, ctx.config.review.protected_paths)
        if protected:
            log.info("reviewer.protected_paths_hit", paths=protected)
            review.findings.append(_make_protected_path_finding(protected))

        self._append_review_rationale(ctx, review)

        # Decided before posting, so the posted marker and the handoff agree on it.
        # Panel review keeps its own routing: an incomplete panel result goes to the fix step as before.
        review.rerun_pending = (
            not ctx.config.review.panel.enabled
            and bool(review.unreviewed_files)
            and not await self._incomplete_before(ctx, head_sha or None)
        )
        post_succeeded = await self._post_review(ctx, review, diff, sha=head_sha or None)
        if not post_succeeded:
            review.post_failed = True
        review.final_pass = await self._final_pass_due(ctx, review)

        if not review.post_failed:
            await self._write_verdict_label(ctx, review)

        await self._write_handoff(ctx, review, review_head_sha=head_sha or None)

        total_count = len(review.findings)
        findings = [f.description for f in review.findings]
        if review.post_failed:
            # No sova-review marker reached GitHub, so nothing there tells the merge gates this PR was reviewed
            # (or that it was told to revise). Reporting success would read as a completed review: fail the run
            # and keep the verdict in the handoff for the local fallback in /integrate-pr.
            log.error("reviewer.post_failed", issue=ctx.issue_number, pr=ctx.pr_number, findings=total_count)
            error = (
                f"Review of PR #{ctx.pr_number} could not be posted to GitHub after a retry; verdict kept in handoff"
            )
            return RoleResult(success=False, summary=error, error=error, findings=findings)
        log.info("reviewer.done", issue=ctx.issue_number, findings=total_count)

        return RoleResult(
            success=True,
            summary=f"Reviewed PR #{ctx.pr_number}: {total_count} findings",
            output_state=TaskState.IN_REVIEW,
            findings=findings,
        )

    async def _read_pr_diff(self, ctx: ExecutionContext, head_sha: str) -> tuple[str, list[str]]:
        """The PR's diff and changed files: GitHub's own, or local git's at ``head_sha`` when it is too large to serve.

        Both come from one source, also when GitHub refuses only the second read. Raises on every other failure.
        """
        try:
            diff = await get_pr_diff(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
            return diff, await get_pr_files(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
        except PRDiffTooLargeError as refusal:
            base = await get_pr_base_branch(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
            local = await read_local_pr_diff(ctx.project_dir, ctx.pr_number, base, head_sha)
            seen = {"pr": ctx.pr_number, "head_sha": head_sha, "base": base, "refusal": str(refusal)}
            if isinstance(local, LocalDiffUnreadable):
                log.warning("reviewer.local_diff_failed", **seen, failure=local.failure, reason=local.reason)
                raise RuntimeError(
                    f"GitHub refused the diff of PR #{ctx.pr_number} as too large and the local copy could not be "
                    f"read: {local.reason}"
                ) from refusal
            log.warning("reviewer.diff_read_from_local_git", **seen, files=len(local.files))
            return local.patch, local.files

    async def _resolve_task(self, ctx: ExecutionContext) -> Task | RoleResult:
        """Resolve the task under review, or the failed result that stops the run.

        A run with an issue reviews that issue, gated on its state. A run without
        one (address-pr handoff on a PR with no linked issue) reviews the PR itself.
        """
        if ctx.has_issue:
            task = await ctx.adapter.get_task(ctx.issue_number)
            if not self.validate_preconditions(task, force=ctx.force):
                if not await self._advance_to_review(ctx, task):
                    return RoleResult(
                        success=False,
                        summary=f"Issue #{ctx.issue_number} not in valid state for review",
                        error=f"Precondition failed: issue is in {task.state}, "
                        f"expected one of {', '.join(self.allowed_input_states)}",
                    )
                task.state = TaskState.IN_REVIEW
            return task
        if ctx.pr_number:
            return await self._task_from_pr(ctx)
        msg = "Issue-less review requires a PR number"
        return RoleResult(success=False, summary=msg, error=msg)

    async def _advance_to_review(self, ctx: ExecutionContext, task: Task) -> bool:
        """Move an issue that has an open PR but reads as not yet in review to IN_REVIEW.

        A PR opened outside the pipeline (an interactive ``/pr``, a hand-opened PR) leaves its issue in
        BACKLOG, TRIAGED, RESEARCHED or IN_PROGRESS, and a review of that PR is the next step, so the reviewer
        moves the issue instead of failing its own state gate. Only a state in ``IN_REVIEW_FROM`` moves:
        HUMAN_ONLY and NEEDS_SPEC are a person's call, ON_QA and DONE are past review. The PR must be open
        and its body must close or be part of this issue (``parse_issue_links()``, as
        ``mark_pr_issues_in_review()`` reads it), so a mistyped ``--pr`` cannot relabel an unrelated issue.
        Any failed lookup leaves the gate to refuse the run. Returns True once the issue is IN_REVIEW.
        """
        if task.state not in IN_REVIEW_FROM:
            return False
        try:
            error_msg, _ = await self._discover_pr(ctx)
            if error_msg:
                log.info("reviewer.pr_not_found", issue=ctx.issue_number, error=error_msg)
                return False
            _, body, pr_state = await get_pr_title_body_state(
                ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user
            )
            if pr_state != "OPEN":
                log.info("reviewer.pr_not_open", issue=ctx.issue_number, pr=ctx.pr_number, pr_state=pr_state)
                return False
            links = parse_issue_links(body or "")
        except Exception:  # noqa: BLE001 (any gh or parse failure leaves the state gate to refuse)
            log.warning("reviewer.pr_state_fetch_failed", issue=ctx.issue_number, pr=ctx.pr_number, exc_info=True)
            return False
        if ctx.issue_number not in (*links.closes, *links.part_of):
            log.info("reviewer.pr_does_not_link_issue", issue=ctx.issue_number, pr=ctx.pr_number)
            return False
        try:
            await ctx.adapter.transition_state(ctx.issue_number, TaskState.IN_REVIEW)
        except Exception:  # noqa: BLE001 (any adapter failure leaves the state gate to refuse the run)
            log.warning("reviewer.move_to_review_failed", issue=ctx.issue_number, pr=ctx.pr_number, exc_info=True)
            return False
        log.info("reviewer.moved_to_review", issue=ctx.issue_number, pr=ctx.pr_number, from_state=str(task.state))
        return True

    async def _task_from_pr(self, ctx: ExecutionContext) -> Task | RoleResult:
        """Build the review task from the PR title and body when the run has no issue.

        The PR's own state stands in for the issue precondition: a closed or
        merged PR is not reviewed unless forced. A failed fetch fails open with
        a placeholder title, since an unverifiable state is not a closed PR.
        """
        title, body, state = f"PR #{ctx.pr_number}", "", ""
        try:
            pr_title, body, state = await get_pr_title_body_state(
                ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user
            )
            title = pr_title or title
        except (RuntimeError, OSError):
            log.warning("reviewer.pr_text_fetch_failed", pr=ctx.pr_number, exc_info=True)
        if state and state != "OPEN" and not ctx.force:
            return RoleResult(
                success=False,
                summary=f"PR #{ctx.pr_number} not in valid state for review",
                error=f"Precondition failed: PR is {state}, expected OPEN",
            )
        return Task(id="", title=title, body=body, state=TaskState.IN_REVIEW)

    async def _discover_pr(self, ctx: ExecutionContext) -> tuple[str | None, str]:
        """Discover PR number and branch for the issue.

        Returns (error_msg, head_sha). error_msg is ``None`` on success (PR
        number and branch populated on *ctx*). head_sha is populated only when
        branch discovery incidentally fetched it (combined API call), sparing
        the caller a duplicate ``gh pr view`` round-trip; otherwise empty.
        """
        if not ctx.pr_number:
            log.info("reviewer.discovering_pr", issue=ctx.issue_number)
            pr_info = await find_pr_for_issue(
                ctx.issue_number,
                repo=ctx.repo,
                github_user=ctx.config.github_user,
            )
            if pr_info:
                ctx.pr_number = pr_info.number
                ctx.pr_url = pr_info.url
                if pr_info.branch and not ctx.branch_name:
                    ctx.branch_name = pr_info.branch
                log.info("reviewer.pr_discovered", pr=pr_info.number, branch=ctx.branch_name)
            else:
                return f"Issue #{ctx.issue_number} has no linked PR", ""

        if ctx.pr_number and not ctx.branch_name:
            try:
                branch, head_sha = await get_pr_branch_and_head_sha(
                    ctx.pr_number,
                    repo=ctx.repo,
                    github_user=ctx.config.github_user,
                )
                ctx.branch_name = branch
                return None, head_sha
            except (RuntimeError, OSError):
                log.warning("reviewer.branch_discovery_failed", exc_info=True)

        return None, ""

    async def _load_addressed_findings(self, ctx: ExecutionContext) -> list[dict]:
        """Load addressed external findings from the developer's handoff.

        Three sources (tried in order):
        1. File-based handoff for this issue (for an issue-less run, the newest
           handoff file whose ``pr_number`` is this PR)
        2. Resume run's DB handoff (when spawned with --resume)
        3. Recent developer TaskRuns for this issue (DB fallback, loops
           through up to 10 runs to skip address-review cycles that don't
           populate addressed_findings)
        """
        try:
            if ctx.has_issue:
                handoff = read_handoff_file(ctx.project_dir, issue=ctx.issue_number)
                handoffs = [handoff] if handoff else []
            else:
                # An issue-less handoff shares the legacy file with every other such run, and
                # the newest file may be another PR's, so select by PR rather than by recency.
                handoffs = [h for h in read_all_handoff_files(ctx.project_dir) if h.pr_number == ctx.pr_number]
            for handoff in handoffs:
                if handoff.details.get("addressed_findings"):
                    return handoff.details["addressed_findings"]
        except (OSError, ValueError):
            log.debug("reviewer.addressed_findings_file_failed", exc_info=True)

        if ctx.resume_run_id:
            try:
                from sova.ipc.handoff import read_handoff as read_db_handoff

                db_handoff = await read_db_handoff(ctx.resume_run_id)
                if db_handoff and db_handoff.addressed_findings:
                    log.info(
                        "reviewer.addressed_findings_from_resume",
                        run_id=ctx.resume_run_id,
                        count=len(db_handoff.addressed_findings),
                    )
                    return db_handoff.addressed_findings
            except (SQLAlchemyError, OSError, ValueError):
                log.debug("reviewer.addressed_findings_resume_failed", exc_info=True)

        issue = (ctx.issue_number or "").lstrip("#").strip()
        if not issue:
            return []
        try:
            from sqlalchemy import select

            async with await get_session() as session:
                stmt = (
                    select(TaskRun)
                    .where(
                        TaskRun.issue_number == issue,
                        TaskRun.role == "developer",
                        TaskRun.status.in_(["done", "failed", "interrupted", "stopped"]),
                        TaskRun.handoff_json.isnot(None),
                    )
                    .order_by(TaskRun.started_at.desc())
                    .limit(10)
                )
                result = await session.execute(stmt)
                for run_record in result.scalars():
                    if run_record.handoff_json:
                        findings = run_record.handoff_json.get("addressed_findings", [])
                        if findings:
                            log.info("reviewer.addressed_findings_from_db", run_id=run_record.id, count=len(findings))
                            return findings
        except (OSError, RuntimeError, SQLAlchemyError):
            log.debug("reviewer.addressed_findings_db_failed", exc_info=True)

        return []

    async def _run_review(
        self,
        ctx: ExecutionContext,
        task: Task,
        diff: str,
        files: list[str],
        addressed_findings: list[dict] | None = None,
        repo_context: str = "",
        result: ReviewResult | None = None,
        rereview: bool = False,
        head_sha: str = "",
    ) -> ReviewResult:
        """``run_review()`` with its spend added to ``ctx``, also when it is cancelled or fails part-way."""
        partial = result if result is not None else ReviewResult()
        spent_before = partial.total_cost
        try:
            return await run_review(
                ctx,
                task,
                diff,
                files,
                addressed_findings=addressed_findings,
                repo_context=repo_context,
                result=partial,
                rereview=rereview,
                head_sha=head_sha,
            )
        finally:
            ctx.add_cost(partial.total_cost - spent_before)

    async def _record_review_costs(self, ctx: ExecutionContext, review: ReviewResult) -> None:
        """Write a CostRecord per review call, labelled with the model that served it (issue #1403).

        ReviewerRole bypasses WorkflowEngine, whose step records are the only other writer, so without
        this a review's model, tokens and cost appeared nowhere but the log. Linked to ``ctx.task_run_id``
        (the dashboard's row, or the one dispatch() opens for a terminal run). Non-fatal: a failed write
        must not lose the review itself.
        """
        for llm_result in review.llm_results:
            await self._record_call_cost(ctx, llm_result)

    async def _record_call_cost(
        self, ctx: ExecutionContext, llm_result: LLMResult, *, reason: str | None = None
    ) -> None:
        """Write one review-phase CostRecord for *llm_result*, linked like every other review call. Non-fatal."""
        from sova.llm.cost import record_cost

        try:
            await record_cost(
                llm_result,
                phase="review",
                issue=ctx.issue_number,
                task_run_id=ctx.task_run_id,
                model_selection_reason=reason,
                project_dir=ctx.project_dir,
            )
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("reviewer.cost_record_failed", model=llm_result.model, exc_info=True)

    async def _clear_current_step(self, ctx: ExecutionContext) -> None:
        """Clear the current_step sentinel on the TaskRun.

        ReviewerRole bypasses WorkflowEngine so _adopt_task_run() is never
        called. This leaves current_step="agent" permanently. Clear it here
        so the DB record accurately reflects that the reviewer has finished.
        """
        try:
            async with await get_session() as session:
                async with session.begin():
                    task_run = await session.get(TaskRun, ctx.task_run_id)
                    if task_run:
                        task_run.current_step = None
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("reviewer.clear_step_failed", exc_info=True)

    async def _post_review(
        self, ctx: ExecutionContext, review: ReviewResult, diff: str, *, sha: str | None = None
    ) -> bool:
        """Post the review, retrying the whole fallback chain once after ``_POST_RETRY_DELAY_SECONDS``.

        A transient GitHub outage that fails every method on the first pass gets one more chance
        without stalling the pipeline. Returns False only when both passes failed.
        """
        started_at = datetime.now(timezone.utc)
        if await self._post_review_once(ctx, review, diff, sha=sha):
            return True
        log.warning("reviewer.post_retry", pr=ctx.pr_number, delay=_POST_RETRY_DELAY_SECONDS)
        await asyncio.sleep(_POST_RETRY_DELAY_SECONDS)
        # A post that landed server-side but failed client-side (a gh timeout after the write) must not
        # be posted twice: that would duplicate the review, its inline comments and its marker.
        if await self._marker_posted_since(ctx, sha, started_at):
            log.info("reviewer.post_landed_before_retry", pr=ctx.pr_number)
            return True
        return await self._post_review_once(ctx, review, diff, sha=sha)

    async def _read_review_history(self, ctx: ExecutionContext) -> tuple[list[dict], str] | None:
        """The PR's review history (``PRReviewData.review_history``) and the login SOVA posts as, or None.

        Raises the read's own errors (RuntimeError, OSError, ValueError, KeyError) for the caller to fail open on.
        """
        from sova.git.pr import get_pr_review_data
        from sova.utils.gh import get_active_gh_user

        data = (await get_pr_review_data([ctx.pr_number], repo=ctx.repo, github_user=ctx.config.github_user)).get(
            ctx.pr_number
        )
        trusted_login = ctx.config.github_user or await get_active_gh_user() or ""
        if data is None or not trusted_login:
            return None
        return data.review_history, trusted_login

    async def _review_history(self, ctx: ExecutionContext) -> dict | None:
        """Return the PR's parsed SOVA review history (``parse_review_history()``), or None when unreadable.

        Raises the read's own errors (RuntimeError, OSError, ValueError, KeyError) for the caller to fail open on.
        """
        from sova.work.verdict import parse_review_history

        read = await self._read_review_history(ctx)
        return None if read is None else parse_review_history(read[0], trusted_login=read[1])

    async def _load_settled_or_waiting_findings(self, ctx: ExecutionContext, head_sha: str) -> list[dict]:
        """The findings a re-review must not raise again: those SOVA's earlier address cycles on this PR declined
        (``declined_findings()``), and those the newest one left for the operator (``waiting_findings``).

        A declined entry is marked ``declined`` and carries ``closes_issue`` (:meth:`_pr_closes_issue`), which decides
        whether a declined acceptance criterion may still be reported; one left for the operator is marked
        ``waiting``, its ``reason`` being the question asked. One with no review thread is left out once the PR has
        moved off the commit its summary names: nothing else holds the PR for it then, so silence would let it merge
        undecided. [] for a PR with no number or an unreadable history, so the review runs as it did before.
        """
        if not ctx.pr_number:
            return []
        from sova.work.state import names_commit
        from sova.work.verdict import declined_findings, parse_review_history

        try:
            read = await self._read_review_history(ctx)
        except (RuntimeError, OSError, ValueError, KeyError):
            log.warning("reviewer.earlier_decisions_failed", pr=ctx.pr_number, exc_info=True)
            return []
        if read is None:
            return []
        declined = declined_findings(read[0], trusted_login=read[1])
        history = parse_review_history(read[0], trusted_login=read[1])
        on_head = names_commit(history["waiting_sha"], head_sha)
        waiting = [
            {"description": f["finding"], "reason": f["question"], "waiting": True}
            for f in history["waiting_findings"]
            if on_head or f["thread_ids"]
        ]
        if waiting:
            log.info("reviewer.waiting_findings_loaded", pr=ctx.pr_number, count=len(waiting))
        if not declined:
            return waiting
        closes = await self._pr_closes_issue(ctx)
        log.info("reviewer.declined_findings_loaded", pr=ctx.pr_number, count=len(declined), closes_issue=closes)
        return [*({**finding, "declined": True, "closes_issue": closes} for finding in declined), *waiting]

    async def _pr_closes_issue(self, ctx: ExecutionContext) -> bool:
        """True unless the PR body was read and does not close the issue under review (a "Part of" PR).

        Merging a PR that closes its issue closes it with any unmet criterion, so that criterion stays reportable
        even when an address cycle declined it; an unreadable body counts as closing for the same reason.
        """
        if not ctx.has_issue:
            return False
        try:
            _, body, _ = await get_pr_title_body_state(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
        except Exception:  # noqa: BLE001 (an unread body keeps an unmet criterion reportable, as before)
            log.warning("reviewer.pr_body_fetch_failed", pr=ctx.pr_number, exc_info=True)
            return True
        return ctx.issue_number in parse_issue_links(body or "").closes

    async def _is_rereview(self, ctx: ExecutionContext, addressed: list[dict]) -> bool:
        """True when a fix cycle already ran on this PR, so this review is a later round.

        The PR's own ``sova-addressed`` markers decide it: they are what the address-review budget counts.
        Only when that history cannot be read does the fix step's handoff decide, since its DB fallback
        is keyed by issue and can carry findings from an earlier PR for the same issue.
        """
        if not ctx.pr_number:
            return bool(addressed)
        try:
            marker = await self._review_history(ctx)
        except (RuntimeError, OSError, ValueError, KeyError):
            log.warning("reviewer.rereview_check_failed", pr=ctx.pr_number, exc_info=True)
            marker = None
        if marker is None:
            return bool(addressed)
        # A pre-push summary of a partly reviewed diff names no commit: the PR has had no full review yet.
        return marker["address_cycles"] > marker.get("pre_push_cycles", 0) or bool(marker.get("last_review_sha"))

    async def _previous_review_sha(self, ctx: ExecutionContext) -> str | None:
        """The commit the newest finished round reviewed (a verdict or pre-push summary marker); None if unknown."""
        try:
            marker = await self._review_history(ctx)
        except (RuntimeError, OSError, ValueError, KeyError):
            log.warning("reviewer.previous_review_sha_failed", pr=ctx.pr_number, exc_info=True)
            return None
        return (marker or {}).get("last_review_sha") or None

    async def _lower_unchanged(self, ctx: ExecutionContext, review: ReviewResult, head_sha: str) -> None:
        """Record a re-review's blocking findings on code unchanged since the previous round as advisory (#1736)."""
        previous = await self._previous_review_sha(ctx)
        if previous and head_sha:
            changes = await compare_pr_patches(ctx.working_dir, f"origin/{ctx.base_branch}", previous, head_sha)
        else:
            changes = PatchUnreadable("the previously reviewed commit is unknown")
        lowered = lower_unchanged_findings(
            review.findings,
            changes,
            revise_at=ctx.config.review.revise_severity,
            block_at=ctx.config.review.block_severity,
        )
        log.info("reviewer.unchanged_findings_lowered", pr=ctx.pr_number, count=lowered)

    async def _final_pass_due(self, ctx: ExecutionContext, review: ReviewResult) -> bool:
        """True when review.final_fix_pass sends this posted approval's advisory findings to one address cycle.

        Only a posted, complete approval with fixable advisory findings qualifies, on a PR whose one final pass
        has not run and whose address-review budget has a cycle to spare, as ``resolve_next_action()`` decides it:
        a pass on the last cycle would leave the approved PR exhausted instead. An unreadable history runs none.
        """
        if not ctx.config.review.final_fix_pass or review.post_failed or review.unreviewed_files:
            return False
        if review.blocking(ctx.config.review.revise_severity) or not review.fixable:
            return False
        try:
            marker = await self._review_history(ctx)
        except (RuntimeError, OSError, ValueError, KeyError):
            log.warning("reviewer.final_pass_check_failed", pr=ctx.pr_number, exc_info=True)
            return False
        if marker is None or marker["final_pass_used"]:
            return False
        cap = ctx.config.pipeline.max_address_review_cycles
        return cap <= 0 or marker["address_cycles"] + 1 < cap

    async def _marker_posted_since(self, ctx: ExecutionContext, sha: str | None, since: datetime) -> bool:
        """True when GitHub already holds this run's ``sova-review`` marker for ``sha``, posted after ``since``.

        Fail-open to False: an unreadable history means the retry goes ahead, as it would have anyway.
        """
        if not sha:
            return False
        try:
            marker = await self._review_history(ctx)
            if marker is None:
                return False
            reviewed_at = marker["reviewed_at"]
            return bool(
                marker["has_sova_review"]
                and marker["verdict"] != "addressed"
                and reviewed_at
                and marker["review_head_sha"]
                and (marker["review_head_sha"].startswith(sha) or sha.startswith(marker["review_head_sha"]))
                # A short slack for clock skew between GitHub and this machine; an older review of the
                # same head is not this run's post.
                and datetime.fromisoformat(reviewed_at) >= since - timedelta(seconds=30)
            )
        except (RuntimeError, OSError, ValueError, KeyError):
            log.warning("reviewer.marker_check_failed", pr=ctx.pr_number, exc_info=True)
            return False

    async def _post_review_once(
        self, ctx: ExecutionContext, review: ReviewResult, diff: str, *, sha: str | None = None
    ) -> bool:
        """Post review findings as inline PR review comments, with fallback.

        ``sha`` is the reviewed PR head commit, embedded in the machine-readable
        marker so the verdict can be anchored to the commit it reviewed.

        Returns True if the review was posted successfully via any method,
        False if all posting attempts failed. Never raises: callers must check
        the return value and set ``review.post_failed`` accordingly so the
        handoff can signal the failure without triggering spurious address-review
        pipeline cycles.
        """
        revise_at = ctx.config.review.revise_severity
        block_at = ctx.config.review.block_severity

        diff_lines = parse_diff_lines(diff)
        inline_comments, body_only = _build_review_comments(review.blocking(revise_at), diff_lines)
        inline_comment_keys = {(c["path"], c["line"]) for c in inline_comments}

        body = _format_review_body(
            review.findings,
            review.summary,
            sha,
            revise_at=revise_at,
            block_at=block_at,
            inline_comment_keys=inline_comment_keys,
            rerun_pending=review.rerun_pending,
        )
        # Rebuild without the inline-comment collapse: the adapter retries body-only
        # internally (without raising) when GitHub rejects the inline comments, so
        # the uncollapsed text must be threaded down rather than relying on an
        # exception from post_pr_review to trigger a second, separate attempt here.
        fallback_body = _format_review_body(
            review.findings,
            review.summary,
            sha,
            revise_at=revise_at,
            block_at=block_at,
            rerun_pending=review.rerun_pending,
        )

        try:
            posted = await ctx.adapter.post_pr_review(
                ctx.pr_number,
                body=body,
                event="COMMENT",
                comments=inline_comments,
                fallback_body=fallback_body,
            )
            if posted is False:
                # The egress filter refused it, and the comment fallback would drop the same text without saying so.
                log.warning("reviewer.review_blocked_by_egress", pr=ctx.pr_number)
                return False
            log.info("reviewer.posted_review", inline=len(inline_comments), body_only=len(body_only))
            return True
        except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
            if inline_comments:
                log.warning("reviewer.inline_review_failed", exc_info=True)
                try:
                    await ctx.adapter.post_pr_review(
                        ctx.pr_number,
                        body=fallback_body,
                        event="COMMENT",
                        comments=[],
                    )
                    log.info("reviewer.posted_review_body_only", finding_count=len(review.findings))
                    return True
                except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
                    log.warning("reviewer.body_only_review_failed", exc_info=True)
            else:
                log.warning("reviewer.review_api_failed", exc_info=True)

        fallback = _format_findings_comment(
            review.findings,
            review.summary,
            sha,
            revise_at=revise_at,
            block_at=block_at,
            rerun_pending=review.rerun_pending,
        )
        try:
            if await ctx.adapter.post_pr_comment(ctx.pr_number, fallback) is False:
                log.warning("reviewer.review_blocked_by_egress", pr=ctx.pr_number)
                return False
            log.info("reviewer.posted_comment_fallback", finding_count=len(review.findings))
            return True
        except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
            log.warning(
                "reviewer.all_posting_attempts_failed",
                pr=ctx.pr_number,
                issue=ctx.issue_number,
                exc_info=True,
            )
            return False

    async def _gather_repo_context(self, ctx: ExecutionContext, files: list[str]) -> str:
        """Optionally gather extra repository context via a read-only Codex sub-call.

        Gated by ``review.repo_context_agent`` (default off). This never
        replaces the diff-based analysis: its output is untrusted context
        folded into the existing review prompt, not a source of findings or
        a verdict on its own. The sub-call gets no GitHub token and no
        database access: its environment is built from
        ``_REPO_CONTEXT_ENV_ALLOWLIST``, not by stripping entries out of the
        reviewer's own trusted ``gh_env``.

        The returned text is capped at ``review.repo_context_max_chars``
        (default 8000), passed to a dedicated ``CodexStreamParser`` instance
        so this feature's budget cannot be silently shrunk by a future
        tightening of ``codex.py``'s unrelated terminal-display cap
        (``_MAX_CONTENT_CHARS``, 2000, still the default for every other
        parser instance). A ``"... [context truncated]"`` marker is appended
        whenever ``llm_result.truncated`` reports the cap was actually hit.
        That flag is derived from the *raw* agent-message length the parser
        saw, not from ``len(text)`` against the cap: redaction can shrink the
        rendered text below the cap even when the original message was
        truncated (a secret-dense or whitespace-free message), which a
        length check on the rendered text would miss.

        Returns "" (review proceeds diff-only) when the feature is
        disabled, the ``codex`` binary is unavailable, the run's budget is
        already exhausted, or the sub-call fails,
        times out, errors, or produces no text.

        Deliberately not gated on ``codex.allow_unenforced_budget``: that flag
        governs whether ``CodexRuntime.spawn()`` accepts a *requested but
        unenforceable* budget cap (``max_budget_usd is not None``). This
        sub-call bypasses ``CodexRuntime.spawn()`` entirely (a direct
        ``run_shell()`` call below) and requests no cap at all, so by
        ``CodexRuntime``'s own rule it needs no opt-in, matching an ordinary
        unbudgeted spawn. Gating it on that flag anyway previously disabled an
        explicitly-enabled feature (``review.repo_context_agent = true``) for
        any project that had no reason to ever touch a pipeline-only setting.
        The ``cost_source == UNKNOWN`` warning below remains the traceability
        mechanism for this sub-call's spend when its model has no price entry.
        """
        if not ctx.config.review.repo_context_agent:
            return ""
        if shutil.which("codex") is None:
            log.info("reviewer.repo_context_codex_unavailable")
            return ""
        # This sub-call bypasses CodexRuntime.spawn() and its exhausted-budget refusal, and its estimated cost now
        # counts toward the run: with nothing left to spend it is skipped (the review proceeds diff-only).
        if ctx.config.agent.max_budget - ctx.cost_usd <= 0:
            log.info("reviewer.repo_context_budget_exhausted", cost_usd=str(ctx.cost_usd))
            return ""

        # Deliberately does NOT union in ``ctx.config.agent.env_passthrough``:
        # that list is a user-editable config field whose documented purpose
        # is Claude-routing variables (CLAUDE_CODE_USE_VERTEX etc), none of
        # which Codex reads. Unioning it in would let a project that lists
        # GH_TOKEN/SOVA_DATABASE_URL there (nothing stops that; the field
        # has no allowed-name restriction) hand a write-capable GitHub token
        # or DB connection string to this sub-call's untrusted, potentially
        # attacker-authored (fork-PR) read-only sandbox, which is exactly
        # the hole _REPO_CONTEXT_ENV_ALLOWLIST exists to close.
        env = {name: os.environ[name] for name in _REPO_CONTEXT_ENV_ALLOWLIST if name in os.environ}
        codex_api_key = _resolve_codex_api_key()
        if codex_api_key:
            env["CODEX_API_KEY"] = codex_api_key

        file_list = "\n".join(f"- {f}" for f in files[:_REPO_CONTEXT_MAX_FILES])
        prompt = (
            "You are gathering read-only background context for a code review. "
            "Do not modify any files. Inspect the repository and summarize any "
            "context relevant to reviewing changes to these files (related "
            "modules, conventions, call sites, existing tests):\n"
            f"{file_list}"
        )

        args = _codex_exec_args(prompt, model=ctx.config.codex.model, sandbox="read-only")

        try:
            result = await run_shell(
                *args,
                cwd=ctx.working_dir or ctx.project_dir,
                env=env,
                timeout=ctx.config.review.repo_context_timeout,
            )
        except OSError:
            log.warning("reviewer.repo_context_spawn_failed", exc_info=True)
            return ""

        if result.timed_out:
            log.info("reviewer.repo_context_timed_out")
            return ""

        await warm_codex_pricing(ctx.config.codex)
        parser = build_codex_parser(ctx.config.codex, max_content_chars=ctx.config.review.repo_context_max_chars)
        text = ""
        llm_result: LLMResult | None = None
        for line in result.stdout.splitlines():
            event = parser.parse_line(line)
            if event is not None and event.type == "result" and event.result is not None:
                if event.result.stop_reason == "error":
                    text = ""
                    llm_result = None
                else:
                    text = event.text
                    # Accumulate rather than replace: CodexStreamParser lifts
                    # its terminal latch between turns (_reset_for_turn), so
                    # a multi-turn stream reports each turn's own usage, and
                    # a later turn's result must add to the running total
                    # instead of discarding an earlier turn's tokens. Mirrors
                    # the same hazard's fix in agent_dispatch._run_agent_process
                    # and _parse_runtime_stream_line's running totals.
                    llm_result = accumulate_llm_result(llm_result, event.result)

        # Attributed before the empty-text check below: a turn can complete
        # successfully (and be billed) while producing an empty or
        # fully-redacted-away agent message, and those tokens must not be
        # silently dropped from the run's accounting just because the text
        # ended up unusable.
        if llm_result is not None and (llm_result.input_tokens or llm_result.output_tokens):
            ctx.add_usage(llm_result)
            # The run total already counts it through ctx; this record puts it in the per-model and
            # per-phase breakdowns, which sum CostRecord rows only.
            await self._record_call_cost(ctx, llm_result, reason="review repo context")
            log.info(
                "reviewer.repo_context_usage",
                input_tokens=llm_result.input_tokens,
                output_tokens=llm_result.output_tokens,
            )
            # A metered spawn's result carries an ESTIMATED dollar cost
            # (CodexStreamParser prices it from LiteLLM's table), which
            # add_usage() above adds to ctx.cost_usd, so both budget guards
            # (agent.max_budget, the per-issue spend gate) see it. A declared
            # codex.billing_mode = "subscription" run has no incremental
            # dollar cost to hide. Only a metered run on a model with no price
            # entry is UNKNOWN: its $0 is invisible to every dollar guard, so
            # it is logged distinctly, keeping an unbudgeted run traceable
            # from the run log rather than silently unbounded.
            if llm_result.cost_source == CostSource.UNKNOWN:
                log.warning(
                    "reviewer.repo_context_cost_unbudgeted",
                    input_tokens=llm_result.input_tokens,
                    output_tokens=llm_result.output_tokens,
                )

        if result.returncode != 0 or not text:
            if result.returncode != 0:
                log.warning(
                    "reviewer.repo_context_nonzero_exit",
                    returncode=result.returncode,
                    stderr=result.stderr[:200],
                )
            else:
                log.info("reviewer.repo_context_empty", returncode=result.returncode)
            return ""

        if llm_result is not None and llm_result.truncated:
            text += "\n[context truncated]"
        return text

    def _append_review_rationale(self, ctx: ExecutionContext, review: ReviewResult) -> None:
        """Append review rationale to spec for findings with severity >= 5."""
        if not ctx.has_issue:
            return
        try:
            from sova.core.steps._spec_helpers import SECTION_REVIEW_RATIONALE, append_spec_section

            significant = [f for f in review.findings if f.severity >= _SEVERITY_HIGH]
            if not significant:
                return

            lines: list[str] = []
            for f in sorted(significant, key=lambda x: x.severity, reverse=True):
                loc = f"{f.file}:{f.line}" if f.line else f.file
                label = _severity_label(f.severity)
                lines.append(f"- [{label}] [{f.category}] `{loc}`: {f.description}")
                if f.suggestion:
                    lines.append(f"  Fix: {f.suggestion}")

            project_dir = ctx.working_dir or ctx.project_dir
            append_spec_section(ctx.issue_number, SECTION_REVIEW_RATIONALE, "\n".join(lines), project_dir)
        except (OSError, ValueError):
            log.warning("reviewer.review_rationale_failed", exc_info=True)

    async def _write_verdict_label(self, ctx: ExecutionContext, review: ReviewResult) -> None:
        """Write a sova:{verdict} label to the issue for cross-machine visibility.

        Adds the current verdict, then removes any other sova:* verdict label
        (idempotent). Added first so a failed add (both adapters raise) leaves
        the previous verdict in place rather than no verdict label at all.
        Non-fatal: if the label write fails, the GitHub review marker
        resolve_sova_verdict() reads remains the source of truth.

        Derives the verdict from ``review.verdict_findings`` (excluding
        protected-path) rather than from ``review.blocking()``: both
        ``verdict_from_severities()`` and ``blocking()`` already apply the
        same ``revise_severity`` threshold with the same clamping, so
        pre-filtering to blocking findings here would just re-apply the
        threshold a second time for no behavioral difference. Protected-path
        or advisory-only reviews (every actionable finding below
        ``revise_severity``) write ``sova:approved`` instead of
        ``sova:revise``, preventing spurious address-review routing. The
        incomplete-review cap is the one non-actionable finding that does
        count: a partly reviewed diff must never read ``sova:approved``.
        """
        label = _sova_verdict_label_name(
            review.verdict_findings,
            revise_at=ctx.config.review.revise_severity,
            block_at=ctx.config.review.block_severity,
        )
        issue = ctx.issue_number
        if not issue:
            return
        try:
            await ctx.adapter.add_label(issue, label)
            for old_label in set(_VERDICT_TO_LABEL.values()) - {label}:
                await ctx.adapter.remove_label(issue, old_label)
            log.info("reviewer.verdict_label_written", issue=issue, label=label)
        except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
            log.warning("reviewer.verdict_label_failed", issue=issue, label=label, exc_info=True)

    async def _incomplete_before(self, ctx: ExecutionContext, head_sha: str | None) -> bool:
        """True when an earlier review of this PR was also left incomplete at *head_sha*.

        An incomplete review re-runs itself once per head; a second gap at the same head is likely
        deterministic (the same chunk blocked again), so it must not loop. Fails closed to True (no
        automatic re-run) when the head is unknown or the history cannot be read.
        """
        if not head_sha or not ctx.pr_number:
            return True
        try:
            from sqlalchemy import select

            async with await get_session(project_dir=ctx.project_dir) as session:
                stmt = select(TaskRun.handoff_json).where(
                    TaskRun.role == "reviewer",
                    TaskRun.pr_number == ctx.pr_number,
                    TaskRun.handoff_json.isnot(None),
                )
                if ctx.task_run_id:
                    stmt = stmt.where(TaskRun.id != ctx.task_run_id)
                handoffs = (await session.execute(stmt)).scalars().all()
        except (OSError, SQLAlchemyError):
            log.warning("reviewer.incomplete_history_failed", pr=ctx.pr_number, exc_info=True)
            return True
        for handoff in handoffs:
            if not isinstance(handoff, dict):
                continue
            # The subprocess writes the AgentHandoff shape (fields under "metadata"); the dashboard's
            # backstop writes the handoff file's details, which carry them at the top level.
            meta = handoff.get("metadata") if isinstance(handoff.get("metadata"), dict) else handoff
            if meta.get("review_head_sha") != head_sha:
                continue
            if meta.get("review_incomplete") or handoff.get("next_action") == "review_incomplete":
                return True
        return False

    async def _write_handoff(
        self, ctx: ExecutionContext, review: ReviewResult, *, review_head_sha: str | None = None
    ) -> None:
        """Write both DB-backed and file-based handoffs.

        When ``review.post_failed`` is True (all posting attempts failed), the
        handoff uses ``next_action="review_post_failed"`` and surfaces a manual
        Re-run Review action with ``auto_execute=False``. This prevents
        ``_process_auto_handoff()`` from spawning a spurious address-review
        cycle: no ``sova-review`` marker was ever posted, so
        ``resolve_sova_verdict()`` correctly reports no review at all rather
        than inventing one.

        ``review_head_sha`` is the PR head commit this review was performed
        against, recorded in handoff metadata so the verdict can be anchored
        to the reviewed commit rather than a timestamp.
        """
        findings_data = review.actionable_dicts()
        # Derived from the full verdict_findings list rather than the revise_severity-filtered `blocking`:
        # verdict_from_severities() applies that threshold itself, so the two never disagree.
        verdict = _verdict_label(
            review.verdict_findings,
            revise_at=ctx.config.review.revise_severity,
            block_at=ctx.config.review.block_severity,
        ).lower()
        metadata = {
            "finding_summary": _build_finding_summary(review),
            "review_head_sha": review_head_sha,
            "verdict": verdict,
            "review_incomplete": bool(review.unreviewed_files),
        }

        build = _post_failed_handoffs if review.post_failed else _review_handoffs
        agent_handoff, dashboard_handoff = build(ctx, review, findings_data, metadata)

        if ctx.task_run_id:
            try:
                await write_handoff(ctx.task_run_id, agent_handoff)
            except (SQLAlchemyError, OSError):
                log.warning("reviewer.handoff_db_failed", exc_info=True)

        try:
            write_handoff_file(ctx.project_dir, dashboard_handoff)
        except (OSError, ValueError):
            log.warning("reviewer.handoff_file_failed", exc_info=True)


def _verdict_details(metadata: dict) -> dict:
    """The verdict and the head it was reached on, for the handoff file's ``details``.

    ``/integrate-pr`` reads these as its local fallback when GitHub carries no ``sova-review`` marker for the head.
    """
    return {"verdict": metadata["verdict"], "review_head_sha": metadata["review_head_sha"]}


def _post_failed_handoffs(
    ctx: ExecutionContext, review: ReviewResult, findings_data: list[dict], metadata: dict
) -> tuple[AgentHandoff, DashboardHandoff]:
    """Handoffs for a review that could not be posted: a manual Re-run Review, never an address cycle."""
    next_action = "review_post_failed"
    summary = "Review completed but could not be posted to GitHub. Re-run the reviewer to retry posting."
    agent_handoff = AgentHandoff(
        role="reviewer",
        phase="review",
        summary=summary,
        key_decisions=[],
        next_action=next_action,
        pending_findings=findings_data,
        metadata=metadata,
        pr_number=ctx.pr_number,
        branch_name=ctx.branch_name,
    )
    dashboard_handoff = DashboardHandoff(
        source="reviewer",
        status="awaiting_action",
        issue=ctx.issue_number,
        pr_number=ctx.pr_number,
        branch=ctx.branch_name,
        summary=summary,
        details={
            "next_action": next_action,
            "cost_usd": str(review.total_cost),
            "pending_findings": findings_data,
            **_verdict_details(metadata),
        },
        next_actions=[_rerun_review_action(ctx, "Retry posting the review to GitHub")],
    )
    log.warning(
        "reviewer.post_failed_handoff_written",
        pr=ctx.pr_number,
        issue=ctx.issue_number,
        finding_count=len(review.actionable),
    )
    return agent_handoff, dashboard_handoff


def _review_handoffs(
    ctx: ExecutionContext, review: ReviewResult, findings_data: list[dict], metadata: dict
) -> tuple[AgentHandoff, DashboardHandoff]:
    """Handoffs for a posted review, routed by what the verdict needs next."""
    blocking = review.blocking(ctx.config.review.revise_severity)
    next_action = _review_next_action(review, blocking)

    agent_handoff = AgentHandoff(
        role="reviewer",
        phase="review",
        summary=review.summary,
        key_decisions=[],
        next_action=next_action,
        pending_findings=findings_data,
        metadata=metadata,
        pr_number=ctx.pr_number,
        branch_name=ctx.branch_name,
    )
    dashboard_handoff = DashboardHandoff(
        source="reviewer",
        status="awaiting_action",
        issue=ctx.issue_number,
        pr_number=ctx.pr_number,
        branch=ctx.branch_name,
        summary=f"{len(review.findings)} findings ({len(blocking)} blocking)",
        details={
            "next_action": next_action,
            "cost_usd": str(review.total_cost),
            "pending_findings": findings_data,
            **_verdict_details(metadata),
        },
        next_actions=[_review_next_handoff_action(ctx, review, next_action, blocking)],
    )
    return agent_handoff, dashboard_handoff


def _review_next_action(review: ReviewResult, blocking: list[ReviewFinding]) -> str:
    """The handoff ``next_action`` for a posted review.

    A review gap that will be re-run (``ReviewResult.rerun_pending``) comes first: a fix cycle started on
    half a review spends budget and leaves the unreviewed files to surface as new findings a round later.
    Otherwise blocking findings come first, then a gap.
    """
    if review.rerun_pending:
        return "review_incomplete"
    if blocking:
        return "address_review"
    if review.unreviewed_files:
        return "review_incomplete"
    if review.findings and not review.actionable:
        return "needs_human_review"
    if review.final_pass:
        return "address_review"
    return "approve"


def _rerun_review_action(ctx: ExecutionContext, description: str, *, auto: bool = False) -> HandoffAction:
    """A Re-run Review action, manual unless *auto*.

    Only the first gap at a head is *auto* (``ReviewerRole._incomplete_before``), so a deterministic
    failure cannot loop.
    """
    return HandoffAction(
        id="rerun_review",
        label="Re-run Review",
        description=description,
        style="neutral",
        mode="agent",
        command="",
        args={"issue": ctx.issue_number, "pr": ctx.pr_number, "role": "reviewer"},
        auto_execute=auto,
    )


def _review_next_handoff_action(
    ctx: ExecutionContext, review: ReviewResult, next_action: str, blocking: list[ReviewFinding]
) -> HandoffAction:
    """The dashboard action offered for *next_action* (see ``_review_next_action``)."""
    if next_action == "address_review":
        description = (
            f"Fix {len(blocking)} blocking findings"
            if blocking
            else f"Final fix pass: fix {len(review.fixable)} advisory findings"
        )
        return HandoffAction(
            id="address_review",
            label="Address Review",
            description=description,
            style="approve",
            mode="agent",
            command="",
            args={"issue": ctx.issue_number, "pr": ctx.pr_number, "role": "developer"},
            auto_execute=ctx.config.pipeline.auto_address_review,
        )
    if next_action == "review_incomplete":
        # An address-review run cannot fix an unreviewed chunk and would spend one of
        # pipeline.max_address_review_cycles, so offer a manual re-review instead.
        return _rerun_review_action(
            ctx,
            f"{len(review.unreviewed_files)} file(s) were not reviewed: re-run the review",
            auto=review.rerun_pending,
        )
    if next_action == "needs_human_review":
        return HandoffAction(
            id="integrate",
            label="Integrate PR",
            description="Code review passed. Protected paths touched: human approval required.",
            style="approve",
            mode="claude-command",
            command=f"/integrate-pr {ctx.pr_number}",
            args={"issue": ctx.issue_number, "pr": ctx.pr_number},
            auto_execute=False,
        )
    return HandoffAction(
        id="integrate",
        label="Integrate PR",
        description="No blocking findings: rebase, merge, cleanup, and learn",
        style="approve",
        mode="claude-command",
        command=f"/integrate-pr {ctx.pr_number}",
        args={"issue": ctx.issue_number, "pr": ctx.pr_number},
    )
