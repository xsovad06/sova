"""Step: Refresh PR body. Regenerate the PR description after address-review changes the diff."""

from __future__ import annotations

import asyncio
import re

from sova.core.context import ExecutionContext
from sova.core.steps._failure_evidence import FAILURE_EVIDENCE_HEADING
from sova.core.steps._pr_body import (
    _ISSUE_SECTION_HEADING,
    GENERATED_SECTIONS,
    _neutralize_inline_closing_keyword,
    apply_sections,
    classify_sections,
    compose_run_body,
    generate_pr_body_text,
    record_section_hashes,
    split_sections,
    split_title_tail,
    strip_closing_lines,
    title_from_branch,
)
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git.pr import get_pr_body, update_pr_body
from sova.llm.client import invoke
from sova.utils.gh import linkable_prose, parse_issue_links
from sova.utils.logging import get_logger
from sova.utils.markdown import close_unterminated_fence, extract_section, strip_preamble
from sova.utils.retry import retry_async
from sova.utils.shell import run

log = get_logger(component="step.refresh_pr_body")

# The gate's reads of the refreshed body: one retry, so a single transient gh failure does not pause the run.
_READ_BACK_ATTEMPTS = 2


def _normalize_body(body: str) -> str:
    """A PR body as compared after a round trip: GitHub may return CRLF line endings and trim the ends."""
    return body.replace("\r\n", "\n").strip()


class RefreshPrBodyStep(BaseStep):
    name = "refresh_pr_body"

    def __init__(self) -> None:
        # The body execute() last wrote to the PR, None when the refresh was skipped (the gate's artefact).
        self._written_body: str | None = None

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.refresh_pr_body", pr=ctx.pr_number)
        self._written_body = None

        if not ctx.pr_number:
            return StepResult(success=True, summary="No PR to refresh")

        # Read the body and decide what may be replaced first: when nothing may, the diff
        # collection and the LLM call below would be paid for nothing. The sections composed by
        # code need neither, so they are still applied.
        current_body = await self._read_body(ctx)
        if current_body is None:
            return StepResult(success=True, summary="PR body refresh skipped (non-fatal): could not read PR body")
        mismatch = self._mismatch_result(ctx, current_body)
        if mismatch:
            return mismatch
        if not classify_sections(current_body).refreshable:
            return await self._write_sections(ctx, current_body, self._build_sections(ctx, ""))

        task_title, issue_body = await self._resolve_task(ctx)

        diffs = await self._collect_diff(ctx)
        if diffs is None:
            return StepResult(success=True, summary="PR body refresh skipped: could not collect the branch diff")
        commit_log, diff_stat, full_diff = diffs

        try:
            result = await generate_pr_body_text(
                ctx,
                invoke,
                task_title=task_title,
                issue_body=issue_body,
                commit_log=commit_log,
                diff_stat=diff_stat,
                full_diff=full_diff,
                diff_succeeded=True,
                request_title=False,
            )
        except Exception as exc:  # noqa: BLE001 (advisory step; a provider or guard failure must not abort the round)
            log.warning("step.refresh_pr_body.llm_failed", pr=ctx.pr_number, exc_info=True)
            return StepResult(success=True, summary=f"PR body refresh skipped (non-fatal): {exc}")

        ctx.add_usage(result)
        # This step only refreshes the PR body, never the title: the prompt
        # asks for no title (request_title=False), but a title block the model
        # emits anyway is stripped so it cannot leak into the sections below.
        llm_text, _title_candidate = split_title_tail(result.text)
        sections = self._build_sections(ctx, llm_text)
        if not sections:
            log.warning("step.refresh_pr_body.no_sections", pr=ctx.pr_number)
            return StepResult(success=True, summary="PR body refresh skipped: LLM output had no sections")

        # The call can take minutes, so every check runs again on the body as it is now: an edit made meanwhile is kept.
        current_body = await self._read_body(ctx)
        if current_body is None:
            return StepResult(
                success=True, summary="PR body refresh skipped (non-fatal): could not re-read PR body before the update"
            )
        mismatch = self._mismatch_result(ctx, current_body)
        if mismatch:
            return mismatch
        return await self._write_sections(ctx, current_body, sections)

    @staticmethod
    async def _read_body(ctx: ExecutionContext) -> str | None:
        """Return the PR's body, or ``None`` when it could not be read."""
        try:
            return await get_pr_body(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
        except Exception:  # noqa: BLE001 (advisory step; a push/auth failure must not abort the round)
            log.warning("step.refresh_pr_body.fetch_failed", pr=ctx.pr_number, exc_info=True)
            return None

    def _mismatch_result(self, ctx: ExecutionContext, current_body: str) -> StepResult | None:
        """Return the skip to report when *current_body* names another issue than the run's, else ``None``."""
        mismatch = self._issue_section_mismatch(current_body, ctx.issue_number) if ctx.has_issue else []
        if not mismatch:
            return None
        # The existing section was written by /pr or create_pr for the
        # PR's issue; the run's own issue is the value in
        # doubt (the resolver can pick the wrong one of several closed
        # issues). The fresh sections would be generated from that
        # issue's title and criteria (PR #1351's "Scope gap against
        # issue #12" landed in Review guidance), so keep the whole body.
        log.warning(
            "step.refresh_pr_body.issue_section_mismatch",
            pr=ctx.pr_number,
            run_issue=ctx.issue_number,
            section_issues=mismatch,
        )
        named = ", ".join(f"#{n}" for n in mismatch)
        return StepResult(
            success=True,
            summary=(
                f"PR #{ctx.pr_number} body refresh skipped: its Issue section names {named}, "
                f"not run issue #{ctx.issue_number}"
            ),
        )

    async def _write_sections(self, ctx: ExecutionContext, current_body: str, sections: dict[str, str]) -> StepResult:
        """Apply *sections* to *current_body* where SOVA still owns the text, and write the result to the PR.

        When no generated section is replaced, only the code-composed ones the body still lacks are written.
        """
        ownership = classify_sections(current_body)
        replaced = [name for name in ownership.refreshable if name in sections]
        omitted = [name for name in ownership.refreshable if name not in sections]
        notes = []
        if ownership.kept:
            notes.append(f"kept {', '.join(ownership.kept)}, not known to be SOVA's own text")
        elif not ownership.refreshable:
            notes.append("the body has no section SOVA generates")
        if omitted:
            log.warning("step.refresh_pr_body.no_new_text", pr=ctx.pr_number, sections=omitted)
            notes.append(f"no new text for {', '.join(omitted)}")
        sections = {h: content for h, content in sections.items() if h in replaced or h not in GENERATED_SECTIONS}

        # A body that links the run's issue only as "Part of" (hand-written, or opened before every PR closed its
        # issue) is left as it stands: SOVA cannot tell the two apart, and "Part of" closes nothing at merge, so
        # refreshing must not flip it to "Closes".
        if ctx.has_issue and self._links_issue_only_as_part_of(current_body, ctx.issue_number):
            sections.pop(_ISSUE_SECTION_HEADING, None)
            # GitHub honors a closing keyword anywhere in the body, so the refreshed prose must not carry one
            # for the issue the person marked partial.
            sections = {
                heading: _neutralize_inline_closing_keyword(content, ctx.issue_number)
                for heading, content in sections.items()
            }
            log.info("step.refresh_pr_body.part_of_kept", pr=ctx.pr_number, issue=ctx.issue_number)
            notes.insert(0, f"kept existing Part of #{ctx.issue_number}")

        if not replaced:
            sections = self._lacking_sections(ctx, current_body, sections)
            if not sections:
                log.info("step.refresh_pr_body.nothing_to_write", pr=ctx.pr_number, kept=ownership.kept)
                return StepResult(success=True, summary=f"PR #{ctx.pr_number} body refresh skipped: {'; '.join(notes)}")
            notes.insert(0, f"wrote only {', '.join(sections)}")

        # In a fence a person left open, an added section would be code: it links nothing, and is added again.
        current_body = close_unterminated_fence(current_body)
        try:
            if replaced and _ISSUE_SECTION_HEADING in sections:
                # A stale closing line in text SOVA rewrites (an orphaned "## issue") must not sit beside the new one.
                current_body = strip_closing_lines(current_body, ctx.issue_number, replaced=replaced)
            new_body = record_section_hashes(apply_sections(current_body, sections), replaced, previous=current_body)
            await update_pr_body(ctx.pr_number, body=new_body, repo=ctx.repo, github_user=ctx.config.github_user)
            self._written_body = new_body
        except Exception:  # noqa: BLE001 (advisory step; a push/auth failure must not abort the round)
            log.warning("step.refresh_pr_body.update_failed", pr=ctx.pr_number, exc_info=True)
            return StepResult(success=True, summary="PR body refresh skipped (non-fatal): could not update PR body")

        summary = f"Refreshed PR #{ctx.pr_number} body"
        return StepResult(success=True, summary=f"{summary} ({'; '.join(notes)})" if notes else summary)

    @classmethod
    def _lacking_sections(cls, ctx: ExecutionContext, current_body: str, sections: dict[str, str]) -> dict[str, str]:
        """Return the code-composed *sections* that *current_body* does not already have.

        A link to the run's issue counts wherever it stands: the text around it is a person's, so it is not moved.
        """
        return {
            heading: content
            for heading, content in sections.items()
            if not (heading == _ISSUE_SECTION_HEADING and cls._links_run_issue(ctx, current_body))
            and _normalize_body(extract_section(current_body, heading)) != _normalize_body(content)
        }

    @staticmethod
    def _links_run_issue(ctx: ExecutionContext, current_body: str) -> bool:
        """True when the body closes the run's GitHub issue, or has its Jira ticket's browse URL outside code."""
        task_source = ctx.config.task_source
        if task_source.is_jira:
            url = re.escape(task_source.jira_browse_url(ctx.issue_number))
            return re.search(rf"{url}(?!\d)", linkable_prose(current_body)) is not None
        return str(ctx.issue_number) in parse_issue_links(current_body).closes

    @staticmethod
    def _links_issue_only_as_part_of(current_body: str, issue_number: str) -> bool:
        """True when the body marks the run's issue ``Part of`` and nothing closes it.

        Reads the body with ``parse_issue_links()``, which scans the ``## Issue`` section for a
        "Part of" link and falls back to the whole body when there is none, so a heading-less
        "Part of #N" counts too.
        """
        links = parse_issue_links(current_body)
        return str(issue_number) in links.part_of and str(issue_number) not in links.closes

    @staticmethod
    def _issue_section_mismatch(current_body: str, issue_number: str) -> list[str]:
        """Return the issues the body's ``## Issue`` section names when the run's is not one of them.

        Reads the section with ``parse_issue_links()``, like the ``/pr`` check and
        ``linked-issues``. A section naming no GitHub issue (none, or only a Jira
        link) or naming the run's issue among several is not a mismatch.
        """
        links = parse_issue_links(extract_section(current_body, _ISSUE_SECTION_HEADING))
        named = [*links.closes, *links.part_of]
        if not named or str(issue_number) in named:
            return []
        return named

    @staticmethod
    async def _collect_diff(ctx: ExecutionContext) -> tuple[str, str, str] | None:
        """Collect (commit_log, diff_stat, full_diff) for the refresh prompt.

        Returns ``None`` when any of the three git calls failed. The caller
        then skips the whole refresh rather than ask the LLM to describe a
        diff it cannot see: the model would still produce a confident
        Summary/Review guidance/Test plan from the issue text alone, which
        would overwrite a correct PR description with unfounded text, and
        every round the failure persists repeats both the mistake and the
        LLM call's cost.

        Two deliberately different ranges: the three-dot form is the
        merge-base diff (what this branch changed), but for ``git log`` it
        is the symmetric difference, which after an address-review round
        would also list the base branch's own new commits. Both use the
        remote-tracking ref, not the local one: the address-review
        pipeline's own rebase step fetches and rebases onto origin/{base}
        without ever moving the local ref, so a stale local base would make
        a base branch that advanced after this PR's fork point pollute both
        the diff and the commit log.
        """
        diff_range = f"origin/{ctx.base_branch}...HEAD"
        log_range = f"origin/{ctx.base_branch}..HEAD"
        log_result, diff_stat_result, diff_content_result = await asyncio.gather(
            run("git", "log", log_range, "--format=%h %s%n%b", "--no-merges", cwd=ctx.working_dir),
            run("git", "diff", diff_range, "--stat", cwd=ctx.working_dir),
            run("git", "diff", diff_range, cwd=ctx.working_dir),
        )
        if not (log_result.success and diff_stat_result.success and diff_content_result.success):
            log.warning(
                "step.refresh_pr_body.diff_unavailable",
                pr=ctx.pr_number,
                log_failed=not log_result.success,
                diff_stat_failed=not diff_stat_result.success,
                diff_content_failed=not diff_content_result.success,
            )
            return None
        commit_log = log_result.stdout.strip()
        diff_stat = diff_stat_result.stdout.strip()
        return commit_log, diff_stat, diff_content_result.stdout.strip()

    @staticmethod
    def _build_sections(ctx: ExecutionContext, llm_text: str) -> dict[str, str]:
        """Build the refreshed section map: the generated sections the model filled in, and those composed by code.

        Any other heading the model adds is dropped, since it would overwrite a section SOVA cannot prove it wrote.
        """
        composed = {
            *({_ISSUE_SECTION_HEADING} if ctx.has_issue else ()),
            *({FAILURE_EVIDENCE_HEADING} if ctx.test_failure_evidence else ()),
        }
        body = compose_run_body(ctx, strip_preamble(llm_text).strip())
        return {
            heading: content
            for heading, content in split_sections(body).items()
            if heading in composed or (heading in GENERATED_SECTIONS and content)
        }

    @staticmethod
    async def _resolve_task(ctx: ExecutionContext) -> tuple[str, str]:
        """Return (task_title, issue_body), re-fetched from the adapter.

        Address-review rounds can span enough time that the issue was edited
        since ``create_pr`` ran; a cached ``ctx.task`` would miss that. Falls
        back to the cached task, then the branch name, on a fetch failure. The
        closing ``## Issue`` section never depends on the result, so an
        unresolved task only thins the prompt.
        """
        task = ctx.task
        if ctx.has_issue:
            try:
                task = await ctx.adapter.get_task(ctx.issue_number)
                ctx.task = task
            except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
                log.warning("step.refresh_pr_body.task_refetch_failed", issue=ctx.issue_number, exc_info=True)
                task = ctx.task

        if task:
            return task.title, task.body or ""
        return title_from_branch(ctx.branch_name), ""

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: a body this step wrote is the PR's body now.

        A refresh the step skipped passes (advisory: a skipped refresh never blocks the address-review pipeline,
        so execute() never returns success=False, and a failed write leaves nothing to confirm). Only a written
        body is read back. A failed read is retried once, so one transient ``gh`` error does not pause a run whose
        refresh succeeded; a read that still fails, or finds a different body, fails the gate rather than report
        an update nobody confirmed.
        """
        if self._written_body is None or not ctx.pr_number:
            return GateCheckResult(passed=True)

        def _log_retry(attempt: int, _exc: BaseException, _delay: float) -> None:
            log.warning("step.refresh_pr_body.read_back_failed", pr=ctx.pr_number, attempt=attempt, exc_info=True)

        try:
            body = await retry_async(
                lambda: get_pr_body(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user),
                attempts=_READ_BACK_ATTEMPTS,
                base_delay=0,
                retry_on=RuntimeError,
                on_retry=_log_retry,
            )
        except RuntimeError as exc:
            log.warning("step.refresh_pr_body.read_back_failed", pr=ctx.pr_number, exc_info=True)
            return GateCheckResult(passed=False, reason=f"Could not read back the refreshed PR body: {exc}")
        if body is None or _normalize_body(body) != _normalize_body(self._written_body):
            return GateCheckResult(passed=False, reason=f"PR #{ctx.pr_number} body is not the refreshed body")
        return GateCheckResult(passed=True)
