"""Step 9: Create PR. Generate a structured description and open a pull request."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

from sova.adapters.base import TaskState
from sova.config.models import FALLBACK_COMMIT_TYPES, TaskSourceConfig
from sova.core.context import ExecutionContext
from sova.core.steps._pr_body import (
    _ISSUE_BODY_EXCERPT_LIMIT,
    _UNAVAILABLE,
    add_evidence_to_body,
    compose_run_body,
    generate_pr_body_text,
    record_section_hashes,
    split_title_tail,
)
from sova.core.steps._pr_body import (
    title_from_branch as _title_from_branch,
)
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult, trigger_coderabbit_review
from sova.core.steps.commit_convention import (
    MAX_LINE_LENGTH,
    apply_covering_scope,
    deletions_from_numstat,
    format_type_scope,
    infer_scope_from_paths,
    infer_type_from_paths,
    is_valid_commit_line,
    lowercase_first_letter,
    match_type_prefix,
    numstat_command,
    runs_scope_guard,
    truncate_commit_line,
)
from sova.git import operations as git_ops
from sova.llm.client import invoke
from sova.utils.formatting import truncate
from sova.utils.logging import get_logger
from sova.utils.markdown import strip_preamble
from sova.utils.shell import run

if TYPE_CHECKING:
    from collections.abc import Collection

    from sova.adapters.base import TaskAdapter
    from sova.config.models import LdapConfig

log = get_logger(component="step.create_pr")

_MAX_SUGGESTED_REVIEWERS = 2

_DEFAULT_SCOPE = "core"


def _infer_scope(changed_files: list[str] | None, scopes: Collection[str]) -> str:
    """Infer a conventional-commit scope from the PR's changed paths.

    *scopes* is required: no project's scopes are a safe default.
    """
    return infer_scope_from_paths(changed_files, scopes, preferred=_DEFAULT_SCOPE)


def _build_pr_title(
    task_title: str,
    issue_number: str | None,
    task_source: TaskSourceConfig | None = None,
    changed_files: list[str] | None = None,
    scopes: Collection[str] | None = None,
    types: Collection[str] | None = None,
) -> str:
    """Build a PR title from the task title, avoiding double conventional prefixes.

    A JIRA title starts with ``[PROJECT_KEY-NUMBER]``, by which JIRA links the PR. A GitHub title gets its scope, and
    its type when *task_title* has none, from *changed_files*. The issue number is deliberately not in it:
    ``feat(#N): ...`` parses to an invalid scope that trips the ``/integrate-pr`` silent-revert gate.

    The result follows :func:`is_valid_commit_line`'s rules, so an over-long issue title cannot reach the PR when the
    LLM call failed.
    """
    resolved_types = types or FALLBACK_COMMIT_TYPES
    match = match_type_prefix(task_title, resolved_types)
    if match:
        commit_type = match.group("type")
        description = task_title[match.end() :]
    else:
        commit_type = infer_type_from_paths(changed_files, resolved_types)
        description = task_title
    description = lowercase_first_letter(description)

    if task_source and task_source.is_jira and issue_number:
        jira_key = f"[{task_source.jira_issue_key(issue_number)}]"
        return truncate_commit_line(f"{jira_key} {commit_type}: {description}")

    scope = _infer_scope(changed_files, scopes or ())
    return truncate_commit_line(f"{format_type_scope(commit_type, scope)}: {description}")


async def suggest_ldap_reviewers(
    ldap_config: LdapConfig,
    adapter: TaskAdapter,
    *,
    github_user: str,
    issue_number: str | None,
    pr_number: int,
    scope: str = "",
) -> None:
    """Suggest teammates of the PR author as reviewers via LDAP org data.

    ``github_user`` is often not the author's LDAP uid (a Kerberos id, say), so ``ldap_config.uid_mapping`` maps one to
    the other. Without an entry it is used as the uid, and a miss is then logged apart from a real directory miss.

    Best effort: any missing precondition (no LDAP, no VPN, no manager) is a silent no-op, so PR creation never waits on
    a directory.
    """
    from sova.adapters.ldap_client import create_ldap_client

    client = create_ldap_client(ldap_config, scope)
    if client is None:
        return

    if not github_user:
        return

    identity_mapped = github_user in ldap_config.uid_mapping
    author_uid = ldap_config.uid_mapping.get(github_user, github_user)

    if not await client.check_connectivity():
        log.warning("ldap_reviewers.vpn_unavailable", pr=pr_number)
        return

    try:
        manager_chain = await client.find_manager_chain(author_uid, max_depth=1)
        if not manager_chain:
            if not identity_mapped:
                log.info(
                    "ldap_reviewers.identity_unmapped",
                    pr=pr_number,
                    github_user=github_user,
                    reason="no ldap.uid_mapping entry; assumed github_user equals LDAP uid",
                )
            return
        teammates = await client.get_org_chart(manager_chain[0].uid, depth=1)
    except Exception:  # noqa: BLE001 (LDAP lookup is best-effort; PR creation must never block on it)
        log.warning("ldap_reviewers.lookup_failed", pr=pr_number, exc_info=True)
        return

    candidates = [p for p in teammates if p.uid and p.uid != author_uid][:_MAX_SUGGESTED_REVIEWERS]
    for person in candidates:
        try:
            await adapter.add_reviewer(issue_number or "", pr_number, person.uid)
        except Exception:  # noqa: BLE001 (adapter-specific reviewer API failures vary; non-fatal)
            log.warning("ldap_reviewers.add_reviewer_failed", pr=pr_number, user=person.uid, exc_info=True)


class CreatePRStep(BaseStep):
    name = "create_pr"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.create_pr", label=ctx.display_label, branch=ctx.branch_name)

        adopted = await self._try_adopt_existing_pr(ctx)
        if adopted:
            return adopted

        task_title = await self._resolve_task_title(ctx)
        changed_files = await self._resolve_changed_files(ctx)
        ts = ctx.config.task_source
        is_freeform = ctx.config.commit.pr_title_format == "freeform" and not (ts and ts.is_jira)
        if is_freeform:
            # A GitHub project that opted out of the conventional title; a JIRA title never gets here.
            fallback_title = truncate(task_title.strip() or "update", max_length=MAX_LINE_LENGTH)
        else:
            fallback_title = _build_pr_title(
                task_title,
                ctx.issue_number if ctx.has_issue else None,
                task_source=ts,
                changed_files=changed_files,
                scopes=ctx.config.commit.scopes,
                types=ctx.config.commit.types,
            )
        body, title = await self._generate_pr_body(ctx, task_title, fallback_title, request_title=not is_freeform)

        return await self._create_pr(ctx, title, body)

    @staticmethod
    async def _resolve_task_title(ctx: ExecutionContext) -> str:
        """Resolve a meaningful task title, falling back to the adapter when ctx.task is missing."""
        if ctx.task:
            return ctx.task.title
        if ctx.has_issue:
            try:
                task = await ctx.adapter.get_task(ctx.issue_number)
                ctx.task = task
                return task.title
            except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
                log.warning("step.create_pr.title_fallback_failed", issue=ctx.issue_number, exc_info=True)
        return _title_from_branch(ctx.branch_name)

    @staticmethod
    async def _resolve_changed_files(ctx: ExecutionContext) -> list[str] | None:
        """Return the paths changed by this branch since it diverged from its base, for scope inference.

        The three-dot diff against ``origin/{base}``, so neither a base that moved on nor a stale local one adds its own
        changes. A JIRA title has no scope, so that path skips the git call. None when the diff could not be read, never
        an empty list that would claim the branch changed nothing; the caller then uses the default scope and type.
        """
        if ctx.config.task_source.is_jira:
            return []
        try:
            result = await run("git", "diff", f"origin/{ctx.base_branch}...HEAD", "--name-only", cwd=ctx.working_dir)
        except OSError:
            log.warning("step.create_pr.changed_files_failed", branch=ctx.branch_name, exc_info=True)
            return None
        if not result.success:
            log.warning("step.create_pr.changed_files_failed", branch=ctx.branch_name, stderr=result.stderr[:200])
            return None
        return [line for line in result.stdout.splitlines() if line.strip()]

    async def _create_pr(self, ctx: ExecutionContext, title: str, body: str) -> StepResult:
        try:
            pr_info = await git_ops.create_pr(
                title=title,
                body=body,
                base=ctx.base_branch,
                head=ctx.branch_name,
                repo=ctx.repo,
                github_user=ctx.config.github_user,
            )
            ctx.pr_number = pr_info.number
            ctx.pr_url = pr_info.url
            await self._post_create_side_effects(ctx, pr_info.number)
            return StepResult(success=True, summary=f"Created PR #{pr_info.number}")
        except RuntimeError as exc:
            adopted = await self._try_adopt_from_error(ctx, str(exc))
            if adopted:
                return adopted
            return StepResult(success=False, summary="Failed to create PR", error=str(exc))

    async def _try_adopt_existing_pr(self, ctx: ExecutionContext) -> StepResult | None:
        if not ctx.has_issue:
            return None
        existing = await git_ops.find_pr_for_issue(
            ctx.issue_number,
            repo=ctx.repo,
            github_user=ctx.config.github_user,
        )
        if not existing:
            return None
        log.info("step.create_pr.existing_found", pr=existing.number)
        ctx.pr_number = existing.number
        ctx.pr_url = existing.url
        await self._add_evidence_to_adopted_pr(ctx, existing.number)
        try:
            await ctx.adapter.transition_state(ctx.issue_number, TaskState.IN_REVIEW)
        except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
            log.warning("step.create_pr.tracker_update_failed", exc_info=True)
        return StepResult(success=True, summary=f"Adopted existing PR #{existing.number}")

    @staticmethod
    async def _add_evidence_to_adopted_pr(ctx: ExecutionContext, pr_number: int) -> None:
        """An adopted PR gets no composed body, so write this run's test-failure evidence into it."""
        if not ctx.test_failure_evidence:
            return
        try:
            body = await git_ops.get_pr_body(pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
            await git_ops.update_pr_body(
                pr_number, body=add_evidence_to_body(ctx, body), repo=ctx.repo, github_user=ctx.config.github_user
            )
        except Exception:  # noqa: BLE001 (advisory body update; adoption must not fail on it)
            log.warning("step.create_pr.evidence_update_failed", pr=pr_number, exc_info=True)

    async def _try_adopt_from_error(self, ctx: ExecutionContext, error_msg: str) -> StepResult | None:
        """Parse 'already exists' error from gh CLI and adopt the existing PR."""
        if "already exists" not in error_msg:
            return None
        match = re.search(r"/pull/(\d+)", error_msg)
        if not match:
            return None
        pr_number = int(match.group(1))
        log.info("step.create_pr.adopted_from_error", pr=pr_number)
        ctx.pr_number = pr_number
        url_match = re.search(r"(https://github\.com/\S+/pull/\d+)", error_msg)
        ctx.pr_url = url_match.group(1) if url_match else ""
        await self._post_create_side_effects(ctx, pr_number)
        return StepResult(success=True, summary=f"Adopted existing PR #{pr_number}")

    async def _post_create_side_effects(self, ctx: ExecutionContext, pr_number: int) -> None:
        if ctx.config.github_user:
            try:
                await git_ops.assign_pr(
                    pr_number,
                    assignee=ctx.config.github_user,
                    repo=ctx.repo,
                    github_user=ctx.config.github_user,
                )
            except (RuntimeError, OSError):
                log.warning("step.create_pr.assign_failed", exc_info=True)
        if ctx.has_issue:
            try:
                await ctx.adapter.transition_state(ctx.issue_number, TaskState.IN_REVIEW)
            except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
                log.warning("step.create_pr.tracker_update_failed", exc_info=True)
        await trigger_coderabbit_review(ctx, pr_number, step="create_pr")
        if ctx.config.ldap.enabled:
            await self._suggest_reviewers(ctx, pr_number)

    async def _suggest_reviewers(self, ctx: ExecutionContext, pr_number: int) -> None:
        """Thin wrapper around the shared ``suggest_ldap_reviewers()`` helper."""
        await suggest_ldap_reviewers(
            ctx.config.ldap,
            ctx.adapter,
            github_user=ctx.config.github_user,
            issue_number=ctx.issue_number if ctx.has_issue else None,
            pr_number=pr_number,
            scope=str(ctx.project_dir),
        )

    async def _generate_pr_body(
        self, ctx: ExecutionContext, task_title: str, fallback_title: str, *, request_title: bool = True
    ) -> tuple[str, str]:
        # Two ranges on purpose: three dots give "git diff" the merge-base diff, but "git log" the symmetric difference,
        # with the base's own new commits. Both use the remote-tracking ref, since a stale local base would add its
        # commits.
        diff_range = f"origin/{ctx.base_branch}...HEAD"
        log_range = f"origin/{ctx.base_branch}..HEAD"
        log_result, diff_stat_result, diff_content_result = await asyncio.gather(
            run("git", "log", log_range, "--format=%h %s%n%b", "--no-merges", cwd=ctx.working_dir),
            run("git", "diff", diff_range, "--stat", cwd=ctx.working_dir),
            run("git", "diff", diff_range, cwd=ctx.working_dir),
        )

        issue_body = ctx.task.body if ctx.task else ""
        commit_log = log_result.stdout.strip() if log_result.success else _UNAVAILABLE
        diff_stat = diff_stat_result.stdout.strip() if diff_stat_result.success else _UNAVAILABLE
        full_diff = diff_content_result.stdout.strip() if diff_content_result.success else _UNAVAILABLE

        try:
            result = await generate_pr_body_text(
                ctx,
                invoke,
                task_title=task_title,
                issue_body=issue_body,
                commit_log=commit_log,
                diff_stat=diff_stat,
                full_diff=full_diff,
                diff_succeeded=diff_content_result.success,
                request_title=request_title,
            )
        except Exception:  # noqa: BLE001 (guard_prompt raises PromptInjectionError; fall back to the structured body)
            log.warning("step.create_pr.body_generation_failed", fallback="structured", exc_info=True)
            body = self._build_fallback_body(ctx, task_title, commit_log, diff_stat)
            return body, await self._covering_title(ctx, fallback_title, enabled=request_title)

        ctx.add_usage(result)
        body_text, title_candidate = split_title_tail(result.text)
        title = fallback_title
        if (
            request_title
            and title_candidate
            and is_valid_commit_line(title_candidate, types=ctx.config.commit.types, scopes=ctx.config.commit.scopes)
        ):
            title = title_candidate
        title = await self._covering_title(ctx, title, enabled=request_title)
        body = compose_run_body(ctx, strip_preamble(body_text).strip())
        return record_section_hashes(body), title

    @staticmethod
    async def _covering_title(ctx: ExecutionContext, title: str, *, enabled: bool) -> str:
        """Widen a conventional *title*'s scope to cover every file the PR deletes 50 or more lines from.

        On a squash or merge the silent-revert guard judges the whole PR as one commit titled with the PR title, so the
        inferred or proposed scope cannot be trusted to cover the deletions (#1650). They come from their own numstat,
        never the prompt diff, whose paths a setting, quoting or the size cap could hide. A freeform or Jira title, a
        failed numstat, or a checkout whose guard is absent or has another scope map is left alone.
        """
        if not enabled or ctx.config.task_source.is_jira or not runs_scope_guard(ctx.working_dir):
            return title
        try:
            result = await run(*numstat_command(f"origin/{ctx.base_branch}"), cwd=ctx.working_dir)
            if not result.success:
                log.warning("step.create_pr.title_scope_numstat_failed", stderr=result.stderr.strip())
                return title
            commit = ctx.config.commit
            covered = apply_covering_scope(
                title, deletions_from_numstat(result.stdout), types=commit.types, scopes=commit.scopes
            )
        except Exception:  # noqa: BLE001 (a best-effort title tweak must never abort PR creation)
            log.warning("step.create_pr.title_scope_failed", exc_info=True)
            return title
        if covered != title:
            log.info("step.create_pr.title_scope_covers_deletions", original=title, title=covered)
        return covered

    @staticmethod
    def _build_fallback_body(ctx: ExecutionContext, task_title: str, commit_log: str, diff_stat: str) -> str:
        """Build a structured PR body without an LLM, for when body generation fails.

        The ``## Issue`` section still reads ``Closes #N``: :func:`compose_run_body` writes it
        independently of any model output. The section hashes are recorded as for a model-written body, so the
        next refresh replaces this stub's Summary unless a person edited it.
        """
        lines = [
            "## Summary",
            "",
            f"Automated changes for: {task_title}",
            "",
        ]

        issue_body = (ctx.task.body if ctx.task else "") or ""
        stripped_body = issue_body.strip()
        if stripped_body:
            excerpt = truncate(stripped_body, max_length=_ISSUE_BODY_EXCERPT_LIMIT)
            lines.extend(["## Context", "", excerpt, ""])

        lines.extend(
            [
                "## Commits",
                "",
                "```",
                commit_log or _UNAVAILABLE,
                "```",
                "",
                "## Files changed",
                "",
                "```",
                diff_stat or _UNAVAILABLE,
                "```",
            ]
        )
        return record_section_hashes(compose_run_body(ctx, "\n".join(lines)))

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: PR number must have been extracted."""
        if ctx.pr_number is not None:
            return GateCheckResult(passed=True)
        return GateCheckResult(passed=False, reason="No PR number after create_pr step")

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        # Skip if PR already exists (resumed run)
        return ctx.pr_number is not None
