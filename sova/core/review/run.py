"""Run one code review over a diff: the shared implementation behind ``ReviewerRole`` and the ``review`` step.

``run_review()`` posts nothing and records nothing. Every provider call is appended to the ``ReviewResult`` it fills
in, and the caller books that spend and stores or posts the findings.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from sova.adapters.base import Task
from sova.config.models import DEFAULT_SONNET_MODEL
from sova.core.context import ExecutionContext
from sova.core.review.comments import (
    CAUSE_UNPARSEABLE,
    CRITERIA_CATEGORY,
    DIFF_CHUNK_SIZE,
    DiffPart,
    PartReport,
    ReviewFinding,
    ReviewResult,
    _build_criteria_prompt,
    _build_review_prompt,
    _cap_criteria_findings,
    _chunk_diff,
    _compact_spec_ref,
    _compose_split_summary,
    _diff_file_excerpts,
    _extract_spec_sections,
    _findings_from_data,
    _has_acceptance_criteria,
    _make_incomplete_review_finding,
    _try_parse_findings,
    files_in_chunk,
    is_earlier_decision,
    review_failure_cause,
    verify_evidence,
)
from sova.core.review.panel import run_panel_review
from sova.core.review.recorded_rules import load_rules_block
from sova.core.schema_validation import ValidationError, validate_step_output
from sova.core.schemas import get_review_schema
from sova.core.spec_utils import SpecFreshness, check_spec_freshness, find_spec_file, spec_freshness_caveat
from sova.git.diff import changed_diff_lines, function_context_diff
from sova.llm.client import invoke, resolve_bare_tier_for_provider, resolve_model
from sova.llm.errors import ConfigurationError, was_content_filtered
from sova.llm.guard import PromptInjectionError
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.llm.models import LLMResult

log = get_logger(component="core.review")

_SPEC_LOAD_FAILED_EVENT = "reviewer.spec_load_failed"

# Terminal fallback when neither role config nor complexity routing resolves a
# model (the reviewer is a standalone role, so ``ctx.complexity`` is usually None).
_DEFAULT_REVIEW_MODEL = DEFAULT_SONNET_MODEL

# Schema-validation retries per review call: a call that returns an invalid payload is asked again this many times.
_SCHEMA_MAX_RETRIES = 2

# Synthetic leading key ``load_spec_sections`` inserts into its returned dict
# when the spec is not current, carrying a caveat for both the review prompt
# (rendered as its own "### Staleness Note" block) and ``run_review`` (which
# also reads it to repeat the caveat in ``ReviewResult.summary``). The entry
# stays in the dict: popping it would drop the block from the prompt.
_STALENESS_NOTE_HEADING = "Staleness Note"


class _UnparseableReviewError(RuntimeError):
    """A chunk's review response held no parseable review payload, even after the schema retries."""


async def run_review(
    ctx: ExecutionContext,
    task: Task,
    diff: str,
    files: list[str],
    addressed_findings: list[dict] | None = None,
    repo_context: str = "",
    result: ReviewResult | None = None,
    rereview: bool = False,
    budget: Decimal | None = None,
    head_sha: str = "",
    base_ref: str = "",
) -> ReviewResult:
    """Review *diff* with the model, in chunks when it is too large, and return the findings and the spend.

    *result* is filled in as calls complete, so a caller holding it keeps them if the review is cancelled. The
    caller adds the spend to ``ctx`` and writes the cost records. *budget* caps a single review in dollars and
    defaults to ``agent.max_budget``. With *head_sha*, the commit *diff* ends at, the single reviewer is shown function
    context too (``prompt_diff()``, which takes *base_ref*). Raises only ``ConfigurationError``; a part the model could
    not review is named in the result instead (``ReviewResult.complete``).
    """
    spec_sections = load_spec_sections(ctx, task)
    staleness_note = spec_sections.get(_STALENESS_NOTE_HEADING) if spec_sections else None

    if spec_sections:
        spec_chars = sum(len(v) for v in spec_sections.values())
        body_chars = len(task.body) if task.body else 0
        log.info(
            "reviewer.spec_compression",
            spec_chars=spec_chars,
            body_chars_omitted=body_chars,
            sections=list(spec_sections.keys()),
        )

    rules_block = await load_rules_block(ctx.project_dir)
    if ctx.config.review.panel.enabled:
        # Panel review does not consume repo_context today: it is a
        # separate, already-elaborate chunking path, and the feature
        # (opt-in sub-call) is deliberately scoped to the default
        # single-reviewer path.
        result = await run_panel(
            ctx, task, diff, files, spec_sections, addressed_findings, result=result, rules_block=rules_block
        )
    else:
        if head_sha:
            diff = await prompt_diff(ctx, diff, head_sha, base_ref=base_ref, rules_block=rules_block)
        result = await run_single_review(
            ctx,
            task,
            diff,
            files,
            spec_sections,
            addressed_findings=addressed_findings,
            repo_context=repo_context,
            result=result,
            rereview=rereview,
            budget=budget,
            rules_block=rules_block,
        )

    if result.unreviewed_files:
        result.findings.append(
            _make_incomplete_review_finding(
                result.unreviewed_files,
                revise_at=ctx.config.review.revise_severity,
                causes=result.unreviewed_causes,
            )
        )

    if staleness_note:
        # Appended, never prepended: reviewed_nothing() reads the failure marker at the start of the summary.
        note = f"[Spec freshness: {staleness_note}]"
        result.summary = f"{result.summary} {note}".strip() if result.summary else note
    return result


async def prompt_diff(
    ctx: ExecutionContext, diff: str, head_sha: str, *, base_ref: str = "", rules_block: str = ""
) -> str:
    """The diff the review prompt shows: the PR's patch with whole-function context when that is safe.

    Falls back to *diff* (the ``gh pr diff`` text, or the ``review`` step's own ``git diff``) when the checkout
    lacks the head commit or the local diff fails, when the local diff changes other lines (a stale local base
    branch), and when it would add a chunk beside *rules_block*: a review that fits one chunk must not be split.
    """
    wide = await function_context_diff(ctx.working_dir, base_ref or f"origin/{ctx.base_branch}", head_sha)
    limit = DIFF_CHUNK_SIZE - len(rules_block)
    reason = ""
    if not wide or not wide.strip():
        reason = "local diff unavailable"
    elif changed_diff_lines(wide) != changed_diff_lines(diff):
        reason = "local diff changes other lines"
    elif len(_chunk_diff(wide, limit)) > len(_chunk_diff(diff, limit)):
        reason = "function context adds a chunk"
    if reason:
        log.info("reviewer.function_context_skipped", pr=ctx.pr_number, reason=reason)
        return diff
    return wide


async def run_panel(
    ctx: ExecutionContext,
    task: Task,
    diff: str,
    files: list[str],
    spec_sections: dict[str, str] | None,
    addressed_findings: list[dict] | None = None,
    result: ReviewResult | None = None,
    rules_block: str = "",
) -> ReviewResult:
    """Delegate to the dimension review panel."""
    budget_remaining = ctx.config.agent.max_budget - ctx.cost_usd
    log.info("reviewer.panel_mode", dimensions=ctx.config.review.panel.dimensions)

    return await run_panel_review(
        task=task,
        diff=diff,
        files=files,
        panel_config=ctx.config.review.panel,
        spec_sections=spec_sections,
        cwd=ctx.working_dir,
        budget_remaining=budget_remaining,
        addressed_findings=addressed_findings,
        default_model=resolve_review_model(ctx),
        revise_at=ctx.config.review.revise_severity,
        result=result,
        rules_block=rules_block,
    )


def _chunk_prompt(
    ctx: ExecutionContext,
    task: Task,
    chunks: list[str],
    index: int,
    files: list[str],
    spec_sections: dict[str, str] | None,
    addressed_findings: list[dict] | None,
    repo_context: str,
    rereview: bool,
    rules_block: str,
) -> str:
    """The review prompt for one chunk; background shared by the whole diff rides on the first chunk only.

    The recorded rules are no background: every chunk is checked against them.
    """
    first = index == 0
    part = DiffPart(index + 1, len(chunks), files_in_chunk(chunks[index]) or files) if len(chunks) > 1 else None
    return _build_review_prompt(
        task,
        chunks[index],
        files,
        spec_sections=spec_sections if first else _compact_spec_ref(spec_sections),
        addressed_findings=addressed_findings if first else None,
        revise_at=ctx.config.review.revise_severity,
        repo_context=repo_context if first else "",
        whole_diff=len(chunks) == 1,
        block_at=ctx.config.review.block_severity,
        rereview=rereview and first,
        part=part,
        rules_block=rules_block,
    )


def _record_failed_chunk(result: ReviewResult, exc: Exception, files: list[str]) -> None:
    """Mark *files* unreviewed because of *exc*."""
    cause = CAUSE_UNPARSEABLE if isinstance(exc, _UnparseableReviewError) else review_failure_cause(exc)
    result.mark_unreviewed(files, cause=cause)


async def _review_chunks(
    ctx: ExecutionContext,
    task: Task,
    chunks: list[str],
    files: list[str],
    spec_sections: dict[str, str] | None,
    addressed_findings: list[dict] | None,
    repo_context: str,
    rereview: bool,
    model: str,
    chunk_budget: Decimal,
    result: ReviewResult,
    rules_block: str,
) -> list[tuple[str, list[ReviewFinding]]]:
    """Review every chunk into *result* and return the summary and findings of each one that was reviewed."""
    reports: list[PartReport] = []
    chunk_notes: list[tuple[str, list[ReviewFinding]]] = []

    for i, chunk in enumerate(chunks):
        try:
            prompt = _chunk_prompt(
                ctx, task, chunks, i, files, spec_sections, addressed_findings, repo_context, rereview, rules_block
            )
            findings, summary = await _review_chunk_with_retry(
                ctx, prompt, chunk, i, model, chunk_budget, result, rules_block=rules_block
            )
        except ConfigurationError:
            # A missing or rejected credential fails every chunk the same way: stop here, so the run fails
            # with the cause instead of posting a "review unavailable" verdict and labelling the issue.
            raise
        except Exception as exc:  # noqa: BLE001 (a failed chunk must not abort the review; remaining chunks still run)
            log.warning("reviewer.llm_failed", chunk=i + 1, total=len(chunks), exc_info=True)
            _record_failed_chunk(result, exc, files_in_chunk(chunk) or files)
            continue

        if len(chunks) == 1:
            # The whole-diff prompt asks for a revise-range severity, but only the prompt does: clamp here so
            # an overscored unmet criterion cannot block just because the diff fit in one chunk.
            _cap_criteria_findings(findings, ctx.config.review.revise_severity, ctx.config.review.block_severity)
        result.findings.extend(findings)
        chunk_notes.append((summary, findings))
        reports.append(PartReport(i + 1, summary))

    if not reports:
        result.summary = result.unavailable_summary()
    elif len(chunks) == 1:
        result.summary = reports[0].summary
    else:
        result.summary = _compose_split_summary(reports, chunks, files, result.unreviewed_causes)
    return chunk_notes


async def run_single_review(
    ctx: ExecutionContext,
    task: Task,
    diff: str,
    files: list[str],
    spec_sections: dict[str, str] | None,
    addressed_findings: list[dict] | None = None,
    repo_context: str = "",
    result: ReviewResult | None = None,
    rereview: bool = False,
    budget: Decimal | None = None,
    rules_block: str = "",
) -> ReviewResult:
    """Original single-reviewer path."""
    chunks = _chunk_diff(diff, DIFF_CHUNK_SIZE - len(rules_block))
    result = result if result is not None else ReviewResult()
    # Resolved once so every chunk and every schema retry share one model.
    model = resolve_review_model(ctx)

    # The criteria pass takes its own share of the budget, reserved up front so the chunk reviews and the
    # pass together stay within agent.max_budget.
    runs_criteria_pass = len(chunks) > 1 and _has_acceptance_criteria(task)
    budget_shares = len(chunks) + (1 if runs_criteria_pass else 0)
    share_budget = (budget if budget is not None else ctx.config.agent.max_budget) / budget_shares

    chunk_notes = await _review_chunks(
        ctx,
        task,
        chunks,
        files,
        spec_sections,
        addressed_findings,
        repo_context,
        rereview,
        model,
        share_budget,
        result,
        rules_block,
    )

    if runs_criteria_pass:
        declined = [f for f in addressed_findings or [] if is_earlier_decision(f)]
        await _run_criteria_pass(ctx, task, files, chunks, chunk_notes, model, share_budget, result, declined=declined)

    failed_chunks = len(chunks) - len(chunk_notes)
    if failed_chunks:
        log.warning(
            "reviewer.chunks_unreviewed",
            failed=failed_chunks,
            total=len(chunks),
            files=len(result.unreviewed_files),
        )
    return result


async def _run_criteria_pass(
    ctx: ExecutionContext,
    task: Task,
    files: list[str],
    chunks: list[str],
    chunk_notes: list[tuple[str, list[ReviewFinding]]],
    model: str,
    budget: Decimal,
    result: ReviewResult,
    declined: list[dict] | None = None,
) -> None:
    """Check the issue's acceptance criteria once for a diff split into several chunks.

    *declined* is what earlier address cycles declined or left for the operator
    (``ReviewerRole._load_settled_or_waiting_findings()``), shown as in the whole-diff prompt.

    Each chunk prompt omits the criteria check (it cannot see a criterion another chunk meets), and every
    PR closes its issue, so without this pass the largest PRs would merge unchecked. A failure of the pass
    is logged and noted in the summary but never aborts the review.
    """
    if not chunk_notes:
        result.criteria_unchecked = True
        log.warning("review.criteria_check_skipped_chunked", reason="no chunk was reviewed", chunks=len(chunks))
        return
    excerpts = _diff_file_excerpts(chunks)
    revise_at = ctx.config.review.revise_severity
    block_at = ctx.config.review.block_severity
    prompt = _build_criteria_prompt(
        task,
        files,
        chunk_notes,
        revise_at=revise_at,
        file_excerpts=excerpts,
        block_at=block_at,
        declined_findings=declined,
    )
    notes = "\n\n".join(summary + "\n" + "\n".join(f.description for f in found) for summary, found in chunk_notes)
    try:
        findings, _summary = await _review_chunk_with_retry(
            ctx, prompt, f"{excerpts}\n\n{notes}", len(chunks), model, budget, result, label="criteria pass"
        )
    except Exception:  # noqa: BLE001 (the criteria pass is additive; a failure must not discard the chunk reviews)
        log.warning("review.criteria_check_skipped_chunked", reason="pass failed", chunks=len(chunks), exc_info=True)
        result.criteria_unchecked = True
        result.summary = f"{result.summary} Acceptance criteria were not checked: the criteria pass failed.".strip()
        return
    # Every finding of this pass is an unmet criterion: it revises, it never blocks (as in /review-pr).
    for finding in findings:
        finding.category = CRITERIA_CATEGORY
    _cap_criteria_findings(findings, revise_at, block_at)
    result.findings.extend(findings)


async def _review_chunk_with_retry(
    ctx: ExecutionContext,
    prompt: str,
    chunk: str,
    chunk_index: int,
    model: str,
    chunk_budget: Decimal,
    result: ReviewResult,
    label: str = "",
    rules_block: str = "",
) -> tuple[list[ReviewFinding], str]:
    """Review one chunk, retrying the whole attempt once on a transient failure within what is left of *chunk_budget*.

    A ``PromptInjectionError`` is not retried (the guard is deterministic), nor is a content-filter block on any hop
    of the model chain (``was_content_filtered()``): the same prompt was blocked again in every observed case (#1531).
    Raises the last error when both attempts fail. *label* names a call that is not one of the diff's chunks (the
    criteria pass) in logs and errors. *rules_block* is the recorded rules as embedded in *prompt*.
    """
    first_call = len(result.llm_results)

    async def attempt() -> tuple[list[ReviewFinding], str]:
        return await _review_chunk(
            ctx, prompt, chunk, chunk_index, model, chunk_budget, result, first_call, label, rules_block
        )

    try:
        return await attempt()
    except (PromptInjectionError, ConfigurationError):
        raise
    except Exception as exc:  # noqa: BLE001 (any transient failure is retried once before the chunk is reported unreviewed)
        if was_content_filtered(exc):
            raise
        log.warning("reviewer.chunk_retry", chunk=label or chunk_index + 1, exc_info=True)
    return await attempt()


async def _review_chunk(
    ctx: ExecutionContext,
    prompt: str,
    chunk: str,
    chunk_index: int,
    model: str,
    chunk_budget: Decimal,
    result: ReviewResult,
    first_call: int,
    label: str = "",
    rules_block: str = "",
) -> tuple[list[ReviewFinding], str]:
    """One attempt at reviewing a chunk: the call, schema validation with retries, and parsing.

    ``first_call`` is the index in ``result.llm_results`` where this chunk's calls begin, so the
    spend counted against *chunk_budget* includes every earlier attempt on the same chunk.
    """
    # A recorded rule quotes code of its own, which must not pass as evidence that the diff holds it.
    shown = prompt.replace(rules_block, "")

    async def call(call_prompt: str) -> LLMResult:
        spent = sum((r.cost_usd for r in result.llm_results[first_call:]), Decimal("0"))
        remaining = chunk_budget - spent
        if len(result.llm_results) > first_call and remaining <= Decimal("0"):
            raise RuntimeError("Chunk review budget exhausted, cannot retry")
        # The review turn needs no tools, and tools=False is what makes it sound to let the guard
        # score the diff as data: an injection string inside reviewed code must not reject the chunk.
        # The recorded rules are data too: one that quotes such a string would reject every chunk.
        llm_result = await invoke(
            call_prompt,
            model=model,
            task_type="review",
            cwd=ctx.working_dir,
            max_budget_usd=remaining,
            tools=False,
            # The block goes first: a rule may quote the whole chunk, and removing that would unmatch the block.
            untrusted_segments=(rules_block, chunk),
        )
        # Recorded as each call completes, so a cancellation of a later call still keeps this one.
        result.total_cost += llm_result.cost_usd
        result.llm_results.append(llm_result)
        return llm_result

    llm_result = await call(prompt)
    try:
        data, _ = await validate_step_output(
            raw_text=llm_result.text,
            schema=get_review_schema(),
            llm_invoke=call,
            original_prompt=prompt,
            max_retries=_SCHEMA_MAX_RETRIES,
        )
    except ValidationError as ve:
        log.warning("reviewer.validation_failed", chunk=label or chunk_index + 1, error=str(ve), exc_info=True)
        recovered = _try_parse_findings(result.llm_results[-1].text)
        if recovered is None:
            # No review payload survived the schema retries: raising sends the chunk through the retry
            # path and, failing that, marks it unreviewed, rather than reading it as a clean review.
            raise _UnparseableReviewError(
                f"{label or f'chunk {chunk_index + 1}'}: no parseable review response"
            ) from ve
        findings, summary = recovered
        return verify_evidence(findings, shown, ctx.config.review.revise_severity), summary

    findings = verify_evidence(_findings_from_data(data), shown, ctx.config.review.revise_severity)
    return findings, data.get("summary", "")


def resolve_review_model(ctx: ExecutionContext) -> str:
    """Resolve the model for review work, honouring ``roles.reviewer_model``.

    ``roles.reviewer_model`` defaults to a Claude model ID, and an
    operator may still set a bare Claude family alias ("sonnet"), which
    only the Claude Code CLI and the Anthropic API provider's own alias
    table can expand. Any other ``llm.provider`` (openai, ollama, vertex,
    litellm, hybrid) routes through LiteLLM, which sends the model string
    straight to the backend, so a bare alias there is not necessarily a
    real model ID, and openai or ollama serve no Claude ID at all.

    For those providers, a still-bare tier name is first run through
    ``sova.llm.client.resolve_alias()``: the one choke point that already
    honours ``llm.model_aliases`` (including the backend-scoped
    ``"{backend}:{tier}"`` key) and, for VERTEX/BEDROCK, expands the tier
    to a servable, concrete candidate ID of its own. Only when that
    leaves the alias unresolved (no mapping, no backend candidate table,
    e.g. plain LiteLLM/OpenAI) does this fall back to the provider's own
    ``llm.model``: vendor provider types require it to be set explicitly
    (see ``LLMConfig._default_model_for_litellm``). Resolving through
    ``resolve_alias()`` first prevents this fallback from discarding an
    explicit, correctly-mapped ``roles.reviewer_model`` (e.g. a Vertex
    deployment where "opus" already resolves to a pinned snapshot ID).
    """
    resolved = resolve_model(
        role="reviewer",
        roles_config=ctx.config.roles,
        complexity=ctx.complexity,
        llm_config=ctx.config.llm,
        agent_model=ctx.config.agent.model,
    )
    model, reason = resolved if resolved is not None else (_DEFAULT_REVIEW_MODEL, "default")

    tier_model = resolve_bare_tier_for_provider(model, ctx.config.llm)
    if tier_model is not None:
        model_id, kind = tier_model
        if kind == "alias":
            log.info("reviewer.model_resolved", model=model_id, reason=f"{reason}+alias")
        else:
            log.info(
                "reviewer.model_fallback_provider_aware",
                alias=model,
                provider=ctx.config.llm.provider,
                model=model_id,
            )
        return model_id

    log.info("reviewer.model_resolved", model=model, reason=reason)
    return model


def load_spec_sections(ctx: ExecutionContext, task: Task) -> dict[str, str] | None:
    """Load spec sections for intent-anchored review. Returns None if no spec exists.

    A non-current spec (stale or unmatched; see ``SpecFreshness``) is still
    returned, with a leading ``"Staleness Note"`` entry carrying an explicit
    caveat, rather than dropped outright: the hash covers the whole issue
    body byte-for-byte, so a single checkbox edit would otherwise silently
    remove the entire ``spec_alignment`` review dimension for no real reason.
    """
    issue = ctx.issue_number
    if not issue or not str(issue).isdigit():
        return None
    try:
        spec_dir = ctx.working_dir or ctx.project_dir
        path = find_spec_file(str(issue), spec_dir)
    except OSError:
        log.warning(_SPEC_LOAD_FAILED_EVENT, issue=issue, exc_info=True)
        return None
    if path is None:
        log.debug("reviewer.no_spec", issue=issue)
        return None
    raw = read_text_or_none(path)
    if raw is None:
        log.warning(_SPEC_LOAD_FAILED_EVENT, issue=issue)
        return None
    try:
        sections = _extract_spec_sections(raw)
    except ValueError:
        log.warning(_SPEC_LOAD_FAILED_EVENT, issue=issue, exc_info=True)
        return None
    if not sections:
        return None

    freshness = check_spec_freshness(raw, task)
    if freshness is not SpecFreshness.CURRENT:
        log.warning("spec.not_current", issue=issue, path=str(path), freshness=freshness.value)
        sections = {_STALENESS_NOTE_HEADING: spec_freshness_caveat(freshness), **sections}

    log.info("reviewer.spec_loaded", issue=issue, sections=list(sections.keys()))
    return sections
