"""Step: Spec. Generate structured specification before development.

Produces a .claude/specs/{issue}-{slug}.md specification document
that guides the developer with concrete implementation plans,
design decisions, and scope boundaries.

The step generates specs by sending a focused prompt to the LLM via
``invoke()`` and writing the response to disk. This avoids the
interactive ``/spec`` command which expects user input (Steps 5-8:
"ask the user", "iterate on feedback", "pre-write checklist") and
fails silently in headless pipeline mode.

Behavior depends on complexity threshold, research findings, and open questions:
- Issues whose Research section indicates already implemented: skip entirely
- Tasks below spec.threshold skip this step entirely
- Simple specs with no open questions: auto-approve, continue pipeline
- Complex specs or open questions: write handoff, pause for dashboard approval
"""

from __future__ import annotations

import asyncio
import re
from decimal import Decimal
from pathlib import Path

from sova.core.context import ExecutionContext
from sova.core.issue_tier import research_tier
from sova.core.spec_utils import (
    _frontmatter_span,
    compute_base_commit,
    compute_issue_revision_hash,
    find_spec_file,
    spec_complexity,
)
from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.ipc.handoff import HandoffAction
from sova.llm.client import invoke
from sova.llm.complexity import ComplexityTier, extract_explicit_complexity
from sova.llm.guard import PromptInjectionError
from sova.utils.logging import get_logger
from sova.utils.markdown import extract_section as _extract_section
from sova.utils.markdown import mask_fenced_blocks
from sova.utils.prompt_quoting import quote_issue

log = get_logger(component="step.spec")

_COMPLEXITY_ORDER = ("always", "trivial", "simple", "moderate", "complex", "epic", "never")

# Longer patterns first: substring matches greedily, so "already fully
# implemented" must precede "already implemented" to avoid a short match
# shadowing intent (ordering is cosmetic for `any()` but documents intent).
_ALREADY_IMPLEMENTED_PATTERNS = (
    "already fully implemented",
    "already implemented",
    "already complete",
    "already been implemented",
    "has been fully implemented",
    "has been implemented",
    "fully implemented already",
    "implementation is complete",
    "implementation is already complete",
    "no remaining work",
    "nothing left to implement",
)


def _complexity_rank(level: str) -> int:
    """Return numeric rank for a complexity level (lower = simpler)."""
    try:
        return _COMPLEXITY_ORDER.index(level.lower())
    except ValueError:
        return _COMPLEXITY_ORDER.index("moderate")


def _extract_complexity(body: str) -> str:
    """The issue body's tier for the spec threshold: research's rating, else the last explicit line, else moderate.

    Research's rating is read as ``sova.core.issue_tier`` reads it, so when research rated the issue, triage's
    earlier line never stands in for it. Without one, the last strict ``**Complexity**:`` line outside fenced blocks
    counts (usually triage's), the line ``assess_complexity()`` reads too, and an unfilled ``{complexity}``
    placeholder or a line quoted in a fenced example counts as none.
    """
    tier = research_tier(body) or extract_explicit_complexity(mask_fenced_blocks(body))
    return tier.value if tier is not None else ComplexityTier.MODERATE.value


def _spec_file_complexity(text: str) -> str:
    """The written spec's own tier (``spec_complexity()``, as the spec page reads it), else moderate."""
    tier = spec_complexity(text)
    return tier.value if tier is not None else ComplexityTier.MODERATE.value


def _research_says_implemented(body: str) -> bool:
    """Return True if the Research section indicates the issue is already implemented.

    Uses simple substring matching scoped to the Research section only.
    Known limitation: a Research section that mentions partial implementation
    (e.g., "Feature X is already implemented, but Feature Y is not") will
    still match and cause a skip.  This is an acceptable trade-off because
    the researcher agent uses specific phrasing for its verdicts, and the
    worst case (skipping spec for a done issue) is low-impact.
    """
    research = _extract_section(body, "Research")
    if not research:
        return False
    lower = research.lower()
    return any(p in lower for p in _ALREADY_IMPLEMENTED_PATTERNS)


def _make_slug(title: str, max_len: int = 40) -> str:
    """Generate a filesystem-safe slug from an issue title.

    Delegates to the shared ``slugify`` utility, with a fallback for
    empty titles.
    """
    from sova.utils.formatting import slugify

    slug = slugify(title, max_length=max_len)
    return slug or "spec"


# The line must be the footer and nothing else: only decoration (an emoji, bold or italic markers, a link target)
# may surround it, so a list item, blockquote or sentence that merely mentions the phrase is kept.
_FOOTER_LINE_RE = re.compile(
    r"^[^\w\-*>]{0,8}(?:\*\*|_)?generated with\s+\[?claude code\]?(?:\([^)\s]{0,200}\))?(?:\*\*|_)?\s*$",
    re.IGNORECASE,
)
_CO_AUTHOR_LINE_RE = re.compile(r"^\s*co-authored-by:.{0,200}(?:claude|anthropic)", re.IGNORECASE)
_SEPARATOR_LINE_RE = re.compile(r"^\s*-{3,}\s*$")


def _strip_attribution_footer(text: str) -> str:
    """Drop a trailing Claude attribution footer (and its ``---`` separator) from *text*.

    Matches only at the end of the document, line by line, so a body paragraph
    that mentions the phrase mid-document is kept. A trailing ``---`` is removed
    only when a footer was found, so a legitimate closing rule survives.
    """
    lines = text.rstrip().split("\n")
    removed = False
    while lines:
        last = lines[-1].strip()
        if not last or _FOOTER_LINE_RE.match(last) or _CO_AUTHOR_LINE_RE.match(last):
            removed = removed or bool(last)
            lines.pop()
        else:
            break
    if removed:
        while lines and (not lines[-1].strip() or _SEPARATOR_LINE_RE.match(lines[-1])):
            lines.pop()
    return "\n".join(lines).strip()


def _extract_spec_content(text: str) -> str:
    """Extract spec markdown from an LLM response.

    The LLM may return the spec in several formats:
    1. Wrapped in a ```markdown or ```md fenced block
    2. Starting directly with ``# Spec:`` heading
    3. As plain text (fallback)

    Whatever the format, a trailing Claude attribution footer is stripped.
    """
    if not text:
        return ""

    fence_match = re.search(r"```(?:markdown|md)[^\S\n]*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        return _strip_attribution_footer(fence_match.group(1))

    heading_match = re.search(r"^(# Spec:.+)", text, re.MULTILINE | re.DOTALL)
    if heading_match:
        return _strip_attribution_footer(heading_match.group(1))

    return _strip_attribution_footer(text)


_COMPLEXITY_LINE_RE = re.compile(r"^\*\*Complexity\*\*:.*$", re.MULTILINE)
_TITLE_HEADING_RE = re.compile(r"^# .*$", re.MULTILINE)


_STAMP_LINE_RE = re.compile(r"^\*\*(?:Issue revision|Base commit)\*\*:.*\n?", re.MULTILINE)


def _strip_stamp_lines(content: str) -> str:
    """Remove stamp lines the researcher echoed from a previous spec, from the frontmatter span only."""
    # The span is a masked, length-preserving prefix, so a match offset in it maps 1:1 onto *content*.
    for match in reversed(list(_STAMP_LINE_RE.finditer(_frontmatter_span(content)))):
        content = content[: match.start()] + content[match.end() :]
    return content


def _stamp_issue_revision(content: str, title: str, body: str, base_commit: str | None = None) -> str:
    """Insert a ``**Issue revision**: <hash>`` line so ``spec_is_current()`` can detect staleness.

    When *base_commit* is given, a ``**Base commit**: <sha>`` line follows it (same anchor, same frontmatter
    span) so ``check_spec_code_drift()`` can later tell which base-branch changes landed after the spec was written.

    Inserted right after the ``**Complexity**`` line (the template's last
    frontmatter line); falls back to right after the title heading for a
    response that deviated from the template. Both anchors are searched only
    within ``_frontmatter_span(content)`` (fence-masked, bounded to the text
    before the first ``## `` heading): that is the exact region
    ``spec_is_current()`` reads the marker from, so a complexity or title line
    that lives inside a fenced example, or after the first ``## `` heading, is
    never mistaken for the real anchor and the stamp is never written
    somewhere the checker can't see it. When neither anchor is found in that
    region the line is prepended instead of searching the rest of the
    document, for the same reason.
    """
    content = _strip_stamp_lines(content)
    revision_line = f"**Issue revision**: {compute_issue_revision_hash(title, body)}"
    if base_commit:
        revision_line += f"\n**Base commit**: {base_commit}"
    frontmatter = _frontmatter_span(content)
    match = _COMPLEXITY_LINE_RE.search(frontmatter)
    if match:
        return content[: match.end()] + f"\n{revision_line}" + content[match.end() :]
    match = _TITLE_HEADING_RE.search(frontmatter)
    if match:
        return content[: match.end()] + f"\n\n{revision_line}" + content[match.end() :]
    return f"{revision_line}\n\n{content}"


_SPEC_PROMPT_TEMPLATE = """\
You are a technical spec writer. Produce a structured specification document for the task below.

Return ONLY the spec document in markdown format. Do not include any preamble, explanation, or \
commentary outside the spec itself. The spec must start with ``# Spec: `` followed by the issue title, and follow \
the exact template structure shown below.

## Task

**Issue**: #{{issue_number}}

{{issue_block}}

{{project_context}}

## Spec Template

Use this exact structure:

```
# Spec: <the issue title>

**Issue**: #{{issue_number}}
**Status**: draft
**Created**: {{date}}
**Complexity**: simple | moderate | complex

## Problem

What problem does this solve? 1-3 sentences from the user's perspective.

## Solution

High-level approach in 2-4 sentences. What changes and why.

## Implementation Plan

Ordered steps. Each step should be one commit-sized unit of work.
Reference specific files to create/modify.

1. Step one
2. Step two

## Design Decisions

Pre-answered questions for ambiguities found. When in doubt about a convention, \
pattern, or technical choice, make the decision here based on the project context \
provided above. Follow existing patterns and conventions.

1. **Question?** Answer with rationale.

(Omit if no ambiguities exist.)

## Scope Boundaries

Explicit limits to prevent over-engineering.

- Do NOT {{thing out of scope}}

## Edge Cases

Things the implementation must handle that aren't obvious.

## Testing Strategy

What to test: key scenarios, edge cases, integration points.

## Open Questions

Items that require human judgment before development can start: business rules, \
scope boundaries, UX preferences, or external system behavior that cannot be \
determined from the codebase or research findings.

NEVER put code facts, convention choices, or technical decisions here. If uncertain \
about a code fact, check the research findings or project context above. If the \
answer can be inferred from existing patterns, make the decision in Design Decisions \
instead with a rationale.

(Omit this section if all uncertainties can be resolved from the provided context.)
```

## Rules

- Keep the implementation plan concrete ("add X to Y", not "implement the feature")
- Reference specific file paths when the issue body mentions them
- Omit sections that don't apply (e.g., no "Data Model" for a pure UI change)
- Complexity: rate how hard the change is to get right, not its size, since it picks the model that \
  develops the issue. simple: one area, closely following an existing pattern. moderate: a few modules or \
  a new behavior, with a pattern to follow and local effects. complex: it changes a contract other code \
  relies on, process lifecycle, signals, concurrency, persistence or security, or several parts must \
  change together, or no pattern fits. Size only breaks a tie
- Do NOT include code blocks in the spec itself (it is a planning document)
- Return ONLY the spec document, no surrounding text
- Do NOT end the spec with a signature or attribution footer (no "Generated with ..." line, no \
  Co-Authored-By line)
- NEVER include an Open Question that could be answered by reading the project's conventions, \
  architecture, or existing implementations. Move such items to Design Decisions with a rationale.
- When a convention exists (config flags, caching patterns, feed events, adapter patterns), follow it. \
  Do not ask the user whether to follow their own conventions.
"""


def _text_has_open_questions(text: str) -> bool:
    """Check if text contains an Open Questions section with content."""
    content = _extract_section(text, "Open Questions")
    normalized = content.strip().lower() if content else ""
    if not normalized or normalized.startswith("(omit") or normalized.startswith("none"):
        return False
    return True


def _load_project_context(project_dir: Path) -> str:
    """Load key project files to give the spec writer codebase context."""
    sections = []
    context_files = [
        (project_dir / ".claude" / "rules" / "architecture.md", "Architecture"),
        (project_dir / "AGENTS.md", "Project Conventions"),
    ]
    for path, label in context_files:
        if path.is_file():
            try:
                content = path.read_text(encoding="utf-8")
                if len(content) > 8000:
                    content = content[:8000] + "\n... (truncated)"
                sections.append(f"### {label}\n\n{content}")
            except (OSError, UnicodeError):
                pass
    if not sections:
        return ""
    return "## Project Context\n\n" + "\n\n".join(sections)


_SPEC_PLACEHOLDER_RE = re.compile(r"\{\{(issue_number|issue_block|date|project_context)\}\}")


def _build_spec_prompt(issue_number: str, title: str, body: str, project_dir: Path | None = None) -> str:
    """Build the LLM prompt for spec generation."""
    from datetime import date

    context = ""
    if project_dir is not None:
        context = _load_project_context(project_dir)

    values = {
        "issue_number": issue_number,
        "issue_block": quote_issue(title, body),
        "date": date.today().isoformat(),
        "project_context": context,
    }
    # One pass, so a placeholder spelled inside the issue text is never expanded.
    return _SPEC_PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], _SPEC_PROMPT_TEMPLATE)


def _sanitize_issue_number(issue_number: str) -> str:
    """Strip path separators and traversal tokens from issue_number."""
    return re.sub(r"[/\\]", "", issue_number).lstrip(".")


def _write_spec_file(issue_number: str, title: str, content: str, project_dir: Path) -> Path:
    """Write spec content to .claude/specs/{issue}-{slug}.md."""
    safe_issue = _sanitize_issue_number(issue_number)
    specs_dir = project_dir / ".claude" / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    slug = _make_slug(title)
    spec_path = specs_dir / f"{safe_issue}-{slug}.md"
    spec_path.write_text(content, encoding="utf-8")
    return spec_path


class SpecStep(BaseStep):
    name = "spec"

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True

        threshold = ctx.config.spec.threshold
        if threshold == "never":
            return True

        task = ctx.task
        if task is None:
            task = await ctx.adapter.get_task(ctx.issue_number)
        body = task.body or ""

        if _research_says_implemented(body):
            log.info("step.spec.skip_implemented", issue=ctx.issue_number)
            return True

        if threshold == "always":
            return False

        task_complexity = _extract_complexity(body)
        threshold_rank = _complexity_rank(threshold)
        task_rank = _complexity_rank(task_complexity)

        # Skip if task complexity is below threshold
        return task_rank < threshold_rank

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.spec", issue=ctx.issue_number, cwd=str(ctx.project_dir))

        task = ctx.task
        if task is None:
            task = await ctx.adapter.get_task(ctx.issue_number)

        prompt = _build_spec_prompt(ctx.issue_number, task.title, task.body or "", ctx.project_dir)

        try:
            result = await invoke(
                prompt,
                model=ctx.resolved_model or ctx.config.roles.researcher_model or ctx.config.agent.model,
                task_type="spec",
                cwd=ctx.project_dir,
                max_budget_usd=ctx.config.agent.max_budget / 5,
                timeout=ctx.config.agent.step_timeout,
            )
            ctx.add_usage(result)
        except (RuntimeError, PromptInjectionError) as exc:
            return StepResult(success=False, summary="Spec generation failed", error=str(exc))

        spec_content = _extract_spec_content(result.text)
        if not spec_content:
            return StepResult(
                success=False,
                summary="LLM returned no spec content",
                error="LLM response was empty or could not be parsed into a spec",
                cost_usd=result.cost_usd,
            )

        base_commit = await asyncio.to_thread(compute_base_commit, ctx.working_dir, ctx.base_branch)
        if base_commit is None:
            log.info("step.spec.base_commit_unavailable", issue=ctx.issue_number, base_branch=ctx.base_branch)
        spec_content = _stamp_issue_revision(spec_content, task.title, task.body or "", base_commit)

        try:
            spec_path = _write_spec_file(ctx.issue_number, task.title, spec_content, ctx.project_dir)
        except OSError as exc:
            return StepResult(
                success=False,
                summary="Failed to write spec file",
                error=str(exc),
                cost_usd=result.cost_usd,
            )
        log.info("step.spec.written", issue=ctx.issue_number, path=str(spec_path))

        # Read once, derive everything from text
        text = spec_path.read_text(encoding="utf-8")
        has_questions = _text_has_open_questions(text)
        complexity = _spec_file_complexity(text)

        # Auto-approve simple specs without open questions.
        # Auto-approved specs chain directly to developer via handoff with auto_execute=True,
        # exiting the researcher pipeline early (skip-to-role pattern).
        can_auto_approve = (
            ctx.config.spec.auto_approve_simple
            and not has_questions
            and _complexity_rank(complexity) <= _complexity_rank("simple")
        )
        if can_auto_approve:
            if not re.search(r"\*\*Status\*\*:\s*\w+", text):
                return StepResult(
                    success=False,
                    summary="Auto-approval failed: status line not found in spec",
                    error="Could not find **Status**: <value> pattern in spec file",
                    cost_usd=result.cost_usd,
                )
            updated = re.sub(r"\*\*Status\*\*:\s*\w+", "**Status**: approved", text, count=1)
            try:
                spec_path.write_text(updated, encoding="utf-8")
            except OSError as exc:
                return StepResult(
                    success=False,
                    summary="Failed to update spec file",
                    error=str(exc),
                    cost_usd=result.cost_usd,
                )
            log.info(
                "step.spec.auto_approved",
                issue=ctx.issue_number,
                complexity=complexity,
            )
            return await write_step_handoff(
                ctx,
                HandoffSpec(
                    role="researcher",
                    phase="spec",
                    summary=f"Spec auto-approved for #{ctx.issue_number} (complexity: {complexity})",
                    agent_summary="Spec auto-approved, spawning developer",
                    next_action="develop",
                    actions=(
                        HandoffAction(
                            id="develop",
                            label="Develop",
                            description=f"Start development for #{ctx.issue_number}",
                            style="approve",
                            mode="agent",
                            command="",
                            args={"issue": ctx.issue_number, "role": "developer"},
                            auto_execute=True,
                        ),
                    ),
                    notification_message=f"Spec auto-approved for #{ctx.issue_number}, starting developer",
                    notification_subtitle=f"Researcher finished #{ctx.issue_number}",
                    result_summary=f"Spec auto-approved (complexity: {complexity}), handed off to developer",
                    cost_usd=result.cost_usd,
                ),
            )

        # Needs human review: write handoff and pause pipeline
        return await self._write_approval_handoff(ctx, complexity, has_questions, cost_usd=result.cost_usd)

    async def _write_approval_handoff(
        self,
        ctx: ExecutionContext,
        complexity: str,
        has_questions: bool,
        *,
        cost_usd: Decimal = Decimal("0"),
    ) -> StepResult:
        """Write a handoff requesting spec approval from the dashboard."""
        reason = "open questions" if has_questions else f"complexity: {complexity}"

        return await write_step_handoff(
            ctx,
            HandoffSpec(
                role="researcher",
                phase="spec",
                summary=f"Spec for #{ctx.issue_number} needs review ({reason})",
                agent_summary=f"Spec generated, awaiting approval ({reason})",
                next_action="approve-spec",
                actions=(
                    HandoffAction(
                        id="approve-spec",
                        label="Approve Spec",
                        description="Accept the spec and proceed to development",
                        style="approve",
                        mode="agent",
                        command="",
                        args={"issue": ctx.issue_number, "role": "developer"},
                        auto_execute=False,
                    ),
                    HandoffAction(
                        id="revise-spec",
                        label="Revise",
                        description="Re-run spec generation with feedback",
                        style="neutral",
                        mode="agent",
                        command="",
                        args={"issue": ctx.issue_number, "role": "researcher"},
                        auto_execute=False,
                    ),
                    HandoffAction(
                        id="skip-spec",
                        label="Skip Spec",
                        description="Proceed to development without spec guidance",
                        style="neutral",
                        mode="agent",
                        command="",
                        args={"issue": ctx.issue_number, "role": "developer"},
                        auto_execute=False,
                    ),
                    HandoffAction(
                        id="reject-spec",
                        label="Reject",
                        description="Reject spec and mark issue as needs_spec",
                        style="danger",
                        mode="shell",
                        command="",
                        args={"issue": ctx.issue_number},
                        auto_execute=False,
                    ),
                ),
                notification_message=f"Spec for #{ctx.issue_number} ready for review ({reason})",
                notification_subtitle=f"Researcher finished #{ctx.issue_number}",
                result_summary=f"Spec awaiting approval ({reason})",
                cost_usd=cost_usd,
                awaiting_approval=True,
            ),
        )

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: spec file must exist for this issue."""
        spec_path = find_spec_file(ctx.issue_number, project_dir=ctx.project_dir)
        if spec_path is not None:
            return GateCheckResult(passed=True)
        return GateCheckResult(
            passed=False,
            reason="Spec file not found in .claude/specs/",
        )
