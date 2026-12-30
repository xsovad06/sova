"""Tests for spec provenance threading (#246)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.core_helpers import empty_review_snapshot

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# _spec_helpers: append_spec_section
# ---------------------------------------------------------------------------


def test_append_section_replaces_existing(tmp_path: Path) -> None:
    from sova.core.steps._spec_helpers import append_spec_section

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text(
        "# Spec: Feature\n\n## Solution\nDo the thing.\n\n"
        "## Implementation Notes\nOld content.\n\n## Review Rationale\nStuff.\n"
    )

    result = append_spec_section("42", "Implementation Notes", "New content.", tmp_path)

    assert result is True
    content = spec_file.read_text()
    assert "New content." in content
    assert "Old content." not in content
    # Verify other sections preserved
    assert "## Review Rationale" in content
    assert "Stuff." in content


def test_append_section_returns_false_no_spec(tmp_path: Path) -> None:
    from sova.core.steps._spec_helpers import append_spec_section

    result = append_spec_section("99", "Implementation Notes", "content", tmp_path)
    assert result is False


# ---------------------------------------------------------------------------
# _spec_helpers: read_spec_sections
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# CommitStep: is_agent_artifact
# ---------------------------------------------------------------------------


def test_spec_files_not_agent_artifact() -> None:
    from sova.core.steps.commit import is_agent_artifact

    assert is_agent_artifact(".claude/specs/42-feature.md") is False
    assert is_agent_artifact(".claude/specs/100-another.md") is False


# ---------------------------------------------------------------------------
# DevelopStep: _append_implementation_notes
# ---------------------------------------------------------------------------


async def test_develop_llm_failure_nonfatal(tmp_path: Path) -> None:
    from sova.core.steps.develop import _append_implementation_notes

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec: Test task\n\n## Solution\nPlan.\n")

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock(side_effect=RuntimeError("LLM failed"))
    mock_run = AsyncMock(return_value=MagicMock(success=True, stdout=""))

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        # Should not raise
        await _append_implementation_notes(ctx)

    # Spec unchanged
    assert "Implementation Notes" not in spec_file.read_text()


async def test_develop_notes_stale_spec_leaves_a_stub(tmp_path: Path) -> None:
    """A spec whose **Issue revision** hash no longer matches the live issue gets a stub note.

    Develop already ran against whatever the spec said before it went stale, so
    writing nothing at all would leave no record that an implementation
    happened against it. No LLM call is made for a stale spec, but a short stub
    is appended instead of leaving the spec untouched.
    """
    from sova.core.steps.develop import _append_implementation_notes

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    original = "# Spec: Test task\n**Issue revision**: deadbeef0000\n\n## Solution\nPlan.\n"
    spec_file.write_text(original)

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock()
    mock_run = AsyncMock()

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    mock_invoke.assert_not_awaited()
    content = spec_file.read_text()
    assert content != original
    assert "## Implementation Notes" in content
    assert "changed after this spec was written" in content


async def test_develop_notes_stale_spec_preserves_existing_real_notes(tmp_path: Path) -> None:
    """A stale re-run must never overwrite real notes an earlier run already wrote.

    DevelopStep can run more than once per issue (retry, ``--force``, a second
    developer run in the handoff chain). ``append_spec_section`` replaces an
    existing section rather than appending to it, so without this guard the
    stub from a later stale run would erase the first run's real provenance.
    """
    from sova.core.steps.develop import _append_implementation_notes

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    original = (
        "# Spec: Test task\n**Issue revision**: deadbeef0000\n\n## Solution\nPlan.\n\n"
        "## Implementation Notes\nREAL NOTES: deviated by using X instead of Y.\n"
    )
    spec_file.write_text(original)

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock()
    mock_run = AsyncMock()

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    mock_invoke.assert_not_awaited()
    content = spec_file.read_text()
    assert content == original
    assert "REAL NOTES: deviated by using X instead of Y." in content
    assert "changed after this spec was written" not in content


async def test_develop_notes_unmatched_legacy_spec_leaves_a_distinct_stub(tmp_path: Path) -> None:
    """A legacy spec with no issue-revision marker whose title no longer matches gets a
    stub that says it could not be matched, not that the issue changed: there is no hash
    proving a real change, only a title that no longer lines up."""
    from sova.core.steps.develop import _append_implementation_notes

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    original = "# Spec: A different task entirely\n\n## Solution\nPlan.\n"
    spec_file.write_text(original)

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock()
    mock_run = AsyncMock()

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    mock_invoke.assert_not_awaited()
    content = spec_file.read_text()
    assert "## Implementation Notes" in content
    assert "could not be matched to the current issue" in content
    assert "changed after this spec was written" not in content


async def test_develop_notes_skipped_when_task_unavailable(tmp_path: Path) -> None:
    """With no ``ctx.task`` there is nothing to prove the spec current against, so it is not used.

    ``SyncStep`` fetches the task fail-open and a configured pipeline can omit
    it entirely, so ``ctx.task`` can still be ``None`` here. Failing closed
    keeps a possibly-stale spec out of the implementation notes instead of
    skipping the freshness check.
    """
    from sova.core.steps.develop import _append_implementation_notes

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    original = "# Spec: Test task\n\n## Solution\nPlan.\n"
    spec_file.write_text(original)

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)
    ctx.task = None

    mock_invoke = AsyncMock()
    mock_run = AsyncMock()

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    mock_invoke.assert_not_awaited()
    assert spec_file.read_text() == original


# ---------------------------------------------------------------------------
# ReviewerRole: _append_review_rationale
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# AddressReviewStep: _format_findings_prompt with spec context
# ---------------------------------------------------------------------------


def test_format_findings_with_spec_context() -> None:
    from sova.core.steps.address_review import _format_findings_prompt

    findings = [{"file": "api.py", "line": 10, "severity": 7, "category": "bug", "description": "Issue"}]
    prompt = _format_findings_prompt(findings, spec_context="## Design Decisions\nChose REST over GraphQL.")

    assert "Decision Context" in prompt
    assert "Chose REST over GraphQL" in prompt
    assert "api.py:10" in prompt


# ---------------------------------------------------------------------------
# _spec_helpers: _replace_section edge cases
# ---------------------------------------------------------------------------


def test_replace_section_heading_not_found(tmp_path: Path) -> None:
    """Covers _replace_section returning unchanged text when heading not found."""
    from sova.core.steps._spec_helpers import _replace_section

    text = "# Spec\n\n## Solution\nPlan.\n"
    result = _replace_section(text, "Nonexistent Heading", "New content")
    assert result == text


def test_replace_section_last_section(tmp_path: Path) -> None:
    """Covers _replace_section when the target is the last section (no next heading)."""
    from sova.core.steps._spec_helpers import _replace_section

    text = "# Spec\n\n## Solution\nPlan.\n\n## Design Decisions\nOld decisions.\n"
    result = _replace_section(text, "Design Decisions", "New decisions.")
    assert "New decisions." in result
    assert "Old decisions." not in result
    assert "## Solution" in result


# ---------------------------------------------------------------------------
# Spec lookup uses project_dir, not working_dir (worktree isolation)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# AddressReviewStep: _load_spec_for_context
# ---------------------------------------------------------------------------


def test_load_spec_for_context_returns_sections(tmp_path: Path) -> None:
    from sova.core.steps.address_review import _load_spec_for_context

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec\n\n## Design Decisions\nChose REST.\n\n## Implementation Notes\nUsed factory.\n")

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)
    result = _load_spec_for_context(ctx)

    assert "Chose REST" in result
    assert "Used factory" in result


def test_load_spec_for_context_no_spec(tmp_path: Path) -> None:
    from sova.core.steps.address_review import _load_spec_for_context

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)
    result = _load_spec_for_context(ctx)
    assert result == ""


def test_load_spec_for_context_exception_returns_empty(tmp_path: Path) -> None:
    from sova.core.steps.address_review import _load_spec_for_context

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)
    with patch(
        "sova.core.steps._spec_helpers.read_spec_sections",
        side_effect=OSError("disk error"),
    ):
        result = _load_spec_for_context(ctx)
    assert result == ""


# ---------------------------------------------------------------------------
# DevelopStep: _append_implementation_notes git failure paths
# ---------------------------------------------------------------------------


async def test_develop_notes_git_diff_fails(tmp_path: Path) -> None:
    """Covers the diff_result.success=False path in _append_implementation_notes."""
    from sova.core.steps.develop import _append_implementation_notes
    from sova.llm.models import LLMResult

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec: Test task\n\n## Solution\nPlan.\n\n## Design Decisions\nDecisions.\n")

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock(
        return_value=LLMResult(
            text="- Used fallback data",
            model="haiku",
            cost_usd=Decimal("0.005"),
            input_tokens=100,
            output_tokens=50,
        )
    )
    # diff fails, log succeeds
    diff_fail = MagicMock(success=False, stdout="")
    log_ok = MagicMock(success=True, stdout="abc123 feat: something")
    mock_run = AsyncMock(side_effect=[diff_fail, log_ok])

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    # Verify prompt contained fallback text
    prompt_arg = mock_invoke.call_args[0][0]
    assert "(unavailable)" in prompt_arg

    content = spec_file.read_text()
    assert "## Implementation Notes" in content


async def test_develop_notes_git_log_fails(tmp_path: Path) -> None:
    """Covers the log_result.success=False path in _append_implementation_notes."""
    from sova.core.steps.develop import _append_implementation_notes
    from sova.llm.models import LLMResult

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec: Test task\n\n## Solution\nPlan.\n\n## Design Decisions\nDecisions.\n")

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_invoke = AsyncMock(
        return_value=LLMResult(
            text="- Used fallback data",
            model="haiku",
            cost_usd=Decimal("0.005"),
            input_tokens=100,
            output_tokens=50,
        )
    )
    # diff succeeds, log fails
    diff_ok = MagicMock(success=True, stdout="file.py | 10 ++--")
    log_fail = MagicMock(success=False, stdout="")
    mock_run = AsyncMock(side_effect=[diff_ok, log_fail])

    with patch("sova.core.steps.develop.invoke", mock_invoke), patch("sova.core.steps.develop.run", mock_run):
        await _append_implementation_notes(ctx)

    prompt_arg = mock_invoke.call_args[0][0]
    assert "(no commits)" in prompt_arg


# ---------------------------------------------------------------------------
# DevelopStep.execute and validate_output
# ---------------------------------------------------------------------------


async def test_develop_step_execute_success(tmp_path: Path) -> None:
    """Covers DevelopStep.execute happy path including _append_implementation_notes call."""
    from sova.core.steps.develop import DevelopStep
    from sova.llm.models import LLMResult

    step = DevelopStep()
    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_result = LLMResult(
        text="done",
        model="sonnet",
        cost_usd=Decimal("0.60"),  # Increased above 0.50 threshold to avoid early_no_change_abort
        input_tokens=500,
        output_tokens=200,
        session_id="sess-1",
    )
    mock_invoke_cmd = AsyncMock(return_value=mock_result)
    mock_append = AsyncMock()

    with (
        patch("sova.core.steps.develop.dispatch_command", mock_invoke_cmd),
        patch("sova.core.steps.develop._append_implementation_notes", mock_append),
    ):
        result = await step.execute(ctx)

    assert result.success is True
    assert "Development completed" in result.summary
    mock_append.assert_awaited_once_with(ctx)


# ---------------------------------------------------------------------------
# ReviewerRole: _append_review_rationale edge cases
# ---------------------------------------------------------------------------


def test_reviewer_rationale_with_suggestion(tmp_path: Path) -> None:
    """Covers the f.suggestion branch in _append_review_rationale."""
    from sova.roles.reviewer import ReviewerRole, ReviewFinding, ReviewResult

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec\n\n## Solution\nPlan.\n")

    reviewer = ReviewerRole()
    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    review = ReviewResult(
        findings=[
            ReviewFinding(
                file="api.py",
                severity=8,
                category="security",
                description="SQL injection risk",
                line=42,
                suggestion="Use parameterized queries",
            ),
        ],
        summary="Security issue",
    )

    reviewer._append_review_rationale(ctx, review)

    content = spec_file.read_text()
    assert "SQL injection risk" in content
    assert "Use parameterized queries" in content


def test_reviewer_rationale_no_line_number(tmp_path: Path) -> None:
    """Covers the loc branch when finding has no line number."""
    from sova.roles.reviewer import ReviewerRole, ReviewFinding, ReviewResult

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec\n\n## Solution\nPlan.\n")

    reviewer = ReviewerRole()
    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    review = ReviewResult(
        findings=[
            ReviewFinding(
                file="config.py",
                severity=6,
                category="design",
                description="Missing validation",
                line=None,
            ),
        ],
        summary="Design issue",
    )

    reviewer._append_review_rationale(ctx, review)

    content = spec_file.read_text()
    assert "`config.py`" in content
    assert "Missing validation" in content


# ---------------------------------------------------------------------------
# Issue #247: Spec-mediated context compression
# ---------------------------------------------------------------------------


# ReviewerRole: omit issue body when spec sections exist


# DevelopStep: _load_spec_for_develop


def test_load_spec_for_develop_exception_returns_empty(tmp_path: Path) -> None:
    from sova.core.steps.develop import _load_spec_for_develop

    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)
    with patch("sova.core.spec_utils.read_spec", side_effect=OSError("disk error")):
        content, note = _load_spec_for_develop(ctx)
    assert content == ""
    assert note == ""


# DevelopStep: execute passes spec context as args


# AddressReviewStep: spec compression logging


async def test_address_review_logs_spec_compression(tmp_path: Path) -> None:
    from sova.core.steps.address_review import AddressReviewStep

    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    spec_file = specs_dir / "42-feature.md"
    spec_file.write_text("# Spec\n\n## Design Decisions\nChose REST.\n\n## Implementation Notes\nUsed factory.\n")

    step = AddressReviewStep()
    ctx = _make_ctx(project_dir=tmp_path, working_dir=tmp_path)

    mock_result = MagicMock()
    mock_result.cost_usd = Decimal("0.10")

    with (
        patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
        patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock, return_value=mock_result),
        patch(
            "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
        ) as snapshot,
        patch(
            "sova.core.steps.address_review._load_review_findings",
            return_value=[{"file": "a.py", "severity": 5, "category": "bug", "description": "Issue"}],
        ),
    ):
        mock_run.return_value = MagicMock(success=True, stdout="abc123")
        result = await step.execute(ctx)

    assert result.success is True
    assert "Addressed 1 review finding" in result.summary
    # A run with no PR reads only the handoff: GitHub is never asked.
    snapshot.assert_not_awaited()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(
    *,
    project_dir: Path,
    working_dir: Path,
    completed_steps: frozenset[str] | None = None,
) -> MagicMock:
    """Create a minimal mock ExecutionContext."""
    from sova.adapters.base import Task

    ctx = MagicMock()
    ctx.role = "developer"
    ctx.issue_number = "42"
    ctx.repo = "user/repo"
    ctx.base_branch = "main"
    ctx.task = Task(id="42", title="Test task", body="", state="in_progress", labels=[], url="")
    ctx.files_changed = ["src/main.py"]
    ctx.working_dir = working_dir
    ctx.project_dir = project_dir
    ctx.completed_steps = completed_steps or frozenset()
    ctx.pr_number = None
    ctx.complexity = None
    ctx.step_time_remaining = None
    ctx.cost_usd = Decimal("0")
    ctx.config = MagicMock()
    ctx.config.agent.max_budget = Decimal("5")
    ctx.config.check_cmd = ""
    ctx.config.develop.max_fix_cycles = 0
    ctx.config.develop.task_fetch_timeout = 15
    ctx.config.llm.routing = {}
    ctx.config.security.prompt_guard_threshold = 0.7

    # Make add_cost actually update cost_usd
    def add_cost(amount):
        ctx.cost_usd += amount

    ctx.add_cost = add_cost
    return ctx


def test_sova_baseline_dir_is_agent_artifact() -> None:
    """The commit step never stages `.sova/`, so it must not count as the agent's work (#1402)."""
    from sova.core.steps.commit import is_agent_artifact

    assert is_agent_artifact(".sova/test-baseline.json") is True
