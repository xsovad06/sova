"""Tests for sova.core.steps.spec, sova.dashboard.services.spec_service, and spec router."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig, RolesConfig, SpecConfig
from sova.core.context import ExecutionContext
from sova.core.spec_utils import compute_issue_revision_hash, find_spec_file
from sova.core.steps.spec import (
    _SPEC_PROMPT_TEMPLATE,
    SpecStep,
    _build_spec_prompt,
    _complexity_rank,
    _extract_complexity,
    _extract_spec_content,
    _load_project_context,
    _make_slug,
    _research_says_implemented,
    _sanitize_issue_number,
    _stamp_issue_revision,
    _text_has_open_questions,
)

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def _no_active_agent_on_the_issue():
    """/revise peeks at the process-wide agent registry, which an earlier test's agent can still occupy."""
    from unittest.mock import AsyncMock, patch

    from sova.runs import lifecycle as agent_lifecycle

    with patch.object(agent_lifecycle, "issue_conflict", new=AsyncMock(return_value=None)):
        yield


def _mock_adapter(state: TaskState = TaskState.TRIAGED) -> AsyncMock:
    adapter = AsyncMock()
    adapter.get_state.return_value = state
    adapter.get_task.return_value = Task(
        id="42",
        title="Test issue",
        body="Some description\n\n**Complexity**: moderate",
        state=state,
    )
    return adapter


def _make_ctx(
    tmp_path: Path,
    *,
    role: str = "researcher",
    spec_config: SpecConfig | None = None,
    **kwargs,
) -> ExecutionContext:
    config = ProjectConfig()
    if spec_config:
        config = ProjectConfig(spec=spec_config)
    defaults = {
        "project_dir": tmp_path,
        "config": config,
        "adapter": _mock_adapter(),
        "issue_number": "42",
        "role": role,
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class TestComplexityRank:
    def test_unknown_defaults_to_moderate(self) -> None:
        assert _complexity_rank("unknown") == _complexity_rank("moderate")


class TestExtractComplexity:
    def test_extracts_complexity(self) -> None:
        body = "Some text\n\n**Complexity**: complex\n\nMore text"
        assert _extract_complexity(body) == "complex"


class TestResearchSaysImplemented:
    def test_detects_already_fully_implemented(self) -> None:
        body = "## Research\n\nThe feature is already fully implemented in the codebase.\n"
        assert _research_says_implemented(body)

    def test_returns_false_with_normal_research(self) -> None:
        body = "## Research\n\nThis requires adding a new endpoint to the API.\n"
        assert not _research_says_implemented(body)


class TestTextHasOpenQuestions:
    def test_no_section_returns_false(self) -> None:
        assert not _text_has_open_questions("# Spec\n\n## Solution\n\nDo stuff\n")


class TestLoadProjectContext:
    def test_returns_empty_when_no_files(self, tmp_path: Path) -> None:
        assert _load_project_context(tmp_path) == ""

    def test_truncates_large_files(self, tmp_path: Path) -> None:
        rules_dir = tmp_path / ".claude" / "rules"
        rules_dir.mkdir(parents=True)
        (rules_dir / "architecture.md").write_text("x" * 9000)
        result = _load_project_context(tmp_path)
        assert "... (truncated)" in result

    def test_skips_unreadable_files(self, tmp_path: Path) -> None:
        agents = tmp_path / "AGENTS.md"
        agents.write_text("good content", encoding="utf-8")
        rules_dir = tmp_path / ".claude" / "rules"
        rules_dir.mkdir(parents=True)
        arch = rules_dir / "architecture.md"
        arch.write_bytes(b"\xff\xfe" + b"\x80" * 100)
        result = _load_project_context(tmp_path)
        assert "good content" in result
        assert "Architecture" not in result


class TestBuildSpecPrompt:
    def test_includes_project_context_when_dir_provided(self, tmp_path: Path) -> None:
        (tmp_path / "AGENTS.md").write_text("# Project conventions")
        result = _build_spec_prompt("42", "Test", "Body", project_dir=tmp_path)
        assert "Project conventions" in result


class TestMakeSlug:
    def test_simple_title(self) -> None:
        assert _make_slug("Add user authentication") == "add-user-authentication"

    def test_truncates_long_title(self) -> None:
        slug = _make_slug("A" * 100)
        assert len(slug) <= 40


class TestExtractSpecContent:
    def test_returns_full_text_as_fallback(self) -> None:
        text = "Just some text without a spec heading or fence."
        result = _extract_spec_content(text)
        assert result == text

    def test_handles_empty_text(self) -> None:
        assert _extract_spec_content("") == ""

    ROBOT = "\U0001f916"
    FOOTER = "Generated with [Claude Code](https://claude.com/claude-code)"

    @pytest.mark.parametrize(
        "tail",
        [
            "\n\n" + FOOTER,
            "\n\n" + ROBOT + " " + FOOTER + "\n",
            "\n\n---\n\n" + FOOTER,
            "\n\n---\n" + ROBOT + " **" + FOOTER.upper() + "**  \n\nCo-Authored-By: Claude <noreply@anthropic.com>\n",
            "\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        ],
    )
    def test_strips_trailing_attribution_footer(self, tail: str) -> None:
        body = "# Spec: Test\n\n## Solution\n\nDo it."
        assert _extract_spec_content(body + tail) == body
        assert _extract_spec_content("```markdown\n" + body + tail + "\n```\n") == body

    def test_keeps_legitimate_trailing_separator(self) -> None:
        text = "# Spec: Test\n\nBody.\n\n---"
        assert _extract_spec_content(text) == text

    def test_prompt_forbids_attribution_footer(self) -> None:
        assert "attribution footer" in _SPEC_PROMPT_TEMPLATE


class TestStampIssueRevision:
    def test_prepends_when_no_heading_at_all(self) -> None:
        content = "## Solution\n\nDo it.\n"
        stamped = _stamp_issue_revision(content, "Test", "Body")
        expected = compute_issue_revision_hash("Test", "Body")
        assert stamped.startswith(f"**Issue revision**: {expected}")


class TestFindSpecFile:
    def test_returns_none_when_no_match(self, tmp_path: Path) -> None:
        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "99-other.md"
        spec.write_text("# Spec")
        assert find_spec_file("42", project_dir=tmp_path) is None


# ---------------------------------------------------------------------------
# SpecStep
# ---------------------------------------------------------------------------


class TestSanitizeIssueNumber:
    def test_strips_forward_slash(self) -> None:
        assert _sanitize_issue_number("../etc/passwd") == "etcpasswd"


class TestSpecStep:
    async def test_can_skip_when_threshold_never(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, spec_config=SpecConfig(threshold="never"))
        step = SpecStep()
        assert await step.can_skip(ctx)

    async def test_cannot_skip_when_threshold_always(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, spec_config=SpecConfig(threshold="always"))
        step = SpecStep()
        assert not await step.can_skip(ctx)

    async def test_skips_when_task_below_threshold(self, tmp_path: Path) -> None:
        # Task is "trivial", threshold is "moderate" -> skip
        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="**Complexity**: trivial", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(tmp_path, spec_config=SpecConfig(threshold="moderate"), adapter=adapter)
        step = SpecStep()
        assert await step.can_skip(ctx)

    async def test_skips_when_research_says_implemented(self, tmp_path: Path) -> None:
        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42",
            title="Test",
            body="## Research\n\nThis is already fully implemented.\n\n**Complexity**: moderate",
            state=TaskState.TRIAGED,
        )
        ctx = _make_ctx(tmp_path, spec_config=SpecConfig(threshold="always"), adapter=adapter)
        step = SpecStep()
        assert await step.can_skip(ctx)

    async def test_execute_stamps_issue_revision_hash(self, tmp_path: Path) -> None:
        """Written spec carries an **Issue revision** line matching the issue's title/body."""
        from sova.llm.models import LLMResult

        (tmp_path / ".claude" / "agent-control").mkdir(parents=True, exist_ok=True)

        adapter = _mock_adapter()
        title, body = "Add widget feature", "Add a widget.\n\n**Complexity**: simple"
        adapter.get_task.return_value = Task(id="42", title=title, body=body, state=TaskState.TRIAGED)
        ctx = _make_ctx(
            tmp_path,
            spec_config=SpecConfig(auto_approve_simple=True),
            adapter=adapter,
        )

        step = SpecStep()
        spec_text = (
            "# Spec: Add widget feature\n\n"
            "**Status**: draft\n**Complexity**: simple\n\n"
            "## Solution\n\nAdd the widget.\n"
        )
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=200
        )
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result):
            await step.execute(ctx)

        spec_path = find_spec_file("42", project_dir=tmp_path)
        assert spec_path is not None
        expected = compute_issue_revision_hash(title, body)
        assert f"**Issue revision**: {expected}" in spec_path.read_text()

    async def test_execute_honors_researcher_model(self, tmp_path: Path) -> None:
        """roles.researcher_model drives this step, matching ResearchStep (#1129)."""
        from sova.llm.models import LLMResult

        (tmp_path / ".claude" / "agent-control").mkdir(parents=True, exist_ok=True)

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="body\n\n**Complexity**: simple", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(
            tmp_path,
            adapter=adapter,
            config=ProjectConfig(
                spec=SpecConfig(auto_approve_simple=True),
                roles=RolesConfig(researcher_model="custom-researcher-model"),
            ),
        )

        step = SpecStep()
        llm_result = LLMResult(
            text="# Spec: Test\n\n**Status**: draft\n**Complexity**: simple\n\n## Solution\n\nDo things.\n",
            model="sonnet",
            cost_usd=Decimal("0.05"),
            input_tokens=100,
            output_tokens=200,
        )
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke:
            await step.execute(ctx)

        assert mock_invoke.call_args.kwargs["model"] == "custom-researcher-model"

    async def test_execute_success_auto_approve(self, tmp_path: Path) -> None:
        from sova.llm.models import LLMResult

        (tmp_path / ".claude" / "agent-control").mkdir(parents=True, exist_ok=True)

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Simple task", body="Do it.\n\n**Complexity**: simple", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(
            tmp_path,
            spec_config=SpecConfig(auto_approve_simple=True),
            adapter=adapter,
        )
        step = SpecStep()

        spec_text = "# Spec: Simple task\n\n**Status**: draft\n**Complexity**: simple\n\n## Solution\n\nDo stuff\n"
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=50
        )
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await step.execute(ctx)

        assert result.success
        assert "auto-approved" in result.summary

        spec_path = find_spec_file("42", project_dir=tmp_path)
        assert spec_path is not None
        assert spec_path.read_text().count("**Status**: approved") == 1

        import json

        handoff_files = list((tmp_path / ".claude" / "agent-control").glob("handoff*.json"))
        assert handoff_files, "Expected handoff file to be written for auto-approve"
        handoff = json.loads(handoff_files[0].read_text())
        actions = handoff.get("next_actions", [])
        develop_action = next((a for a in actions if a["id"] == "develop"), None)
        assert develop_action is not None, "Expected 'develop' action in handoff"
        assert develop_action["auto_execute"] is True, "develop action must have auto_execute=True"

    async def test_execute_auto_approve_no_status_line(self, tmp_path: Path) -> None:
        """Auto-approve fails when spec has no Status line at all."""
        from sova.llm.models import LLMResult

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="body\n\n**Complexity**: simple", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(
            tmp_path,
            spec_config=SpecConfig(auto_approve_simple=True),
            adapter=adapter,
        )
        step = SpecStep()

        spec_text = "# Spec: Test\n\n**Complexity**: simple\n\n## Solution\n\nDo stuff\n"
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=50
        )
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await step.execute(ctx)

        assert not result.success
        assert "status line not found" in result.summary.lower()

    async def test_execute_auto_approve_status_write_fails(self, tmp_path: Path) -> None:
        """Auto-approve reports failure when rewriting the Status line raises OSError."""
        from sova.core.steps import spec as spec_module
        from sova.llm.models import LLMResult

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="body\n\n**Complexity**: simple", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(
            tmp_path,
            spec_config=SpecConfig(auto_approve_simple=True),
            adapter=adapter,
        )
        step = SpecStep()

        spec_text = "# Spec: Test\n\n**Status**: draft\n**Complexity**: simple\n\n## Solution\n\nDo stuff\n"
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=50
        )
        real_write_spec_file = spec_module._write_spec_file
        written: list[Path] = []

        def write_then_track(*args: object, **kwargs: object) -> Path:
            path = real_write_spec_file(*args, **kwargs)  # type: ignore[arg-type]
            written.append(path)
            return path

        real_write_text = Path.write_text

        def failing_write_text(self: Path, *args: object, **kwargs: object) -> int:
            if self in written:
                raise OSError("disk full")
            return real_write_text(self, *args, **kwargs)  # type: ignore[arg-type]

        with (
            patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result),
            patch("sova.core.steps.spec._write_spec_file", side_effect=write_then_track),
            patch.object(Path, "write_text", failing_write_text),
        ):
            result = await step.execute(ctx)

        assert written
        assert not result.success
        assert result.summary == "Failed to update spec file"
        assert "disk full" in (result.error or "")

    async def test_execute_runtime_error(self, tmp_path: Path) -> None:
        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(id="42", title="Test", body="body", state=TaskState.TRIAGED)
        ctx = _make_ctx(tmp_path, adapter=adapter)
        step = SpecStep()

        with patch(
            "sova.core.steps.spec.invoke",
            new_callable=AsyncMock,
            side_effect=RuntimeError("CLI failed"),
        ):
            result = await step.execute(ctx)

        assert not result.success
        assert "CLI failed" in result.error

    async def test_execute_includes_task_body_in_prompt(self, tmp_path: Path) -> None:
        """Step passes the issue body to the LLM prompt."""
        from sova.llm.models import LLMResult

        (tmp_path / ".claude" / "agent-control").mkdir(parents=True, exist_ok=True)

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42",
            title="Test",
            body="Custom body with details.\n\n## Research\n\nFindings here.\n\n**Complexity**: simple",
            state=TaskState.TRIAGED,
        )
        ctx = _make_ctx(
            tmp_path,
            spec_config=SpecConfig(auto_approve_simple=True),
            adapter=adapter,
        )
        step = SpecStep()

        spec_text = "# Spec: Test\n\n**Status**: draft\n**Complexity**: simple\n\n## Solution\n\nDo stuff\n"
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=50
        )
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke:
            await step.execute(ctx)

        prompt = mock_invoke.call_args[0][0]
        assert "Custom body with details" in prompt
        assert "Findings here" in prompt

    async def test_execute_empty_llm_response(self, tmp_path: Path) -> None:
        """Step fails gracefully when LLM returns empty text."""
        from sova.llm.models import LLMResult

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(id="42", title="Test", body="body", state=TaskState.TRIAGED)
        ctx = _make_ctx(tmp_path, adapter=adapter)
        step = SpecStep()

        llm_result = LLMResult(text="", model="sonnet", cost_usd=Decimal("0.05"), input_tokens=100, output_tokens=0)
        with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await step.execute(ctx)

        assert not result.success
        assert "empty" in result.error.lower()

    async def test_execute_write_spec_ioerror(self, tmp_path: Path) -> None:
        """IOError during spec file write returns graceful failure with cost."""
        from sova.llm.models import LLMResult

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="body\n\n**Complexity**: simple", state=TaskState.TRIAGED
        )
        ctx = _make_ctx(tmp_path, adapter=adapter)
        step = SpecStep()

        spec_text = "# Spec: Test\n\n**Status**: draft\n**Complexity**: simple\n"
        llm_result = LLMResult(
            text=spec_text, model="sonnet", cost_usd=Decimal("0.04"), input_tokens=100, output_tokens=50
        )
        with (
            patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result),
            patch("sova.core.steps.spec._write_spec_file", side_effect=IOError("disk full")),
        ):
            result = await step.execute(ctx)

        assert not result.success
        assert "Failed to write spec file" in result.summary
        assert result.cost_usd == Decimal("0.04")

    async def test_validate_output_fails(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        step = SpecStep()
        gate = await step.validate_output(ctx)
        assert not gate.passed

    async def test_step_name(self) -> None:
        step = SpecStep()
        assert step.name == "spec"


# ---------------------------------------------------------------------------
# Step registry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Spec service
# ---------------------------------------------------------------------------


class TestSpecService:
    def test_read_spec(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import read_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        (specs_dir / "42-test-feature.md").write_text(
            "# Spec: Test Feature\n\n"
            "**Issue**: #42\n"
            "**Status**: draft\n"
            "**Created**: 2026-06-17\n"
            "**Complexity**: moderate\n\n"
            "## Problem\n\nSome problem\n\n"
            "## Open Questions\n\n- Question 1?\n- Question 2?\n"
        )

        result = read_spec("42", project_dir=tmp_path)
        assert result is not None
        assert result["status"] == "draft"
        assert result["complexity"] == "moderate"
        assert result["created"] == "2026-06-17"
        assert result["title"] == "Test Feature"
        assert result["has_open_questions"]
        assert len(result["open_questions"]) == 2

    def test_approve_spec_not_found(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import approve_spec

        result = approve_spec("99", project_dir=tmp_path)
        assert "error" in result

    def test_reject_spec(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import reject_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n")

        result = reject_spec("42", project_dir=tmp_path)
        assert result["status"] == "rejected"
        assert "**Status**: rejected" in spec.read_text()

    def test_list_all_specs_sort_within_status(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import list_all_specs

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        (specs_dir / "10-old.md").write_text("# Spec\n\n**Status**: draft\n**Created**: 2026-06-10\n")
        (specs_dir / "20-new.md").write_text("# Spec\n\n**Status**: draft\n**Created**: 2026-06-20\n")

        results = list_all_specs(project_dir=tmp_path)
        assert len(results) == 2
        # Newest first within the draft group
        assert results[0]["issue_number"] == "20"
        assert results[1]["issue_number"] == "10"

    def test_reject_spec_not_found(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import reject_spec

        result = reject_spec("99", project_dir=tmp_path)
        assert "error" in result

    def test_reject_spec_non_draft_non_rejected(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import reject_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: approved\n**Complexity**: simple\n")

        result = reject_spec("42", project_dir=tmp_path)
        assert "error" in result
        assert "cannot reject" in result["error"]

    def test_iter_all_specs_skips_non_md_files(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import list_all_specs

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        (specs_dir / "42-draft.md").write_text("# Spec\n\n**Status**: draft\n")
        (specs_dir / "notes.txt").write_text("not a spec")

        results = list_all_specs(project_dir=tmp_path)
        assert len(results) == 1

    def test_iter_all_specs_skips_no_issue_prefix(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import list_all_specs

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        (specs_dir / "no-issue-number.md").write_text("# Spec\n\n**Status**: draft\n")

        results = list_all_specs(project_dir=tmp_path)
        assert results == []

    def test_iter_all_specs_handles_parse_error(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import list_all_specs

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        (specs_dir / "42-good.md").write_text("# Spec\n\n**Status**: draft\n")

        with patch("sova.dashboard.services.spec_service.parse_spec", side_effect=ValueError("bad")):
            results = list_all_specs(project_dir=tmp_path)
        assert results == []

    def test_write_answers_no_spec_file(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import write_answers

        with capture_logs() as logs:
            result = write_answers("99", {"0": "answer"}, project_dir=tmp_path)

        assert result == "no_spec"
        assert list(tmp_path.rglob("*")) == []
        assert [e for e in logs if e["log_level"] == "warning"] == []

    @pytest.mark.parametrize(
        "original",
        [
            "# Spec\n\n**Status**: draft\n",
            "# Spec\n\n**Status**: draft\n\n## Open Questions\n\n",
            "# Spec\n\n**Status**: draft\n\n## Open Questions\n\nNone.\n",
        ],
        ids=["no-section", "empty-section", "none"],
    )
    def test_write_answers_no_questions(self, tmp_path: Path, original: str) -> None:
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text(original)

        result = write_answers("42", {"0": "answer"}, project_dir=tmp_path)

        assert result == "no_questions"
        assert spec.read_text() == original

    @pytest.mark.parametrize(
        ("answers", "question_count"),
        [
            ({"0": "a"}, 3),
            ({"0": "a"}, 1),
            ({"2": "a"}, None),
            ({"-1": "a"}, None),
            ({"first": "a"}, None),
        ],
        ids=["page-saw-more", "page-saw-fewer", "position-past-end", "negative-position", "non-numeric-position"],
    )
    def test_write_answers_refuses_answers_that_no_longer_fit(
        self, tmp_path: Path, answers: dict[str, str], question_count: int | None
    ) -> None:
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        original = "# Spec\n\n## Open Questions\n\n- Q1?\n- Q2?\n"
        spec.write_text(original)

        result = write_answers("42", answers, project_dir=tmp_path, question_count=question_count)

        assert result == "count_changed"
        assert spec.read_text() == original

    @pytest.mark.parametrize(
        ("submitted", "stored"),
        [
            ("Use X\nbecause Y", "Use X\nbecause Y"),
            ("Do both:\n1. first step\n2. second step", "Do both:\n1. first step\n2. second step"),
            ("Options:\n- one\n- two\n  - nested", "Options:\n- one\n- two\n  - nested"),
            ("Para one\n\n\nPara two", "Para one\n\n\nPara two"),
            ("Line one  \r\nLine two\t\r\n", "Line one\nLine two"),
            ("\n  \nstarts empty", "starts empty"),
            ("A: starts with the marker\nA: twice", "A: starts with the marker\nA: twice"),
            ("## Not a heading\n# Nor this", "## Not a heading\n# Nor this"),
            ("  leading spaces kept", "  leading spaces kept"),
        ],
        ids=[
            "newlines",
            "numbered-list",
            "bullets",
            "blank-lines",
            "crlf-and-trailing-whitespace",
            "leading-blank-lines-dropped",
            "starts-with-marker",
            "heading-lines",
            "leading-spaces",
        ],
    )
    def test_multi_line_answer_round_trips(self, tmp_path: Path, submitted: str, stored: str) -> None:
        from sova.core.spec_utils import extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n## Open Questions\n\n1. First?\n2. Second?\n3. Third?\n\n## Design Decisions\n\nD\n")

        result = write_answers("42", {"1": submitted}, project_dir=tmp_path, question_count=3)

        text = spec.read_text()
        assert result == "written"
        questions = extract_open_questions(text)
        assert [q["text"] for q in questions] == ["First?", "Second?", "Third?"]
        assert [q["answer"] for q in questions] == ["", stored, ""]
        assert text.endswith("\n## Design Decisions\n\nD\n")

    def test_an_unclosed_fence_in_an_answer_does_not_swallow_later_sections(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import _extract_section, extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n## Open Questions\n\n1. First?\n\n## Design Decisions\n\nD\n")

        write_answers("42", {"0": "Run:\n```bash\nmake check"}, project_dir=tmp_path)

        text = spec.read_text()
        assert _extract_section(text, "Design Decisions") == "D"
        assert extract_open_questions(text)[0]["answer"] == "Run:\n```bash\nmake check\n```"

    @pytest.mark.parametrize(
        "answer",
        ["```bash\nmake check\n```", "~~~\nmake check\n~~~\nthen push", "  ```bash\nmake check\n```"],
        ids=["backtick-fence", "tilde-fence-then-text", "indented-fence"],
    )
    def test_an_answer_starting_with_a_fence_round_trips_and_keeps_later_sections(
        self, tmp_path: Path, answer: str
    ) -> None:
        from sova.core.spec_utils import _extract_section, extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n## Open Questions\n\n1. First?\n2. Second?\n\n## Design Decisions\n\nD\n")

        result = write_answers("42", {"0": answer}, project_dir=tmp_path, question_count=2)

        text = spec.read_text()
        assert result == "written"
        assert _extract_section(text, "Design Decisions") == "D"
        questions = extract_open_questions(text)
        assert [q["text"] for q in questions] == ["First?", "Second?"]
        assert [q["answer"] for q in questions] == [answer, ""]
        assert write_answers("42", {"0": answer}, project_dir=tmp_path, question_count=2) == "written"
        assert spec.read_text() == text

    def test_a_question_with_sub_points_keeps_them_when_answered(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text(
            "# Spec\n\n## Open Questions\n\n1. **Storage**: which backend?\n   - SQLite\n\n   - Postgres\n2. Next?\n"
        )
        assert [q["text"] for q in extract_open_questions(spec.read_text())] == [
            "**Storage**: which backend?\n- SQLite\n\n- Postgres",
            "Next?",
        ]

        write_answers("42", {"0": "SQLite\n- simpler"}, project_dir=tmp_path)

        assert spec.read_text() == (
            "# Spec\n\n## Open Questions\n\n1. Q: **Storage**: which backend?\n   - SQLite\n\n   - Postgres\n\n"
            "   A: SQLite\n   - simpler\n2. Next?\n"
        )
        questions = extract_open_questions(spec.read_text())
        assert [q["answer"] for q in questions] == ["SQLite\n- simpler", ""]

    def test_answering_a_question_with_lettered_options_keeps_them_in_the_question(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n## Open Questions\n\n1. Which approach?\n   A: Do X\n   B: Do Y\n2. Next?\n")

        write_answers("42", {"0": "Do X, then Y"}, project_dir=tmp_path, question_count=2)
        first = spec.read_text()
        write_answers("42", {"0": "Only X\nA: later"}, project_dir=tmp_path, question_count=2)

        assert first == (
            "# Spec\n\n## Open Questions\n\n1. Q: Which approach?\n   A\\: Do X\n   B: Do Y\n\n"
            "   A: Do X, then Y\n2. Next?\n"
        )
        assert [(q["text"], q["answer"]) for q in extract_open_questions(first)][0] == (
            "Which approach?\nA: Do X\nB: Do Y",
            "Do X, then Y",
        )
        assert [(q["text"], q["answer"]) for q in extract_open_questions(spec.read_text())] == [
            ("Which approach?\nA: Do X\nB: Do Y", "Only X\nA: later"),
            ("Next?", ""),
        ]

    def test_notes_in_the_section_survive_a_rewrite(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text(
            "# Spec\n\n## Open Questions\n\n"
            "(answer these first)\n"
            "   note detail\n"
            "- First?\n"
            "-\n"
            "(another note)\n"
            "- Second?\n"
        )

        write_answers("42", {"1": "Yes"}, project_dir=tmp_path, question_count=2)

        text = spec.read_text()
        assert text == (
            "# Spec\n\n## Open Questions\n\n"
            "(answer these first)\n"
            "   note detail\n\n"
            "1. First?\n\n"
            "-\n\n"
            "(another note)\n\n"
            "2. Q: Second?\n   A: Yes\n"
        )
        assert [(q["text"], q["answer"]) for q in extract_open_questions(text)] == [
            ("First?", ""),
            ("Second?", "Yes"),
        ]

    def test_a_crlf_spec_keeps_its_line_endings(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import extract_open_questions
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        before = b"# Spec\r\n\r\n**Status**: draft\r\n\r\n## Open Questions\r\n\r\n"
        after = b"\r\n\r\n## Design Decisions\r\n\r\nD\r\n"
        spec.write_bytes(before + b"- First?\r\n- Second?" + after)

        result = write_answers("42", {"0": "Yes\nbecause"}, project_dir=tmp_path, question_count=2)

        assert result == "written"
        assert spec.read_bytes() == before + b"1. Q: First?\r\n   A: Yes\r\n   because\r\n2. Second?" + after
        assert [q["answer"] for q in extract_open_questions(spec.read_text())] == ["Yes\nbecause", ""]

    def test_extract_open_questions_skips_paren_lines(self) -> None:
        from sova.core.spec_utils import extract_open_questions

        text = "## Open Questions\n\n(this is a note)\n- Real question?\n"
        questions = extract_open_questions(text)
        assert len(questions) == 1
        assert questions[0]["text"] == "Real question?"
        assert questions[0]["answer"] == ""

    def test_extract_open_questions_qa_format_with_complex_answer(self) -> None:
        """Non-greedy split on first ' A: ' preserves complex answers with parentheses."""
        from sova.core.spec_utils import extract_open_questions

        text = "## Open Questions\n\n- Q: Which approach? A: Option 1 (sounddevice + POST to /transcribe)\n"
        questions = extract_open_questions(text)
        assert len(questions) == 1
        assert questions[0]["text"] == "Which approach?"
        assert questions[0]["answer"] == "Option 1 (sounddevice + POST to /transcribe)"

    def test_extract_open_questions_qa_no_question_text(self) -> None:
        """Pinning: a degenerate 'Q: A: answer' line with no question text is kept unsplit.

        The original ``^Q:\\s*(.+?)\\s+A:\\s*(.+)$`` regex requires a
        non-empty question-text group before the whitespace-A: separator;
        with only one space between 'Q:' and 'A:' there is no room for
        both, so the regex never matched and the whole line was kept as
        the question text with no answer extracted.
        """
        from sova.core.spec_utils import extract_open_questions

        text = "## Open Questions\n\n- Q: A: some answer\n"
        questions = extract_open_questions(text)
        assert len(questions) == 1
        assert questions[0]["text"] == "A: some answer"
        assert questions[0]["answer"] == ""

    def test_approve_spec_read_failure(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import approve_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n")

        with patch.object(Path, "read_text", side_effect=OSError("disk error")):
            result = approve_spec("42", project_dir=tmp_path)
        assert "error" in result
        assert "Failed to read" in result["error"]

    def test_approve_spec_write_failure(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import approve_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n")

        with patch("sova.core.spec_utils.write_text_atomic", side_effect=OSError("read-only fs")):
            result = approve_spec("42", project_dir=tmp_path)
        assert "error" in result
        assert "Failed to write" in result["error"]
        assert spec.read_text(encoding="utf-8") == "# Spec\n\n**Status**: draft\n"

    def test_reject_spec_read_failure(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import reject_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n")

        with patch.object(Path, "read_text", side_effect=OSError("disk error")):
            result = reject_spec("42", project_dir=tmp_path)
        assert "error" in result
        assert "Failed to read" in result["error"]

    def test_reject_spec_write_failure(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import reject_spec

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n")

        with patch.object(Path, "write_text", side_effect=OSError("read-only fs")):
            result = reject_spec("42", project_dir=tmp_path)
        assert "error" in result
        assert "Failed to write" in result["error"]

    def test_write_answers_read_failure(self, tmp_path: Path) -> None:
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        original = "# Spec\n\n**Status**: draft\n\n## Open Questions\n\n- Q1?\n"
        spec.write_text(original)

        with capture_logs() as logs, patch.object(Path, "open", side_effect=OSError("disk error")):
            result = write_answers("42", {"0": "answer"}, project_dir=tmp_path)

        assert result == "read_failed"
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["spec.write_answers.read_failed"]
        assert spec.read_text() == original

    def test_write_answers_keeps_unanswered_items_and_structure_byte_identical(self, tmp_path: Path) -> None:
        """Answering one question never renumbers, strips or rewraps the other lines of the section."""
        from sova.dashboard.services.spec_service import write_answers

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec = specs_dir / "42-test.md"
        untouched = (
            "2FA or SSO?\n"
            "**Storage**: which?\n"
            "1.5x faster?\n"
            "\n"
            "### Group\n"
            "| a | b |\n"
            "| - | - |\n"
            "\n"
            "```yaml\n"
            "A: 1\n"
            "\n"
            "- not a question\n"
            "```\n"
        )
        spec.write_text(f"# Spec\n\n## Open Questions\n\n1. Which DB?\n\n{untouched}\n## Next\n\ntext\n")

        result = write_answers("42", {"0": "SQLite"}, project_dir=tmp_path, question_count=4)

        assert result == "written"
        text = spec.read_text()
        assert text.startswith("# Spec\n\n## Open Questions\n\n1. Q: Which DB?\n   A: SQLite\n")
        for block in ("2FA or SSO?\n**Storage**: which?\n1.5x faster?\n", "### Group\n| a | b |\n| - | - |\n"):
            assert block in text
        assert "```yaml\nA: 1\n\n- not a question\n```\n" in text
        assert text.endswith("\n## Next\n\ntext\n")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestSpecConfig:
    def test_threshold_validation(self) -> None:
        # Valid values should work
        for value in ("always", "trivial", "simple", "moderate", "complex", "never"):
            config = SpecConfig(threshold=value)
            assert config.threshold == value

    def test_invalid_threshold_raises(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SpecConfig(threshold="invalid")

    def test_settings_group_exists(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS

        assert "spec" in GROUPS
        assert "spec" in GROUP_ORDER

    def test_loader_includes_spec(self) -> None:
        from sova.config.loader import _NESTED_SECTIONS

        assert "spec" in _NESTED_SECTIONS


# ---------------------------------------------------------------------------
# Router endpoints
# ---------------------------------------------------------------------------


class TestSpecRouter:
    @pytest.fixture()
    def _spec_dir(self, tmp_path: Path) -> Path:
        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        return specs_dir

    async def test_approve_clears_handoff_after_spawn(self, tmp_path: Path, _spec_dir: Path) -> None:
        """Handoff is only cleared AFTER start_agent succeeds."""
        spec = _spec_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n**Complexity**: simple\n")

        from sova.dashboard.routers.spec import approve_spec
        from sova.dashboard.services import spec_service
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        call_order: list[str] = []

        with (
            patch.object(spec_service, "approve_spec", return_value={"status": "approved"}),
            patch.object(spec_service, "write_answers"),
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(
                agent_lifecycle,
                "start_agent",
                new_callable=AsyncMock,
                return_value={"pid": 123},
                side_effect=lambda *a, **kw: call_order.append("start_agent") or {"pid": 123},
            ),
            patch.object(
                handoff_store,
                "clear_handoff",
                side_effect=lambda **kw: call_order.append("clear_handoff"),
            ),
        ):
            result = await approve_spec("42", project_dir=tmp_path)

        assert "agent" in result
        assert call_order == ["start_agent", "clear_handoff"]

    async def test_approve_passes_answers(self, _spec_dir: Path) -> None:
        """Approve endpoint passes answers to write_answers."""
        spec = _spec_dir / "42-test.md"
        spec.write_text("# Spec\n\n**Status**: draft\n**Complexity**: simple\n")

        from sova.dashboard.routers.spec import ApproveRequest, approve_spec
        from sova.dashboard.services import spec_service
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        with (
            patch.object(spec_service, "approve_spec", return_value={"status": "approved"}),
            patch.object(spec_service, "write_answers", return_value=spec_service.AnswerWrite.WRITTEN) as mock_write,
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock, return_value={"pid": 1}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            req = ApproveRequest(answers={"0": "Use X"}, question_count=2)
            await approve_spec("42", project_dir=_spec_dir.parent.parent, req=req)

        mock_write.assert_called_once_with("42", {"0": "Use X"}, _spec_dir.parent.parent, question_count=2)

    def test_answers_without_a_question_count_are_refused(self) -> None:
        from pydantic import ValidationError

        from sova.dashboard.routers.spec import ApproveRequest

        with pytest.raises(ValidationError, match="question_count is required"):
            ApproveRequest(answers={"0": "Use X"})
        assert ApproveRequest().question_count is None
        assert ApproveRequest(answers={"0": "Use X"}, question_count=1).question_count == 1

    async def test_approve_refuses_when_the_spec_write_fails(self, _spec_dir: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import ApproveRequest, approve_spec
        from sova.runs import lifecycle as agent_lifecycle

        spec = _spec_dir / "42-test.md"
        original = "# Spec\n\n**Status**: draft\n\n## Open Questions\n\n- Q1?\n"
        spec.write_text(original)

        with (
            patch("sova.utils.files.os.replace", side_effect=OSError("disk full")),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock) as start,
        ):
            with pytest.raises(HTTPException) as excinfo:
                await approve_spec(
                    "42",
                    project_dir=_spec_dir.parent.parent,
                    req=ApproveRequest(answers={"0": "Use X"}, question_count=1),
                )

        assert excinfo.value.status_code == 503
        assert excinfo.value.detail == "Failed to write the answers into the spec file"
        assert spec.read_text() == original
        start.assert_not_called()

    async def test_reject_spec_not_found(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import reject_spec
        from sova.dashboard.services import spec_service
        from sova.runs import handoff_store

        with (
            patch.object(spec_service, "reject_spec", return_value={"error": "Not found"}),
            patch.object(handoff_store, "clear_handoff") as mock_clear,
        ):
            with pytest.raises(HTTPException):
                await reject_spec("99", tmp_path)

        mock_clear.assert_not_called()

    async def test_list_pending_endpoint(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import list_pending
        from sova.dashboard.services import spec_service

        with patch.object(
            spec_service,
            "list_pending_specs",
            return_value=[{"issue_number": "42", "status": "draft"}],
        ):
            result = await list_pending(tmp_path)

        assert len(result["specs"]) == 1
        assert result["specs"][0]["status"] == "draft"

    async def test_get_spec_endpoint(self, tmp_path: Path) -> None:
        from sova.core import spec_utils
        from sova.dashboard.routers.spec import get_spec
        from sova.dashboard.services import spec_service

        project = tmp_path / "project"
        drift = {"status": "drifted", "files": ["src/app/models.py"]}
        with (
            patch.object(
                spec_utils,
                "read_spec",
                return_value={"issue_number": "42", "status": "draft", "raw_content": "SPEC"},
            ) as mock_read,
            patch.object(spec_service, "spec_drift", new=AsyncMock(return_value=drift)) as mock_drift,
        ):
            result = await get_spec("42", project)

        assert result["issue_number"] == "42"
        assert result["drift"] == drift
        # The route's project reaches both reads: the spec service never falls back to the request contextvar.
        mock_read.assert_called_once_with("42", project)
        mock_drift.assert_awaited_once_with("SPEC", "draft", project_dir=project, issue_number="42")

    async def test_get_spec_not_found(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.core import spec_utils
        from sova.dashboard.routers.spec import get_spec

        with patch.object(spec_utils, "read_spec", return_value=None):
            with pytest.raises(HTTPException) as exc_info:
                await get_spec("99", tmp_path)
        assert exc_info.value.status_code == 404

    async def test_approve_spec_not_found(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import approve_spec
        from sova.dashboard.services import spec_service

        with patch.object(spec_service, "approve_spec", return_value={"error": "Not found"}):
            with pytest.raises(HTTPException) as exc_info:
                await approve_spec("99", project_dir=tmp_path)
        assert exc_info.value.status_code == 404

    async def test_skip_blocks_agent_on_transition_failure(self, tmp_path: Path) -> None:
        """skip_spec answers 502 and does not spawn developer when transition fails."""
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import skip_spec
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        mock_adapter = AsyncMock()
        mock_adapter.transition_state.side_effect = RuntimeError("API error")

        with (
            patch("sova.config.context.get_project_dir", return_value=tmp_path),
            patch("sova.dashboard.routers.spec.load_config"),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock) as mock_start,
            patch.object(handoff_store, "clear_handoff"),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await skip_spec("42", project_dir=tmp_path)
            assert exc_info.value.status_code == 502
            assert "API error" not in str(exc_info.value.detail)

        mock_start.assert_not_called()

    async def test_skip_spec_success(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import skip_spec
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        with (
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(
                agent_lifecycle,
                "start_agent",
                new_callable=AsyncMock,
                return_value={"pid": 456},
            ),
            patch.object(handoff_store, "clear_handoff") as mock_clear,
        ):
            result = await skip_spec("42", project_dir=tmp_path)

        assert result["status"] == "skipped"
        assert result["agent"]["pid"] == 456
        mock_clear.assert_called_once_with(project_dir=tmp_path, issue="42")

    async def test_reject_spec_success_clears_handoff(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import reject_spec
        from sova.dashboard.services import spec_service
        from sova.runs import handoff_store

        with (
            patch.object(
                spec_service,
                "reject_spec",
                return_value={"status": "rejected", "issue_number": "42"},
            ),
            patch.object(handoff_store, "clear_handoff") as mock_clear,
        ):
            result = await reject_spec("42", tmp_path)

        assert result["status"] == "rejected"
        mock_clear.assert_called_once_with(project_dir=tmp_path, issue="42")


class TestSpecsDirNoneGuard:
    """specs_dir returns None when no project dir is available."""

    def test_list_pending_specs_none_project_dir(self) -> None:
        from sova.dashboard.services.spec_service import list_pending_specs

        with patch("sova.core.spec_utils.get_project_dir", return_value=None):
            assert list_pending_specs(project_dir=None) == []


# ---------------------------------------------------------------------------
# complete_awaiting_approval_by_issue
# ---------------------------------------------------------------------------


class TestCompleteAwaitingApprovalByIssue:
    """Tests for the function that transitions awaiting_approval TaskRuns."""

    async def _create_awaiting_run(self, issue: str, role: str = "researcher") -> int:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number=issue, role=role, status="awaiting_approval", current_step="spec")
            session.add(run)
            await session.flush()
            return run.id

    async def test_strips_hash_prefix(self) -> None:
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs.approval import complete_awaiting_approval_by_issue

        run_id = await self._create_awaiting_run("42")

        result = await complete_awaiting_approval_by_issue("#42", "done")

        assert result == run_id
        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "done"

    async def test_nonfatal_on_db_error(self) -> None:
        from sova.runs.approval import complete_awaiting_approval_by_issue

        with patch("sova.runs.approval.get_session", side_effect=RuntimeError("DB down")):
            result = await complete_awaiting_approval_by_issue("42", "done")

        assert result is None


# ---------------------------------------------------------------------------
# Spec router: TaskRun transition on approve/reject/skip
# ---------------------------------------------------------------------------


class TestSpecRouterTaskRunTransition:
    """Tests that spec router endpoints transition the awaiting_approval TaskRun."""

    async def _create_awaiting_run(self, issue: str) -> int:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number=issue, role="researcher", status="awaiting_approval", current_step="spec")
            session.add(run)
            await session.flush()
            return run.id

    async def test_approve_transitions_taskrun_to_done(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import approve_spec
        from sova.dashboard.services import spec_service
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        run_id = await self._create_awaiting_run("42")

        with (
            patch.object(spec_service, "approve_spec", return_value={"status": "approved"}),
            patch.object(spec_service, "write_answers"),
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock, return_value={"pid": 123}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            await approve_spec("42", project_dir=tmp_path)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "done"

    async def test_reject_transitions_taskrun_to_rejected(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import reject_spec
        from sova.dashboard.services import spec_service
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs import handoff_store

        run_id = await self._create_awaiting_run("42")

        with (
            patch.object(spec_service, "reject_spec", return_value={"status": "rejected", "issue_number": "42"}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            await reject_spec("42", tmp_path)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "rejected"

    async def test_skip_transitions_taskrun_to_done(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import skip_spec
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        run_id = await self._create_awaiting_run("42")

        with (
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock, return_value={"pid": 456}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            await skip_spec("42", project_dir=tmp_path)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "done"

    async def test_revise_transitions_taskrun_to_rejected(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import revise_spec
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        run_id = await self._create_awaiting_run("42")

        with (
            patch("sova.dashboard.routers.spec._issue_state", new=AsyncMock(return_value=TaskState.RESEARCHED)),
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock, return_value={"pid": 789}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            await revise_spec("42", project_dir=tmp_path)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "rejected"

    async def test_approve_succeeds_without_awaiting_run(self, tmp_path: Path) -> None:
        """Approve works even if no awaiting_approval TaskRun exists (non-fatal)."""
        from sova.dashboard.routers.spec import approve_spec
        from sova.dashboard.services import spec_service
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        with (
            patch.object(spec_service, "approve_spec", return_value={"status": "approved"}),
            patch.object(spec_service, "write_answers"),
            patch("sova.dashboard.routers.spec._transition_issue", new_callable=AsyncMock, return_value=True),
            patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock, return_value={"pid": 123}),
            patch.object(handoff_store, "clear_handoff"),
        ):
            result = await approve_spec("42", project_dir=tmp_path)

        assert result["status"] == "approved"


class _Tracker:
    """A tracker that keeps one issue's state, so a transition is visible to a later read."""

    def __init__(self, state: TaskState, calls: list[str], *, fail_on: frozenset[TaskState] = frozenset()) -> None:
        self.state = state
        self.calls = calls
        self.fail_on = fail_on

    async def get_state(self, issue: str) -> TaskState:
        self.calls.append("get_state")
        return self.state

    async def transition_state(self, issue: str, state: TaskState) -> None:
        self.calls.append(f"transition:{state.value}")
        if state in self.fail_on:
            raise RuntimeError("gh: token=abc rejected")
        self.state = state

    async def get_task(self, issue: str) -> Task:
        return Task(id=issue, title="Test issue", body="body", state=self.state)


class TestReviseReturnsIssueToTriaged:
    """/revise moves the issue back to TRIAGED, the only state the researcher accepts, before starting it.

    A spec awaiting review belongs to a RESEARCHED issue (the researcher moves it there when the spec is
    drafted), so before this every revise started a researcher that failed its own precondition at once.
    """

    def _patches(self, tracker: _Tracker, start: AsyncMock, *, conflict: dict | None = None):
        from contextlib import ExitStack
        from unittest.mock import MagicMock

        from sova.runs import approval as agent_approval
        from sova.runs import handoff_store
        from sova.runs import lifecycle as agent_lifecycle

        stack = ExitStack()
        stack.enter_context(patch("sova.dashboard.routers.spec.load_config", return_value=MagicMock()))
        stack.enter_context(patch("sova.adapters.create_adapter", return_value=tracker))
        self.complete = AsyncMock(return_value=None)
        stack.enter_context(patch.object(agent_approval, "complete_awaiting_approval_by_issue", new=self.complete))
        stack.enter_context(patch.object(agent_lifecycle, "start_agent", new=start))
        stack.enter_context(patch.object(agent_lifecycle, "issue_conflict", new=AsyncMock(return_value=conflict)))
        clear = stack.enter_context(patch.object(handoff_store, "clear_handoff"))
        return stack, clear

    async def test_moves_a_researched_issue_to_triaged_before_starting_the_researcher(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import revise_spec

        calls: list[str] = []
        tracker = _Tracker(TaskState.RESEARCHED, calls)
        start = AsyncMock(side_effect=lambda *a, **kw: calls.append("start_agent") or {"pid": 1})
        stack, clear = self._patches(tracker, start)
        with stack:
            result = await revise_spec("42", project_dir=tmp_path)

        assert result["status"] == "revision_started"
        assert calls == ["get_state", "transition:triaged", "start_agent"]
        start.assert_awaited_once_with("42", role="researcher", autonomous=False)
        clear.assert_called_once_with(project_dir=tmp_path, issue="42")
        assert tracker.state == TaskState.TRIAGED

    async def test_a_failed_start_restores_the_prior_state_and_answers_409(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import revise_spec

        calls: list[str] = []
        tracker = _Tracker(TaskState.RESEARCHED, calls)
        start = AsyncMock(return_value={"error": "Issue #42 already has an active agent (run 9)"})
        stack, clear = self._patches(tracker, start)
        with stack, pytest.raises(HTTPException) as exc_info:
            await revise_spec("42", project_dir=tmp_path)

        assert exc_info.value.status_code == 409
        assert "already has an active agent" in exc_info.value.detail
        assert tracker.state == TaskState.RESEARCHED
        assert calls == ["get_state", "transition:triaged", "get_state", "transition:researched"]
        clear.assert_not_called()
        # The run stays awaiting approval, matching the restored issue state.
        self.complete.assert_not_called()

    async def test_a_start_that_raises_restores_the_prior_state(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.spec import revise_spec

        tracker = _Tracker(TaskState.RESEARCHED, [])
        stack, clear = self._patches(tracker, AsyncMock(side_effect=RuntimeError("No slots")))
        with stack, pytest.raises(RuntimeError, match="No slots"):
            await revise_spec("42", project_dir=tmp_path)

        assert tracker.state == TaskState.RESEARCHED
        clear.assert_not_called()

    async def test_a_running_agent_is_refused_before_any_state_is_written(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import revise_spec

        calls: list[str] = []
        tracker = _Tracker(TaskState.IN_PROGRESS, calls)
        start = AsyncMock()
        stack, clear = self._patches(tracker, start, conflict={"error": "Issue #42 already has an active agent"})
        with stack, pytest.raises(HTTPException) as exc_info:
            await revise_spec("42", project_dir=tmp_path)

        assert exc_info.value.status_code == 409
        assert "already has an active agent" in exc_info.value.detail
        assert calls == ["get_state"]
        assert tracker.state == TaskState.IN_PROGRESS
        start.assert_not_called()
        clear.assert_not_called()
        self.complete.assert_not_called()

    async def test_a_failed_restore_is_logged_and_the_original_409_still_raised(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import revise_spec

        tracker = _Tracker(TaskState.RESEARCHED, [], fail_on=frozenset({TaskState.RESEARCHED}))
        start = AsyncMock(return_value={"error": "No slots"})
        stack, _ = self._patches(tracker, start)
        with (
            stack,
            patch("sova.dashboard.routers.spec.log") as log,
            pytest.raises(HTTPException) as exc_info,
        ):
            await revise_spec("42", project_dir=tmp_path)

        assert exc_info.value.status_code == 409
        assert exc_info.value.detail == "No slots"
        restore_logs = [c for c in log.error.call_args_list if c.args[0] == "spec.revise.restore_failed"]
        assert len(restore_logs) == 1
        assert restore_logs[0].kwargs["exc_info"] is True

    async def test_an_unreadable_state_leaves_the_awaiting_approval_run_untouched(self, tmp_path: Path) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.spec import revise_spec

        tracker = _Tracker(TaskState.RESEARCHED, [])
        tracker.get_state = AsyncMock(side_effect=RuntimeError("gh: rate limited"))  # type: ignore[method-assign]
        stack, _ = self._patches(tracker, AsyncMock())
        with stack:
            with pytest.raises(HTTPException):
                await revise_spec("42", project_dir=tmp_path)
            self.complete.assert_not_called()

    async def test_the_researcher_precondition_rejects_the_issue_until_revise_moves_it(self, tmp_path: Path) -> None:
        """The regression: run the researcher's real state check instead of a stubbed start_agent."""
        from sova.core.steps.fetch_task import FetchTaskStep
        from sova.dashboard.routers.spec import revise_spec
        from sova.roles.researcher import ResearcherRole

        tracker = _Tracker(TaskState.RESEARCHED, [])

        async def _researcher_fetch() -> tuple[bool, str]:
            ctx = ExecutionContext(
                project_dir=tmp_path, config=ProjectConfig(), adapter=tracker, issue_number="42", role="researcher"
            )
            ctx.allowed_input_states = ResearcherRole.allowed_input_states
            result = await FetchTaskStep().execute(ctx)
            return result.success, result.error or ""

        ok, error = await _researcher_fetch()
        assert not ok
        assert "Precondition failed: issue state researched not in allowed states (triaged)" in error

        async def _start(*a: object, **kw: object) -> dict:
            ok, error = await _researcher_fetch()
            return {"pid": 1} if ok else {"error": error}

        stack, _ = self._patches(tracker, AsyncMock(side_effect=_start))
        with stack:
            result = await revise_spec("42", project_dir=tmp_path)

        assert result["status"] == "revision_started"
