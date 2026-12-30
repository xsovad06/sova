"""Tests for planner pipeline steps (scan, generate, validate)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.planning import PlannedTask, PlanResult, ProjectScanResult
from sova.core.steps.generate_tasks import GenerateTasksStep, _parse_tasks
from sova.core.steps.scan_project import ScanProjectStep, _scan_project_root
from sova.core.steps.validate_tasks import ValidateTasksStep, _word_overlap


def _mock_adapter() -> AsyncMock:
    adapter = AsyncMock()
    adapter.list_tasks.return_value = [
        Task(
            id="1",
            title="Fix login bug",
            labels=["type: bug", "priority: high"],
            state=TaskState.BACKLOG,
        ),
        Task(
            id="2",
            title="Add dashboard metrics",
            labels=["type: feature"],
            state=TaskState.TRIAGED,
            milestone="v1.0",
        ),
        Task(
            id="3",
            title="Refactor CLI parser",
            labels=["type: task", "area: cli"],
            state=TaskState.BACKLOG,
        ),
    ]
    return adapter


def _make_ctx(tmp_path: Path, **kwargs) -> ExecutionContext:
    defaults = {
        "project_dir": tmp_path,
        "config": ProjectConfig(),
        "adapter": _mock_adapter(),
        "issue_number": "",
        "role": "planner",
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


def _make_valid_task(title: str = "feat(core): add validation layer", **kwargs) -> PlannedTask:
    defaults = {
        "title": title,
        "body": (
            "Implement a validation layer for incoming data.\n\n"
            "## Acceptance Criteria\n\n- [ ] Validate all inputs\n- [ ] Return proper errors"
        ),
        "labels": ["type: feature", "priority: medium"],
        "priority": "medium",
        "complexity": "medium",
        "rationale": "Prevents invalid data from reaching core logic.",
    }
    defaults.update(kwargs)
    return PlannedTask(**defaults)


# ---------------------------------------------------------------------------
# ScanProjectStep
# ---------------------------------------------------------------------------


class TestScanProjectStep:
    @pytest.mark.asyncio
    async def test_scan_populates_context(self, tmp_path: Path) -> None:
        """ScanProjectStep gathers issues, commits, structure, and tech stack."""
        # Create marker files
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        (tmp_path / "src").mkdir()
        (tmp_path / "README.md").write_text("# Test")

        ctx = _make_ctx(tmp_path)
        step = ScanProjectStep()

        with patch("sova.core.steps.scan_project.run") as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout="abc1234 feat: first\ndef5678 fix: second\n")
            result = await step.execute(ctx)

        assert result.success
        assert ctx.plan_result is not None
        assert ctx.plan_result.scan is not None
        assert len(ctx.plan_result.scan.open_issues) == 3
        assert len(ctx.plan_result.scan.recent_commits) == 2
        assert "python" in ctx.plan_result.scan.tech_stack
        assert "pyproject.toml" in ctx.plan_result.scan.project_structure
        assert ctx.plan_result.scan.label_summary["type: bug"] == 1
        assert "v1.0" in ctx.plan_result.scan.milestone_summary

    @pytest.mark.asyncio
    async def test_scan_continues_on_adapter_error(self, tmp_path: Path) -> None:
        """ScanProjectStep succeeds with empty issues when adapter fails."""
        adapter = AsyncMock()
        adapter.list_tasks.side_effect = RuntimeError("API down")
        ctx = _make_ctx(tmp_path, adapter=adapter)
        step = ScanProjectStep()

        with patch("sova.core.steps.scan_project.run") as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout="")
            result = await step.execute(ctx)

        assert result.success
        assert ctx.plan_result.scan is not None
        assert len(ctx.plan_result.scan.open_issues) == 0

    @pytest.mark.asyncio
    async def test_scan_gate_check(self, tmp_path: Path) -> None:
        """validate_output passes when scan is populated, fails otherwise."""
        ctx = _make_ctx(tmp_path)
        step = ScanProjectStep()

        # Before execution: no plan_result
        gate = await step.validate_output(ctx)
        assert not gate.passed

        # After execution
        with patch("sova.core.steps.scan_project.run") as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout="")
            await step.execute(ctx)

        gate = await step.validate_output(ctx)
        assert gate.passed

    @pytest.mark.asyncio
    async def test_scan_handles_git_exception(self, tmp_path: Path) -> None:
        """ScanProjectStep succeeds even when git log raises an exception."""
        ctx = _make_ctx(tmp_path)
        step = ScanProjectStep()

        with patch("sova.core.steps.scan_project.run") as mock_run:
            mock_run.side_effect = RuntimeError("git not found")
            result = await step.execute(ctx)

        assert result.success
        assert ctx.plan_result.scan is not None
        assert len(ctx.plan_result.scan.recent_commits) == 0

    @pytest.mark.asyncio
    async def test_scan_raw_summary_contains_issues(self, tmp_path: Path) -> None:
        """raw_summary should mention open issues."""
        ctx = _make_ctx(tmp_path)
        step = ScanProjectStep()

        with patch("sova.core.steps.scan_project.run") as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout="")
            await step.execute(ctx)

        assert "Fix login bug" in ctx.plan_result.scan.raw_summary
        assert "## Open Issues" in ctx.plan_result.scan.raw_summary


class TestScanProjectRoot:
    def test_empty_dir(self, tmp_path: Path) -> None:
        tech_stack, structure = _scan_project_root(tmp_path)
        assert tech_stack == []
        assert structure == []


# ---------------------------------------------------------------------------
# GenerateTasksStep
# ---------------------------------------------------------------------------


class TestGenerateTasksStep:
    @pytest.mark.asyncio
    async def test_generate_returns_empty_on_prose_response(self, tmp_path: Path) -> None:
        """GenerateTasksStep returns success with 0 tasks when LLM returns prose."""
        llm_result = MagicMock(text="I cannot generate tasks.", cost_usd=Decimal("0.01"), total_tokens=50)
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test"))

        step = GenerateTasksStep()
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.proposed_tasks) == 0

    @pytest.mark.asyncio
    async def test_generate_fails_without_scan(self, tmp_path: Path) -> None:
        """GenerateTasksStep fails when no scan result is available."""
        ctx = _make_ctx(tmp_path)
        step = GenerateTasksStep()
        result = await step.execute(ctx)
        assert not result.success
        assert "scan" in result.error.lower()

    @pytest.mark.asyncio
    async def test_generate_gate_check(self, tmp_path: Path) -> None:
        """validate_output passes when proposed_tasks is non-empty."""
        ctx = _make_ctx(tmp_path)
        step = GenerateTasksStep()

        # No plan_result
        gate = await step.validate_output(ctx)
        assert not gate.passed

        # With tasks
        ctx.plan_result = PlanResult(proposed_tasks=[_make_valid_task()])
        gate = await step.validate_output(ctx)
        assert gate.passed

    @pytest.mark.asyncio
    async def test_generate_respects_budget(self, tmp_path: Path) -> None:
        """GenerateTasksStep refuses to run when budget is exceeded."""
        ctx = _make_ctx(tmp_path)
        ctx.cost_usd = Decimal("999999")
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test"))

        step = GenerateTasksStep()
        result = await step.execute(ctx)
        assert not result.success
        assert "budget" in result.summary.lower()

    @pytest.mark.asyncio
    async def test_generate_llm_exception_includes_traceback(self, tmp_path: Path) -> None:
        """GenerateTasksStep logs exc_info on LLM failure and returns failure."""
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test"))

        step = GenerateTasksStep()
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, side_effect=RuntimeError("provider down")):
            result = await step.execute(ctx)

        assert not result.success
        assert "provider down" in result.error


class TestParseTasks:
    def test_not_a_list(self) -> None:
        assert _parse_tasks('{"key": "value"}') is None

    def test_prose_only_returns_empty(self) -> None:
        assert _parse_tasks("not json at all") == []

    def test_skips_missing_title(self) -> None:
        import json

        data = json.dumps([{"body": "has body", "labels": [], "priority": "low", "complexity": "small"}])
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 0

    @pytest.mark.parametrize(
        ("title", "body"),
        [
            pytest.param("  ", "has body", id="blank-title"),
            pytest.param("valid title", "", id="blank-body"),
        ],
    )
    def test_skips_blank_field(self, title: str, body: str) -> None:
        import json

        data = json.dumps([{"title": title, "body": body, "labels": [], "priority": "low", "complexity": "small"}])
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 0

    def test_labels_not_list(self) -> None:
        import json

        data = json.dumps([{"title": "t", "body": "b", "labels": "bug"}])
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].labels == []

    def test_wrapped_in_object_with_tasks_key(self) -> None:
        import json

        data = json.dumps(
            {
                "tasks": [
                    {"title": "test", "body": "body text", "labels": [], "priority": "medium", "complexity": "small"}
                ]
            }
        )
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "test"

    def test_non_dict_items_skipped(self) -> None:
        import json

        data = json.dumps(["just a string", {"title": "good", "body": "body text", "labels": []}])
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "good"


# ---------------------------------------------------------------------------
# ValidateTasksStep
# ---------------------------------------------------------------------------


class TestValidateTasksStep:
    @pytest.mark.asyncio
    async def test_validate_rejects_vague_titles(self, tmp_path: Path) -> None:
        """Tasks with vague titles are rejected."""
        tasks = [
            _make_valid_task("Improve things overall"),
            _make_valid_task("Update stuff"),
            _make_valid_task("feat(core): specific task one"),
            _make_valid_task("feat(cli): specific task two"),
            _make_valid_task("feat(db): specific task three"),
        ]
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=[]),
            proposed_tasks=tasks,
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.valid_tasks) == 3
        assert len(ctx.plan_result.rejected_reasons) == 2

    @pytest.mark.asyncio
    async def test_validate_detects_duplicates_against_open_issues(self, tmp_path: Path) -> None:
        """Tasks that overlap with existing issues are rejected."""
        open_issues = [{"number": "10", "title": "Fix login bug in authentication module"}]
        tasks = [
            _make_valid_task("fix(auth): fix login bug in authentication module"),
            _make_valid_task("feat(dashboard): add new chart widget"),
            _make_valid_task("feat(cli): add export command"),
            _make_valid_task("feat(db): add migration tool"),
        ]
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=open_issues),
            proposed_tasks=tasks,
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.valid_tasks) == 3
        assert any("duplicate" in r.lower() for r in ctx.plan_result.rejected_reasons)

    @pytest.mark.asyncio
    async def test_validate_self_deduplicates(self, tmp_path: Path) -> None:
        """Duplicate proposed tasks are filtered out."""
        tasks = [
            _make_valid_task("feat(core): add validation layer for inputs"),
            _make_valid_task("feat(core): add validation layer for all inputs"),  # near-duplicate
            _make_valid_task("feat(cli): add export command"),
            _make_valid_task("feat(db): add migration tool"),
        ]
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=[]),
            proposed_tasks=tasks,
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.valid_tasks) == 3
        assert any("self-duplicate" in r.lower() for r in ctx.plan_result.rejected_reasons)

    @pytest.mark.asyncio
    async def test_validate_gate_check(self, tmp_path: Path) -> None:
        """validate_output reflects valid_tasks count."""
        ctx = _make_ctx(tmp_path)
        step = ValidateTasksStep()

        # No plan_result
        gate = await step.validate_output(ctx)
        assert not gate.passed

        # Below threshold
        ctx.plan_result = PlanResult(valid_tasks=[_make_valid_task(), _make_valid_task("feat(b): b")])
        gate = await step.validate_output(ctx)
        assert not gate.passed

        # At threshold
        ctx.plan_result.valid_tasks.append(_make_valid_task("feat(c): c"))
        gate = await step.validate_output(ctx)
        assert gate.passed

    @pytest.mark.asyncio
    async def test_validate_rejects_short_body(self, tmp_path: Path) -> None:
        """Tasks with body < 50 chars are rejected."""
        task = _make_valid_task()
        task.body = "Too short."
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=[]),
            proposed_tasks=[
                task,
                _make_valid_task("feat(a): a1"),
                _make_valid_task("feat(b): b1"),
                _make_valid_task("feat(c): c1"),
            ],
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        assert any("too short" in r.lower() for r in ctx.plan_result.rejected_reasons)


class TestWordOverlap:
    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            pytest.param("fix login bug", "fix login bug", 1.0, id="identical-strings"),
            pytest.param("alpha beta gamma", "delta epsilon zeta", 0.0, id="no-overlap"),
            pytest.param("", "", 0.0, id="empty-strings"),
        ],
    )
    def test_exact_overlap(self, left: str, right: str, expected: float) -> None:
        assert _word_overlap(left, right) == expected


# ---------------------------------------------------------------------------
# Pipeline composition
# ---------------------------------------------------------------------------


class TestPlannerPipeline:
    def test_get_planner_step_names(self) -> None:
        from sova.core.steps import get_planner_step_names

        names = get_planner_step_names()
        assert names == ["scan_project", "generate_tasks", "validate_tasks"]


# ---------------------------------------------------------------------------
# _validate_task helper
# ---------------------------------------------------------------------------


class TestValidateTaskHelper:
    def test_rejects_missing_acceptance_criteria(self) -> None:
        from sova.core.steps.validate_tasks import _validate_task

        task = _make_valid_task()
        task.body = (
            "This task involves a significant refactor of the data pipeline to improve throughput and reduce latency."
        )
        reason = _validate_task(task, [], [])
        assert reason is not None
        assert "acceptance criteria" in reason.lower()

    def test_rejects_duplicate_of_open_issue(self) -> None:
        from sova.core.steps.validate_tasks import _validate_task

        task = _make_valid_task("fix(auth): fix login bug in module")
        issues = [{"number": "10", "title": "fix login bug in authentication module"}]
        reason = _validate_task(task, issues, [])
        assert reason is not None
        assert "duplicate" in reason.lower()

    def test_rejects_self_duplicate(self) -> None:
        from sova.core.steps.validate_tasks import _validate_task

        task = _make_valid_task("feat(core): add validation layer for inputs")
        accepted = ["feat(core): add validation layer for all inputs"]
        reason = _validate_task(task, [], accepted)
        assert reason is not None
        assert "self-duplicate" in reason.lower()


# ---------------------------------------------------------------------------
# _detect_pipeline helper
# ---------------------------------------------------------------------------


class TestDetectPipeline:
    @pytest.mark.parametrize("marker", ["refresh_pr_body", "resolve_external_reviews"])
    def test_history_with_only_a_late_marker_is_address_review(self, marker: str) -> None:
        """With the built-in developer pipeline, a late address-only step in the history settles a shared step."""
        from sova.runs.progress import _detect_pipeline

        _steps, variant = _detect_pipeline("monitor_ci", "developer", 7, executed_steps=("validate", "push", marker))
        assert variant == "address_review"
