"""Tests for planner pipeline steps (scan, generate, validate)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.planning import PlannedTask, PlanResult, ProjectScanResult
from sova.core.steps.generate_tasks import GenerateTasksStep, _parse_tasks, extract_json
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
    @pytest.mark.parametrize(
        ("marker_file", "content", "stack"),
        [
            pytest.param("pyproject.toml", "", "python", id="python"),
            pytest.param("package.json", "{}", "node", id="node"),
        ],
    )
    def test_detects_stack_from_marker_file(self, tmp_path: Path, marker_file: str, content: str, stack: str) -> None:
        (tmp_path / marker_file).write_text(content)
        tech_stack, _structure = _scan_project_root(tmp_path)
        assert stack in tech_stack

    def test_empty_dir(self, tmp_path: Path) -> None:
        tech_stack, structure = _scan_project_root(tmp_path)
        assert tech_stack == []
        assert structure == []

    def test_structure_excludes_hidden(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "src").mkdir()
        (tmp_path / "README.md").write_text("")
        _tech_stack, structure = _scan_project_root(tmp_path)
        assert "src/" in structure
        assert "README.md" in structure
        assert ".git/" not in structure


# ---------------------------------------------------------------------------
# GenerateTasksStep
# ---------------------------------------------------------------------------


class TestGenerateTasksStep:
    @pytest.mark.asyncio
    async def test_generate_parses_llm_response(self, tmp_path: Path) -> None:
        """GenerateTasksStep invokes LLM and parses JSON into PlannedTask list."""
        import json

        tasks_json = json.dumps(
            [
                {
                    "title": "feat(cli): add export command",
                    "body": "Export data to CSV.\n\n## Acceptance Criteria\n\n- [ ] CSV output works",
                    "labels": ["type: feature"],
                    "priority": "medium",
                    "complexity": "small",
                    "rationale": "Users need data export.",
                },
                {
                    "title": "fix(dashboard): correct timezone display",
                    "body": "Timestamps show UTC.\n\n## Acceptance Criteria\n\n- [ ] Local timezone used",
                    "labels": ["type: bug"],
                    "priority": "high",
                    "complexity": "small",
                    "rationale": "Confusing for users.",
                },
            ]
        )

        llm_result = MagicMock(text=tasks_json, cost_usd=Decimal("0.01"), total_tokens=500)
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test summary"))

        step = GenerateTasksStep()
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke:
            result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.proposed_tasks) == 2
        assert ctx.plan_result.proposed_tasks[0].title == "feat(cli): add export command"
        assert result.cost_usd == Decimal("0.01")
        assert all("timeout" not in call.kwargs for call in mock_invoke.call_args_list)

    @pytest.mark.asyncio
    async def test_generate_tags_task_type_and_suppresses_it_during_fallback(self, tmp_path: Path) -> None:
        """The step routes like every other tagged step, including fallback suppression."""
        llm_result = MagicMock(text="[]", cost_usd=Decimal("0"), total_tokens=0)
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test summary"))

        step = GenerateTasksStep()
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke:
            await step.execute(ctx)
        assert mock_invoke.call_args.kwargs["task_type"] == "generate_tasks"

        ctx.fallback_model_index = 1
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke:
            await step.execute(ctx)
        assert mock_invoke.call_args.kwargs["task_type"] is None

    @pytest.mark.asyncio
    async def test_generate_handles_fenced_json(self, tmp_path: Path) -> None:
        """GenerateTasksStep handles markdown-fenced JSON responses."""
        fenced = (
            '```json\n[{"title": "feat(x): test",'
            ' "body": "Body here.\\n\\n## Acceptance Criteria\\n\\n- [ ] Done",'
            ' "labels": [], "priority": "low", "complexity": "small",'
            ' "rationale": "Test."}]\n```'
        )
        llm_result = MagicMock(text=fenced, cost_usd=Decimal("0.005"), total_tokens=200)
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(scan=ProjectScanResult(raw_summary="test"))

        step = GenerateTasksStep()
        with patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.proposed_tasks) == 1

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


class TestExtractJson:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param('[{"a": 1}]', '[{"a": 1}]', id="plain-json"),
            pytest.param('```json\n[{"a": 1}]\n```', '[{"a": 1}]', id="fenced-json"),
            pytest.param('```\n[{"a": 1}]\n```', '[{"a": 1}]', id="fenced-no-lang"),
        ],
    )
    def test_extracts(self, text: str, expected: str) -> None:
        assert extract_json(text) == expected


class TestExtractJsonEdgeCases:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param('```[{"a": 1}]```', '[{"a": 1}]', id="fenced-no-newlines"),
            pytest.param('```json[{"a": 1}]```', '[{"a": 1}]', id="fenced-no-closing-newline"),
            pytest.param("", "", id="empty-string"),
            pytest.param("   \n\n  ", "", id="whitespace-only"),
            pytest.param(
                'Here are the tasks I propose:\n\n[{"title": "test"}]', '[{"title": "test"}]', id="prose-before"
            ),
            pytest.param(
                'Here are my suggestions:\n\n```json\n[{"a": 1}]\n```\n\nLet me know!',
                '[{"a": 1}]',
                id="prose-before-fenced-json",
            ),
            pytest.param(
                'Based on my analysis:\n[{"title": "test"}]\nHope this helps!',
                '[{"title": "test"}]',
                id="prose-before-and-after",
            ),
            pytest.param(
                '```json\n[{"a": 1}]\n```\n\n```json\n[{"b": 2}]\n```', '[{"a": 1}]', id="multiple-fences-takes-first"
            ),
            pytest.param(
                '{"tasks": [{"title": "test"}]}',
                '{"tasks": [{"title": "test"}]}',
                id="object-instead-of-array",
            ),
        ],
    )
    def test_extracts(self, text: str, expected: str) -> None:
        assert extract_json(text) == expected

    def test_brackets_inside_json_strings(self) -> None:
        """raw_decode handles brackets in quoted strings correctly."""
        text = '[{"title": "see [docs] for details", "body": "fix {config}"}]'
        result = extract_json(text)
        parsed = json.loads(result)
        assert len(parsed) == 1
        assert parsed[0]["title"] == "see [docs] for details"

    def test_prose_with_brackets_before_json(self) -> None:
        """Brackets in prose before JSON don't break extraction."""
        text = 'See [this link] for context.\n[{"title": "task"}]'
        result = extract_json(text)
        parsed = json.loads(result)
        assert isinstance(parsed, list)


class TestParseTasks:
    def test_valid_array(self) -> None:
        import json

        data = json.dumps(
            [
                {
                    "title": "test",
                    "body": "body",
                    "labels": [],
                    "priority": "high",
                    "complexity": "small",
                    "rationale": "r",
                }
            ]
        )
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "test"

    def test_not_a_list(self) -> None:
        assert _parse_tasks('{"key": "value"}') is None

    def test_prose_only_returns_empty(self) -> None:
        assert _parse_tasks("not json at all") == []

    def test_empty_array(self) -> None:
        result = _parse_tasks("[]")
        assert result is not None
        assert len(result) == 0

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

    def test_mixed_valid_and_invalid(self) -> None:
        import json

        data = json.dumps(
            [
                {"title": "", "body": "body", "labels": []},
                {"title": "good", "body": "good body", "labels": [], "priority": "high", "complexity": "small"},
            ]
        )
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "good"

    @pytest.mark.parametrize(
        "text", [pytest.param("", id="empty-string"), pytest.param("   \n\n  ", id="whitespace-only")]
    )
    def test_blank_input_returns_empty_list(self, text: str) -> None:
        result = _parse_tasks(text)
        assert result is not None
        assert result == []

    def test_prose_wrapped_json(self) -> None:
        import json

        tasks = [{"title": "test", "body": "body text", "labels": [], "priority": "medium", "complexity": "small"}]
        text = f"Here are my suggestions:\n\n{json.dumps(tasks)}\n\nHope this helps!"
        result = _parse_tasks(text)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "test"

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

    def test_description_field_maps_to_body(self) -> None:
        """LLM sometimes uses 'description' instead of 'body'."""
        import json

        data = json.dumps(
            [
                {
                    "title": "feat(cli): add command",
                    "description": "Add a new CLI command for exports.",
                    "labels": [],
                    "priority": "medium",
                    "complexity": "simple",
                }
            ]
        )
        result = _parse_tasks(data)
        assert result is not None
        assert len(result) == 1
        assert result[0].body == "Add a new CLI command for exports."


# ---------------------------------------------------------------------------
# ValidateTasksStep
# ---------------------------------------------------------------------------


class TestValidateTasksStep:
    @pytest.mark.asyncio
    async def test_validate_accepts_good_tasks(self, tmp_path: Path) -> None:
        """ValidateTasksStep accepts tasks that pass all checks."""
        titles = [
            "feat(core): add validation layer",
            "fix(dashboard): correct timezone display",
            "feat(cli): implement export command",
            "refactor(db): normalize schema tables",
            "feat(adapters): add linear integration",
        ]
        tasks = [_make_valid_task(t) for t in titles]
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=[]),
            proposed_tasks=tasks,
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        assert len(ctx.plan_result.valid_tasks) == 5
        assert len(ctx.plan_result.rejected_reasons) == 0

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
    async def test_validate_rejects_missing_acceptance_criteria(self, tmp_path: Path) -> None:
        """Tasks without acceptance criteria are rejected."""
        task = _make_valid_task()
        task.body = (
            "This task needs to be done. It involves changing several files "
            "and updating the configuration across multiple modules."
        )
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
        assert len(ctx.plan_result.rejected_reasons) == 1
        assert "acceptance criteria" in ctx.plan_result.rejected_reasons[0].lower()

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
    async def test_validate_succeeds_below_threshold_but_gate_fails(self, tmp_path: Path) -> None:
        """ValidateTasksStep execute() succeeds but gate check fails when < 3 tasks pass."""
        tasks = [
            _make_valid_task("Improve everything"),
            _make_valid_task("Update all the things"),
        ]
        ctx = _make_ctx(tmp_path)
        ctx.plan_result = PlanResult(
            scan=ProjectScanResult(open_issues=[]),
            proposed_tasks=tasks,
        )

        step = ValidateTasksStep()
        result = await step.execute(ctx)

        assert result.success
        gate = await step.validate_output(ctx)
        assert not gate.passed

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

    def test_partial_overlap(self) -> None:
        overlap = _word_overlap("fix login bug module", "fix login issue other")
        assert 0.3 < overlap < 0.7


# ---------------------------------------------------------------------------
# Pipeline composition
# ---------------------------------------------------------------------------


class TestPlannerPipeline:
    def test_get_planner_steps(self) -> None:
        from sova.core.steps import get_planner_steps

        steps = get_planner_steps()
        assert len(steps) == 4
        names = [s.name for s in steps]
        assert names == ["scan_project", "generate_tasks", "validate_tasks", "extract_memory"]

    def test_get_planner_step_names(self) -> None:
        from sova.core.steps import get_planner_step_names

        names = get_planner_step_names()
        assert names == ["scan_project", "generate_tasks", "validate_tasks", "extract_memory"]


# ---------------------------------------------------------------------------
# _validate_task helper
# ---------------------------------------------------------------------------


class TestValidateTaskHelper:
    def test_valid_task_returns_none(self) -> None:
        from sova.core.steps.validate_tasks import _validate_task

        task = _make_valid_task()
        assert _validate_task(task, [], []) is None

    def test_rejects_vague_title(self) -> None:
        from sova.core.steps.validate_tasks import _validate_task

        task = _make_valid_task("Improve everything")
        reason = _validate_task(task, [], [])
        assert reason is not None
        assert "vague" in reason.lower()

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
    @pytest.mark.parametrize(
        ("step", "role", "pr_number", "expected"),
        [
            pytest.param(None, "planner", None, "planner", id="planner-by-role"),
            pytest.param("scan_project", None, None, "planner", id="planner-by-step"),
            pytest.param(None, "researcher", None, "researcher", id="researcher-by-role"),
            pytest.param("research", None, None, "researcher", id="researcher-by-step"),
            pytest.param(None, "developer", 42, "address_review", id="address-review-by-sentinel-and-pr"),
            pytest.param("rebase", None, None, "address_review", id="address-review-by-step"),
            pytest.param("develop", "developer", None, "developer", id="developer-default"),
        ],
    )
    def test_detects_variant(self, step: str | None, role: str | None, pr_number: int | None, expected: str) -> None:
        from sova.runs.progress import _detect_pipeline

        _pipeline, variant = _detect_pipeline(step, role, pr_number)
        assert variant == expected

    @pytest.mark.parametrize(
        ("step", "executed", "expected"),
        [
            pytest.param("monitor_ci", ("rebase", "validate"), "address_review", id="shared-step-after-address-step"),
            pytest.param("monitor_ci", ("develop", "create_pr"), "developer", id="shared-step-after-develop"),
            pytest.param("resolve_review_threads", (), "address_review", id="address-only-late-step"),
        ],
    )
    def test_step_history_settles_a_shared_step(self, step: str, executed: tuple[str, ...], expected: str) -> None:
        from sova.runs.progress import _detect_pipeline

        _pipeline, variant = _detect_pipeline(step, "developer", 7, executed_steps=executed)
        assert variant == expected

    @pytest.mark.parametrize("marker", ["resolve_review_threads", "refresh_pr_body", "resolve_external_reviews"])
    def test_history_marker_in_developer_pipeline_stays_developer(self, marker: str) -> None:
        """A late address-review step a project also runs in its developer pipeline does not flip the variant."""
        from sova.runs.progress import _BUILTIN_PIPELINES, _detect_pipeline

        developer = [*_BUILTIN_PIPELINES["developer"][:-1], marker, _BUILTIN_PIPELINES["developer"][-1]]
        pipelines = {**_BUILTIN_PIPELINES, "developer": developer}

        steps, variant = _detect_pipeline(
            "monitor_ci", "developer", 7, pipelines, executed_steps=("develop", "create_pr", marker)
        )
        assert variant == "developer"
        assert steps == developer

    @pytest.mark.parametrize("marker", ["refresh_pr_body", "resolve_external_reviews"])
    def test_history_with_only_a_late_marker_is_address_review(self, marker: str) -> None:
        """With the built-in developer pipeline, a late address-only step in the history settles a shared step."""
        from sova.runs.progress import _detect_pipeline

        _steps, variant = _detect_pipeline("monitor_ci", "developer", 7, executed_steps=("validate", "push", marker))
        assert variant == "address_review"

    def test_developer_pipeline_step_is_not_an_address_review_marker(self) -> None:
        """A project's developer pipeline that runs ensure_worktree stays on the developer variant at develop."""
        from sova.runs.progress import _BUILTIN_PIPELINES, _detect_pipeline

        developer = ["sync", "create_worktree", "ensure_worktree", "develop", "commit"]
        pipelines = {**_BUILTIN_PIPELINES, "developer": developer}

        steps, variant = _detect_pipeline(
            "develop", "developer", None, pipelines, executed_steps=("sync", "create_worktree", "ensure_worktree")
        )
        assert variant == "developer"
        assert steps == developer
        _steps, variant = _detect_pipeline("rebase", "developer", 7, pipelines, executed_steps=("ensure_worktree",))
        assert variant == "address_review"

    def test_pr_with_no_history_on_a_shared_address_step_is_address_review(self) -> None:
        """A developer run holding a PR before it ran any step is the address-review run just started, even when the
        project's developer pipeline also names ensure_worktree."""
        from sova.runs.progress import _BUILTIN_PIPELINES, _detect_pipeline

        developer = ["sync", "create_worktree", "ensure_worktree", "develop", "commit"]
        pipelines = {**_BUILTIN_PIPELINES, "developer": developer}

        _steps, variant = _detect_pipeline("ensure_worktree", "developer", 7, pipelines, executed_steps=())
        assert variant == "address_review"
        _steps, variant = _detect_pipeline("ensure_worktree", "developer", None, pipelines, executed_steps=())
        assert variant == "developer"
        _steps, variant = _detect_pipeline("ensure_worktree", "developer", 7, pipelines, executed_steps=("sync",))
        assert variant == "developer"
