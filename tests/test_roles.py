"""Tests for sova.roles: role base class, built-in roles, and dispatcher."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from structlog.testing import capture_logs

from sova.adapters.base import Task, TaskState
from sova.config.models import LdapConfig, ProjectConfig, RolesConfig
from sova.core.context import ExecutionContext
from sova.core.review.run import load_spec_sections
from sova.core.state import TaskStatus
from sova.core.workflow import WorkflowEngine
from sova.roles.base import RoleResult, TaskAssessment
from sova.utils.shell import ShellResult

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


def _mock_adapter(state: TaskState = TaskState.BACKLOG) -> AsyncMock:
    adapter = AsyncMock()
    adapter.get_state.return_value = state
    adapter.get_task.return_value = Task(id="42", title="Test issue", body="Some description", state=state)
    return adapter


def _make_ctx(
    tmp_path: Path,
    *,
    role: str = "developer",
    force: bool = False,
    state: TaskState = TaskState.BACKLOG,
    **kwargs,
) -> ExecutionContext:
    defaults = {
        "project_dir": tmp_path,
        "config": ProjectConfig(),
        "adapter": _mock_adapter(state),
        "issue_number": "42",
        "role": role,
        "force": force,
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


# ---------------------------------------------------------------------------
# RoleResult
# ---------------------------------------------------------------------------


class TestRoleResult:
    def test_success_result(self) -> None:
        from sova.roles.base import RoleResult

        r = RoleResult(success=True, summary="Triaged issue")
        assert r.success
        assert r.summary == "Triaged issue"
        assert r.error is None
        assert r.output_state is None

    def test_failure_result(self) -> None:
        from sova.roles.base import RoleResult

        r = RoleResult(success=False, summary="Failed", error="Bad state")
        assert not r.success
        assert r.error == "Bad state"

    def test_result_with_output_state(self) -> None:
        from sova.roles.base import RoleResult

        r = RoleResult(success=True, summary="Done", output_state=TaskState.TRIAGED)
        assert r.output_state == TaskState.TRIAGED


# ---------------------------------------------------------------------------
# AgentRole base class
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Triage role
# ---------------------------------------------------------------------------


class TestTriageRole:
    def test_metadata(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        assert role.name == "triage"
        assert TaskState.BACKLOG in role.allowed_input_states
        assert role.output_state == TaskState.TRIAGED

    async def test_execute_transitions_to_the_verdict_state(self, tmp_path: Path) -> None:
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter)
        role = TriageRole()

        # The fixture issue has a one-line body, so the quality gate yields a needs_spec verdict.
        result = await role.execute(ctx)

        assert result.output_state == TaskState.NEEDS_SPEC
        adapter.transition_state.assert_awaited_once_with("42", TaskState.NEEDS_SPEC)

    async def test_appends_assessment_to_body(self, tmp_path: Path) -> None:
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter)
        role = TriageRole()

        await role.execute(ctx)

        adapter.edit_body.assert_awaited_once()
        updated_body = adapter.edit_body.call_args[0][1]
        assert "triage" in updated_body.lower() or "assessment" in updated_body.lower()


class TestTriageRoleHeuristicAssess:
    def test_interactive_title_prefix_match(self) -> None:
        from sova.config.models import TriageConfig
        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = Task(id="1", title="[Spike] Explore caching options", body="", state=TaskState.BACKLOG)
        triage_cfg = TriageConfig(interactive_title_prefixes=["[Spike]"])

        assessment = role.heuristic_assess(task, triage_cfg)

        assert assessment.suitability == "interactive"

    def test_interactive_assessment_round_trips_through_schema(self) -> None:
        import jsonschema

        from sova.core.schemas import get_triage_schema
        from sova.roles.triage import TriageRole

        data = {
            "suitability": "interactive",
            "confidence": 0.85,
            "reasoning": "Needs a staging environment the agent cannot reach.",
            "missing_context": [],
            "estimated_complexity": "moderate",
            "suggested_role": "developer",
        }

        # The schema gates assess_task_with_llm()'s retry loop: an enum that
        # omits "interactive" would discard a correct LLM verdict silently.
        jsonschema.validate(data, get_triage_schema())
        assert TriageRole._assessment_from_dict(data).suitability == "interactive"


class TestTriageRoleLdapAssigneeSuggestion:
    def _ready_task(self, **kwargs: object) -> Task:
        defaults: dict[str, object] = {
            "id": "42",
            "title": "Fix login bug",
            "body": "## Acceptance Criteria\n- [ ] Fix it\n\nSee `sova/auth.py`",
            "state": TaskState.BACKLOG,
            "components": ["auth"],
        }
        defaults.update(kwargs)
        return Task(**defaults)

    async def test_fuzzy_match_annotates_without_assigning(self, tmp_path: Path) -> None:
        """A fuzzy name/uid/email match is a suggestion only, never auto-assigned.

        Result ordering from search_people() does not establish component or
        cost-center ownership, so only an unambiguous ldap.team_mapping match
        (see test_assigns_on_unambiguous_team_mapping_match) is auto-assigned.
        """
        from sova.adapters.ldap_client import Person
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task()
        config = ProjectConfig(ldap=LdapConfig(enabled=True))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.search_people.return_value = [Person(uid="jdoe", display_name="Jane Doe")]

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            result = await role.execute(ctx)

        assert result.success
        mock_client.search_people.assert_awaited_once_with("auth")
        adapter.assign_to_user.assert_not_called()
        updated_body = adapter.edit_body.call_args[0][1]
        assert "Suggested assignee" in updated_body
        assert "jdoe" in updated_body

    async def test_assigns_on_unambiguous_team_mapping_match(self, tmp_path: Path) -> None:
        from sova.adapters.ldap_client import Person
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task()
        config = ProjectConfig(ldap=LdapConfig(enabled=True, team_mapping={"auth": "team-auth"}))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.get_group_members.return_value = ["jdoe"]
        mock_client.get_person.return_value = Person(uid="jdoe", display_name="Jane Doe")

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            result = await role.execute(ctx)

        assert result.success
        mock_client.get_group_members.assert_awaited_once_with("team-auth")
        mock_client.search_people.assert_not_called()
        adapter.assign_to_user.assert_awaited_once_with("42", "jdoe")

    async def test_ambiguous_team_mapping_falls_back_to_suggestion_only(self, tmp_path: Path) -> None:
        from sova.adapters.ldap_client import Person
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task()
        config = ProjectConfig(ldap=LdapConfig(enabled=True, team_mapping={"auth": "team-auth"}))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.get_group_members.return_value = ["jdoe", "asmith"]
        mock_client.search_people.return_value = [Person(uid="asmith", display_name="Alice Smith")]

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            result = await role.execute(ctx)

        assert result.success
        mock_client.search_people.assert_awaited_once_with("auth")
        adapter.assign_to_user.assert_not_called()

    async def test_no_component_or_area_label_skips_suggestion(self, tmp_path: Path) -> None:
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task(components=[])
        config = ProjectConfig(ldap=LdapConfig(enabled=True))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_client = AsyncMock()
        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            await role.execute(ctx)

        mock_client.check_connectivity.assert_not_called()
        adapter.assign_to_user.assert_not_called()

    @pytest.mark.parametrize(
        "connected", [pytest.param(False, id="vpn-unavailable"), pytest.param(True, id="no-match")]
    )
    async def test_no_directory_result_skips_assignment(self, tmp_path: Path, connected: bool) -> None:
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task()
        config = ProjectConfig(ldap=LdapConfig(enabled=True))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = connected
        mock_client.search_people.return_value = []

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            result = await role.execute(ctx)

        assert result.success
        assert mock_client.search_people.called is connected
        adapter.assign_to_user.assert_not_called()

    async def test_ldap_unavailable_falls_back_gracefully(self, tmp_path: Path) -> None:
        """create_ldap_client() returning None (package missing/disabled) never raises."""
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = self._ready_task()
        config = ProjectConfig(ldap=LdapConfig(enabled=True))
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=None):
            result = await role.execute(ctx)

        assert result.success
        adapter.assign_to_user.assert_not_called()


# ---------------------------------------------------------------------------
# Researcher role
# ---------------------------------------------------------------------------


class TestResearcherRole:
    def test_metadata(self) -> None:
        from sova.roles.researcher import ResearcherRole

        role = ResearcherRole()
        assert role.name == "researcher"
        assert TaskState.TRIAGED in role.allowed_input_states
        assert role.output_state == TaskState.RESEARCHED

    def test_researcher_in_pipeline_roles(self) -> None:
        from sova.ipc.runtime import _PIPELINE_ROLES

        assert "researcher" in _PIPELINE_ROLES

    async def test_execute_moves_to_researched(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.researcher import ResearcherRole

        adapter = _mock_adapter(TaskState.TRIAGED)
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        role = ResearcherRole()

        mock_result = WorkflowResult(success=True, final_status=TaskStatus.DONE, task_run_id=1)
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await role.execute(ctx)

        assert result.success
        assert result.output_state == TaskState.RESEARCHED
        adapter.transition_state.assert_awaited_once_with("42", TaskState.RESEARCHED)

    async def test_workflow_failure_returns_failure(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.researcher import ResearcherRole

        adapter = _mock_adapter(TaskState.TRIAGED)
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        role = ResearcherRole()

        mock_result = WorkflowResult(
            success=False, final_status=TaskStatus.FAILED, task_run_id=1, error="Research step failed"
        )
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await role.execute(ctx)

        assert not result.success
        adapter.transition_state.assert_not_called()

    async def test_spec_awaiting_approval_transitions_and_returns_failure(self, tmp_path: Path) -> None:
        """When the spec step pauses for human review, the issue label advances to RESEARCHED
        (blocking supervisor re-spawn) but RoleResult.success is False."""
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.researcher import ResearcherRole

        adapter = _mock_adapter(TaskState.TRIAGED)
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        role = ResearcherRole()

        mock_result = WorkflowResult(success=False, final_status=TaskStatus.AWAITING_APPROVAL, task_run_id=1)
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await role.execute(ctx)

        assert not result.success
        assert "awaiting" in result.summary.lower()
        adapter.transition_state.assert_awaited_once_with("42", TaskState.RESEARCHED)

    async def test_invalid_pipeline_config_fails_cleanly(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.roles.researcher import ResearcherRole

        adapter = _mock_adapter(TaskState.TRIAGED)
        cfg = ProjectConfig()
        cfg.pipelines.researcher = ["fetch_task", "no_such_step"]
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter, config=cfg)

        result = await ResearcherRole().execute(ctx)

        assert not result.success
        assert "no_such_step" in (result.error or "")
        adapter.transition_state.assert_not_awaited()

    def test_get_steps_returns_researcher_pipeline(self) -> None:
        from sova.roles.researcher import ResearcherRole

        role = ResearcherRole()
        steps = role.get_steps()
        names = [s.name for s in steps]
        assert names == ["fetch_task", "research", "spec"]


# ---------------------------------------------------------------------------
# Researcher pipeline steps
# ---------------------------------------------------------------------------


class TestFetchTaskStep:
    async def test_validate_output_passes_when_task_set(self, tmp_path: Path) -> None:
        from sova.core.steps.fetch_task import FetchTaskStep

        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED)
        ctx.task = Task(id="42", title="Test", body="body", state=TaskState.TRIAGED)
        step = FetchTaskStep()

        gate = await step.validate_output(ctx)
        assert gate.passed

    async def test_validate_output_fails_when_task_missing(self, tmp_path: Path) -> None:
        from sova.core.steps.fetch_task import FetchTaskStep

        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED)
        ctx.task = None
        step = FetchTaskStep()

        gate = await step.validate_output(ctx)
        assert not gate.passed


class TestResearchStep:
    async def test_execute_success(self, tmp_path: Path) -> None:
        from decimal import Decimal
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep
        from sova.llm.models import LLMResult

        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED)
        step = ResearchStep()

        llm_result = LLMResult(
            text="done",
            model="sonnet",
            cost_usd=Decimal("0.02"),
            input_tokens=100,
            output_tokens=50,
        )
        with patch(
            "sova.core.steps.research.invoke_command", new_callable=AsyncMock, return_value=llm_result
        ) as mock_invoke:
            result = await step.execute(ctx)

        assert result.success
        assert result.cost_usd == Decimal("0.02")
        assert ctx.cost_usd == Decimal("0.02")
        assert mock_invoke.call_args.kwargs["task_type"] == "research"

    async def test_execute_honors_researcher_model(self, tmp_path: Path) -> None:
        # roles.researcher_model must apply here too, matching SpecStep's
        # resolution so the setting has one meaning across both steps (#1129).
        from decimal import Decimal
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep
        from sova.llm.models import LLMResult

        config = ProjectConfig(roles=RolesConfig(researcher_model="custom-researcher-model"))
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, config=config)
        step = ResearchStep()

        llm_result = LLMResult(
            text="done", model="sonnet", cost_usd=Decimal("0.02"), input_tokens=100, output_tokens=50
        )
        with patch(
            "sova.core.steps.research.invoke_command", new_callable=AsyncMock, return_value=llm_result
        ) as mock_invoke:
            await step.execute(ctx)

        assert mock_invoke.call_args.kwargs["model"] == "custom-researcher-model"

    async def test_execute_file_not_found_error(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep

        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED)
        step = ResearchStep()

        with patch(
            "sova.core.steps.research.invoke_command",
            new_callable=AsyncMock,
            side_effect=FileNotFoundError("/research command not found"),
        ):
            result = await step.execute(ctx)

        assert not result.success
        assert "Missing command" in result.error

    async def _run_command_research(
        self,
        tmp_path: Path,
        before: Task,
        after: Task | Exception,
        restore_error: Exception | None = None,
        read_back: Task | None = None,
        invoke_error: BaseException | None = None,
        lossless_body: bool = True,
    ):
        """Run the /research command path where the tracker shows *before*, then *after*, then *read_back*.

        *read_back* is what a restore reads back, the snapshot by default. *invoke_error* makes the command
        raise after the model may have written; *lossless_body* False models Jira.
        """
        from sova.core.steps.research import ResearchStep
        from sova.llm.models import LLMResult

        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.side_effect = [before, after, read_back or before]
        adapter.edit_body.side_effect = restore_error
        adapter.lossless_body = lossless_body
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        llm_result = LLMResult(text="done", model="m", cost_usd=Decimal("0.02"), input_tokens=1, output_tokens=1)
        with patch(
            "sova.core.steps.research.invoke_command",
            new_callable=AsyncMock,
            return_value=llm_result,
            side_effect=invoke_error,
        ):
            result = await ResearchStep().execute(ctx)
        return result, adapter

    @staticmethod
    def _task(body: str, title: str = "Warn on bad models") -> Task:
        return Task(id="42", title=title, body=body, state=TaskState.TRIAGED)

    @pytest.mark.parametrize(
        ("after_body", "problem"),
        [
            ("Another issue's entire body.\n\n## Research\n\n**Issue**: Warn on bad models", "original text"),
            (
                "Original body.\n\n## Research\n\n**Issue**: Rewrite the dashboard\n**Complexity**: simple",
                "another issue",
            ),
            # the model's formatting must not hide the foreign title: list marker, colon in the bold, indent
            ("Original body.\n\n## Research\n\n- **Issue**: Rewrite the dashboard", "another issue"),
            ("Original body.\n\n## Research\n\n**Issue:** Rewrite the dashboard", "another issue"),
            ("Original body.\n\n## Research\n\n  **Issue**: Rewrite the dashboard", "another issue"),
        ],
    )
    async def test_command_result_that_replaced_the_body_or_named_another_issue_is_restored(
        self, tmp_path: Path, after_body: str, problem: str
    ) -> None:
        """/research rewrites the whole body, so a stale temp file can replace it (gwym#1019): fail, restore."""
        before = self._task("Original body.\n")
        result, adapter = await self._run_command_research(tmp_path, before, self._task(after_body))

        assert not result.success
        assert problem in result.error
        assert "restored" in result.error
        assert result.cost_usd == Decimal("0.02")
        adapter.edit_body.assert_awaited_once_with("42", "Original body.\n")

    @pytest.mark.parametrize("error", [TimeoutError("step deadline"), RuntimeError("cli crashed")])
    async def test_command_failure_after_the_write_still_restores_a_replaced_body(
        self, tmp_path: Path, error: Exception
    ) -> None:
        """The model writes in Step 5 and keeps working, so a timeout or crash can follow a replaced body."""
        result, adapter = await self._run_command_research(
            tmp_path, self._task("Original body."), self._task("Foreign body."), invoke_error=error
        )

        assert not result.success
        assert str(error) in result.error
        assert "restored" in result.error
        assert not result.non_retryable
        adapter.edit_body.assert_awaited_once_with("42", "Original body.")

    async def test_command_failure_with_an_untouched_body_keeps_the_plain_failure(self, tmp_path: Path) -> None:
        result, adapter = await self._run_command_research(
            tmp_path, self._task("Original body."), self._task("Original body."), invoke_error=TimeoutError("late")
        )

        assert result.summary == "Research timed out"
        assert "restored" not in result.error
        adapter.edit_body.assert_not_awaited()

    async def test_command_cancelled_by_the_engine_restores_a_replaced_body(self, tmp_path: Path) -> None:
        import asyncio

        from sova.core.steps.research import ResearchStep

        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.side_effect = [
            self._task("Original body."),
            self._task("Foreign body."),
            self._task("Original body."),
        ]
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        with patch(
            "sova.core.steps.research.invoke_command", new_callable=AsyncMock, side_effect=asyncio.CancelledError()
        ):
            with pytest.raises(asyncio.CancelledError):
                await ResearchStep().execute(ctx)

        adapter.edit_body.assert_awaited_once_with("42", "Original body.")

    async def test_failed_restore_is_non_retryable_and_leaves_the_snapshot_in_a_comment(self, tmp_path: Path) -> None:
        result, adapter = await self._run_command_research(
            tmp_path,
            self._task("Original `code` body."),
            self._task("Foreign body."),
            restore_error=RuntimeError("gh down"),
        )

        assert result.non_retryable
        adapter.post_comment.assert_awaited_once()
        comment = adapter.post_comment.await_args.args[1]
        assert "sova:research-manual-restore" in comment
        assert "Original `code` body." in comment

    async def test_jira_shaped_body_that_differs_only_in_rendering_is_accepted_and_never_restored(
        self, tmp_path: Path
    ) -> None:
        """Jira flattens the ADF description, so link and code rendering differ and the prefix check is skipped."""
        before = self._task("See the guide for `make check`.\nSecond paragraph.")
        after = self._task(
            "See [the guide](https://x.example/guide) for make check.\nSecond paragraph."
            "\n\n## Research\n\n**Issue**: Warn on bad models"
        )
        result, adapter = await self._run_command_research(tmp_path, before, after, lossless_body=False)

        assert result.success
        adapter.edit_body.assert_not_awaited()

    async def test_jira_shaped_foreign_section_fails_without_an_edit_body_restore(self, tmp_path: Path) -> None:
        before = self._task("Original body.")
        after = self._task("Original body.\n\n## Research\n\n**Issue**: Rewrite the dashboard")
        result, adapter = await self._run_command_research(tmp_path, before, after, lossless_body=False)

        assert not result.success
        assert result.non_retryable
        assert "description history" in result.error
        adapter.edit_body.assert_not_awaited()
        adapter.post_comment.assert_awaited_once()

    async def test_command_rejection_says_so_when_the_restore_fails(self, tmp_path: Path) -> None:
        result, _ = await self._run_command_research(
            tmp_path, self._task("Original body."), self._task("Foreign body."), restore_error=RuntimeError("gh down")
        )

        assert not result.success
        assert "restoring the original body failed" in result.error
        assert "gh down" in result.error

    async def test_command_rejection_says_so_when_the_restore_does_not_take(self, tmp_path: Path) -> None:
        """edit_body returns silently when the egress filter blocks the body; the read-back catches it."""
        result, adapter = await self._run_command_research(
            tmp_path, self._task("Original body."), self._task("Foreign body."), read_back=self._task("Foreign body.")
        )

        assert not result.success
        assert "restoring the original body failed" in result.error
        adapter.edit_body.assert_awaited_once_with("42", "Original body.")

    def test_research_command_write_back_is_pinned(self) -> None:
        """gwym#1019: the write-back reused another run's temp file from the wrong directory and kept no prefix."""
        command = (
            Path(__file__).resolve().parent.parent / "sova" / "commands" / "data" / "commands" / "research.md"
        ).read_text(encoding="utf-8")
        step5 = command.split("### Step 5", 1)[1].split("### Step 6", 1)[0]
        for block in step5.split("```bash")[1:]:
            block = block.split("```", 1)[0]
            assert 'cd "$(git rev-parse --show-toplevel)"' in block
            assert 'BODY=$(mktemp "${TMPDIR:-/tmp}/research-{{ arguments }}.XXXXXX")' in block
            assert "trap 'rm -f \"$BODY\"' EXIT" in block
        # gh prints a newline for an empty body, so a file-size test never fires
        assert "grep -q '[^[:space:]]' \"$BODY\"" in step5
        assert '[ -s "$BODY" ]' not in step5

    async def test_command_result_that_cannot_be_reread_fails_without_a_restore(self, tmp_path: Path) -> None:
        result, adapter = await self._run_command_research(
            tmp_path, self._task("Original body."), RuntimeError("tracker unreachable")
        )

        assert not result.success
        assert "unknown" in result.error
        adapter.edit_body.assert_not_awaited()

    @pytest.mark.parametrize(
        ("body", "comments", "snapshot_body", "passed"),
        [
            ("Body.\n\n## Research\n\n**Issue**: Rewrite the dashboard", [], "Body.", False),
            ("Body.\n\n## Research\n\n**Issue**: Warn on bad models", [], "Body.", True),
            ("Body.\n\n## Research\n\n**Complexity**: simple", [], "Body.", True),
            ("Body.\n\n## Research\n\n- **Issue**: Rewrite the dashboard", [], "Body.", False),
            ("Body.\n\n## Research\n\n**Issue:** Rewrite the dashboard", [], "Body.", False),
            ("Body.\n\n## Research\n\n**Issue:** Warn on bad models", [], "Body.", True),
            # the command appends, so the last heading is the one to read
            (
                "## Research\n\n**Issue**: Old\n\n## Research\n\n**Issue**: Warn on bad models",
                [],
                "## Research\n\n**Issue**: Old",
                True,
            ),
            # a foreign section appended after an existing one
            (
                "## Research\n\n**Issue**: Warn on bad models\n\n## Research\n\n**Issue**: Rewrite the dashboard",
                [],
                "## Research\n\n**Issue**: Warn on bad models",
                False,
            ),
            # an older section for a title since renamed, left unchanged by this run
            ("Body.\n\n## Research\n\n**Issue**: Old title", [], "Body.\n\n## Research\n\n**Issue**: Old title", True),
            # no snapshot (runtime path): the title is not checked
            ("Body.\n\n## Research\n\n**Issue**: Rewrite the dashboard", [], None, True),
            # quoting or emphasis around a title with backticks and regex characters
            ("Body.\n\n## Research\n\n**Issue**: Fix 'sova config' crash (a+b)", [], "Body.", True),
            ("Body.\n\n## Research\n\n**Issue**: Fix `sova config` crash (a+b)", [], "Body.", True),
            ("No research.", ["## Research\n\n**Issue**: Rewrite the dashboard"], "No research.", False),
            ("No research.", ["## Research\n\n**Issue**: Warn on bad models"], "No research.", True),
        ],
    )
    async def test_validate_output_checks_the_section_names_this_issue(
        self, tmp_path: Path, body: str, comments: list[str], snapshot_body: str | None, passed: bool
    ) -> None:
        from sova.core.steps.research import ResearchStep

        quoted = "Fix" in body
        title = "Fix `sova config` crash (a+b)" if quoted else "Warn on bad models"
        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.return_value = self._task(body, title)
        adapter.get_comments.return_value = comments
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        ctx.research_snapshot = None if snapshot_body is None else self._task(snapshot_body, title)

        gate = await ResearchStep().validate_output(ctx)

        assert gate.passed is passed

    @staticmethod
    def _text_only_provider() -> MagicMock:
        from sova.llm.provider import ProviderCapabilities

        return MagicMock(capabilities=ProviderCapabilities(runs_commands_with_tools=False))

    def _research_ctx(self, tmp_path: Path, body: str) -> ExecutionContext:
        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.return_value = Task(id="42", title="Warn on bad models", body=body, state=TaskState.TRIAGED)
        return _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)

    @pytest.mark.parametrize(
        ("body_after_agent", "expected_write"),
        [
            ("Original body.\n\nClarified while the agent ran.", "Original body.\n\nClarified while the agent ran."),
            ("Original body.\n\n## Research\n\nAnother run's section.", None),
        ],
    )
    async def test_text_only_provider_writes_onto_the_current_body(
        self, body_after_agent: str, expected_write: str | None, tmp_path: Path
    ) -> None:
        """The agent runs for minutes: an edit made meanwhile is kept, and an existing section is left alone."""
        from decimal import Decimal
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep
        from sova.llm.models import LLMResult

        ctx = self._research_ctx(tmp_path, "Original body.")
        ctx.adapter.get_task.side_effect = [
            Task(id="42", title="Warn on bad models", body="Original body.", state=TaskState.TRIAGED),
            Task(id="42", title="Warn on bad models", body=body_after_agent, state=TaskState.TRIAGED),
        ]
        agent_out = LLMResult(text="## Research\n\n**Complexity**: simple", model="m", cost_usd=Decimal("0"))
        with (
            patch("sova.core.steps.research.get_provider", return_value=self._text_only_provider()),
            patch("sova.core.steps.research.dispatch_runtime_prompt", new_callable=AsyncMock, return_value=agent_out),
        ):
            result = await ResearchStep().execute(ctx)

        assert result.success
        if expected_write is None:
            ctx.adapter.edit_body.assert_not_awaited()
        else:
            ctx.adapter.edit_body.assert_awaited_once_with(
                "42", f"{expected_write}\n\n## Research\n\n**Complexity**: simple\n"
            )

    @pytest.mark.parametrize(
        ("text", "truncated", "error_fragment"),
        [
            ("I could not finish.", False, "## Research"),
            # A known-cut preview with no complete copy must not publish a partial section.
            ("## Research\n\n**Complexity**: simple\n\n### Risks\n\n- cut mid", True, "cut short"),
        ],
        ids=["no-section", "truncated-without-full-text"],
    )
    async def test_text_only_provider_without_usable_section_fails_and_writes_nothing(
        self, text: str, truncated: bool, error_fragment: str, tmp_path: Path
    ) -> None:
        from decimal import Decimal
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep
        from sova.llm.models import LLMResult

        ctx = self._research_ctx(tmp_path, "Original body.")
        agent_out = LLMResult(text=text, model="m", cost_usd=Decimal("0"), truncated=truncated)
        with (
            patch("sova.core.steps.research.get_provider", return_value=self._text_only_provider()),
            patch("sova.core.steps.research.dispatch_runtime_prompt", new_callable=AsyncMock, return_value=agent_out),
        ):
            result = await ResearchStep().execute(ctx)

        assert not result.success
        assert error_fragment in result.error
        ctx.adapter.edit_body.assert_not_awaited()

    @pytest.mark.parametrize(
        ("body", "success"),
        [("Body.\n\n## Research\n\nAlready done.", True), ("   ", False)],
    )
    async def test_text_only_provider_skips_researched_or_empty_issue(
        self, body: str, success: bool, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from sova.core.steps.research import ResearchStep

        ctx = self._research_ctx(tmp_path, body)
        with (
            patch("sova.core.steps.research.get_provider", return_value=self._text_only_provider()),
            patch("sova.core.steps.research.dispatch_runtime_prompt", new_callable=AsyncMock) as mock_runtime,
        ):
            result = await ResearchStep().execute(ctx)

        assert result.success is success
        mock_runtime.assert_not_awaited()
        ctx.adapter.edit_body.assert_not_awaited()

    def test_crlf_body_counts_as_researched(self) -> None:
        """GitHub stores a web-UI-edited body with CRLF line endings; ``$`` alone would miss the heading."""
        from sova.core.steps.research import extract_research_section, has_research_section, split_research_section

        body = "Fix it.\r\n\r\n## Research\r\n\r\n**Complexity**: simple\r\n"
        assert has_research_section(body)
        assert extract_research_section(body) is not None
        before, section = split_research_section(body)
        assert before == "Fix it.\r\n\r\n"
        assert section.startswith("## Research")
        assert split_research_section("no section") == ("no section", "")

    async def test_researcher_role_ignores_a_look_alike_heading(self) -> None:
        from sova.adapters.base import Task, TaskState
        from sova.roles.researcher import ResearcherRole

        role = ResearcherRole()
        for body, ready in (("## Research\nnotes", True), ("## Research links\n- a", False)):
            task = Task(id="42", title="t", body=body, state=TaskState.TRIAGED)
            assessment = await role.assess_task(task)
            assert (assessment.suggested_role == "developer") is ready

    def test_extract_research_section_unwraps_a_markdown_fence(self) -> None:
        from sova.core.steps.research import extract_research_section

        fenced = "Here it is:\n```markdown\n## Research\n\n**Complexity**: trivial\n```"
        assert extract_research_section(fenced) == "## Research\n\n**Complexity**: trivial"
        assert extract_research_section("no heading here") is None
        assert extract_research_section("## Researcher notes\n") is None

    def test_runtime_prompt_headings_match_the_research_command(self) -> None:
        """The runtime prompt mirrors /research's template; keep the ### sections in step."""
        import re

        from sova.core.steps.research import RUNTIME_RESEARCH_PROMPT

        command = (
            Path(__file__).resolve().parent.parent / "sova" / "commands" / "data" / "commands" / "research.md"
        ).read_text(encoding="utf-8")
        template = command.split("```markdown", 1)[1].split("```", 1)[0]
        assert re.findall(r"^### (.+)$", RUNTIME_RESEARCH_PROMPT, re.MULTILINE) == re.findall(
            r"^### (.+)$", template, re.MULTILINE
        )

    @pytest.mark.parametrize(
        ("body", "comments"),
        [
            pytest.param("Some text\n\n## Research\n\nFindings here", [], id="in-body"),
            pytest.param("No research here", ["Some comment", "## Research\n\nFindings here"], id="in-comments"),
        ],
    )
    async def test_validate_output_passes_with_research(self, tmp_path: Path, body: str, comments: list[str]) -> None:
        from sova.core.steps.research import ResearchStep

        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.TRIAGED)
        adapter.get_comments.return_value = comments
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        step = ResearchStep()

        gate = await step.validate_output(ctx)
        assert gate.passed

    @pytest.mark.parametrize(
        "get_comments",
        [
            pytest.param({"return_value": ["Some unrelated comment"]}, id="not-in-comments"),
            # The comments lookup is best-effort: an adapter/transport failure must
            # fall through to the "not found" verdict rather than propagate, since
            # the body already proved the section is absent.
            pytest.param({"side_effect": RuntimeError("tracker unreachable")}, id="comments-fetch-raises"),
        ],
    )
    async def test_validate_output_fails_without_research_anywhere(
        self, tmp_path: Path, get_comments: dict[str, object]
    ) -> None:
        from sova.core.steps.research import ResearchStep

        adapter = _mock_adapter(TaskState.TRIAGED)
        adapter.get_task.return_value = Task(id="42", title="Test", body="No research here", state=TaskState.TRIAGED)
        adapter.get_comments = AsyncMock(**get_comments)
        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED, adapter=adapter)
        step = ResearchStep()

        gate = await step.validate_output(ctx)

        assert not gate.passed
        assert "comments" in gate.reason


# ---------------------------------------------------------------------------
# WorkflowEngine: _adopt_task_run hardening
# ---------------------------------------------------------------------------


class TestAdoptTaskRun:
    async def test_raises_on_missing_task_run(self, tmp_path: Path) -> None:
        from sova.core.workflow import WorkflowEngine

        ctx = _make_ctx(tmp_path, role="researcher", state=TaskState.TRIAGED)
        ctx.task_run_id = 99999
        steps = []
        engine = WorkflowEngine(steps=steps, ctx=ctx)
        engine._task_run_id = 99999

        with pytest.raises(RuntimeError, match="TaskRun 99999 not found"):
            await engine._adopt_task_run()


# ---------------------------------------------------------------------------
# Developer role
# ---------------------------------------------------------------------------


class TestDeveloperRole:
    def test_metadata(self) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        assert role.name == "developer"
        assert TaskState.RESEARCHED in role.allowed_input_states
        assert role.output_state == TaskState.IN_REVIEW

    async def test_execute_force_bypasses_gate_3(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.BACKLOG, adapter=adapter, force=True)
        role = DeveloperRole()

        mock_result = WorkflowResult(success=True, final_status=TaskStatus.DONE, task_run_id=1)
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await role.execute(ctx)

        assert result.success

    async def test_execute_transitions_to_in_progress(self, tmp_path: Path) -> None:
        """Developer must move issue to IN_PROGRESS on the tracker before running steps.

        Without pr_number, those steps are the full development pipeline.
        """
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.RESEARCHED)
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.RESEARCHED, adapter=adapter)
        role = DeveloperRole()

        mock_result = WorkflowResult(success=True, final_status=TaskStatus.DONE, task_run_id=1)
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await role.execute(ctx)

        assert result.success
        adapter.transition_state.assert_called_once_with("42", TaskState.IN_PROGRESS)

    async def test_execute_reports_awaiting_approval_as_paused(self, tmp_path: Path) -> None:
        """A run a step stopped in a handoff (a timed-out self-review's partial work) is paused, not failed."""
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.RESEARCHED)
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.RESEARCHED, adapter=adapter)

        mock_result = WorkflowResult(success=False, final_status=TaskStatus.AWAITING_APPROVAL, task_run_id=1)
        with patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)):
            result = await DeveloperRole().execute(ctx)

        assert not result.success
        assert result.awaiting_approval
        assert result.error is None

    async def test_address_review_discovers_branch_from_pr(self, tmp_path: Path) -> None:
        """Address-review should discover branch_name from the PR when not set."""
        from unittest.mock import patch

        from sova.core.workflow import WorkflowResult
        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=88)
        assert ctx.branch_name == ""
        role = DeveloperRole()

        mock_result = WorkflowResult(success=True, final_status=TaskStatus.DONE, task_run_id=1)
        with (
            patch.object(WorkflowEngine, "run", new=AsyncMock(return_value=mock_result)),
            patch(
                "sova.roles.developer.get_pr_branch",
                new_callable=AsyncMock,
                return_value="feat/issue-42",
            ),
        ):
            result = await role.execute(ctx)

        assert result.success
        assert ctx.branch_name == "feat/issue-42"

    async def test_address_review_fails_cleanly_when_branch_unresolved(self, tmp_path: Path) -> None:
        """Regression for PR #1015: an unresolved branch_name must surface as a
        clean RoleResult failure, not propagate out of execute() as a raw
        RuntimeError (which would crash the CLI process before ever reaching
        PushStep)."""
        from unittest.mock import patch

        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=88)
        role = DeveloperRole()

        with (
            patch.object(WorkflowEngine, "run", new=AsyncMock()) as mock_run,
            patch(
                "sova.roles.developer.get_pr_branch",
                new_callable=AsyncMock,
                return_value="",
            ),
        ):
            result = await role.execute(ctx)

        assert not result.success
        assert "branch_name" in (result.error or "")
        mock_run.assert_not_awaited()

    async def test_invalid_pipeline_config_fails_cleanly(self, tmp_path: Path) -> None:
        """An unknown step name in [pipelines] fails the run instead of crashing the agent."""
        from sova.config.models import ProjectConfig
        from sova.roles.developer import DeveloperRole

        adapter = _mock_adapter(TaskState.RESEARCHED)
        cfg = ProjectConfig()
        cfg.pipelines.developer = ["sync", "no_such_step"]
        ctx = _make_ctx(tmp_path, role="developer", state=TaskState.RESEARCHED, adapter=adapter, config=cfg)

        result = await DeveloperRole().execute(ctx)

        assert not result.success
        assert "no_such_step" in (result.error or "")
        # The issue must not be left in IN_PROGRESS with no agent running.
        adapter.transition_state.assert_not_awaited()

    def test_get_steps_returns_developer_pipeline(self) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        steps = role.get_steps()
        names = [s.name for s in steps]
        assert "sync" in names
        assert "develop" in names
        assert "push" in names
        assert "create_pr" in names
        assert "handoff_to_reviewer" in names


# ---------------------------------------------------------------------------
# Developer: address review worktree discovery
# ---------------------------------------------------------------------------


class TestDiscoverAddressReviewContext:
    async def test_branch_based_worktree_fallback(self, tmp_path: Path) -> None:
        """When issue is missing, find worktree via branch name."""
        from unittest.mock import AsyncMock, patch

        from sova.roles.developer import DeveloperRole

        ctx = _make_ctx(
            tmp_path,
            issue_number="",
            pr_number=100,
        )
        role = DeveloperRole()
        wt_path = tmp_path / ".claude" / "worktrees" / "55"
        wt_path.mkdir(parents=True)

        with (
            patch(
                "sova.roles.developer.get_pr_branch",
                new_callable=AsyncMock,
                return_value="feat/issue-55",
            ),
            patch(
                "sova.roles.developer.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=wt_path,
            ) as mock_find,
        ):
            await role._discover_address_review_context(ctx)

        assert ctx.branch_name == "feat/issue-55"
        mock_find.assert_awaited_once_with("feat/issue-55", cwd=tmp_path)
        assert ctx.worktree_dir == wt_path

    async def test_issue_based_worktree_preferred(self, tmp_path: Path) -> None:
        """When issue is present, use issue-based worktree lookup (existing behaviour)."""
        from unittest.mock import AsyncMock, patch

        from sova.roles.developer import DeveloperRole

        wt_path = tmp_path / ".claude" / "worktrees" / "42"
        wt_path.mkdir(parents=True)

        ctx = _make_ctx(
            tmp_path,
            issue_number="42",
            pr_number=100,
            branch_name="feat/issue-42",
        )
        role = DeveloperRole()

        with patch(
            "sova.roles.developer.find_worktree_by_branch",
            new_callable=AsyncMock,
        ) as mock_find:
            await role._discover_address_review_context(ctx)

        assert ctx.worktree_dir == wt_path
        mock_find.assert_not_awaited()

    async def test_branch_fallback_skips_main_repo(self, tmp_path: Path) -> None:
        """Branch-based lookup must not set worktree_dir to the project root."""
        from unittest.mock import AsyncMock, patch

        from sova.roles.developer import DeveloperRole

        ctx = _make_ctx(
            tmp_path,
            issue_number="",
            pr_number=200,
        )
        role = DeveloperRole()

        with (
            patch(
                "sova.roles.developer.get_pr_branch",
                new_callable=AsyncMock,
                return_value="fix/bug",
            ),
            patch(
                "sova.roles.developer.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=tmp_path,
            ),
        ):
            await role._discover_address_review_context(ctx)

        assert ctx.worktree_dir is None

    async def test_raises_when_branch_name_unresolved_despite_existing_worktree(self, tmp_path: Path) -> None:
        """Regression for PR #1015: a pre-existing worktree must not mask an
        unresolved branch_name. get_pr_branch() returning "" (matching its
        real failure contract) must still cause discovery to fail loudly."""
        from unittest.mock import AsyncMock, patch

        from sova.roles.developer import DeveloperRole

        wt_path = tmp_path / ".claude" / "worktrees" / "pr-1015"
        wt_path.mkdir(parents=True)

        ctx = _make_ctx(
            tmp_path,
            issue_number="",
            pr_number=1015,
        )
        role = DeveloperRole()

        with patch(
            "sova.roles.developer.get_pr_branch",
            new_callable=AsyncMock,
            return_value="",
        ):
            with pytest.raises(RuntimeError, match="branch_name"):
                await role._discover_address_review_context(ctx)

        # Worktree discovery (independent of branch_name) must still succeed.
        assert ctx.worktree_dir == wt_path
        assert ctx.branch_name == ""


# ---------------------------------------------------------------------------
# Reviewer role
# ---------------------------------------------------------------------------


class TestReviewerRole:
    def test_metadata(self) -> None:
        from sova.roles.reviewer import ReviewerRole

        role = ReviewerRole()
        assert role.name == "reviewer"
        assert TaskState.IN_REVIEW in role.allowed_input_states

    async def test_execute_reviews_issue_less_pr(self, tmp_path: Path) -> None:
        """An address-pr handoff on a PR without a linked issue reviews the PR, not issue ''."""
        import json
        from decimal import Decimal
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", adapter=adapter, issue_number="", pr_number=60)
        role = ReviewerRole()
        llm_resp = json.dumps({"findings": [], "summary": "OK"})
        llm_result = LLMResult(text=llm_resp, model="sonnet", cost_usd=Decimal("0"))

        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("ci/main-trunk", "abc123"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_title_body_state",
                new_callable=AsyncMock,
                return_value=("ci: make main the trunk", "PR body", "OPEN"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke,
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
        ):
            result = await role.execute(ctx)

        assert result.success, result.error
        adapter.get_task.assert_not_called()
        adapter.add_label.assert_not_called()
        assert "ci: make main the trunk" in mock_invoke.call_args.args[0]

    async def test_execute_issue_less_pr_continues_when_pr_text_fetch_fails(self, tmp_path: Path) -> None:
        """A failed PR title fetch leaves the 'PR #N' placeholder and the review still runs."""
        import json
        from decimal import Decimal
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", adapter=adapter, issue_number="", pr_number=60)
        llm_resp = json.dumps({"findings": [], "summary": "OK"})
        llm_result = LLMResult(text=llm_resp, model="sonnet", cost_usd=Decimal("0"))

        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("ci/main-trunk", "abc123"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_title_body_state",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh pr view failed"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke,
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
        ):
            result = await ReviewerRole().execute(ctx)

        assert result.success, result.error
        assert '">\nPR #60\n</issue_title id="' in mock_invoke.call_args.args[0]

    @pytest.mark.parametrize(("force", "reviewed"), [(False, False), (True, True)])
    async def test_execute_issue_less_pr_requires_open_pr(self, tmp_path: Path, force: bool, reviewed: bool) -> None:
        """A merged PR stands in for a closed issue: it is not reviewed unless forced."""
        import json
        from decimal import Decimal
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", adapter=adapter, issue_number="", pr_number=60, force=force)
        llm_result = LLMResult(
            text=json.dumps({"findings": [], "summary": "OK"}), model="sonnet", cost_usd=Decimal("0")
        )

        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("ci/main-trunk", "abc123"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_title_body_state",
                new_callable=AsyncMock,
                return_value=("ci: make main the trunk", "", "MERGED"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result) as mock_invoke,
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
        ):
            result = await ReviewerRole().execute(ctx)

        assert result.success is reviewed, result.error
        assert mock_invoke.called is reviewed
        if not reviewed:
            assert "PR is MERGED" in (result.error or "")

    async def test_execute_fails_without_issue_or_pr(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", adapter=adapter, issue_number="")

        result = await ReviewerRole().execute(ctx)

        assert not result.success
        assert "requires a PR number" in (result.error or "")
        adapter.get_task.assert_not_called()

    async def test_execute_fails_when_no_pr_found(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter)
        role = ReviewerRole()

        with patch(
            "sova.roles.reviewer.find_pr_for_issue",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await role.execute(ctx)

        assert not result.success
        assert "no linked pr" in result.error.lower()

    async def test_review_blocked_by_egress_is_not_reported_as_posted(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole, ReviewResult

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        adapter.post_pr_review = AsyncMock(return_value=False)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=99)

        posted = await ReviewerRole()._post_review_once(ctx, ReviewResult(summary="Fine."), "")

        assert posted is False
        adapter.post_pr_comment.assert_not_called()

    async def test_comment_fallback_blocked_by_egress_is_not_reported_as_posted(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole, ReviewResult

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        adapter.post_pr_review = AsyncMock(side_effect=RuntimeError("API down"))
        adapter.post_pr_comment = AsyncMock(return_value=False)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=99)

        assert await ReviewerRole()._post_review_once(ctx, ReviewResult(summary="Fine."), "") is False

    async def test_rejects_wrong_state_without_an_open_pr(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.BACKLOG, adapter=adapter)
        role = ReviewerRole()

        with patch("sova.roles.reviewer.find_pr_for_issue", new_callable=AsyncMock, return_value=None):
            result = await role.execute(ctx)

        assert not result.success
        assert "not in valid state for review" in result.summary
        adapter.transition_state.assert_not_awaited()

    @pytest.mark.parametrize("state", [TaskState.HUMAN_ONLY, TaskState.NEEDS_SPEC, TaskState.ON_QA, TaskState.DONE])
    async def test_does_not_move_a_state_that_is_a_persons_call_or_past_review(
        self, tmp_path: Path, state: TaskState
    ) -> None:
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(state)
        ctx = _make_ctx(tmp_path, role="reviewer", state=state, adapter=adapter, pr_number=99, branch_name="b")

        result = await ReviewerRole()._resolve_task(ctx)

        assert isinstance(result, RoleResult)
        assert not result.success
        adapter.transition_state.assert_not_awaited()

    @pytest.mark.parametrize(
        ("state", "pr_lookup"),
        [
            pytest.param(TaskState.IN_PROGRESS, {"return_value": ("t", "b", "MERGED")}, id="pr-not-open"),
            pytest.param(TaskState.IN_PROGRESS, {"side_effect": RuntimeError("gh")}, id="pr-state-unreadable"),
            # A mistyped or unrelated ``--pr`` must not relabel the issue: the body has to close or be part of it.
            pytest.param(
                TaskState.BACKLOG,
                {"return_value": ("t", "Closes #7, mentions #42", "OPEN")},
                id="open-pr-does-not-link-issue",
            ),
            # A ``None`` body (nothing links the issue) refuses the run instead of crashing it.
            pytest.param(TaskState.BACKLOG, {"return_value": ("t", None, "OPEN")}, id="open-pr-has-no-body"),
        ],
    )
    async def test_does_not_move_issue_without_an_open_pr_that_links_it(
        self, tmp_path: Path, state: TaskState, pr_lookup: dict[str, object]
    ) -> None:
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(state)
        ctx = _make_ctx(tmp_path, role="reviewer", state=state, adapter=adapter, pr_number=99, branch_name="b")

        with patch("sova.roles.reviewer.get_pr_title_body_state", new_callable=AsyncMock, **pr_lookup):
            result = await ReviewerRole()._resolve_task(ctx)

        assert isinstance(result, RoleResult)
        assert not result.success
        assert "not in valid state for review" in result.summary
        adapter.transition_state.assert_not_awaited()

    async def test_refuses_the_run_when_the_move_fails(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_PROGRESS)
        adapter.transition_state.side_effect = RuntimeError("tracker down")
        ctx = _make_ctx(
            tmp_path, role="reviewer", state=TaskState.IN_PROGRESS, adapter=adapter, pr_number=99, branch_name="b"
        )

        with patch(
            "sova.roles.reviewer.get_pr_title_body_state",
            new_callable=AsyncMock,
            return_value=("t", "Closes #42", "OPEN"),
        ):
            result = await ReviewerRole()._resolve_task(ctx)

        assert isinstance(result, RoleResult)
        assert not result.success

    @pytest.mark.parametrize("body", ["Closes #42", "## Issue\n\nPart of #42"])
    async def test_discovers_the_open_pr_and_moves_the_issue(self, tmp_path: Path, body: str) -> None:
        """The common ``/pr`` case: the run has no PR number, so the reviewer finds the PR itself."""
        from sova.git.operations import PRInfo
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.BACKLOG, adapter=adapter)

        with (
            patch(
                "sova.roles.reviewer.find_pr_for_issue",
                new_callable=AsyncMock,
                return_value=PRInfo(number=82, url="https://github.com/x/y/pull/82", branch="feat/issue-42"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_title_body_state",
                new_callable=AsyncMock,
                return_value=("t", body, "OPEN"),
            ) as mock_state,
        ):
            task = await ReviewerRole()._resolve_task(ctx)

        assert not isinstance(task, RoleResult)
        assert task.state is TaskState.IN_REVIEW
        assert ctx.pr_number == 82
        assert mock_state.await_args.args[0] == 82
        adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)


# ---------------------------------------------------------------------------
# Optional read-only Codex repo-context sub-call (issue #1126)
# ---------------------------------------------------------------------------


class TestReviewerGatherRepoContext:
    async def test_disabled_by_default_returns_empty(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole

        ctx = _make_ctx(tmp_path, role="reviewer")
        role = ReviewerRole()

        with patch("sova.roles.reviewer.run_shell", new_callable=AsyncMock) as mock_run:
            result = await role._gather_repo_context(ctx, ["a.py"])

        assert result == ""
        mock_run.assert_not_awaited()

    async def test_proceeds_without_unenforced_budget_opt_in(self, tmp_path: Path) -> None:
        """This sub-call bypasses CodexRuntime.spawn() entirely and requests no budget
        cap at all, so unlike a pipeline spawn with a requested cap, it must not require
        codex.allow_unenforced_budget: by CodexRuntime's own rule, an unbudgeted spawn
        needs no opt-in, and gating this sub-call on an unrelated pipeline-only flag
        would silently disable an explicitly enabled feature (issue #1128 review)."""
        from sova.config.models import ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        ctx = _make_ctx(tmp_path, role="reviewer", config=ProjectConfig(review=ReviewConfig(repo_context_agent=True)))
        role = ReviewerRole()

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout="", stderr=""),
            ) as mock_run,
        ):
            await role._gather_repo_context(ctx, ["a.py"])

        mock_run.assert_awaited_once()

    async def test_returns_empty_when_codex_unavailable(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        with patch("shutil.which", return_value=None):
            result = await role._gather_repo_context(ctx, ["a.py"])

        assert result == ""

    async def test_returns_context_text_on_success(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        stdout = (
            '{"type": "item.completed", "item": {"item_type": "agent_message", '
            '"text": "This module is called from three other places."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}\n'
        )

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ) as mock_run,
        ):
            result = await role._gather_repo_context(ctx, ["a.py"])

        assert result == "This module is called from three other places."
        args = mock_run.call_args.args
        assert args[:5] == ("codex", "exec", "--json", "--sandbox", "read-only")
        assert args[-2] == "--"
        assert ctx.input_tokens == 10
        assert ctx.output_tokens == 5

    async def test_multi_turn_usage_accumulates_not_last_wins(self, tmp_path: Path) -> None:
        """CodexStreamParser lifts its terminal latch between turns, so a stream
        with more than one turn.completed event must sum their usage rather than
        keep only the last one's, matching the sibling consumers of the same
        parser (agent_dispatch._run_agent_process, _parse_runtime_stream_line)
        that were fixed for this exact hazard (issue #1128 review, round 4)."""
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        stdout = (
            '{"type": "item.completed", "item": {"item_type": "agent_message", "text": "First turn."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}\n'
            '{"type": "turn.started"}\n'
            '{"type": "item.completed", "item": {"item_type": "agent_message", "text": "Second turn."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 8}}\n'
        )

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ),
        ):
            await role._gather_repo_context(ctx, ["a.py"])

        assert ctx.input_tokens == 30
        assert ctx.output_tokens == 13

    async def test_usage_on_an_unpriced_model_logged_as_unbudgeted(self, tmp_path: Path) -> None:
        """A metered sub-call on a model with no price entry (here no codex.model at all)
        reports cost_usd=$0/CostSource.UNKNOWN, so its spend is invisible to every
        dollar-based budget guard. A distinct warning must fire so the gap is at least
        traceable from the run log (issue #1394)."""
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        stdout = (
            '{"type": "item.completed", "item": {"item_type": "agent_message", '
            '"text": "Some background."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}\n'
        )

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ),
            patch("sova.roles.reviewer.log") as mock_log,
        ):
            await role._gather_repo_context(ctx, ["a.py"])

        assert ctx.cost_usd == 0
        assert mock_log.warning.call_args.args[0] == "reviewer.repo_context_cost_unbudgeted"

    async def test_metered_usage_on_a_priced_model_counts_toward_the_budget(self, tmp_path: Path) -> None:
        """Issue #1394: a metered sub-call on a priced model adds its estimate to ctx.cost_usd,
        which agent.max_budget and the per-issue gate read, and is not logged as unbudgeted."""
        import sys
        import types

        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.llm.models import CostSource
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        litellm = types.ModuleType("litellm")
        litellm.model_cost = {  # type: ignore[attr-defined]
            "gpt-6.1-sol": {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05}
        }
        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True, model="gpt-6.1-sol"),
            ),
        )
        stdout = (
            '{"type": "item.completed", "item": {"item_type": "agent_message", '
            '"text": "Some background."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 1000, "output_tokens": 100}}\n'
        )

        with (
            patch.dict(sys.modules, {"litellm": litellm}),
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ),
            patch("sova.roles.reviewer.log") as mock_log,
            patch("sova.llm.cost.record_cost", new_callable=AsyncMock) as mock_record,
        ):
            await ReviewerRole()._gather_repo_context(ctx, ["a.py"])

        assert ctx.cost_usd == Decimal("0.003000")
        # The label reaches the context too, so a step-level view does not read the estimate as exact.
        assert ctx.cost_source == CostSource.ESTIMATED
        assert "reviewer.repo_context_cost_unbudgeted" not in [c.args[0] for c in mock_log.warning.call_args_list]
        mock_record.assert_awaited_once()
        recorded = mock_record.call_args.args[0]
        assert (recorded.cost_usd, recorded.cost_source) == (Decimal("0.003000"), CostSource.ESTIMATED)

    @pytest.mark.parametrize("failure", [OperationalError("x", {}, Exception("locked")), RuntimeError("boom")])
    async def test_repo_context_cost_record_failure_keeps_the_context(self, tmp_path: Path, failure: Exception) -> None:
        """Any failed CostRecord write is logged and never loses the gathered context."""
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        stdout = (
            '{"type": "item.completed", "item": {"item_type": "agent_message", "text": "Background."}}\n'
            '{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}\n'
        )

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ),
            patch("sova.llm.cost.record_cost", AsyncMock(side_effect=failure)),
            patch("sova.roles.reviewer.log") as mock_log,
        ):
            result = await ReviewerRole()._gather_repo_context(ctx, ["a.py"])

        assert result == "Background."
        assert "reviewer.cost_record_failed" in [c.args[0] for c in mock_log.warning.call_args_list]

    async def test_exhausted_budget_skips_the_sub_call(self, tmp_path: Path) -> None:
        """The sub-call bypasses CodexRuntime.spawn(), so it checks the remaining budget itself."""
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True, model="gpt-6.1-sol"),
            ),
        )
        ctx.cost_usd = Decimal(str(ctx.config.agent.max_budget))

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch("sova.roles.reviewer.run_shell", new_callable=AsyncMock) as mock_run,
        ):
            assert await ReviewerRole()._gather_repo_context(ctx, ["a.py"]) == ""

        mock_run.assert_not_awaited()

    @pytest.mark.parametrize(
        "shell",
        [
            # A turn.failed/error terminal event must never be folded into the review
            # prompt as if it were repository context.
            pytest.param(
                {
                    "return_value": ShellResult(
                        returncode=1,
                        stdout='{"type": "turn.failed", "error": {"message": "stream error: 401 Unauthorized"}}\n',
                        stderr="",
                    )
                },
                id="failed-turn",
            ),
            pytest.param(
                {"return_value": ShellResult(returncode=-1, stdout="", stderr="", timed_out=True)}, id="timeout"
            ),
            pytest.param({"side_effect": OSError("boom")}, id="spawn-failure"),
        ],
    )
    async def test_returns_empty_when_sub_call_fails(self, tmp_path: Path, shell: dict[str, object]) -> None:
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch("sova.roles.reviewer.run_shell", new_callable=AsyncMock, **shell),
        ):
            result = await role._gather_repo_context(ctx, ["a.py"])

        assert result == ""

    async def test_appends_truncation_marker_when_cap_hit(self, tmp_path: Path) -> None:
        """The terminal event's text is capped at review.repo_context_max_chars; a
        result that hits the cap must say so rather than silently ending mid-sentence."""
        import json as _json

        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        max_chars = 2000
        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True, repo_context_max_chars=max_chars),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        long_text = "x" * 5000
        stdout = (
            _json.dumps({"type": "item.completed", "item": {"item_type": "agent_message", "text": long_text}})
            + "\n"
            + _json.dumps({"type": "turn.completed", "usage": {}})
            + "\n"
        )

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout=stdout, stderr=""),
            ),
        ):
            result = await role._gather_repo_context(ctx, ["a.py"])

        assert result.startswith("x" * max_chars)
        assert result.endswith("[context truncated]")

    async def test_env_excludes_untrusted_vars_but_includes_allowlisted_and_codex_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The sub-call must never inherit a GitHub token or DB URL, even if present in
        the process environment, but must get the allowlisted vars and CODEX_API_KEY."""
        from sova.config.models import CodexConfig, ProjectConfig, ReviewConfig
        from sova.roles.reviewer import ReviewerRole
        from sova.utils.shell import ShellResult

        monkeypatch.setenv("GH_TOKEN", "super-secret-token")
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://user:pass@host/db")
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setenv("CODEX_API_KEY", "codex-secret")
        monkeypatch.setenv("CODEX_HOME", "/custom/codex-home")
        monkeypatch.setenv("XDG_CONFIG_HOME", "/custom/xdg-config")

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            config=ProjectConfig(
                review=ReviewConfig(repo_context_agent=True),
                codex=CodexConfig(allow_unenforced_budget=True),
            ),
        )
        role = ReviewerRole()

        with (
            patch("shutil.which", return_value="/usr/local/bin/codex"),
            patch(
                "sova.roles.reviewer.run_shell",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout="", stderr=""),
            ) as mock_run,
        ):
            await role._gather_repo_context(ctx, ["a.py"])

        sub_env = mock_run.call_args.kwargs["env"]
        assert "GH_TOKEN" not in sub_env
        assert "SOVA_DATABASE_URL" not in sub_env
        assert sub_env["PATH"] == "/usr/bin"
        assert sub_env["CODEX_API_KEY"] == "codex-secret"
        assert sub_env["CODEX_HOME"] == "/custom/codex-home"
        assert sub_env["XDG_CONFIG_HOME"] == "/custom/xdg-config"


# ---------------------------------------------------------------------------
# Spec-anchored review helpers
# ---------------------------------------------------------------------------


def _spec_review_task(body: str = "") -> Task:
    """Task stub for the spec-anchored review tests (issue #42, under review)."""
    return Task(id="42", title="Test issue", body=body, state=TaskState.IN_REVIEW)


class TestSpecAnchoredReview:
    def test_format_addressed_findings_groups_by_source(self) -> None:
        from sova.roles.reviewer import _format_addressed_findings

        findings = [
            {"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "tool_id": "S1", "message": "Issue A"},
            {"source": "coderabbit", "severity": "HIGH", "file_path": "b.py", "tool_id": "", "message": "Issue B"},
            {"source": "sonarcloud", "severity": "MINOR", "file_path": "c.py", "tool_id": "S2", "message": "Issue C"},
        ]
        result = _format_addressed_findings(findings)
        assert "coderabbit (1 finding)" in result
        assert "sonarcloud (2 findings)" in result
        assert "[S1]" in result
        assert "[S2]" in result
        # No tool_id tag for coderabbit entry with empty tool_id
        assert "[HIGH]" in result
        assert "Issue B" in result
        assert "`a.py`" in result
        assert "`b.py`" in result

    @pytest.mark.parametrize(("handoff_pr", "expected"), [(60, 1), (61, 0)])
    async def test_issue_less_load_addressed_findings_only_from_same_pr(
        self, tmp_path: Path, handoff_pr: int, expected: int
    ) -> None:
        """Without an issue the newest handoff is read, so another PR's findings must not leak in."""
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file
        from sova.roles.reviewer import ReviewerRole

        findings = [{"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "tool_id": "S1", "message": "X"}]
        h = DashboardHandoff(
            source="developer",
            status="awaiting_action",
            summary="Done",
            pr_number=handoff_pr,
            details={"addressed_findings": findings},
        )
        write_handoff_file(tmp_path, h)

        ctx = _make_ctx(tmp_path, role="reviewer", issue_number="", pr_number=60)

        result = await ReviewerRole()._load_addressed_findings(ctx)
        assert len(result) == expected

    async def test_a_corrupt_handoff_file_does_not_stop_the_other_sources(self, tmp_path: Path) -> None:
        from sova.roles.reviewer import ReviewerRole

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-42.json").write_text("not json", encoding="utf-8")
        findings = [{"source": "sonarcloud", "message": "Issue"}]
        ctx = _make_ctx(tmp_path, issue_number="42", resume_run_id=7)
        with patch("sova.ipc.handoff.read_handoff", AsyncMock(return_value=MagicMock(addressed_findings=findings))):
            assert await ReviewerRole()._load_addressed_findings(ctx) == findings

    async def test_load_addressed_findings_from_db_skips_empty_runs(self, tmp_path: Path) -> None:
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.roles.reviewer import ReviewerRole

        session = await get_session()
        async with session.begin():
            # Older run WITH addressed_findings
            findings_data = [
                {"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "tool_id": "S1", "message": "Found"},
            ]
            tr1 = TaskRun(
                issue_number="42",
                role="developer",
                status="done",
                handoff_json={"addressed_findings": findings_data},
            )
            session.add(tr1)
            # Newer run WITHOUT addressed_findings (address-review cycle)
            tr2 = TaskRun(
                issue_number="42",
                role="developer",
                status="done",
                handoff_json={"some_other_key": "value"},
            )
            session.add(tr2)

        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW)
        ctx.issue_number = "42"
        ctx.project_dir = Path("/nonexistent")

        role = ReviewerRole()
        result = await role._load_addressed_findings(ctx)
        assert len(result) == 1
        assert result[0]["message"] == "Found"

    def test_load_spec_sections_uses_working_dir(self, tmp_path: Path) -> None:
        # Create a spec in the working_dir
        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec_file = specs_dir / "42-test.md"
        spec_file.write_text("## Solution\nDo X.\n\n## Edge Cases\nHandle Y.\n")

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            state=TaskState.IN_REVIEW,
            pr_number=99,
            worktree_dir=tmp_path,
            project_dir=tmp_path / "nonexistent",
        )
        task = _spec_review_task()
        result = load_spec_sections(ctx, task)
        assert result is not None
        assert "Solution" in result
        assert "Do X." in result["Solution"]

    def test_load_spec_sections_stale_degrades_with_caveat(self, tmp_path: Path) -> None:
        """A spec whose **Issue revision** hash no longer matches the live issue is still used,
        with an explicit caveat note, instead of being dropped outright."""

        specs_dir = tmp_path / ".claude" / "specs"
        specs_dir.mkdir(parents=True)
        spec_file = specs_dir / "42-test.md"
        spec_file.write_text("# Spec: Test issue\n**Issue revision**: deadbeef0000\n\n## Solution\nDo X.\n")

        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, pr_number=99)
        task = _spec_review_task()
        result = load_spec_sections(ctx, task)
        assert result is not None
        assert "Do X." in result["Solution"]
        assert "Staleness Note" in result
        assert "may be stale" in result["Staleness Note"]

    def test_load_spec_sections_exception_returns_none(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            state=TaskState.IN_REVIEW,
            pr_number=99,
            worktree_dir=tmp_path,
        )
        task = _spec_review_task()
        with patch("sova.core.review.run.find_spec_file", side_effect=OSError("disk error")):
            result = load_spec_sections(ctx, task)
        assert result is None

    async def test_execute_skips_repo_context_sub_call_when_panel_enabled(self, tmp_path: Path) -> None:
        """The panel path never consumes repo_context (see _run_review's panel
        branch), so _execute must not even pay for the sub-call's wall clock and
        Codex turn when review.panel.enabled is set. A regression that drops this
        guard would silently bill every panel review for an unused Codex turn."""
        from sova.config.models import ProjectConfig, ReviewConfig, ReviewPanelConfig
        from sova.roles.reviewer import ReviewerRole, ReviewResult

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            state=TaskState.IN_REVIEW,
            adapter=adapter,
            pr_number=99,
            config=ProjectConfig(review=ReviewConfig(repo_context_agent=True, panel=ReviewPanelConfig(enabled=True))),
        )
        role = ReviewerRole()

        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", "abc123"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.roles.reviewer.get_pr_head_sha", new_callable=AsyncMock, return_value="abc123"),
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
            patch("sova.core.review.run.run_panel", new_callable=AsyncMock, return_value=ReviewResult()),
            patch.object(role, "_gather_repo_context", new_callable=AsyncMock) as mock_gather,
        ):
            result = await role.execute(ctx)

        assert result.success
        mock_gather.assert_not_awaited()


# ---------------------------------------------------------------------------
# Role dispatcher
# ---------------------------------------------------------------------------


class TestRoleDispatcher:
    def test_resolve_role_from_state_backlog(self) -> None:
        from sova.roles.dispatcher import resolve_role_for_state

        role = resolve_role_for_state(TaskState.BACKLOG)
        assert role.name == "triage"

    def test_list_roles(self) -> None:
        from sova.roles.dispatcher import list_roles

        roles = list_roles()
        names = {r.name for r in roles}
        assert names == {"triage", "researcher", "developer", "reviewer", "planner"}


# ---------------------------------------------------------------------------
# TaskAssessment model validation
# ---------------------------------------------------------------------------


class TestTaskAssessment:
    def test_valid_assessment(self) -> None:
        a = TaskAssessment(
            suitability="ready",
            confidence=0.85,
            reasoning="Looks good",
        )
        assert a.suitability == "ready"
        assert a.confidence == 0.85
        assert a.missing_context == []
        assert a.estimated_complexity == "moderate"
        assert a.suggested_role == "developer"
        assert a.sub_tasks == []

    def test_all_suitability_values(self) -> None:
        for val in ("ready", "needs_spec", "needs_research", "human_only", "interactive"):
            a = TaskAssessment(suitability=val, confidence=0.5, reasoning="test")
            assert a.suitability == val

    def test_invalid_suitability_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TaskAssessment(suitability="invalid", confidence=0.5, reasoning="test")

    def test_confidence_bounds(self) -> None:
        from pydantic import ValidationError

        TaskAssessment(suitability="ready", confidence=0.0, reasoning="min")
        TaskAssessment(suitability="ready", confidence=1.0, reasoning="max")

        with pytest.raises(ValidationError):
            TaskAssessment(suitability="ready", confidence=1.5, reasoning="too high")

        with pytest.raises(ValidationError):
            TaskAssessment(suitability="ready", confidence=-0.1, reasoning="negative")

    def test_all_complexity_values(self) -> None:
        for val in ("trivial", "simple", "moderate", "complex", "epic"):
            a = TaskAssessment(
                suitability="ready",
                confidence=0.5,
                reasoning="test",
                estimated_complexity=val,
            )
            assert a.estimated_complexity == val

    def test_invalid_complexity_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TaskAssessment(
                suitability="ready",
                confidence=0.5,
                reasoning="test",
                estimated_complexity="impossible",
            )

    def test_with_all_fields(self) -> None:
        a = TaskAssessment(
            suitability="needs_research",
            confidence=0.6,
            reasoning="Needs investigation",
            missing_context=["affected files", "root cause"],
            estimated_complexity="complex",
            suggested_role="researcher",
            sub_tasks=["explore module A", "check module B"],
        )
        assert len(a.missing_context) == 2
        assert len(a.sub_tasks) == 2


# ---------------------------------------------------------------------------
# assess_task() on each role
# ---------------------------------------------------------------------------


class TestAssessTask:
    async def test_triage_bug_with_code_refs(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        body = "There is a bug in `sova/core/steps/create_pr.py` where the PR body is empty."
        task = Task(id="1", title="Bug fix", body=body, state=TaskState.BACKLOG, labels=["type:bug"])
        assessment = await role.assess_task(task)

        assert assessment.suitability == "ready"
        assert assessment.confidence >= 0.85

    async def test_researcher_assess_empty_body(self) -> None:
        from sova.roles.researcher import ResearcherRole

        role = ResearcherRole()
        task = Task(id="1", title="Test", body="", state=TaskState.TRIAGED)
        assessment = await role.assess_task(task)

        assert assessment.suitability == "needs_spec"
        assert assessment.confidence == 0.8
        assert len(assessment.missing_context) > 0

    async def test_researcher_assess_human_only_overrides_research_section(self) -> None:
        from sova.roles.researcher import ResearcherRole

        role = ResearcherRole()
        task = Task(
            id="1",
            title="Test",
            body="Some description\n\n## Research\n\nAlready done",
            state=TaskState.TRIAGED,
            labels=["agent:human-only"],
        )
        assessment = await role.assess_task(task)

        assert assessment.suitability == "human_only"

    async def test_developer_assess(self) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        task = Task(id="1", title="Test", state=TaskState.RESEARCHED)
        assessment = await role.assess_task(task)

        assert assessment.suitability == "ready"
        assert assessment.suggested_role == "developer"

    async def test_reviewer_assess(self) -> None:
        from sova.roles.reviewer import ReviewerRole

        role = ReviewerRole()
        task = Task(id="1", title="Test", state=TaskState.IN_REVIEW)
        assessment = await role.assess_task(task)

        assert assessment.suitability == "ready"
        assert assessment.suggested_role == "reviewer"


# ---------------------------------------------------------------------------
# Triage label application
# ---------------------------------------------------------------------------


class TestTriageLabelApplication:
    async def test_applies_ready_label(self, tmp_path: Path) -> None:
        from sova.roles.triage import TriageRole

        body = (
            "Implement feature X.\n\n"
            "## Acceptance Criteria\n"
            "- [ ] Update `src/main.py` to handle new case\n"
            "- [ ] Tests pass\n"
        )
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(
            id="42",
            title="Test",
            body=body,
            state=TaskState.BACKLOG,
        )
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter)
        role = TriageRole()

        await role.execute(ctx)

        adapter.add_label.assert_awaited_once_with("42", "agent:ready")

    async def test_label_matches_suitability(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        expected = {
            "ready": "agent:ready",
            "needs_spec": "agent:needs-spec",
            "needs_research": "agent:needs-research",
            "human_only": "agent:human-only",
            "interactive": "agent:interactive-recommended",
        }
        assert role.SUITABILITY_LABELS == expected

    def test_resolve_label_custom_override(self) -> None:
        from sova.config.models import TriageConfig
        from sova.roles.triage import TriageRole

        role = TriageRole()
        cfg = TriageConfig(labels={"ready": "team:approved"})
        assert role.resolve_label("ready", cfg) == "team:approved"

    @pytest.mark.parametrize(
        ("suitability", "label"),
        [
            # Round-4 finding: the conservatism guard only applied on the opted-out
            # branch, so a verdict that resolved to a real label (not opted out)
            # stripped every other exclusive label unconditionally, including one
            # strictly more conservative than itself.
            pytest.param("ready", "agent:ready", id="ready"),
            # `needs_spec` is not one of the three mutually exclusive keys, so it
            # has no entry in `_CONSERVATISM_RANK`; it must default to rank 0
            # (same as `ready`), not bypass the guard entirely.
            pytest.param("needs_spec", "agent:needs-spec", id="needs-spec"),
        ],
    )
    async def test_apply_suitability_label_never_strips_human_only(self, suitability: str, label: str) -> None:
        """A less conservative verdict must never erase a stale `agent:human-only` block."""
        from sova.config.models import TriageConfig
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="", state=TaskState.BACKLOG, labels=["agent:human-only"]
        )
        role = TriageRole()

        await role.apply_suitability_label(adapter, "42", suitability, TriageConfig())

        adapter.add_label.assert_awaited_once_with("42", label)
        adapter.remove_label.assert_not_awaited()

    async def test_apply_suitability_label_opted_out_outcome_strips_less_conservative_stale_label(self) -> None:
        """An opted-out outcome must still clear a less conservative stale label.

        `triage.labels = {"interactive": ""}` means "don't label interactive
        outcomes", not "an interactive verdict can never correct a stale
        agent:ready". Only a *more* conservative stale label (human_only) is
        protected from an opted-out outcome.
        """
        from sova.config.models import TriageConfig
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(
            id="42", title="Test", body="", state=TaskState.BACKLOG, labels=["agent:ready"]
        )
        cfg = TriageConfig(labels={"interactive": ""})
        role = TriageRole()

        await role.apply_suitability_label(adapter, "42", "interactive", cfg)

        adapter.add_label.assert_not_awaited()
        adapter.remove_label.assert_awaited_once_with("42", "agent:ready")


class TestTriageSkipPatterns:
    """Tests for title-prefix and label-based skip patterns in heuristic triage."""

    def _make_task(self, title: str = "Fix login bug", body: str = "Some description", labels: list[str] | None = None):
        from unittest.mock import MagicMock

        return MagicMock(id="42", title=title, body=body, labels=labels or [], state="backlog")

    def test_skip_label_case_insensitive(self) -> None:
        from sova.config.models import TriageConfig
        from sova.roles.triage import TriageRole

        role = TriageRole()
        cfg = TriageConfig(skip_labels=["qe"])
        task = self._make_task(labels=["QE"])
        assessment = role.heuristic_assess(task, cfg)
        assert assessment.suitability == "human_only"


# ---------------------------------------------------------------------------
# TriageRole: _heuristic_assess edge cases (label priority, helpers)
# ---------------------------------------------------------------------------


class TestTriageHeuristicEdgeCases:
    """Tests for _heuristic_assess edge cases: label priority and extracted helpers."""

    def _make_task(self, title: str = "Test", body: str = "", labels: list[str] | None = None):
        return Task(id="42", title=title, body=body, state=TaskState.BACKLOG, labels=labels or [])

    def test_human_only_label_with_empty_body(self) -> None:
        """agent:human-only label takes priority over empty-body needs_spec."""
        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = self._make_task(body="", labels=["agent:human-only"])
        result = role._heuristic_assess(task)
        assert result.suitability == "human_only"
        assert "human-only" in result.reasoning.lower()

    def test_assess_body_content_long_with_type_label(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        body = "A " * 200
        result = role._assess_body_content(body, {"type:feature"})
        assert result.suitability == "ready"

    def test_assess_body_content_fallback_needs_research(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        body = "A moderate description without clear markers or code. " * 3
        result = role._assess_body_content(body, set())
        assert result.suitability == "needs_research"


# ---------------------------------------------------------------------------
# TriageRole: assess_task_with_llm
# ---------------------------------------------------------------------------


class TestTriageAssessWithLLM:
    """Tests for assess_task_with_llm (covers the simplified resolve_model call)."""

    async def test_successful_llm_assessment_records_cost_with_reason(self, tmp_path: Path) -> None:
        """assess_task_with_llm passes model_selection_reason to record_cost."""
        import json
        from decimal import Decimal
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = MagicMock(
            id="42", title="Add caching", body="Implement Redis caching layer.", labels=["feature"], state="backlog"
        )
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG)

        llm_response = json.dumps(
            {
                "suitability": "ready",
                "confidence": 0.9,
                "reasoning": "Well-specified task.",
                "missing_context": [],
                "estimated_complexity": "moderate",
                "suggested_role": "developer",
            }
        )
        import sova.llm.client as _llm_client
        import sova.llm.cost as _llm_cost

        mock_invoke = AsyncMock(return_value=LLMResult(text=llm_response, model="haiku", cost_usd=Decimal("0.01")))
        mock_record_cost = AsyncMock()
        mock_resolve = MagicMock(return_value=("haiku", "role:triage->haiku"))

        with (
            patch.object(_llm_client, "invoke", mock_invoke),
            patch.object(_llm_client, "resolve_model", mock_resolve),
            patch.object(_llm_cost, "record_cost", mock_record_cost),
        ):
            assessment = await role.assess_task_with_llm(task, ctx)

        assert assessment.suitability == "ready"
        mock_record_cost.assert_awaited_once()
        call_kwargs = mock_record_cost.call_args
        assert call_kwargs.kwargs["phase"] == "triage"
        assert call_kwargs.kwargs["issue"] == "42"
        assert call_kwargs.kwargs["model_selection_reason"] == "role:triage->haiku"

    async def test_llm_failure_falls_back_to_heuristic(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = MagicMock(id="42", title="Fix bug", body="Description of the bug.", labels=[], state="backlog")
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG)

        mock_invoke = AsyncMock(side_effect=RuntimeError("LLM unavailable"))

        with patch("sova.llm.client.invoke", mock_invoke):
            assessment = await role.assess_task_with_llm(task, ctx)

        # Falls back to heuristic (body exists but short, no criteria)
        assert assessment.suitability in ("ready", "needs_spec")

    async def test_empty_body_skips_llm(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = MagicMock(id="42", title="No body", body="", labels=[], state="backlog")
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG)

        assessment = await role.assess_task_with_llm(task, ctx)

        assert assessment.suitability == "needs_spec"


# ---------------------------------------------------------------------------
# Quality scoring
# ---------------------------------------------------------------------------


class TestQualityScore:
    """Tests for the deterministic quality scoring function."""

    def test_whitespace_only_scores_zero(self) -> None:
        from sova.roles.triage import compute_quality_score

        score = compute_quality_score("   \n\n  ")
        assert score.total == 1  # only no_llm_leaks (vacuously true)


class TestQualityGateIntegration:
    """Tests for quality gate integration in TriageRole.execute."""

    async def test_quality_gate_blocks_ready_without_ac(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=False)
        config = ProjectConfig(triage=triage_cfg)
        # Body that heuristics would mark "ready" (has criteria markers + code refs)
        # but lacks proper ## Acceptance Criteria section with checkboxes
        body = "## Solution\nUpdate `sova/handler.py` to support the new endpoint.\n\nExpected behavior: returns 200.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(
            id="42",
            title="Test",
            body=body,
            state=TaskState.BACKLOG,
        )
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        role = TriageRole()
        result = await role.execute(ctx)
        assert result.success
        assert "needs_spec" in result.summary

    async def test_enrichment_write_survives_add_label_failure(self, tmp_path: Path) -> None:
        """A failed add_label must not discard a successful, deferred enrichment write.

        Round-4 finding: `defer_write` skips the quality gate's own
        `edit_body()` so `execute()`'s later append is the only write, but
        `apply_suitability_label()` ran before that append and deliberately
        propagates an `add_label` failure, so a transient `gh` error (rate
        limit) discarded the whole enrichment. The enrichment write must now
        happen before the label write.
        """
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        adapter.add_label.side_effect = RuntimeError("gh rate limited")
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        enriched = (
            "## Objective\nUpdate the handler.\n\n"
            "## Detailed Description\nUpdate `sova/handler.py` to work.\n\n"
            "## Acceptance Criteria\n- [ ] It works\n- [ ] Tests pass\n\n"
            "## Files / Modules to Change\n- `sova/handler.py`\n\n"
            "## Out of Scope / Constraints\n- No new deps\n\n"
            "## References\n- #42\n"
        )
        llm_response = json.dumps(
            {
                "enriched_body": enriched,
                "assessment": {
                    "suitability": "ready",
                    "confidence": 0.9,
                    "reasoning": "Well-structured issue",
                    "estimated_complexity": "moderate",
                },
            }
        )
        mock_result = LLMResult(text=llm_response, cost_usd=Decimal("0.01"), model="sonnet")
        mock_invoke = AsyncMock(return_value=mock_result)
        mock_record = AsyncMock()

        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            role = TriageRole()
            with pytest.raises(RuntimeError):
                await role.execute(ctx)

        edit_calls = adapter.edit_body.call_args_list
        assert len(edit_calls) == 1
        written_body = edit_calls[0][0][1] if edit_calls[0][0] else edit_calls[0][1].get("body", "")
        assert "## Objective" in written_body


# ---------------------------------------------------------------------------
# Combined assess-and-enrich (_assess_and_enrich)
# ---------------------------------------------------------------------------


class TestAssessAndEnrich:
    """Tests for the combined LLM call that assesses AND enriches in one shot."""

    async def test_combined_call_enriches_and_uses_original_assessment(self, tmp_path: Path) -> None:
        """Successful enrichment returns original heuristic assessment (quality gate is authority)."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        enriched = (
            "## Objective\nUpdate the handler.\n\n"
            "## Detailed Description\nUpdate `sova/handler.py` to work.\n\n"
            "## Acceptance Criteria\n- [ ] It works\n- [ ] Tests pass\n\n"
            "## Files / Modules to Change\n- `sova/handler.py`\n\n"
            "## Out of Scope / Constraints\n- No new deps\n\n"
            "## References\n- #42\n"
        )
        llm_response = json.dumps(
            {
                "enriched_body": enriched,
                "assessment": {
                    "suitability": "needs_spec",
                    "confidence": 0.8,
                    "reasoning": "LLM thinks it needs spec",
                    "estimated_complexity": "moderate",
                },
            }
        )
        mock_result = LLMResult(text=llm_response, cost_usd=Decimal("0.01"), model="sonnet")
        mock_invoke = AsyncMock(return_value=mock_result)
        mock_record = AsyncMock()

        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            role = TriageRole()
            result = await role.execute(ctx)

        assert result.success
        # Quality gate authority: enrichment succeeded, so original "ready" assessment is returned
        assert "ready" in result.summary or "triaged" in result.summary.lower()
        edit_calls = [c for c in adapter.edit_body.call_args_list]
        # mode="full" with write_body=True means execute()'s own append is the
        # only write: the quality gate must not write the enriched body a
        # second time ahead of it.
        assert len(edit_calls) == 1
        first_edit_body = edit_calls[0][0][1] if edit_calls[0][0] else edit_calls[0][1].get("body", "")
        assert "## Objective" in first_edit_body
        # The assessment-comment append must build on the enriched body, not
        # the stale pre-enrichment snapshot, or the enrichment is reverted in
        # the same run that produced it.
        last_edit_body = edit_calls[-1][0][1] if edit_calls[-1][0] else edit_calls[-1][1].get("body", "")
        assert "## Objective" in last_edit_body
        assert "## Acceptance Criteria" in last_edit_body
        # The appended section must score the body it is actually attached
        # to (post-enrichment, 8/8), not the stale pre-enrichment score (2/8).
        assert "**Quality score**: 8/8" in last_edit_body
        assert "**Quality score**: 2/8" not in last_edit_body
        assert "quality 8/8" in result.summary
        mock_record.assert_called_once()
        assert mock_record.call_args[1]["phase"] == "triage_assess_enrich"

    async def test_combined_call_honors_llm_interactive_verdict_even_on_enrichment_success(
        self, tmp_path: Path
    ) -> None:
        """An LLM "interactive"/"human_only" verdict wins even when enrichment succeeds.

        Fixing the body's structure does not make a ticket that needs a human
        or an interactive session autonomous, so the heuristic "ready" verdict
        must not silently override it.
        """
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        enriched = (
            "## Objective\nUpdate the handler.\n\n"
            "## Detailed Description\nUpdate `sova/handler.py` to work.\n\n"
            "## Acceptance Criteria\n- [ ] It works\n- [ ] Tests pass\n\n"
            "## Files / Modules to Change\n- `sova/handler.py`\n\n"
            "## Out of Scope / Constraints\n- Needs a staging environment the agent cannot reach\n\n"
            "## References\n- #42\n"
        )
        llm_response = json.dumps(
            {
                "enriched_body": enriched,
                "assessment": {
                    "suitability": "interactive",
                    "confidence": 0.85,
                    "reasoning": "Needs a staging environment the agent cannot reach.",
                    "estimated_complexity": "moderate",
                },
            }
        )
        mock_result = LLMResult(text=llm_response, cost_usd=Decimal("0.01"), model="sonnet")
        mock_invoke = AsyncMock(return_value=mock_result)
        mock_record = AsyncMock()

        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            role = TriageRole()
            result = await role.execute(ctx)

        assert result.success
        assert "interactive" in result.summary
        adapter.add_label.assert_awaited_once_with("42", "agent:interactive-recommended")
        # The enrichment side effect must land even though the suitability
        # verdict is interactive: the rewritten body is not thrown away.
        edit_calls = adapter.edit_body.call_args_list
        assert len(edit_calls) == 1
        first_edit_body = edit_calls[0][0][1] if edit_calls[0][0] else edit_calls[0][1].get("body", "")
        assert "## Objective" in first_edit_body
        last_edit_body = edit_calls[-1][0][1] if edit_calls[-1][0] else edit_calls[-1][1].get("body", "")
        assert "## Objective" in last_edit_body

    @pytest.mark.parametrize(
        "llm_response",
        [
            # The LLM assessment is used for the needs_spec downgrade.
            pytest.param(
                json.dumps(
                    {
                        "enriched_body": "short",
                        "assessment": {
                            "suitability": "needs_research",
                            "confidence": 0.75,
                            "reasoning": "LLM reasoning about the issue",
                            "missing_context": ["acceptance criteria", "file references"],
                            "estimated_complexity": "complex",
                        },
                    }
                ),
                id="enriched-body-too-short",
            ),
            # Falls back to heuristic needs_spec.
            pytest.param("not valid json {{{", id="malformed-json"),
            # Assessment fields but no enriched_body: the LLM assessment is used for the downgrade.
            pytest.param(
                json.dumps(
                    {
                        "enriched_body": "",
                        "assessment": {
                            "suitability": "needs_spec",
                            "confidence": 0.85,
                            "reasoning": "Issue lacks acceptance criteria and clear scope.",
                            "missing_context": ["acceptance criteria", "scope definition"],
                            "estimated_complexity": "moderate",
                        },
                    }
                ),
                id="no-enriched-body",
            ),
            # A missing 'suitability' key in the assessment defaults to needs_spec.
            pytest.param(json.dumps({"enriched_body": "text", "assessment": {}}), id="missing-suitability"),
        ],
    )
    async def test_combined_call_unusable_enrichment_ends_needs_spec(self, tmp_path: Path, llm_response: str) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        mock_result = LLMResult(text=llm_response, cost_usd=Decimal("0.01"), model="sonnet")
        mock_invoke = AsyncMock(return_value=mock_result)
        mock_record = AsyncMock()

        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            role = TriageRole()
            result = await role.execute(ctx)

        assert result.success
        assert "needs_spec" in result.summary

    async def test_enriched_assessment_dataclass_frozen(self) -> None:
        """EnrichedAssessment is frozen and immutable."""
        from sova.roles.triage import EnrichedAssessment

        ea = EnrichedAssessment(
            assessment=TaskAssessment(
                suitability="ready", confidence=0.9, reasoning="test", estimated_complexity="simple"
            ),
            enriched_body="## Objective\nTest\n",
        )
        assert ea.assessment.suitability == "ready"
        assert ea.enriched_body == "## Objective\nTest\n"

        with pytest.raises(AttributeError):
            ea.enriched_body = "changed"  # type: ignore[misc]

    async def test_assess_and_enrich_generic_exception_returns_none(self, tmp_path: Path) -> None:
        """Generic exception from LLM invoke falls back to heuristic."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=4, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        mock_invoke = AsyncMock(side_effect=RuntimeError("LLM timeout"))
        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
        ):
            role = TriageRole()
            result = await role.execute(ctx)

        assert result.success
        assert "needs_spec" in result.summary

    async def test_enrichment_insufficient_still_uses_llm_assessment(self, tmp_path: Path) -> None:
        """Enriched body exists but doesn't meet quality threshold: uses LLM assessment fields."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", min_quality_score=7, auto_enrich=True)
        config = ProjectConfig(triage=triage_cfg)
        body = "## Solution\nUpdate `sova/handler.py`.\nExpected behavior: works.\n"
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        enriched = (
            "## Objective\nUpdate handler.\n\n"
            "## Detailed Description\nUpdate `sova/handler.py`.\n\n"
            "## Acceptance Criteria\n- [ ] It works\n\n"
        )
        llm_response = json.dumps(
            {
                "enriched_body": enriched,
                "assessment": {
                    "suitability": "needs_research",
                    "confidence": 0.65,
                    "reasoning": "Partially specified",
                    "missing_context": ["scope boundaries"],
                    "estimated_complexity": "complex",
                },
            }
        )
        mock_result = LLMResult(text=llm_response, cost_usd=Decimal("0.01"), model="sonnet")
        mock_invoke = AsyncMock(return_value=mock_result)
        mock_record = AsyncMock()

        with (
            patch("sova.llm.client.invoke", mock_invoke),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "role:triage")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            role = TriageRole()
            result = await role.execute(ctx)

        assert result.success
        assert "needs_spec" in result.summary
        # LLM assessment values must be used for the downgrade, not heuristic defaults.
        # The assessment comment (written to issue body) includes confidence and reasoning.
        edit_calls = adapter.edit_body.call_args_list
        assert len(edit_calls) >= 1
        written_body = edit_calls[-1][0][1] if edit_calls[-1][0] else edit_calls[-1][1].get("body", "")
        assert "65%" in written_body, "LLM confidence (0.65) should appear as 65%"
        assert "Partially specified" in written_body, "LLM reasoning should be used"


# ---------------------------------------------------------------------------
# strip_code_fences helper (shared with triage)
# ---------------------------------------------------------------------------


class TestTriageFenceStripping:
    """Fenced LLM output must still parse through both of triage.py's own parse paths.

    triage.py delegates to the shared ``strip_code_fences()`` helper, which also
    strips surrounding whitespace; ``json.loads`` is indifferent to that, so what
    these tests pin is that the wiring accepts the same fenced shapes the old
    local stripper did.
    """

    @pytest.mark.parametrize("method", ["_parse_llm_assessment", "_parse_llm_assessment_strict"])
    def test_unparseable_fenced_text_is_rejected_not_raised(self, method: str) -> None:
        from sova.roles.triage import TriageRole

        assert getattr(TriageRole(), method)("```json\nnot json at all\n```") is None


# ---------------------------------------------------------------------------
# _parse_llm_assessment error paths
# ---------------------------------------------------------------------------


class TestParseLLMAssessmentErrors:
    """Tests for _parse_llm_assessment error branches."""

    def test_missing_suitability_uses_default_with_lowered_confidence(self) -> None:
        """Lenient fallback fills defaults and caps confidence at 0.5."""
        from sova.roles.triage import TriageRole

        role = TriageRole()
        result = role._parse_llm_assessment('{"confidence": 0.9}')
        assert result is not None
        assert result.suitability == "needs_spec"
        assert result.confidence == 0.5

    def test_strict_assessment_from_dict_rejects_missing_core_fields(self) -> None:
        """Strict mode (used by validated path) raises on missing core fields."""
        from sova.roles.triage import TriageRole

        with pytest.raises(KeyError, match="suitability"):
            TriageRole._assessment_from_dict({"confidence": 0.9})


# ---------------------------------------------------------------------------
# _estimate_complexity branches
# ---------------------------------------------------------------------------


class TestEstimateComplexity:
    """Tests for _estimate_complexity branches."""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param("A" * 1001 + "\n## Section One\nContent here.", "complex", id="long-body-with-headings"),
            pytest.param("A" * 200 + " This requires a database migration step.", "complex", id="migration-keyword"),
            pytest.param("A" * 200 + " regular work item.", "moderate", id="moderate-body"),
        ],
    )
    def test_longer_body(self, body: str, expected: str) -> None:
        from sova.roles.triage import TriageRole

        assert TriageRole._estimate_complexity(body) == expected


# ---------------------------------------------------------------------------
# execute() edge cases
# ---------------------------------------------------------------------------


class TestTriageExecuteEdgeCases:
    """Tests for execute() branches not covered by other test classes."""

    async def test_below_confidence_threshold_logs(self, tmp_path: Path) -> None:
        """Low confidence triggers the below_confidence log path."""
        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="dry_run", min_confidence=1.0, min_quality_score=0)
        config = ProjectConfig(triage=triage_cfg)
        body = "Simple issue with no structured sections."
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        role = TriageRole()
        result = await role.execute(ctx)

        assert result.success
        assert "dry run" in result.summary

    async def test_comment_mode_posts_comment(self, tmp_path: Path) -> None:
        """mode='comment' calls post_comment instead of edit_body."""
        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="comment", min_quality_score=0, write_body=False, write_transition=False)
        config = ProjectConfig(triage=triage_cfg)
        body = (
            "## Objective\nDo the thing.\n\n"
            "## Detailed Description\nDetails here.\n\n"
            "## Acceptance Criteria\n- [ ] Done\n\n"
            "## Files / Modules to Change\n- `sova/foo.py`\n\n"
            "## Out of Scope / Constraints\n- Nothing\n\n"
            "## References\n- #1\n"
        )
        adapter = _mock_adapter(TaskState.BACKLOG)
        adapter.get_task.return_value = Task(id="42", title="Test", body=body, state=TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        role = TriageRole()
        result = await role.execute(ctx)

        assert result.success
        adapter.post_comment.assert_called_once()
        adapter.edit_body.assert_not_called()


# ---------------------------------------------------------------------------
# _build_assessment_comment sub_tasks branch
# ---------------------------------------------------------------------------


class TestBuildAssessmentComment:
    """Tests for _build_assessment_comment rendering branches."""

    def test_sub_tasks_rendered(self) -> None:
        from sova.roles.triage import TriageRole

        role = TriageRole()
        task = Task(id="42", title="Test", body="body", state=TaskState.BACKLOG)
        assessment = TaskAssessment(
            suitability="ready",
            confidence=0.9,
            reasoning="Good issue",
            estimated_complexity="moderate",
            sub_tasks=["Step 1: parse input", "Step 2: validate"],
        )
        comment = role._build_assessment_comment(task, assessment)
        assert "### Suggested sub-tasks:" in comment
        assert "- Step 1: parse input" in comment
        assert "- Step 2: validate" in comment


# ---------------------------------------------------------------------------
# assess_tasks_batch and _sequential_fallback
# ---------------------------------------------------------------------------


class TestAssessTasksBatch:
    """Tests for the batch assessment path and sequential fallback."""

    async def test_all_heuristic_no_llm_batch(self, tmp_path: Path) -> None:
        """Tasks with empty bodies skip LLM, returning heuristic assessments."""
        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full")
        config = ProjectConfig(triage=triage_cfg)
        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        tasks = [
            Task(id="1", title="Empty body", body="", state=TaskState.BACKLOG),
            Task(id="2", title="None body", body=None, state=TaskState.BACKLOG),
        ]
        role = TriageRole()
        results = await role.assess_tasks_batch(tasks, ctx)

        assert len(results) == 2
        for task, assessment in results:
            assert assessment.suitability is not None

    async def test_batch_unknown_custom_id_skipped(self, tmp_path: Path) -> None:
        """Batch result with unknown custom_id is logged and skipped."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import BatchRequest, BatchResult, LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full")
        config = ProjectConfig(triage=triage_cfg)
        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        tasks = [
            Task(id="10", title="Issue", body="Some body text.", state=TaskState.BACKLOG),
        ]
        role = TriageRole()

        br_req = BatchRequest(custom_id="unknown_id", prompt="test", model="sonnet")
        llm_result = LLMResult(
            text=json.dumps({"suitability": "ready", "confidence": 0.9}),
            cost_usd=Decimal("0.005"),
            model="sonnet",
        )
        batch_result = BatchResult(request=br_req, result=llm_result, error=None)

        mock_batch = AsyncMock(return_value=[batch_result])

        with (
            patch("sova.llm.client.invoke_batch", mock_batch),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "batch")),
        ):
            results = await role.assess_tasks_batch(tasks, ctx)

        assert len(results) == 1
        assert results[0][1].suitability is not None

    async def test_batch_cost_record_failure_non_fatal(self, tmp_path: Path) -> None:
        """record_cost failure during batch processing is non-fatal."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.llm.models import BatchRequest, BatchResult, LLMResult
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full")
        config = ProjectConfig(triage=triage_cfg)
        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)

        tasks = [
            Task(id="10", title="Issue", body="Some body text.", state=TaskState.BACKLOG),
        ]
        role = TriageRole()

        br_req = BatchRequest(custom_id="10", prompt="test", model="sonnet")
        llm_result = LLMResult(
            text=json.dumps({"suitability": "ready", "confidence": 0.9, "estimated_complexity": "simple"}),
            cost_usd=Decimal("0.005"),
            model="sonnet",
        )
        batch_result = BatchResult(request=br_req, result=llm_result, error=None)

        mock_batch = AsyncMock(return_value=[batch_result])
        mock_record = AsyncMock(side_effect=RuntimeError("DB error"))

        with (
            patch("sova.llm.client.invoke_batch", mock_batch),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "batch")),
            patch("sova.llm.cost.record_cost", mock_record),
        ):
            results = await role.assess_tasks_batch(tasks, ctx)

        assert len(results) == 1
        assert results[0][1].suitability == "ready"

    @pytest.mark.parametrize(
        ("triage_kwargs", "task", "expected"),
        [
            pytest.param(
                {},
                Task(
                    id="10",
                    title="Test",
                    body="Real body text.",
                    state=TaskState.BACKLOG,
                    labels=["agent:human-only"],
                ),
                "human_only",
                id="human-only-label",
            ),
            # Round-4 finding: the empty-body branch called the config-blind `_heuristic_assess()` directly, bypassing
            # the config-aware `heuristic_assess()` and its sticky interactive-label check, so the issue was
            # reclassified `needs_spec` and `apply_suitability_label()` then stripped its label.
            pytest.param(
                {},
                Task(
                    id="10",
                    title="Needs a human",
                    body="",
                    state=TaskState.BACKLOG,
                    labels=["agent:interactive-recommended"],
                ),
                "interactive",
                id="bodyless-interactive-label",
            ),
            # Covers the other round-4 repro: `interactive_title_prefixes` is a
            # config pattern match, which the config-blind empty-body branch could
            # not see.
            pytest.param(
                {"interactive_title_prefixes": ["[Spike]"]},
                Task(id="11", title="[Spike] Explore caching", body="", state=TaskState.BACKLOG),
                "interactive",
                id="bodyless-spike-title",
            ),
        ],
    )
    async def test_batch_heuristic_verdict_skips_llm(
        self, tmp_path: Path, triage_kwargs: dict[str, object], task: Task, expected: str
    ) -> None:
        """Tasks the heuristic marks human_only or interactive keep that verdict and skip the LLM batch."""
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig, TriageConfig
        from sova.roles.triage import TriageRole

        triage_cfg = TriageConfig(mode="full", **triage_kwargs)
        config = ProjectConfig(triage=triage_cfg)
        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(tmp_path, role="triage", state=TaskState.BACKLOG, adapter=adapter, config=config)
        role = TriageRole()

        mock_batch = AsyncMock(return_value=[])
        with (
            patch("sova.llm.client.invoke_batch", mock_batch),
            patch("sova.llm.client.resolve_model", return_value=("sonnet", "batch")),
        ):
            results = await role.assess_tasks_batch([task], ctx)

        assert len(results) == 1
        assert results[0][1].suitability == expected
        mock_batch.assert_not_called()


# ---------------------------------------------------------------------------
# _collect_missing_sections helper
# ---------------------------------------------------------------------------


class TestCollectMissingSections:
    """Tests for the _collect_missing_sections helper."""

    def test_partial_missing(self) -> None:
        from sova.roles.triage import QualityScore, _collect_missing_sections

        score = QualityScore(
            has_objective=True,
            has_description=False,
            has_acceptance_criteria=True,
            has_files_to_change=True,
            has_scope_boundaries=False,
            has_references=True,
            no_llm_leaks=True,
        )
        result = _collect_missing_sections(score)
        assert len(result) == 2
        assert "## Detailed Description" in result
        assert "## Out of Scope / Constraints" in result


# ---------------------------------------------------------------------------
# ReviewerRole: LLM-based review
# ---------------------------------------------------------------------------


class TestReviewerLLMReview:
    """Tests for the full LLM-based ReviewerRole implementation."""

    @pytest.fixture(autouse=True)
    def _no_real_gh_lookups(self):
        """Fail the PR branch and head-sha lookups without starting a real `gh` process.

        A test that needs them to succeed patches them itself (the inner patch wins).
        """
        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh unavailable in tests"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_head_sha",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh unavailable in tests"),
            ),
        ):
            yield

    async def test_clear_current_step_db_failure_non_fatal(self, tmp_path: Path) -> None:
        """DB errors in _clear_current_step should not block the review."""
        from decimal import Decimal
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            state=TaskState.IN_REVIEW,
            adapter=adapter,
            pr_number=10,
            task_run_id=999,  # non-existent, but we'll mock get_session to fail
        )

        llm_result = LLMResult(
            text='{"findings": [], "summary": "Clean"}',
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )

        with (
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.roles.reviewer.get_pr_head_sha", new_callable=AsyncMock, return_value="abc123"),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result),
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
            patch("sova.roles.reviewer.get_session", side_effect=OSError("DB connection refused")),
        ):
            role = ReviewerRole()
            result = await role.execute(ctx)

        # Should still succeed despite DB error
        assert result.success

    async def test_sentinel_cleared_on_precondition_failure(self, tmp_path: Path) -> None:
        """Sentinel is cleared even when preconditions fail (try/finally)."""
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.roles.reviewer import ReviewerRole

        async with await get_session() as session:
            async with session.begin():
                task_run = TaskRun(
                    issue_number="42",
                    role="reviewer",
                    status="running",
                    current_step="agent",
                )
                session.add(task_run)
                await session.flush()
                run_id = task_run.id

        # Task is in BACKLOG, not IN_REVIEW: precondition will fail
        adapter = _mock_adapter(TaskState.BACKLOG)
        ctx = _make_ctx(
            tmp_path,
            role="reviewer",
            state=TaskState.BACKLOG,
            adapter=adapter,
            task_run_id=run_id,
        )

        role = ReviewerRole()
        with patch("sova.roles.reviewer.find_pr_for_issue", new_callable=AsyncMock, return_value=None):
            result = await role.execute(ctx)

        assert not result.success

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.current_step is None


class TestReviewerExceptionPaths:
    """Cover except-Exception branches in ReviewerRole methods."""

    @pytest.fixture(autouse=True)
    def _no_real_gh_lookups(self):
        """Fail the PR branch and head-sha lookups without starting a real `gh` process.

        A test that needs them to succeed patches them itself (the inner patch wins).
        """
        with (
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh unavailable in tests"),
            ),
            patch(
                "sova.roles.reviewer.get_pr_head_sha",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh unavailable in tests"),
            ),
        ):
            yield

    async def test_append_review_rationale_exception_non_fatal(self, tmp_path: Path) -> None:
        """_append_review_rationale handles spec write failure gracefully (lines 699-700)."""
        from unittest.mock import patch

        from sova.roles.reviewer import ReviewerRole, ReviewFinding, ReviewResult

        role = ReviewerRole()
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, pr_number=10)
        finding = ReviewFinding(file="a.py", severity=8, category="bug", description="Bad")
        review = ReviewResult(findings=[finding], summary="Issues found", total_cost=0)

        with (
            patch("sova.core.steps._spec_helpers.append_spec_section", side_effect=OSError("write failed")),
            capture_logs() as logs,
        ):
            role._append_review_rationale(ctx, review)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["reviewer.review_rationale_failed"]

    async def test_write_verdict_label_calls_adapter(self, tmp_path: Path) -> None:
        """_write_verdict_label adds sova:{verdict} label and removes stale ones."""
        from sova.roles.reviewer import ReviewerRole, ReviewFinding, ReviewResult

        role = ReviewerRole()
        adapter = _mock_adapter(TaskState.IN_REVIEW)
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=10)
        finding = ReviewFinding(file="a.py", severity=5, category="bug", description="X")
        review = ReviewResult(findings=[finding], summary="Issues", total_cost=0)

        await role._write_verdict_label(ctx, review)

        # Should remove sova:approved and sova:block, add sova:revise
        remove_calls = [c.args for c in adapter.remove_label.call_args_list]
        assert (ctx.issue_number, "sova:approved") in remove_calls
        assert (ctx.issue_number, "sova:block") in remove_calls
        adapter.add_label.assert_called_once_with(ctx.issue_number, "sova:revise")

    async def test_write_verdict_label_exception_non_fatal(self, tmp_path: Path) -> None:
        """_write_verdict_label handles adapter failure gracefully."""
        from sova.roles.reviewer import ReviewerRole, ReviewResult

        role = ReviewerRole()
        adapter = _mock_adapter(TaskState.IN_REVIEW)
        adapter.add_label = AsyncMock(side_effect=RuntimeError("API down"))
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=10)
        review = ReviewResult(findings=[], summary="OK", total_cost=0)

        with capture_logs() as logs:
            await role._write_verdict_label(ctx, review)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["reviewer.verdict_label_failed"]
        # Added before the stale verdicts are removed: a rejected add (a Jira 400 now raises) keeps the
        # previous verdict label instead of leaving the issue with none.
        adapter.remove_label.assert_not_awaited()

    async def test_write_handoff_db_exception_non_fatal(self, tmp_path: Path) -> None:
        """_write_handoff handles DB write failure gracefully (lines 733-734)."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.roles.reviewer import ReviewerRole, ReviewResult

        role = ReviewerRole()
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, pr_number=10)
        ctx.task_run_id = 42
        review = ReviewResult(findings=[], summary="OK", total_cost=0)

        with (
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock, side_effect=SQLAlchemyError("DB down")),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock) as mock_file_handoff,
            capture_logs() as logs,
        ):
            await role._write_handoff(ctx, review)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["reviewer.handoff_db_failed"]
        mock_file_handoff.assert_called_once()

    async def test_write_handoff_file_exception_non_fatal(self, tmp_path: Path) -> None:
        """_write_handoff handles file write failure gracefully (lines 783-784)."""
        from unittest.mock import patch

        from sova.roles.reviewer import ReviewerRole, ReviewResult

        role = ReviewerRole()
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, pr_number=10)
        review = ReviewResult(findings=[], summary="OK", total_cost=0)

        with (
            patch("sova.roles.reviewer.write_handoff_file", side_effect=OSError("disk full")),
            capture_logs() as logs,
        ):
            await role._write_handoff(ctx, review)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["reviewer.handoff_file_failed"]

    async def test_post_failure_handoff_file_survives_with_verdict(self, tmp_path: Path) -> None:
        """The real handoff file (not a mock) still carries the revise verdict and head after a failed post."""
        import json
        from decimal import Decimal
        from unittest.mock import AsyncMock, patch

        from sova.ipc.handoff import read_handoff_file
        from sova.llm.models import LLMResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        adapter.post_pr_review = AsyncMock(side_effect=RuntimeError("review API down"))
        adapter.post_pr_comment = AsyncMock(side_effect=RuntimeError("comment API down"))
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=55)
        ctx.task_run_id = 10
        findings = [{"file": "a.py", "line": 2, "severity": 6, "category": "bug", "description": "Broken"}]
        llm_result = LLMResult(
            text=json.dumps({"findings": findings, "summary": "Found a bug"}), model="sonnet", cost_usd=Decimal("0")
        )

        with (
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.roles.reviewer.get_pr_head_sha", new_callable=AsyncMock, return_value="abc1234"),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result),
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
        ):
            result = await ReviewerRole().execute(ctx)

        assert not result.success
        handoff = read_handoff_file(tmp_path, issue=ctx.issue_number)
        assert handoff is not None
        assert handoff.details["verdict"] == "revise"
        assert handoff.details["review_head_sha"] == "abc1234"
        assert [a.id for a in handoff.next_actions] == ["rerun_review"]

    @pytest.mark.parametrize(
        ("marker_at", "expect_calls"),
        [
            pytest.param("2999-01-01T00:00:00Z", 1, id="marker-landed-so-no-second-post"),
            pytest.param("2000-01-01T00:00:00Z", 2, id="older-review-of-same-head-is-not-this-post"),
        ],
    )
    async def test_retry_skipped_when_first_post_landed_server_side(
        self, tmp_path: Path, marker_at: str, expect_calls: int
    ) -> None:
        """A post that failed client-side after GitHub stored it is not posted a second time."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.review.comments import ReviewResult
        from sova.roles.reviewer import ReviewerRole

        adapter = _mock_adapter(TaskState.IN_REVIEW)
        adapter.post_pr_review = AsyncMock(side_effect=[RuntimeError("timeout"), None])
        adapter.post_pr_comment = AsyncMock(side_effect=RuntimeError("comment API down"))
        ctx = _make_ctx(tmp_path, role="reviewer", state=TaskState.IN_REVIEW, adapter=adapter, pr_number=55)
        history = [
            {
                "state": "COMMENTED",
                "body": "<!-- sova-review: approve sha=abc1234 -->",
                "submitted_at": marker_at,
                "author": "sova-bot",
            }
        ]
        review_data = MagicMock(review_history=history, review_history_truncated=False)

        with (
            patch("sova.git.pr.get_pr_review_data", new_callable=AsyncMock, return_value={55: review_data}),
            patch("sova.utils.gh.get_active_gh_user", new_callable=AsyncMock, return_value="sova-bot"),
        ):
            ctx.config.github_user = "sova-bot"
            posted = await ReviewerRole()._post_review(ctx, ReviewResult(findings=[], summary="ok"), "", sha="abc1234")

        assert posted
        assert adapter.post_pr_review.call_count == expect_calls


# ---------------------------------------------------------------------------
# Dispatcher: async lookup
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Planner role
# ---------------------------------------------------------------------------


class TestPlannerRole:
    def test_metadata(self) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        assert role.name == "planner"
        assert role.allowed_input_states == frozenset()
        assert role.output_state is None

    def test_validate_preconditions_always_true(self) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        task = Task(id="1", title="Test", state=TaskState.BACKLOG)
        assert role.validate_preconditions(task)
        task2 = Task(id="2", title="Test", state=TaskState.DONE)
        assert role.validate_preconditions(task2)

    async def test_assess_task(self) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        task = Task(id="1", title="Test", state=TaskState.BACKLOG)
        assessment = await role.assess_task(task)
        assert assessment.suitability == "ready"
        assert assessment.suggested_role == "planner"

    @pytest.mark.parametrize("llm_text", ["[]", "not valid json at all", ""], ids=["empty-list", "prose", "empty-text"])
    async def test_execute_response_without_tasks_succeeds(self, tmp_path: Path, llm_text: str) -> None:
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.planner import PlannerRole

        adapter = _mock_adapter()
        adapter.list_tasks.return_value = []
        ctx = _make_ctx(tmp_path, role="planner", adapter=adapter, issue_number="")

        mock_result = LLMResult(text=llm_text, model="test", cost_usd=Decimal("0.005"))
        with patch("sova.llm.client.invoke", new=AsyncMock(return_value=mock_result)):
            role = PlannerRole()
            result = await role.execute(ctx)

        assert result.success
        assert "No tasks proposed" in result.summary
        assert result.findings == []

    async def test_execute_llm_failure(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.roles.planner import PlannerRole

        adapter = _mock_adapter()
        adapter.list_tasks.return_value = []
        ctx = _make_ctx(tmp_path, role="planner", adapter=adapter, issue_number="")

        with patch("sova.llm.client.invoke", new=AsyncMock(side_effect=RuntimeError("LLM down"))):
            role = PlannerRole()
            result = await role.execute(ctx)

        assert not result.success
        assert "LLM" in result.error

    def test_dispatcher_builtin_names_includes_planner(self) -> None:
        from sova.roles.dispatcher import BUILTIN_ROLE_NAMES

        assert "planner" in BUILTIN_ROLE_NAMES

    async def test_dispatch_issueless_with_planner(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.llm.models import LLMResult
        from sova.roles.dispatcher import dispatch

        adapter = _mock_adapter()
        adapter.list_tasks.return_value = []
        ctx = _make_ctx(tmp_path, role="planner", adapter=adapter, issue_number="")

        mock_result = LLMResult(text="[]", model="test", cost_usd=Decimal("0.005"))
        with patch("sova.llm.client.invoke", new=AsyncMock(return_value=mock_result)):
            role, result = await dispatch(ctx, role_name="planner")

        assert role.name == "planner"
        assert result.success

    def test_planned_task_model(self) -> None:
        from sova.roles.planner import PlannedTask

        task = PlannedTask(
            title="feat(cli): new command",
            description="Add a new CLI command",
            priority="medium",
            complexity="simple",
            component="cli",
            rationale="Needed for workflow",
        )
        assert task.title == "feat(cli): new command"
        assert task.dependencies == []

        dumped = task.model_dump()
        assert dumped["priority"] == "medium"
        assert dumped["complexity"] == "simple"

    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("```json\n{}\n```", id="fenced"),
            pytest.param("```json\n{}", id="fence-not-closed"),
            pytest.param("Here are the tasks I propose:\n\n{}", id="prose-before"),
            pytest.param("My analysis below:\n\n```json\n{}\n```\n\nLet me know!", id="prose-around-fence"),
        ],
    )
    def test_parse_response_extracts_wrapped_json(self, template: str) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        json_body = (
            '[{"title":"t","description":"d","priority":"low","complexity":"trivial","component":"c","rationale":"r"}]'
        )
        result = role._parse_response(template.format(json_body))
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "t"

    @pytest.mark.parametrize("text", ['{"key": "value"}', '{"unknown_key": "value"}'], ids=["non-list", "unknown-key"])
    def test_parse_response_returns_none_for_non_list(self, text: str) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        result = role._parse_response(text)
        assert result is None

    @pytest.mark.parametrize(
        "text",
        [
            # An invalid item is skipped, which leaves an empty list.
            pytest.param('[{"title": "t"}]', id="missing-required-fields"),
            pytest.param(json.dumps([{"title": "test", "priority": "invalid"}]), id="invalid-schema"),
            pytest.param("", id="empty-string"),
            pytest.param("   \n\n  ", id="whitespace"),
        ],
    )
    def test_parse_response_without_valid_items_returns_empty_list(self, text: str) -> None:
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        result = role._parse_response(text)
        assert result is not None
        assert result == []

    @pytest.mark.parametrize("key", ["tasks", "proposed_tasks"])
    def test_parse_response_unwraps_object_wrapper(self, key: str) -> None:
        import json

        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        task = {
            "title": "t",
            "description": "d",
            "priority": "low",
            "complexity": "trivial",
            "component": "c",
            "rationale": "r",
        }
        text = json.dumps({key: [task]})
        result = role._parse_response(text)
        assert result is not None
        assert len(result) == 1
        assert result[0].title == "t"

    async def test_gather_open_issues_exception_returns_empty(self, tmp_path: Path) -> None:
        from sova.roles.planner import PlannerRole

        adapter = _mock_adapter()
        adapter.list_tasks.side_effect = RuntimeError("API down")
        ctx = _make_ctx(tmp_path, role="planner", adapter=adapter, issue_number="")

        role = PlannerRole()
        result = await role._gather_open_issues(ctx)
        assert result == []

    def test_read_vision_reports_unreadable_on_non_utf8(self, tmp_path: Path) -> None:
        from sova.roles.planner import _VISION_UNREADABLE, PlannerRole

        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "VISION.md").write_bytes(b"# Vision caf\xe9")
        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        ctx.project_dir = tmp_path

        result = PlannerRole()._read_vision(ctx)
        assert result == _VISION_UNREADABLE
        assert "no VISION.md" not in result

    def test_read_vision_returns_empty_when_missing(self, tmp_path: Path) -> None:
        from sova.roles.planner import PlannerRole

        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        ctx.project_dir = tmp_path

        role = PlannerRole()
        result = role._read_vision(ctx)
        assert result == ""

    async def test_write_handoff_file_exception_non_fatal(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        from sova.roles.planner import PlannedTask, PlannerRole

        role = PlannerRole()
        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        tasks = [
            PlannedTask(
                title="t",
                description="d",
                priority="low",
                complexity="trivial",
                component="c",
                rationale="r",
            ),
        ]
        with (
            patch("sova.roles.planner.write_handoff_file", new_callable=MagicMock, side_effect=OSError("disk full")),
            capture_logs() as logs,
        ):
            await role._write_handoff(ctx, tasks)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["planner.file_handoff_failed"]

    async def test_write_handoff_db_exception_non_fatal(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.roles.planner import PlannedTask, PlannerRole

        role = PlannerRole()
        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        ctx.task_run_id = 99
        tasks = [
            PlannedTask(
                title="t",
                description="d",
                priority="low",
                complexity="trivial",
                component="c",
                rationale="r",
            ),
        ]
        with (
            patch("sova.roles.planner.write_handoff_file", new_callable=MagicMock) as mock_write_file,
            patch("sova.roles.planner.write_handoff", new=AsyncMock(side_effect=RuntimeError("DB down"))),
            capture_logs() as logs,
        ):
            await role._write_handoff(ctx, tasks)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["planner.db_handoff_failed"]
        mock_write_file.assert_called_once()

    async def test_execute_happy_path_writes_handoff_with_issue(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        from sova.ipc.handoff import DashboardHandoff
        from sova.llm.models import LLMResult
        from sova.roles.planner import PlannerRole

        llm_response = json.dumps(
            [
                {
                    "title": "feat(cli): add health check command",
                    "description": "Add a health check subcommand.",
                    "priority": "medium",
                    "complexity": "simple",
                    "component": "cli",
                    "rationale": "Useful for monitoring.",
                    "dependencies": [],
                },
            ]
        )

        adapter = _mock_adapter()
        adapter.list_tasks.return_value = []
        ctx = _make_ctx(tmp_path, role="planner", adapter=adapter, issue_number="")

        mock_result = LLMResult(text=llm_response, model="test", cost_usd=Decimal("0.01"))
        mock_write_file = MagicMock()
        with (
            patch("sova.llm.client.invoke", new=AsyncMock(return_value=mock_result)),
            patch("sova.roles.planner.write_handoff_file", mock_write_file),
        ):
            role = PlannerRole()
            result = await role.execute(ctx)

        assert result.success
        mock_write_file.assert_called_once()
        handoff_arg = mock_write_file.call_args[0][1]
        assert isinstance(handoff_arg, DashboardHandoff)
        assert handoff_arg.issue == "planner"
        assert "planned_tasks" in handoff_arg.details

    async def test_write_handoff_includes_create_issues_action(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        from sova.ipc.handoff import DashboardHandoff
        from sova.roles.planner import PlannedTask, PlannerRole

        role = PlannerRole()
        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        tasks = [
            PlannedTask(
                title="feat(cli): new cmd",
                description="Desc",
                priority="medium",
                complexity="simple",
                component="cli",
                rationale="Needed",
            ),
        ]
        mock_write_file = MagicMock()
        with patch("sova.roles.planner.write_handoff_file", mock_write_file):
            await role._write_handoff(ctx, tasks)

        mock_write_file.assert_called_once()
        handoff_arg = mock_write_file.call_args[0][1]
        assert isinstance(handoff_arg, DashboardHandoff)
        assert handoff_arg.status == "awaiting_action"
        assert len(handoff_arg.next_actions) == 1
        assert handoff_arg.next_actions[0].id == "create-issues"
        assert handoff_arg.next_actions[0].style == "approve"

    async def test_write_handoff_no_action_when_no_tasks(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        from sova.ipc.handoff import DashboardHandoff
        from sova.roles.planner import PlannerRole

        role = PlannerRole()
        ctx = _make_ctx(tmp_path, role="planner", issue_number="")
        mock_write_file = MagicMock()
        with patch("sova.roles.planner.write_handoff_file", mock_write_file):
            await role._write_handoff(ctx, [])

        mock_write_file.assert_called_once()
        handoff_arg = mock_write_file.call_args[0][1]
        assert isinstance(handoff_arg, DashboardHandoff)
        assert handoff_arg.status == "completed"
        assert handoff_arg.next_actions == []
