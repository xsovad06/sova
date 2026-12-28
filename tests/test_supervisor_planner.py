"""Tests for sova.supervisor.planner: SupervisorPlanner LLM planning step."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import ProjectConfig, SupervisorConfig
from sova.llm.errors import ContentFilteredError, LLMInvocationError, LLMTimeoutError, note_content_filtered_models
from sova.llm.models import LLMResult
from sova.supervisor.coderabbit_quota import QuotaStatus
from sova.supervisor.decisions import get_planner_health
from sova.supervisor.planner import (
    _DEFAULT_MODEL,
    _SYSTEM_PROMPT,
    _VALID_ACTIONS,
    DeferredAction,
    PlannedAction,
    PlanResult,
    SupervisorPlanner,
)
from sova.work.feed import emit_safe, get_feed_service
from sova.work.pr_state import list_open_prs_with_state


@pytest.fixture(autouse=True)
def feed_events() -> Iterator[MagicMock]:
    """The feed events the planner emits, held back so no test leaves a background write behind."""
    with patch("sova.supervisor.planner.emit_safe", autospec=True) as mock_emit:
        yield mock_emit


@pytest.fixture
def config() -> ProjectConfig:
    return ProjectConfig(
        supervisor=SupervisorConfig(enabled=True, llm_planning=True),
        github_repo="test/repo",
    )


def _mock_session_factory() -> MagicMock:
    """A session_factory whose ``async with factory() as session`` round-trip works.

    Several prompt-assembly methods (``_get_resource_snapshot``,
    ``_get_recent_failures``, ``_get_issue_health``) open a real
    session/transaction, so a bare ``MagicMock()`` here leaves an unawaited
    coroutine behind on every test that exercises those paths. ``_record_outcome()``
    itself is in-memory only (``supervisor_decisions.record_planner_outcome``) and
    does not touch the session factory. Matches the pattern already used in
    ``TestGetResourceSnapshot``.
    """
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.begin = MagicMock(return_value=mock_session)
    return MagicMock(return_value=mock_session)


@pytest.fixture
def planner(config: ProjectConfig, tmp_path: Path) -> SupervisorPlanner:
    return SupervisorPlanner(
        config=config,
        project_dir=tmp_path,
        session_factory=_mock_session_factory(),
    )


@pytest.fixture
def mock_adapter() -> AsyncMock:
    adapter = AsyncMock()
    adapter.list_tasks = AsyncMock(return_value=[])
    return adapter


@pytest.fixture
def valid_llm_response() -> dict:
    return {
        "reasoning": "3 PRs are approved. Merging costs no CI or CodeRabbit budget.",
        "actions": [
            {"action": "spawn_integrate", "issue": 42, "priority": 1, "reason": "Approved, CI green"},
            {"action": "spawn_developer", "issue": 17, "priority": 2, "reason": "Highest-priority researched issue"},
        ],
        "deferred": [
            {"action": "spawn_developer", "issue": 23, "reason": "CodeRabbit budget: only 1 review left"},
        ],
    }


# ---------------------------------------------------------------------------
# Dataclass tests
# ---------------------------------------------------------------------------


class TestDataclasses:
    def test_planned_action_frozen(self) -> None:
        a = PlannedAction(action="spawn_developer", issue=42, priority=1, reason="test")
        assert a.action == "spawn_developer"
        assert a.issue == 42
        with pytest.raises(AttributeError):
            a.action = "other"  # type: ignore[misc]

    def test_deferred_action_frozen(self) -> None:
        d = DeferredAction(action="spawn_developer", issue=23, reason="budget")
        assert d.issue == 23
        with pytest.raises(AttributeError):
            d.issue = 99  # type: ignore[misc]

    def test_plan_result_defaults(self) -> None:
        p = PlanResult(reasoning="test")
        assert p.actions == ()
        assert p.deferred == ()

    def test_plan_result_frozen(self) -> None:
        p = PlanResult(reasoning="test")
        with pytest.raises(AttributeError):
            p.reasoning = "other"  # type: ignore[misc]

    def test_plan_result_with_actions(self) -> None:
        actions = (PlannedAction(action="spawn_developer", issue=1, priority=1, reason="r"),)
        deferred = (DeferredAction(action="spawn_researcher", issue=2, reason="d"),)
        p = PlanResult(reasoning="plan", actions=actions, deferred=deferred)
        assert len(p.actions) == 1
        assert len(p.deferred) == 1


class TestValidActions:
    def test_valid_actions_set(self) -> None:
        expected = {
            "spawn_researcher",
            "spawn_developer",
            "spawn_integrate",
            "spawn_address_review",
            "spawn_address_pr",
            "spawn_reviewer",
            "spawn_rebase",
            "reset_stale_state",
            "repair_to_in_review",
        }
        assert _VALID_ACTIONS == expected


# ---------------------------------------------------------------------------
# SupervisorPlanner.plan() tests
# ---------------------------------------------------------------------------


class TestPlanLLMCall:
    async def test_successful_plan(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, valid_llm_response: dict
    ) -> None:
        with (
            patch.object(planner, "_assemble_context", new_callable=AsyncMock, return_value="context"),
            patch.object(planner, "_load_persona", return_value="persona"),
            patch.object(planner, "_call_llm", new_callable=AsyncMock, return_value=valid_llm_response),
        ):
            result = await planner.plan(mock_adapter)

        assert result is not None
        assert result.reasoning == "3 PRs are approved. Merging costs no CI or CodeRabbit budget."
        assert len(result.actions) == 2
        assert result.actions[0].action == "spawn_integrate"
        assert result.actions[0].issue == 42
        assert result.actions[0].priority == 1
        assert len(result.deferred) == 1
        assert result.deferred[0].issue == 23

    async def test_llm_timeout_returns_none(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        with (
            patch.object(planner, "_assemble_context", new_callable=AsyncMock, return_value="context"),
            patch.object(planner, "_load_persona", return_value="persona"),
            patch.object(planner, "_call_llm", new_callable=AsyncMock, return_value=None),
        ):
            result = await planner.plan(mock_adapter)
        assert result is None

    async def test_exception_returns_none(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        with patch.object(planner, "_assemble_context", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
            result = await planner.plan(mock_adapter)
        assert result is None

    async def test_persona_with_curly_braces(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, valid_llm_response: dict
    ) -> None:
        persona_with_braces = "Use {this} pattern and {{that}} pattern"
        with (
            patch.object(planner, "_assemble_context", new_callable=AsyncMock, return_value="context"),
            patch.object(planner, "_load_persona", return_value=persona_with_braces),
            patch.object(planner, "_call_llm", new_callable=AsyncMock, return_value=valid_llm_response) as mock_call,
        ):
            result = await planner.plan(mock_adapter)
        assert result is not None
        system_prompt = mock_call.call_args[0][0]
        assert "{{this}}" in system_prompt
        assert "{{{{that}}}}" in system_prompt


class TestCallLLM:
    async def test_successful_call(self, planner: SupervisorPlanner) -> None:
        mock_result = LLMResult(text='{"reasoning": "test", "actions": [], "deferred": []}', model=_DEFAULT_MODEL)
        with patch("sova.supervisor.planner.invoke", new_callable=AsyncMock, return_value=mock_result):
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)

        assert result == {"reasoning": "test", "actions": [], "deferred": []}

    async def test_provider_error_returns_none(self, planner: SupervisorPlanner) -> None:
        with patch(
            "sova.supervisor.planner.invoke", new_callable=AsyncMock, side_effect=RuntimeError("provider error")
        ):
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)
        assert result is None

    async def test_json_parse_error_returns_none(self, planner: SupervisorPlanner) -> None:
        mock_result = LLMResult(text="not valid json", model=_DEFAULT_MODEL)
        with patch("sova.supervisor.planner.invoke", new_callable=AsyncMock, return_value=mock_result):
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)
        assert result is None

    async def test_uses_config_timeout(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, planner_timeout_seconds=90),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=tmp_path, session_factory=_mock_session_factory())
        mock_result = LLMResult(text='{"reasoning": "x", "actions": []}', model=_DEFAULT_MODEL)
        with patch("sova.supervisor.planner.invoke", new_callable=AsyncMock, return_value=mock_result) as mock_invoke:
            await p._call_llm("system", "user", _DEFAULT_MODEL)
        assert mock_invoke.call_args[1]["timeout"] == 90

    async def test_default_timeout_is_180(self, planner: SupervisorPlanner) -> None:
        mock_result = LLMResult(text='{"reasoning": "x", "actions": []}', model=_DEFAULT_MODEL)
        with patch("sova.supervisor.planner.invoke", new_callable=AsyncMock, return_value=mock_result) as mock_invoke:
            await planner._call_llm("system", "user", _DEFAULT_MODEL)
        assert mock_invoke.call_args[1]["timeout"] == 180


class TestCallLLMRetry:
    async def test_planner_call_llm_retries_on_timeout(self, planner: SupervisorPlanner) -> None:
        mock_result = LLMResult(text='{"reasoning": "ok", "actions": []}', model=_DEFAULT_MODEL)
        with (
            patch(
                "sova.supervisor.planner.invoke",
                new_callable=AsyncMock,
                side_effect=[LLMTimeoutError("timed out"), LLMTimeoutError("timed out"), mock_result],
            ) as mock_invoke,
            patch("sova.utils.retry.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        ):
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)

        assert result == {"reasoning": "ok", "actions": []}
        assert mock_invoke.call_count == 3
        assert mock_sleep.call_count == 2
        # Exponential from planner_retry_backoff_seconds (1.0), with equal jitter (sova.utils.retry.backoff_delay)
        assert 0.5 <= mock_sleep.call_args_list[0].args[0] <= 1.0
        assert 1.0 <= mock_sleep.call_args_list[1].args[0] <= 2.0

    async def test_planner_call_llm_no_retry_on_parse_failure(self, planner: SupervisorPlanner) -> None:
        with patch(
            "sova.supervisor.planner.invoke",
            new_callable=AsyncMock,
            side_effect=LLMInvocationError("bad response"),
        ) as mock_invoke:
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)

        assert result is None
        assert mock_invoke.call_count == 1

    async def test_exhausts_all_attempts_then_returns_none(self, planner: SupervisorPlanner) -> None:
        with (
            patch(
                "sova.supervisor.planner.invoke",
                new_callable=AsyncMock,
                side_effect=LLMTimeoutError("timed out"),
            ) as mock_invoke,
            patch("sova.utils.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            result = await planner._call_llm("system", "user", _DEFAULT_MODEL)

        assert result is None
        assert mock_invoke.call_count == planner._config.supervisor.planner_max_attempts


class TestSystemPrompt:
    def test_does_not_ask_for_the_models_own_reasoning(self) -> None:
        """Claude refuses a prompt that asks it to write out its thinking, which leaves every cycle without a plan."""
        asks_for_thinking = re.compile(
            r"chain[\s-]of[\s-]thought|\b(?:your|internal|step[\s-]by[\s-]step)\s+(?:\w+\s+)?(?:reasoning|thinking|thoughts?)\b",
            re.IGNORECASE,
        )
        assert asks_for_thinking.search("Your chain-of-thought explanation of the plan")
        assert asks_for_thinking.search("Explain your internal reasoning")
        assert asks_for_thinking.search(_SYSTEM_PROMPT) is None

    def test_still_asks_for_the_field_the_parser_requires(self) -> None:
        assert '"reasoning":' in _SYSTEM_PROMPT


_REFUSAL = ContentFilteredError("Claude CLI failed (exit 1): API Error: Sonnet 5.6's safeguards flagged this message")
_REFUSED_THEN_TIMED_OUT = LLMTimeoutError("too slow")
note_content_filtered_models(_REFUSED_THEN_TIMED_OUT, [_DEFAULT_MODEL])
_GOOD_PLAN = LLMResult(text='{"reasoning": "ok", "actions": []}', model=_DEFAULT_MODEL)


class TestPlanOutcome:
    """Every cycle counts once in planner health, and the first of consecutive failures reaches the feed."""

    @staticmethod
    async def _plan(
        planner: SupervisorPlanner, adapter: AsyncMock, outcome: LLMResult | Exception
    ) -> PlanResult | None:
        """Run one cycle whose LLM call returns or raises *outcome*."""
        with (
            patch.object(planner, "_assemble_context", new_callable=AsyncMock, return_value="context"),
            patch.object(planner, "_load_persona", return_value="persona"),
            patch("sova.supervisor.planner.invoke", new_callable=AsyncMock, side_effect=[outcome] * 3),
            patch("sova.utils.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            return await planner.plan(adapter)

    @pytest.mark.parametrize(
        ("outcome", "expected_detail"),
        [
            pytest.param(_REFUSAL, "the model refused the prompt", id="refusal"),
            pytest.param(LLMInvocationError("exit 1"), "the LLM call failed: exit 1", id="provider-error"),
            pytest.param(LLMTimeoutError("too slow"), "timed out after 3 attempts", id="timeout"),
            pytest.param(_REFUSED_THEN_TIMED_OUT, "refused the prompt and a fallback timed out", id="refusal-timeout"),
            pytest.param(LLMResult(text="no plan today", model=_DEFAULT_MODEL), "no JSON", id="no-json"),
            pytest.param(LLMResult(text='{"actions": [}', model=_DEFAULT_MODEL), "not valid JSON", id="invalid-json"),
            pytest.param(LLMResult(text="```json\nnull\n```", model=_DEFAULT_MODEL), "not a JSON object", id="null"),
            pytest.param(LLMResult(text="[]", model=_DEFAULT_MODEL), "not a JSON object", id="json-list"),
            pytest.param(LLMResult(text='{"actions": []}', model=_DEFAULT_MODEL), "'reasoning'", id="no-reasoning"),
            pytest.param(
                LLMResult(text='{"reasoning": ["x"]}', model=_DEFAULT_MODEL), "'reasoning'", id="list-reasoning"
            ),
            pytest.param(
                LLMResult(text='{"reasoning": "  "}', model=_DEFAULT_MODEL), "'reasoning'", id="blank-reasoning"
            ),
            pytest.param(
                LLMResult(text='{"reasoning": "ok", "actions": ["merge"]}', model=_DEFAULT_MODEL),
                "planning failed",
                id="malformed-action",
            ),
        ],
    )
    async def test_every_cycle_without_a_plan_is_one_failure(
        self,
        planner: SupervisorPlanner,
        mock_adapter: AsyncMock,
        feed_events: MagicMock,
        outcome: LLMResult | Exception,
        expected_detail: str,
    ) -> None:
        assert await self._plan(planner, mock_adapter, outcome) is None

        health = get_planner_health(planner._project_dir)
        assert (health["success_count"], health["failure_count"]) == (0, 1)
        feed_events.assert_called_once()
        assert expected_detail in feed_events.call_args.kwargs["detail"]

    async def test_a_context_error_is_a_failure(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        with patch.object(planner, "_assemble_context", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
            assert await planner.plan(mock_adapter) is None
        assert get_planner_health(planner._project_dir)["failure_count"] == 1

    async def test_a_plan_is_one_success(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        assert await self._plan(planner, mock_adapter, _GOOD_PLAN) is not None

        health = get_planner_health(planner._project_dir)
        assert (health["success_count"], health["failure_count"]) == (1, 0)
        feed_events.assert_not_called()

    async def test_consecutive_failures_reach_the_feed_once(
        self, config: ProjectConfig, tmp_path: Path, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        """The daemon builds a new planner each cycle, so the run of failures must outlive the instance."""
        for outcome in (_REFUSAL, _REFUSAL, LLMTimeoutError("too slow"), _GOOD_PLAN, _REFUSAL):
            cycle_planner = SupervisorPlanner(config, tmp_path, _mock_session_factory())
            await self._plan(cycle_planner, mock_adapter, outcome)

        assert get_planner_health(tmp_path)["failure_count"] == 4
        assert feed_events.call_count == 2

    async def test_the_feed_event_names_its_project_and_cause(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, feed_events: MagicMock, tmp_path: Path
    ) -> None:
        """Without ``project_dir`` a server with several projects stores nothing for a background event."""
        await self._plan(planner, mock_adapter, LLMTimeoutError("too slow"))

        kwargs = feed_events.call_args.kwargs
        assert kwargs["project_dir"] == tmp_path
        assert kwargs["category"] == "planner"
        assert kwargs["metadata"] == {
            "attempts": 3,
            "final_error": "the LLM call timed out after 3 attempts: too slow",
        }

    async def test_only_a_timeout_reports_its_attempts(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        await self._plan(planner, mock_adapter, _REFUSAL)

        assert "attempts" not in feed_events.call_args.kwargs["metadata"]

    @pytest.mark.usefixtures("_dispose_project_engines")
    async def test_the_feed_stores_the_event_for_the_failing_project_only(
        self, config: ProjectConfig, tmp_path: Path, mock_adapter: AsyncMock
    ) -> None:
        failing, healthy = tmp_path / "failing", tmp_path / "healthy"
        for project_dir in (failing, healthy):
            (project_dir / ".claude").mkdir(parents=True)

        with patch("sova.supervisor.planner.emit_safe", emit_safe):
            for project_dir, outcome in ((healthy, _GOOD_PLAN), (failing, _REFUSAL)):
                await self._plan(SupervisorPlanner(config, project_dir, _mock_session_factory()), mock_adapter, outcome)
            await get_feed_service().drain_persist()

        stored, _ = await get_feed_service().history_page(project_dir=failing)
        assert [event["category"] for event in stored] == ["planner"]
        assert (await get_feed_service().history_page(project_dir=healthy))[0] == []

    async def test_a_report_the_feed_did_not_store_is_made_again(
        self, config: ProjectConfig, tmp_path: Path, mock_adapter: AsyncMock
    ) -> None:
        """One stored warning per run of failures: a failed write leaves the run unreported."""
        store = AsyncMock(side_effect=[OSError("disk full"), None])
        with (
            patch("sova.supervisor.planner.emit_safe", emit_safe),
            patch.object(get_feed_service(), "_store", store),
        ):
            for _ in range(3):
                await self._plan(SupervisorPlanner(config, tmp_path, _mock_session_factory()), mock_adapter, _REFUSAL)
                await get_feed_service().drain_persist()

        assert store.await_count == 2

    async def test_a_late_failed_write_leaves_a_newer_run_reported(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        """Feed writes are not ordered against polls, so an old run's write can fail after a new run started."""
        for outcome in (_REFUSAL, _GOOD_PLAN, _REFUSAL):
            await self._plan(planner, mock_adapter, outcome)

        feed_events.call_args_list[0].kwargs["on_unstored"]()
        await self._plan(planner, mock_adapter, _REFUSAL)

        assert feed_events.call_count == 2

    async def test_a_recording_error_still_reaches_the_feed(
        self, planner: SupervisorPlanner, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        with patch("sova.supervisor.planner.record_planner_outcome", side_effect=OSError("no cwd")):
            assert await self._plan(planner, mock_adapter, _REFUSAL) is None

        feed_events.assert_called_once()

    async def test_projects_sharing_a_slug_are_counted_and_reported_apart(
        self, tmp_path: Path, mock_adapter: AsyncMock, feed_events: MagicMock
    ) -> None:
        """Without ``github_repo`` two directories of one name share a slug, but not health counts or a feed."""
        config = ProjectConfig(supervisor=SupervisorConfig(enabled=True, llm_planning=True), github_repo="")
        first, second = (tmp_path / team / "service" for team in ("team-a", "team-b"))
        cycles = [(first, _REFUSAL), (second, _REFUSAL), (first, _GOOD_PLAN), (second, _REFUSAL), (first, _REFUSAL)]
        for project_dir, outcome in cycles:
            cycle_planner = SupervisorPlanner(config, project_dir, _mock_session_factory())
            await self._plan(cycle_planner, mock_adapter, outcome)

        assert [c.kwargs["project_dir"] for c in feed_events.call_args_list] == [first, second, first]
        counts = [(h["success_count"], h["failure_count"]) for h in map(get_planner_health, (first, second))]
        assert counts == [(1, 2), (0, 2)]


class TestParseResponse:
    def test_valid_response(self, planner: SupervisorPlanner, valid_llm_response: dict) -> None:
        result = planner._parse_response(valid_llm_response)
        assert result is not None
        assert result.reasoning == valid_llm_response["reasoning"]
        assert len(result.actions) == 2
        assert len(result.deferred) == 1

    def test_missing_reasoning_returns_none(self, planner: SupervisorPlanner) -> None:
        result = planner._parse_response({"actions": [], "deferred": []})
        assert result is None

    def test_empty_reasoning_returns_none(self, planner: SupervisorPlanner) -> None:
        result = planner._parse_response({"reasoning": "", "actions": []})
        assert result is None

    def test_invalid_action_name_dropped(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [
                {"action": "invalid_action", "issue": 1, "priority": 1, "reason": "bad"},
                {"action": "spawn_developer", "issue": 2, "priority": 2, "reason": "good"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert len(result.actions) == 1
        assert result.actions[0].issue == 2

    def test_invalid_issue_number_dropped(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [
                {"action": "spawn_developer", "issue": -1, "priority": 1, "reason": "bad"},
                {"action": "spawn_developer", "issue": "not_a_number", "priority": 1, "reason": "bad"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert len(result.actions) == 0

    def test_missing_priority_defaults_to_index(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [
                {"action": "spawn_developer", "issue": 1, "reason": "no priority"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.actions[0].priority == 1

    def test_missing_deferred_defaults_to_empty(self, planner: SupervisorPlanner) -> None:
        raw = {"reasoning": "test", "actions": []}
        result = planner._parse_response(raw)
        assert result is not None
        assert result.deferred == ()

    def test_empty_actions_is_valid(self, planner: SupervisorPlanner) -> None:
        raw = {"reasoning": "do nothing this cycle", "actions": [], "deferred": []}
        result = planner._parse_response(raw)
        assert result is not None
        assert len(result.actions) == 0

    def test_reset_stale_state_is_a_valid_action(self, planner: SupervisorPlanner) -> None:
        """reset_stale_state must survive parsing, not be silently dropped as invalid.

        It is offered to the planner as a candidate (RESET_STALE_STATE is not in
        NON_ACTIONABLE_ACTIONS), so if the model approves it and the parser drops
        it, apply_plan() converts the decision to WAIT even though it was approved.
        """
        raw = {
            "reasoning": "test",
            "actions": [
                {"action": "reset_stale_state", "issue": 7, "priority": 1, "reason": "no agent running"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert len(result.actions) == 1
        assert result.actions[0].action == "reset_stale_state"


class TestContextAssembly:
    async def test_assembles_all_sections(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        with (
            patch.object(
                planner, "_get_resource_snapshot", new_callable=AsyncMock, return_value="## Resource Snapshot"
            ),
            patch.object(planner, "_get_open_prs", new_callable=AsyncMock, return_value="## Open PRs"),
            patch.object(planner, "_get_issue_counts", new_callable=AsyncMock, return_value="## Issue Counts"),
            patch.object(planner, "_get_priority_queue", return_value="## Priority Queue"),
            patch.object(planner, "_get_recent_failures", new_callable=AsyncMock, return_value="## Recent Failures"),
            patch.object(planner, "_get_issue_health", new_callable=AsyncMock, return_value="## Issue Health"),
        ):
            result = await planner._assemble_context(mock_adapter)

        assert "## Resource Snapshot" in result
        assert "## Open PRs" in result
        assert "## Issue Counts" in result
        assert "## Priority Queue" in result
        assert "## Recent Failures" in result
        assert "## Issue Health" in result

    def test_priority_queue_with_items(self, planner: SupervisorPlanner) -> None:
        planner._config = ProjectConfig(
            supervisor=SupervisorConfig(task_queue=[42, 17, 23]),
            github_repo="test/repo",
        )
        result = planner._get_priority_queue()
        assert "#42" in result
        assert "#17" in result
        assert "#23" in result

    def test_priority_queue_empty(self, planner: SupervisorPlanner) -> None:
        result = planner._get_priority_queue()
        assert "No explicit task queue configured" in result


class TestSanitizeError:
    def test_none_returns_unknown(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        assert _sanitize_error(None) == "unknown"

    def test_empty_returns_unknown(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        assert _sanitize_error("") == "unknown"

    def test_normal_message_passes_through(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        result = _sanitize_error("budget exceeded after 3 attempts")
        assert result == "budget exceeded after 3 attempts"

    def test_sensitive_content_redacted(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        result = _sanitize_error("Failed: api_key=sk-abc123 in request")
        assert "sk-abc123" not in result
        assert "[REDACTED]" in result

    def test_authorization_header_redacted(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        result = _sanitize_error("Error: Authorization: Bearer eyJabc123 in response")
        assert "eyJabc123" not in result
        assert "[REDACTED]" in result

    def test_standalone_bearer_redacted(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        result = _sanitize_error("Got 401: Bearer eyJabc123 was invalid")
        assert "eyJabc123" not in result
        assert "[REDACTED]" in result

    def test_truncated_at_max_length(self) -> None:
        from sova.supervisor.planner import _sanitize_error

        long_msg = "x" * 200
        result = _sanitize_error(long_msg)
        assert len(result) <= 124  # 120 + "..."
        assert result.endswith("...")


# ---------------------------------------------------------------------------
# Context-gathering method tests (coverage for _get_resource_snapshot,
# _get_open_prs, _get_issue_counts, _get_recent_failures, _load_persona)
# ---------------------------------------------------------------------------


class TestLoadPersona:
    def test_delegates_to_persona_module(self, planner: SupervisorPlanner) -> None:
        with patch("sova.supervisor.planner.load_persona", create=True) as mock_load:
            mock_load.return_value = "Be strategic."
            # Patch the import path inside the method
            with patch("sova.supervisor.persona.load_persona", mock_load):
                result = planner._load_persona()
        assert result == "Be strategic."


class TestGetAvailableActions:
    """The planner must be told exactly which actions are on offer.

    Approvals are matched verbatim against the engine's (action, issue) pairs,
    so a planner that cannot see the candidate list approves work that is not
    available and every offered action gets filtered away.
    """

    def test_lists_each_candidate(self, planner: SupervisorPlanner) -> None:
        result = planner._get_available_actions([("spawn_developer", 777), ("spawn_researcher", 913)])
        assert "## Available Actions This Cycle" in result
        assert "- spawn_developer on #777" in result
        assert "- spawn_researcher on #913" in result

    def test_empty_candidate_list_says_nothing_is_actionable(self, planner: SupervisorPlanner) -> None:
        result = planner._get_available_actions([])
        assert "None: no issue is currently actionable." in result

    def test_omitted_candidates_render_no_section(self, planner: SupervisorPlanner) -> None:
        """Callers that do not supply candidates keep the previous prompt shape."""
        assert planner._get_available_actions(None) == ""

    async def test_context_includes_the_candidate_section(self, planner: SupervisorPlanner) -> None:
        adapter = AsyncMock()
        with (
            patch.object(planner, "_get_resource_snapshot", new_callable=AsyncMock, return_value=""),
            patch.object(planner, "_get_open_prs", new_callable=AsyncMock, return_value=""),
            patch.object(planner, "_get_issue_counts", new_callable=AsyncMock, return_value=""),
            patch.object(planner, "_get_priority_queue", return_value=""),
            patch.object(planner, "_get_recent_failures", new_callable=AsyncMock, return_value=""),
            patch.object(planner, "_get_issue_health", new_callable=AsyncMock, return_value=""),
        ):
            ctx = await planner._assemble_context(adapter, [("spawn_developer", 777)])
        assert "spawn_developer on #777" in ctx


class TestGetResourceSnapshot:
    @pytest.fixture(autouse=True)
    def _no_gh_billing_call(self) -> Iterator[None]:
        """Keep the CI budget lookup off the real `gh api` billing endpoints."""
        tracker = MagicMock()
        tracker.get_budget = AsyncMock(return_value=MagicMock(used=100, total=2000, pct_used=5.0, remaining=1900))
        with patch("sova.supervisor.ci_budget.get_ci_budget_tracker", return_value=tracker):
            yield

    async def test_happy_path(self, planner: SupervisorPlanner) -> None:
        mock_status = MagicMock(is_limited=False, hits_in_window=5, cooldown_remaining_seconds=0.0)
        mock_tracker = MagicMock()
        mock_tracker.get_status.return_value = mock_status

        quota = QuotaStatus(
            enabled=True,
            reviews_in_window=2,
            reviews_per_hour=4,
            slot_free=True,
            next_available_minutes=None,
            window_minutes=60,
        )

        mock_budget = MagicMock(used=100, total=2000, pct_used=5.0, remaining=1900)
        mock_ci_tracker = MagicMock()
        mock_ci_tracker.get_budget = AsyncMock(return_value=mock_budget)

        mock_session = AsyncMock()
        planner._session_factory = MagicMock(return_value=mock_session)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("sova.supervisor.github_quota.get_github_quota_tracker", return_value=mock_tracker),
            patch("sova.supervisor.coderabbit_quota.get_quota_status", new_callable=AsyncMock, return_value=quota),
            patch("sova.supervisor.ci_budget.get_ci_budget_tracker", return_value=mock_ci_tracker),
        ):
            result = await planner._get_resource_snapshot()

        assert "## Resource Snapshot" in result
        assert "GitHub API" in result
        assert "CodeRabbit" in result
        assert "CI Budget" in result
        assert "Agent Slots" in result

    async def test_a_used_up_review_limit_does_not_read_as_blocking_a_pr(self, planner: SupervisorPlanner) -> None:
        quota = QuotaStatus(
            enabled=True,
            reviews_in_window=4,
            reviews_per_hour=4,
            slot_free=False,
            next_available_minutes=12.0,
            window_minutes=60,
        )
        session = AsyncMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        planner._session_factory = MagicMock(return_value=session)
        with patch("sova.supervisor.coderabbit_quota.get_quota_status", AsyncMock(return_value=quota)):
            result = await planner._get_resource_snapshot()

        line = next(line for line in result.splitlines() if "CodeRabbit" in line)
        assert "slot_free=False (only a review waits for a slot" in line
        assert "next_available_in=12m" in line
        assert "PR" not in line

    async def test_reports_slot_occupancy_not_just_the_ceiling(self, planner: SupervisorPlanner) -> None:
        """The snapshot must say how many slots are in use.

        Given only "max=N" the model infers occupancy from the in_progress
        issue-label count, which goes stale when an agent dies without rolling
        its issue back. It then defers every candidate on "capacity" while the
        fleet is completely idle.
        """
        with patch(
            "sova.supervisor.gates.slots.get_alive_count",
            new_callable=AsyncMock,
            return_value=0,
        ):
            result = await planner._get_resource_snapshot()

        assert f"Agent Slots: 0/{planner._config.max_parallel_agents} in use" in result
        assert f"{planner._config.max_parallel_agents} free" in result

    async def test_slot_occupancy_degrades_without_hiding_the_max(self, planner: SupervisorPlanner) -> None:
        with patch(
            "sova.supervisor.gates.slots.get_alive_count",
            new_callable=AsyncMock,
            side_effect=RuntimeError("db down"),
        ):
            result = await planner._get_resource_snapshot()

        assert f"max={planner._config.max_parallel_agents}" in result
        assert "in-use unavailable" in result

    async def test_all_sources_fail(self, planner: SupervisorPlanner) -> None:
        with (
            patch(
                "sova.supervisor.github_quota.get_github_quota_tracker",
                side_effect=RuntimeError("no tracker"),
            ),
            patch(
                "sova.supervisor.coderabbit_quota.get_quota_status",
                new_callable=AsyncMock,
                side_effect=RuntimeError("no quota"),
            ),
            patch(
                "sova.supervisor.ci_budget.get_ci_budget_tracker",
                side_effect=RuntimeError("no ci"),
            ),
        ):
            result = await planner._get_resource_snapshot()

        assert "data unavailable" in result
        assert "Agent Slots" in result


class TestGetOpenPRs:
    async def test_successful_pr_list(self, planner: SupervisorPlanner) -> None:
        pr_data = [
            {"number": 42, "title": "feat: add feature", "computed_state": "approved_ci_green", "author": "user1"},
        ]
        with patch(
            "sova.supervisor.planner.list_open_prs_with_state",
            new_callable=AsyncMock,
            spec=list_open_prs_with_state,
            return_value=pr_data,
        ):
            result = await planner._get_open_prs()

        assert "## Open PRs" in result
        assert "#42" in result
        assert "approved_ci_green" in result

    async def test_no_open_prs(self, planner: SupervisorPlanner) -> None:
        with patch(
            "sova.supervisor.planner.list_open_prs_with_state",
            new_callable=AsyncMock,
            spec=list_open_prs_with_state,
            return_value=[],
        ):
            result = await planner._get_open_prs()

        assert "No open PRs" in result

    async def test_exception_returns_unavailable(self, planner: SupervisorPlanner) -> None:
        with patch(
            "sova.supervisor.planner.list_open_prs_with_state",
            new_callable=AsyncMock,
            spec=list_open_prs_with_state,
            side_effect=OSError("fail"),
        ):
            result = await planner._get_open_prs()

        assert "PR data unavailable" in result


class TestGetIssueCounts:
    async def test_counts_by_state(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        from sova.adapters.base import Task, TaskState

        mock_adapter.list_tasks.return_value = [
            Task(id="1", title="A", body="", state=TaskState.BACKLOG, labels=[]),
            Task(id="2", title="B", body="", state=TaskState.BACKLOG, labels=[]),
            Task(id="3", title="C", body="", state=TaskState.IN_PROGRESS, labels=[]),
        ]
        result = await planner._get_issue_counts(mock_adapter)

        assert "## Issue Counts by State" in result
        assert "backlog: 2" in result
        assert "in_progress: 1" in result

    async def test_no_issues(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        mock_adapter.list_tasks.return_value = []
        result = await planner._get_issue_counts(mock_adapter)
        assert "No issues found" in result

    async def test_adapter_error(self, planner: SupervisorPlanner, mock_adapter: AsyncMock) -> None:
        mock_adapter.list_tasks.side_effect = RuntimeError("API error")
        result = await planner._get_issue_counts(mock_adapter)
        assert "Data unavailable" in result


class TestGetRecentFailures:
    @pytest.fixture
    async def db_planner(self, reset_db_rows: None, tmp_path: Path) -> SupervisorPlanner:
        """Planner with a real in-memory SQLite session factory."""
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)
        return p

    async def test_with_failures(self, db_planner: SupervisorPlanner) -> None:
        from datetime import datetime, timezone

        from sova.db.models import TaskRun

        async with db_planner._session_factory() as session:
            async with session.begin():
                session.add(
                    TaskRun(
                        issue_number="42",
                        role="developer",
                        status="failed",
                        error_message="budget exceeded",
                        started_at=datetime.now(timezone.utc),
                    )
                )

        result = await db_planner._get_recent_failures()

        assert "## Recent Failures (24h)" in result
        assert "#42" in result
        assert "developer" in result
        assert "budget exceeded" in result

    async def test_no_failures(self, db_planner: SupervisorPlanner) -> None:
        result = await db_planner._get_recent_failures()
        assert "No failures in the last 24 hours" in result

    async def test_db_error(self, planner: SupervisorPlanner) -> None:
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=RuntimeError("db error"))
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        planner._session_factory = MagicMock(return_value=mock_session)

        result = await planner._get_recent_failures()
        assert "Data unavailable" in result


class TestGetIssueHealth:
    @pytest.fixture
    async def db_planner(self, reset_db_rows: None, tmp_path: Path) -> SupervisorPlanner:
        """Planner with a real in-memory SQLite session factory."""
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, task_queue=[42, 17]),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)
        return p

    async def test_with_developer_runs(self, db_planner: SupervisorPlanner) -> None:
        from datetime import datetime, timedelta, timezone
        from decimal import Decimal

        from sova.db.models import CostRecord, TaskRun

        now = datetime.now(timezone.utc)
        async with db_planner._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        TaskRun(
                            issue_number="42",
                            role="developer",
                            status="failed",
                            error_message="test failed",
                            started_at=now - timedelta(hours=4),
                        ),
                        TaskRun(
                            issue_number="42",
                            role="developer",
                            status="failed",
                            error_message="lint error",
                            started_at=now - timedelta(hours=3),
                        ),
                        TaskRun(
                            issue_number="42",
                            role="developer",
                            status="done",
                            started_at=now - timedelta(hours=2),
                        ),
                        TaskRun(
                            issue_number="17",
                            role="developer",
                            status="failed",
                            error_message="timeout",
                            started_at=now - timedelta(hours=1),
                        ),
                        CostRecord(
                            issue="42",
                            phase="develop",
                            model="sonnet",
                            cost_usd=Decimal("1.25"),
                            recorded_at=now - timedelta(hours=3),
                        ),
                        CostRecord(
                            issue="42",
                            phase="develop",
                            model="sonnet",
                            cost_usd=Decimal("0.75"),
                            recorded_at=now - timedelta(hours=2),
                        ),
                        CostRecord(
                            issue="42",
                            phase="develop",
                            model="sonnet",
                            cost_usd=Decimal("5.00"),
                            recorded_at=now - timedelta(days=45),
                        ),
                    ]
                )

        result = await db_planner._get_issue_health()

        assert "## Issue Health (last 30 days)" in result
        assert "#42" in result
        assert "#17" in result
        assert "2 failed" in result
        assert "1 succeeded" in result
        assert "timeout" in result
        assert "$2.00" in result
        assert "$5.00" not in result
        assert "lint error" in result

    async def test_no_developer_runs(self, db_planner: SupervisorPlanner) -> None:
        result = await db_planner._get_issue_health()
        assert "## Issue Health" in result
        assert "No developer runs for queued issues" in result

    async def test_empty_task_queue(self, reset_db_rows: None, tmp_path: Path) -> None:
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, task_queue=[]),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)

        result = await p._get_issue_health()
        assert "No task queue configured" in result

    async def test_db_error(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, task_queue=[42]),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=tmp_path, session_factory=MagicMock())

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=RuntimeError("db error"))
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        p._session_factory = MagicMock(return_value=mock_session)

        result = await p._get_issue_health()
        assert "Data unavailable" in result


class TestPromptSizeCaps:
    @pytest.fixture
    async def db_planner(self, reset_db_rows: None, tmp_path: Path) -> SupervisorPlanner:
        """Planner with a real in-memory SQLite session factory and a 100-item queue."""
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(
                enabled=True,
                llm_planning=True,
                task_queue=list(range(1, 101)),
                planner_issue_health_max_rows=5,
            ),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)
        return p

    async def test_planner_prompt_assembly_respects_caps(self, db_planner: SupervisorPlanner) -> None:
        from datetime import datetime, timezone

        from sova.db.models import TaskRun

        async with db_planner._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        TaskRun(
                            issue_number="3",
                            role="developer",
                            status="failed",
                            error_message="in cap",
                            started_at=datetime.now(timezone.utc),
                        ),
                        TaskRun(
                            issue_number="80",
                            role="developer",
                            status="failed",
                            error_message="beyond cap",
                            started_at=datetime.now(timezone.utc),
                        ),
                    ]
                )

        result = await db_planner._get_issue_health()

        assert "#3" in result
        assert "#80" not in result
        assert "_Showing 5 of 100 queued issues._" in result

    async def test_recent_failures_respects_cap(self, reset_db_rows: None, tmp_path: Path) -> None:
        from datetime import datetime, timezone

        from sova.db.models import TaskRun
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, planner_max_failures_in_context=2),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)

        async with sf() as session:
            async with session.begin():
                session.add_all(
                    [
                        TaskRun(
                            issue_number=str(n),
                            role="developer",
                            status="failed",
                            error_message=f"err{n}",
                            started_at=datetime.now(timezone.utc),
                        )
                        for n in range(1, 4)
                    ]
                )

        result = await p._get_recent_failures()
        assert result.count("- Issue #") == 2
        assert "_Showing 2 of 3 failures._" in result

    async def test_recent_failures_no_truncation_note_when_exactly_at_cap(
        self, reset_db_rows: None, tmp_path: Path
    ) -> None:
        """A query capped with .limit(cap) always returns <= cap rows, so ``len(runs) == cap``

        alone cannot distinguish "truncated" from "exactly cap rows exist". Regression test
        for a false-positive truncation note when the true total equals the cap.
        """
        from datetime import datetime, timezone

        from sova.db.models import TaskRun
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        cfg = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True, planner_max_failures_in_context=3),
            github_repo="test/repo",
        )
        p = SupervisorPlanner(config=cfg, project_dir=project_dir, session_factory=sf)

        async with sf() as session:
            async with session.begin():
                session.add_all(
                    [
                        TaskRun(
                            issue_number=str(n),
                            role="developer",
                            status="failed",
                            error_message=f"err{n}",
                            started_at=datetime.now(timezone.utc),
                        )
                        for n in range(1, 4)
                    ]
                )

        result = await p._get_recent_failures()
        assert result.count("- Issue #") == 3
        assert "_Showing" not in result


class TestPlannerRetryBackoffConfig:
    """``planner_retry_backoff_seconds = 0`` is a documented edge case: retry immediately, no sleep."""

    def test_zero_backoff_is_valid(self) -> None:
        cfg = SupervisorConfig(enabled=True, llm_planning=True, planner_retry_backoff_seconds=0)
        assert cfg.planner_retry_backoff_seconds == 0

    def test_negative_backoff_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="planner_retry_backoff_seconds"):
            SupervisorConfig(enabled=True, llm_planning=True, planner_retry_backoff_seconds=-1)


class TestParseResponseEdgeCases:
    def test_deferred_invalid_issue_dropped(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [],
            "deferred": [
                {"action": "spawn_developer", "issue": -1, "reason": "bad"},
                {"action": "spawn_developer", "issue": "not_a_number", "reason": "bad"},
                {"action": "spawn_developer", "issue": 42, "reason": "good"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert len(result.deferred) == 1
        assert result.deferred[0].issue == 42

    def test_invalid_priority_defaults(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [
                {"action": "spawn_developer", "issue": 1, "priority": -5, "reason": "bad priority"},
                {"action": "spawn_developer", "issue": 2, "priority": "not_int", "reason": "string priority"},
            ],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.actions[0].priority == 1
        assert result.actions[1].priority == 2

    def test_queue_removals_parsed(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "prune stale issues",
            "actions": [],
            "queue_removals": [10, 20],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_removals == (10, 20)

    def test_queue_reorder_parsed(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "reorder by priority",
            "actions": [],
            "queue_reorder": [30, 10, 20],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_reorder == (30, 10, 20)

    def test_queue_fields_default_empty(self, planner: SupervisorPlanner) -> None:
        raw = {"reasoning": "no queue changes", "actions": []}
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_removals == ()
        assert result.queue_reorder == ()

    def test_queue_removals_invalid_items_dropped(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [],
            "queue_removals": [-1, "bad", 0, 42],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_removals == (42,)

    def test_queue_removals_rejects_booleans(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [],
            "queue_removals": [True, False, 5],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_removals == (5,)

    def test_queue_reorder_rejects_booleans(self, planner: SupervisorPlanner) -> None:
        raw = {
            "reasoning": "test",
            "actions": [],
            "queue_reorder": [True, 10, False, 20],
        }
        result = planner._parse_response(raw)
        assert result is not None
        assert result.queue_reorder == (10, 20)
