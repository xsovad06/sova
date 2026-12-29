"""agent_lifecycle run finalization, cost recording and wait-and-finalize.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from sova.dashboard.services import work_refresh_service
from sova.db.models import CostRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.ipc.handoff import DashboardHandoff, HandoffAction, read_handoff_file, write_handoff_file
from sova.runs.finalize import _wait_and_finalize
from sova.runs.lifecycle import start_command
from sova.runs.pool import AgentState, ProjectAgents
from tests.process_fakes import FakeAgentProcess, FakeAgentRuntime, FakeGh, add_issue_worktree

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows", "no_pr_head_gh")


# ---------------------------------------------------------------------------
# A finished agent, end to end: the TaskRun row and the handoff file
# ---------------------------------------------------------------------------


async def _finalized(run_id: int) -> TaskRun:
    """Await the finalizer of *run_id*'s agent, then return its TaskRun row."""
    from sova.runs import lifecycle as agent_lifecycle

    pending = [t for t in agent_lifecycle._background_tasks if "_wait_and_finalize" in repr(t.get_coro())]
    await asyncio.gather(*pending)
    async with await get_session() as session:
        run = await session.get(TaskRun, run_id)
    assert run is not None, f"no TaskRun row {run_id}"
    return run


def _handoff(issue: str, *, next_issue: str | None = None) -> DashboardHandoff:
    """The handoff an agent leaves: an automatic next command for *next_issue*, or none."""
    actions = []
    if next_issue is not None:
        actions.append(
            HandoffAction(
                id="next",
                label="Next step",
                mode="claude-command",
                command="/develop",
                args={"issue": next_issue},
                auto_execute=True,
            )
        )
    return DashboardHandoff(
        source="developer", status="awaiting_action", issue=issue, summary="Done", next_actions=actions
    )


async def _task_run(run_id: int) -> TaskRun:
    async with await get_session() as session:
        run = await session.get(TaskRun, run_id)
    assert run is not None, f"no TaskRun row {run_id}"
    return run


async def _issues_run() -> list[str]:
    """The issue of every TaskRun row, oldest first: a follow-up start the auto-handoff made shows up here."""
    async with await get_session() as session:
        return list((await session.execute(select(TaskRun.issue_number).order_by(TaskRun.id))).scalars().all())


async def _exited_agent(
    pa: ProjectAgents,
    *,
    issue: str,
    role: str = "developer",
    exit_code: int = 0,
    status: str = "running",
    assessment: dict | None = None,
    **agent_fields: Any,
) -> AgentState:
    """A ``TaskRun`` row in *status* and its agent in *pa*, whose process has already exited with *exit_code*.

    ``_wait_and_finalize(pa, agent)`` then runs the real finalizer against it, as the reaper task does.
    """
    async with await get_session() as session, session.begin():
        run = TaskRun(
            issue_number=issue,
            role=role,
            status=status,
            pr_number=agent_fields.get("pr_number"),
            assessment_json=assessment,
        )
        session.add(run)
        await session.flush()
        run_id = run.id
    process = FakeAgentProcess()
    process.finish(exit_code)
    agent = AgentState(
        run_id=run_id, issue=issue, role=role, process=process, project_dir=pa.project_dir, **agent_fields
    )
    pa.agents[run_id] = agent
    return agent


_FINISH_EVENTS = ("agent_finished", "graph_invalidated")


class _DashboardSocket:
    """A connected status socket: records each message and which runs were in the pool when it was sent."""

    def __init__(self, pa: ProjectAgents) -> None:
        self._pa = pa
        self.sent: list[tuple[dict, frozenset[int]]] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append((data, frozenset(self._pa.agents)))

    @property
    def events(self) -> list[dict]:
        """The run-exit events sent, leaving out the snapshot refreshes a cache drop may also push."""
        return [data for data, _ in self.sent if data["type"] in _FINISH_EVENTS]


@pytest.fixture
def dashboard_socket(project_agents: ProjectAgents, monkeypatch: pytest.MonkeyPatch) -> _DashboardSocket:
    """A dashboard connected to the status socket of ``project_agents``' project."""
    from sova.dashboard.routers.agents import _ws_manager

    socket = _DashboardSocket(project_agents)
    monkeypatch.setitem(_ws_manager._groups, project_agents.project_dir.resolve(), [socket])
    return socket


@pytest.fixture
def pr_88_checked_out(project_agents: ProjectAgents, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> Path:
    """PR 88 on GitHub ``owner/repo``, whose head branch ``feat/issue-32`` is checked out in ``worktrees/32``."""
    monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
    fake_gh.respond("pr", "view", "88", "--json headRefName", stdout='{"headRefName": "feat/issue-32"}\n')
    return add_issue_worktree(project_agents.project_dir, "32", "feat/issue-32")


class TestAFinishedAgentIsFinalized:
    """``_wait_and_finalize()`` against a real project and database, with only the agent and ``gh`` faked."""

    @pytest.mark.parametrize(("exit_code", "status"), [(0, "done"), (1, "failed")])
    async def test_the_exit_code_decides_the_runs_final_status(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, exit_code: int, status: str
    ) -> None:
        result = await start_command("develop", {"issue": "42"})
        assert result["status"] == "started"

        fake_runtime.processes[-1].finish(exit_code)
        run = await _finalized(result["run_id"])

        assert run.status == status
        assert run.ended_at is not None
        assert result["run_id"] not in project_agents.agents

    async def test_a_handoff_without_an_automatic_action_is_left_for_the_user(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        result = await start_command("develop", {"issue": "42"})
        write_handoff_file(project_agents.project_dir, _handoff("42"))

        fake_runtime.processes[-1].finish()
        run = await _finalized(result["run_id"])

        assert run.status == "done"
        kept = read_handoff_file(project_agents.project_dir, "42")
        assert kept is not None
        assert (kept.status, kept.summary) == ("awaiting_action", "Done")
        assert len(fake_runtime.spawn_calls) == 1

    async def test_an_automatic_handoff_action_starts_the_next_agent(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        result = await start_command("develop", {"issue": "42"})
        write_handoff_file(project_agents.project_dir, _handoff("42", next_issue="43"))

        fake_runtime.processes[-1].finish()
        run = await _finalized(result["run_id"])

        assert run.status == "done"
        assert len(fake_runtime.spawn_calls) == 2
        async with await get_session() as session:
            issues = (await session.execute(select(TaskRun.issue_number).order_by(TaskRun.id))).scalars().all()
        assert issues == ["42", "43"]


# ---------------------------------------------------------------------------
# Finalize guard: terminal status not overwritten
# ---------------------------------------------------------------------------


class TestFinalizeTaskRunGuard:
    """_finalize_task_run must not overwrite an already-terminal run."""

    async def test_finalize_skips_already_failed_run(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="88",
                    role="developer",
                    status="failed",
                    error_message="Manually abandoned",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.5
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None

        await _finalize_task_run(run_id, exit_code=1, agent=mock_agent)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "failed"
                assert refreshed.error_message == "Manually abandoned"

    async def test_finalize_skips_done_run(self) -> None:
        """Already-done runs must not be overwritten (even with different exit code)."""
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="91",
                    role="developer",
                    status="done",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None

        await _finalize_task_run(run_id, exit_code=1, agent=mock_agent)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "done"
                assert refreshed.error_message is None

    async def test_finalize_skips_paused_run(self) -> None:
        """WorkflowEngine may set status to 'paused' (budget exceeded); dashboard must not overwrite."""
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="89",
                    role="developer",
                    status="paused",
                    error_message="Budget exceeded: $10.50",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 10.5
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None

        await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "paused"
                assert refreshed.error_message == "Budget exceeded: $10.50"

    async def test_finalize_still_updates_cost_on_terminal(self) -> None:
        """Even when status is terminal, stream cost should be written (more accurate)."""
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="90",
                    role="developer",
                    status="done",
                    total_cost_usd=Decimal("5.00"),
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 7.50
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = "90"

        await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "done"
                assert refreshed.total_cost_usd == Decimal("7.50")

    async def test_finalize_applies_file_handoff_when_already_terminal(self, tmp_path: Path) -> None:
        """_finalize_task_run must persist file handoff even when TaskRun is already terminal.

        The WorkflowEngine subprocess may finalize status before the dashboard's
        _finalize_task_run runs, causing an early-return. handoff_json must still
        be set so every other consumer of TaskRun.handoff_json finds it.
        """
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="93",
                    role="reviewer",
                    status="done",
                    pr_number=77,
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        findings = [{"file": "a.py", "line": 1, "severity": 9, "category": "bug", "description": "X", "suggestion": ""}]
        write_handoff_file(
            tmp_path,
            DashboardHandoff(
                source="reviewer",
                status="awaiting_action",
                issue="93",
                pr_number=77,
                summary="Reviewed",
                details={"next_action": "address_review", "pending_findings": findings, "cost_usd": "0.05"},
            ),
        )

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = tmp_path
        mock_agent.issue = "93"
        mock_agent.role = "reviewer"

        await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "done"
                assert refreshed.handoff_json is not None, "handoff_json must be set even on terminal early-return"
                assert refreshed.handoff_json.get("next_action") == "address_review"
                findings_out = refreshed.handoff_json.get("pending_findings", [])
                assert len(findings_out) == 1
                assert findings_out[0]["severity"] == 9

    async def test_a_corrupt_handoff_file_does_not_stop_finalization(self, tmp_path: Path) -> None:
        """An escaping read error would leave a finished run RUNNING: the finalizer's own boundary swallows it."""
        from sova.runs.db import _finalize_task_run

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="94", role="reviewer", status="running")
                session.add(run)
                await session.flush()
                run_id = run.id

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-94.json").write_text('{"source": "reviewer", "det', encoding="utf-8")
        agent = AgentState(run_id=run_id, process=None, project_dir=tmp_path, issue="94", role="reviewer")

        assert await _finalize_task_run(run_id, exit_code=0, agent=agent) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "done"
            assert refreshed.ended_at is not None
            assert refreshed.handoff_json is None


# ---------------------------------------------------------------------------
# Merge-aware finalization
# ---------------------------------------------------------------------------


class TestMergeAwareFinalization:
    """_check_pr_merged_on_failure should detect merged PRs for integration commands."""

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            pytest.param("MERGED", True, id="detects-merged-pr"),
            pytest.param("OPEN", False, id="false-for-open-pr"),
        ],
    )
    async def test_pr_state(self, state: str, expected: bool) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.validation import _check_pr_merged_on_failure

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        mock_status = MagicMock(state=state)
        with (
            patch("sova.runs.validation.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status),
        ):
            assert await _check_pr_merged_on_failure(pr_number=88, project_dir=None) is expected

    async def test_returns_false_on_gh_failure(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.validation import _check_pr_merged_on_failure

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        with (
            patch("sova.runs.validation.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, side_effect=RuntimeError("not found")),
        ):
            assert await _check_pr_merged_on_failure(pr_number=88, project_dir=None) is False

    async def test_returns_false_when_no_pr(self) -> None:
        from sova.runs.validation import _check_pr_merged_on_failure

        assert await _check_pr_merged_on_failure(pr_number=None, project_dir=None) is False

    async def test_start_command_passes_pr_number_to_task_run(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, pr_88_checked_out: Path
    ) -> None:
        """start_command records the PR from its args on the run row, and runs in the PR's worktree."""
        result = await start_command("integrate-pr", {"issue": "32", "pr": 88})

        assert result["status"] == "started", result
        run = await _task_run(result["run_id"])
        assert (run.issue_number, run.role, run.pr_number, run.status) == ("32", "command:integrate-pr", 88, "running")
        assert fake_runtime.last_spawn["cwd"] == pr_88_checked_out

    async def test_start_command_with_an_unresolved_issue_leaves_every_handoff_in_place(
        self, project_agents: ProjectAgents, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``gh pr view`` failing resolves the issue to "", which must not clear other issues' handoffs (#1569)."""
        import json

        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        fake_gh.respond("closingIssuesReferences", stderr="gh: not found", returncode=1)
        fake_gh.respond("pr", "view", "88", "--json headRefName", stdout='{"headRefName": "feat/pr-88"}\n')
        add_issue_worktree(project_agents.project_dir, "pr-88", "feat/pr-88")
        control = project_agents.project_dir / ".claude" / "agent-control"
        control.mkdir(parents=True, exist_ok=True)
        files = [control / "handoff-1.json", control / "handoff-2.json", control / "handoff.json"]
        for f in files:
            f.write_text(json.dumps({"source": "developer", "status": "awaiting_action"}), encoding="utf-8")

        result = await start_command("integrate-pr", {"pr": 88})

        assert result["status"] == "started", result
        assert not (await _task_run(result["run_id"])).issue_number
        assert all(f.exists() for f in files)
        assert not (control / "handoff-archive").exists()

    async def test_start_command_sets_stream_parser_from_runtime(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """start_command stores the runtime's per-process parser on AgentState, like start_agent."""
        sentinel_parser = object()
        monkeypatch.setattr(fake_runtime, "create_stream_parser", lambda: sentinel_parser)
        monkeypatch.setattr(fake_runtime, "stream_reader_drain_timeout", lambda: 42.0)

        result = await start_command("develop", {"issue": "32"})

        assert result["status"] == "started", result
        agent = project_agents.agents[result["run_id"]]
        assert agent.stream_parser is sentinel_parser
        assert agent.stream_reader_drain_timeout == 42.0

    async def test_start_command_create_stream_parser_failure_does_not_orphan_process(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A parser-construction failure after a successful spawn must not be treated as a spawn failure.

        Mirrors test_start_agent_create_stream_parser_failure_does_not_orphan_process for the
        start_command() path: the subprocess is already running by the time
        create_stream_parser() is called, so raising here must not finalize the run as orphaned.
        """

        def broken_parser() -> None:
            raise RuntimeError("bad codex jsonl schema")

        monkeypatch.setattr(fake_runtime, "create_stream_parser", broken_parser)

        result = await start_command("develop", {"issue": "32"})

        assert result["status"] == "started", result
        assert project_agents.agents[result["run_id"]].stream_parser is None
        run = await _task_run(result["run_id"])
        assert (run.status, run.error_message, run.ended_at) == ("running", None, None)

    async def test_start_command_drain_timeout_failure_does_not_discard_parser(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stream_reader_drain_timeout() failure must not discard an already-built parser.

        Mirrors test_start_agent_drain_timeout_failure_does_not_discard_parser for the
        start_command() path.
        """
        sentinel_parser = object()

        def broken_timeout() -> float:
            raise RuntimeError("bad codex config")

        monkeypatch.setattr(fake_runtime, "create_stream_parser", lambda: sentinel_parser)
        monkeypatch.setattr(fake_runtime, "stream_reader_drain_timeout", broken_timeout)

        result = await start_command("develop", {"issue": "32"})

        assert result["status"] == "started", result
        agent = project_agents.agents[result["run_id"]]
        assert agent.stream_parser is sentinel_parser
        assert agent.stream_reader_drain_timeout is None
        run = await _task_run(result["run_id"])
        assert (run.status, run.error_message, run.ended_at) == ("running", None, None)

    async def test_wait_and_finalize_overrides_failed_to_done_when_pr_merged(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, fake_gh: FakeGh, pr_88_checked_out: Path
    ) -> None:
        """An integration command that exits 1 after GitHub merged its PR finalizes as done, not failed."""
        fake_gh.respond_json("pr", "view", "88", "mergeStateStatus", payload={"number": 88, "state": "MERGED"})
        result = await start_command("integrate-pr", {"issue": "32", "pr": 88})
        assert result["status"] == "started", result

        fake_runtime.processes[-1].finish(1)
        run = await _finalized(result["run_id"])

        assert (run.status, run.error_message) == ("done", None)
        assert run.ended_at is not None
        completed = project_agents.recently_completed[-1]
        assert (completed.run_id, completed.status) == (result["run_id"], "done")


# ---------------------------------------------------------------------------
# WebSocket graph_invalidated broadcast
# ---------------------------------------------------------------------------


class TestBroadcastEvent:
    async def test_noop_when_no_connections(self) -> None:
        """Nothing to send to: the call returns without registering the project as a socket group."""
        from sova.dashboard.routers.agents import _ConnectionManager

        mgr = _ConnectionManager()
        await mgr.broadcast_event("graph_invalidated", None)

        assert mgr.active_connections == []
        assert mgr._groups == {}

    async def test_sends_event_when_connections_exist(self) -> None:
        from unittest.mock import AsyncMock

        from sova.dashboard.routers.agents import _ConnectionManager

        mgr = _ConnectionManager()
        ws = AsyncMock()
        ws.send_json = AsyncMock()
        mgr._groups[None] = [ws]

        await mgr.broadcast_event("graph_invalidated", None)

        ws.send_json.assert_awaited_once_with({"type": "graph_invalidated"})
        mgr._groups.clear()

    async def test_skips_mismatched_project_dir(self) -> None:
        from pathlib import Path
        from unittest.mock import AsyncMock

        from sova.dashboard.routers.agents import _ConnectionManager

        mgr = _ConnectionManager()
        ws = AsyncMock()
        ws.send_json = AsyncMock()
        mgr._groups[Path("/other")] = [ws]

        await mgr.broadcast_event("graph_invalidated", None)

        ws.send_json.assert_not_awaited()
        mgr._groups.clear()


class TestFinalizeTaskRunReturnValue:
    async def test_returns_true_on_status_transition(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="508", role="developer", status="running")
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.1
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = ""
        mock_agent.role = "developer"

        result = await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        assert result is True

    async def test_returns_false_when_already_terminal(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="508", role="developer", status="done")
                session.add(run)
                await session.flush()
                run_id = run.id

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = ""

        result = await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        assert result is False

    async def test_returns_false_for_missing_run(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = ""

        result = await _finalize_task_run(999999, exit_code=0, agent=mock_agent)

        assert result is False


class TestFinalizeTaskRunRuntimeSessionId:
    """_finalize_task_run merges a runtime session id into assessment_json, diagnostics only."""

    async def _make_run(self, *, assessment_json=None, status: str = "running") -> int:
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="600", role="reviewer", status=status)
                if assessment_json is not None:
                    run.assessment_json = assessment_json
                session.add(run)
                await session.flush()
                return run.id

    def _agent(self, *, runtime_session_id):
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0.0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = "600"
        mock_agent.role = "reviewer"
        mock_agent.runtime_session_id = runtime_session_id
        return mock_agent

    async def test_session_id_persisted_on_new_run(self) -> None:
        from sova.runs.db import _finalize_task_run

        run_id = await self._make_run()
        await _finalize_task_run(run_id, exit_code=0, agent=self._agent(runtime_session_id="thread-abc"))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.assessment_json == {"runtime": {"session_id": "thread-abc"}}

    async def test_session_id_merges_without_overwriting_existing_keys(self) -> None:
        from sova.runs.db import _finalize_task_run

        run_id = await self._make_run(assessment_json={"confidence_score": 87})
        await _finalize_task_run(run_id, exit_code=0, agent=self._agent(runtime_session_id="thread-xyz"))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.assessment_json == {
                "confidence_score": 87,
                "runtime": {"session_id": "thread-xyz"},
            }

    async def test_empty_session_id_is_not_persisted(self) -> None:
        """thread.started never arrived: no empty string written into assessment_json."""
        from sova.runs.db import _finalize_task_run

        run_id = await self._make_run()
        await _finalize_task_run(run_id, exit_code=0, agent=self._agent(runtime_session_id=""))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.assessment_json is None

    async def test_session_id_persisted_when_run_already_terminal(self) -> None:
        """The inner `sova run` usually finalizes the TaskRun before the wrapper exits.

        _finalize_task_run() then takes the TASK_RUN_TERMINAL early return, so a
        session id recorded after that branch would never reach the database. The
        merge runs before the return precisely so this common path still keeps the
        diagnostic id. Regression test for the gap CodeRabbit flagged on PR #1085.
        """
        from sova.runs.db import _finalize_task_run

        run_id = await self._make_run(status="done")
        await _finalize_task_run(run_id, exit_code=0, agent=self._agent(runtime_session_id="thread-terminal"))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.assessment_json == {"runtime": {"session_id": "thread-terminal"}}
            assert task_run.status == "done"

    async def test_non_string_session_id_is_not_persisted(self) -> None:
        """A Mock attribute (unset in a test double) must never be written as a session id."""
        from sova.runs.db import _finalize_task_run

        run_id = await self._make_run()
        await _finalize_task_run(run_id, exit_code=0, agent=self._agent(runtime_session_id=object()))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            assert task_run.assessment_json is None


class TestRecordCostRuntimeModel:
    """_record_cost must attribute spend to the runtime's own reported model, and
    must write a record even when that runtime's cost is a confirmed $0 (issue
    #1128 review). Drives real Codex JSONL through _parse_stream_line() into a
    real AgentState (not a MagicMock with hand-set attributes) so the actual
    zero-cost path is what gets exercised, not an impossible last_result_cost."""

    async def _make_run(self) -> int:
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="700", role="developer", status="running")
                session.add(run)
                await session.flush()
                return run.id

    async def _cost_records(self, run_id: int) -> list[CostRecord]:
        from sqlalchemy import select

        async with await get_session() as session:
            rows = await session.execute(select(CostRecord).where(CostRecord.task_run_id == run_id))
            return list(rows.scalars().all())

    async def test_codex_zero_cost_turn_is_recorded_under_its_own_model(self) -> None:
        from decimal import Decimal

        from sova.ipc.codex import CodexStreamParser
        from sova.runs.db import _record_cost
        from sova.runs.output import _parse_stream_line
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None)
        agent.stream_parser = CodexStreamParser(model="")

        _parse_stream_line(
            '{"type": "turn.completed", "model": "gpt-5-codex", "usage": {"input_tokens": 10, "output_tokens": 5}}',
            agent,
        )

        assert agent.runtime_model == "gpt-5-codex"
        assert agent.last_result_cost == 0.0

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal(str(agent.last_result_cost)), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 1
        assert records[0].model == "gpt-5-codex"
        assert records[0].cost_usd == Decimal("0")
        assert records[0].input_tokens == 10
        assert records[0].output_tokens == 5

    async def test_falls_back_to_claude_when_runtime_model_unset(self) -> None:
        """A runtime with no per-process stream parser (Claude Code itself) never
        sets runtime_model, so the hardcoded default must still apply."""
        from decimal import Decimal

        from sova.runs.db import _record_cost
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None)
        agent.last_result_cost = 1.5

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal("1.5"), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 1
        assert records[0].model == "claude"

    async def test_falls_back_to_runtime_name_when_stream_reports_no_model(self) -> None:
        """Default Codex config (codex.model unset, stream carries no model field):
        runtime_model never gets set, but the run was still spawned through the Codex
        AgentRuntime, so attribution must fall back to that runtime's own name rather
        than the hardcoded Claude Code default (issue #1128 review)."""
        from decimal import Decimal

        from sova.runs.db import _record_cost
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None, runtime_name="codex")
        agent.last_result_cost = 0.0

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal("0"), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 1
        assert records[0].model == "codex"

    async def test_claude_code_runtime_name_does_not_relabel_model(self) -> None:
        """runtime_name="claude-code" is the real production value for the
        default spawn path (agent_lifecycle.py sets it unconditionally), not
        the unreachable runtime_name=None the earlier tests above pinned.
        Drives a real Claude "result" JSONL event (carrying the model under
        modelUsage) through _parse_stream_line so runtime_model is set from
        it, and the real model id must win over the runtime_name fallback."""
        from decimal import Decimal

        from sova.runs.db import _record_cost
        from sova.runs.output import _parse_stream_line
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None, runtime_name="claude-code")

        _parse_stream_line(
            '{"type": "result", "total_cost_usd": 0.02, "modelUsage": {"claude-sonnet-5": {}}, '
            '"usage": {"input_tokens": 100, "output_tokens": 20}}',
            agent,
        )

        assert agent.runtime_model == "claude-sonnet-5"

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal(str(agent.last_result_cost)), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 1
        assert records[0].model == "claude-sonnet-5"
        assert records[0].cost_source == "priced"
        assert records[0].input_tokens == 100
        assert records[0].output_tokens == 20

    async def test_claude_code_runtime_name_falls_back_to_claude_without_result_event(self) -> None:
        """runtime_name="claude-code" with no terminal "result" event parsed (so
        runtime_model stays None) must still fall back to the "claude" literal,
        not the runtime name itself, so the historical cost-by-model bucket is
        not split across a "claude"/"claude-code" boundary (issue #1128 review)."""
        from decimal import Decimal

        from sova.runs.db import _record_cost
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None, runtime_name="claude-code")
        agent.last_result_cost = 1.5

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal("1.5"), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 1
        assert records[0].model == "claude"

    async def test_no_terminal_event_writes_no_record(self) -> None:
        """Neither last_result_cost nor runtime_model ever got set (no terminal
        stream event arrived): nothing to attribute, so no record is written."""
        from decimal import Decimal

        from sova.runs.db import _record_cost
        from sova.runs.pool import AgentState

        run_id = await self._make_run()
        agent = AgentState(run_id=run_id, issue="700", role="developer", process=None)

        async with await get_session() as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                _record_cost(task_run, run_id, Decimal("0"), agent, session)

        records = await self._cost_records(run_id)
        assert len(records) == 0


class TestWaitAndFinalizeGraphBroadcast:
    """The socket events an agent's exit sends, read off a dashboard connected to the real socket manager."""

    async def test_broadcasts_graph_invalidated_on_finalization(
        self, project_agents: ProjectAgents, dashboard_socket: _DashboardSocket
    ) -> None:
        agent = await _exited_agent(project_agents, issue="508")

        await _wait_and_finalize(project_agents, agent)

        assert dashboard_socket.events == [
            {
                "type": "agent_finished",
                "run_id": agent.run_id,
                "status": "done",
                "issue": "508",
                "pr_number": None,
                "role": "developer",
            },
            {"type": "graph_invalidated"},
        ]
        assert (await _task_run(agent.run_id)).status == "done"

    async def test_sends_only_agent_finished_when_already_terminal(
        self, project_agents: ProjectAgents, dashboard_socket: _DashboardSocket
    ) -> None:
        """A run that reached a terminal status on its own (awaiting_approval) still refreshes the Tasks list."""
        agent = await _exited_agent(project_agents, issue="508", role="researcher", status="awaiting_approval")

        await _wait_and_finalize(project_agents, agent)

        assert dashboard_socket.events == [
            {
                "type": "agent_finished",
                "run_id": agent.run_id,
                "status": "awaiting_approval",
                "issue": "508",
                "pr_number": None,
                "role": "researcher",
            }
        ]
        assert (await _task_run(agent.run_id)).status == "awaiting_approval"

    async def test_broadcasts_even_when_auto_handoff_fails(
        self,
        project_agents: ProjectAgents,
        fake_runtime: FakeAgentRuntime,
        dashboard_socket: _DashboardSocket,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The exit is announced before the auto-handoff, so a follow-up that cannot start loses no event."""
        agent = await _exited_agent(project_agents, issue="508")
        write_handoff_file(project_agents.project_dir, _handoff("508", next_issue="509"))

        sent_before_spawn: list[str] = []

        async def refuse_spawn(*_args: object, **_kwargs: object) -> FakeAgentProcess:
            # Recorded here, asserted outside: the spawn's error handling would swallow a failing assert.
            sent_before_spawn.extend(event["type"] for event in dashboard_socket.events)
            raise RuntimeError("handoff exploded")

        monkeypatch.setattr(fake_runtime, "spawn", refuse_spawn)

        await _wait_and_finalize(project_agents, agent)

        assert sent_before_spawn == ["agent_finished", "graph_invalidated"]
        assert [event["type"] for event in dashboard_socket.events] == ["agent_finished", "graph_invalidated"]
        assert (await _task_run(agent.run_id)).status == "done"
        async with await get_session() as session:
            follow_up = (await session.execute(select(TaskRun).where(TaskRun.issue_number == "509"))).scalar_one()
        assert (follow_up.status, follow_up.error_message) == ("failed", "Process spawn failed")

    async def test_broadcasts_after_agent_removed_from_pool(
        self, project_agents: ProjectAgents, dashboard_socket: _DashboardSocket
    ) -> None:
        """A client refetching on agent_finished must not still see the agent as running (#1149)."""
        agent = await _exited_agent(project_agents, issue="1148", role="researcher")

        await _wait_and_finalize(project_agents, agent)

        running_at_send = [running for data, running in dashboard_socket.sent if data["type"] in _FINISH_EVENTS]
        assert [agent.run_id in running for running in running_at_send] == [False, False]

    async def test_invalidates_queue_and_pr_caches(self, project_agents: ProjectAgents) -> None:
        from unittest.mock import MagicMock, call, patch

        agent = await _exited_agent(project_agents, issue="1148", role="researcher", status="done", pr_number=99)
        project = project_agents.project_dir
        cfg = MagicMock()
        cfg.github_repo = "owner/repo"
        cfg.telemetry.hub_url = ""

        with (
            patch("sova.runs.finalize.load_config", return_value=cfg),
            patch("sova.dashboard.services.work_refresh_service.load_config", return_value=cfg),
            patch("sova.ipc.notifications.notify"),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache") as invalidate_queue,
            patch("sova.work.pr_state.invalidate_pr_cache") as invalidate_prs,
            patch("sova.work.verdict.invalidate_verdict") as invalidate_verdict,
        ):
            await _wait_and_finalize(project_agents, agent)

        # The queue and the verdict twice: before the terminal status is written, and again in the announcement,
        # after the rollback. The PR list once: the rollback changes labels, not PRs (one gh pr list per exit).
        assert invalidate_queue.call_args_list == [call(project)] * 2
        assert invalidate_prs.call_args_list == [call("owner/repo")]
        assert invalidate_verdict.call_args_list == [call(project, 99)] * 2

    def test_verdict_cache_invalidated_even_when_queue_and_pr_caches_fail(self, tmp_path: Path) -> None:
        """A reviewer exit must still drop the superseded SOVA verdict even if the
        unrelated queue/PR cache invalidation failed (#1162 review: a reviewer's
        agent_finished previously left the Tasks list showing a superseded verdict
        for up to 5 minutes since nothing invalidated work_verdict's own cache).
        """
        from unittest.mock import patch

        from sova.dashboard.services import work_refresh_service

        with (
            patch("sova.dashboard.services.work_refresh_service.load_config", side_effect=RuntimeError("bad config")),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache", side_effect=OSError("boom")),
            patch("sova.work.pr_state.invalidate_pr_cache") as invalidate_prs,
            patch("sova.work.verdict.invalidate_verdict") as invalidate_verdict,
        ):
            work_refresh_service.invalidate_work_item_caches(tmp_path, 99)

        invalidate_prs.assert_not_called()
        invalidate_verdict.assert_called_once_with(tmp_path, 99)

    def test_queue_cache_invalidated_even_when_config_load_fails(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.dashboard.services import work_refresh_service

        with (
            patch("sova.dashboard.services.work_refresh_service.load_config", side_effect=RuntimeError("bad config")),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache") as invalidate_queue,
            patch("sova.work.pr_state.invalidate_pr_cache") as invalidate_prs,
        ):
            work_refresh_service.invalidate_work_item_caches(tmp_path)

        invalidate_queue.assert_called_once_with(tmp_path)
        invalidate_prs.assert_not_called()

    def test_pr_cache_invalidated_even_when_queue_cache_invalidation_fails(self, tmp_path: Path) -> None:
        """A failed queue cache invalidation degrades to stale-until-TTL, not a propagated exception (#1149 review)."""
        from unittest.mock import MagicMock, patch

        from sova.dashboard.services import work_refresh_service

        cfg = MagicMock()
        cfg.github_repo = "owner/repo"
        with (
            patch("sova.dashboard.services.work_refresh_service.load_config", return_value=cfg),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache", side_effect=OSError("stale symlink")),
            patch("sova.work.pr_state.invalidate_pr_cache") as invalidate_prs,
        ):
            work_refresh_service.invalidate_work_item_caches(tmp_path)

        invalidate_prs.assert_called_once_with("owner/repo")

    def test_pr_cache_untouched_without_github_repo(self, tmp_path: Path) -> None:
        """A Jira-only project has no repo-keyed PR cache entry to drop."""
        from unittest.mock import MagicMock, patch

        from sova.dashboard.services import work_refresh_service

        cfg = MagicMock()
        cfg.github_repo = ""
        with (
            patch("sova.dashboard.services.work_refresh_service.load_config", return_value=cfg),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache"),
            patch("sova.work.pr_state.invalidate_pr_cache") as invalidate_prs,
        ):
            work_refresh_service.invalidate_work_item_caches(tmp_path)

        invalidate_prs.assert_not_called()

    def test_verdict_cache_invalidation_failure_does_not_raise(self, tmp_path: Path) -> None:
        """A failed verdict-cache drop degrades to stale-until-TTL, not a propagated exception."""
        from unittest.mock import patch

        from structlog.testing import capture_logs

        from sova.dashboard.services import work_refresh_service

        with (
            capture_logs() as logs,
            patch("sova.dashboard.services.work_refresh_service.load_config", side_effect=RuntimeError("bad config")),
            patch("sova.dashboard.services.queue_service.invalidate_queue_cache"),
            patch("sova.work.verdict.invalidate_verdict", side_effect=OSError("boom")),
        ):
            work_refresh_service.invalidate_work_item_caches(tmp_path, 99)

        warnings = [e["event"] for e in logs if e["log_level"] == "warning"]
        assert warnings == [
            "work_refresh.pr_cache_invalidation_failed",
            "work_refresh.verdict_cache_invalidation_failed",
        ]

    def test_repo_context_agent_defaults_off_when_config_load_fails(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.runs import lifecycle as agent_lifecycle

        with patch("sova.runs.lifecycle.load_config", side_effect=RuntimeError("bad config")):
            assert agent_lifecycle._resolve_repo_context_agent_enabled(tmp_path) is False

    async def test_broadcast_failure_does_not_raise(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.routers.agents import _ws_manager
        from sova.runs import finalize as agent_finalize

        agent = AgentState(run_id=47, issue="1", role="developer", process=None, project_dir=tmp_path)
        broadcast = AsyncMock(side_effect=RuntimeError("socket gone"))

        with (
            patch.object(work_refresh_service, "invalidate_work_item_caches"),
            patch.object(_ws_manager, "broadcast_event", broadcast),
        ):
            await agent_finalize._announce_agent_finished(agent, status_changed=True, status="done")

        broadcast.assert_awaited_once()


# ---------------------------------------------------------------------------
# Agent Recovery: direct service tests
# ---------------------------------------------------------------------------


class TestWaitWithTerminalCheck:
    """Tests for _wait_with_terminal_check and _is_run_terminal_in_db."""

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            pytest.param("done", True, id="true"),
            pytest.param("running", False, id="false"),
        ],
    )
    async def test_is_run_terminal_in_db(self, status: str, expected: bool) -> None:
        from sova.runs.finalize import _is_run_terminal_in_db

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="910", role="dev", status=status)
            session.add(run)
            await session.flush()
            run_id = run.id

        result = await _is_run_terminal_in_db(run_id, None)
        assert result is expected

    async def test_is_run_terminal_in_db_missing(self) -> None:
        from sova.runs.finalize import _is_run_terminal_in_db

        result = await _is_run_terminal_in_db(99999, None)
        assert result is True

    async def test_is_run_terminal_in_db_returns_false_on_db_error(self) -> None:
        """DB errors should return False (fail open for polling safety)."""
        from unittest.mock import patch

        from sova.runs.finalize import _is_run_terminal_in_db

        with patch("sova.runs.finalize.get_session", side_effect=Exception("db broken")):
            result = await _is_run_terminal_in_db(1, None)
        assert result is False

    @pytest.fixture
    def fast_terminal_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Re-check the DB every 0.1 s instead of every 30 s, so a hanging process is noticed within the test."""
        from sova.runs import finalize as agent_finalize

        monkeypatch.setattr(agent_finalize, "_DB_TERMINAL_POLL_INTERVAL", 0.1)

    @pytest.mark.parametrize(
        ("issue_number", "db_status", "should_hang", "exit_code", "pid"),
        [
            # When DB shows terminal, the hanging process should be stopped.
            pytest.param("920", "done", True, 0, 88888, id="kills-on-terminal-db"),
            # When process exits normally, return its exit code.
            pytest.param("921", "running", False, 0, 88889, id="returns-on-normal-exit"),
            # Non-zero exit codes should be preserved, not converted to -1.
            pytest.param("922", "done", True, 1, 88890, id="preserves-nonzero-exit"),
        ],
    )
    @pytest.mark.usefixtures("fast_terminal_poll")
    async def test_wait_with_terminal_check_exit_code(
        self, issue_number: str, db_status: str, should_hang: bool, exit_code: int, pid: int
    ) -> None:
        import asyncio
        from types import SimpleNamespace

        from sova.ipc.testing import MockAgentProcess
        from sova.runs.finalize import _wait_with_terminal_check

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number=issue_number, role="dev", status=db_status)
            session.add(run)
            await session.flush()
            run_id = run.id

        process = MockAgentProcess(should_hang=should_hang, exit_code=exit_code, pid=pid)
        agent = SimpleNamespace(run_id=run_id, process=process, project_dir=None)

        rc = await asyncio.wait_for(_wait_with_terminal_check(agent), timeout=5.0)

        assert rc == exit_code

    @pytest.mark.usefixtures("fast_terminal_poll")
    async def test_wait_with_terminal_check_stop_failure_escalates_to_kill(self) -> None:
        """When stop() raises, the process should be killed via _proc.kill()."""
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs.finalize import _wait_with_terminal_check

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="923", role="dev", status="done")
            session.add(run)
            await session.flush()
            run_id = run.id

        mock_proc = MagicMock()
        mock_proc.wait = AsyncMock(return_value=None)
        mock_process = MagicMock()
        mock_process.pid = 88891
        mock_process.returncode = None
        mock_process.wait = AsyncMock(side_effect=asyncio.TimeoutError)
        mock_process.stop = AsyncMock(side_effect=RuntimeError("stop failed"))
        mock_process._proc = mock_proc

        agent = SimpleNamespace(run_id=run_id, process=mock_process, project_dir=None)

        rc = await asyncio.wait_for(_wait_with_terminal_check(agent), timeout=5.0)

        mock_proc.kill.assert_called_once()
        mock_proc.wait.assert_awaited_once()
        assert rc == -1  # returncode was None, so -1

    @staticmethod
    async def _cancel_while_waiting(os_process: object) -> None:
        """Cancel ``_wait_and_finalize()`` while it waits on a still-running agent wrapping *os_process*.

        The lifespan shutdown does exactly this to every reaper task; *os_process* is the OS process handle the
        cancellation path terminates (``agent.process._proc``).
        """
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        waiting = asyncio.Event()

        async def hang() -> int:
            waiting.set()
            await asyncio.Event().wait()
            return 0

        process = MagicMock()
        process.pid = 88892
        process.is_running = True
        process._proc = os_process
        process.wait = hang
        agent = SimpleNamespace(
            run_id=999, process=process, project_dir=None, issue="test", role="dev", pr_number=None, pre_run_sha=None
        )

        task = asyncio.create_task(_wait_and_finalize(MagicMock(), agent))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_wait_and_finalize_cancellation_terminates_process(self) -> None:
        """CancelledError during wait should terminate the process."""
        from unittest.mock import AsyncMock, MagicMock

        os_process = MagicMock()
        os_process.wait = AsyncMock(return_value=0)

        await self._cancel_while_waiting(os_process)

        os_process.terminate.assert_called_once()
        os_process.kill.assert_not_called()

    async def test_wait_and_finalize_cancellation_escalates_to_kill(self) -> None:
        """When terminate succeeds but process doesn't exit, escalate to kill."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        os_process = MagicMock()
        os_process.wait = AsyncMock(side_effect=asyncio.TimeoutError)

        await self._cancel_while_waiting(os_process)

        os_process.terminate.assert_called_once()
        os_process.kill.assert_called_once()

    @pytest.mark.parametrize(
        "error",
        [
            # The process is already gone.
            pytest.param(ProcessLookupError, id="process-gone"),
            # The PID was recycled to another user's process.
            pytest.param(PermissionError("Operation not permitted"), id="permission-error"),
        ],
    )
    async def test_wait_and_finalize_cancellation_terminate_failure_skips_kill(self, error: BaseException) -> None:
        """When terminate raises OSError (ProcessLookupError, PermissionError), skip gracefully."""
        from unittest.mock import MagicMock

        os_process = MagicMock()
        os_process.terminate.side_effect = error

        await self._cancel_while_waiting(os_process)

        os_process.terminate.assert_called_once()
        os_process.kill.assert_not_called()


@pytest.mark.usefixtures("no_tracker_rollback")
class TestDowngradeToFailed:
    """_downgrade_to_failed changes done runs to failed with a reason."""

    async def test_downgrades_done_to_failed(self) -> None:
        from sova.runs.db import _downgrade_to_failed

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="320", role="command:address-pr", status="done")
            session.add(run)
            await session.flush()
            run_id = run.id

        await _downgrade_to_failed(run_id, "Did not push changes", None)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "failed"
                assert refreshed.error_message == "Did not push changes"
                assert not (refreshed.assessment_json or {}).get("outcome_unverified")

    async def test_an_unverified_outcome_is_marked_as_such(self) -> None:
        """An "interrupted" downgrade marks its message as a validation reason, keeping the run's assessment."""
        from sova.core.state import OUTCOME_UNVERIFIED_KEY
        from sova.runs.db import _downgrade_to_failed

        session = await get_session()
        async with session.begin():
            run = TaskRun(
                issue_number="322", role="command:address-pr", status="done", assessment_json={"suitability": "x"}
            )
            session.add(run)
            await session.flush()
            run_id = run.id

        await _downgrade_to_failed(run_id, "address-pr outcome unverified: x", None, status="interrupted")

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "interrupted"
            assert refreshed.error_message == "address-pr outcome unverified: x"
            assert refreshed.assessment_json == {"suitability": "x", OUTCOME_UNVERIFIED_KEY: True}

    async def test_does_not_downgrade_non_done(self) -> None:
        from sova.runs.db import _downgrade_to_failed

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="321", role="developer", status="failed", error_message="Original error")
            session.add(run)
            await session.flush()
            run_id = run.id

        await _downgrade_to_failed(run_id, "New reason", None)

        async with await get_session() as session:
            async with session.begin():
                refreshed = await session.get(TaskRun, run_id)
                assert refreshed.status == "failed"
                assert refreshed.error_message == "Original error"


class TestOrphanedStepFinalization:
    """_finalize_task_run must mark running steps as interrupted."""

    async def test_running_step_marked_interrupted(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="628", role="developer", status="running")
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="sync", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="running"))

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = None

        await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        async with await get_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(StepExecution).where(StepExecution.task_run_id == run_id).order_by(StepExecution.id)
            )
            steps = result.scalars().all()
            assert steps[0].status == "done"
            assert steps[1].status == "interrupted"
            assert steps[1].ended_at is not None

    async def test_no_running_steps_is_noop(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="629", role="developer", status="running")
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="sync", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = None

        await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)

        async with await get_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(StepExecution).where(StepExecution.task_run_id == run_id).order_by(StepExecution.id)
            )
            steps = result.scalars().all()
            assert steps[0].status == "done"
            assert steps[1].status == "done"

    async def test_already_terminal_run_still_finalizes_steps(self) -> None:
        """Regression: already-terminal early-return path must also finalize orphaned steps."""
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="628b", role="developer", status="done")
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="sync", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="running"))

        mock_agent = MagicMock(spec=AgentState)
        mock_agent.last_result_cost = 0
        mock_agent.runtime_model = None
        mock_agent.runtime_name = None
        mock_agent.last_result_cost_source = None
        mock_agent.last_result_input_tokens = None
        mock_agent.last_result_output_tokens = None
        mock_agent.last_result_cache_read_tokens = None
        mock_agent.last_result_cache_write_tokens = None
        mock_agent.last_result_reasoning_tokens = None
        mock_agent.project_dir = None
        mock_agent.issue = None

        result = await _finalize_task_run(run_id, exit_code=0, agent=mock_agent)
        assert result is False

        async with await get_session() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(StepExecution).where(StepExecution.task_run_id == run_id).order_by(StepExecution.id)
            )
            steps = result.scalars().all()
            assert steps[1].status == "interrupted"
            assert steps[1].ended_at is not None


class TestInterruptedStepValidation:
    """_validate_pipeline_outcome catches runs with interrupted last step."""

    async def test_interrupted_last_step_detected(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="630",
                    role="developer",
                    status="done",
                    current_step="develop",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="sync", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="assess", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="interrupted"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "interrupted" in result
        assert "develop" in result

    async def test_completed_last_step_passes(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="631",
                    role="developer",
                    status="done",
                    current_step="handoff_to_reviewer",
                    pr_number=100,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="commit", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="push", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="create_pr", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="handoff_to_reviewer", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_researcher_interrupted_detected(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="632",
                    role="researcher",
                    status="done",
                    current_step="research",
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="fetch_task", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="research", status="interrupted"))

        agent = MagicMock(spec=AgentState)
        agent.role = "researcher"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "research" in result


# ---------------------------------------------------------------------------
# Finalize-before-pop ordering (race fix)
# ---------------------------------------------------------------------------


class TestWaitAndFinalizeOrdering:
    """_wait_and_finalize must finalize the DB record before removing from pa.agents."""

    @staticmethod
    def _record_finalize_events(pa: ProjectAgents, agent: AgentState) -> list[tuple[str, bool]]:
        """Each feed line ``_finalize_task_run`` writes once the terminal status is committed, with whether
        *agent* was still in *pa* at that moment."""
        import dataclasses

        from sova.dashboard.run_hooks import DASHBOARD_RUN_HOOKS
        from sova.runs.hooks import register_run_hooks

        seen: list[tuple[str, bool]] = []

        def emit_feed(title: str, *, category: str, **_kwargs: object) -> None:
            if category == "agent":
                seen.append((title, agent.run_id in pa.agents))

        register_run_hooks(dataclasses.replace(DASHBOARD_RUN_HOOKS, emit_feed=emit_feed))
        return seen

    async def test_agent_in_pa_agents_during_finalize(self, project_agents: ProjectAgents) -> None:
        """The run_id must still be in pa.agents when _finalize_task_run writes the terminal status."""
        agent = await _exited_agent(project_agents, issue="100")
        finalized = self._record_finalize_events(project_agents, agent)

        await _wait_and_finalize(project_agents, agent)

        assert finalized == [("#100 Developer done", True)], (
            "the terminal status must be written while run_id is still in pa.agents"
        )
        assert agent.run_id not in project_agents.agents, "run_id should be removed from pa.agents after finalization"
        assert (await _task_run(agent.run_id)).status == "done"

    async def test_finalize_before_pop_prevents_sweep_race(
        self, project_agents: ProjectAgents, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sweep should skip runs still in pa.agents, preventing the interrupted race."""
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        fake_gh.respond_json("pr", "view", "200", "mergeStateStatus", payload={"number": 200, "state": "MERGED"})
        agent = await _exited_agent(
            project_agents, issue="101", role="command:integrate-pr", exit_code=1, pr_number=200
        )
        finalized = self._record_finalize_events(project_agents, agent)

        await _wait_and_finalize(project_agents, agent)

        assert finalized[0] == ("#101 Command:integrate-pr done", True)
        assert (await _task_run(agent.run_id)).status == "done"


# PIDs _dead_pid() handed out in the running test; _dead_pids_stay_dead reports them gone.
_DEAD_PIDS: set[int] = set()


def _dead_pid() -> int:
    """The PID of a process that has exited and been reaped, as a crashed agent's is."""
    import subprocess

    child = subprocess.Popen(["true"])
    child.wait()
    _DEAD_PIDS.add(child.pid)
    return child.pid


@pytest.fixture(autouse=True)
def _dead_pids_stay_dead(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The OS liveness probe (``os.kill(pid, 0)``) reports a :func:`_dead_pid` PID gone for the whole test.

    The OS may give a reaped PID to a new process before the sweep probes it, which would read as a live agent.
    """
    real_kill = os.kill

    def kill(pid: int, signal: int) -> None:
        if signal == 0 and pid in _DEAD_PIDS:
            raise ProcessLookupError(pid)
        real_kill(pid, signal)

    monkeypatch.setattr(os, "kill", kill)
    yield
    _DEAD_PIDS.clear()


class TestLivenessSweepMergeCheck:
    """_liveness_sweep_loop should check PR merge status for merge-role runs."""

    @staticmethod
    def _patch_sweep_deps(**extra_patches):
        """Context manager patching sweep dependencies to use the test in-memory DB."""
        from contextlib import ExitStack
        from unittest.mock import patch

        async def _test_get_session(project_dir=None):  # noqa: ARG001
            return await get_session()

        stack = ExitStack()
        stack.enter_context(patch("sova.dashboard.app.get_session", _test_get_session))
        for target, mock_val in extra_patches.items():
            stack.enter_context(patch(target, **mock_val))
        return stack

    async def test_sweep_marks_merged_pr_as_done(self, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dead-PID merge-role run with merged PR should get status 'done', not 'interrupted'."""
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        fake_gh.respond_json("pr", "view", "100", "mergeStateStatus", payload={"number": 100, "state": "MERGED"})

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="42",
                    role="command:integrate-pr",
                    status="running",
                    pid=_dead_pid(),
                    pr_number=100,
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        with self._patch_sweep_deps():
            from sova.dashboard.app import _liveness_sweep_once

            await _liveness_sweep_once(None, is_multi=False)

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "done"
            assert "merged" in (refreshed.error_message or "").lower()

    async def test_sweep_marks_non_merge_role_as_interrupted(self) -> None:
        """Dead-PID non-merge-role run should still get 'interrupted'."""
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="43",
                    role="developer",
                    status="running",
                    pid=_dead_pid(),
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        with self._patch_sweep_deps():
            from sova.dashboard.app import _liveness_sweep_once

            await _liveness_sweep_once(None, is_multi=False)

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "interrupted"

    async def test_sweep_skips_managed_runs(self) -> None:
        """Runs still in pa.agents should be skipped by the sweep."""
        from unittest.mock import MagicMock

        from sova.runs.pool import _projects

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="44",
                    role="developer",
                    status="running",
                    pid=_dead_pid(),
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        from sova.runs.pool import ProjectAgents

        mock_pa = ProjectAgents()
        mock_pa.agents[run_id] = MagicMock()

        original = dict(_projects)
        _projects["__default__"] = mock_pa
        try:
            with self._patch_sweep_deps():
                from sova.dashboard.app import _liveness_sweep_once

                await _liveness_sweep_once(None, is_multi=False)
        finally:
            _projects.clear()
            _projects.update(original)

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "running", "managed run should not be touched by sweep"

    @pytest.mark.parametrize(
        ("role", "status", "alive"),
        [
            # Runs whose PID is still alive should be left untouched.
            pytest.param("developer", "running", True, id="alive-process"),
            # Paused runs (gate failures) must not be reclassified by the sweep.
            pytest.param("researcher", "paused", False, id="paused-run"),
            # A live-PID awaiting_approval run (spec genuinely pending human review) is the normal case.
            pytest.param("researcher", "awaiting_approval", True, id="live-pid-awaiting-approval"),
        ],
    )
    async def test_sweep_leaves_run_untouched(self, role: str, status: str, alive: bool) -> None:

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="45",
                    role=role,
                    status=status,
                    pid=os.getpid() if alive else _dead_pid(),
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        with self._patch_sweep_deps():
            from sova.dashboard.app import _liveness_sweep_once

            await _liveness_sweep_once(None, is_multi=False)

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == status, f"{status} run should not be touched by the sweep"

    async def test_sweep_logs_every_run_it_marks(self) -> None:
        """A status the sweep writes is visible in the log, with the status it replaced (#1663)."""
        from unittest.mock import patch

        pid = _dead_pid()
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="127", role="researcher", status="pending", pid=pid, project_slug="t")
                session.add(run)
                await session.flush()
                run_id = run.id

        with self._patch_sweep_deps(), patch("sova.dashboard.app.log") as log:
            from sova.dashboard.app import _liveness_sweep_once

            await _liveness_sweep_once(None, is_multi=False)

        log.warning.assert_any_call(
            "sweep.dead_run_marked",
            run_id=run_id,
            issue="127",
            pid=pid,
            was_status="pending",
            status="interrupted",
        )

    async def test_sweep_does_not_touch_dead_pid_awaiting_approval(self) -> None:
        """A dead-PID awaiting_approval run must NOT be reclassified by the sweep.

        The researcher's ephemeral process always exits within moments of writing
        its spec and setting awaiting_approval, so a dead PID here is the expected
        steady state, not a crash. check_already_running() already blocks
        re-research on awaiting_approval unconditionally regardless of PID
        liveness, and the slot gate excludes it from occupancy either way, so
        nothing depends on the sweep touching it, and reclassifying it as
        "interrupted" mislabels a successful spec completion as a crash.
        """
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="126",
                    role="researcher",
                    status="awaiting_approval",
                    pid=_dead_pid(),
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        with self._patch_sweep_deps():
            from sova.dashboard.app import _liveness_sweep_once

            assert await _liveness_sweep_once(None, is_multi=False) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "awaiting_approval", "dead-PID awaiting_approval run should not be touched"

    @staticmethod
    async def _add_dead_merge_run() -> int:
        """A running integrate-pr run on PR 100 whose process is gone."""
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="42",
                    role="command:integrate-pr",
                    status="running",
                    pid=_dead_pid(),
                    pr_number=100,
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                return run.id

    @pytest.mark.parametrize("error", [RuntimeError("gh failed"), OSError("no gh")])
    async def test_sweep_marks_run_interrupted_when_the_merge_check_fails(self, error: Exception) -> None:
        """An unanswered merge check is not a merge, and must not keep the dead run alive."""
        from unittest.mock import AsyncMock

        run_id = await self._add_dead_merge_run()

        with self._patch_sweep_deps(
            **{"sova.runs.validation._check_pr_merged_on_failure": {"new": AsyncMock(side_effect=error)}}
        ):
            from sova.dashboard.app import _liveness_sweep_once

            assert await _liveness_sweep_once(None, is_multi=False) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "interrupted"

    async def test_sweep_marks_run_interrupted_when_the_merge_checks_time_out(self) -> None:
        """A GitHub that never answers holds the sweep for its total timeout only."""

        async def _never_answers(_pr_number: int, _project_dir: Path) -> bool:
            await asyncio.Event().wait()
            return True

        run_id = await self._add_dead_merge_run()

        with self._patch_sweep_deps(
            **{
                "sova.runs.validation._check_pr_merged_on_failure": {"new": _never_answers},
                "sova.runs.recovery._RECOVERY_TOTAL_TIMEOUT": {"new": 0.01},
            }
        ):
            from sova.dashboard.app import _liveness_sweep_once

            assert await _liveness_sweep_once(None, is_multi=False) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "interrupted"

    @pytest.mark.parametrize("change", ["finalized", "deleted"])
    async def test_sweep_leaves_a_run_another_writer_changed_during_the_merge_check(self, change: str) -> None:
        """The row is re-read in the write transaction, so a finalizer that got there first wins."""
        run_id = await self._add_dead_merge_run()

        async def _changes_the_row(_pr_number: int, _project_dir: Path) -> bool:
            async with await get_session() as session:
                async with session.begin():
                    run = await session.get(TaskRun, run_id)
                    if change == "deleted":
                        await session.delete(run)
                    else:
                        run.status = "failed"
            return True

        with self._patch_sweep_deps(**{"sova.runs.validation._check_pr_merged_on_failure": {"new": _changes_the_row}}):
            from sova.dashboard.app import _liveness_sweep_once

            assert await _liveness_sweep_once(None, is_multi=False) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert (refreshed.status if refreshed is not None else None) == (None if change == "deleted" else "failed")

    async def test_sweep_write_retry_exhaustion_does_not_raise(self) -> None:
        """Phase 3 write retries exhausting on a locked DB must log and move on.

        Raising here would abandon every remaining project directory in the
        same sweep pass, which is the exact bug this retry loop exists to
        avoid. The run should be left untouched (still its original status)
        rather than the sweep crashing.
        """
        from sqlalchemy.exc import OperationalError

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="128",
                    role="developer",
                    status="running",
                    pid=_dead_pid(),
                    project_slug="test",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        class _LockedBegin:
            async def __aenter__(self):
                raise OperationalError("BEGIN", {}, Exception("database is locked"))

            async def __aexit__(self, *exc_info):
                return False

        class _LockedSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc_info):
                return False

            def begin(self):
                return _LockedBegin()

        call_count = 0

        async def _test_get_session(project_dir=None):  # noqa: ARG001
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Phase 1 read must succeed so the dead run is discovered.
                return await get_session()
            return _LockedSession()

        with self._patch_sweep_deps(
            **{
                "sova.dashboard.app.get_session": {"new": _test_get_session},
                "sova.dashboard.app._SWEEP_WRITE_RETRY_DELAY": {"new": 0},
            }
        ):
            from sova.dashboard.app import _SWEEP_WRITE_RETRY_ATTEMPTS, _liveness_sweep_once

            assert await _liveness_sweep_once(None, is_multi=False) is False

        # Phase 1 (real session) + one call per retry attempt.
        assert call_count == 1 + _SWEEP_WRITE_RETRY_ATTEMPTS

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "running", "exhausted retries must leave the run untouched, not raise"


class TestWaitAndFinalizeOutputWriter:
    """Cover the output_writer.close() try/except in _wait_and_finalize."""

    async def test_output_writer_close_called(self, project_agents: ProjectAgents) -> None:
        """Closing the writer stores the lines it still buffered: the run's output ends with its last line."""
        from sova.core.output import OutputWriter, read_lines

        agent = await _exited_agent(project_agents, issue="200")
        agent.output_writer = OutputWriter(project_agents.project_dir, agent.run_id, flush_interval=60.0)
        agent.output_writer.write_line("last words")

        await _wait_and_finalize(project_agents, agent)

        lines, _times, _total = await read_lines(project_agents.project_dir, agent.run_id)
        assert lines == ["last words"]
        assert (await _task_run(agent.run_id)).status == "done"

    async def test_output_writer_close_error_does_not_block_finalize(self, project_agents: ProjectAgents) -> None:
        """If output_writer.close() raises, finalization must still proceed."""

        class _FullDiskWriter:
            async def close(self) -> None:
                raise OSError("disk full")

        agent = await _exited_agent(project_agents, issue="201")
        agent.output_writer = _FullDiskWriter()

        await _wait_and_finalize(project_agents, agent)

        run = await _task_run(agent.run_id)
        assert run.status == "done", "finalization must run even if close() fails"
        assert run.ended_at is not None
        assert agent.run_id not in project_agents.agents


class TestDirectSpawnExitFailure:
    """A DIRECT_SPAWN_ROLES run whose process exits non-zero is recorded failed with the exit error (#1637)."""

    async def test_a_triage_exit_one_with_stderr_ends_failed_with_the_error_text(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.db import _finalize_task_run
        from sova.runs.pool import AgentState

        async with await get_session() as session, session.begin():
            run = TaskRun(role="triage", status="running", current_step="agent")
            session.add(run)
            await session.flush()
            run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "triage"
        agent.issue = None
        agent.project_dir = None
        agent.last_result_cost = 0
        agent.runtime_model = None
        agent.runtime_name = None
        agent.runtime_session_id = None
        agent.phase_tally = None
        agent.last_result_cost_source = None
        agent.last_result_input_tokens = None
        agent.last_result_output_tokens = None
        agent.last_result_cache_read_tokens = None
        agent.last_result_cache_write_tokens = None
        agent.last_result_reasoning_tokens = None
        agent.process = None
        agent.output_lines = ["Error: cannot read the issue (HTTP 404)"]

        assert await _finalize_task_run(run_id, exit_code=1, agent=agent) is True

        async with await get_session() as session:
            refreshed = await session.get(TaskRun, run_id)
            assert refreshed.status == "failed"
            assert refreshed.error_message.startswith("Process exited with code 1")
            assert "cannot read the issue (HTTP 404)" in refreshed.error_message


def _completed_status(pa: ProjectAgents, run_id: int) -> list[str]:
    """The status *pa* reports for *run_id* among its recently completed agents."""
    return [completed.status for completed in pa.recently_completed if completed.run_id == run_id]


class TestWaitAndFinalizeWrappedFailure:
    """A wrapped role `sova run` already recorded failed must not finalize as a success on the wrapper's exit 0."""

    @staticmethod
    async def _finalize_wrapper_exit(
        pa: ProjectAgents, *, assessment: dict | None, status: str
    ) -> tuple[AgentState, Any]:
        """A reviewer wrapper exiting 0 on a row in *status*, its review phase open and an automatic handoff left."""
        from unittest.mock import patch

        from sova.runs.issue_lifecycle import link_task_run_to_lifecycle

        agent = await _exited_agent(pa, issue="96", role="reviewer", status=status, assessment=assessment)
        async with await get_session() as session, session.begin():
            run = await session.get(TaskRun, agent.run_id)
            assert await link_task_run_to_lifecycle(session, run) is not None
        write_handoff_file(pa.project_dir, _handoff("96", next_issue="97"))

        with patch("sova.ipc.notifications.notify") as notify:
            await _wait_and_finalize(pa, agent)
        return agent, notify

    @staticmethod
    async def _review_phase_status(run_id: int) -> str:
        from sova.db.models import LifecyclePhaseRecord

        async with await get_session() as session:
            statement = select(LifecyclePhaseRecord.status).where(LifecyclePhaseRecord.task_run_id == run_id)
            return (await session.execute(statement)).scalar_one()

    async def test_a_stored_wrapped_failure_overrides_the_wrapper_exit_zero(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        from sova.core.state import PhaseStatus

        agent, notify = await self._finalize_wrapper_exit(
            project_agents, assessment={"wrapped_failure": True}, status="failed"
        )

        assert _completed_status(project_agents, agent.run_id) == ["failed"]
        assert await self._review_phase_status(agent.run_id) == PhaseStatus.FAILED, "the lifecycle phase failed"
        assert fake_runtime.spawn_calls == [], "a failed run starts no auto-handoff follow-up"
        assert read_handoff_file(project_agents.project_dir, "96") is not None
        (call,) = notify.call_args_list
        assert call.kwargs["subtitle"].endswith("failed #96")
        assert "Exit code 1" in call.args[2]

    async def test_a_row_without_the_wrapped_failure_marker_still_finalizes_as_success(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        from sova.core.state import PhaseStatus

        agent, _notify = await self._finalize_wrapper_exit(project_agents, assessment=None, status="running")

        assert _completed_status(project_agents, agent.run_id) == ["done"]
        assert await self._review_phase_status(agent.run_id) == PhaseStatus.COMPLETED
        assert len(fake_runtime.spawn_calls) == 1, "the auto-handoff started its follow-up"
        assert await _issues_run() == ["96", "97"]


class TestWaitAndFinalizeStreamFailure:
    """A runtime stream parser's terminal failure must never finalize as success."""

    @pytest.mark.usefixtures("no_tracker_rollback")
    async def test_stream_failure_with_zero_exit_code_downgrades_to_failed(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        agent = await _exited_agent(
            project_agents, issue="300", role="reviewer", stream_failure="codex sandbox denied write access"
        )
        write_handoff_file(project_agents.project_dir, _handoff("300", next_issue="310"))

        await _wait_and_finalize(project_agents, agent)

        run = await _task_run(agent.run_id)
        assert run.status == "failed"
        assert run.error_message.startswith("Process exited with code 1")
        assert _completed_status(project_agents, agent.run_id) == ["failed"]
        assert fake_runtime.spawn_calls == [], "a failed run starts no auto-handoff follow-up"
        assert read_handoff_file(project_agents.project_dir, "300") is not None

    @pytest.mark.usefixtures("no_tracker_rollback")
    async def test_stream_failure_with_nonzero_exit_code_no_double_downgrade(
        self, project_agents: ProjectAgents
    ) -> None:
        """When the process already exited nonzero, the stream failure adds no extra action."""
        from unittest.mock import patch

        from sova.runs import finalize as agent_finalize

        agent = await _exited_agent(
            project_agents,
            issue="301",
            role="reviewer",
            exit_code=1,
            stream_failure="codex sandbox denied write access",
        )

        with patch.object(agent_finalize, "log") as mock_log:
            await _wait_and_finalize(project_agents, agent)

        run = await _task_run(agent.run_id)
        assert run.status == "failed"
        assert run.error_message.startswith("Process exited with code 1")
        stream_warnings = [
            c for c in mock_log.warning.call_args_list if c.args[:1] == ("finalize.stream_reported_failure",)
        ]
        assert stream_warnings == []

    async def test_no_stream_failure_finalizes_as_success(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime
    ) -> None:
        agent = await _exited_agent(project_agents, issue="302", role="reviewer")
        write_handoff_file(project_agents.project_dir, _handoff("302", next_issue="312"))

        await _wait_and_finalize(project_agents, agent)

        assert (await _task_run(agent.run_id)).status == "done"
        assert _completed_status(project_agents, agent.run_id) == ["done"]
        assert len(fake_runtime.spawn_calls) == 1, "the auto-handoff started its follow-up"

    @staticmethod
    async def _finalize_with_late_reader(
        pa: ProjectAgents,
        *,
        issue: str,
        stream_parser: object,
        reader_delay: float,
        drain_timeout: float | None = None,
    ) -> tuple[TaskRun, Any, AgentState]:
        """Run _wait_and_finalize against an agent whose reader sets stream_failure late.

        *drain_timeout* is the bound the runtime declared at spawn time (``stream_reader_drain_timeout``).
        """
        import contextlib
        from unittest.mock import patch

        from sova.runs import finalize as agent_finalize

        agent = await _exited_agent(
            pa,
            issue=issue,
            role="reviewer",
            stream_parser=stream_parser,
            stream_reader_drain_timeout=drain_timeout,
        )

        async def late_reader() -> None:
            await asyncio.sleep(reader_delay)
            agent.stream_failure = "codex turn.failed written just before exit"

        agent.reader_task = asyncio.create_task(late_reader())

        with patch.object(agent_finalize, "log") as mock_log:
            await _wait_and_finalize(pa, agent)

        if not agent.reader_task.done():
            agent.reader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await agent.reader_task
        return await _task_run(agent.run_id), mock_log, agent

    @pytest.mark.usefixtures("no_tracker_rollback")
    async def test_pending_reader_is_drained_before_stream_failure_is_read(self, project_agents: ProjectAgents) -> None:
        """The terminal JSONL event is normally still unread when process.wait() returns.

        Without draining the reader first, ``stream_failure`` is observed as
        ``None`` and a stream-reported failure finalizes as success.
        """
        from unittest.mock import MagicMock

        run, _log, agent = await self._finalize_with_late_reader(
            project_agents, issue="303", stream_parser=MagicMock(), reader_delay=0.05
        )

        assert run.status == "failed"
        assert agent.stream_failure is not None

    async def test_drain_is_skipped_when_runtime_has_no_stream_parser(self, project_agents: ProjectAgents) -> None:
        """Claude/Aider report failures via the exit code, so finalization must not wait on the reader."""
        run, _log, _agent = await self._finalize_with_late_reader(
            project_agents, issue="303", stream_parser=None, reader_delay=0.05
        )

        assert run.status == "done"

    async def test_drain_timeout_falls_back_to_the_exit_code(self, project_agents: ProjectAgents) -> None:
        """A reader that overruns the bound is logged; finalization proceeds rather than hanging."""
        from unittest.mock import MagicMock

        run, mock_log, _agent = await self._finalize_with_late_reader(
            project_agents, issue="303", stream_parser=MagicMock(), reader_delay=5.0, drain_timeout=0.01
        )

        assert run.status == "done"
        assert [c for c in mock_log.warning.call_args_list if c.args[:1] == ("finalize.reader_drain_timeout",)]

    async def test_drain_logs_when_reader_task_raises(self, tmp_path: Path) -> None:
        """A reader task that crashes mid-drain must be logged, not silently treated as a clean drain."""
        import asyncio
        from unittest.mock import patch

        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState

        agent = AgentState(
            run_id=76,
            issue="304",
            role="reviewer",
            process=None,
            project_dir=tmp_path,
            stream_parser=object(),
        )

        async def failing_reader() -> None:
            raise RuntimeError("malformed jsonl line")

        agent.reader_task = asyncio.create_task(failing_reader())

        with patch.object(agent_finalize, "log") as mock_log:
            await agent_finalize._drain_stream_reader(agent)

        assert agent.reader_task.done()
        assert [c for c in mock_log.warning.call_args_list if c.args[:1] == ("finalize.reader_task_failed",)]

    async def test_drain_logs_when_reader_task_already_done_before_drain_starts(self, tmp_path: Path) -> None:
        """A reader task that crashed BEFORE _drain_stream_reader was ever called must still be
        surfaced. The early ``task.done()`` guard must not return without checking the exception:
        that would silently reintroduce the crashed-reader gap, only narrowed to this timing
        window instead of the mid-drain window covered by test_drain_logs_when_reader_task_raises.
        """
        import asyncio
        import contextlib
        from unittest.mock import patch

        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState

        agent = AgentState(
            run_id=79,
            issue="307",
            role="reviewer",
            process=None,
            project_dir=tmp_path,
            stream_parser=object(),
        )

        async def failing_reader() -> None:
            raise RuntimeError("malformed jsonl line")

        agent.reader_task = asyncio.create_task(failing_reader())
        # Let the task actually run and crash before _drain_stream_reader is ever invoked,
        # so task.done() is already True on entry.
        with contextlib.suppress(RuntimeError):
            await agent.reader_task
        assert agent.reader_task.done()

        with patch.object(agent_finalize, "log") as mock_log:
            await agent_finalize._drain_stream_reader(agent)

        assert [c for c in mock_log.warning.call_args_list if c.args[:1] == ("finalize.reader_task_failed",)]

    async def test_resolve_reader_drain_timeout_uses_value_resolved_at_spawn_time(self, tmp_path: Path) -> None:
        """The drain bound comes from AgentState.stream_reader_drain_timeout (set once at spawn
        time from AgentRuntime.stream_reader_drain_timeout()), not a config read on the hot path.
        """
        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState

        agent = AgentState(
            run_id=77,
            issue="305",
            role="reviewer",
            process=None,
            project_dir=tmp_path,
            stream_reader_drain_timeout=42.0,
        )

        timeout = agent_finalize._resolve_reader_drain_timeout(agent)

        assert timeout == 42.0

    async def test_resolve_reader_drain_timeout_falls_back_when_unset(self, tmp_path: Path) -> None:
        """A runtime that declares no tuning of its own (stream_reader_drain_timeout=None) falls
        back to the module default, with no config read involved.
        """
        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState

        agent = AgentState(
            run_id=78,
            issue="306",
            role="reviewer",
            process=None,
            project_dir=tmp_path,
        )

        timeout = agent_finalize._resolve_reader_drain_timeout(agent)

        assert timeout == agent_finalize._READER_DRAIN_TIMEOUT
