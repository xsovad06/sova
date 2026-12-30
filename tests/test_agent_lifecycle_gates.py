"""agent_lifecycle pre-spawn gates: network, memory pressure and budgets.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from sova.db.session import get_session

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows", "no_launch_gh")


@pytest.fixture
def researched_launch_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from sova.adapters.base import Task, TaskState
    from sova.runs import lifecycle as agent_lifecycle

    monkeypatch.setattr(
        agent_lifecycle,
        "fetch_launch_task",
        AsyncMock(side_effect=lambda issue, _: Task(issue, "Issue", state=TaskState.RESEARCHED)),
    )
    monkeypatch.setattr(agent_lifecycle, "_transition_to_in_progress", AsyncMock())


# ---------------------------------------------------------------------------
# Per-issue budget check
# ---------------------------------------------------------------------------


class TestIssueBudgetCheck:
    """check_issue_budget must block spawns when cumulative cost exceeds limit."""

    async def test_blocks_over_budget_issue(self) -> None:
        from pathlib import Path
        from unittest.mock import patch

        from sova.db.models import IssueLifecycle
        from sova.db.session import get_session as real_get_session
        from sova.runs.validation import check_issue_budget

        async with await get_session() as session:
            async with session.begin():
                lifecycle = IssueLifecycle(
                    issue_number="200",
                    current_phase="development",
                    total_cost_usd=Decimal("55.00"),
                )
                session.add(lifecycle)

        original = real_get_session

        async def _ignore_project_dir(**_kw):
            return await original()

        with patch("sova.runs.validation.get_session", side_effect=_ignore_project_dir):
            result = await check_issue_budget("200", Path.cwd())

        assert result is not None
        assert "error" in result
        assert "exceeded" in result["error"]
        assert result["total_cost_usd"] == "55.000000"


# ---------------------------------------------------------------------------
# Budget override
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("researched_launch_issue")
class TestBudgetOverride:
    """Budget override: structured 409 response, DB recording, workflow bypass."""

    async def test_record_budget_override_persists_to_db(self) -> None:
        """_record_budget_override creates a BudgetOverride row."""
        from unittest.mock import patch

        from sova.db.models import BudgetOverride, TaskRun
        from sova.db.session import get_session as real_get_session
        from sova.runs.lifecycle import _record_budget_override

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="600", role="developer", status="running")
                session.add(run)
                await session.flush()
                run_id = run.id

        original = real_get_session

        async def _ignore_project_dir(**_kw):
            return await original()

        budget_error = {
            "total_cost_usd": "55.000000",
            "max_issue_budget": "50.000000",
        }

        with patch("sova.runs.lifecycle.get_session", side_effect=_ignore_project_dir):
            await _record_budget_override("600", run_id, budget_error, Path.cwd())

        async with await get_session() as session:
            from sqlalchemy import select

            stmt = select(BudgetOverride).where(BudgetOverride.issue_number == "600")
            rows = (await session.execute(stmt)).scalars().all()

        assert len(rows) == 1
        assert rows[0].task_run_id == run_id
        assert float(rows[0].spend_usd) == 55.0
        assert float(rows[0].limit_usd) == 50.0

    async def test_record_budget_override_db_failure_logged_not_raised(self) -> None:
        """_record_budget_override swallows DB errors and logs a warning instead of raising."""
        from unittest.mock import patch

        from sova.runs.lifecycle import _record_budget_override

        budget_error = {
            "total_cost_usd": "55.000000",
            "max_issue_budget": "50.000000",
        }

        with (
            patch("sova.runs.lifecycle.get_session", side_effect=RuntimeError("db unavailable")),
            patch("sova.runs.lifecycle.log") as mock_log,
        ):
            await _record_budget_override("600", 1, budget_error, Path.cwd())

        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "agent.budget_override_record_failed"

    async def test_budget_override_start_records_override_when_over_budget(self, tmp_path: Path) -> None:
        """start_agent with budget_override=True records the override when issue is over budget."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs import lifecycle as agent_lifecycle
        from sova.runs.lifecycle import start_agent
        from sova.runs.pool import ProjectAgents

        pa = ProjectAgents()

        mock_process = MagicMock()
        mock_process.pid = 99999

        async def _empty_async_iter():
            return
            yield

        mock_process.stdout_lines = _empty_async_iter
        mock_process.stderr_lines = _empty_async_iter
        mock_process.wait = AsyncMock(return_value=0)

        budget_error = {
            "code": "budget_exceeded",
            "error": "Over budget",
            "total_cost_usd": "55.000000",
            "max_issue_budget": "50.000000",
        }

        mock_record = AsyncMock()

        original = get_session

        async def _ignore_project_dir(**_kw):
            return await original()

        with (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(agent_lifecycle, "spawn_direct", side_effect=lambda *a, **kw: mock_process),
            patch.object(agent_lifecycle, "_create_task_run", new_callable=AsyncMock, return_value=77),
            patch.object(agent_lifecycle, "_update_task_run_pid", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "_update_task_run_output_path", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value=None),
            patch.object(
                agent_lifecycle,
                "_resolve_branch_name",
                new_callable=AsyncMock,
                return_value="feat/issue-600",
            ),
            patch.object(
                agent_lifecycle,
                "_resolve_issue_worktree",
                new_callable=AsyncMock,
                return_value=tmp_path / "wt",
            ),
            patch.object(agent_lifecycle, "_wait_and_finalize", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "_link_run_to_lifecycle", new_callable=AsyncMock),
            patch.object(
                agent_lifecycle,
                "check_issue_budget",
                new_callable=AsyncMock,
                return_value=budget_error,
            ),
            patch.object(agent_lifecycle, "_record_budget_override", mock_record),
            patch("sova.runs.lifecycle.OutputWriter"),
            patch("sova.runs.lifecycle.get_session", side_effect=_ignore_project_dir),
            patch("sova.runs.validation.get_session", side_effect=_ignore_project_dir),
        ):
            result = await start_agent("600", budget_override=True)

        assert result.get("status") == "started"
        mock_record.assert_awaited_once()
        call_args = mock_record.call_args
        assert call_args[0][0] == "600"
        assert call_args[0][1] == 77

    async def test_force_alone_does_not_bypass_budget(self, tmp_path: Path) -> None:
        """start_agent with force=True but budget_override=False still returns the budget error.

        Regression test: force is used by unrelated callers (CLI --force,
        resume_from_approval) to skip conflict/state checks. It must NOT
        silently bypass the budget guard: only an explicit budget_override
        confirmation should do that.
        """
        from unittest.mock import AsyncMock, patch

        from sova.runs import lifecycle as agent_lifecycle
        from sova.runs.lifecycle import start_agent
        from sova.runs.pool import ProjectAgents

        pa = ProjectAgents()

        budget_error = {
            "code": "budget_exceeded",
            "error": "Over budget",
            "total_cost_usd": "55.000000",
            "max_issue_budget": "50.000000",
        }

        mock_record = AsyncMock()

        with (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "_resolve_branch_name", new_callable=AsyncMock, return_value=""),
            patch.object(
                agent_lifecycle,
                "_resolve_issue_worktree",
                new_callable=AsyncMock,
                return_value=tmp_path / "wt",
            ),
            patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value=budget_error),
            patch.object(agent_lifecycle, "_record_budget_override", mock_record),
        ):
            result = await start_agent("600", force=True, budget_override=False)

        assert "error" in result
        assert result["code"] == "budget_exceeded"
        mock_record.assert_not_awaited()


class TestWorkflowBudgetForceBypass:
    """WorkflowEngine._check_per_issue_budget skips only when ctx.budget_override is True."""

    async def test_budget_override_skips_per_issue_budget(self) -> None:
        from unittest.mock import MagicMock

        from sova.core.workflow import WorkflowEngine, WorkflowResult

        ctx = MagicMock()
        ctx.budget_override = True
        ctx.issue_number = "42"

        engine = object.__new__(WorkflowEngine)
        engine._ctx = ctx

        result = WorkflowResult(success=False, final_status="pending", task_run_id=1)
        await engine._check_per_issue_budget(result)
        assert result.error is None

    async def test_force_alone_does_not_skip_per_issue_budget(self) -> None:
        """force=True without budget_override must still hit the hard budget stop.

        Regression test for the HIGH finding: resume_from_approval() and other
        force=True callers unrelated to budget overrides must not silently
        bypass this guard.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.workflow import WorkflowEngine, WorkflowResult
        from sova.db.models import TaskRun

        async with await get_session() as session:
            async with session.begin():
                session.add(
                    TaskRun(
                        issue_number="700",
                        role="developer",
                        status="done",
                        total_cost_usd=Decimal("50.00"),
                    )
                )

        ctx = MagicMock()
        ctx.force = True
        ctx.budget_override = False
        ctx.issue_number = "700"
        ctx.config.agent.max_issue_budget = Decimal("10.00")

        engine = object.__new__(WorkflowEngine)
        engine._ctx = ctx
        engine._task_run_id = 9998

        result = WorkflowResult(success=False, final_status="pending", task_run_id=9998)

        with (
            patch.object(engine, "_write_output", new_callable=AsyncMock),
            patch.object(engine, "_close_output", new_callable=AsyncMock),
            patch.object(engine, "_record_failure", new_callable=AsyncMock),
            patch.object(engine, "_update_task_run_status", new_callable=AsyncMock),
        ):
            await engine._check_per_issue_budget(result)

        assert result.error is not None
        assert "budget exceeded" in result.error.lower()


# ---------------------------------------------------------------------------
# Memory pressure gate
# ---------------------------------------------------------------------------


class TestNetworkConnectivityPreSpawnCheck:
    """check_network_connectivity blocks spawns while the network is unreachable."""

    @staticmethod
    def _cfg(*, enabled: bool = True, block_spawns: bool = True):
        from types import SimpleNamespace

        return SimpleNamespace(network_guard=SimpleNamespace(enabled=enabled, block_spawns=block_spawns))

    @staticmethod
    def _status(*, is_down: bool):
        from sova.supervisor.network_health import ConnectivityStatus

        return ConnectivityStatus(
            is_down=is_down,
            down_for_seconds=45.0 if is_down else 0.0,
            healthy_for_seconds=0.0 if is_down else 600.0,
            consecutive_failures=2 if is_down else 0,
            last_source="probe",
        )

    def test_blocks_while_unreachable(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.runs.validation import check_network_connectivity

        with (
            patch("sova.runs.validation.load_config", return_value=self._cfg()),
            patch("sova.supervisor.network_health.get_connectivity_status", return_value=self._status(is_down=True)),
        ):
            block, warn = check_network_connectivity(tmp_path)

        assert block is not None
        assert block["code"] == "network_unreachable"
        assert "45s" in block["error"]
        # Reachability is binary, so unlike memory pressure there is no warn tier.
        assert warn is None

    def test_respects_disabled_config(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.runs.validation import check_network_connectivity

        with patch("sova.supervisor.network_health.get_connectivity_status", return_value=self._status(is_down=True)):
            with patch("sova.runs.validation.load_config", return_value=self._cfg(enabled=False)):
                assert check_network_connectivity(tmp_path) == (None, None)
            with patch("sova.runs.validation.load_config", return_value=self._cfg(block_spawns=False)):
                assert check_network_connectivity(tmp_path) == (None, None)


@pytest.mark.usefixtures("researched_launch_issue")
class TestMemoryPressureGate:
    """check_memory_pressure blocks, warns, or clears based on available memory."""

    def setup_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._metrics_cache.clear()

    def test_warns_when_below_warn_threshold(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from sova.runs.validation import check_memory_pressure

        guard = SimpleNamespace(enabled=True, warn_threshold_gb=4.0, block_threshold_gb=1.0)
        cfg = SimpleNamespace(memory_guard=guard)
        mem = SimpleNamespace(available=int(2.5 * 1024**3))

        with (
            patch("sova.runs.validation.load_config", return_value=cfg),
            patch("psutil.virtual_memory", return_value=mem),
        ):
            block, warn = check_memory_pressure(tmp_path)

        assert block is None
        assert warn is not None
        assert "Low memory" in warn

    def test_disabled_skips_check(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from sova.runs.validation import check_memory_pressure

        guard = SimpleNamespace(enabled=False, warn_threshold_gb=4.0, block_threshold_gb=1.0)
        cfg = SimpleNamespace(memory_guard=guard)

        with patch("sova.runs.validation.load_config", return_value=cfg):
            block, warn = check_memory_pressure(tmp_path)

        assert block is None
        assert warn is None

    def test_psutil_failure_is_fail_open(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from sova.runs.validation import check_memory_pressure

        guard = SimpleNamespace(enabled=True, warn_threshold_gb=4.0, block_threshold_gb=1.0)
        cfg = SimpleNamespace(memory_guard=guard)

        with (
            patch("sova.runs.validation.load_config", return_value=cfg),
            patch("psutil.virtual_memory", side_effect=OSError("no psutil")),
        ):
            block, warn = check_memory_pressure(tmp_path)

        assert block is None
        assert warn is None

    async def test_start_command_blocked_by_memory_pressure(self) -> None:
        """start_command returns error when memory is below block threshold."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs import lifecycle as agent_lifecycle

        mem_error = {"error": "Insufficient memory: 0.5 GB available"}

        with (
            patch.object(agent_lifecycle, "get_project_agents") as mock_gpa,
            patch.object(agent_lifecycle, "check_memory_pressure", return_value=(mem_error, None)),
            patch.object(
                agent_lifecycle, "_resolve_command_context", new_callable=AsyncMock, return_value=(None, "42")
            ),
        ):
            from sova.runs.pool import ProjectAgents

            pa = ProjectAgents()
            pa.project_dir = MagicMock()
            mock_gpa.return_value = pa

            result = await agent_lifecycle.start_command("integrate-pr", args={"issue": "42"})

        assert "error" in result
        assert "Insufficient memory" in result["error"]


# ---------------------------------------------------------------------------
# check_memory_pressure
# ---------------------------------------------------------------------------


class TestCheckMemoryPressure:
    def test_fail_open_on_exception(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.runs.validation import check_memory_pressure

        with patch("sova.runs.validation.load_config", side_effect=RuntimeError("boom")):
            block, warn = check_memory_pressure(tmp_path)

        assert block is None
        assert warn is None


# ---------------------------------------------------------------------------
# _get_memory_guard_config and get_system_metrics memory pressure fields
# ---------------------------------------------------------------------------


class TestResourceServiceMemoryPressure:
    def setup_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._metrics_cache.clear()

    def test_get_memory_guard_config_returns_config(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        import sova.monitoring.system_metrics as rs
        from sova.config.models import MemoryGuardConfig, ProjectConfig

        cfg = ProjectConfig(memory_guard=MemoryGuardConfig(enabled=True, warn_threshold_gb=5.0, block_threshold_gb=2.0))

        with (
            patch("sova.monitoring.system_metrics.load_config", return_value=cfg),
            patch("sova.config.context.get_project_dir", return_value=tmp_path),
        ):
            result = rs._get_memory_guard_config()

        assert result is not None
        assert result.warn_threshold_gb == 5.0
        assert result.block_threshold_gb == 2.0

    def test_get_memory_guard_config_returns_none_on_error(self) -> None:
        from unittest.mock import patch

        import sova.monitoring.system_metrics as rs

        with patch("sova.monitoring.system_metrics.load_config", side_effect=RuntimeError("no config")):
            result = rs._get_memory_guard_config()

        assert result is None

    def test_system_metrics_pressure_ok_when_guard_none(self) -> None:
        from unittest.mock import MagicMock, patch

        import sova.monitoring.system_metrics as rs

        mock_mem = MagicMock()
        mock_mem.available = int(1.0 * 1024**3)
        mock_mem.total = int(16.0 * 1024**3)
        mock_mem.percent = 93.75

        with (
            patch("psutil.virtual_memory", return_value=mock_mem),
            patch("psutil.cpu_percent", return_value=50.0),
            patch("psutil.cpu_count", return_value=8),
            patch.object(rs, "_get_memory_guard_config", return_value=None),
            patch.object(rs, "get_project_agents", return_value=MagicMock(agents={}, max_concurrent=3)),
        ):
            result = rs.get_system_metrics()

        assert result["system"]["memory_pressure"] == "ok"
