"""Tests for sova.supervisor.progression: task progression engine."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskAdapter, TaskState
from sova.config.models import ProjectConfig, SupervisorConfig
from sova.git.pr import PRInfo
from sova.supervisor.gates.already_running import check_already_running
from sova.supervisor.gates.budget import check_budget_gate
from sova.supervisor.gates.ci_budget import check_ci_budget_gate
from sova.supervisor.gates.dependency import check_dependency_gate
from sova.supervisor.gates.file_conflict import check_file_overlap_gate
from sova.supervisor.gates.human_involvement import check_human_involvement_gate
from sova.supervisor.gates.memory_pressure import check_memory_pressure_gate
from sova.supervisor.gates.ownership import check_ownership_gate
from sova.supervisor.gates.quota import check_quota_gate
from sova.supervisor.gates.repeated_failure import check_repeated_failures_gate
from sova.supervisor.gates.slots import check_slot_gate, get_alive_count
from sova.supervisor.progression import (
    BlockReason,
    ProgressionAction,
    ProgressionDecision,
    TaskProgressionEngine,
)
from sova.utils.memory import KernelPressure

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _task(
    issue_id: int,
    title: str = "",
    body: str = "",
    state: TaskState = TaskState.BACKLOG,
    milestone: str = "",
    labels: list[str] | None = None,
) -> Task:
    return Task(
        id=str(issue_id),
        title=title or f"Issue #{issue_id}",
        body=body,
        state=state,
        milestone=milestone,
        labels=labels or [],
    )


def _make_engine(
    config: SupervisorConfig | None = None,
    adapter: TaskAdapter | None = None,
    project_overrides: dict | None = None,
    **kwargs: object,
) -> TaskProgressionEngine:
    """Create a TaskProgressionEngine with mock dependencies.

    The engine now takes a full ``ProjectConfig`` snapshot (see #935): the
    ``config`` param still builds the nested ``SupervisorConfig`` exactly as
    before, and ``project_overrides`` sets sibling top-level ProjectConfig
    fields (e.g. ``max_parallel_agents``, ``memory_guard``) that used to be
    supplied via a mocked ``sova.supervisor.progression.load_config``.
    """
    supervisor_cfg = config or SupervisorConfig(**kwargs)
    cfg = ProjectConfig(supervisor=supervisor_cfg, **(project_overrides or {}))
    mock_adapter = adapter or AsyncMock()
    mock_session_factory = MagicMock()
    return TaskProgressionEngine(
        config=cfg,
        adapter=mock_adapter,
        project_dir=Path(tempfile.mkdtemp()),
        session_factory=mock_session_factory,
    )


def _mock_db_session(
    rows: list | None = None,
    scalar: object | None = None,
) -> MagicMock:
    """Build a mock async session factory. Use ``rows`` for queries returning
    lists (``scalars().all()``), ``scalar`` for single-value queries
    (``scalar_one_or_none()``)."""
    mock_result = MagicMock()
    if rows is not None:
        mock_result.scalars.return_value.all.return_value = rows
    if scalar is not None:
        mock_result.scalar_one_or_none.return_value = scalar
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.execute = AsyncMock(return_value=mock_result)
    return MagicMock(return_value=mock_session)


# ---------------------------------------------------------------------------
# ProgressionAction / BlockReason / ProgressionDecision dataclass tests
# ---------------------------------------------------------------------------


class TestDataclasses:
    def test_progression_action_values(self) -> None:
        assert ProgressionAction.SPAWN_TRIAGE == "spawn_triage"
        assert ProgressionAction.SPAWN_RESEARCHER == "spawn_researcher"
        assert ProgressionAction.SPAWN_DEVELOPER == "spawn_developer"
        assert ProgressionAction.SPAWN_INTEGRATE == "spawn_integrate"
        assert ProgressionAction.SPAWN_ADDRESS_REVIEW == "spawn_address_review"
        assert ProgressionAction.WAIT == "wait"
        assert ProgressionAction.BLOCKED == "blocked"
        assert ProgressionAction.SPAWN_REBASE == "spawn_rebase"
        assert ProgressionAction.CHECKPOINT_NEEDED == "checkpoint_needed"
        assert ProgressionAction.RESET_STALE_STATE == "reset_stale_state"

    def test_block_reason_frozen(self) -> None:
        br = BlockReason(gate="dependency", detail="blocked by #10")
        assert br.gate == "dependency"
        assert br.detail == "blocked by #10"
        with pytest.raises(AttributeError):
            br.gate = "other"  # type: ignore[misc]

    def test_progression_decision_defaults(self) -> None:
        d = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.WAIT,
        )
        assert d.issue_number == 42
        assert d.role is None
        assert d.reason == ""
        assert d.blocked_by == ()

    def test_progression_decision_frozen(self) -> None:
        d = ProgressionDecision(issue_number=1, action=ProgressionAction.WAIT)
        with pytest.raises(AttributeError):
            d.issue_number = 2  # type: ignore[misc]

    def test_progression_decision_with_blockers(self) -> None:
        blockers = (
            BlockReason(gate="dependency", detail="blocked by #5"),
            BlockReason(gate="slots", detail="all slots full"),
        )
        d = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.BLOCKED,
            role="developer",
            reason="Blocked: multiple reasons",
            blocked_by=blockers,
        )
        assert len(d.blocked_by) == 2
        assert d.blocked_by[0].gate == "dependency"


# ---------------------------------------------------------------------------
# _determine_transition
# ---------------------------------------------------------------------------


class TestDetermineTransition:
    def test_triaged_auto_research_enabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=True))
        assert engine._determine_transition(TaskState.TRIAGED) == ProgressionAction.SPAWN_RESEARCHER

    def test_triaged_auto_research_disabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=False))
        assert engine._determine_transition(TaskState.TRIAGED) == ProgressionAction.CHECKPOINT_NEEDED

    def test_researched_auto_develop_enabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_develop=True))
        assert engine._determine_transition(TaskState.RESEARCHED) == ProgressionAction.SPAWN_DEVELOPER

    def test_researched_auto_develop_disabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_develop=False))
        assert engine._determine_transition(TaskState.RESEARCHED) == ProgressionAction.CHECKPOINT_NEEDED

    def test_in_review_auto_integrate_enabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        assert engine._determine_transition(TaskState.IN_REVIEW) == ProgressionAction.SPAWN_INTEGRATE

    def test_in_review_auto_integrate_disabled(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=False, auto_address_review=False))
        assert engine._determine_transition(TaskState.IN_REVIEW) == ProgressionAction.CHECKPOINT_NEEDED

    def test_in_review_auto_address_review_only_returns_candidate(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=False, auto_address_review=True))
        assert engine._determine_transition(TaskState.IN_REVIEW) == ProgressionAction.SPAWN_INTEGRATE

    def test_in_review_both_auto_flags_returns_candidate(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_address_review=True))
        assert engine._determine_transition(TaskState.IN_REVIEW) == ProgressionAction.SPAWN_INTEGRATE

    def test_backlog_auto_triage_disabled(self) -> None:
        engine = _make_engine()
        assert engine._determine_transition(TaskState.BACKLOG) == ProgressionAction.CHECKPOINT_NEEDED

    def test_backlog_auto_triage_enabled(self) -> None:
        engine = _make_engine(auto_triage=True)
        assert engine._determine_transition(TaskState.BACKLOG) == ProgressionAction.SPAWN_TRIAGE

    def test_in_progress_returns_reset_stale_state(self) -> None:
        engine = _make_engine()
        assert engine._determine_transition(TaskState.IN_PROGRESS) == ProgressionAction.RESET_STALE_STATE

    def test_done_returns_none(self) -> None:
        engine = _make_engine()
        assert engine._determine_transition(TaskState.DONE) is None

    def test_needs_spec_returns_none(self) -> None:
        engine = _make_engine()
        assert engine._determine_transition(TaskState.NEEDS_SPEC) is None

    def test_needs_spec_is_a_parked_state_the_researcher_does_not_accept(self) -> None:
        """NEEDS_SPEC waits for a human or `sova harden`; neither scheduling nor the researcher picks it up."""
        from sova.roles.researcher import ResearcherRole

        assert TaskState.NEEDS_SPEC not in ResearcherRole.allowed_input_states

    def test_human_only_returns_none(self) -> None:
        engine = _make_engine()
        assert engine._determine_transition(TaskState.HUMAN_ONLY) is None

    def test_all_states_covered(self) -> None:
        """Verify _determine_transition handles every TaskState value."""
        engine = _make_engine(
            SupervisorConfig(
                auto_research=True,
                auto_develop=True,
                auto_integrate=True,
            )
        )
        for state in TaskState:
            result = engine._determine_transition(state)
            assert result is None or isinstance(result, ProgressionAction)


# ---------------------------------------------------------------------------
# _check_dependency_gate
# ---------------------------------------------------------------------------


class TestDependencyGate:
    def test_no_deps_passes(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(1, state=TaskState.TRIAGED)])
        result = check_dependency_gate(1, graph)
        assert result is None

    def test_deps_all_done_passes(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        tasks = [
            _task(1, body="## Dependencies\n- #2\n", state=TaskState.TRIAGED),
            _task(2, state=TaskState.DONE),
        ]
        graph = DependencyGraph(tasks)
        result = check_dependency_gate(1, graph)
        assert result is None

    def test_deps_not_done_blocks(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        tasks = [
            _task(1, body="## Dependencies\n- #2\n", state=TaskState.TRIAGED),
            _task(2, state=TaskState.IN_PROGRESS),
        ]
        graph = DependencyGraph(tasks)
        result = check_dependency_gate(1, graph)
        assert result is not None
        assert result.gate == "dependency"
        assert "#2" in result.detail

    def test_missing_dep_blocks(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        tasks = [
            _task(1, body="## Dependencies\n- #99\n", state=TaskState.TRIAGED),
        ]
        graph = DependencyGraph(tasks)
        result = check_dependency_gate(1, graph)
        assert result is not None
        assert result.gate == "dependency"
        assert "missing" in result.detail.lower()

    def test_epic_dependency_does_not_block(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        tasks = [
            _task(99, state=TaskState.HUMAN_ONLY, labels=["type: epic", "agent:human-only"]),
            _task(1, body="## Dependencies\n- Part of #99\n", state=TaskState.TRIAGED),
        ]
        graph = DependencyGraph(tasks)
        result = check_dependency_gate(1, graph)
        assert result is None

    def test_native_blocker_blocks_until_it_closes(self) -> None:
        """The adapter reports an open blocked_by issue and an open sub-issue alike, as a native blocker."""
        from sova.supervisor.dependency_graph import DependencyGraph

        open_graph = DependencyGraph([_task(1, state=TaskState.TRIAGED), _task(2)], native_blockers={1: {2}})
        closed_graph = DependencyGraph(
            [_task(1, state=TaskState.TRIAGED), _task(2, state=TaskState.DONE)], native_blockers={1: {2}}
        )

        result = check_dependency_gate(1, open_graph)
        assert result is not None
        assert "#2" in result.detail
        assert check_dependency_gate(1, closed_graph) is None

    def test_unverified_relationships_block(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(1, state=TaskState.TRIAGED)], unverified={1})
        result = check_dependency_gate(1, graph)
        assert result is not None
        assert result.gate == "dependency"
        assert "unverified" in result.detail

    def test_an_open_cross_repository_blocker_blocks(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(1, state=TaskState.TRIAGED)], external_blockers={1: {"other/repo#5"}})
        result = check_dependency_gate(1, graph)
        assert result is not None
        assert result.gate == "dependency"
        assert "other/repo#5" in result.detail
        assert check_dependency_gate(1, DependencyGraph([_task(1, state=TaskState.TRIAGED)])) is None


# ---------------------------------------------------------------------------
# _check_quota_gate
# ---------------------------------------------------------------------------


class TestQuotaGate:
    @pytest.mark.asyncio
    async def test_non_developer_action_skips(self) -> None:
        from sova.config.models import CodeRabbitQuotaConfig

        result = await check_quota_gate(
            is_developer=False,
            quota_config=CodeRabbitQuotaConfig(),
            session_factory=MagicMock(),
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_quota_disabled_passes(self) -> None:
        from sova.config.models import CodeRabbitQuotaConfig

        result = await check_quota_gate(
            is_developer=True,
            quota_config=CodeRabbitQuotaConfig(enabled=False),
            session_factory=MagicMock(),
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.coderabbit_quota.get_quota_status")
    async def test_quota_exhausted_blocks(self, mock_quota: AsyncMock) -> None:
        from sova.config.models import CodeRabbitQuotaConfig
        from sova.supervisor.coderabbit_quota import QuotaStatus

        mock_quota.return_value = QuotaStatus(
            enabled=True,
            reviews_in_window=4,
            reviews_per_hour=4,
            can_create_pr=False,
            next_available_minutes=15.0,
            window_minutes=60,
        )
        result = await check_quota_gate(
            is_developer=True,
            quota_config=CodeRabbitQuotaConfig(enabled=True),
            session_factory=_mock_db_session(rows=[]),
        )
        assert result is not None
        assert result.gate == "quota"

    @pytest.mark.asyncio
    @patch("sova.supervisor.coderabbit_quota.get_quota_status")
    async def test_review_count_is_scoped_to_the_repository(self, mock_quota: AsyncMock) -> None:
        """The sync stores reviews under the repo slug, so the count must query that slug, not ""."""
        from sova.config.models import CodeRabbitQuotaConfig
        from sova.supervisor.coderabbit_quota import QuotaStatus

        mock_quota.return_value = QuotaStatus(
            enabled=True,
            reviews_in_window=0,
            reviews_per_hour=4,
            can_create_pr=True,
            next_available_minutes=None,
            window_minutes=60,
        )
        await check_quota_gate(
            is_developer=True,
            quota_config=CodeRabbitQuotaConfig(enabled=True),
            session_factory=_mock_db_session(rows=[]),
            repo="owner/repo",
            github_user="bot",
        )
        kwargs = mock_quota.await_args.kwargs
        assert kwargs["project_slug"] == "owner/repo"
        assert kwargs["repo"] == "owner/repo"


# ---------------------------------------------------------------------------
# _check_already_running
# ---------------------------------------------------------------------------


class TestAlreadyRunning:
    @pytest.mark.asyncio
    async def test_no_runs_passes(self) -> None:
        result = await check_already_running(42, _mock_db_session(rows=[]))
        assert result is None

    @pytest.mark.asyncio
    async def test_alive_process_blocks(self) -> None:
        mock_run = MagicMock(id=1, pid=12345)
        with patch("sova.supervisor.gates.already_running.is_process_alive", return_value=True):
            result = await check_already_running(42, _mock_db_session(rows=[mock_run]))
        assert result is not None
        assert result.gate == "already_running"

    @pytest.mark.asyncio
    async def test_dead_process_passes(self) -> None:
        mock_run = MagicMock(id=1, pid=12345)
        with patch("sova.supervisor.gates.already_running.is_process_alive", return_value=False):
            result = await check_already_running(42, _mock_db_session(rows=[mock_run]))
        assert result is None

    @pytest.mark.asyncio
    async def test_pending_run_blocks(self) -> None:
        """PID-less nonterminal runs (agent starting up) block as active reservations."""
        mock_run = MagicMock(id=7, pid=None)
        result = await check_already_running(42, _mock_db_session(rows=[mock_run]))
        assert result is not None
        assert result.gate == "already_running"
        assert "PID not yet assigned" in result.detail

    @pytest.mark.asyncio
    async def test_awaiting_approval_blocks_unconditionally(self) -> None:
        """awaiting_approval runs block even though the agent process has exited."""
        mock_run = MagicMock(id=9, pid=None, status="awaiting_approval")
        result = await check_already_running(42, _mock_db_session(rows=[mock_run]))
        assert result is not None
        assert result.gate == "already_running"
        assert "awaiting human approval" in result.detail


# ---------------------------------------------------------------------------
# check_already_running: real-DB read consistency regression (#984)
# ---------------------------------------------------------------------------


class TestAlreadyRunningReadConsistency:
    """Regression coverage for #984: a freshly-opened session must observe a
    just-committed terminal status, not a stale pre-commit snapshot.

    Uses a real, file-backed SQLite DB (not the ``sqlite+aiosqlite://`` in-memory
    URL the other integration fixtures use) so the test exercises the same
    engine/connection-pool machinery a running supervisor daemon uses: an
    in-memory DB is served by a single connection and cannot exhibit pool-level
    staleness even if it existed.
    """

    @pytest.fixture
    async def db_engine(self) -> TaskProgressionEngine:
        from sova.db.session import close_db, get_session_factory, init_db

        project_dir = Path(tempfile.mkdtemp())
        await init_db(project_dir)
        sf = await get_session_factory(project_dir)
        engine = _make_engine()
        engine._session_factory = sf
        yield engine
        await close_db()

    @pytest.mark.asyncio
    async def test_freshly_opened_session_sees_committed_terminal_status(
        self, db_engine: TaskProgressionEngine
    ) -> None:
        """finalize via one session, then re-check via a separately-opened one.

        _ALREADY_RUNNING_TERMINAL already excludes "failed" from the WHERE
        clause, so this pins down whether the bug (if real) lives in session/
        connection read consistency rather than the query itself.
        """
        from sqlalchemy import select

        from sova.db.models import TaskRun

        async with db_engine._session_factory() as session:
            async with session.begin():
                session.add(TaskRun(issue_number="467", role="developer", status="in_progress", pid=60646))

        async with db_engine._session_factory() as session:
            async with session.begin():
                result = await session.execute(select(TaskRun).where(TaskRun.issue_number == "467"))
                stored = result.scalar_one()
                stored.status = "failed"

        result = await check_already_running(467, db_engine._session_factory)
        assert result is None


# ---------------------------------------------------------------------------
# _check_slot_gate
# ---------------------------------------------------------------------------


class TestSlotGate:
    @pytest.mark.asyncio
    async def test_slots_available_passes(self) -> None:
        result = await check_slot_gate(_mock_db_session(rows=[]), 3)
        assert result is None

    @pytest.mark.asyncio
    async def test_slots_full_blocks(self) -> None:
        mock_run1, mock_run2 = MagicMock(pid=100), MagicMock(pid=200)
        with patch("sova.supervisor.gates.slots.is_process_alive", return_value=True):
            result = await check_slot_gate(_mock_db_session(rows=[mock_run1, mock_run2]), 2)
        assert result is not None
        assert result.gate == "slots"

    @pytest.mark.asyncio
    async def test_pending_run_counts_as_reservation(self) -> None:
        """PID-less nonterminal runs count as active reservations for slot capacity."""
        result = await check_slot_gate(_mock_db_session(rows=[MagicMock(pid=None)]), 1)
        assert result is not None
        assert result.gate == "slots"


# ---------------------------------------------------------------------------
# _check_budget_gate
# ---------------------------------------------------------------------------


class TestBudgetGate:
    @pytest.mark.asyncio
    @patch("sova.supervisor.gates.budget.check_issue_budget", new_callable=AsyncMock)
    async def test_within_budget_passes(self, mock_budget: AsyncMock) -> None:
        mock_budget.return_value = None
        result = await check_budget_gate(42, Path(tempfile.mkdtemp()))
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.gates.budget.check_issue_budget", new_callable=AsyncMock)
    async def test_over_budget_blocks(self, mock_budget: AsyncMock) -> None:
        mock_budget.return_value = {"error": "Issue #42 exceeded budget ($5.00 / $3.00)"}
        result = await check_budget_gate(42, Path(tempfile.mkdtemp()))
        assert result is not None
        assert result.gate == "budget"
        assert "#42" in result.detail


# ---------------------------------------------------------------------------
# _check_repeated_failures_gate
# ---------------------------------------------------------------------------


class TestRepeatedFailuresGate:
    @pytest.mark.asyncio
    async def test_below_threshold_passes(self) -> None:
        result = await check_repeated_failures_gate(42, 3, _mock_db_session(scalar=2))
        assert result is None

    @pytest.mark.asyncio
    async def test_at_threshold_blocks(self) -> None:
        result = await check_repeated_failures_gate(42, 3, _mock_db_session(scalar=3))
        assert result is not None
        assert result.gate == "repeated_failure"
        assert "42" in result.detail
        assert "3" in result.detail

    @pytest.mark.asyncio
    async def test_zero_disables_gate(self) -> None:
        """max_researcher_failures=0 disables the gate entirely."""
        result = await check_repeated_failures_gate(42, 0, _mock_db_session(scalar=999))
        assert result is None

    @pytest.mark.asyncio
    async def test_db_error_fails_open(self) -> None:
        """DB exceptions are swallowed and the gate passes (fail-open)."""
        bad_session = AsyncMock()
        bad_session.__aenter__ = AsyncMock(return_value=bad_session)
        bad_session.__aexit__ = AsyncMock(return_value=False)
        bad_session.execute = AsyncMock(side_effect=Exception("db error"))
        result = await check_repeated_failures_gate(42, 3, MagicMock(return_value=bad_session))
        assert result is None

    @pytest.mark.asyncio
    async def test_null_count_treated_as_zero(self) -> None:
        """scalar_one_or_none() returning None is treated as 0 failures."""
        result = await check_repeated_failures_gate(42, 3, _mock_db_session(scalar=None))
        assert result is None


# ---------------------------------------------------------------------------
# _check_developer_repeated_failures_gate
# ---------------------------------------------------------------------------


class TestDeveloperRepeatedFailuresGate:
    def _make_session(self, count: int) -> AsyncMock:
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = count
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)
        return mock_session

    @pytest.mark.asyncio
    async def test_below_threshold_passes(self) -> None:
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=3))
        engine._session_factory = MagicMock(return_value=self._make_session(2))
        result = await check_repeated_failures_gate(
            42, engine._config.supervisor.max_developer_failures, engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_at_threshold_blocks(self) -> None:
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=3))
        engine._session_factory = MagicMock(return_value=self._make_session(3))
        result = await check_repeated_failures_gate(
            42, engine._config.supervisor.max_developer_failures, engine._session_factory, role="developer"
        )
        assert result is not None
        assert result.gate == "developer_repeated_failure"
        assert "42" in result.detail
        assert "3" in result.detail

    @pytest.mark.asyncio
    async def test_zero_disables_gate(self) -> None:
        """max_developer_failures=0 disables the gate entirely."""
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=0))
        engine._session_factory = MagicMock(return_value=self._make_session(999))
        result = await check_repeated_failures_gate(
            42, engine._config.supervisor.max_developer_failures, engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_db_error_fails_open(self) -> None:
        """DB exceptions are swallowed and the gate passes (fail-open)."""
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=3))
        bad_session = AsyncMock()
        bad_session.__aenter__ = AsyncMock(return_value=bad_session)
        bad_session.__aexit__ = AsyncMock(return_value=False)
        bad_session.execute = AsyncMock(side_effect=Exception("db error"))
        engine._session_factory = MagicMock(return_value=bad_session)
        result = await check_repeated_failures_gate(
            42, engine._config.supervisor.max_developer_failures, engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_null_count_treated_as_zero(self) -> None:
        """scalar_one_or_none() returning None is treated as 0 failures."""
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=3))
        engine._session_factory = MagicMock(return_value=self._make_session(None))
        result = await check_repeated_failures_gate(
            42, engine._config.supervisor.max_developer_failures, engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_gate_integrated_in_evaluate_task(self) -> None:
        """Test that developer repeated failures gate is called when evaluating RESEARCHED tasks."""
        from sova.adapters.base import TaskState

        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.RESEARCHED)
        adapter.list_tasks = AsyncMock(return_value=[_task(42, state=TaskState.RESEARCHED)])
        engine = _make_engine(adapter=adapter, config=SupervisorConfig(auto_develop=True, max_developer_failures=3))

        # Mock the gate to return a block
        block = BlockReason(gate="developer_repeated_failure", detail="too many failures")
        with patch("sova.supervisor.progression.check_repeated_failures_gate", return_value=block):
            decision = await engine.evaluate_task(42)

        # Verify the gate was called and the action was blocked
        assert decision.action == ProgressionAction.BLOCKED
        assert decision.blocked_by is not None
        assert len(decision.blocked_by) > 0
        assert any(b.gate == "developer_repeated_failure" for b in decision.blocked_by)


# ---------------------------------------------------------------------------
# _check_developer_repeated_failures_gate (integration with real DB)
# ---------------------------------------------------------------------------


class TestDeveloperRepeatedFailuresGateIntegration:
    """Integration tests using real SQLite to verify the SQL subquery logic."""

    @pytest.fixture
    async def db_engine(self, reset_db_rows: None, tmp_path: Path) -> TaskProgressionEngine:
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        engine = _make_engine(config=SupervisorConfig(max_developer_failures=3))
        engine._session_factory = sf
        return engine

    @staticmethod
    def _dev_run(issue: str, status: str, hours_ago: int) -> object:
        from datetime import datetime, timedelta, timezone

        from sova.db.models import TaskRun

        return TaskRun(
            issue_number=issue,
            role="developer",
            status=status,
            started_at=datetime.now(timezone.utc) - timedelta(hours=hours_ago),
        )

    @pytest.mark.asyncio
    async def test_mixed_outcomes_counts_only_after_last_success(self, db_engine: TaskProgressionEngine) -> None:
        """fail, succeed, fail, fail, fail -> 3 failures since last success -> blocks."""
        async with db_engine._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        self._dev_run("42", "failed", 5),
                        self._dev_run("42", "done", 4),
                        self._dev_run("42", "failed", 3),
                        self._dev_run("42", "failed", 2),
                        self._dev_run("42", "failed", 1),
                    ]
                )

        result = await check_repeated_failures_gate(
            42, db_engine._config.supervisor.max_developer_failures, db_engine._session_factory, role="developer"
        )
        assert result is not None
        assert result.gate == "developer_repeated_failure"

    @pytest.mark.asyncio
    async def test_recent_success_resets_count(self, db_engine: TaskProgressionEngine) -> None:
        """fail, fail, fail, succeed -> 0 failures since last success -> passes."""
        async with db_engine._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        self._dev_run("42", "failed", 4),
                        self._dev_run("42", "failed", 3),
                        self._dev_run("42", "failed", 2),
                        self._dev_run("42", "done", 1),
                    ]
                )

        result = await check_repeated_failures_gate(
            42, db_engine._config.supervisor.max_developer_failures, db_engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_no_runs_passes(self, db_engine: TaskProgressionEngine) -> None:
        """No developer runs at all -> passes."""
        result = await check_repeated_failures_gate(
            42, db_engine._config.supervisor.max_developer_failures, db_engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_below_threshold_passes(self, db_engine: TaskProgressionEngine) -> None:
        """2 failures (below threshold of 3) -> passes."""
        async with db_engine._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        self._dev_run("42", "failed", 2),
                        self._dev_run("42", "failed", 1),
                    ]
                )

        result = await check_repeated_failures_gate(
            42, db_engine._config.supervisor.max_developer_failures, db_engine._session_factory, role="developer"
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_other_issue_not_counted(self, db_engine: TaskProgressionEngine) -> None:
        """Failures on a different issue don't affect the count."""
        async with db_engine._session_factory() as session:
            async with session.begin():
                session.add_all(
                    [
                        self._dev_run("99", "failed", 3),
                        self._dev_run("99", "failed", 2),
                        self._dev_run("99", "failed", 1),
                    ]
                )

        result = await check_repeated_failures_gate(
            42, db_engine._config.supervisor.max_developer_failures, db_engine._session_factory, role="developer"
        )
        assert result is None


# ---------------------------------------------------------------------------
# evaluate_task (integration of state machine + gates)
# ---------------------------------------------------------------------------


class TestEvaluateTask:
    @pytest.mark.asyncio
    async def test_backlog_auto_triage_disabled_returns_checkpoint(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.BACKLOG)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.BACKLOG)])
        engine = _make_engine(adapter=adapter)
        decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.CHECKPOINT_NEEDED
        assert decision.issue_number == 1

    @pytest.mark.asyncio
    async def test_backlog_auto_triage_enabled_spawns_triage(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.BACKLOG)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.BACKLOG)])
        engine = _make_engine(adapter=adapter, auto_triage=True)
        decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.SPAWN_TRIAGE
        assert decision.role == "triage"

    @pytest.mark.asyncio
    async def test_triaged_with_auto_research_spawns(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.TRIAGED)])
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True),
            adapter=adapter,
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.SPAWN_RESEARCHER
        assert decision.role == "researcher"

    @pytest.mark.asyncio
    async def test_triaged_blocked_by_dependency(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        tasks = [
            _task(1, body="## Dependencies\n- #2\n", state=TaskState.TRIAGED),
            _task(2, state=TaskState.IN_PROGRESS),
        ]
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, respect_dependencies=True),
            adapter=adapter,
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert any(b.gate == "dependency" for b in decision.blocked_by)

    @pytest.mark.asyncio
    async def test_triaged_dependencies_disabled(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        tasks = [
            _task(1, body="## Dependencies\n- #2\n", state=TaskState.TRIAGED),
            _task(2, state=TaskState.IN_PROGRESS),
        ]
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, respect_dependencies=False),
            adapter=adapter,
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.SPAWN_RESEARCHER

    @pytest.mark.asyncio
    async def test_researched_checkpoint_when_manual(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.RESEARCHED)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.RESEARCHED)])
        engine = _make_engine(
            config=SupervisorConfig(auto_develop=False),
            adapter=adapter,
        )
        decision = await engine.evaluate_task(1)
        # auto_develop=False: a transition is possible but needs human approval
        assert decision.action == ProgressionAction.CHECKPOINT_NEEDED

    @pytest.mark.asyncio
    async def test_adapter_failure_returns_blocked(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(side_effect=Exception("API error"))
        engine = _make_engine(adapter=adapter)
        decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert "Failed to fetch" in decision.reason

    @pytest.mark.asyncio
    async def test_human_only_label_blocks_progression(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.TRIAGED, labels=["agent:human-only"])])
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True),
            adapter=adapter,
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert any(b.gate == "human_involvement" for b in decision.blocked_by)

    @pytest.mark.asyncio
    async def test_interactive_recommended_label_blocks_autonomous(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.RESEARCHED)
        adapter.list_tasks = AsyncMock(
            return_value=[_task(1, state=TaskState.RESEARCHED, labels=["agent:interactive-recommended"])]
        )
        engine = _make_engine(
            config=SupervisorConfig(auto_develop=True),
            adapter=adapter,
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert any(b.gate == "human_involvement" for b in decision.blocked_by)

    @pytest.mark.asyncio
    async def test_human_only_gate_extracts_labels_from_graph_when_none(self) -> None:
        """When task_labels=None, _collect_gate_blockers extracts labels from the graph."""
        from sova.supervisor.dependency_graph import DependencyGraph

        tasks = [_task(1, state=TaskState.TRIAGED, labels=["agent:human-only"])]
        graph = DependencyGraph(tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, respect_dependencies=False),
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            blockers, _ = await engine._collect_gate_blockers(
                1,
                ProgressionAction.SPAWN_RESEARCHER,
                graph,
                task_labels=None,
            )
        assert any(b.gate == "human_involvement" for b in blockers)


# ---------------------------------------------------------------------------
# evaluate_all
# ---------------------------------------------------------------------------


class TestEvaluateAll:
    @pytest.mark.asyncio
    async def test_mixed_states(self) -> None:
        tasks = [
            _task(1, state=TaskState.TRIAGED),
            _task(2, state=TaskState.DONE),
            _task(3, state=TaskState.BACKLOG),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1, 2, 3]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
        ):
            decisions = await engine.evaluate_all()

        # Issue 2 (DONE, no milestone) is excluded from the dependency graph by
        # the active-milestone filter, so the supervisor produces no decision for it.
        assert len(decisions) == 2
        by_issue = {d.issue_number: d for d in decisions}
        assert by_issue[1].action == ProgressionAction.SPAWN_RESEARCHER
        assert by_issue[3].action == ProgressionAction.CHECKPOINT_NEEDED

    @pytest.mark.asyncio
    async def test_active_milestone_filter_branches(self) -> None:
        """Active-milestone filter: DONE issues in active milestones stay; DONE in done-only milestones are excluded."""
        tasks = [
            # M1 is active (issue 10 is TRIAGED), so the DONE sibling (issue 11) stays
            _task(10, state=TaskState.TRIAGED, milestone="M1"),
            _task(11, state=TaskState.DONE, milestone="M1"),
            # M2 has only DONE issues, so issue 12 is excluded
            _task(12, state=TaskState.DONE, milestone="M2"),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[10, 11, 12]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
        ):
            decisions = await engine.evaluate_all()

        # Issue 12 (DONE, M2-only milestone) is filtered out of the graph entirely.
        # Issue 11 (DONE, M1 active) stays in the graph; DONE produces WAIT.
        # Issue 10 (TRIAGED, M1 active) gets SPAWN_RESEARCHER.
        assert len(decisions) == 2
        by_issue = {d.issue_number: d for d in decisions}
        assert by_issue[10].action == ProgressionAction.SPAWN_RESEARCHER
        assert by_issue[11].action == ProgressionAction.WAIT
        assert 12 not in by_issue

    @pytest.mark.asyncio
    async def test_graph_build_failure_returns_empty(self) -> None:
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(side_effect=Exception("Network error"))
        engine = _make_engine(adapter=adapter)
        decisions = await engine.evaluate_all()
        assert decisions == []

    @pytest.mark.asyncio
    async def test_capacity_decremented_across_batch(self) -> None:
        """Verify that evaluate_all decrements slot capacity as decisions are made."""
        tasks = [
            _task(1, state=TaskState.TRIAGED),
            _task(2, state=TaskState.TRIAGED),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1, 2]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 1},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 2
        actionable = [d for d in decisions if d.action == ProgressionAction.SPAWN_RESEARCHER]
        blocked = [d for d in decisions if d.action == ProgressionAction.BLOCKED]
        # Only 1 slot available, so first task passes, second is blocked
        assert len(actionable) == 1
        assert len(blocked) == 1
        assert any(b.gate == "slots" for b in blocked[0].blocked_by)

    @pytest.mark.asyncio
    async def test_quota_does_not_block_researcher(self) -> None:
        """Verify precomputed quota blocker only applies to developer actions."""
        tasks = [
            _task(1, state=TaskState.TRIAGED),  # -> SPAWN_RESEARCHER
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        quota_block = BlockReason(gate="quota", detail="CodeRabbit quota exhausted")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=quota_block),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 1
        # Researcher should NOT be blocked by developer quota
        assert decisions[0].action == ProgressionAction.SPAWN_RESEARCHER


# ---------------------------------------------------------------------------
# execute_decision / execute_decisions
# ---------------------------------------------------------------------------


class TestExecuteDecision:
    @pytest.mark.asyncio
    async def test_wait_skipped(self) -> None:
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=1,
            action=ProgressionAction.WAIT,
            reason="No transition",
        )
        result = await engine.execute_decision(decision)
        assert result["skipped"] is True

    @pytest.mark.asyncio
    async def test_blocked_skipped(self) -> None:
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=1,
            action=ProgressionAction.BLOCKED,
            reason="Dependency gate",
        )
        result = await engine.execute_decision(decision)
        assert result["skipped"] is True

    @pytest.mark.asyncio
    async def test_checkpoint_skipped(self) -> None:
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=1,
            action=ProgressionAction.CHECKPOINT_NEEDED,
            reason="Human approval needed",
        )
        result = await engine.execute_decision(decision)
        assert result["skipped"] is True

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_researcher_calls_start_agent(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 1}
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_RESEARCHER,
            role="researcher",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        mock_start.assert_called_once_with(issue="42", role="researcher", slug="test-project", autonomous=True)
        assert result["run_id"] == 1

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_developer_calls_start_agent(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 2}
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.SPAWN_DEVELOPER,
            role="developer",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        mock_start.assert_called_once_with(issue="10", role="developer", slug="test-project", autonomous=True)
        assert result["run_id"] == 2

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_command", new_callable=AsyncMock)
    async def test_spawn_integrate_needs_pr(self, mock_command: AsyncMock, _slug: MagicMock) -> None:
        """Integrate is a Claude Code command, so it must be spawned via start_command().
        start_agent() would pass role="command:integrate-pr" to `sova run --role`, which
        dispatch() cannot resolve ("Unknown role"), leaving the agent to improvise."""
        mock_command.return_value = {"run_id": 3}
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        decision = ProgressionDecision(
            issue_number=20,
            action=ProgressionAction.SPAWN_INTEGRATE,
            role="command:integrate-pr",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        mock_command.assert_awaited_once_with(
            "integrate-pr", args={"issue": "20", "pr": 55}, slug="test-project", autonomous=True
        )
        assert result["run_id"] == 3

    @pytest.mark.asyncio
    async def test_spawn_integrate_no_pr_errors(self) -> None:
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=None)
        decision = ProgressionDecision(
            issue_number=20,
            action=ProgressionAction.SPAWN_INTEGRATE,
            role="command:integrate-pr",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_execute_decisions_filters_non_actionable(self) -> None:
        engine = _make_engine()
        decisions = [
            ProgressionDecision(issue_number=1, action=ProgressionAction.WAIT),
            ProgressionDecision(issue_number=2, action=ProgressionAction.BLOCKED),
            ProgressionDecision(issue_number=3, action=ProgressionAction.CHECKPOINT_NEEDED),
        ]
        results = await engine.execute_decisions(decisions)
        assert results == []

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value=None)
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_unregistered_startup_project_starts_in_the_default_pool(
        self, mock_start: AsyncMock, _slug: MagicMock
    ) -> None:
        """A single-project server's own project is often never registered: it starts with no slug, not an error."""
        mock_start.return_value = {"run_id": 7}
        engine = _make_engine()
        decision = ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")

        with patch("sova.runs.pool.get_default_project_dir", return_value=engine._project_dir):
            result = await engine.execute_decision(decision)

        assert result == {"run_id": 7}
        assert "slug" not in mock_start.await_args.kwargs

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value=None)
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_unregistered_other_project_is_refused(
        self, mock_start: AsyncMock, _slug: MagicMock, tmp_path: Path
    ) -> None:
        engine = _make_engine()
        decision = ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")

        with patch("sova.runs.pool.get_default_project_dir", return_value=tmp_path / "other"):
            result = await engine.execute_decision(decision)

        assert result == {"error": f"Project path is not registered: {engine._project_dir}"}
        mock_start.assert_not_awaited()


# ---------------------------------------------------------------------------
# SupervisorConfig
# ---------------------------------------------------------------------------


class TestSupervisorConfig:
    def test_defaults(self) -> None:
        cfg = SupervisorConfig()
        assert cfg.enabled is False
        assert cfg.auto_research is False
        assert cfg.auto_develop is False
        assert cfg.auto_address_review is False
        assert cfg.auto_integrate is False
        assert cfg.respect_dependencies is True
        assert cfg.poll_interval_seconds == 120
        assert cfg.max_researcher_failures == 3
        assert cfg.research_lookahead == 2

    def test_custom_values(self) -> None:
        cfg = SupervisorConfig(
            enabled=True,
            auto_research=False,
            auto_develop=True,
            auto_integrate=True,
            poll_interval_seconds=60,
        )
        assert cfg.enabled is True
        assert cfg.auto_research is False
        assert cfg.auto_develop is True
        assert cfg.poll_interval_seconds == 60

    @pytest.mark.parametrize("seconds", [0, 59])
    def test_poll_interval_below_60_is_rejected(self, seconds: int) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SupervisorConfig(poll_interval_seconds=seconds)

    def test_env_prefix(self) -> None:
        assert SupervisorConfig.model_config["env_prefix"] == "SOVA_SUPERVISOR_"


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------


class TestConfigIntegration:
    def test_supervisor_field_on_project_config(self) -> None:
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        assert isinstance(cfg.supervisor, SupervisorConfig)
        assert cfg.supervisor.enabled is False

    def test_supervisor_toml_loading(self, tmp_path: Path) -> None:
        """Verify [supervisor] section is actually loaded from sova.toml."""
        from sova.config.loader import load_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[supervisor]\nenabled = true\nauto_research = false\npoll_interval_seconds = 90\n")
        cfg = load_config(tmp_path)
        assert cfg.supervisor.enabled is True
        assert cfg.supervisor.auto_research is False
        assert cfg.supervisor.poll_interval_seconds == 90

    def test_supervisor_settings_metadata(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS, get_meta

        assert "supervisor" in GROUPS
        assert "supervisor" in GROUP_ORDER

        expected_keys = [
            "supervisor.enabled",
            "supervisor.auto_triage",
            "supervisor.auto_research",
            "supervisor.auto_develop",
            "supervisor.auto_address_review",
            "supervisor.auto_integrate",
            "supervisor.respect_dependencies",
            "supervisor.respect_ownership",
            "supervisor.poll_interval_seconds",
            "supervisor.max_researcher_failures",
        ]
        for key in expected_keys:
            meta = get_meta(key)
            assert meta is not None, f"Missing settings metadata for {key}"
            assert meta.group == "supervisor"


# ---------------------------------------------------------------------------
# MemoryGuardConfig (consolidated from Resources + MemoryGuard)
# ---------------------------------------------------------------------------


class TestMemoryGuardConfig:
    def test_defaults(self) -> None:
        from sova.config.models import MemoryGuardConfig

        cfg = MemoryGuardConfig()
        assert cfg.enabled is True
        assert cfg.block_threshold_gb == 1.5
        assert cfg.warn_threshold_gb == 3.0

    def test_custom_values(self) -> None:
        from sova.config.models import MemoryGuardConfig

        cfg = MemoryGuardConfig(block_threshold_gb=0.5, warn_threshold_gb=1.5)
        assert cfg.block_threshold_gb == 0.5
        assert cfg.warn_threshold_gb == 1.5

    def test_field_on_project_config(self) -> None:
        from sova.config.models import MemoryGuardConfig, ProjectConfig

        cfg = ProjectConfig()
        assert isinstance(cfg.memory_guard, MemoryGuardConfig)

    def test_toml_loading(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[memory_guard]\nblock_threshold_gb = 0.5\nwarn_threshold_gb = 3.0\n")
        cfg = load_config(tmp_path)
        assert cfg.memory_guard.block_threshold_gb == 0.5
        assert cfg.memory_guard.warn_threshold_gb == 3.0

    def test_deprecated_resources_toml_migrates(self, tmp_path: Path) -> None:
        """[resources] section in sova.toml migrates to memory_guard."""
        from sova.config.loader import load_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[resources]\nmemory_block_threshold_gb = 0.5\nmemory_warn_threshold_gb = 3.0\n")
        cfg = load_config(tmp_path)
        assert cfg.memory_guard.block_threshold_gb == 0.5
        assert cfg.memory_guard.warn_threshold_gb == 3.0

    def test_deprecated_resources_does_not_override_memory_guard(self, tmp_path: Path) -> None:
        """[memory_guard] values take priority when both TOML sections exist."""
        from sova.config.loader import load_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text(
            "[memory_guard]\nblock_threshold_gb = 2.0\nwarn_threshold_gb = 4.0\n\n"
            "[resources]\nmemory_block_threshold_gb = 0.5\nmemory_warn_threshold_gb = 1.0\n"
        )
        cfg = load_config(tmp_path)
        assert cfg.memory_guard.block_threshold_gb == 2.0
        assert cfg.memory_guard.warn_threshold_gb == 4.0

    def test_settings_metadata(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS, get_meta

        assert "agent_health" in GROUPS
        assert "agent_health" in GROUP_ORDER

        expected_keys = [
            "memory_guard.enabled",
            "memory_guard.warn_threshold_gb",
            "memory_guard.block_threshold_gb",
        ]
        for key in expected_keys:
            meta = get_meta(key)
            assert meta is not None, f"Missing settings metadata for {key}"
            assert meta.group == "agent_health"

    def test_block_below_warn_validation(self) -> None:
        from sova.config.models import MemoryGuardConfig

        with pytest.raises(ValueError, match="block_threshold_gb"):
            MemoryGuardConfig(block_threshold_gb=5.0, warn_threshold_gb=3.0)


# ---------------------------------------------------------------------------
# _check_memory_pressure_gate
# ---------------------------------------------------------------------------


class TestMemoryPressureGate:
    def test_below_block_threshold_blocks(self) -> None:
        from sova.config.models import MemoryGuardConfig

        mem_mock = MagicMock()
        mem_mock.available = int(0.5 * 1024**3)  # 0.5 GB
        mg = MemoryGuardConfig(block_threshold_gb=1.0, warn_threshold_gb=2.0)
        with patch("psutil.virtual_memory", return_value=mem_mock):
            result = check_memory_pressure_gate(mg)
        assert result is not None
        assert result.gate == "memory"
        assert "0.5" in result.detail

    def test_above_block_threshold_passes(self) -> None:
        from sova.config.models import MemoryGuardConfig

        mem_mock = MagicMock()
        mem_mock.available = int(4.0 * 1024**3)  # 4 GB
        mg = MemoryGuardConfig(block_threshold_gb=1.0, warn_threshold_gb=2.0)
        with patch("psutil.virtual_memory", return_value=mem_mock):
            result = check_memory_pressure_gate(mg)
        assert result is None

    def test_between_warn_and_block_logs_warning(self) -> None:
        from sova.config.models import MemoryGuardConfig

        mem_mock = MagicMock()
        mem_mock.available = int(1.5 * 1024**3)  # 1.5 GB (between 1.0 block and 2.0 warn)
        mg = MemoryGuardConfig(block_threshold_gb=1.0, warn_threshold_gb=2.0)
        with (
            patch("psutil.virtual_memory", return_value=mem_mock),
            patch("sova.supervisor.gates.memory_pressure.log") as mock_log,
        ):
            result = check_memory_pressure_gate(mg)
        assert result is None  # warn does not block
        mock_log.warning.assert_called_once_with(
            "memory_pressure.warn",
            available_gb=round(1.5, 2),
            warn_threshold_gb=2.0,
        )

    @pytest.mark.parametrize("kernel", [KernelPressure.CRITICAL, KernelPressure.WARNING])
    def test_only_critical_system_pressure_blocks_with_memory_to_spare(self, kernel: KernelPressure) -> None:
        from sova.config.models import MemoryGuardConfig

        with patch("sova.utils.memory.read_kernel_pressure", return_value=kernel):
            result = check_memory_pressure_gate(MemoryGuardConfig())
        if kernel is KernelPressure.WARNING:
            assert result is None
        else:
            assert result == BlockReason(gate="memory", detail="The operating system reports critical memory pressure")

    def test_disabled_memory_guard_skips_check(self) -> None:
        """When memory_guard.enabled is False, the gate is skipped entirely."""
        from sova.config.models import MemoryGuardConfig

        mg = MemoryGuardConfig(enabled=False, block_threshold_gb=10.0, warn_threshold_gb=20.0)
        result = check_memory_pressure_gate(mg)
        assert result is None


class TestConnectivityGate:
    @staticmethod
    def _status(*, is_down: bool):
        from sova.supervisor.network_health import ConnectivityStatus

        return ConnectivityStatus(
            is_down=is_down,
            down_for_seconds=75.0 if is_down else 0.0,
            healthy_for_seconds=0.0 if is_down else 300.0,
            consecutive_failures=2 if is_down else 0,
            last_source="probe",
        )

    def test_network_down_blocks(self) -> None:
        from sova.config.models import NetworkGuardConfig
        from sova.supervisor.gates.connectivity import check_connectivity_gate

        with patch("sova.supervisor.network_health.get_connectivity_status", return_value=self._status(is_down=True)):
            result = check_connectivity_gate(NetworkGuardConfig())
        assert result is not None
        assert result.gate == "connectivity"
        assert "75s" in result.detail

    def test_network_up_passes(self) -> None:
        from sova.config.models import NetworkGuardConfig
        from sova.supervisor.gates.connectivity import check_connectivity_gate

        with patch("sova.supervisor.network_health.get_connectivity_status", return_value=self._status(is_down=False)):
            result = check_connectivity_gate(NetworkGuardConfig())
        assert result is None

    def test_disabled_guard_skips_check(self) -> None:
        from sova.config.models import NetworkGuardConfig
        from sova.supervisor.gates.connectivity import check_connectivity_gate

        with patch("sova.supervisor.network_health.get_connectivity_status", return_value=self._status(is_down=True)):
            assert check_connectivity_gate(NetworkGuardConfig(enabled=False)) is None
            assert check_connectivity_gate(NetworkGuardConfig(block_spawns=False)) is None

    def test_unevaluable_gate_fails_open(self) -> None:
        from sova.config.models import NetworkGuardConfig
        from sova.supervisor.gates.connectivity import check_connectivity_gate

        with patch("sova.supervisor.network_health.get_connectivity_status", side_effect=RuntimeError("boom")):
            assert check_connectivity_gate(NetworkGuardConfig()) is None

    def test_psutil_exception_fails_open(self) -> None:
        """Any exception during the check fails open."""
        from sova.config.models import MemoryGuardConfig

        with patch("psutil.virtual_memory", side_effect=RuntimeError("fake error")):
            result = check_memory_pressure_gate(MemoryGuardConfig())
        assert result is None

    def test_missing_memory_guard_attr_fails_open(self) -> None:
        """When memory_guard has unexpected attributes, the gate fails open."""
        cfg_mock = MagicMock(spec=[])  # spec=[] means no attributes at all
        result = check_memory_pressure_gate(cfg_mock)
        assert result is None

    @pytest.mark.asyncio
    async def test_memory_gate_integrated_in_evaluate_task(self) -> None:
        """Verify that evaluate_task calls _check_memory_pressure_gate on demand."""
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        adapter.list_tasks = AsyncMock(return_value=[_task(1, state=TaskState.TRIAGED)])
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True),
            adapter=adapter,
        )
        memory_block = BlockReason(gate="memory", detail="Low memory")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=memory_block),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert any(b.gate == "memory" for b in decision.blocked_by)

    @pytest.mark.asyncio
    async def test_memory_gate_integrated_in_evaluate_all(self) -> None:
        """Verify that memory pressure blocks all tasks and is precomputed once per cycle."""
        from sova.config.models import MemoryGuardConfig

        tasks = [_task(i, state=TaskState.TRIAGED) for i in range(1, 4)]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1, 2, 3]),
            adapter=adapter,
            project_overrides={
                "max_parallel_agents": 5,
                "memory_guard": MemoryGuardConfig(block_threshold_gb=2.0, warn_threshold_gb=4.0),
            },
        )
        memory_block = BlockReason(
            gate="memory",
            detail="System memory pressure: 1.00 GB available < 2.00 GB threshold",
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=memory_block) as mock_mem_gate,
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 3
        for d in decisions:
            assert d.action == ProgressionAction.BLOCKED
            assert any(b.gate == "memory" for b in d.blocked_by)
        # Precomputed once per cycle, not per task
        assert mock_mem_gate.call_count == 1


class TestStaleCommandCopyDoesNotBlockProgression:
    """Issue #1516: a stale installed recipe no longer stops the supervisor; start_command() runs the current one."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("candidate", [ProgressionAction.SPAWN_ADDRESS_PR, ProgressionAction.SPAWN_INTEGRATE])
    async def test_command_actions_are_not_blocked_by_a_stale_copy(self, candidate: ProgressionAction) -> None:
        from sova.commands.staleness import StaleCopy, StaleReason
        from sova.supervisor.dependency_graph import DependencyGraph

        engine = _make_engine(SupervisorConfig(respect_ownership=False))
        stale = StaleCopy(StaleReason.OUTDATED, customized=False)
        with (
            patch("sova.commands.staleness.find_stale_command", return_value=stale) as mock_find,
            patch("sova.supervisor.progression.check_review_completed_gate", new_callable=AsyncMock, return_value=None),
        ):
            blockers, _pr = await engine._collect_gate_blockers(
                42,
                candidate,
                DependencyGraph({}),
                precomputed_memory=None,
                precomputed_quota=None,
                precomputed_slots=None,
            )
        mock_find.assert_not_called()
        assert not [b for b in blockers if "stale" in b.gate]


# ---------------------------------------------------------------------------
# Exception paths (fail-open)
# ---------------------------------------------------------------------------


class TestExceptionPaths:
    @pytest.mark.asyncio
    async def test_quota_gate_exception_fails_open(self) -> None:
        from sova.config.models import CodeRabbitQuotaConfig

        with patch("sova.supervisor.coderabbit_quota.get_quota_status", side_effect=RuntimeError("boom")):
            result = await check_quota_gate(
                is_developer=True,
                quota_config=CodeRabbitQuotaConfig(enabled=True),
                session_factory=MagicMock(),
            )
        assert result is None

    @pytest.mark.asyncio
    async def test_get_alive_count_exception_returns_none(self) -> None:
        """A failed query must be distinguishable from a confirmed zero count.

        get_alive_count returns None on failure; callers each pick their own
        fail-open policy instead of a failed query masquerading as an idle fleet.
        """
        mock_session_factory = MagicMock(side_effect=RuntimeError("db down"))
        result = await get_alive_count(mock_session_factory)
        assert result is None

    @pytest.mark.asyncio
    async def test_slot_gate_exception_fails_open(self) -> None:
        with (
            patch(
                "sova.supervisor.gates.slots.get_alive_count",
                new_callable=AsyncMock,
                side_effect=RuntimeError("db down"),
            ),
        ):
            result = await check_slot_gate(MagicMock(), 3)
        assert result is None

    @pytest.mark.asyncio
    async def test_slot_gate_unavailable_count_fails_open(self) -> None:
        """A real (unmocked) failed query surfaces as None, not a raised exception.

        check_slot_gate must not block just because occupancy is unknown.
        """
        mock_session_factory = MagicMock(side_effect=RuntimeError("db down"))
        result = await check_slot_gate(mock_session_factory, 3)
        assert result is None

    @pytest.mark.asyncio
    async def test_budget_gate_exception_fails_open(self) -> None:
        with patch(
            "sova.supervisor.gates.budget.check_issue_budget",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ):
            result = await check_budget_gate(42, Path(tempfile.mkdtemp()))
        assert result is None

    @pytest.mark.asyncio
    async def test_already_running_exception_fails_open(self) -> None:
        mock_session_factory = MagicMock(side_effect=RuntimeError("db down"))
        result = await check_already_running(42, mock_session_factory)
        assert result is None


# ---------------------------------------------------------------------------
# get_alive_count happy paths (standalone function in gates/slots.py)
# ---------------------------------------------------------------------------


class TestGetAliveCount:
    @pytest.mark.asyncio
    async def test_counts_pending_run_without_pid(self) -> None:
        result = await get_alive_count(_mock_db_session(rows=[MagicMock(pid=None)]))
        assert result == 1

    @pytest.mark.asyncio
    async def test_counts_alive_process(self) -> None:
        with patch("sova.supervisor.gates.slots.is_process_alive", return_value=True):
            result = await get_alive_count(_mock_db_session(rows=[MagicMock(pid=12345)]))
        assert result == 1

    @pytest.mark.asyncio
    async def test_skips_dead_process(self) -> None:
        with patch("sova.supervisor.gates.slots.is_process_alive", return_value=False):
            result = await get_alive_count(_mock_db_session(rows=[MagicMock(pid=99999)]))
        assert result == 0

    @pytest.mark.asyncio
    async def test_mixed_pending_alive_dead(self) -> None:
        pending_run = MagicMock(pid=None)
        alive_run = MagicMock(pid=100)
        dead_run = MagicMock(pid=200)
        with patch("sova.supervisor.gates.slots.is_process_alive", side_effect=lambda pid: pid == 100):
            result = await get_alive_count(_mock_db_session(rows=[pending_run, alive_run, dead_run]))
        assert result == 2

    @pytest.mark.asyncio
    async def test_returns_zero_for_no_active_runs(self) -> None:
        result = await get_alive_count(_mock_db_session(rows=[]))
        assert result == 0


# ---------------------------------------------------------------------------
# get_alive_count: TASK_RUN_TERMINAL exclusion (integration with real DB)
# ---------------------------------------------------------------------------


class TestGetAliveCountIntegration:
    """Integration tests using real SQLite to verify the TASK_RUN_TERMINAL SQL filter.

    The mocked-session tests above only exercise the Python-side PID liveness
    check on rows already returned by the query; they cannot verify that a
    row is excluded by the query's WHERE clause in the first place.
    """

    @pytest.fixture
    async def session_factory(self, reset_db_rows: None, tmp_path: Path):
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        sf = await get_session_factory(project_dir)
        return sf

    @pytest.mark.asyncio
    async def test_dead_pid_awaiting_approval_run_not_counted(self, session_factory) -> None:
        """Regression test for #935: a dead-PID awaiting_approval run must not
        consume an agent slot. awaiting_approval is a deliberate paused state
        (the researcher wrote a spec and exited by design) and is already a
        member of TASK_RUN_TERMINAL, so get_alive_count()'s query excludes it
        outright: it never reaches the Python-side PID liveness check.
        """
        from sova.db.models import TaskRun

        async with session_factory() as session:
            async with session.begin():
                session.add(
                    TaskRun(
                        issue_number="126",
                        role="researcher",
                        status="awaiting_approval",
                        pid=999999,
                    )
                )

        with patch("sova.supervisor.gates.slots.is_process_alive", return_value=False) as mock_alive:
            result = await get_alive_count(session_factory)

        assert result == 0
        mock_alive.assert_not_called()

    @pytest.mark.asyncio
    async def test_dead_pid_running_run_excluded_via_liveness_check(self, session_factory) -> None:
        """Contrast case: a non-terminal status (running) is not excluded by
        the query, so a dead PID must be caught by the liveness check instead."""
        from sova.db.models import TaskRun

        async with session_factory() as session:
            async with session.begin():
                session.add(
                    TaskRun(
                        issue_number="127",
                        role="developer",
                        status="running",
                        pid=999998,
                    )
                )

        with patch("sova.supervisor.gates.slots.is_process_alive", return_value=False) as mock_alive:
            result = await get_alive_count(session_factory)

        assert result == 0
        mock_alive.assert_called_once_with(999998)


# ---------------------------------------------------------------------------
# _find_pr_for_issue
# ---------------------------------------------------------------------------


class TestFindPRForIssue:
    @pytest.mark.asyncio
    @patch("sova.git.pr.find_pr_for_issue", new_callable=AsyncMock)
    async def test_finds_pr(self, mock_find: AsyncMock) -> None:
        mock_pr = PRInfo(number=55, url="")
        mock_find.return_value = mock_pr
        engine = _make_engine()
        result = await engine._find_pr_for_issue(42)
        assert result is not None
        assert result.number == 55

    @pytest.mark.asyncio
    @patch("sova.git.pr.find_pr_for_issue", new_callable=AsyncMock)
    async def test_no_pr_found(self, mock_find: AsyncMock) -> None:
        mock_find.return_value = None
        engine = _make_engine()
        result = await engine._find_pr_for_issue(42)
        assert result is None

    @pytest.mark.asyncio
    async def test_no_github_repo(self) -> None:
        adapter = AsyncMock()
        adapter.repo = ""
        engine = _make_engine(adapter=adapter)
        result = await engine._find_pr_for_issue(42)
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.git.pr.find_pr_for_issue", new_callable=AsyncMock, side_effect=RuntimeError("config error"))
    async def test_exception_returns_none(self, mock_find: AsyncMock) -> None:
        engine = _make_engine()
        result = await engine._find_pr_for_issue(42)
        assert result is None


# ---------------------------------------------------------------------------
# evaluate_all: edge cases
# ---------------------------------------------------------------------------


class TestEvaluateAllCheckpoint:
    @pytest.mark.asyncio
    async def test_checkpoint_needed_via_evaluate_all(self) -> None:
        """CHECKPOINT_NEEDED state is returned when automation is disabled, via evaluate_all."""
        tasks = [_task(1, state=TaskState.RESEARCHED)]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_develop=False, task_queue=[1]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with (
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 1
        assert decisions[0].action == ProgressionAction.CHECKPOINT_NEEDED


class TestEvaluateAllEdgeCases:
    @pytest.mark.asyncio
    async def test_none_task_in_graph_skipped(self) -> None:
        """Tasks missing from the graph (None) are silently skipped."""
        tasks = [_task(1, state=TaskState.TRIAGED)]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
        ):
            decisions = await engine.evaluate_all()

        # Should process only the valid task
        assert len(decisions) == 1

    @pytest.mark.asyncio
    async def test_slots_full_from_alive_count(self) -> None:
        """When alive_count >= max_parallel_agents, global_slots blocks."""
        tasks = [_task(1, state=TaskState.TRIAGED)]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 1},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=2),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 1
        assert decisions[0].action == ProgressionAction.BLOCKED
        assert any(b.gate == "slots" for b in decisions[0].blocked_by)

    @pytest.mark.asyncio
    async def test_developer_decrements_quota(self) -> None:
        """SPAWN_DEVELOPER decisions set remaining_quota=False, blocking subsequent developers."""
        tasks = [
            _task(1, state=TaskState.RESEARCHED),
            _task(2, state=TaskState.RESEARCHED),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_develop=True, task_queue=[1, 2]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_dependency_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
        ):
            decisions = await engine.evaluate_all()

        assert len(decisions) == 2
        developers = [d for d in decisions if d.action == ProgressionAction.SPAWN_DEVELOPER]
        blocked = [d for d in decisions if d.action == ProgressionAction.BLOCKED]
        # First spawns, second blocked by quota
        assert len(developers) == 1
        assert len(blocked) == 1
        assert any(b.gate == "quota" for b in blocked[0].blocked_by)


# ---------------------------------------------------------------------------
# evaluate_all: task queue filtering
# ---------------------------------------------------------------------------


def _bypass_all_gates():
    """Context manager that patches all gate checks to pass via module-level patches."""
    from contextlib import ExitStack

    _PROG = "sova.supervisor.progression"
    stack = ExitStack()
    for gate, is_async, rv in [
        ("check_already_running", True, None),
        ("check_dependency_gate", False, None),
        ("check_quota_gate", True, None),
        ("check_slot_gate", True, None),
        ("check_budget_gate", True, None),
        ("check_ownership_gate", True, (None, None)),
        ("get_alive_count", True, 0),
        ("check_memory_pressure_gate", False, None),
    ]:
        kwargs: dict = {"return_value": rv}
        if is_async:
            kwargs["new_callable"] = AsyncMock
        stack.enter_context(patch(f"{_PROG}.{gate}", **kwargs))
    return stack


class TestEvaluateAllTaskQueue:
    @pytest.mark.asyncio
    async def test_task_queue_filters_to_queued_issues(self) -> None:
        """When task_queue is set, only queued issues are evaluated."""
        tasks = [
            _task(1, state=TaskState.TRIAGED),
            _task(2, state=TaskState.TRIAGED),
            _task(3, state=TaskState.BACKLOG),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1, 3]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with _bypass_all_gates():
            decisions = await engine.evaluate_all()

        # Only issues 1 and 3 should be evaluated (issue 2 is not in the queue)
        issue_numbers = {d.issue_number for d in decisions}
        assert issue_numbers == {1, 3}
        assert len(decisions) == 2

    @pytest.mark.asyncio
    async def test_task_queue_preserves_order(self) -> None:
        """Queue order is preserved in evaluation."""
        tasks = [
            _task(1, state=TaskState.TRIAGED),
            _task(3, state=TaskState.TRIAGED),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[3, 1]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with _bypass_all_gates():
            decisions = await engine.evaluate_all()

        assert decisions[0].issue_number == 3
        assert decisions[1].issue_number == 1

    @pytest.mark.asyncio
    async def test_task_queue_skips_unknown_issues(self) -> None:
        """Queue items not in the graph are silently skipped."""
        tasks = [_task(1, state=TaskState.TRIAGED)]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[1, 999]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with _bypass_all_gates():
            decisions = await engine.evaluate_all()

        # Only issue 1 exists in the graph, 999 is silently skipped
        assert len(decisions) == 1
        assert decisions[0].issue_number == 1

    @pytest.mark.asyncio
    async def test_empty_queue_evaluates_nothing(self) -> None:
        """Empty queue means evaluate nothing (exclusive filter)."""
        tasks = [
            _task(1, state=TaskState.TRIAGED),
            _task(2, state=TaskState.BACKLOG),
        ]
        adapter = AsyncMock()
        adapter.list_tasks = AsyncMock(return_value=tasks)
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True, task_queue=[]),
            adapter=adapter,
            project_overrides={"max_parallel_agents": 5},
        )
        with _bypass_all_gates():
            decisions = await engine.evaluate_all()

        assert len(decisions) == 0


# ---------------------------------------------------------------------------
# execute_decisions: actually calling execute_decision
# ---------------------------------------------------------------------------


class TestExecuteDecisionsRuns:
    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_execute_decisions_calls_actionable(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 1}
        engine = _make_engine()
        decisions = [
            ProgressionDecision(issue_number=1, action=ProgressionAction.WAIT),
            ProgressionDecision(
                issue_number=2,
                action=ProgressionAction.SPAWN_RESEARCHER,
                role="researcher",
                reason="Ready",
            ),
        ]
        results = await engine.execute_decisions(decisions)
        assert len(results) == 1
        assert results[0]["run_id"] == 1


# ---------------------------------------------------------------------------
# execute_decision: no role mapping
# ---------------------------------------------------------------------------


class TestExecuteDecisionNoRole:
    @pytest.mark.asyncio
    async def test_no_role_mapping_returns_error(self) -> None:
        engine = _make_engine()
        # Use a valid action but override role mapping to return None
        decision = ProgressionDecision(
            issue_number=1,
            action=ProgressionAction.SPAWN_RESEARCHER,
            role=None,
            reason="Ready",
        )
        with patch("sova.supervisor.progression._ACTION_TO_ROLE", {}):
            result = await engine.execute_decision(decision)
        assert "error" in result


# ---------------------------------------------------------------------------
# evaluate_task: graph build failure
# ---------------------------------------------------------------------------


class TestEvaluateTaskGraphFailure:
    @pytest.mark.asyncio
    async def test_graph_build_exception_returns_blocked(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.TRIAGED)
        adapter.list_tasks = AsyncMock(side_effect=Exception("API error"))
        engine = _make_engine(
            config=SupervisorConfig(auto_research=True),
            adapter=adapter,
        )
        decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.BLOCKED
        assert "dependency graph" in decision.reason.lower()


# ---------------------------------------------------------------------------
# _resolve_global_gates (new helper method)
# ---------------------------------------------------------------------------


class TestResolveGlobalGates:
    @pytest.mark.asyncio
    async def test_precomputed_quota_for_developer(self) -> None:
        """Precomputed quota blocker is used when candidate is SPAWN_DEVELOPER."""
        engine = _make_engine()
        quota_block = BlockReason(gate="quota", detail="exhausted")
        blocks = await engine._resolve_global_gates(
            ProgressionAction.SPAWN_DEVELOPER,
            precomputed_quota=quota_block,
            precomputed_slots=None,
            precomputed_memory=None,
        )
        assert len(blocks) == 1
        assert blocks[0].gate == "quota"

    @pytest.mark.asyncio
    async def test_precomputed_quota_ignored_for_non_developer(self) -> None:
        """Precomputed quota blocker is ignored for non-developer actions."""
        engine = _make_engine()
        quota_block = BlockReason(gate="quota", detail="exhausted")
        blocks = await engine._resolve_global_gates(
            ProgressionAction.SPAWN_RESEARCHER,
            precomputed_quota=quota_block,
            precomputed_slots=None,
            precomputed_memory=None,
        )
        assert len(blocks) == 0

    @pytest.mark.asyncio
    async def test_on_demand_quota_gate(self) -> None:
        """When quota is _NOT_COMPUTED, it is computed on demand."""
        from sova.supervisor.progression import _NOT_COMPUTED

        engine = _make_engine()
        with patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None) as mock_q:
            blocks = await engine._resolve_global_gates(
                ProgressionAction.SPAWN_DEVELOPER,
                precomputed_quota=_NOT_COMPUTED,
                precomputed_slots=None,
                precomputed_memory=None,
            )
        mock_q.assert_called_once()
        assert len(blocks) == 0

    @pytest.mark.asyncio
    async def test_all_precomputed_blocks_collected(self) -> None:
        """All three global gates can block simultaneously."""
        engine = _make_engine()
        blocks = await engine._resolve_global_gates(
            ProgressionAction.SPAWN_DEVELOPER,
            precomputed_quota=BlockReason(gate="quota", detail="q"),
            precomputed_slots=BlockReason(gate="slots", detail="s"),
            precomputed_memory=BlockReason(gate="memory", detail="m"),
        )
        assert len(blocks) == 3
        gates = {b.gate for b in blocks}
        assert gates == {"quota", "slots", "memory"}

    @pytest.mark.asyncio
    async def test_precomputed_ci_budget_blocks_developer(self) -> None:
        """Precomputed CI budget blocker is used when candidate is SPAWN_DEVELOPER."""
        engine = _make_engine()
        ci_block = BlockReason(gate="ci_budget", detail="30 remaining < 50 threshold")
        blocks = await engine._resolve_global_gates(
            ProgressionAction.SPAWN_DEVELOPER,
            precomputed_quota=None,
            precomputed_slots=None,
            precomputed_memory=None,
            precomputed_ci_budget=ci_block,
        )
        assert len(blocks) == 1
        assert blocks[0].gate == "ci_budget"

    @pytest.mark.asyncio
    async def test_precomputed_ci_budget_ignored_for_researcher(self) -> None:
        """Precomputed CI budget blocker is ignored for non-developer actions."""
        engine = _make_engine()
        ci_block = BlockReason(gate="ci_budget", detail="30 remaining < 50 threshold")
        blocks = await engine._resolve_global_gates(
            ProgressionAction.SPAWN_RESEARCHER,
            precomputed_quota=None,
            precomputed_slots=None,
            precomputed_memory=None,
            precomputed_ci_budget=ci_block,
        )
        assert len(blocks) == 0

    @pytest.mark.asyncio
    async def test_on_demand_ci_budget_gate_for_developer(self) -> None:
        """When ci_budget is _NOT_COMPUTED and candidate is SPAWN_DEVELOPER, computed on demand."""
        from sova.supervisor.progression import _NOT_COMPUTED

        engine = _make_engine()
        ci_block = BlockReason(gate="ci_budget", detail="low minutes")
        with patch(
            "sova.supervisor.progression.check_ci_budget_gate",
            new_callable=AsyncMock,
            return_value=ci_block,
        ) as mock_cb:
            blocks = await engine._resolve_global_gates(
                ProgressionAction.SPAWN_DEVELOPER,
                precomputed_quota=None,
                precomputed_slots=None,
                precomputed_memory=None,
                precomputed_ci_budget=_NOT_COMPUTED,
            )
        mock_cb.assert_called_once()
        assert len(blocks) == 1
        assert blocks[0].gate == "ci_budget"

    @pytest.mark.asyncio
    async def test_on_demand_ci_budget_gate_skipped_for_researcher(self) -> None:
        """When ci_budget is _NOT_COMPUTED and candidate is SPAWN_RESEARCHER, gate returns None."""
        from sova.supervisor.progression import _NOT_COMPUTED

        engine = _make_engine()
        with patch(
            "sova.supervisor.progression.check_ci_budget_gate",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_cb:
            blocks = await engine._resolve_global_gates(
                ProgressionAction.SPAWN_RESEARCHER,
                precomputed_quota=None,
                precomputed_slots=None,
                precomputed_memory=None,
                precomputed_ci_budget=_NOT_COMPUTED,
            )
        mock_cb.assert_called_once()
        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["is_developer"] is False
        assert len(blocks) == 0


# ---------------------------------------------------------------------------
# _check_file_overlap_gate
# ---------------------------------------------------------------------------


class TestFileOverlapGate:
    @pytest.mark.asyncio
    async def test_gate_disabled_skips(self) -> None:
        """Verify file_overlap_gate=False prevents _check_file_overlap_gate from running."""
        engine = _make_engine(SupervisorConfig(file_overlap_gate=False, respect_ownership=False))
        from sova.supervisor.dependency_graph import DependencyGraph
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet("10", 1, None, "feat/issue-10", frozenset(["sova/core/foo.py"]))
        with patch("sova.supervisor.progression.check_file_overlap_gate", wraps=check_file_overlap_gate) as mock_gate:
            blockers, _pr = await engine._collect_gate_blockers(
                42,
                ProgressionAction.SPAWN_DEVELOPER,
                DependencyGraph({}),
                precomputed_memory=None,
                precomputed_quota=None,
                precomputed_slots=None,
                precomputed_file_sets=[bfs],
                task_labels=["area:core"],
                task_body="",
            )
            mock_gate.assert_not_called()
            assert len(blockers) == 0

    def test_no_candidate_files_passes(self) -> None:
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet("10", 1, None, "feat/issue-10", frozenset(["sova/core/foo.py"]))
        result = check_file_overlap_gate(42, [bfs], [], "", 0.0)
        assert result is None

    def test_overlap_detected_blocks(self) -> None:
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet("10", 1, None, "feat/issue-10", frozenset(["sova/core/foo.py"]))
        result = check_file_overlap_gate(42, [bfs], ["area:core"], "", 0.0)
        assert result is not None
        assert result.gate == "file_overlap"
        assert "#10" in result.detail

    def test_self_overlap_filtered(self) -> None:
        """A task's own prior branch should not block itself."""
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet("42", 1, None, "feat/issue-42", frozenset(["sova/core/foo.py"]))
        result = check_file_overlap_gate(42, [bfs], ["area:core"], "", 0.0)
        assert result is None

    def test_no_overlap_passes(self) -> None:
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet("10", 1, None, "feat/issue-10", frozenset(["sova/dashboard/app.py"]))
        result = check_file_overlap_gate(42, [bfs], ["area:cli"], "", 0.0)
        assert result is None

    def test_multiple_overlapping_branches_reported(self) -> None:
        from sova.supervisor.file_overlap import BranchFileSet

        bfs1 = BranchFileSet("10", 1, None, "feat/issue-10", frozenset(["sova/core/foo.py"]))
        bfs2 = BranchFileSet("20", 2, None, "feat/issue-20", frozenset(["sova/core/bar.py"]))
        result = check_file_overlap_gate(42, [bfs1, bfs2], ["area:core"], "", 0.0)
        assert result is not None
        assert "#10" in result.detail
        assert "#20" in result.detail

    def test_body_file_paths_used(self) -> None:
        from sova.supervisor.file_overlap import BranchFileSet

        bfs = BranchFileSet(
            "10",
            1,
            None,
            "feat/issue-10",
            frozenset(["sova/supervisor/progression.py"]),
        )
        result = check_file_overlap_gate(
            42,
            [bfs],
            [],
            "Fix `sova/supervisor/progression.py`",
            0.0,
        )
        assert result is not None
        assert result.gate == "file_overlap"

    def test_exception_fails_open(self) -> None:
        with patch(
            "sova.supervisor.gates.file_conflict.predict_candidate_files",
            side_effect=RuntimeError("boom"),
        ):
            result = check_file_overlap_gate(42, [], ["area:core"], "", 0.0)
            assert result is None

    def test_empty_branch_file_set_no_block(self) -> None:
        result = check_file_overlap_gate(42, [], ["area:core"], "", 0.0)
        assert result is None


# ---------------------------------------------------------------------------
# SPAWN_REBASE action
# ---------------------------------------------------------------------------


class TestSpawnRebaseAction:
    def test_spawn_rebase_value(self) -> None:
        assert ProgressionAction.SPAWN_REBASE == "spawn_rebase"

    def test_auto_rebase_config_default_false(self) -> None:
        cfg = SupervisorConfig()
        assert cfg.auto_rebase is False


# ---------------------------------------------------------------------------
# Auto-rebase in _evaluate_single
# ---------------------------------------------------------------------------


class TestAutoRebase:
    """Auto-rebase is reached only through resolve_next_action()'s "conflicting"
    rule now that the dedicated merge-conflict gate is gone (#1111): no gate emits
    a ``gate="conflict"`` BlockReason any more, so _evaluate_single() has no
    conflict-specific branch and SPAWN_REBASE arrives as a normal refined candidate.
    Both auto_rebase directions of the resolver mapping itself are covered by
    TestRefineInReviewAction.
    """

    @pytest.mark.asyncio
    async def test_refined_rebase_candidate_returns_spawn_rebase(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_rebase=True))
        with (
            patch.object(
                engine,
                "_refine_in_review_action",
                new_callable=AsyncMock,
                return_value=(ProgressionAction.SPAWN_REBASE, PRInfo(number=55, url="")),
            ),
            patch.object(engine, "_collect_gate_blockers", new_callable=AsyncMock, return_value=([], None)),
        ):
            decision = await engine._evaluate_single(
                42,
                TaskState.IN_REVIEW,
                MagicMock(),
            )
        assert decision.action == ProgressionAction.SPAWN_REBASE
        assert decision.issue_number == 42
        assert decision.pr_number == 55

    @pytest.mark.asyncio
    async def test_stale_already_running_wait_self_heals_to_spawn_rebase(self) -> None:
        """A stale already_running false-positive on one poll must not prevent a
        later poll for the same issue (once the gate correctly reports the agent
        gone) from reaching SPAWN_REBASE (#984).

        Each _evaluate_single() call is independent and stateless: nothing carries
        a prior poll's stale WAIT forward, so the very next poll for the same
        issue re-checks the gate from scratch and proceeds once it clears.
        """
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_rebase=True))

        with patch(
            "sova.supervisor.progression.check_already_running",
            new_callable=AsyncMock,
            return_value=BlockReason(
                gate="already_running", detail="Agent already running for #42 (run 1208, PID 60646)"
            ),
        ):
            decision_1 = await engine._evaluate_single(42, TaskState.IN_PROGRESS, MagicMock())
        assert decision_1.action == ProgressionAction.WAIT
        assert "Agent still active for IN_PROGRESS #42" in decision_1.reason

        with (
            patch.object(
                engine,
                "_refine_in_review_action",
                new_callable=AsyncMock,
                return_value=(ProgressionAction.SPAWN_REBASE, PRInfo(number=548, url="")),
            ),
            patch.object(engine, "_collect_gate_blockers", new_callable=AsyncMock, return_value=([], None)),
        ):
            decision_2 = await engine._evaluate_single(42, TaskState.IN_REVIEW, MagicMock())

        assert decision_2.action == ProgressionAction.SPAWN_REBASE
        assert decision_2.issue_number == 42

    @pytest.mark.asyncio
    async def test_rebase_candidate_is_still_gate_checked(self) -> None:
        """SPAWN_REBASE is not exempt from the gate sweep: a real blocker parks it."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_rebase=True))
        with (
            patch.object(
                engine,
                "_refine_in_review_action",
                new_callable=AsyncMock,
                return_value=(ProgressionAction.SPAWN_REBASE, PRInfo(number=55, url="")),
            ),
            patch.object(engine, "_collect_gate_blockers", new_callable=AsyncMock) as mock_gates,
        ):
            mock_gates.return_value = (
                [
                    BlockReason(gate="memory", detail="Memory pressure"),
                    BlockReason(gate="budget", detail="Budget exceeded"),
                ],
                None,
            )
            decision = await engine._evaluate_single(
                42,
                TaskState.IN_REVIEW,
                MagicMock(),
            )
        assert decision.action == ProgressionAction.BLOCKED
        assert len(decision.blocked_by) == 2


# ---------------------------------------------------------------------------
# _check_decision_staleness watchdog (#984)
# ---------------------------------------------------------------------------


class TestDecisionStalenessWatchdog:
    """An issue that silently drops out of evaluate_all()'s per-cycle scan (as
    opposed to one that keeps being re-evaluated and re-blocked) never gets a
    fresh SupervisorDecision row to self-correct. This watchdog is the second
    line of defense the acceptance criteria call for: it flags such an issue by
    comparing its last known decision timestamp against the current cycle.
    """

    @pytest.fixture
    async def db_engine(self) -> TaskProgressionEngine:
        from sova.db.session import close_db, get_session_factory, init_db

        project_dir = Path(tempfile.mkdtemp())
        await init_db(project_dir)
        sf = await get_session_factory(project_dir)
        engine = _make_engine(
            SupervisorConfig(decision_staleness_threshold_seconds=60),
            project_overrides={"github_repo": "xsovad06/gwym"},
        )
        engine._session_factory = sf
        yield engine
        await close_db()

    @staticmethod
    async def _add_decision(engine: TaskProgressionEngine, issue: str, hours_ago: float) -> None:
        from datetime import datetime, timedelta, timezone

        from sova.db.models import SupervisorDecision

        async with engine._session_factory() as session:
            async with session.begin():
                session.add(
                    SupervisorDecision(
                        project_slug=engine._config.github_repo,
                        component="progression",
                        event_type="decision",
                        issue_number=issue,
                        action="wait",
                        detail="Agent still active for IN_PROGRESS #467: stale",
                        created_at=datetime.now(timezone.utc) - timedelta(hours=hours_ago),
                    )
                )

    @pytest.mark.asyncio
    async def test_evaluated_issue_is_never_a_candidate(self, db_engine: TaskProgressionEngine) -> None:
        """No DB call is needed when every graph node was evaluated this cycle."""
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(467, state=TaskState.IN_PROGRESS)])
        db_engine._session_factory = MagicMock(side_effect=AssertionError("should not query the DB"))
        stale = await db_engine._check_decision_staleness([467], graph, evaluated_issues={467})
        assert stale == []

    @pytest.mark.asyncio
    async def test_dropped_non_done_issue_flagged_and_emits_feed_event(self, db_engine: TaskProgressionEngine) -> None:
        await self._add_decision(db_engine, "467", hours_ago=2)
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(467, state=TaskState.IN_PROGRESS)])
        with patch("sova.supervisor.progression.emit_safe") as mock_emit:
            stale = await db_engine._check_decision_staleness([467], graph, evaluated_issues=set())
        assert stale == [467]
        mock_emit.assert_called_once()
        assert mock_emit.call_args.kwargs["metadata"]["issue"] == 467

    @pytest.mark.asyncio
    async def test_recent_decision_not_flagged(self, db_engine: TaskProgressionEngine) -> None:
        await self._add_decision(db_engine, "467", hours_ago=0.001)
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(467, state=TaskState.IN_PROGRESS)])
        stale = await db_engine._check_decision_staleness([467], graph, evaluated_issues=set())
        assert stale == []

    @pytest.mark.asyncio
    async def test_done_issue_never_flagged(self, db_engine: TaskProgressionEngine) -> None:
        """A completed issue naturally stops receiving decisions; that's not a stall."""
        await self._add_decision(db_engine, "467", hours_ago=5)
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(467, state=TaskState.DONE)])
        stale = await db_engine._check_decision_staleness([467], graph, evaluated_issues=set())
        assert stale == []

    @pytest.mark.asyncio
    async def test_issue_with_no_prior_decision_not_flagged(self, db_engine: TaskProgressionEngine) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(999, state=TaskState.IN_PROGRESS)])
        stale = await db_engine._check_decision_staleness([999], graph, evaluated_issues=set())
        assert stale == []

    @pytest.mark.asyncio
    async def test_issue_outside_task_queue_never_flagged(self, db_engine: TaskProgressionEngine) -> None:
        """A stale decision for an issue no longer in scope this cycle (evicted by
        max_queue_size capacity or planner deprioritization) must not be flagged:
        task_queue is an intentionally exclusive filter, not a scan gap. Comparing
        against every dependency-graph node instead of the resolved task_ids would
        flag the entire backlog beyond the queue as "dropped out" forever.
        """
        await self._add_decision(db_engine, "467", hours_ago=2)
        from sova.supervisor.dependency_graph import DependencyGraph

        graph = DependencyGraph([_task(467, state=TaskState.IN_PROGRESS), _task(1, state=TaskState.BACKLOG)])
        stale = await db_engine._check_decision_staleness([1], graph, evaluated_issues=set())
        assert stale == []

    @pytest.mark.asyncio
    async def test_db_failure_fails_open(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        engine = _make_engine(SupervisorConfig(decision_staleness_threshold_seconds=60))
        engine._session_factory = MagicMock(side_effect=RuntimeError("db down"))
        graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
        stale = await engine._check_decision_staleness([1], graph, evaluated_issues=set())
        assert stale == []


# ---------------------------------------------------------------------------
# execute_decision for SPAWN_REBASE
# ---------------------------------------------------------------------------


class TestExecuteDecisionRebase:
    @pytest.mark.asyncio
    @patch("sova.supervisor.rebase.attempt_auto_rebase", new_callable=AsyncMock)
    async def test_spawn_rebase_calls_attempt(self, mock_rebase: AsyncMock) -> None:
        mock_rebase.return_value = {"status": "success", "pr_number": 55, "conflicts_resolved": 2}
        engine = _make_engine()
        engine._project_dir = Path("/fake/project")
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_REBASE,
            reason="PR has conflicts",
        )
        result = await engine.execute_decision(decision)
        mock_rebase.assert_called_once_with(42, Path("/fake/project"), engine._session_factory)
        assert result["status"] == "success"


# ---------------------------------------------------------------------------
# evaluate_all: SPAWN_REBASE does not decrement slots
# ---------------------------------------------------------------------------


class TestEvaluateAllRebase:
    @pytest.mark.asyncio
    @patch("sova.supervisor.progression.build_dependency_graph")
    async def test_spawn_rebase_does_not_consume_slots(
        self,
        mock_graph: AsyncMock,
    ) -> None:
        """SPAWN_REBASE runs inline and should not count against agent slot capacity."""
        from sova.config.models import CodeRabbitQuotaConfig, MemoryGuardConfig
        from sova.supervisor.dependency_graph import DependencyGraph

        # Two tasks, both IN_REVIEW with conflicts
        tasks = [
            _task(1, state=TaskState.IN_REVIEW),
            _task(2, state=TaskState.IN_REVIEW),
        ]
        mock_graph.return_value = DependencyGraph(tasks)

        engine = _make_engine(
            SupervisorConfig(auto_integrate=True, auto_rebase=True, task_queue=[1, 2]),
            project_overrides={
                "max_parallel_agents": 1,
                "coderabbit_quota": CodeRabbitQuotaConfig(enabled=False),
                "memory_guard": MemoryGuardConfig(enabled=False),
            },
        )

        with (
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch.object(engine, "_evaluate_single", new_callable=AsyncMock) as mock_eval,
        ):
            # Both return SPAWN_REBASE
            mock_eval.side_effect = [
                ProgressionDecision(issue_number=1, action=ProgressionAction.SPAWN_REBASE, reason="conflict"),
                ProgressionDecision(issue_number=2, action=ProgressionAction.SPAWN_REBASE, reason="conflict"),
            ]
            decisions = await engine.evaluate_all()

        # Both should succeed (no slot exhaustion between them)
        assert len(decisions) == 2
        assert all(d.action == ProgressionAction.SPAWN_REBASE for d in decisions)


# ---------------------------------------------------------------------------
# _check_ownership_gate
# ---------------------------------------------------------------------------


class TestOwnershipGate:
    @pytest.mark.asyncio
    async def test_respect_ownership_disabled_passes(self) -> None:
        """When respect_ownership=False, all ownership checks are bypassed."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=False,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None

    @pytest.mark.asyncio
    async def test_unassigned_issue_passes(self) -> None:
        """Unassigned issues pass (will be claimed on spawn)."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(return_value=_task(42, state=TaskState.TRIAGED))
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None

    @pytest.mark.asyncio
    async def test_issue_assigned_to_self_passes(self) -> None:
        """Issues assigned to github_user pass."""
        task = _task(42, state=TaskState.TRIAGED)
        task.assignees = ["alice"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(return_value=task)
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None

    @pytest.mark.asyncio
    async def test_issue_assigned_to_other_blocks(self) -> None:
        """Issues assigned to a different user block."""
        task = _task(42, state=TaskState.TRIAGED)
        task.assignees = ["bob"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(return_value=task)
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is not None
        assert block.gate == "ownership"
        assert "bob" in block.detail

    @pytest.mark.asyncio
    async def test_multi_assignee_with_self_passes(self) -> None:
        """Multi-assignee issues pass if github_user is in the list."""
        task = _task(42, state=TaskState.TRIAGED)
        task.assignees = ["alice", "bob", "charlie"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(return_value=task)
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None

    @pytest.mark.asyncio
    async def test_multi_assignee_without_self_blocks(self) -> None:
        """Multi-assignee issues block if github_user is not in the list."""
        task = _task(42, state=TaskState.TRIAGED)
        task.assignees = ["bob", "charlie"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(return_value=task)
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is not None
        assert block.gate == "ownership"

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_review_phase_checks_pr_author(self, mock_find_pr: AsyncMock) -> None:
        """For review/integrate actions, gate on PR author instead of issue assignee."""

        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["bob"]  # Issue assigned to bob
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"
        mock_adapter.get_task = AsyncMock(return_value=task)

        mock_find_pr.return_value = PRInfo(number=55, url="https://...", branch="feat/42", author_login="alice")

        block, pr_num = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
        )
        assert block is None  # Passes because PR author matches github_user
        assert pr_num == 55  # PR number cached for execute_decision
        mock_find_pr.assert_awaited_once_with("42", repo="owner/repo", github_user="alice")

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_review_phase_pr_author_mismatch_blocks(self, mock_find_pr: AsyncMock) -> None:
        """Review/integrate actions block if PR author doesn't match github_user."""

        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["alice"]  # Issue assigned to alice
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"
        mock_adapter.get_task = AsyncMock(return_value=task)

        # PR was created by bob (teammate takeover)
        mock_find_pr.return_value = PRInfo(number=55, url="https://...", branch="feat/42", author_login="bob")

        block, _pr = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
        )
        assert block is not None
        assert block.gate == "ownership"
        assert "bob" in block.detail

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_review_phase_no_pr_uses_issue_assignee(self, mock_find_pr: AsyncMock) -> None:
        """If PR not found during review phase, fall back to issue assignee."""
        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["alice"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"
        mock_adapter.get_task = AsyncMock(return_value=task)

        mock_find_pr.return_value = None  # No PR found

        block, _pr = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
        )
        assert block is None  # Falls back to issue assignee (alice)

    @pytest.mark.asyncio
    async def test_review_phase_no_github_repo_uses_issue_assignee(self) -> None:
        """If repo is not configured, _check_pr_ownership falls back to issue assignee."""
        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["alice"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = ""  # No repo configured
        mock_adapter.get_task = AsyncMock(return_value=task)

        block, _pr = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None  # Falls back to issue assignee (alice)

    @pytest.mark.asyncio
    async def test_precomputed_assignees_skips_api_call(self) -> None:
        """When task_assignees is passed, get_task() is not called."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock()
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
            task_assignees=["alice"],
        )
        assert block is None
        mock_adapter.get_task.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_precomputed_assignees_blocks_other_user(self) -> None:
        """Precomputed assignees belonging to another user block."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock()
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
            task_assignees=["bob"],
        )
        assert block is not None
        assert block.gate == "ownership"
        mock_adapter.get_task.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_precomputed_empty_assignees_passes(self) -> None:
        """Precomputed empty assignees list passes (unassigned, will be claimed)."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock()
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
            task_assignees=[],
        )
        assert block is None
        mock_adapter.get_task.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_adapter_get_task_fails_open(self) -> None:
        """If adapter.get_task() fails, fail-open (log warning and proceed)."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.get_task = AsyncMock(side_effect=Exception("API rate limit"))
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None  # Fail-open

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_find_pr_fails_open(self, mock_find_pr: AsyncMock) -> None:
        """If find_pr_for_issue() fails during review phase, fall back to issue assignee."""
        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["alice"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"
        mock_adapter.get_task = AsyncMock(return_value=task)
        mock_find_pr.side_effect = Exception("Network error")

        block, _pr = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
        )
        assert block is None  # Fail-open on exception

    @pytest.mark.asyncio
    async def test_github_user_not_configured_fails_open(self) -> None:
        """When github_user is empty, ownership gate fails open."""
        mock_adapter = AsyncMock()
        mock_adapter.github_user = ""
        block, _pr = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="",
            repo="",
            adapter=mock_adapter,
        )
        assert block is None  # Fail-open on misconfiguration

    @pytest.mark.asyncio
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    @patch("sova.config.registry.find_slug_for_path")
    async def test_execute_decision_claims_on_spawn(self, mock_slug: MagicMock, mock_start: AsyncMock) -> None:
        """When respect_ownership=True, adapter.assign() is called on spawn (idempotent)."""
        mock_slug.return_value = "sova"
        mock_start.return_value = {"run_id": 123}

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.assign = AsyncMock()

        engine = _make_engine(SupervisorConfig(respect_ownership=True), mock_adapter)
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_RESEARCHER,
            role="researcher",
        )
        await engine.execute_decision(decision)

        mock_adapter.assign.assert_awaited_once_with("42", "researcher")
        mock_start.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    @patch("sova.config.registry.find_slug_for_path")
    async def test_execute_decision_skips_assignment_when_disabled(
        self, mock_slug: MagicMock, mock_start: AsyncMock
    ) -> None:
        """When respect_ownership=False, adapter.assign() is not called."""
        mock_slug.return_value = "sova"
        mock_start.return_value = {"run_id": 123}

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.assign = AsyncMock()

        engine = _make_engine(SupervisorConfig(respect_ownership=False), mock_adapter)
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_RESEARCHER,
            role="researcher",
        )
        await engine.execute_decision(decision)

        mock_adapter.assign.assert_not_awaited()
        mock_start.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    @patch("sova.config.registry.find_slug_for_path")
    async def test_execute_decision_assignment_failure_proceeds(
        self, mock_slug: MagicMock, mock_start: AsyncMock
    ) -> None:
        """When adapter.assign() fails, log warning and proceed (fail-open)."""
        mock_slug.return_value = "sova"
        mock_start.return_value = {"run_id": 123}

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.assign = AsyncMock(side_effect=Exception("API rate limit"))

        engine = _make_engine(SupervisorConfig(respect_ownership=True), mock_adapter)
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_RESEARCHER,
            role="researcher",
        )
        result = await engine.execute_decision(decision)

        assert result == {"run_id": 123}
        mock_start.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    @patch("sova.config.registry.find_slug_for_path")
    async def test_execute_decision_assigns_for_developer(self, mock_slug: MagicMock, mock_start: AsyncMock) -> None:
        """SPAWN_DEVELOPER actions call adapter.assign() when respect_ownership is True."""
        mock_slug.return_value = "sova"
        mock_start.return_value = {"run_id": 123}

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.assign = AsyncMock()

        engine = _make_engine(SupervisorConfig(respect_ownership=True), mock_adapter)
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_DEVELOPER,
            role="developer",
        )
        result = await engine.execute_decision(decision)

        assert result == {"run_id": 123}
        mock_adapter.assign.assert_awaited_once_with("42", "developer")

    @pytest.mark.asyncio
    @patch("sova.runs.lifecycle.start_command", new_callable=AsyncMock)
    @patch("sova.config.registry.find_slug_for_path")
    async def test_execute_decision_skips_assign_for_integrate(
        self, mock_slug: MagicMock, mock_start: AsyncMock
    ) -> None:
        """SPAWN_INTEGRATE actions skip adapter.assign() (work is already done)."""
        mock_slug.return_value = "sova"
        mock_start.return_value = {"run_id": 123}

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.assign = AsyncMock()

        engine = _make_engine(SupervisorConfig(respect_ownership=True), mock_adapter)

        with patch.object(engine, "_find_pr_for_issue", new_callable=AsyncMock, return_value=PRInfo(number=10, url="")):
            decision = ProgressionDecision(
                issue_number=42,
                action=ProgressionAction.SPAWN_INTEGRATE,
                role="command:integrate-pr",
            )
            result = await engine.execute_decision(decision)

            assert result == {"run_id": 123}
            # assign() should NOT be called for integrate actions
            mock_adapter.assign.assert_not_awaited()

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_known_pr_info_skips_find_pr_api_call(self, mock_find_pr: AsyncMock) -> None:
        """When known_pr_info is passed with author matching github_user, find_pr_for_issue is not called."""

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"

        pr_info = PRInfo(number=55, url="", branch="feat/42", author_login="alice")
        block, pr_num = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
            known_pr_info=pr_info,
        )
        assert block is None
        assert pr_num == 55
        mock_find_pr.assert_not_awaited()

    @pytest.mark.asyncio
    @patch("sova.core.ownership.find_pr_for_issue", new_callable=AsyncMock)
    async def test_known_pr_info_blocks_other_author(self, mock_find_pr: AsyncMock) -> None:
        """When known_pr_info has a different author, the ownership gate blocks."""

        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"

        pr_info = PRInfo(number=55, url="", branch="feat/42", author_login="bob")
        block, pr_num = await check_ownership_gate(
            42,
            is_integrate=True,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
            known_pr_info=pr_info,
        )
        assert block is not None
        assert block.gate == "ownership"
        assert "bob" in block.detail
        assert pr_num == 55
        mock_find_pr.assert_not_awaited()


# ---------------------------------------------------------------------------
# SPAWN_ADDRESS_REVIEW: _refine_in_review_action (delegates to resolve_next_action(), #991)
# ---------------------------------------------------------------------------


def _green_enriched_pr(**overrides: object) -> dict:
    """A fully mergeable, green, thread-clear enriched PR dict (rule 12 of resolve_next_action())."""
    base: dict = {
        "state": "OPEN",
        "is_draft": False,
        "mergeable": "MERGEABLE",
        "ci_status": "passed",
        "head_sha": "abc123",
        "computed_state": "approved_ci_green",
        "thread_total": 0,
        "thread_resolved": 0,
        "latest_reviews": [],
        "latest_approval_at": None,
    }
    base.update(overrides)
    return base


class TestRefineInReviewAction:
    @pytest.mark.asyncio
    async def test_another_logins_pr_waits_using_the_config_login(self) -> None:
        """The resolver reads github_user from the config, like the gate and dashboard (#1594).

        The adapter is spec'd with no ``github_user`` attribute (a Jira-like adapter), which a bare
        MagicMock would hide by inventing one.
        """
        adapter = MagicMock(spec=["repo", "get_task"])
        engine = _make_engine(
            SupervisorConfig(auto_address_review=True, auto_integrate=True),
            adapter=adapter,
            project_overrides={"github_user": "alice"},
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(author="bob"))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={"has_sova_review": True, "verdict": "approve", "review_head_sha": "abc123"},
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.WAIT
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_own_pr_with_the_same_setup_integrates(self) -> None:
        """Control for the test above: only the PR author flips WAIT to INTEGRATE."""
        adapter = MagicMock(spec=["repo", "get_task"])
        engine = _make_engine(
            SupervisorConfig(auto_address_review=True, auto_integrate=True),
            adapter=adapter,
            project_overrides={"github_user": "alice"},
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(author="alice"))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={"has_sova_review": True, "verdict": "approve", "review_head_sha": "abc123"},
        ):
            action, _pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_INTEGRATE

    @pytest.mark.asyncio
    async def test_verdict_revise_with_auto_enabled_spawns_address_review(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_address_review=True, auto_integrate=False))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "revise",
                "finding_count": 3,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_ADDRESS_REVIEW
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_exhausted_address_budget_never_spawns_another_address_cycle(self) -> None:
        """The cap must bound the supervisor, not just the dashboard (#1110).

        The dedicated circuit-breaker gate was deleted when the budget moved
        into resolve_next_action(), so _refine_in_review_action() has to thread
        pipeline.max_address_review_cycles into the facts it builds. Left at
        the parameter's 0 default the rule reads as "unlimited" and a standing
        revise verdict re-spawns address cycles forever.
        """
        from sova.config.models import PipelineConfig

        engine = _make_engine(
            SupervisorConfig(auto_address_review=True, auto_integrate=False),
            project_overrides={"pipeline": PipelineConfig(max_address_review_cycles=2)},
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "revise",
                "finding_count": 3,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
                "address_cycles": 2,
            },
        ):
            action, _pr = await engine._refine_in_review_action(42)
        # Resolves to "integrate", which auto_integrate=False then holds for a
        # human. The load-bearing assertion is that it is not another cycle.
        assert action != ProgressionAction.SPAWN_ADDRESS_REVIEW
        assert action == ProgressionAction.CHECKPOINT_NEEDED

    @pytest.mark.asyncio
    async def test_exhausted_address_budget_routes_to_integrate_when_auto_integrate_on(self) -> None:
        from sova.config.models import PipelineConfig

        engine = _make_engine(
            SupervisorConfig(auto_address_review=True, auto_integrate=True),
            project_overrides={"pipeline": PipelineConfig(max_address_review_cycles=2)},
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "revise",
                "finding_count": 3,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
                "address_cycles": 5,
            },
        ):
            action, _pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_INTEGRATE

    @pytest.mark.asyncio
    async def test_under_address_budget_still_spawns_address_review(self) -> None:
        from sova.config.models import PipelineConfig

        engine = _make_engine(
            SupervisorConfig(auto_address_review=True, auto_integrate=False),
            project_overrides={"pipeline": PipelineConfig(max_address_review_cycles=3)},
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "revise",
                "finding_count": 3,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
                "address_cycles": 2,
            },
        ):
            action, _pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_ADDRESS_REVIEW

    @pytest.mark.asyncio
    async def test_verdict_block_with_auto_enabled_spawns_address_review(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_address_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "block",
                "finding_count": 1,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_ADDRESS_REVIEW
        assert pr is not None
        assert pr.number == 10

    @pytest.mark.asyncio
    async def test_verdict_revise_with_auto_disabled_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_address_review=False, auto_integrate=False))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "revise",
                "finding_count": 3,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("computed_state", "expected"),
        [
            pytest.param("approved_ci_green", ProgressionAction.SPAWN_INTEGRATE, id="ready-to-merge"),
            # A stale bot CHANGES_REQUESTED makes /integrate-pr refuse: hold for the bot or a human (#1358).
            pytest.param("awaiting_bot_rereview", ProgressionAction.CHECKPOINT_NEEDED, id="awaiting-bot-rereview"),
        ],
    )
    async def test_verdict_approve_with_auto_integrate(self, computed_state: str, expected: ProgressionAction) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(computed_state=computed_state))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "approve",
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == expected
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_verdict_approve_with_conflicting_pr_does_not_integrate(self) -> None:
        """A conflicting PR never resolves to integrate, even with an approve verdict (#990/#991 rule 3)."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_rebase=False))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(mergeable="CONFLICTING"))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "approve",
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_conflicting_pr_with_auto_rebase_spawns_rebase(self) -> None:
        """A conflicting PR resolves to action_id "rebase", which auto_rebase maps to SPAWN_REBASE."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_rebase=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(mergeable="CONFLICTING"))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "approve",
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_REBASE
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_no_sova_review_with_auto_integrate_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None},
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_no_sova_review_auto_integrate_disabled_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=False, auto_address_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None},
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_no_pr_found_returns_wait(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_address_review=True, auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=None)
        action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.WAIT
        assert pr is None

    @pytest.mark.asyncio
    async def test_enrichment_unavailable_returns_checkpoint(self) -> None:
        """When PR enrichment cannot be fetched, facts cannot be built safely: hold for a human."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=None)
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "approve",
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_verdict_post_failed_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": "post_failed",
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_verdict_none_with_review_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={
                "has_sova_review": True,
                "verdict": None,
                "finding_count": 0,
                "reviewed_at": "2026-01-01",
                "review_head_sha": None,
            },
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_verdict_check_failure_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_address_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            side_effect=Exception("DB error"),
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55

    @pytest.mark.asyncio
    async def test_verdict_check_failure_with_no_auto_integrate_returns_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=False, auto_address_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            side_effect=Exception("DB error"),
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED
        assert pr is not None
        assert pr.number == 55


# ---------------------------------------------------------------------------
# SPAWN_ADDRESS_REVIEW: execute_decision
# ---------------------------------------------------------------------------


class TestExecuteDecisionAddressReview:
    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_address_review_passes_pr_number(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 99}
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_ADDRESS_REVIEW,
            role="developer",
            reason="Ready",
            pr_number=55,
        )
        result = await engine.execute_decision(decision)
        mock_start.assert_called_once_with(
            issue="42", role="developer", pr_number=55, slug="test-project", autonomous=True
        )
        assert result["run_id"] == 99

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_address_review_discovers_pr(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 100}
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=77, url=""))
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_ADDRESS_REVIEW,
            role="developer",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        mock_start.assert_called_once_with(
            issue="42", role="developer", pr_number=77, slug="test-project", autonomous=True
        )
        assert result["run_id"] == 100

    @pytest.mark.asyncio
    async def test_spawn_address_review_no_pr_errors(self) -> None:
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=None)
        decision = ProgressionDecision(
            issue_number=42,
            action=ProgressionAction.SPAWN_ADDRESS_REVIEW,
            role="developer",
            reason="Ready",
        )
        result = await engine.execute_decision(decision)
        assert "error" in result

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_address_review_does_not_assign(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 101}
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        engine = _make_engine(SupervisorConfig(respect_ownership=True), mock_adapter)
        with patch.object(engine, "_find_pr_for_issue", new_callable=AsyncMock, return_value=PRInfo(number=55, url="")):
            decision = ProgressionDecision(
                issue_number=42,
                action=ProgressionAction.SPAWN_ADDRESS_REVIEW,
                role="developer",
            )
            result = await engine.execute_decision(decision)
        assert result["run_id"] == 101
        mock_adapter.assign.assert_not_awaited()


# ---------------------------------------------------------------------------
# SPAWN_ADDRESS_REVIEW: integration with evaluate_task
# ---------------------------------------------------------------------------


class TestEvaluateTaskAddressReview:
    @pytest.mark.asyncio
    async def test_in_review_with_revise_verdict_spawns_address_review(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.IN_REVIEW)
        adapter.list_tasks = AsyncMock(return_value=[_task(42, state=TaskState.IN_REVIEW)])
        engine = _make_engine(
            config=SupervisorConfig(auto_address_review=True),
            adapter=adapter,
        )
        with (
            patch.object(
                engine,
                "_refine_in_review_action",
                new_callable=AsyncMock,
                return_value=(ProgressionAction.SPAWN_ADDRESS_REVIEW, PRInfo(number=55, url="")),
            ),
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.supervisor.progression.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
        ):
            decision = await engine.evaluate_task(42)
        assert decision.action == ProgressionAction.SPAWN_ADDRESS_REVIEW
        assert decision.role == "developer"
        assert decision.pr_number == 55

    @pytest.mark.asyncio
    async def test_in_review_refine_returns_wait_produces_wait(self) -> None:
        adapter = AsyncMock()
        adapter.get_state = AsyncMock(return_value=TaskState.IN_REVIEW)
        adapter.list_tasks = AsyncMock(return_value=[_task(42, state=TaskState.IN_REVIEW)])
        engine = _make_engine(
            config=SupervisorConfig(auto_address_review=True),
            adapter=adapter,
        )
        with patch.object(
            engine,
            "_refine_in_review_action",
            new_callable=AsyncMock,
            return_value=(ProgressionAction.WAIT, None),
        ):
            decision = await engine.evaluate_task(42)
        assert decision.action == ProgressionAction.WAIT


# ---------------------------------------------------------------------------
# SPAWN_ADDRESS_REVIEW: ownership gate uses issue assignee (not PR author)
# ---------------------------------------------------------------------------


class TestOwnershipGateAddressReview:
    @pytest.mark.asyncio
    async def test_address_review_checks_issue_assignee_not_pr_author(self) -> None:
        """SPAWN_ADDRESS_REVIEW should check issue assignee, not PR author."""
        task = _task(42, state=TaskState.IN_REVIEW)
        task.assignees = ["alice"]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "alice"
        mock_adapter.repo = "owner/repo"
        mock_adapter.get_task = AsyncMock(return_value=task)

        block, pr_num = await check_ownership_gate(
            42,
            is_integrate=False,
            respect_ownership=True,
            github_user="alice",
            repo="owner/repo",
            adapter=mock_adapter,
        )
        assert block is None
        assert pr_num is None  # No PR lookup for development-style actions


# ---------------------------------------------------------------------------
# GitHub API rate limit gate tests
# ---------------------------------------------------------------------------


class TestRateLimitGate:
    def test_gate_blocks_during_cooldown(self) -> None:
        """The gate itself, which the engine tests below patch out."""
        from sova.supervisor import github_quota
        from sova.supervisor.gates.rate_limit import check_github_rate_limit_gate

        github_quota._trackers.clear()
        try:
            assert check_github_rate_limit_gate("gate-user") is None
            github_quota.get_github_quota_tracker("gate-user").record_rate_limit_hit()
            block = check_github_rate_limit_gate("gate-user")
            assert block is not None
            assert block.gate == "rate_limit"
            assert "cooldown" in block.detail
        finally:
            github_quota._trackers.clear()

    @pytest.mark.asyncio
    async def test_evaluate_all_returns_empty_when_rate_limited(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=True))
        rate_block = BlockReason(gate="rate_limit", detail="limited")
        with patch("sova.supervisor.progression.check_github_rate_limit_gate", return_value=rate_block):
            decisions = await engine.evaluate_all()
        assert decisions == []

    @pytest.mark.asyncio
    async def test_evaluate_all_mid_loop_rate_limit_breaks(self) -> None:
        """If rate limit triggers mid-loop, processing stops."""
        tasks = [_task(1, state=TaskState.TRIAGED), _task(2, state=TaskState.TRIAGED)]
        mock_adapter = AsyncMock()
        mock_adapter.github_user = "me"
        engine = _make_engine(SupervisorConfig(auto_research=True), mock_adapter)

        call_count = 0

        def rate_limit_after_first(github_user: str = "") -> BlockReason | None:
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                return None  # initial check passes
            return BlockReason(gate="rate_limit", detail="mid-loop limit")

        with (
            patch("sova.supervisor.progression.check_github_rate_limit_gate", side_effect=rate_limit_after_first),
            patch("sova.supervisor.progression.build_dependency_graph", new_callable=AsyncMock) as mock_graph,
        ):
            graph = MagicMock()
            graph.nodes = [1, 2]
            graph.get_task = lambda n: tasks[0] if n == 1 else tasks[1]
            mock_graph.return_value = graph

            decisions = await engine.evaluate_all()

        assert len(decisions) == 0

    @pytest.mark.asyncio
    async def test_evaluate_task_returns_blocked_when_rate_limited(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=True))
        rate_block = BlockReason(gate="rate_limit", detail="limited")
        with patch("sova.supervisor.progression.check_github_rate_limit_gate", return_value=rate_block):
            decision = await engine.evaluate_task(42)
        assert decision.action == ProgressionAction.BLOCKED
        assert "rate limit" in decision.reason.lower()

    @pytest.mark.asyncio
    async def test_collect_gate_blockers_short_circuits_on_rate_limit(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=True))
        graph = MagicMock()
        graph.get_dependencies = MagicMock(return_value=[])

        rate_block = BlockReason(gate="rate_limit", detail="limited")
        blockers, pr = await engine._collect_gate_blockers(
            42,
            ProgressionAction.SPAWN_RESEARCHER,
            graph,
            precomputed_rate_limit=rate_block,
        )
        assert len(blockers) == 1
        assert blockers[0].gate == "rate_limit"
        assert pr is None

    @pytest.mark.asyncio
    async def test_collect_gate_blockers_computes_rate_limit_on_demand(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_research=True))
        graph = MagicMock()
        graph.get_dependencies = MagicMock(return_value=[])

        with patch(
            "sova.supervisor.progression.check_github_rate_limit_gate",
            return_value=BlockReason(gate="rate_limit", detail="on-demand"),
        ):
            blockers, pr = await engine._collect_gate_blockers(
                42,
                ProgressionAction.SPAWN_RESEARCHER,
                graph,
            )
        assert any(b.gate == "rate_limit" for b in blockers)
        assert pr is None

    @pytest.mark.asyncio
    async def test_auto_close_epics_skips_when_rate_limited(self) -> None:
        engine = _make_engine(SupervisorConfig())
        rate_block = BlockReason(gate="rate_limit", detail="limited")
        with patch("sova.supervisor.progression.check_github_rate_limit_gate", return_value=rate_block):
            results = await engine.auto_close_epics()
        assert results == []


# ---------------------------------------------------------------------------
# _check_ci_budget_gate
# ---------------------------------------------------------------------------


class TestCIBudgetGate:
    @pytest.mark.asyncio
    async def test_non_developer_skips(self) -> None:
        result = await check_ci_budget_gate(
            is_developer=False, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_no_repo_skips(self) -> None:
        result = await check_ci_budget_gate(is_developer=True, github_user="user", github_repo="", ci_block_minutes=50)
        assert result is None

    @pytest.mark.asyncio
    async def test_block_threshold_zero_skips(self) -> None:
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=0
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.ci_budget.get_ci_budget_tracker")
    async def test_remaining_above_threshold_passes(self, mock_factory: MagicMock) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = AsyncMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=2000, used=1800, remaining=200, pct_used=90.0))
        mock_factory.return_value = mock_tracker
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.ci_budget.get_ci_budget_tracker")
    async def test_remaining_below_threshold_blocks(self, mock_factory: MagicMock) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = AsyncMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=2000, used=1970, remaining=30, pct_used=98.5))
        mock_factory.return_value = mock_tracker
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is not None
        assert result.gate == "ci_budget"
        assert "30 remaining" in result.detail

    @pytest.mark.asyncio
    @patch("sova.supervisor.ci_budget.get_ci_budget_tracker")
    async def test_unlimited_plan_passes(self, mock_factory: MagicMock) -> None:
        from sova.supervisor.ci_budget import _UNLIMITED_SENTINEL, CIBudget

        mock_tracker = AsyncMock()
        mock_tracker.get_budget = AsyncMock(
            return_value=CIBudget(total=0, used=500, remaining=_UNLIMITED_SENTINEL, pct_used=0.0)
        )
        mock_factory.return_value = mock_tracker
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.ci_budget.get_ci_budget_tracker", side_effect=Exception("import fail"))
    async def test_exception_fails_open(self, mock_factory: MagicMock) -> None:
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.ci_budget.get_ci_budget_tracker")
    async def test_api_error_zero_budget_fails_open(self, mock_factory: MagicMock) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = AsyncMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=0, used=0, remaining=0, pct_used=0.0))
        mock_factory.return_value = mock_tracker
        result = await check_ci_budget_gate(
            is_developer=True, github_user="user", github_repo="owner/repo", ci_block_minutes=50
        )
        assert result is None


# ---------------------------------------------------------------------------
# _check_human_involvement_gate
# ---------------------------------------------------------------------------


class TestHumanInvolvementGate:
    async def test_no_labels_passes(self) -> None:
        result = await check_human_involvement_gate(1, [])
        assert result is None

    async def test_unrelated_labels_pass(self) -> None:
        result = await check_human_involvement_gate(1, ["area: dashboard", "priority: high"])
        assert result is None

    async def test_human_only_label_blocks(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:human-only"])
        assert result is not None
        assert result.gate == "human_involvement"
        assert "human-only" in result.detail

    async def test_interactive_recommended_label_blocks(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:interactive-recommended"])
        assert result is not None
        assert result.gate == "human_involvement"
        assert "interactive-recommended" in result.detail
        assert "manual start only" in result.detail

    async def test_both_labels_blocks_human_only(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:human-only", "agent:interactive-recommended"])
        assert result is not None
        assert "human-only" in result.detail

    async def test_case_insensitive(self) -> None:
        result = await check_human_involvement_gate(1, ["Agent:Human-Only"])
        assert result is not None
        assert result.gate == "human_involvement"

    async def test_epic_label_blocks(self) -> None:
        result = await check_human_involvement_gate(1, ["type: epic"])
        assert result is not None
        assert result.gate == "human_involvement"
        assert "type: epic" in result.detail

    async def test_epic_label_blocks_post_development_candidate_too(self) -> None:
        """Unlike the local-record fallback, the `type: epic` label block is
        deliberately unscoped by `candidate` (mirroring `agent:human-only`):
        an issue that acquires the label after a PR exists stays blocked for
        every pipeline stage, including address-review/integrate, until the
        label is removed. Pinned so a future change narrowing this must be
        a deliberate, visible decision rather than an accidental regression.
        """
        result = await check_human_involvement_gate(1, ["type: epic"], candidate="spawn_integrate")
        assert result is not None
        assert result.gate == "human_involvement"
        assert "type: epic" in result.detail

    async def test_ready_label_passes(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:ready"])
        assert result is None

    async def test_on_hold_label_blocks(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:on-hold"])
        assert result is not None
        assert result.gate == "human_involvement"
        assert "agent:on-hold" in result.detail

    async def test_on_hold_label_blocks_a_ready_ticket(self) -> None:
        """A held ticket keeps `agent:ready`; the hold must still stop the spawn."""
        result = await check_human_involvement_gate(1, ["agent:ready", "agent:on-hold"])
        assert result is not None
        assert "agent:on-hold" in result.detail

    async def test_on_hold_label_blocks_post_development_candidate_too(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:on-hold"], candidate="spawn_integrate")
        assert result is not None
        assert result.gate == "human_involvement"

    async def test_human_only_wins_over_on_hold(self) -> None:
        result = await check_human_involvement_gate(1, ["agent:on-hold", "agent:human-only"])
        assert result is not None
        assert "human-only" in result.detail

    async def test_gate_takes_no_dependency_graph(self) -> None:
        """The gate must classify on labels alone, never against a real graph.

        The classifier ranks `blocked` above `interactive`, and this gate does not
        act on `blocked` (that is `check_dependency_gate`'s job, config-gated by
        `respect_dependencies`). Handing it a graph would therefore silently
        downgrade an interactive-recommended issue that also has an open
        dependency to `blocked` and stop the gate blocking it at all.
        """
        assert "graph" not in inspect.signature(check_human_involvement_gate).parameters

    async def test_non_numeric_issue_id_does_not_crash(self) -> None:
        """A Jira-style id must not raise: the gate skips dependency resolution
        entirely (`consider_dependencies=False`), so it never builds a
        `DependencyGraph`, which would otherwise crash on a non-numeric id."""
        result = await check_human_involvement_gate("PROJ-42", ["agent:human-only"])
        assert result is not None
        assert result.gate == "human_involvement"

    async def test_unmapped_blocking_mode_blocks_instead_of_silently_allowing(self) -> None:
        """A blocking mode absent from `_BLOCKS` must still block, not fall through.

        `_BLOCKS.get()` returning `None` is overloaded to mean "this mode does
        not block"; without an explicit `_BLOCKING_MODES` check a future
        blocking mode with no mapped entry would silently allow the spawn.
        """
        from unittest.mock import patch

        from sova.supervisor.gates.human_involvement import _BLOCKING_MODES
        from sova.supervisor.suitability import Suitability, SuitabilityMode

        assert SuitabilityMode.EPIC in _BLOCKING_MODES

        with patch(
            "sova.supervisor.gates.human_involvement.assess_suitability",
            return_value=Suitability(mode=SuitabilityMode.EPIC, reasons=[{"source": "label", "value": "x"}]),
        ):
            with patch("sova.supervisor.gates.human_involvement._BLOCKS", {}):
                result = await check_human_involvement_gate(1, ["type: epic"])

        assert result is not None
        assert result.gate == "human_involvement"


class TestHumanInvolvementGateLocalRecord:
    """The `task_assessments` fallback consulted when no suitability label exists."""

    @pytest.fixture
    async def session_factory(self, reset_db_rows: None, tmp_path: Path):
        from sova.db.session import get_session_factory

        project_dir = tmp_path
        return await get_session_factory(project_dir)

    @staticmethod
    async def _record(session_factory, suitability: str, *, issue: str = "1", project: str = "owner/repo") -> None:
        from sova.knowledge.assessments import set_assessment

        async with session_factory() as session:
            await set_assessment(
                session,
                issue_number=issue,
                project_slug=project,
                suitability=suitability,
                reasoning="test",
            )

    async def test_local_human_only_blocks_when_no_label(self, session_factory) -> None:
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is not None
        assert result.gate == "human_involvement"
        assert "human-only" in result.detail
        assert "sova assess clear 1" in result.detail

    @pytest.mark.parametrize(
        "label",
        ["agent:human-only", "agent:interactive-recommended", "type: epic"],
    )
    async def test_blocking_label_skips_local_lookup_entirely(self, label: str) -> None:
        """A label that already decides the verdict must never open a DB session.

        Previously the local-record query ran unconditionally before the
        label check, paying for a session open plus a SELECT whose result the
        classifier discards once the label-based mode wins.
        """

        def exploding_factory():
            raise AssertionError("session_factory must not be called when a blocking label is present")

        result = await check_human_involvement_gate(
            1, [label], session_factory=exploding_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is not None
        assert result.gate == "human_involvement"

    async def test_local_interactive_recommended_blocks_when_no_label(self, session_factory) -> None:
        await self._record(session_factory, "interactive_recommended")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_developer"
        )
        assert result is not None
        assert "interactive-recommended" in result.detail
        assert "manual start only" in result.detail
        assert "sova assess clear 1" in result.detail

    async def test_local_ready_record_does_not_block(self, session_factory) -> None:
        await self._record(session_factory, "ready")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is None

    async def test_ready_label_wins_over_conflicting_local_record(self, session_factory) -> None:
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(
            1,
            ["agent:ready"],
            session_factory=session_factory,
            project_slug="owner/repo",
            candidate="spawn_triage",
        )
        assert result is None

    async def test_local_record_for_different_project_is_ignored(self, session_factory) -> None:
        await self._record(session_factory, "human_only", project="other/repo")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is None

    async def test_local_record_for_different_issue_is_ignored(self, session_factory) -> None:
        await self._record(session_factory, "human_only", issue="2")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is None

    async def test_no_session_factory_skips_local_fallback(self, session_factory) -> None:
        """A blocking record exists, but without a factory the gate cannot see it."""
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(1, [], project_slug="owner/repo", candidate="spawn_triage")
        assert result is None

    async def test_unreadable_local_store_fails_open(self) -> None:
        """A broken local store must not block a ticket that was never gated."""

        def exploding_factory():
            raise RuntimeError("local store unavailable")

        result = await check_human_involvement_gate(
            1, [], session_factory=exploding_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is None

    async def test_no_candidate_skips_local_fallback(self, session_factory) -> None:
        """Without a pre-development candidate, the fallback is never consulted."""
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(1, [], session_factory=session_factory, project_slug="owner/repo")
        assert result is None

    @pytest.mark.parametrize(
        "candidate",
        [
            "spawn_address_review",
            "spawn_integrate",
            "spawn_reviewer",
            "spawn_address_pr",
            "spawn_rebase",
            "reset_stale_state",
            "repair_to_in_review",
        ],
    )
    async def test_post_development_candidates_never_blocked_by_local_record(
        self, session_factory, candidate: str
    ) -> None:
        """A local human-only record must never block finishing already-started work."""
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(
            1, [], session_factory=session_factory, project_slug="owner/repo", candidate=candidate
        )
        assert result is None

    @pytest.mark.parametrize(
        "label",
        ["agent:triaged", "agent:researched", "agent:in-progress", "agent:in-review", "agent:on-qa"],
    )
    async def test_later_pipeline_labels_short_circuit_local_fallback(self, session_factory, label: str) -> None:
        """A later pipeline-state label clears the local record the same way agent:ready does."""
        await self._record(session_factory, "human_only")

        result = await check_human_involvement_gate(
            1, [label], session_factory=session_factory, project_slug="owner/repo", candidate="spawn_triage"
        )
        assert result is None

    async def test_set_assessment_records_no_complexity_opinion(self, session_factory) -> None:
        """The dashboard complexity endpoint treats a truthy value as authoritative."""
        from sova.knowledge.assessments import get_latest_assessment

        await self._record(session_factory, "human_only")
        async with session_factory() as session:
            record = await get_latest_assessment(session, issue_number="1", project_slug="owner/repo")
        assert record is not None
        assert record.estimated_complexity == ""


class TestHumanInvolvementGateWiring:
    """`_collect_gate_blockers` must thread its own store and project slug through."""

    async def test_gate_receives_session_factory_and_project_slug(self) -> None:
        from sova.supervisor.dependency_graph import DependencyGraph

        engine = _make_engine()
        graph = DependencyGraph([_task(1, state=TaskState.RESEARCHED)])
        with patch(
            "sova.supervisor.progression.check_human_involvement_gate",
            new_callable=AsyncMock,
            return_value=None,
        ) as gate:
            await engine._collect_gate_blockers(
                1,
                ProgressionAction.SPAWN_DEVELOPER,
                graph,
                task_labels=["area: dashboard"],
            )
        assert gate.await_count == 1
        args, kwargs = gate.await_args
        assert args[0] == 1
        assert args[1] == ["area: dashboard"]
        assert kwargs["session_factory"] is engine._session_factory
        assert kwargs["project_slug"] == engine._config.github_repo
        assert kwargs["candidate"] == ProgressionAction.SPAWN_DEVELOPER.value


class TestExecuteDecisionsCap:
    @pytest.mark.asyncio
    async def test_cap_limits_spawns(self) -> None:
        engine = _make_engine(SupervisorConfig(max_spawns_per_cycle=1))
        d1 = ProgressionDecision(issue_number=1, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")
        d2 = ProgressionDecision(issue_number=2, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")

        with patch.object(engine, "execute_decision", new_callable=AsyncMock, return_value={"ok": True}):
            results = await engine.execute_decisions([d1, d2])
        assert len(results) == 1


# ---------------------------------------------------------------------------
# Stale IN_PROGRESS detection and reset
# ---------------------------------------------------------------------------


class TestStaleInProgressReset:
    @pytest.mark.asyncio
    async def test_alive_agent_returns_wait(self) -> None:
        """IN_PROGRESS with a live agent should return WAIT, not reset."""
        engine = _make_engine()
        block = BlockReason(gate="already_running", detail="Agent alive (PID 123)")
        with patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=block):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph)
        assert decision.action == ProgressionAction.WAIT
        assert "Agent still active" in decision.reason

    @pytest.mark.asyncio
    async def test_no_agent_returns_reset(self) -> None:
        """IN_PROGRESS with no alive agent and no open PR should return RESET_STALE_STATE."""
        engine = _make_engine()
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph)
        assert decision.action == ProgressionAction.RESET_STALE_STATE
        assert "Stale IN_PROGRESS" in decision.reason

    @pytest.mark.asyncio
    async def test_rate_limited_blocks_reset(self) -> None:
        """RESET_STALE_STATE should be blocked when rate limited."""
        engine = _make_engine()
        rate_block = BlockReason(gate="rate_limit", detail="GitHub API throttled")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph, precomputed_rate_limit=rate_block)
        assert decision.action == ProgressionAction.BLOCKED
        assert "Rate limited" in decision.reason

    @pytest.mark.asyncio
    async def test_open_pr_returns_repair_instead_of_reset(self) -> None:
        """IN_PROGRESS with no alive agent but an open PR should repair forward, not reset."""
        engine = _make_engine()
        pr_info = PRInfo(number=77, url="https://github.com/o/r/pull/77")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                return_value=pr_info,
            ),
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph)
        assert decision.action == ProgressionAction.REPAIR_TO_IN_REVIEW
        assert decision.pr_number == 77
        assert "#77" in decision.reason

    @pytest.mark.asyncio
    async def test_pr_lookup_failure_returns_wait_not_reset(self) -> None:
        """A PR lookup failure (PRLookupError) must not be treated as 'confirmed no PR'."""
        from sova.git.pr import PRLookupError

        engine = _make_engine()
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                side_effect=PRLookupError("lookup failed"),
            ),
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph)
        assert decision.action == ProgressionAction.WAIT
        assert "Could not confirm PR status" in decision.reason

    @pytest.mark.asyncio
    async def test_no_repo_adapter_skips_pr_check(self) -> None:
        """A falsy adapter.repo (e.g. Jira) must fall through to today's reset behavior."""
        engine = _make_engine()
        engine._adapter.repo = ""
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
            ) as mock_find,
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph)
        assert decision.action == ProgressionAction.RESET_STALE_STATE
        mock_find.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_repair_to_in_review_transitions_and_emits_feed_event(self) -> None:
        """execute_decision for REPAIR_TO_IN_REVIEW transitions the issue and emits a feed event."""
        engine = _make_engine()
        engine._adapter = AsyncMock()
        engine._adapter.get_state.return_value = TaskState.IN_PROGRESS
        decision = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.REPAIR_TO_IN_REVIEW,
            reason="repair",
            pr_number=55,
        )
        with (
            patch("sova.work.feed.emit_safe") as mock_emit,
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
        ):
            result = await engine.execute_decision(decision)
        assert result["repaired"] is True
        assert result["pr_number"] == 55
        engine._adapter.transition_state.assert_awaited_once_with("10", TaskState.IN_REVIEW)
        mock_emit.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_repair_to_in_review_skips_when_state_changed(self) -> None:
        """A decision revalidation must not transition an issue that already moved on."""
        engine = _make_engine()
        engine._adapter = AsyncMock()
        engine._adapter.get_state.return_value = TaskState.IN_REVIEW
        decision = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.REPAIR_TO_IN_REVIEW,
            reason="repair",
            pr_number=55,
        )
        result = await engine.execute_decision(decision)
        assert result["skipped"] is True
        engine._adapter.transition_state.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_repair_to_in_review_skips_when_agent_alive(self) -> None:
        """A decision revalidation must not transition an issue a live agent now owns."""
        engine = _make_engine()
        engine._adapter = AsyncMock()
        engine._adapter.get_state.return_value = TaskState.IN_PROGRESS
        decision = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.REPAIR_TO_IN_REVIEW,
            reason="repair",
            pr_number=55,
        )
        block = BlockReason(gate="check_already_running", detail="agent alive")
        with patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=block):
            result = await engine.execute_decision(decision)
        assert result["skipped"] is True
        engine._adapter.transition_state.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_repair_to_in_review_handles_failure(self) -> None:
        """execute_decision for REPAIR_TO_IN_REVIEW should return error dict on failure, not raise.

        Companion to test_execute_stale_reset_handles_failure: covers the
        fail-open except Exception branch in _execute_repair_to_in_review.
        """
        engine = _make_engine()
        engine._adapter = AsyncMock()
        engine._adapter.get_state.return_value = TaskState.IN_PROGRESS
        engine._adapter.transition_state.side_effect = RuntimeError("adapter error")
        decision = ProgressionDecision(
            issue_number=10,
            action=ProgressionAction.REPAIR_TO_IN_REVIEW,
            reason="repair",
            pr_number=55,
        )
        with patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None):
            result = await engine.execute_decision(decision)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_repair_does_not_decrement_agent_slots(self) -> None:
        """REPAIR_TO_IN_REVIEW is actionable but should not consume agent slot capacity."""
        engine = _make_engine()
        remaining_slots, remaining_quota = engine._update_remaining_capacity(
            ProgressionDecision(issue_number=1, action=ProgressionAction.REPAIR_TO_IN_REVIEW, reason="repair"),
            remaining_slots=1,
            remaining_quota=True,
        )
        assert remaining_slots == 1
        assert remaining_quota is True

    @pytest.mark.asyncio
    async def test_rate_limited_skips_pr_lookup(self) -> None:
        """When already rate limited, the PR lookup must not be attempted at all."""
        engine = _make_engine()
        rate_block = BlockReason(gate="rate_limit", detail="GitHub API throttled")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
            ) as mock_find,
        ):
            from sova.supervisor.dependency_graph import DependencyGraph

            graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])
            decision = await engine._evaluate_single(1, TaskState.IN_PROGRESS, graph, precomputed_rate_limit=rate_block)
        assert decision.action == ProgressionAction.BLOCKED
        mock_find.assert_not_awaited()

    def test_repair_to_in_review_survives_llm_plan_approval(self) -> None:
        """A REPAIR_TO_IN_REVIEW decision approved by the LLM plan must not be filtered to WAIT.

        Regression guard for the planner not knowing about this action type
        (see TestValidActions.test_valid_actions_set in test_supervisor_planner.py):
        apply_plan() treats REPAIR_TO_IN_REVIEW as actionable, so it can only
        survive plan filtering if the planner is able to name it as approved.
        """
        from sova.supervisor.planner import PlannedAction, PlanResult

        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=1,
            action=ProgressionAction.REPAIR_TO_IN_REVIEW,
            reason="repair",
            pr_number=77,
        )
        plan = PlanResult(
            reasoning="repair stale issue",
            actions=(PlannedAction(action="repair_to_in_review", issue=1, priority=1, reason="has open PR"),),
        )
        filtered = engine.apply_plan([decision], plan)
        assert filtered == [decision]

    @pytest.mark.asyncio
    async def test_execute_stale_reset_with_task_run(self) -> None:
        """execute_decision for RESET_STALE_STATE calls rollback_issue_state when a TaskRun exists."""
        engine = _make_engine()
        mock_run = MagicMock()
        mock_run.id = 42
        mock_run.role = "developer"
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_run
        mock_session.execute = AsyncMock(return_value=mock_result)
        engine._session_factory = MagicMock(return_value=mock_session)

        decision = ProgressionDecision(issue_number=10, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        import sova.runs.recovery as _recovery_mod

        with (
            patch.object(_recovery_mod, "rollback_issue_state", new_callable=AsyncMock) as mock_rollback,
            patch("sova.work.feed.emit_safe"),
        ):
            result = await engine.execute_decision(decision)
        assert result["reset"] is True
        mock_rollback.assert_awaited_once_with(42, engine._project_dir)

    @pytest.mark.asyncio
    async def test_execute_stale_reset_no_task_run_falls_back_to_triaged(self) -> None:
        """Without a TaskRun, reset should transition directly to TRIAGED."""
        engine = _make_engine()
        engine._adapter = AsyncMock()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)
        engine._session_factory = MagicMock(return_value=mock_session)

        decision = ProgressionDecision(issue_number=10, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch("sova.work.feed.emit_safe"),
        ):
            result = await engine.execute_decision(decision)
        assert result["reset"] is True
        engine._adapter.transition_state.assert_awaited_once_with("10", TaskState.TRIAGED)

    @pytest.mark.asyncio
    async def test_execute_stale_reset_no_task_run_skips_when_agent_started(self) -> None:
        """No-TaskRun fallback path should skip reset if an agent started between evaluation and execution."""
        engine = _make_engine()
        engine._adapter = AsyncMock()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)
        engine._session_factory = MagicMock(return_value=mock_session)

        alive_block = BlockReason(gate="already_running", detail="Agent started (PID 999)")
        decision = ProgressionDecision(issue_number=10, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        with patch(
            "sova.supervisor.progression.check_already_running",
            new_callable=AsyncMock,
            return_value=alive_block,
        ):
            result = await engine.execute_decision(decision)
        assert result["skipped"] is True
        assert "PID 999" in result["reason"]
        engine._adapter.transition_state.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reset_counts_against_max_spawns_per_cycle(self) -> None:
        """RESET_STALE_STATE is actionable and capped by max_spawns_per_cycle."""
        engine = _make_engine(SupervisorConfig(max_spawns_per_cycle=1))
        d1 = ProgressionDecision(issue_number=1, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        d2 = ProgressionDecision(issue_number=2, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        with patch.object(engine, "execute_decision", new_callable=AsyncMock, return_value={"reset": True}):
            results = await engine.execute_decisions([d1, d2])
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_reset_does_not_decrement_agent_slots(self) -> None:
        """RESET_STALE_STATE should not consume agent slot capacity in evaluate_all.

        With max_parallel_agents=1 and 0 alive, if RESET_STALE_STATE decremented
        remaining_slots, the second task would be BLOCKED. Both should pass through.
        """
        from sova.config.models import CodeRabbitQuotaConfig
        from sova.supervisor.dependency_graph import DependencyGraph

        engine = _make_engine(
            SupervisorConfig(auto_research=True, task_queue=[1, 2]),
            project_overrides={
                "max_parallel_agents": 1,
                "coderabbit_quota": CodeRabbitQuotaConfig(enabled=False),
            },
        )
        tasks = [
            _task(1, state=TaskState.IN_PROGRESS),
            _task(2, state=TaskState.TRIAGED),
        ]
        graph = DependencyGraph(tasks)

        captured_slots: list = []

        async def mock_evaluate(issue, state, graph, **kwargs):
            captured_slots.append(kwargs.get("precomputed_slots"))
            if state == TaskState.IN_PROGRESS:
                return ProgressionDecision(
                    issue_number=issue, action=ProgressionAction.RESET_STALE_STATE, reason="stale"
                )
            return ProgressionDecision(issue_number=issue, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")

        with (
            patch("sova.supervisor.progression.check_github_rate_limit_gate", return_value=None),
            patch(
                "sova.supervisor.progression.build_dependency_graph",
                new_callable=AsyncMock,
                return_value=graph,
            ),
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
            patch("sova.supervisor.progression.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.check_ci_budget_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
            patch.object(engine, "_evaluate_single", side_effect=mock_evaluate),
        ):
            decisions = await engine.evaluate_all()

        actions = [d.action for d in decisions]
        assert ProgressionAction.RESET_STALE_STATE in actions
        assert ProgressionAction.SPAWN_RESEARCHER in actions
        assert len(captured_slots) == 2
        assert captured_slots[1] is None, "RESET_STALE_STATE must not consume the slot"

    @pytest.mark.asyncio
    async def test_execute_stale_reset_handles_failure(self) -> None:
        """execute_decision should return error dict on failure, not raise."""
        engine = _make_engine()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(side_effect=RuntimeError("DB error"))
        engine._session_factory = MagicMock(return_value=mock_session)

        decision = ProgressionDecision(issue_number=10, action=ProgressionAction.RESET_STALE_STATE, reason="stale")
        result = await engine.execute_decision(decision)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_evaluate_task_in_progress_returns_reset(self) -> None:
        """evaluate_task should return RESET_STALE_STATE for IN_PROGRESS with no alive agent."""
        from sova.supervisor.dependency_graph import DependencyGraph

        engine = _make_engine()
        graph = DependencyGraph([_task(1, state=TaskState.IN_PROGRESS)])

        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.check_human_involvement_gate", new_callable=AsyncMock, return_value=None
            ),
            patch.object(engine._adapter, "get_state", new_callable=AsyncMock, return_value=TaskState.IN_PROGRESS),
            patch(
                "sova.supervisor.progression.build_dependency_graph",
                new_callable=AsyncMock,
                return_value=graph,
            ),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            decision = await engine.evaluate_task(1)
        assert decision.action == ProgressionAction.RESET_STALE_STATE
        assert "Stale IN_PROGRESS" in decision.reason


# ---------------------------------------------------------------------------
# Extracted helpers from evaluate_all refactoring
# ---------------------------------------------------------------------------


_FILE_OVERLAP_PATH = "sova.supervisor.progression.get_active_branch_file_sets"


class TestFetchFileOverlapSets:
    @pytest.mark.asyncio
    async def test_returns_none_when_gate_disabled(self) -> None:
        engine = _make_engine(config=SupervisorConfig(file_overlap_gate=False))
        result = await engine._fetch_file_overlap_sets()
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_sets_when_gate_enabled(self) -> None:
        engine = _make_engine(config=SupervisorConfig(file_overlap_gate=True))
        sentinel = [MagicMock()]
        with patch(_FILE_OVERLAP_PATH, new_callable=AsyncMock, return_value=sentinel):
            result = await engine._fetch_file_overlap_sets()
        assert result is sentinel

    @pytest.mark.asyncio
    async def test_returns_none_on_exception(self) -> None:
        engine = _make_engine(config=SupervisorConfig(file_overlap_gate=True))
        with patch(_FILE_OVERLAP_PATH, new_callable=AsyncMock, side_effect=RuntimeError("fail")):
            result = await engine._fetch_file_overlap_sets()
        assert result is None


class TestResolveTaskIds:
    def test_empty_queue_returns_nothing(self) -> None:
        engine = _make_engine(config=SupervisorConfig(task_queue=[]))
        graph = MagicMock()
        graph.nodes = {1: None, 2: None, 3: None}
        result = engine._resolve_task_ids(graph)
        assert result == []

    def test_queue_filters_to_graph_nodes(self) -> None:
        engine = _make_engine(config=SupervisorConfig(task_queue=[10, 20, 30]))
        graph = MagicMock()
        graph.nodes = {10: None, 30: None}
        result = engine._resolve_task_ids(graph)
        assert result == [10, 30]

    def test_queue_preserves_order(self) -> None:
        engine = _make_engine(config=SupervisorConfig(task_queue=[30, 10, 20]))
        graph = MagicMock()
        graph.nodes = {10: None, 20: None, 30: None}
        result = engine._resolve_task_ids(graph)
        assert result == [30, 10, 20]


class TestEffectiveGate:
    def test_returns_global_blocker_when_present(self) -> None:
        blocker = BlockReason(gate="slots", detail="full")
        result = TaskProgressionEngine._effective_gate(blocker, True, "slots", "msg")
        assert result is blocker

    def test_returns_exhaustion_blocker_when_capacity_spent(self) -> None:
        result = TaskProgressionEngine._effective_gate(None, True, "quota", "CodeRabbit quota would be exhausted")
        assert result is not None
        assert result.gate == "quota"
        assert "capacity exhausted" in result.detail

    def test_returns_none_when_capacity_available(self) -> None:
        result = TaskProgressionEngine._effective_gate(None, False, "slots", "msg")
        assert result is None


class TestUpdateRemainingCapacity:
    def test_actionable_decrements_slots(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.SPAWN_RESEARCHER)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 2
        assert quota is True

    def test_developer_decrements_quota(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.SPAWN_DEVELOPER)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 2
        assert quota is False

    def test_wait_does_not_decrement(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.WAIT)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 3
        assert quota is True

    def test_blocked_does_not_decrement(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.BLOCKED)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 3
        assert quota is True

    def test_rebase_does_not_decrement(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.SPAWN_REBASE)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 3
        assert quota is True

    def test_checkpoint_does_not_decrement(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.CHECKPOINT_NEEDED)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 3
        assert quota is True

    def test_reset_stale_state_does_not_decrement(self) -> None:
        decision = ProgressionDecision(issue_number=1, action=ProgressionAction.RESET_STALE_STATE)
        slots, quota = TaskProgressionEngine._update_remaining_capacity(decision, 3, True)
        assert slots == 3
        assert quota is True


class TestFetchEnrichedPr:
    @pytest.mark.asyncio
    async def test_returns_matching_pr(self) -> None:
        engine = _make_engine(SupervisorConfig())
        prs = [
            {"number": 100, "review_decision": "APPROVED"},
            {"number": 200, "state": "OPEN"},
        ]
        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            new_callable=AsyncMock,
            return_value=prs,
        ) as listing:
            result = await engine._fetch_enriched_pr(100)
        assert result == {"number": 100, "review_decision": "APPROVED"}
        # The supervisor names its own project: it has no dashboard startup default to fall back on.
        listing.assert_awaited_once_with(engine._project_dir)

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self) -> None:
        engine = _make_engine(SupervisorConfig())
        prs = [{"number": 200, "state": "OPEN"}]
        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            new_callable=AsyncMock,
            return_value=prs,
        ):
            result = await engine._fetch_enriched_pr(999)
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_error(self) -> None:
        engine = _make_engine(SupervisorConfig())
        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            new_callable=AsyncMock,
            side_effect=Exception("network error"),
        ):
            result = await engine._fetch_enriched_pr(100)
        assert result is None


class TestReviewGatePassesPrData:
    @pytest.mark.asyncio
    async def test_gate_receives_enriched_pr_data(self) -> None:
        """SPAWN_INTEGRATE gate should pass enriched PR data for human approval check."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        graph = MagicMock()
        graph.get_dependencies = MagicMock(return_value=[])
        pr_info = PRInfo(
            number=100,
            url="https://example.com/pr/100",
            branch="feat/test",
        )

        enriched = {
            "number": 100,
            "review_decision": "APPROVED",
            "latest_reviews": [{"state": "APPROVED", "author": {"type": "User"}}],
        }

        _p = "sova.supervisor.progression"
        with (
            patch.object(
                engine,
                "_fetch_enriched_pr",
                new_callable=AsyncMock,
                return_value=enriched,
            ),
            patch(
                f"{_p}.check_review_completed_gate",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_gate,
            patch(f"{_p}.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                f"{_p}.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch(f"{_p}.check_dependency_gate", return_value=None),
            patch(f"{_p}.check_human_involvement_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_memory_pressure_gate", return_value=None),
        ):
            await engine._collect_gate_blockers(
                42,
                ProgressionAction.SPAWN_INTEGRATE,
                graph,
                precomputed_rate_limit=None,
                task_labels=["agent:in-review"],
                refined_pr_info=pr_info,
            )

        mock_gate.assert_called_once()
        call_kwargs = mock_gate.call_args
        assert call_kwargs.kwargs.get("pr_data") == enriched

    @pytest.mark.asyncio
    async def test_gate_receives_none_pr_data_when_fetch_fails(self) -> None:
        """Gate should receive pr_data=None when enriched PR fetch fails."""
        engine = _make_engine(SupervisorConfig(auto_integrate=True))
        graph = MagicMock()
        graph.get_dependencies = MagicMock(return_value=[])
        pr_info = PRInfo(
            number=100,
            url="https://example.com/pr/100",
            branch="feat/test",
        )

        _p = "sova.supervisor.progression"
        with (
            patch.object(
                engine,
                "_fetch_enriched_pr",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                f"{_p}.check_review_completed_gate",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_gate,
            patch(f"{_p}.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_budget_gate", new_callable=AsyncMock, return_value=None),
            patch(
                f"{_p}.check_ownership_gate",
                new_callable=AsyncMock,
                return_value=(None, None),
            ),
            patch(f"{_p}.check_dependency_gate", return_value=None),
            patch(f"{_p}.check_human_involvement_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_quota_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_slot_gate", new_callable=AsyncMock, return_value=None),
            patch(f"{_p}.check_memory_pressure_gate", return_value=None),
        ):
            await engine._collect_gate_blockers(
                42,
                ProgressionAction.SPAWN_INTEGRATE,
                graph,
                precomputed_rate_limit=None,
                task_labels=["agent:in-review"],
                refined_pr_info=pr_info,
            )

        mock_gate.assert_called_once()
        call_kwargs = mock_gate.call_args
        assert call_kwargs.kwargs.get("pr_data") is None


# ---------------------------------------------------------------------------
# Autonomous review loop: review_pr / address_pr are real supervisor actions
# ---------------------------------------------------------------------------


def _addressed_verdict() -> dict:
    return {
        "has_sova_review": True,
        "verdict": "addressed",
        "finding_count": 0,
        "reviewed_at": "2026-01-01",
        "run_status": "done",
        "review_head_sha": None,
    }


class TestReviewLoopActionMapping:
    """review_pr and address_pr used to fall to CHECKPOINT_NEEDED, parking every PR
    whose findings had just been addressed (or whose bot threads were open) until a
    human clicked Review or Address. Both are now mapped, each behind its own flag."""

    def test_every_resolver_action_id_is_mapped(self) -> None:
        from sova.supervisor.progression import _ACTION_ID_TO_PROGRESSION

        assert set(_ACTION_ID_TO_PROGRESSION) == {"integrate", "address_review", "address_pr", "review_pr", "rebase"}
        assert _ACTION_ID_TO_PROGRESSION["review_pr"] == (ProgressionAction.SPAWN_REVIEWER, "auto_review")
        assert _ACTION_ID_TO_PROGRESSION["address_pr"] == (ProgressionAction.SPAWN_ADDRESS_PR, "auto_address_review")

    def test_role_mapping_for_new_actions(self) -> None:
        from sova.supervisor.progression import _ACTION_TO_ROLE

        assert _ACTION_TO_ROLE[ProgressionAction.SPAWN_REVIEWER] == "reviewer"
        assert _ACTION_TO_ROLE[ProgressionAction.SPAWN_ADDRESS_PR] == "command:address-pr"

    def test_in_review_auto_review_only_returns_candidate(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=False, auto_address_review=False, auto_review=True))
        assert engine._determine_transition(TaskState.IN_REVIEW) == ProgressionAction.SPAWN_INTEGRATE

    @pytest.mark.asyncio
    async def test_addressed_verdict_with_auto_review_spawns_reviewer(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=_addressed_verdict(),
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_REVIEWER
        assert pr is not None
        assert pr.number == 10

    @pytest.mark.asyncio
    async def test_approve_anchored_before_address_pr_push_spawns_rereview(self) -> None:
        """After address-pr pushes past an approve, the new head is re-reviewed, never integrated.

        Issue #1251: the approve is anchored to the pre-push SHA, so integrating would
        merge whatever the squash produced without review. Auto-integrate is enabled to
        prove the stale anchor, not a disabled flag, is what keeps it from integrating.
        """
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(head_sha="sha_after_address_pr"))
        approve_before_push = {
            "has_sova_review": True,
            "verdict": "approve",
            "finding_count": 0,
            "reviewed_at": "2026-01-01",
            "run_status": "done",
            "review_head_sha": "sha_before_address_pr",
        }
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=approve_before_push,
        ):
            action, pr = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_REVIEWER
        assert pr is not None
        assert pr.number == 10

    @pytest.mark.asyncio
    async def test_addressed_verdict_without_auto_review_is_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_integrate=True, auto_address_review=True, auto_review=False))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=_addressed_verdict(),
        ):
            action, _ = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED

    @pytest.mark.asyncio
    async def test_no_review_with_auto_review_spawns_reviewer(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr())
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value={"has_sova_review": False, "verdict": None},
        ):
            action, _ = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_REVIEWER

    @pytest.mark.asyncio
    async def test_addressed_but_external_changes_spawns_address_pr(self) -> None:
        """PR #1070: CodeRabbit posted CHANGES_REQUESTED after the address round. The
        external rule must win over the addressed route and land on /address-pr."""
        engine = _make_engine(SupervisorConfig(auto_review=True, auto_address_review=True))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(
            return_value=_green_enriched_pr(computed_state="changes_requested", thread_total=2, thread_resolved=0)
        )
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=_addressed_verdict(),
        ):
            action, _ = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.SPAWN_ADDRESS_PR

    @pytest.mark.asyncio
    async def test_external_changes_without_auto_address_review_is_checkpoint(self) -> None:
        engine = _make_engine(SupervisorConfig(auto_review=True, auto_address_review=False))
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=10, url=""))
        engine._fetch_enriched_pr = AsyncMock(return_value=_green_enriched_pr(computed_state="changes_requested"))
        with patch(
            "sova.supervisor.progression.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=_addressed_verdict(),
        ):
            action, _ = await engine._refine_in_review_action(42)
        assert action == ProgressionAction.CHECKPOINT_NEEDED


class TestExecuteDecisionReviewLoop:
    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_spawn_reviewer_passes_pr_number(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        mock_start.return_value = {"run_id": 7}
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=55, url=""))
        decision = ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_REVIEWER, reason="Re-review")
        result = await engine.execute_decision(decision)
        mock_start.assert_called_once_with(
            issue="42", role="reviewer", pr_number=55, slug="test-project", autonomous=True
        )
        assert result["run_id"] == 7

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_command", new_callable=AsyncMock)
    async def test_spawn_address_pr_runs_the_command(self, mock_command: AsyncMock, _slug: MagicMock) -> None:
        """The command name (not the role string) is passed, so start_command() records
        the run as role "command:address-pr", matching the address-pr pipeline's own
        address-review-budget accounting."""
        mock_command.return_value = {"run_id": 8}
        engine = _make_engine()
        decision = ProgressionDecision(
            issue_number=42, action=ProgressionAction.SPAWN_ADDRESS_PR, reason="External findings", pr_number=55
        )
        result = await engine.execute_decision(decision)
        mock_command.assert_awaited_once_with(
            "address-pr", args={"issue": "42", "pr": 55}, slug="test-project", autonomous=True
        )
        assert result["run_id"] == 8

    @pytest.mark.asyncio
    @patch("sova.config.registry.find_slug_for_path", return_value="test-project")
    @patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock)
    async def test_command_actions_never_reach_start_agent(self, mock_start: AsyncMock, _slug: MagicMock) -> None:
        """Regression guard: start_agent() forwards its role to `sova run --role`, which
        cannot dispatch a command: role. Every command-backed action must bypass it."""
        from sova.supervisor.progression import _ACTION_TO_COMMAND

        engine = _make_engine()
        for action in _ACTION_TO_COMMAND:
            with patch(
                "sova.runs.lifecycle.start_command",
                new_callable=AsyncMock,
                return_value={"run_id": 1},
            ):
                await engine.execute_decision(
                    ProgressionDecision(issue_number=42, action=action, reason="x", pr_number=55)
                )
        mock_start.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_spawn_reviewer_without_pr_errors(self) -> None:
        engine = _make_engine()
        engine._find_pr_for_issue = AsyncMock(return_value=None)
        decision = ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_REVIEWER, reason="Re-review")
        result = await engine.execute_decision(decision)
        assert "error" in result


class TestResetStuckIssue:
    """reset_stuck_issue() resets one in-progress issue only with no agent running for it and no open PR."""

    @staticmethod
    def _engine(state: TaskState) -> TaskProgressionEngine:
        adapter = AsyncMock()
        adapter.repo = "acme/widgets"
        adapter.github_user = "bot"
        adapter.get_state = AsyncMock(return_value=state)
        return _make_engine(adapter=adapter)

    @pytest.mark.parametrize(
        ("state", "alive", "pr", "reason"),
        [
            pytest.param(
                TaskState.IN_PROGRESS,
                BlockReason(gate="already_running", detail="Agent already running for #42 (run 9, PID 77)"),
                None,
                "Agent already running for #42 (run 9, PID 77)",
                id="agent-running",
            ),
            pytest.param(
                TaskState.IN_PROGRESS,
                None,
                PRInfo(number=5, url=""),
                "it has an open PR #5",
                id="open-pr",
            ),
            pytest.param(TaskState.IN_REVIEW, None, None, "it is in_review, not in progress", id="not-in-progress"),
        ],
    )
    async def test_refused_and_nothing_reset(
        self, state: TaskState, alive: BlockReason | None, pr: PRInfo | None, reason: str
    ) -> None:
        engine = self._engine(state)
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=alive),
            patch("sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=pr),
            patch.object(engine, "_execute_stale_reset", new_callable=AsyncMock) as reset,
        ):
            result = await engine.reset_stuck_issue(42)
        reset.assert_not_awaited()
        assert result == {"refused": True, "issue": 42, "reason": reason}

    async def test_unreadable_pr_lookup_refuses(self) -> None:
        from sova.git.pr import PRLookupError

        engine = self._engine(TaskState.IN_PROGRESS)
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked",
                new_callable=AsyncMock,
                side_effect=PRLookupError("HTTP 502"),
            ),
            patch.object(engine, "_execute_stale_reset", new_callable=AsyncMock) as reset,
        ):
            result = await engine.reset_stuck_issue(42)
        reset.assert_not_awaited()
        assert result == {"refused": True, "issue": 42, "reason": "its open PRs could not be checked"}

    async def test_stuck_issue_is_reset_through_the_stale_reset(self) -> None:
        engine = self._engine(TaskState.IN_PROGRESS)
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None),
            patch.object(
                engine, "_execute_stale_reset", new_callable=AsyncMock, return_value={"reset": True, "issue": 42}
            ) as reset,
        ):
            result = await engine.reset_stuck_issue(42)
        reset.assert_awaited_once_with(42, emit_feed=True, strict_alive_check=True)
        assert result == {"reset": True, "issue": 42}

    async def test_an_unknown_liveness_answer_refuses_through_the_real_gate(self) -> None:
        engine = self._engine(TaskState.IN_PROGRESS)
        engine._session_factory = TestAlreadyRunningFailClosed._broken_factory()
        with (
            patch("sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None),
            patch.object(engine, "_execute_stale_reset", new_callable=AsyncMock) as reset,
        ):
            result = await engine.reset_stuck_issue(42)
        reset.assert_not_awaited()
        assert result == {"refused": True, "issue": 42, "reason": "Whether an agent is running for #42 is unknown"}

    @pytest.mark.parametrize(
        "late",
        [
            pytest.param(BlockReason(gate="already_running", detail="Agent already running for #42"), id="started"),
            pytest.param(
                BlockReason(gate="already_running", detail="Whether an agent is running for #42 is unknown"),
                id="unknown",
            ),
        ],
    )
    async def test_an_agent_started_after_the_blocker_check_is_not_rolled_back(self, late: BlockReason) -> None:
        import sova.runs.recovery as recovery

        engine = self._engine(TaskState.IN_PROGRESS)
        self._with_last_run(engine)
        alive = AsyncMock(side_effect=[None, late])
        with (
            patch("sova.supervisor.progression.check_already_running", alive),
            patch("sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None),
            patch.object(recovery, "rollback_issue_state", new_callable=AsyncMock, return_value=True) as rollback,
            patch("sova.work.feed.emit_safe") as emit,
        ):
            result = await engine.reset_stuck_issue(42, emit_feed=False)
        rollback.assert_not_awaited()
        assert result == {"skipped": True, "issue": 42, "reason": late.detail}
        # The re-check right before the rollback fails closed, as the blocker check does.
        assert [call.kwargs for call in alive.await_args_list] == [{"fail_open": False}, {"fail_open": False}]
        emit.assert_not_called()

    async def test_a_conversation_reset_writes_no_line_of_its_own(self) -> None:
        import sova.runs.recovery as recovery

        engine = self._engine(TaskState.IN_PROGRESS)
        self._with_last_run(engine)
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None),
            patch.object(recovery, "rollback_issue_state", new_callable=AsyncMock, return_value=True),
            patch("sova.work.feed.emit_safe") as emit,
        ):
            result = await engine.reset_stuck_issue(42, emit_feed=False)
        assert result == {"reset": True, "issue": 42}
        # The confirm writes the one Activity line, so the reset itself writes none.
        emit.assert_not_called()

    async def test_liveness_fails_closed_and_the_pr_lookup_skips_a_cached_miss(self) -> None:
        engine = self._engine(TaskState.IN_PROGRESS)
        with (
            patch(
                "sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None
            ) as alive,
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None
            ) as find_pr,
        ):
            assert await engine.stuck_reset_blockers(42) == []
        assert alive.await_args.kwargs == {"fail_open": False}
        assert find_pr.await_args.kwargs["trust_cached_miss"] is False

    async def test_unreadable_tracker_state_is_a_blocker(self) -> None:
        engine = self._engine(TaskState.IN_PROGRESS)
        engine._adapter.get_state = AsyncMock(side_effect=RuntimeError("HTTP 502"))
        assert await engine.stuck_reset_blockers(42) == ["its tracker state could not be read"]

    async def test_no_repository_is_a_blocker(self) -> None:
        engine = self._engine(TaskState.IN_PROGRESS)
        engine._adapter.repo = ""
        with patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None):
            blockers = await engine.stuck_reset_blockers(42)
        assert blockers == ["no repository is configured, so an open PR cannot be ruled out"]

    @staticmethod
    def _with_last_run(engine: TaskProgressionEngine) -> None:
        last_run = MagicMock(id=7, role="developer")
        session = AsyncMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        result = MagicMock()
        result.scalar_one_or_none.return_value = last_run
        session.execute = AsyncMock(return_value=result)
        engine._session_factory = MagicMock(return_value=session)

    @pytest.mark.parametrize(("emit_feed", "emitted"), [(True, 1), (False, 0)])
    async def test_stale_reset_emits_its_own_line_only_when_asked(self, emit_feed: bool, emitted: int) -> None:
        import sova.runs.recovery as recovery

        engine = self._engine(TaskState.IN_PROGRESS)
        self._with_last_run(engine)
        with (
            patch.object(recovery, "rollback_issue_state", new_callable=AsyncMock, return_value=True),
            patch("sova.work.feed.emit_safe") as emit,
        ):
            result = await engine._execute_stale_reset(42, emit_feed=emit_feed)
        assert result == {"reset": True, "issue": 42}
        assert emit.call_count == emitted

    async def test_stale_reset_that_did_not_move_the_issue_is_an_error(self) -> None:
        import sova.runs.recovery as recovery

        engine = self._engine(TaskState.IN_PROGRESS)
        self._with_last_run(engine)
        with (
            patch.object(recovery, "rollback_issue_state", new_callable=AsyncMock, return_value=False),
            patch("sova.work.feed.emit_safe") as emit,
        ):
            result = await engine._execute_stale_reset(42)
        assert "reset" not in result
        assert result["error"].startswith("Rolling back #42 via run 7 did not move it")
        emit.assert_not_called()


class TestAlreadyRunningFailClosed:
    """check_already_running(fail_open=False) blocks when the check itself fails; the default still fails open."""

    @staticmethod
    def _broken_factory() -> MagicMock:
        session = AsyncMock()
        session.__aenter__ = AsyncMock(side_effect=RuntimeError("database is locked"))
        session.__aexit__ = AsyncMock(return_value=False)
        return MagicMock(return_value=session)

    async def test_default_fails_open(self) -> None:
        from sova.supervisor.gates.already_running import check_already_running

        assert await check_already_running(42, self._broken_factory()) is None

    async def test_fail_closed_blocks_on_an_unknown_answer(self) -> None:
        from sova.supervisor.gates.already_running import check_already_running

        block = await check_already_running(42, self._broken_factory(), fail_open=False)
        assert block == BlockReason(gate="already_running", detail="Whether an agent is running for #42 is unknown")


class TestStuckResetAdapterWithoutRepo:
    """A Jira adapter has no repo or github_user: the PR check uses the configured ones instead of crashing."""

    async def test_the_configured_repo_and_user_are_used(self) -> None:
        class _JiraLike:
            get_state = AsyncMock(return_value=TaskState.IN_PROGRESS)

        engine = _make_engine(
            adapter=_JiraLike(),  # type: ignore[arg-type]
            project_overrides={"github_repo": "acme/widgets", "github_user": "octo"},
        )
        with (
            patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None),
            patch(
                "sova.supervisor.progression.find_pr_for_issue_checked", new_callable=AsyncMock, return_value=None
            ) as find_pr,
        ):
            assert await engine.stuck_reset_blockers(42) == []
        find_pr.assert_awaited_once_with("42", repo="acme/widgets", github_user="octo", trust_cached_miss=False)

    async def test_no_repository_anywhere_is_a_blocker_not_a_crash(self) -> None:
        class _JiraLike:
            get_state = AsyncMock(return_value=TaskState.IN_PROGRESS)

        engine = _make_engine(adapter=_JiraLike())  # type: ignore[arg-type]
        with patch("sova.supervisor.progression.check_already_running", new_callable=AsyncMock, return_value=None):
            blockers = await engine.stuck_reset_blockers(42)
        assert blockers == ["no repository is configured, so an open PR cannot be ruled out"]
