"""Tests for sova.runs.status: agent status aggregator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from sova.core.steps import get_developer_step_names
from sova.db.models import StepExecution, TaskRun
from sova.db.session import get_session

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def session() -> AsyncSession:
    async with await get_session() as s:
        yield s


NOW = datetime.now(timezone.utc)


@pytest.fixture(autouse=True)
def _fresh_now(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step ages are measured against the real clock, so an import-time NOW turns them stale in a long suite run."""
    monkeypatch.setitem(globals(), "NOW", datetime.now(timezone.utc))


async def _status_for(run_id: int, **kwargs: object) -> object | None:
    """The get_all_agent_statuses() entry for *run_id*, or None if the run is not listed."""
    from sova.runs.status import get_all_agent_statuses

    return next((s for s in await get_all_agent_statuses(**kwargs) if s.run_id == run_id), None)


# Single run status tests -------------------------------------------------
#
# Each test reads one run's entry from get_all_agent_statuses(), the list the
# WebSocket producer broadcasts. Terminal runs are never listed, so they have
# no status of their own to check.


@pytest.mark.asyncio
async def test_running_run(session: AsyncSession):
    """Running run returns correct progress and timing."""
    run = TaskRun(
        issue_number="10",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(minutes=5),
    )
    session.add(run)
    await session.flush()

    # Add completed steps
    s1 = StepExecution(
        task_run_id=run.id,
        step_name="sync",
        status="done",
        duration_ms=5000,
        started_at=NOW - timedelta(minutes=5),
        ended_at=NOW - timedelta(minutes=4, seconds=55),
    )
    s2 = StepExecution(
        task_run_id=run.id,
        step_name="assess",
        status="done",
        duration_ms=3000,
        started_at=NOW - timedelta(minutes=4, seconds=55),
        ended_at=NOW - timedelta(minutes=4, seconds=52),
    )
    s3 = StepExecution(
        task_run_id=run.id,
        step_name="create_worktree",
        status="done",
        duration_ms=2000,
        started_at=NOW - timedelta(minutes=4, seconds=52),
        ended_at=NOW - timedelta(minutes=4, seconds=50),
    )
    # Current in-progress step
    s4 = StepExecution(
        task_run_id=run.id,
        step_name="develop",
        status="running",
        duration_ms=0,
        started_at=NOW - timedelta(seconds=30),
    )
    session.add_all([s1, s2, s3, s4])
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.run_id == run.id
    assert status.status == "running"
    assert status.role == "developer"
    assert status.pipeline_variant == "developer"
    assert status.current_step == "develop"
    assert status.step_index == 4  # develop is index 4 in developer pipeline
    assert status.total_steps == len(get_developer_step_names())
    assert status.completed_steps == ["sync", "assess", "create_worktree"]
    # 3 completed out of the developer pipeline's steps
    assert abs(status.step_progress_pct - (3 / len(get_developer_step_names()) * 100)) < 0.01
    # Should have positive time in step (at least ~30 seconds)
    assert status.time_in_step_ms > 0
    assert status.time_in_step_known is True  # from the in-progress "develop" StepExecution
    assert status.is_stuck is False
    assert status.error_message is None


@pytest.mark.asyncio
async def test_stuck_detection_false(session: AsyncSession):
    """Run within threshold is not stuck."""
    run = TaskRun(
        issue_number="14",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(seconds=30),
    )
    session.add(run)
    await session.flush()

    s1 = StepExecution(
        task_run_id=run.id,
        step_name="develop",
        status="running",
        duration_ms=0,
        started_at=NOW - timedelta(seconds=10),
    )
    session.add(s1)
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.is_stuck is False


@pytest.mark.asyncio
async def test_estimation_with_history(session: AsyncSession):
    """Estimation returns positive value when sufficient history exists."""
    # Create 2 completed historical runs with step durations
    for i in range(2):
        hist_run = TaskRun(
            issue_number=str(100 + i),
            role="developer",
            status="done",
            current_step="handoff_to_reviewer",
            started_at=NOW - timedelta(hours=10 + i),
            ended_at=NOW - timedelta(hours=9 + i),
        )
        session.add(hist_run)
        await session.flush()

        # Add completed steps with durations for all developer pipeline steps
        for step_name, duration in [
            ("sync", 5000),
            ("assess", 3000),
            ("create_worktree", 2000),
            ("capture_baseline", 1000),
            ("develop", 300000),
            ("check_new_code", 20000),
            ("check_new_code_rules", 5000),
            ("commit", 10000),
            ("validate", 20000),
            ("review", 60000),
            ("address_review", 40000),
            ("revalidate", 5000),
            ("push", 5000),
            ("create_pr", 15000),
            ("post_review_summary", 3000),
            ("wait_for_external_reviews", 30000),
            ("address_external_findings", 25000),
            ("monitor_ci", 120000),
            ("address_sonarcloud_findings", 60000),
            ("confidence_score", 4000),
            ("handoff_to_reviewer", 2000),
        ]:
            session.add(
                StepExecution(
                    task_run_id=hist_run.id,
                    step_name=step_name,
                    status="done",
                    duration_ms=duration,
                    started_at=NOW - timedelta(hours=10),
                )
            )

    # Create the current running run
    run = TaskRun(
        issue_number="20",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(minutes=5),
    )
    session.add(run)
    await session.flush()

    # Completed first 3 steps
    for step_name in ["sync", "assess", "create_worktree"]:
        session.add(
            StepExecution(
                task_run_id=run.id,
                step_name=step_name,
                status="done",
                duration_ms=5000,
                started_at=NOW - timedelta(minutes=5),
            )
        )

    session.add(
        StepExecution(
            task_run_id=run.id,
            step_name="develop",
            status="running",
            duration_ms=0,
            started_at=NOW - timedelta(minutes=2),
        )
    )

    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.estimated_remaining_ms is not None
    assert status.estimated_remaining_ms > 0
    # Remaining steps: capture_baseline through handoff_to_reviewer (17 steps)
    # Expected: sum of averages = 720000
    expected = (
        1000
        + 300000
        + 20000
        + 60000
        + 40000
        + 5000
        + 10000
        + 20000
        + 5000
        + 15000
        + 30000
        + 25000
        + 120000
        + 60000
        + 4000
        + 8000
        + 2000
    )
    assert abs(status.estimated_remaining_ms - expected) < 1000


@pytest.mark.asyncio
async def test_a_failed_averages_query_costs_the_estimate_not_the_run(session: AsyncSession):
    """A database failure while fetching the history averages leaves the run listed, with no estimate."""
    from unittest.mock import AsyncMock, patch

    from sqlalchemy.exc import OperationalError

    run = TaskRun(
        issue_number="11",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(minutes=5),
    )
    session.add(run)
    await session.commit()

    failing = AsyncMock(side_effect=OperationalError("select", {}, Exception("db is locked")))
    with patch("sova.runs.status._fetch_step_averages", failing):
        status = await _status_for(run.id)

    assert status is not None
    assert status.current_step == "develop"
    assert not status.estimated_remaining_ms


@pytest.mark.asyncio
async def test_unknown_step(session: AsyncSession):
    """Unknown current_step (agent sentinel) yields step_index=0 and 0% progress."""
    run = TaskRun(
        issue_number="22",
        role="developer",
        status="running",
        current_step="agent",
        started_at=NOW - timedelta(seconds=5),
    )
    session.add(run)
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.step_index == 0
    assert status.step_progress_pct == 0.0


# Bulk fetch tests --------------------------------------------------------


@pytest.mark.asyncio
async def test_researcher_pipeline(session: AsyncSession):
    """Researcher role is detected correctly."""
    run = TaskRun(
        issue_number="50",
        role="researcher",
        status="running",
        current_step="research",
        started_at=NOW - timedelta(minutes=2),
    )
    session.add(run)
    await session.flush()

    s1 = StepExecution(
        task_run_id=run.id,
        step_name="fetch_task",
        status="done",
        duration_ms=3000,
        started_at=NOW - timedelta(minutes=2),
    )
    session.add(s1)
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.pipeline_variant == "researcher"
    assert status.total_steps == 3
    assert len(status.completed_steps) == 1


@pytest.mark.asyncio
async def test_address_review_pipeline(session: AsyncSession):
    """Address-review variant is detected from pr_number + agent sentinel."""
    run = TaskRun(
        issue_number="51",
        role="developer",
        status="running",
        current_step="address_review",
        pr_number=42,
        started_at=NOW - timedelta(minutes=2),
    )
    session.add(run)
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.pipeline_variant == "address_review"
    assert status.total_steps == 12


@pytest.mark.asyncio
async def test_last_output_age_is_from_the_newest_stored_line(session: AsyncSession):
    """Each run's age comes from its own newest output line; a run with none reports None."""
    from sova.db.models import OutputLine

    # The current time, not the module's NOW: on a slow runner this test can start a minute after import.
    now = datetime.now(timezone.utc)
    quiet = TaskRun(issue_number="61", role="developer", status="running", started_at=now - timedelta(minutes=30))
    silent = TaskRun(issue_number="62", role="developer", status="running", started_at=now - timedelta(minutes=1))
    session.add_all([quiet, silent])
    await session.flush()
    session.add_all(
        [
            OutputLine(task_run_id=quiet.id, line_number=1, text="first", created_at=now - timedelta(minutes=25)),
            OutputLine(task_run_id=quiet.id, line_number=2, text="second", created_at=now - timedelta(minutes=20)),
            # Stored last (the highest line number), so it is the one the age comes from.
            OutputLine(task_run_id=quiet.id, line_number=3, text="newest", created_at=now - timedelta(minutes=12)),
        ]
    )
    await session.commit()

    quiet_status = await _status_for(quiet.id)
    silent_status = await _status_for(silent.id)
    assert quiet_status is not None
    assert silent_status is not None
    assert 12 * 60 <= quiet_status.last_output_age_seconds < 12 * 60 + 30
    assert silent_status.last_output_age_seconds is None


# REST-parity fields (issue #1051) --------------------------------------
#
# AgentStatus must be a strict superset of a single agent dict from
# get_unified_agents() (the /agents/active REST shape) so the WebSocket
# broadcast and the REST poll never disagree on what a field means.


def test_decimal_to_json_none_defaults_to_zero_string():
    """decimal_to_json(None) is the "0.00" fallback used when total_cost_usd is genuinely unset."""
    from sova.utils.formatting import decimal_to_json

    assert decimal_to_json(None) == "0.00"


@pytest.mark.asyncio
async def test_rest_parity_external_source_for_alive_untracked_pid(session: AsyncSession, monkeypatch):
    """A run with a live PID the dashboard pool doesn't know about is CLI/externally-spawned."""
    monkeypatch.setattr("sova.runs.pool.list_all_pools", lambda: {})
    monkeypatch.setattr("sova.utils.process.is_process_alive", lambda pid: True)

    run = TaskRun(
        issue_number="73",
        role="developer",
        status="running",
        current_step="develop",
        pid=54321,
        started_at=NOW - timedelta(minutes=1),
    )
    session.add(run)
    await session.commit()

    status = await _status_for(run.id)
    assert status is not None
    assert status.source == "external"
    assert status.cpu_percent is None
    assert status.memory_rss_bytes is None


@pytest.mark.asyncio
async def test_get_all_agent_statuses_skips_run_that_raises(session: AsyncSession, monkeypatch):
    """One run's status computation raising does not abort the whole listing."""
    from sova.runs.status import get_all_agent_statuses

    monkeypatch.setattr("sova.runs.pool.list_all_pools", lambda: {})

    good = TaskRun(
        issue_number="91",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(minutes=1),
    )
    bad = TaskRun(
        issue_number="92",
        role="developer",
        status="running",
        current_step="develop",
        started_at=NOW - timedelta(minutes=1),
    )
    session.add_all([good, bad])
    await session.commit()

    from sova.runs import progress as agent_progress

    real_get_step_progress = agent_progress.get_step_progress
    call_count = {"n": 0}

    async def side_effect(current_step, *, role, pr_number, project_dir=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ValueError("boom")
        return await real_get_step_progress(current_step, role=role, pr_number=pr_number, project_dir=project_dir)

    monkeypatch.setattr(agent_progress, "get_step_progress", side_effect)

    statuses = await get_all_agent_statuses()
    # Exactly one run failed and was skipped; the other succeeded.
    assert len(statuses) == 1


@pytest.mark.asyncio
async def test_get_unified_agents_bounds_external_runs_by_limit_and_since(session: AsyncSession, monkeypatch):
    from sova.runs.lifecycle import get_unified_agents

    monkeypatch.setattr("sova.runs.pool.list_all_pools", lambda: {})
    monkeypatch.setattr("sova.runs.recovery._is_process_alive", lambda pid: True)
    for minutes, issue in ((30, "120"), (20, "121"), (10, "122")):
        session.add(
            TaskRun(
                issue_number=issue,
                role="developer",
                status="running",
                pid=54400 + minutes,
                started_at=NOW - timedelta(minutes=minutes),
            )
        )
    await session.commit()

    newest = await get_unified_agents(limit=2)
    recent = await get_unified_agents(since=NOW - timedelta(minutes=25))

    assert [a["issue"] for a in newest["agents"]] == ["122", "121"]
    assert sorted(a["issue"] for a in recent["agents"]) == ["121", "122"]


@pytest.mark.asyncio
async def test_live_external_runs_reads_dead_rows_in_pages_not_one_per_query(session: AsyncSession, monkeypatch):
    """A small limit over many dead rows costs a few queries, not one per row: the page size is not the limit."""
    from sova.db.limits import LIST_LIMIT_DEFAULT
    from sova.runs import lifecycle

    monkeypatch.setattr("sova.runs.recovery._is_process_alive", lambda pid: pid == 1)
    dead = LIST_LIMIT_DEFAULT * 2
    session.add_all(
        TaskRun(issue_number=str(i), role="developer", status="running", pid=1000 + i, started_at=NOW)
        for i in range(dead)
    )
    session.add(
        TaskRun(issue_number="live", role="developer", status="running", pid=1, started_at=NOW - timedelta(hours=1))
    )
    await session.commit()

    executed: list[object] = []
    real_get_session = lifecycle.get_session

    async def counting_session(**kwargs: object) -> object:
        sess = await real_get_session(**kwargs)
        real_execute = sess.execute

        async def execute(*args: object, **kw: object) -> object:
            executed.append(args[0])
            return await real_execute(*args, **kw)

        sess.execute = execute  # type: ignore[method-assign]
        return sess

    monkeypatch.setattr(lifecycle, "get_session", counting_session)
    runs, truncated = await lifecycle._live_external_runs(Path("."), set(), limit=1, since=None)

    assert [r.issue_number for r in runs] == ["live"]
    assert truncated is False
    assert len(executed) == 3  # two full pages of dead rows, then the short page holding the live run


@pytest.mark.asyncio
async def test_get_unified_agents_limit_counts_only_external_runs(session: AsyncSession, monkeypatch, tmp_path: Path):
    """The pool's own run is never one of the ``limit`` external rows, so a newer pool run cannot hide a CLI run."""
    import time

    from sova.runs.lifecycle import get_unified_agents
    from sova.runs.pool import AgentState, ProjectAgents

    external = TaskRun(issue_number="130", role="developer", status="running", pid=54501, started_at=NOW)
    pooled = TaskRun(
        issue_number="131", role="developer", status="running", pid=54502, started_at=NOW + timedelta(minutes=1)
    )
    session.add_all([external, pooled])
    await session.commit()
    pa = ProjectAgents(project_dir=tmp_path, max_concurrent=2)
    pa.agents[pooled.id] = AgentState(
        run_id=pooled.id,
        issue="131",
        role="developer",
        process=SimpleNamespace(pid=54502),
        started_at=time.monotonic(),
        project_dir=tmp_path,
    )
    monkeypatch.setattr("sova.runs.lifecycle.get_project_agents", lambda slug=None: pa)
    monkeypatch.setattr("sova.runs.recovery._is_process_alive", lambda pid: True)

    agents = (await get_unified_agents(limit=1))["agents"]

    assert {(a["issue"], a["source"]) for a in agents} == {("131", "dashboard"), ("130", "external")}


@pytest.mark.asyncio
async def test_get_unified_agents_is_strict_subset_of_agent_status(session: AsyncSession, monkeypatch):
    """Mechanically verify the module docstring's claim: every field in a single
    get_unified_agents() agent dict (the /agents/active REST shape) must also appear on the
    matching AgentStatus, with the same value and the same type. Prior review rounds found two
    violations of this exact claim (cost_usd type, current_step normalization) by inspection
    alone; this test catches the next one mechanically instead of relying on inspection again.
    """
    from dataclasses import asdict

    from sova.runs.lifecycle import get_unified_agents

    monkeypatch.setattr("sova.runs.pool.list_all_pools", lambda: {})
    monkeypatch.setattr("sova.utils.process.is_process_alive", lambda pid: True)
    monkeypatch.setattr("sova.runs.recovery._is_process_alive", lambda pid: True)

    run = TaskRun(
        issue_number="110",
        role="developer",
        status="running",
        current_step="develop",
        pid=54399,
        pr_number=12,
        total_cost_usd=Decimal("2.500000"),
        started_at=NOW - timedelta(minutes=4),
    )
    session.add(run)
    await session.commit()

    unified = await get_unified_agents()
    matches = [a for a in unified["agents"] if a["run_id"] == run.id]
    assert len(matches) == 1
    agent_dict = matches[0]

    status = await _status_for(run.id)
    assert status is not None
    status_dict = asdict(status)

    assert set(agent_dict) <= set(status_dict)
    for key, value in agent_dict.items():
        if key == "elapsed_seconds":
            # Each side computes elapsed independently against "now" at a
            # slightly different instant; equal to within a second is enough.
            assert abs(value - status_dict[key]) <= 1, key
            continue
        assert value == status_dict[key], key
        assert type(value) is type(status_dict[key]), key


@pytest.mark.asyncio
async def test_get_unified_agents_dashboard_pool_branch_is_strict_subset_of_agent_status(
    session: AsyncSession, monkeypatch, tmp_path: Path
):
    """Same mechanical parity check as test_get_unified_agents_is_strict_subset_of_agent_status,
    but for the dashboard-pool branch (get_all_agents), which the other test cannot reach: patching
    list_all_pools to {} there forces get_unified_agents() down its external/CLI branch, which reads
    the same TaskRun columns AgentStatus does. The dashboard-pool branch is the common case and the
    only one with genuinely independent sources for the same field names: elapsed_seconds is
    time.monotonic()-based (AgentState.started_at) here vs AgentStatus's wall-clock TaskRun.started_at
    delta, pid is agent.process.pid vs TaskRun.pid, output_lines is len(agent.output_lines) vs
    _compute_live_fields's own read of that deque, and status/current_step come from
    _fetch_run_states's DB row vs AgentStatus's own independent read of the same row. Drift between
    either pair of sources can land here with the other parity test still green.
    """
    import time
    from collections import deque
    from dataclasses import asdict

    from sova.runs.lifecycle import get_unified_agents
    from sova.runs.pool import AgentState, ProjectAgents

    project_dir = tmp_path / "sova-test-project-1051-pool"
    fake_pid = 54322
    elapsed_s = 240

    # Both sides' elapsed clocks must be seeded from the same instant, taken fresh here rather
    # than from the module-level NOW (captured at import time, which can be well behind "now" by
    # the time this test actually runs in a large suite): one side is wall-clock
    # (TaskRun.started_at), the other time.monotonic() (AgentState.started_at).
    wall_now = datetime.now(timezone.utc)

    run = TaskRun(
        issue_number="111",
        role="developer",
        status="running",
        current_step="develop",
        pid=fake_pid,
        pr_number=13,
        total_cost_usd=Decimal("3.250000"),
        started_at=wall_now - timedelta(seconds=elapsed_s),
    )
    session.add(run)
    await session.commit()

    agent_state = AgentState(
        run_id=run.id,
        issue="111",
        role="developer",
        process=SimpleNamespace(pid=fake_pid),
        output_lines=deque(["a", "b", "c"], maxlen=5000),
        started_at=time.monotonic() - elapsed_s,
        resource_collector=SimpleNamespace(samples=[SimpleNamespace(cpu_percent=22.5, memory_rss_bytes=209715200)]),
        project_dir=project_dir,
    )
    pa = ProjectAgents(project_dir=project_dir, max_concurrent=2)
    pa.agents[run.id] = agent_state

    monkeypatch.setattr("sova.runs.lifecycle.get_project_agents", lambda slug=None: pa)
    monkeypatch.setattr("sova.runs.pool.list_all_pools", lambda: {"fake": pa})

    unified = await get_unified_agents()
    matches = [a for a in unified["agents"] if a["run_id"] == run.id]
    assert len(matches) == 1
    agent_dict = matches[0]
    assert agent_dict["source"] == "dashboard"

    status = await _status_for(run.id, project_dir=project_dir)
    assert status is not None
    status_dict = asdict(status)

    assert set(agent_dict) <= set(status_dict)
    for key, value in agent_dict.items():
        if key == "elapsed_seconds":
            # One side is time.monotonic()-based, the other wall-clock: equal
            # to within a second is enough.
            assert abs(value - status_dict[key]) <= 1, key
            continue
        assert value == status_dict[key], key
        assert type(value) is type(status_dict[key]), key


# Pure helper unit tests ----------------------------------------------------


def test_as_utc_preserves_aware_datetime():
    """A datetime that already carries tzinfo is returned unchanged."""
    from sova.runs.status import _as_utc

    aware = NOW.astimezone(timezone.utc)
    assert _as_utc(aware) is aware


def test_compute_elapsed_seconds_no_started_at():
    """A TaskRun with no recorded start time has 0 elapsed seconds."""
    from sova.runs.status import _compute_elapsed_seconds

    run = TaskRun(issue_number="100", role="developer", status="running", started_at=None)
    assert _compute_elapsed_seconds(run, NOW) == 0


def test_compute_progress_pct_zero_total_steps():
    """Zero total_steps (not the step_index==0/completed_count==0 case) yields 0%."""
    from sova.runs.status import _compute_progress_pct

    assert _compute_progress_pct(step_index=1, total_steps=0, completed_count=0) == 0.0


def test_compute_time_in_step_no_steps_no_started_at():
    """No in-progress steps and no TaskRun.started_at falls through to (0, not authoritative)."""
    from sova.runs.status import _compute_time_in_step

    run = TaskRun(issue_number="101", role="developer", status="running", started_at=None)
    assert _compute_time_in_step(run, []) == (0, False)


@pytest.mark.asyncio
async def test_fetch_step_averages_empty_pipeline_steps(session: AsyncSession):
    """No pipeline steps to average means an empty result, no query issued."""
    from sova.runs.status import _fetch_step_averages

    assert await _fetch_step_averages([]) == {}


@pytest.mark.asyncio
async def test_fetch_step_averages_no_positive_duration_rows(session: AsyncSession):
    """Enough qualifying historical runs exist, but all matching durations are 0."""
    from sova.runs.status import _fetch_step_averages

    pipeline_steps = ["fetch_task", "research", "spec"]

    for i in range(2):
        hist_run = TaskRun(
            issue_number=str(300 + i),
            role="researcher",
            status="done",
            current_step="spec",
            started_at=NOW - timedelta(hours=1 + i),
            ended_at=NOW - timedelta(minutes=30 + i),
        )
        session.add(hist_run)
        await session.flush()
        for step_name in pipeline_steps:
            session.add(
                StepExecution(
                    task_run_id=hist_run.id,
                    step_name=step_name,
                    status="done",
                    duration_ms=0,
                    started_at=NOW - timedelta(hours=1),
                )
            )
    await session.commit()

    averages = await _fetch_step_averages(pipeline_steps)
    assert averages == {}


def test_compute_estimation_no_remaining_steps():
    """All pipeline steps already completed: zero remaining time, not None."""
    from sova.runs.status import _compute_estimation

    result = _compute_estimation({"a": 100.0}, ["a", "b"], ["a", "b"])
    assert result == 0


def test_compute_estimation_missing_average_for_remaining_step():
    """A remaining step with no historical average makes the whole estimate unreliable."""
    from sova.runs.status import _compute_estimation

    result = _compute_estimation({"a": 100.0}, ["a", "b"], [])
    assert result is None
