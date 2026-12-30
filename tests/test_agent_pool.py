"""Tests for sova.runs.pool."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import sova.runs.pool as pool_mod
from sova.runs.pool import (
    get_project_agents,
)


@pytest.fixture(autouse=True)
def _clean_pool():
    """Reset module-level state between tests."""
    old_projects = pool_mod._projects.copy()
    old_default = pool_mod._default_project_dir
    pool_mod._projects.clear()
    yield
    pool_mod._projects.clear()
    pool_mod._projects.update(old_projects)
    pool_mod._default_project_dir = old_default


class TestGetProjectAgents:
    """Tests for get_project_agents registry resolution."""

    def test_registry_lookup_for_non_default_slug(self, tmp_path: Path) -> None:
        """When get_project_dir() returns None and slug is a real project,
        resolve project_dir from the registry."""
        project_path = tmp_path / "gwym"
        project_path.mkdir()

        with (
            patch.object(pool_mod, "get_project_dir", return_value=None),
            patch.object(pool_mod, "get_project_slug", return_value=None),
            patch("sova.config.registry.get_project_path", return_value=project_path),
            patch.object(pool_mod, "read_max_parallel", return_value=2),
        ):
            pa = get_project_agents("gwym")

        assert pa.project_dir == project_path.resolve()

    def test_explicit_unregistered_slug_never_takes_another_projects_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The ambient directory is the named ambient project's: an unregistered foreign slug gets the default."""
        ambient_dir = tmp_path / "ambient"
        ambient_dir.mkdir()
        default_dir = tmp_path / "default"
        default_dir.mkdir()
        monkeypatch.setattr(pool_mod, "_default_project_dir", default_dir)

        with (
            patch.object(pool_mod, "get_project_dir", return_value=ambient_dir),
            patch.object(pool_mod, "get_project_slug", return_value="other"),
            patch("sova.config.registry.get_project_path", return_value=None),
            patch.object(pool_mod, "read_max_parallel", return_value=2),
        ):
            pa = get_project_agents("gwym")

        assert pa.project_dir == default_dir.resolve()

    def test_explicit_unregistered_slug_in_an_unnamed_context_keeps_its_directory(self, tmp_path: Path) -> None:
        """No ambient slug (single-project mode) names no other project, so its directory still wins over cwd."""
        ambient_dir = tmp_path / "ambient"
        ambient_dir.mkdir()

        with (
            patch.object(pool_mod, "get_project_dir", return_value=ambient_dir),
            patch.object(pool_mod, "get_project_slug", return_value=None),
            patch("sova.config.registry.get_project_path", return_value=None),
            patch.object(pool_mod, "read_max_parallel", return_value=2),
        ):
            pa = get_project_agents("gwym")

        assert pa.project_dir == ambient_dir.resolve()


class TestPruneCompleted:
    def test_prune_completed_default_now(self) -> None:
        """_prune_completed uses time.monotonic() when now=None."""
        import time

        from sova.runs.pool import (
            CompletedAgent,
            ProjectAgents,
            _prune_completed,
        )

        pa = ProjectAgents()
        pa.recently_completed.append(
            CompletedAgent(
                run_id=1, issue="1", role="dev", status="done", cost=0.5, completed_at=time.monotonic() - 9999
            ),
        )
        _prune_completed(pa)
        assert len(pa.recently_completed) == 0


class TestAgentPoolConfig:
    def test_lowering_the_limit_below_the_running_count_stops_no_agent(self, tmp_path, monkeypatch):
        """The Agents page stepper can lower max_parallel_agents under the number running (#1461): the
        pool keeps every agent, and start_agent()'s len(pa.agents) >= max_concurrent check refuses new
        starts until the count drops below the new limit."""
        from unittest.mock import MagicMock

        from sova.runs import pool as agent_pool

        mock_cfg = MagicMock()
        mock_cfg.max_parallel_agents = 1
        monkeypatch.setattr("sova.runs.pool.load_config", MagicMock(return_value=mock_cfg))
        old_projects = agent_pool._projects.copy()
        agent_pool._projects.clear()
        try:
            pa = agent_pool.get_project_agents("test-lower")
            pa.max_concurrent = 4
            running = {1: MagicMock(), 2: MagicMock(), 3: MagicMock()}
            pa.agents.update(running)
            agent_pool.sync_max_concurrent(project_dir=tmp_path, slug="test-lower")
            assert pa.max_concurrent == 1
            assert pa.agents == running
            for agent in running.values():
                agent.stop.assert_not_called()
                agent.kill.assert_not_called()
            assert len(pa.agents) >= pa.max_concurrent, "a new start is refused until agents finish"
        finally:
            agent_pool._projects.clear()
            agent_pool._projects.update(old_projects)

    def test_sync_max_concurrent_swallows_config_errors(self, monkeypatch):
        from unittest.mock import MagicMock

        from sova.runs import pool as agent_pool

        mock_load_config = MagicMock(side_effect=RuntimeError("no config"))
        monkeypatch.setattr("sova.runs.pool.load_config", mock_load_config)
        old_projects = agent_pool._projects.copy()
        agent_pool._projects.clear()
        try:
            pa = agent_pool.get_project_agents("test-err")
            pa.max_concurrent = 3
            agent_pool.sync_max_concurrent(project_dir=Path("/nonexistent"), slug="test-err")
            assert mock_load_config.called
            assert pa.max_concurrent == 3
        finally:
            agent_pool._projects.clear()
            agent_pool._projects.update(old_projects)


class TestEvictCompletedForIssue:
    def test_noop_when_no_match(self) -> None:
        from sova.runs.pool import CompletedAgent, ProjectAgents, _evict_completed_for_issue

        pa = ProjectAgents()
        pa.recently_completed.append(CompletedAgent(run_id=1, issue="5", role="dev", status="done", cost=0.1))

        _evict_completed_for_issue(pa, "99")

        assert len(pa.recently_completed) == 1
