"""Guards for ``tests/conftest.py``'s module-scoped ``dashboard_app`` fixture.

The app is built once per test module and reused, so whatever one test changes on it
must be undone before the next. Two tests in this file are not guaranteed to share a
pytest-xdist worker (see ``tests/test_shared_db_fixture.py``), so each cross-test check
runs a generated module in a subprocess, where its tests always run in order.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


@pytest.fixture
def isolated_pytester(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A ``pytester`` whose subprocess can import this repository and its installed dependencies."""
    repo_root = Path(__file__).resolve().parent.parent
    pytester.syspathinsert(repo_root)
    # pytester points HOME at a throwaway directory, which hides user site-packages from
    # the subprocess; forwarding this process's sys.path restores them.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    pytester.makeini(
        """
        [pytest]
        asyncio_mode = auto
        """
    )
    return pytester


def test_an_override_set_in_one_test_is_gone_in_the_next(isolated_pytester: pytest.Pytester) -> None:
    isolated_pytester.makepyfile(
        test_two_tests_share_an_app="""
        from __future__ import annotations

        from httpx import ASGITransport, AsyncClient

        from sova.dashboard.routers.fleet_insights import _get_fleet_service

        pytest_plugins = ["tests.conftest"]
        seen = []


        async def test_a_overrides_a_dependency_and_state(dashboard_app) -> None:
            seen.append(dashboard_app)
            dashboard_app.dependency_overrides[_get_fleet_service] = lambda: None
            dashboard_app.state.is_loopback_bind = False
            dashboard_app.state.added_by_test_a = True


        async def test_b_sees_neither(dashboard_app) -> None:
            assert dashboard_app is seen[0], "the app is rebuilt per test instead of shared per module"
            assert dashboard_app.dependency_overrides == {}
            assert dashboard_app.state.is_loopback_bind is True
            assert not hasattr(dashboard_app.state, "added_by_test_a")
            async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as client:
                assert (await client.get("/api/health/connectivity")).status_code == 200
        """
    )
    result = isolated_pytester.runpytest_subprocess()
    result.assert_outcomes(passed=2)


def test_no_test_leaves_a_default_project_to_the_next(isolated_pytester: pytest.Pytester) -> None:
    """A leftover default made a board refresh test pass in its file and fail when run alone."""
    isolated_pytester.makepyfile(
        test_the_default_project_is_undone="""
        from __future__ import annotations

        from pathlib import Path

        from sova.dashboard.app import create_app
        from sova.runs import handoff_store
        from sova.runs import pool as agent_pool

        pytest_plugins = ["tests.conftest"]


        def assert_nothing_left() -> None:
            assert agent_pool.get_default_project_dir() is None
            assert handoff_store._default_project_dir is None
            assert agent_pool._projects == {}


        def test_1_uses_the_shared_app(dashboard_app) -> None:
            assert agent_pool.get_default_project_dir() == Path.cwd().resolve()


        def test_2_sees_nothing() -> None:
            assert_nothing_left()


        # monkeypatch is undone after dashboard_app, so it puts back the default that fixture set.
        def test_3_patches_the_default_over_the_apps(dashboard_app, monkeypatch, tmp_path) -> None:
            monkeypatch.setattr(agent_pool, "_default_project_dir", tmp_path)


        def test_4_sees_nothing() -> None:
            assert_nothing_left()


        def test_5_builds_its_own_app(tmp_path) -> None:
            create_app(project_dir=tmp_path)
            assert agent_pool.get_default_project_dir() == tmp_path.resolve()
            assert handoff_store._default_project_dir is not None
            agent_pool._projects["left-over"] = agent_pool.ProjectAgents(project_dir=tmp_path)


        def test_6_sees_nothing() -> None:
            assert_nothing_left()
        """
    )
    result = isolated_pytester.runpytest_subprocess()
    result.assert_outcomes(passed=6)
