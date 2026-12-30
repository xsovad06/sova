"""A multi-project server reads and writes each project's own database, and never guesses one (#1211).

These tests use a real SQLite file per registered project (no ``SOVA_DATABASE_URL``, no bound default
engine), the shape a hub runs in, so a request that lands in the wrong database or in none is visible.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from sova.dashboard.app import create_app
from sova.db.models import TaskRun, TelemetryEvent
from sova.db.session import get_session
from sova.runs import mcp_token
from tests.conftest import csrf_request_headers

pytestmark = pytest.mark.usefixtures("_dispose_project_engines", "migrated_db_from_template")

_TOKEN = "hub-telemetry-token"
_TOML = '[project]\ngithub_repo = "test/repo"\ngithub_user = "testuser"\n\n[a2a]\nenabled = true\n'


@pytest.fixture
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Two registered projects, each with its own database, and nothing else a session could fall back to."""
    import sova.config.registry as reg_mod
    import sova.db.session as session_module
    from sova.runs import pool as agent_pool

    # A hub process never sets a startup project, but an earlier test's single-project app in this worker does.
    monkeypatch.setattr(agent_pool, "_default_project_dir", None)
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    monkeypatch.setattr(session_module, "_engine", None)
    monkeypatch.setattr(session_module, "_session_factory", None)
    monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "registry")
    monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "registry" / "projects.json")
    # The default database would be <home>/.config/sova/sova.db. Point every way of finding a home directory at
    # one tmp dir, so a regression that opens the default writes here (where the tests look) and not into the
    # real home of whoever runs the suite.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "home" / ".config"))
    monkeypatch.setenv("SOVA_TELEMETRY_TOKEN", _TOKEN)

    dirs = {}
    for slug in ("alpha", "beta"):
        project = tmp_path / f"project-{slug}"
        (project / ".claude").mkdir(parents=True)
        (project / "sova.toml").write_text(_TOML, encoding="utf-8")
        reg_mod.register_project(project, slug=slug)
        dirs[slug] = project.resolve()
    return dirs


@pytest.fixture
async def client(projects: dict[str, Path]) -> AsyncIterator[AsyncClient]:
    app = create_app(multi_project=True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


def _no_default_database(projects: dict[str, Path]) -> bool:
    """True when nothing created the home-directory default database (or the home directory at all)."""
    home = projects["alpha"].parent / "home"
    return not (home / ".config" / "sova" / "sova.db").exists() and not home.exists()


def _event(slug: str, run_id: str) -> dict:
    return {
        "machine_id": "machine-1",
        "run_id": run_id,
        "project_slug": slug,
        "role": "developer",
        "status": "done",
        "run_at": "2026-11-30T10:00:00Z",
    }


async def _ingest(client: AsyncClient, slug: str, run_id: str):
    return await client.post(
        "/api/telemetry/ingest", json=_event(slug, run_id), headers={"Authorization": f"Bearer {_TOKEN}"}
    )


async def _telemetry_run_ids(project: Path) -> set[str]:
    async with await get_session(project) as session:
        return set((await session.execute(select(TelemetryEvent.run_id))).scalars())


async def _add_run(project: Path, status: str = "developing", issue_number: str = "7") -> int:
    async with await get_session(project) as session:
        run = TaskRun(issue_number=issue_number, role="developer", status=status, started_at=datetime.now(timezone.utc))
        session.add(run)
        await session.commit()
        return run.id


async def test_telemetry_lands_in_the_database_of_the_payload_slug(
    client: AsyncClient, projects: dict[str, Path]
) -> None:
    responses = await asyncio.gather(_ingest(client, "alpha", "run-a"), _ingest(client, "beta", "run-b"))
    duplicate = await _ingest(client, "alpha", "run-a")

    assert [r.status_code for r in responses] == [201, 201]
    assert duplicate.status_code == 200
    assert duplicate.json()["status"] == "duplicate"
    assert await _telemetry_run_ids(projects["alpha"]) == {"run-a"}
    assert await _telemetry_run_ids(projects["beta"]) == {"run-b"}
    assert _no_default_database(projects)


async def test_telemetry_for_an_unusable_slug_is_rejected_without_creating_a_database(
    client: AsyncClient, projects: dict[str, Path]
) -> None:
    shutil.rmtree(projects["beta"])

    unknown = await _ingest(client, "gamma", "run-g")
    missing_dir = await _ingest(client, "beta", "run-b")

    assert (unknown.status_code, missing_dir.status_code) == (404, 404)
    assert not projects["beta"].exists()
    assert _no_default_database(projects)


async def test_a2a_reads_and_cancels_in_the_project_of_the_url(client: AsyncClient, projects: dict[str, Path]) -> None:
    alpha_run = await _add_run(projects["alpha"])
    beta_run = await _add_run(projects["beta"], issue_number="8")
    assert alpha_run == beta_run  # same id in both databases: only the URL can tell them apart

    beta_tasks = await client.get("/p/beta/a2a/tasks")
    token = mcp_token.generate_mcp_token(alpha_run, mcp_token.get_or_generate_secret(projects["alpha"]))
    with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock):
        cancel = await client.post(
            f"/p/alpha/a2a/tasks/sova-run-{alpha_run}/cancel", headers={"Authorization": f"Bearer {token}"}
        )

    assert beta_tasks.status_code == 200
    assert beta_tasks.json()["total"] == 1
    assert [t["metadata"]["issue_number"] for t in beta_tasks.json()["tasks"]] == ["8"]
    assert cancel.status_code == 200
    async with await get_session(projects["alpha"]) as session:
        assert (await session.get(TaskRun, alpha_run)).status == "rejected"
    async with await get_session(projects["beta"]) as session:
        assert (await session.get(TaskRun, beta_run)).status == "developing"


async def test_a2a_role_card_points_at_the_project_prefix(client: AsyncClient) -> None:
    resp = await client.get("/p/alpha/a2a/developer/agent.json")

    assert resp.status_code == 200
    assert resp.json()["url"] == "http://test/p/alpha"
    assert (await client.get(f"{resp.json()['url'].removeprefix('http://test')}/a2a/tasks")).status_code == 200


async def test_a_fail_closed_hub_answers_an_unknown_slug_like_a_project_without_a2a(
    projects: dict[str, Path],
) -> None:
    """The per-project card is reachable on a fail-closed bind; it must not tell unknown slugs from disabled ones."""
    (projects["beta"] / "sova.toml").write_text(_TOML.replace("enabled = true", "enabled = false"), encoding="utf-8")
    app = create_app(multi_project=True)
    app.state.csrf_fail_closed = True
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        unknown = await ac.get("/p/gamma/a2a/developer/agent.json")
        disabled = await ac.get("/p/beta/a2a/developer/agent.json")

    assert (unknown.status_code, unknown.json()) == (disabled.status_code, disabled.json())
    assert unknown.status_code == 404
    assert _no_default_database(projects)


async def test_an_unknown_slug_is_named_in_a_404_not_the_catch_all_500(
    client: AsyncClient, projects: dict[str, Path]
) -> None:
    resp = await client.get("/p/nosuchproject/api/overview")

    assert (resp.status_code, resp.json()) == (404, {"detail": "Unknown project"})
    assert _no_default_database(projects)


async def test_the_hub_global_api_has_no_route_that_acts_on_an_ambient_project(
    client: AsyncClient, projects: dict[str, Path]
) -> None:
    """Command sync acts on the request's project, so a hub serves it under /p/{slug}/api only."""
    with patch("sova.commands.distribution.update_commands") as update:
        unprefixed = await client.post("/api/setup/commands/sync")
        scanned = await client.post("/api/setup/scan", json={"path": str(projects["alpha"])})

    assert unprefixed.status_code == 404
    update.assert_not_called()
    assert scanned.status_code != 404  # the directory-in-body setup routes stay global
    assert not (projects["alpha"] / ".claude" / "commands").exists()
    assert _no_default_database(projects)


async def test_old_mark_failed_path_redirects_with_the_post_intact(
    client: AsyncClient, projects: dict[str, Path]
) -> None:
    run_id = await _add_run(projects["alpha"])

    moved = await client.post(f"/p/alpha/api/runs/{run_id}/mark-failed", follow_redirects=False)
    with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock):
        followed = await client.post(
            f"/p/alpha/api/runs/{run_id}/mark-failed", json={"reason": "abandoned by script"}, follow_redirects=True
        )

    assert moved.status_code == 308
    assert moved.headers["location"] == f"/p/alpha/api/work/{run_id}/mark-failed"
    assert followed.status_code == 200
    assert followed.json()["status"] == "failed"
    async with await get_session(projects["alpha"]) as session:
        assert (await session.get(TaskRun, run_id)).error_message == "abandoned by script"


async def test_the_hub_does_not_start_a_cross_project_snapshot_writer(projects: dict[str, Path]) -> None:
    """A hub's popup reads its registered projects' pools: a snapshot file for the hub would list it twice."""
    app = create_app(multi_project=True)
    with (
        patch("sova.utils.logging.setup_logging"),
        patch("sova.monitoring.cross_project.MetricsSnapshotWriter") as writer,
    ):
        async with app.router.lifespan_context(app):
            pass

    writer.assert_not_called()


async def test_active_project_is_the_slug_project_on_a_hub(client: AsyncClient, projects: dict[str, Path]) -> None:
    """``ActiveProject`` names the ``/p/{slug}/`` project: each slug's route reports its own directory."""
    for slug, project in projects.items():
        resp = await client.get(f"/p/{slug}/api/health/project")

        assert resp.status_code == 200, resp.text
        assert resp.json() == {"project_dir": str(project)}
