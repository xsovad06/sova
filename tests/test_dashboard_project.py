"""Tests for sova.dashboard.project: the one dependency that names a dashboard request's project."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import AsyncClient

from sova.config.context import clear_project_context, set_project_context
from sova.dashboard.project import NO_PROJECT_DETAIL, resolve_active_project
from sova.db.session import ProjectNotResolvedError
from sova.runs import pool as agent_pool

_ROUTERS = Path(__file__).resolve().parent.parent / "sova" / "dashboard" / "routers"


def _request(*, hub: bool) -> Any:
    """The one thing the dependency reads from a request: whether its app is a hub."""
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(multi_project=hub)))


@pytest.fixture
def startup_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    project = tmp_path / "startup"
    project.mkdir()
    monkeypatch.setattr(agent_pool, "_default_project_dir", project)
    return project


async def test_single_project_mode_is_the_startup_project(startup_project: Path) -> None:
    assert await resolve_active_project(_request(hub=False)) == startup_project


async def test_hub_request_project_wins_over_the_startup_project(startup_project: Path, tmp_path: Path) -> None:
    hub_project = tmp_path / "hub-project"
    set_project_context(hub_project, "hub-project")
    try:
        assert await resolve_active_project(_request(hub=True)) == hub_project
    finally:
        clear_project_context()


async def test_no_project_raises_instead_of_using_the_working_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_pool, "_default_project_dir", None)
    request = _request(hub=False)

    with pytest.raises(ProjectNotResolvedError):
        await resolve_active_project(request)


async def test_a_hub_never_falls_back_to_a_startup_project(startup_project: Path) -> None:
    """A hub request whose slug names no project gets no project, even when a startup project happens to be set."""
    request = _request(hub=True)

    with pytest.raises(ProjectNotResolvedError):
        await resolve_active_project(request)


async def test_a_single_project_route_acts_on_the_startup_project(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server's working directory is not the project: a route still reports the startup project."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    startup = tmp_path / "startup"
    startup.mkdir()
    monkeypatch.setattr(agent_pool, "_default_project_dir", startup)

    resp = await client.get("/api/health/project")

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"project_dir": str(startup.resolve())}


async def test_a_single_project_server_lists_and_reads_its_own_specs(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spec routes pass their project to the spec service, which on its own reads only the hub contextvar."""
    monkeypatch.chdir(tmp_path)
    startup = tmp_path / "startup"
    (startup / ".claude" / "specs").mkdir(parents=True)
    (startup / ".claude" / "specs" / "42-add-thing.md").write_text("# Spec: Add thing\n", encoding="utf-8")
    monkeypatch.setattr(agent_pool, "_default_project_dir", startup)

    listed = await client.get("/api/spec/all")
    one = await client.get("/api/spec/42")

    assert [s["issue_number"] for s in listed.json()["specs"]] == ["42"]
    assert one.status_code == 200, one.text


async def test_a_single_project_route_with_no_project_is_a_503_not_the_working_directory(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_pool, "_default_project_dir", None)

    resp = await client.get("/api/health/project")

    assert (resp.status_code, resp.json()) == (503, {"detail": NO_PROJECT_DETAIL})


async def test_health_checks_report_a_missing_project_instead_of_failing(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The diagnostics endpoint never 500s: a server with no project is one failed check row."""
    monkeypatch.setattr(agent_pool, "_default_project_dir", None)

    resp = await client.get("/api/health/checks")

    assert resp.status_code == 200, resp.text
    assert resp.json()["checks"] == [
        {"name": "project", "passed": False, "detail": "project not resolved", "required": True}
    ]


async def test_the_feed_briefing_with_no_project_is_the_empty_briefing(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sova.dashboard.services import awareness_service

    monkeypatch.setattr(agent_pool, "_default_project_dir", None)

    resp = await client.get("/api/feed/briefing")

    assert (resp.status_code, resp.json()) == (200, awareness_service.empty_briefing())


async def test_the_request_project_wins_over_a_different_startup_project(startup_project: Path, tmp_path: Path) -> None:
    """The contextvar is read through ``sova.config.context``, so a patch there decides the project."""
    from unittest.mock import patch

    other = tmp_path / "other"
    other.mkdir()

    with patch("sova.config.context.get_project_dir", return_value=other):
        assert await resolve_active_project(_request(hub=False)) == other
    assert await resolve_active_project(_request(hub=False)) == startup_project


@pytest.mark.parametrize(
    ("hub", "path", "default", "status", "detail"),
    [
        (True, "/p/nope/api/work", False, 404, "Unknown project"),
        (True, "/api/work", False, 500, "Internal error"),
        (False, "/api/work", False, 503, NO_PROJECT_DETAIL),
        (False, "/api/work", True, 500, "Internal error"),
    ],
)
def test_project_not_resolved_handler_answers_by_what_happened(
    hub: bool, path: str, default: bool, status: int, detail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a missing slug (404) and a server with no project at all (503) are not server faults (500)."""
    import json

    from sova.dashboard.app import _project_not_resolved_handler

    monkeypatch.setattr(agent_pool, "_default_project_dir", tmp_path if default else None)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(multi_project=hub)), url=SimpleNamespace(path=path), method="GET"
    )

    response = _project_not_resolved_handler(request, ProjectNotResolvedError("none"))  # type: ignore[arg-type]

    assert (response.status_code, json.loads(response.body)) == (status, {"detail": detail})


async def test_routes_that_need_no_project_answer_on_a_server_without_one(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host metrics and the supervisor status render their empty state instead of failing with 503."""
    monkeypatch.setattr(agent_pool, "_default_project_dir", None)

    metrics = await client.get("/api/resources/system/metrics")
    supervisor = await client.get("/api/supervisor/status")

    assert metrics.status_code == 200, metrics.text
    assert (supervisor.status_code, supervisor.json()) == (200, {"enabled": False, "running": False})


async def test_an_app_that_never_said_whether_it_is_a_hub_fails_loudly(startup_project: Path) -> None:
    """A missing ``multi_project`` must not be read as single-project, which would offer the startup project."""
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))

    with pytest.raises(AttributeError):
        await resolve_active_project(request)


async def test_the_handoff_snapshot_key_is_the_active_project_of_a_hub_request(startup_project: Path) -> None:
    """Inside a hub request the snapshot is keyed to the ``/p/{slug}/`` project ``ActiveProject`` names."""
    from sova.dashboard.services.handoff_snapshot import _snapshot_project_dir

    hub_project = startup_project.parent / "hub-project"
    set_project_context(hub_project, "hub-project")
    try:
        assert _snapshot_project_dir() == await resolve_active_project(_request(hub=True)) == hub_project
    finally:
        clear_project_context()


# Every name that resolves a project without the request: the contextvar, the resolver chains and the startup default.
_RESOLVERS = frozenset(
    {"get_project_dir", "resolve_project_dir", "resolve_project_dir_or_none", "get_default_project_dir"}
)

# The router functions that resolve a project themselves, each because no ``ActiveProject`` request reaches it.
_RESOLVER_ALLOWLIST = {
    # Also serves the hub's root ``/.well-known/agent.json``, which has no project.
    ("a2a.py", "_get_a2a_config"),
    # The status socket and its broadcasters run outside an HTTP request, where no dependency runs.
    ("agents.py", "_resolve_group_project"),
    ("agents.py", "_broadcast_work_items_changed"),
    ("agents.py", "ws_agent_status"),
    # ``None`` is meaningful there: the canonical command catalog, with no project drift.
    ("commands.py", "_resolve_commands_project_dir"),
    # The setup wizard's global router answers on the hub root, with no project.
    ("setup.py", "_allowed_roots"),
}


def _resolver_uses(source: str) -> list[tuple[str | None, str]]:
    """Every import of, or reference to, a resolver: ``(outermost enclosing function or None, name)``.

    An import is matched by its original name, so ``from ... import get_project_dir as gpd`` is still caught, and an
    attribute access (``context.get_project_dir()``) by its attribute.
    """
    uses: list[tuple[str | None, str]] = []

    def walk(node: ast.AST, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            inner = function
            if function is None and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = child.name
            if isinstance(child, ast.ImportFrom):
                uses.extend((function, alias.name) for alias in child.names if alias.name in _RESOLVERS)
            elif isinstance(child, ast.Name) and child.id in _RESOLVERS:
                uses.append((function, child.id))
            elif isinstance(child, ast.Attribute) and child.attr in _RESOLVERS:
                uses.append((function, child.attr))
            walk(child, inner)

    walk(ast.parse(source), None)
    return uses


@pytest.mark.parametrize("router", sorted(p.name for p in _ROUTERS.glob("*.py")))
def test_no_router_resolves_its_project_itself(router: str) -> None:
    """Routes take ``ActiveProject``; only the allowlisted functions, which no request reaches, resolve on their own.

    The scan is static: a dynamic lookup (``getattr(context, "get_project_dir")``, ``importlib``) is not caught.

    A module-level import is allowed only in a module with an allowlisted function, the one that uses it.
    """
    allowed = {function for module, function in _RESOLVER_ALLOWLIST if module == router}
    uses = _resolver_uses((_ROUTERS / router).read_text(encoding="utf-8"))

    stray = [(fn, name) for fn, name in uses if fn not in allowed and not (fn is None and allowed)]
    assert stray == []


def test_the_resolver_allowlist_names_only_real_uses() -> None:
    """A stale allowlist entry would let a future route of that name resolve its project unchecked."""
    used = {
        (path.name, fn)
        for path in _ROUTERS.glob("*.py")
        for fn, _ in _resolver_uses(path.read_text(encoding="utf-8"))
        if fn is not None
    }
    assert _RESOLVER_ALLOWLIST <= used
