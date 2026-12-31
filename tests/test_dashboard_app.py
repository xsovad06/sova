"""Dashboard app: health, CSRF, rate limiting, multi-project, websocket status.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from sova.config.legacy_toml import LEGACY_CONFIG_FILE, LegacyConfigError
from sova.dashboard.app import create_app
from sova.dashboard.security import require_same_origin_csrf
from sova.dashboard.services import maintenance_service
from sova.utils import daemon_health
from sova.utils.origin import CSRF_COOKIE_NAME, CSRF_HEADER_NAME
from tests.conftest import agents_page_source, closing_stand_in, seed_project_settings
from tests.conftest import csrf_request_headers as _csrf_request_headers

# Long and varied enough for is_strong_csrf_secret(), which a non-loopback bind requires.
_STRONG_SECRET = "Kq7vN2xR9mPz4LwT8bYc1HdF6sJg3AeU"

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# Health / smoke tests
# ---------------------------------------------------------------------------


class TestDashboardHealth:
    async def test_healthz_returns_ok(self, client: AsyncClient) -> None:
        resp = await client.get("/healthz")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["checks"]["db"] == "ok"
        assert body["checks"]["disk"] == "ok"

    async def test_connectivity_endpoint_reports_healthy(self, client: AsyncClient) -> None:
        resp = await client.get("/api/health/connectivity")
        assert resp.status_code == 200
        assert resp.json()["is_down"] is False

    async def test_healthz_skips_scheduler_when_no_pid_file(self, client: AsyncClient) -> None:
        resp = await client.get("/healthz")
        assert resp.status_code == 200
        assert "scheduler" not in resp.json()["checks"]

    async def test_healthz_includes_scheduler_when_pid_file_present(self, tmp_path: Path) -> None:
        from sova.dashboard.app import _check_scheduler_health

        pid_file = tmp_path / ".claude" / "sova-server.pid"
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()))
        assert _check_scheduler_health(tmp_path) == "ok"

    @pytest.mark.parametrize(
        "pid_content",
        [
            pytest.param("999999", id="dead-pid"),
            pytest.param("not-a-pid", id="invalid-pid-content"),
            # int("0") parses fine, but os.kill(0, 0) probes the caller's own
            # process group, not a real scheduler process: reject it explicitly.
            pytest.param("0", id="non-positive-pid"),
        ],
    )
    async def test_check_scheduler_health_bad_pid_reports_fail(self, tmp_path: Path, pid_content: str) -> None:
        from sova.dashboard.app import _check_scheduler_health

        pid_file = tmp_path / ".claude" / "sova-server.pid"
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(pid_content)
        assert _check_scheduler_health(tmp_path) == "fail"

    async def test_check_db_health_returns_fail_on_error(self) -> None:
        from unittest.mock import patch

        from sova.db.health import check_db_health

        with patch("sova.db.health.get_session", side_effect=RuntimeError("boom")):
            assert await check_db_health() == "fail"

    async def test_check_disk_health_returns_fail_when_low(self, tmp_path: Path) -> None:
        from sova.dashboard.app import _check_disk_health

        # An unreachably high floor forces the low-space branch.
        assert _check_disk_health(tmp_path, min_free_mb=10**12) == "fail"

    async def test_check_disk_health_returns_fail_on_oserror(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.dashboard.app import _check_disk_health

        with patch("shutil.disk_usage", side_effect=OSError("no such device")):
            assert _check_disk_health(tmp_path) == "fail"

    async def test_healthz_includes_scheduler_status_in_endpoint(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with patch("sova.dashboard.app._check_scheduler_health", return_value="ok"):
            resp = await client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json()["checks"]["scheduler"] == "ok"

    @pytest.mark.parametrize(
        ("path", "status"),
        [
            pytest.param("/", 307, id="root"),
            pytest.param("/dashboard", 301, id="dashboard"),
            pytest.param("/agents", 301, id="agents"),
            pytest.param("/overview", 301, id="overview"),
            pytest.param("/control", 301, id="control"),
            pytest.param("/runs", 301, id="runs"),
            pytest.param("/tasks", 301, id="tasks"),
            pytest.param("/logs", 301, id="logs"),
            pytest.param("/memory", 301, id="memory"),
        ],
    )
    async def test_redirects_to_work(self, client: AsyncClient, path: str, status: int) -> None:
        resp = await client.get(path, follow_redirects=False)
        assert resp.status_code == status
        assert resp.headers["location"] == "/work"

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            pytest.param("/work", "Work", id="work"),
            pytest.param("/work/1", "Run #1", id="work-detail-with-agents-sidebar"),
            pytest.param("/costs", "Cost", id="costs"),
        ],
    )
    async def test_page_loads(self, client: AsyncClient, path: str, expected: str) -> None:
        resp = await client.get(path)
        assert resp.status_code == 200
        assert expected in resp.text

    @pytest.mark.parametrize(
        ("path", "more_open", "highlighted"),
        [
            pytest.param("/work", False, "/work", id="visible-page-leaves-more-collapsed"),
            pytest.param("/supervisor", False, "/supervisor", id="supervisor-stays-visible"),
            pytest.param("/specs", True, "/specs", id="child-page-opens-more"),
            pytest.param("/connections", True, "/connections", id="connections-lives-in-more"),
            pytest.param("/queue", True, "/queue", id="queue-lives-in-more"),
            pytest.param("/settings", False, "/settings", id="settings-stays-visible"),
        ],
    )
    async def test_sidebar_more_group(self, client: AsyncClient, path: str, more_open: bool, highlighted: str) -> None:
        html = (await client.get(path)).text
        nav = html[html.index('class="sidebar-nav-scroll') :]
        visible, toggle = nav.split('id="sidebar-more-toggle"', 1)
        assert ('aria-expanded="true"' in toggle.split(">", 1)[0]) is more_open
        group = toggle[toggle.index('id="sidebar-more-group"') :]
        group_tag, group_body = group.split(">", 1)
        assert ("hidden" in group_tag) is (not more_open)
        more, after = group_body.split('<div class="sidebar-divider', 1)
        visible_pages = ["/work", "/supervisor", "/oversight", "/costs"]
        assert all(f'href="{href}"' in visible for href in visible_pages)
        more_pages = [
            "/queue",
            "/specs",
            "/pr-metrics",
            "/reliability",
            "/commands",
            "/dependency-health",
            "/fleet",
        ]
        assert all(f'href="{href}"' in more for href in [*more_pages, "/connections", "/setup"])
        assert not any(f'href="{href}"' in visible for href in more_pages)
        assert 'href="/settings"' in after.split("</nav>", 1)[0]
        active = [seg for seg in html.split("<a ")[1:] if "bg-sidebar-active" in seg.split(">", 1)[0]]
        assert [seg.split('"')[1] for seg in active] == [highlighted]

    async def test_lifecycle_renders_with_agents_sidebar(self, client: AsyncClient) -> None:
        resp = await client.get("/lifecycle/42")
        assert resp.status_code == 200
        assert "Issue " in resp.text and "#42" in resp.text

    @pytest.mark.parametrize(
        "asset",
        [
            pytest.param("/static/style.css", id="css"),
            pytest.param("/static/js/core/api.js", id="js"),
            # Each page's one <script type="module"> entry (#1278): a missing file leaves the page blank.
            *(
                pytest.param(f"/static/js/pages/{page}/index.js", id=f"{page}-entry")
                for page in (
                    "briefing",
                    "commands",
                    "costs",
                    "dependency_health",
                    "home",
                    "phone",
                    "pr_metrics",
                    "settings",
                    "specs",
                    "style_guide",
                    "work",
                )
            ),
        ],
    )
    async def test_static_asset_returns_200(self, client: AsyncClient, asset: str) -> None:
        resp = await client.get(asset)
        assert resp.status_code == 200

    async def test_ws_notifications_cover_all_terminal_states(self, client: AsyncClient) -> None:
        """Verify the agent_finished notification handler fires for all terminal states except
        paused (#1051: get_all_agent_statuses() only ever selects non-terminal TaskRuns, so a
        terminal-state transition can only be observed from the agent_finished payload, not from
        a status_update broadcast).
        """
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Should use _STATUS_TERMINAL lookup instead of hardcoded done/failed check
        assert "_STATUS_TERMINAL[msg.status]" in html, "Notification check should use _STATUS_TERMINAL lookup"
        # Should exclude paused (user-initiated, not worth notifying)
        assert "!== 'paused'" in html or '!== "paused"' in html

    async def test_supervisor_page_falls_back_on_config_error(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with (
            patch("sova.dashboard.app.load_config", side_effect=RuntimeError("no config")),
            patch("sova.dashboard.services.setup_service.load_config", side_effect=RuntimeError("no config")),
            patch("sova.dashboard.services.awareness_service.load_config", side_effect=RuntimeError("no config")),
        ):
            resp = await client.get("/supervisor")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Navigation definition (sova/dashboard/navigation.py)
# ---------------------------------------------------------------------------


def _sidebar_hrefs(html: str) -> list[str]:
    """The page links of the desktop sidebar's nav list, in order."""
    nav = html[html.index('class="sidebar-nav-scroll') :]
    nav = nav[: nav.index("<!-- Collapse toggle -->")]
    return re.findall(r'<a href="([^"]+)"', nav)


class TestNavigationDefinition:
    def test_every_page_is_listed_once(self) -> None:
        from sova.dashboard.navigation import NAV_PAGES

        ids = [p.id for p in NAV_PAGES]
        paths = [p.path for p in NAV_PAGES]
        assert len(ids) == len(set(ids))
        assert len(paths) == len(set(paths))


class TestPhoneTopBarProject:
    @pytest.mark.parametrize("path", ["/phone", "/work"])
    async def test_a_single_project_shows_its_name_in_the_top_bar(
        self, client: AsyncClient, tmp_path: Path, path: str
    ) -> None:
        from unittest.mock import patch

        project = tmp_path / "my-project"
        project.mkdir()
        with patch("sova.config.context.get_project_dir", return_value=project):
            html = (await client.get(path)).text
        top = html[html.index('<header id="phone-topbar"') : html.index("</header>")]
        assert '<span class="sova-topbar-project"><span class="truncate">my-project</span></span>' in top
        # The sidebar logo keeps its single-project wording: the desktop layout is unchanged.
        assert "Dashboard</p>" in html


class TestHomeScreen:
    async def test_the_manifest_opens_the_home_page_standalone(self, client: AsyncClient) -> None:
        resp = await client.get("/manifest.webmanifest")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/manifest+json")
        manifest = resp.json()
        assert manifest["start_url"] == "/phone"
        assert manifest["display"] == "standalone"
        assert manifest["scope"] == "/"
        assert {icon["sizes"] for icon in manifest["icons"]} == {"192x192", "512x512"}
        for icon in manifest["icons"]:
            assert (await client.get(icon["src"])).status_code == 200


# ---------------------------------------------------------------------------
# Auto-handoff orchestration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Router-level CSRF coverage (#1204): every mutating route is guarded by
# construction, not by a per-route opt-in that a new route can miss.
# ---------------------------------------------------------------------------


class TestRouterLevelCsrfCoverage:
    """Every router _register_api_routers() installs must guard its mutating
    routes with require_same_origin_csrf by construction (#1204): the previous
    per-route opt-in is exactly how most of them went unguarded. mcp.router is
    the sole exemption (its own bearer-token scheme already authenticates every
    call).
    """

    _MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})

    @staticmethod
    def _effective_routes(app) -> list:
        """Every endpoint route the app serves, with its include-time dependencies.

        FastAPI 0.156 stopped copying an included router's routes onto
        ``app.routes``: they sit behind one wrapper per ``include_router`` call,
        reachable through ``fastapi.routing.iter_route_contexts()``. Older
        releases flattened them into ``APIRoute`` objects directly.
        """
        from fastapi import routing

        if hasattr(routing, "iter_route_contexts"):
            return list(routing.iter_route_contexts(app.routes))
        return [route for route in app.routes if isinstance(route, routing.APIRoute)]

    @staticmethod
    def _unguarded_mutating_routes(app, *, exempt: frozenset[str] = frozenset()) -> list[str]:
        from sova.dashboard.security import require_same_origin_csrf

        unguarded = []
        mutating = 0
        for route in TestRouterLevelCsrfCoverage._effective_routes(app):
            if not (TestRouterLevelCsrfCoverage._MUTATING & (route.methods or set())):
                continue
            mutating += 1
            if route.path in exempt:
                continue
            guarded = any(dep.call is require_same_origin_csrf for dep in route.dependant.dependencies)
            if not guarded:
                unguarded.append(route.path)
        # An empty walk would pass every "nothing unguarded" assertion: FastAPI
        # 0.156 hid the routes from the old walk and these tests stayed green.
        assert mutating > 0, "found no mutating routes to check; the route walk no longer sees them"
        return unguarded

    def test_exemption_set_is_exactly_mcp(self) -> None:
        from fastapi import FastAPI

        from sova.dashboard.app import _register_api_routers

        app = FastAPI()
        _register_api_routers(app, prefix="/api")
        assert self._unguarded_mutating_routes(app) == ["/api/mcp"]

    def test_full_app_guards_every_global_api_route(self) -> None:
        """A multi-project server's global /api routes (the Fleet Manager, the setup wizard and the ad-hoc
        /api/projects/*) are not registered via _register_api_routers, so they need their own check."""
        app = create_app(multi_project=True)
        walked = {route.path for route in self._effective_routes(app) if self._MUTATING & (route.methods or set())}
        # One route of each: the empty list below proves nothing about a router the walk does not reach.
        assert {
            "/api/fleet-manager/projects/{slug}/slots",
            "/api/setup/install",
            "/api/projects/register",
        } <= walked
        unguarded = [path for path in self._unguarded_mutating_routes(app) if path.startswith("/api/")]
        assert unguarded == []


@pytest.mark.parametrize("multi_project", [False, True], ids=["single-project", "multi-project"])
async def test_the_removed_hub_ingest_route_is_a_404(multi_project: bool) -> None:
    app = create_app(multi_project=multi_project)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # In parts, so a search for the removed path finds no live use of it.
        resp = await client.post(
            "/".join(["", "api", "telemetry", "ingest"]), json={}, headers=_csrf_request_headers(client)
        )
    assert resp.status_code == 404


def test_every_router_declares_its_prefix() -> None:
    """Each router names its resource stem (#1211), so a route's URL reads off the module that defines it."""
    import importlib
    import pkgutil

    from fastapi import APIRouter

    import sova.dashboard.routers as routers_pkg

    routers: dict[int, tuple[str, str]] = {}
    modules: set[str] = set()
    for module_info in pkgutil.iter_modules(routers_pkg.__path__):
        module = importlib.import_module(f"{routers_pkg.__name__}.{module_info.name}")
        for name, value in vars(module).items():
            if not isinstance(value, APIRouter):
                continue
            # Keyed by identity: a module that re-imports another's router does not count it twice.
            routers.setdefault(id(value), (f"{module_info.name}.{name}", value.prefix))
            # A module is credited only when one of its own handlers is on the router, so an importer that sorts
            # before the defining module is never counted in its place.
            if any(getattr(route.endpoint, "__module__", None) == module.__name__ for route in value.routes):
                modules.add(module_info.name)

    # Router modules, the quantity docs/api-contracts-guidelines.md states (a module may define several routers).
    assert len(modules) == 32
    assert [name for name, prefix in routers.values() if not prefix] == []


# ---------------------------------------------------------------------------
# Multi-project mode
# ---------------------------------------------------------------------------


class TestMultiProject:
    @pytest.fixture(autouse=True)
    def _allow_the_shared_test_database(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Lift the one-database-per-project guard, which TestHubDatabaseIsolation covers.

        ``reset_db_rows`` points ``SOVA_DATABASE_URL`` at one in-memory database for this whole module, so the
        guard would refuse every hub here; these tests are about routing between registered projects.
        """
        monkeypatch.setattr("sova.config.registry.check_database_isolation", lambda project_count=None: None)
        monkeypatch.setattr("sova.dashboard.app.check_database_isolation", lambda project_count=None: None)

    @pytest.fixture
    async def multi_client(self, tmp_path):
        """Create a multi-project dashboard with two registered projects."""
        from sova.config import registry

        # Use isolated registry
        reg_file = tmp_path / "registry" / "projects.json"
        import sova.config.registry as reg_mod

        orig_file = reg_mod._REGISTRY_FILE
        orig_dir = reg_mod._REGISTRY_DIR
        reg_mod._REGISTRY_FILE = reg_file
        reg_mod._REGISTRY_DIR = tmp_path / "registry"

        # Create two project dirs
        p1 = tmp_path / "project-alpha"
        p1.mkdir()
        (p1 / ".claude").mkdir()
        p2 = tmp_path / "project-beta"
        p2.mkdir()
        (p2 / ".claude").mkdir()

        registry.register_project(p1, slug="alpha")
        registry.register_project(p2, slug="beta")

        app = create_app(multi_project=True)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            ac.headers.update(_csrf_request_headers(ac))
            yield ac

        reg_mod._REGISTRY_FILE = orig_file
        reg_mod._REGISTRY_DIR = orig_dir

    @pytest.mark.parametrize(
        ("path", "status"),
        [
            pytest.param("/p/alpha", 307, id="project-root"),
            pytest.param("/p/alpha/dashboard", 301, id="dashboard"),
            pytest.param("/p/alpha/overview", 301, id="overview"),
            pytest.param("/p/alpha/agents", 301, id="agents"),
            pytest.param("/p/alpha/tasks", 301, id="tasks"),
            pytest.param("/p/alpha/runs", 301, id="runs"),
            pytest.param("/p/alpha/logs", 301, id="logs"),
            pytest.param("/p/alpha/memory", 301, id="memory"),
        ],
    )
    async def test_project_redirects_to_work(self, multi_client: AsyncClient, path: str, status: int) -> None:
        resp = await multi_client.get(path, follow_redirects=False)
        assert resp.status_code == status
        assert resp.headers["location"] == "/p/alpha/work"

    async def test_healthz_checks_all_registered_project_dbs(self, multi_client: AsyncClient) -> None:
        resp = await multi_client.get("/healthz")
        assert resp.status_code == 200
        checks = resp.json()["checks"]
        assert checks["db_alpha"] == "ok"
        assert checks["db_beta"] == "ok"

    async def test_startup_skips_project_with_unloadable_config(self, tmp_path) -> None:
        """One registered project with a broken config must not abort startup for the rest.

        load_config() raises for llm.provider="ollama" without an explicit
        llm.model. The multi-project startup loop must skip that project
        (via _try_load_config) rather than letting the exception propagate
        out of the lifespan context manager and fail ASGI startup entirely.

        httpx's ASGITransport never drives the ASGI lifespan protocol, so a
        regular client-fixture test would pass even with the bug (the buggy
        loop would simply never run). Enter the FastAPI lifespan context
        manager directly to actually exercise the startup loop.

        setup_logging() is patched out: it calls structlog.configure()
        globally, and leaving that in place after this test would corrupt
        caplog-based assertions in every test module that runs afterward in
        the same session.
        """
        from unittest.mock import patch

        from structlog.testing import capture_logs

        from sova.config import registry

        reg_file = tmp_path / "registry" / "projects.json"
        import sova.config.registry as reg_mod

        orig_file = reg_mod._REGISTRY_FILE
        orig_dir = reg_mod._REGISTRY_DIR
        reg_mod._REGISTRY_FILE = reg_file
        reg_mod._REGISTRY_DIR = tmp_path / "registry"

        try:
            good = tmp_path / "project-good"
            good.mkdir()
            (good / ".claude").mkdir()

            broken = tmp_path / "project-broken"
            broken.mkdir()
            seed_project_settings(broken, {"llm.provider": "ollama"})

            registry.register_project(good, slug="good")
            registry.register_project(broken, slug="broken")

            app = create_app(multi_project=True)
            with capture_logs() as logs, patch("sova.utils.logging.setup_logging"):
                async with app.router.lifespan_context(app):
                    pass

            skipped = {e["event"] for e in logs if e["log_level"] == "warning" and e.get("project") == str(broken)}
            assert "supervisor.config_load_failed" in skipped
            assert not [e for e in logs if e.get("project") == str(good) and e["log_level"] == "warning"]
        finally:
            reg_mod._REGISTRY_FILE = orig_file
            reg_mod._REGISTRY_DIR = orig_dir

    async def test_startup_cleans_up_old_resources_per_project(self, tmp_path) -> None:
        """Multi-project startup extends resource-sample retention to every registered project.

        ``cleanup_old_resources()`` existed only as a tested, uncalled
        function (issue #1208): it must actually run during startup GC, once
        per registered project, not just for the single-project path.
        """
        from sova.config import registry

        reg_file = tmp_path / "registry" / "projects.json"
        import sova.config.registry as reg_mod

        orig_file = reg_mod._REGISTRY_FILE
        orig_dir = reg_mod._REGISTRY_DIR
        reg_mod._REGISTRY_FILE = reg_file
        reg_mod._REGISTRY_DIR = tmp_path / "registry"

        try:
            good = tmp_path / "project-good"
            good.mkdir()
            (good / ".claude").mkdir()
            registry.register_project(good, slug="good")

            app = create_app(multi_project=True)
            with (
                patch("sova.utils.logging.setup_logging"),
                patch.object(
                    maintenance_service, "cleanup_old_resources", new=AsyncMock(return_value=0)
                ) as mock_cleanup,
            ):
                async with app.router.lifespan_context(app):
                    pass

            mock_cleanup.assert_any_call(good)
        finally:
            reg_mod._REGISTRY_FILE = orig_file
            reg_mod._REGISTRY_DIR = orig_dir

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            pytest.param("/setup", "Project Setup", id="setup"),
            pytest.param("/p/alpha/work/1", "Run #1", id="project-work-detail"),
            # Supervisor page must not 500 in multi-project mode (github_repo context var).
            pytest.param("/p/alpha/supervisor", "Supervisor", id="project-supervisor"),
        ],
    )
    async def test_page_loads(self, multi_client: AsyncClient, path: str, expected: str) -> None:
        resp = await multi_client.get(path)
        assert resp.status_code == 200
        assert expected in resp.text

    async def test_project_phone_page_scopes_the_api_to_its_project(self, multi_client: AsyncClient) -> None:
        """A missing slug would silently fall back to the unscoped /api, which belongs to the primary project."""
        resp = await multi_client.get("/p/alpha/phone")
        assert resp.status_code == 200
        assert 'window.SOVA_PROJECT_SLUG = "alpha";' in resp.text
        assert (
            'window.SOVA_API_PREFIX = window.SOVA_PROJECT_SLUG ? "/p/" + window.SOVA_PROJECT_SLUG + "/api"' in resp.text
        )
        assert 'href="/p/alpha/work"' in resp.text
        assert "window.SOVA_DISPLAY = {" in resp.text
        assert "sova_csrf=" in resp.headers["set-cookie"]

    async def test_a_project_sidebar_carries_its_prefix(self, multi_client: AsyncClient) -> None:
        hrefs = _sidebar_hrefs((await multi_client.get("/p/alpha/work")).text)
        assert "/p/alpha/work" in hrefs
        assert "/setup" in hrefs
        assert not any(h in ("/work", "/settings") for h in hrefs)

    async def test_a_project_manifest_starts_on_its_own_home_page(self, multi_client: AsyncClient) -> None:
        manifest = (await multi_client.get("/p/alpha/manifest.webmanifest")).json()
        assert manifest["start_url"] == "/p/alpha/phone"
        assert manifest["id"] == "/p/alpha/phone"
        assert manifest["name"] == "SOVA project-alpha"
        html = (await multi_client.get("/p/alpha/work")).text
        assert '<link rel="manifest" href="/p/alpha/manifest.webmanifest">' in html

    async def test_an_unknown_project_has_no_manifest(self, multi_client: AsyncClient) -> None:
        assert (await multi_client.get("/p/nope/manifest.webmanifest")).status_code == 404

    async def test_an_unreadable_registry_still_serves_a_manifest_named_by_the_slug(
        self, multi_client: AsyncClient
    ) -> None:
        from unittest.mock import patch

        from sova.config.registry import RegistryUnreadableError

        with patch(
            "sova.dashboard.app.get_project_path", side_effect=RegistryUnreadableError(Path("/x/projects.json"))
        ):
            resp = await multi_client.get("/p/alpha/manifest.webmanifest")
        assert resp.status_code == 200
        assert resp.json()["name"] == "SOVA alpha"

    async def test_project_lifecycle_renders(self, multi_client: AsyncClient) -> None:
        resp = await multi_client.get("/p/alpha/lifecycle/42")
        assert resp.status_code == 200
        assert "Issue " in resp.text and "#42" in resp.text

    async def test_uninstall_without_remove_files_only_unregisters(self, multi_client: AsyncClient) -> None:
        from unittest.mock import Mock

        with patch("sova.cli.commands.project._uninstall", new_callable=Mock) as mock_uninstall:
            resp = await multi_client.post("/api/projects/uninstall", json={"slug": "Alpha", "remove_files": False})
        assert resp.status_code == 200
        assert resp.json() == {"removed": True, "files_cleaned": False}
        mock_uninstall.assert_not_called()
        assert (await multi_client.get("/p/alpha/work")).status_code == 404

    async def test_uninstall_whose_file_removal_exits_still_unregisters(self, multi_client: AsyncClient) -> None:
        from unittest.mock import Mock

        with patch("sova.cli.commands.project._uninstall", new_callable=Mock, side_effect=SystemExit(1)):
            resp = await multi_client.post("/api/projects/uninstall", json={"slug": "alpha", "remove_files": True})
        assert resp.status_code == 200
        assert resp.json() == {"removed": True, "files_cleaned": False}

    async def test_uninstall_with_a_failed_removal_reports_files_not_cleaned(self, multi_client: AsyncClient) -> None:
        from unittest.mock import Mock

        with patch("sova.cli.commands.project._uninstall", new_callable=Mock, return_value=["CLAUDE.md"]):
            resp = await multi_client.post("/api/projects/uninstall", json={"slug": "alpha", "remove_files": True})
        assert resp.json() == {"removed": True, "files_cleaned": False}

    async def test_register_with_an_invalid_slug_is_400(self, multi_client: AsyncClient, setup_root_tmp: Path) -> None:
        (setup_root_tmp / "gamma").mkdir()
        with patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock) as init_db:
            resp = await multi_client.post(
                "/api/projects/register", json={"path": str(setup_root_tmp / "gamma"), "slug": "!!!"}
            )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Invalid project slug"
        init_db.assert_not_awaited()

    async def test_register_inside_setup_roots_uses_the_resolved_path(
        self, multi_client: AsyncClient, setup_root_tmp: Path
    ) -> None:
        project = setup_root_tmp / "gamma"
        project.mkdir()
        with patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock) as init_db:
            resp = await multi_client.post(
                "/api/projects/register", json={"path": f"{setup_root_tmp}/x/../gamma/", "slug": "gamma"}
            )
        assert resp.status_code == 200
        assert resp.json() == {"slug": "gamma", "path": str(project.resolve())}
        init_db.assert_awaited_once_with(project.resolve())

        # A project whose old config file cannot be imported is registered, and the answer names the file.
        failure = LegacyConfigError(project / LEGACY_CONFIG_FILE, "the file is not valid TOML")
        with (
            patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock),
            patch("sova.dashboard.app.import_legacy_config", side_effect=failure),
        ):
            broken = await multi_client.post("/api/projects/register", json={"path": str(project), "slug": "gamma"})
        assert broken.status_code == 200
        assert broken.json()["warning"] == "Could not import sova.toml into the settings database; run sova doctor"

    async def test_register_an_already_registered_path_keeps_its_slug(
        self, multi_client: AsyncClient, setup_root_tmp: Path
    ) -> None:
        with patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock):
            resp = await multi_client.post(
                "/api/projects/register", json={"path": str(setup_root_tmp / "project-alpha"), "slug": "alpha"}
            )
        assert resp.status_code == 200
        assert resp.json()["slug"] == "alpha"

    @pytest.mark.parametrize("case", ["outside", "outside-slash", "dotdot", "symlink", "file", "missing"])
    async def test_register_a_bad_path_is_one_generic_400(
        self, multi_client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
    ) -> None:
        allowed = tmp_path / "allowed"
        outside = tmp_path / "outside"
        allowed.mkdir()
        outside.mkdir()
        (allowed / "notes.txt").write_text("x", encoding="utf-8")
        (allowed / "escape").symlink_to(outside, target_is_directory=True)
        monkeypatch.setenv("SOVA_DASHBOARD_SETUP_ROOTS", f'["{allowed}"]')
        path = {
            "outside": str(outside),
            "outside-slash": f"{outside}/",
            "dotdot": f"{allowed}/../outside",
            "symlink": str(allowed / "escape"),
            "file": str(allowed / "notes.txt"),
            "missing": str(allowed / "missing"),
        }[case]
        with patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock) as init_db:
            resp = await multi_client.post("/api/projects/register", json={"path": path})
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Path is not a project directory the dashboard may register"
        init_db.assert_not_awaited()

    @pytest.mark.parametrize("path", ["", "   ", ".", "sub", "./sub"])
    async def test_register_an_empty_or_relative_path_is_the_generic_400(
        self, multi_client: AsyncClient, setup_root_tmp: Path, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        """Resolved against the working directory, these would name a directory inside the setup roots."""
        (setup_root_tmp / "sub").mkdir()
        monkeypatch.chdir(setup_root_tmp)
        with patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock) as init_db:
            resp = await multi_client.post("/api/projects/register", json={"path": path})
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Path is not a project directory the dashboard may register"
        init_db.assert_not_awaited()

    async def test_register_a_directory_that_vanishes_is_the_generic_path_400(
        self, multi_client: AsyncClient, setup_root_tmp: Path
    ) -> None:
        """Only a bad slug says "Invalid project slug"; any other registry ValueError is the path 400."""
        project = setup_root_tmp / "vanishing"
        project.mkdir()
        with (
            patch("sova.config.registry.register_project", side_effect=ValueError("Not a directory: x")),
            patch("sova.dashboard.app.init_db_for_project", new_callable=AsyncMock) as init_db,
        ):
            resp = await multi_client.post("/api/projects/register", json={"path": str(project), "slug": "ok"})
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Path is not a project directory the dashboard may register"
        init_db.assert_not_awaited()

    async def test_collect_supervisor_configs_skips_nonexistent(self, tmp_path):
        """_collect_supervisor_configs skips directories that don't exist."""
        from sova.dashboard.app import _collect_supervisor_configs

        result = _collect_supervisor_configs({"gone": str(tmp_path / "nonexistent")})
        assert result == []


# ---------------------------------------------------------------------------
# WebSocket agent status
# ---------------------------------------------------------------------------


def _ws_headers(app: FastAPI) -> dict[str, str]:
    """Origin header a browser on the dashboard's own address would send."""
    return {"origin": sorted(app.state.allowed_origins)[0]}


class TestHubDatabaseIsolation:
    """One database per project: a hub refuses to serve several projects from one SOVA_DATABASE_URL."""

    def test_create_app_refuses_two_projects_with_a_database_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.config import registry

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        for name in ("alpha", "beta"):
            (tmp_path / name).mkdir()
            registry.register_project(tmp_path / name, slug=name)
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://db.example/sova")

        with pytest.raises(SystemExit):
            create_app(multi_project=True)
        assert registry.SHARED_DATABASE_MESSAGE in capsys.readouterr().err

    async def test_one_project_starts_and_registering_a_second_answers_409(self, setup_root_tmp: Path) -> None:
        """reset_db_rows sets SOVA_DATABASE_URL; exactly one registered project is still a valid hub.

        Registration only accepts a path inside the setup roots, so `setup_root_tmp` allows `tmp_path`.
        """
        tmp_path = setup_root_tmp
        from sova.config import registry

        assert os.environ.get("SOVA_DATABASE_URL")
        for name in ("alpha", "beta"):
            (tmp_path / name).mkdir()
        registry.register_project(tmp_path / "alpha", slug="alpha")

        app = create_app(multi_project=True)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.post("/api/projects/register", json={"path": str(tmp_path / "beta")})

        assert resp.status_code == 409
        assert resp.json()["detail"] == registry.SHARED_DATABASE_MESSAGE
        assert list(registry.list_projects()) == ["alpha"]


class TestHubWatchdogs:
    """The hub starts an agent watchdog for every registered project, each from that project's own config."""

    async def test_one_projects_watchdog_failing_to_start_does_not_stop_the_others(self, tmp_path: Path) -> None:
        import sova.dashboard.app as app_module
        from sova.config.models import ProjectConfig, WatchdogConfig
        from sova.dashboard.services import daemon_registry
        from sova.supervisor.watchdog import AgentWatchdog

        projects = {name: str(tmp_path / name) for name in ("bad", "good")}
        for path in projects.values():
            Path(path).mkdir()
        cfg = ProjectConfig(watchdog=WatchdogConfig(enabled=True))
        real_init = AgentWatchdog.__init__

        def _init(self: AgentWatchdog, *args: object, **kwargs: object) -> None:
            if kwargs.get("slug") == "bad":
                raise ValueError("invalid memory_guard value")
            real_init(self, *args, **kwargs)

        previous = daemon_registry.get_daemon_components()
        daemon_registry.set_daemon_components({})
        watchdogs = []
        try:
            with (
                patch.object(app_module, "list_projects", return_value=projects),
                patch.object(app_module, "_try_load_config", return_value=cfg),
                patch.object(AgentWatchdog, "__init__", _init),
                patch("sova.supervisor.watchdog.AgentWatchdog._run_loop", new=AsyncMock()),
            ):
                app_module._register_hub_daemons(cfg)
                watchdogs = app_module._start_watchdogs(tmp_path, cfg, is_multi=True)

            assert [w._slug for w in watchdogs] == ["good"]
            states = {name: daemon_health.snapshot(Path(path))["watchdog"]["state"] for name, path in projects.items()}
            assert states == {"bad": "stalled", "good": "starting"}
        finally:
            for watchdog in watchdogs:
                await watchdog.stop()
            daemon_registry.set_daemon_components(previous)


class TestHubDaemonRegistration:
    """The hub records what it should run before it starts anything, for /api/health."""

    def test_every_daemon_is_recorded_from_each_projects_own_switches(self, tmp_path: Path) -> None:
        import sova.dashboard.app as app_module
        from sova.config.models import (
            OversightConfig,
            PRMonitorConfig,
            ProjectConfig,
            SupervisorConfig,
            WatchdogConfig,
        )

        projects = {name: str(tmp_path / name) for name in ("on", "off", "broken", "no_database")}
        for path in projects.values():
            Path(path).mkdir()
        projects["gone"] = str(tmp_path / "gone")
        on = {
            "supervisor": SupervisorConfig(enabled=True, poll_interval_seconds=77),
            "watchdog": WatchdogConfig(enabled=True),
        }
        monitor = PRMonitorConfig(enabled=True)
        no_database = ProjectConfig(pr_monitor=monitor)
        no_database.mark_stored_settings_missing()
        configs = {
            projects["on"]: ProjectConfig(github_repo="o/r", pr_monitor=monitor, **on),
            projects["off"]: ProjectConfig(pr_monitor=monitor),  # on, but with no repository to monitor
            projects["broken"]: None,
            projects["no_database"]: no_database,
        }

        with (
            patch.object(app_module, "list_projects", return_value=projects),
            patch.object(app_module, "_try_load_config", side_effect=lambda p: configs[str(p)]),
        ):
            app_module._register_hub_daemons(ProjectConfig(oversight=OversightConfig(enabled=False)))

        def states(name: str) -> dict[str, str]:
            return {d: report["state"] for d, report in daemon_health.snapshot(Path(projects[name])).items()}

        assert states("on") == {
            "supervisor": "starting",
            "pr_monitor": "starting",
            "merge_queue_monitor": "starting",
            "review_requests": "off",
            "watchdog": "starting",
        }
        assert daemon_health.snapshot(Path(projects["on"]))["supervisor"]["interval_s"] == 77
        assert states("off") == dict.fromkeys(states("on"), "off")
        # Settings nobody could read: whether the daemons should run is unknown, so none of them may read as off.
        for name in ("broken", "no_database", "gone"):
            assert states(name) == dict.fromkeys(states("on"), "starting")
        assert {name: report["state"] for name, report in daemon_health.snapshot(None).items()} == {
            "liveness_sweep": "starting",
            "recovery": "starting",
            "oversight": "off",
        }

    @pytest.mark.usefixtures("_dispose_project_engines")
    async def test_a_supervisor_that_cannot_start_is_reported_and_leaves_the_hub_running(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sova.config.registry as reg_mod
        from sova.supervisor.daemon import SupervisorDaemon

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "registry")
        monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "registry" / "projects.json")
        good, bad = tmp_path / "good", tmp_path / "bad"
        for project in (bad, good):
            seed_project_settings(project, {"supervisor.enabled": True})
            reg_mod.register_project(project, slug=project.name)
        real_start = SupervisorDaemon.start

        def start(self: SupervisorDaemon) -> object:
            if self._project_dir == bad:
                raise RuntimeError("cannot start")
            return real_start(self)

        app = create_app(multi_project=True)
        with (
            patch("sova.utils.logging.setup_logging"),
            patch.object(SupervisorDaemon, "start", start),
            patch.object(SupervisorDaemon, "_poll_once", AsyncMock(return_value={})),
        ):
            async with app.router.lifespan_context(app):
                assert daemon_health.snapshot(bad)["supervisor"]["state"] == "stalled"
                assert daemon_health.snapshot(good)["supervisor"]["state"] in ("starting", "ok")
                assert daemon_health.snapshot(good)["pr_monitor"]["state"] == "off"  # no repository configured
        # Cleared at shutdown: the tasks it cancelled are not daemons that died.
        assert daemon_health.snapshot(good) == {}
        assert daemon_health.snapshot(None) == {}


class TestWebSocketAgentStatus:
    @pytest.fixture(autouse=True)
    def _no_sidebar_builds(self):
        """These tests drive the status tick; the activity and handoff builders open a project DB of their own, and the
        work-items refresh would call the tracker."""
        from sova.dashboard.routers import agents as agents_router

        with (
            patch.object(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"})),
            patch.object(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"})),
            patch.object(agents_router, "_refresh_work_items_snapshot", AsyncMock()),
        ):
            yield

    def test_websocket_error_handling(self) -> None:
        """When get_all_agent_statuses raises, endpoint sends a distinct status_unavailable message, not empty runs."""
        from unittest.mock import AsyncMock, patch

        from starlette.testclient import TestClient

        app = create_app(multi_project=False)
        client = TestClient(app)
        with (
            patch(
                "sova.runs.status.get_all_agent_statuses",
                new_callable=AsyncMock,
                side_effect=RuntimeError("DB failure"),
            ),
            client.websocket_connect("/api/ws/agents/status", headers=_ws_headers(app)) as ws,
        ):
            data = ws.receive_json()
            assert data["type"] == "status_unavailable"
            assert "runs" not in data

    @pytest.mark.parametrize("origin", [None, "null", "http://localhost:1"])
    def test_websocket_rejects_missing_null_or_wrong_port_origin(self, origin: str | None) -> None:
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        app = create_app(multi_project=False)
        client = TestClient(app)
        headers = {} if origin is None else {"origin": origin}
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/api/ws/agents/status", headers=headers),
        ):
            pass
        assert exc_info.value.code == 1008

    def test_websocket_fails_closed_on_non_loopback_bind_without_secret(self) -> None:
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        app = create_app(multi_project=False, host="0.0.0.0")
        client = TestClient(app)
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/api/ws/agents/status", headers=_ws_headers(app)),
        ):
            pass
        assert exc_info.value.code == 1008

    def test_websocket_accepts_ipv6_loopback_origin(self) -> None:
        from starlette.testclient import TestClient

        app = create_app(multi_project=False, host="::1", port=8111)
        assert "http://[::1]:8111" in app.state.allowed_origins
        client = TestClient(app)
        with client.websocket_connect("/api/ws/agents/status", headers={"origin": "http://[::1]:8111"}) as ws:
            assert ws.receive_json()["type"] == "status_update"

    async def test_agent_finished_reaches_subscriber_despite_unresolved_project_dir(self, tmp_path: Path) -> None:
        """ws_agent_status() registers under get_project_dir() or get_default_project_dir()
        (resolved), but a broadcaster can reach the same project through a different,
        unresolved-but-equivalent form (e.g. AgentState.project_dir's default_factory=Path.cwd,
        or any caller that never called .resolve()). Before _normalize_project_key(), the two
        sides landed in different _ConnectionManager groups and broadcast_event() silently
        dropped agent_finished (and graph_invalidated) for every subscriber (#1051 review,
        verified empirically against a real single-project deployment).
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.dashboard.routers.agents import _ConnectionManager
        from sova.runs.finalize import _announce_agent_finished
        from sova.runs.pool import AgentState

        mgr = _ConnectionManager()
        resolved_dir = (tmp_path / "sova-test-project-1051-ws").resolve()
        unresolved_equivalent = resolved_dir / "sub" / ".."
        assert unresolved_equivalent != resolved_dir
        assert unresolved_equivalent.resolve() == resolved_dir

        ws = MagicMock()
        ws.send_json = AsyncMock()
        dummy_task = MagicMock()
        dummy_task.done.return_value = False
        with patch("asyncio.create_task", side_effect=closing_stand_in(dummy_task)):
            mgr.connect(ws, resolved_dir)

        mock_process = MagicMock()
        agent = AgentState(
            run_id=9001,
            issue="900",
            role="developer",
            process=mock_process,
            project_dir=unresolved_equivalent,
        )

        with patch("sova.dashboard.routers.agents._ws_manager", mgr):
            await _announce_agent_finished(agent, status_changed=True, status="done")

        sent = [c.args[0] for c in ws.send_json.await_args_list]
        assert sent[0]["type"] == "agent_finished"
        assert sent[0]["run_id"] == 9001
        assert sent[0]["status"] == "done"
        assert sent[1] == {"type": "graph_invalidated"}

    @staticmethod
    def _slug_socket(slug: str | None) -> MagicMock:
        ws = MagicMock()
        ws.path_params = {} if slug is None else {"slug": slug}
        return ws

    def test_ws_slug_project_dir_resolves_a_registered_slug(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.agents import _ws_slug_project_dir

        with patch("sova.config.registry.get_project_path", return_value=tmp_path) as lookup:
            assert _ws_slug_project_dir(self._slug_socket("proj-a")) == tmp_path
        lookup.assert_called_once_with("proj-a")

    @pytest.mark.parametrize("slug_resolves", [True, False])
    async def test_ws_agent_status_registers_under_the_slug_project(self, tmp_path: Path, slug_resolves: bool) -> None:
        """A /p/{slug}/api socket subscribes to its own project, not the default one the run-detail page never sees."""
        from fastapi import WebSocketDisconnect

        from sova.dashboard.routers import agents as agents_router

        slug_dir = tmp_path / "slug-project"
        slug_dir.mkdir()
        default_dir = tmp_path / "default-project"
        ws = self._slug_socket("proj-a")
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(side_effect=WebSocketDisconnect())
        mgr = MagicMock()
        with (
            patch.object(agents_router, "validate_websocket_origin", return_value=True),
            patch.object(agents_router, "_ws_manager", mgr),
            patch("sova.config.registry.get_project_path", return_value=slug_dir if slug_resolves else None),
            patch("sova.config.context.resolve_project_dir_or_none", return_value=default_dir),
        ):
            await agents_router.ws_agent_status(ws)
        expected = slug_dir if slug_resolves else default_dir
        mgr.connect.assert_called_once_with(ws, expected, "proj-a" if slug_resolves else None)
        mgr.disconnect.assert_called_once_with(ws, expected)


class TestSingleProjectStartupResourceCleanup:
    """Single-project startup must also run cleanup_old_resources (issue #1208)."""

    async def test_startup_cleans_up_old_resources(self, tmp_path: Path) -> None:
        """ASGITransport never drives the lifespan protocol, so enter it directly."""
        (tmp_path / ".claude").mkdir()
        app = create_app(project_dir=tmp_path)
        with (
            patch("sova.utils.logging.setup_logging"),
            patch.object(maintenance_service, "cleanup_old_resources", new=AsyncMock(return_value=0)) as mock_cleanup,
        ):
            async with app.router.lifespan_context(app):
                pass

        mock_cleanup.assert_any_call(tmp_path.resolve())


# ---------------------------------------------------------------------------
# CSRF/origin guard (sova/dashboard/security.py, issue #931)
# ---------------------------------------------------------------------------


class TestDashboardCsrfGuard:
    @pytest.mark.parametrize(
        ("host", "fail_closed"),
        [
            pytest.param("192.168.1.5", False, id="nonloopback-bind-is-not-fail-closed"),
            # A wildcard bind has no origin a real browser could ever send, so a configured secret must not
            # unlock it (issue #1020 review).
            pytest.param("0.0.0.0", True, id="wildcard-bind-is-still-fail-closed"),
            pytest.param("::", True, id="ipv6-wildcard-bind-is-still-fail-closed"),
        ],
    )
    async def test_nonloopback_bind_with_secret(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str, fail_closed: bool
    ) -> None:
        monkeypatch.setenv("SOVA_DASHBOARD_CSRF_SECRET", _STRONG_SECRET)
        app = create_app(project_dir=tmp_path, host=host, port=8111)
        assert app.state.is_loopback_bind is False
        assert app.state.csrf_fail_closed is fail_closed

    async def test_port_env_beats_the_stored_port(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        seed_project_settings(tmp_path, {"dashboard.port": 8111})
        monkeypatch.setenv("SOVA_DASHBOARD_PORT", "9123")
        app = create_app(project_dir=tmp_path, host="127.0.0.1")
        assert "http://127.0.0.1:9123" in app.state.allowed_origins

    async def test_invalid_port_env_is_a_config_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-numeric SOVA_DASHBOARD_PORT fails like any invalid setting, stored port or not.

        It used to be silently ignored whenever a stored dashboard.port outranked the env var.
        """
        seed_project_settings(tmp_path, {"dashboard.port": 8111})
        monkeypatch.setenv("SOVA_DASHBOARD_PORT", "not-a-port")
        with pytest.raises(SystemExit):
            create_app(project_dir=tmp_path, host="127.0.0.1")

    async def test_default_bind_matches_127_0_0_1_and_localhost_origins(self, tmp_path: Path) -> None:
        app = create_app(project_dir=tmp_path, port=8111)
        assert "http://127.0.0.1:8111" in app.state.allowed_origins
        assert "http://localhost:8111" in app.state.allowed_origins

    @staticmethod
    def _mount_guarded_route(app) -> None:
        from fastapi import Depends

        @app.post("/__test/guarded", dependencies=[Depends(require_same_origin_csrf)])
        async def _guarded() -> dict:
            return {"ok": True}

    async def test_guarded_route_wildcard_bind_with_secret_still_rejects(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even with a matching cookie/header and a configured secret, a wildcard
        bind must reject: there is no real origin it could ever match (issue
        #1020 review)."""
        monkeypatch.setenv("SOVA_DASHBOARD_CSRF_SECRET", _STRONG_SECRET)
        app = create_app(project_dir=tmp_path, host="0.0.0.0", port=8111)
        self._mount_guarded_route(app)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            ac.cookies.set(CSRF_COOKIE_NAME, "matching-token")
            response = await ac.post(
                "/__test/guarded",
                headers={"Origin": "http://0.0.0.0:8111", CSRF_HEADER_NAME: "matching-token"},
            )
            assert response.status_code == 403


# ---------------------------------------------------------------------------
# Health service / API (#1119)
# ---------------------------------------------------------------------------


@pytest.fixture
def _clear_health_cache():
    from sova.dashboard.services.health_service import _health_checks_cache

    _health_checks_cache.clear()
    yield
    _health_checks_cache.clear()


@pytest.mark.usefixtures("_clear_health_cache")
class TestHealthService:
    async def test_cache_hit_returns_cached_true(self, tmp_path: Path) -> None:
        from sova.dashboard.services import health_service
        from sova.utils.diagnostics import DiagnosticCheck

        mock_run = AsyncMock(return_value=[DiagnosticCheck("git", True, "ok", True)])
        with patch.object(health_service, "run_all_checks", new=mock_run):
            first = await health_service.get_health_checks(tmp_path)
            second = await health_service.get_health_checks(tmp_path)

        assert first["cached"] is False
        assert second["cached"] is True
        assert second["checked_at"] == first["checked_at"]
        assert mock_run.call_count == 1

    async def test_concurrent_uncached_requests_share_one_probe(self, tmp_path: Path) -> None:
        """Single-flight lock: two concurrent calls racing a cold cache must
        not each run run_all_checks(), mirroring setup_service's auth-status cache."""
        from sova.dashboard.services import health_service
        from sova.utils.diagnostics import DiagnosticCheck

        probe_count = 0

        async def _slow_checks(project_dir: Path):
            nonlocal probe_count
            probe_count += 1
            await asyncio.sleep(0.05)
            return [DiagnosticCheck("git", True, "ok", True)]

        with patch.object(health_service, "run_all_checks", new=_slow_checks):
            first, second = await asyncio.gather(
                health_service.get_health_checks(tmp_path),
                health_service.get_health_checks(tmp_path),
            )

        assert probe_count == 1
        assert first["checks"] == second["checks"]


@pytest.mark.usefixtures("_clear_health_cache")
class TestHealthChecksAPI:
    async def test_checks_endpoint_returns_serialized_results(self, client: AsyncClient) -> None:
        from sova.dashboard.services import health_service
        from sova.utils.diagnostics import DiagnosticCheck

        checks = [DiagnosticCheck("git", True, "git version 2.43.0", True)]
        with patch.object(health_service, "run_all_checks", new=AsyncMock(return_value=checks)):
            resp = await client.get("/api/health/checks")

        assert resp.status_code == 200
        data = resp.json()
        assert data["checks"] == [{"name": "git", "passed": True, "detail": "git version 2.43.0", "required": True}]
        assert data["cached"] is False

    async def test_checks_endpoint_never_500s_on_internal_failure(self, client: AsyncClient) -> None:
        from sova.dashboard.services import health_service

        with patch.object(health_service, "run_all_checks", new=AsyncMock(side_effect=RuntimeError("boom"))):
            resp = await client.get("/api/health/checks")

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["checks"]) == 1
        assert data["checks"][0]["passed"] is False

    async def test_project_endpoint_reports_the_served_project_dir(self, client: AsyncClient) -> None:
        # The MCP operator client (sova/mcp/operator.py) reads this key to confirm it reached the project it
        # means before sending a project-scoped call; renaming or dropping it breaks that check.
        resp = await client.get("/api/health/project")

        assert resp.status_code == 200
        data = resp.json()
        assert list(data) == ["project_dir"]
        assert Path(data["project_dir"]).is_absolute()

    async def test_push_endpoint_reports_this_projects_delivery_state_without_the_channel(
        self, client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.config.models import NotificationConfig
        from sova.ipc import notifications

        config = MagicMock(
            notification=NotificationConfig(
                ntfy_url="https://user:pw@ntfy.example.com", ntfy_topic="secret-topic", ntfy_token="tk_secret"
            )
        )
        # Serve a throwaway project that has a `.claude/`, so the shared state file is exercised without ever
        # touching a real checkout's push record.
        project_dir = tmp_path / "served"
        (project_dir / ".claude").mkdir(parents=True)
        monkeypatch.setattr("sova.runs.pool.get_default_project_dir", lambda: project_dir)
        assert Path((await client.get("/api/health/project")).json()["project_dir"]) == project_dir.resolve()
        notifications.record_push_result(project_dir, False)
        notifications.record_push_result(project_dir, False)
        with patch("sova.dashboard.routers.health.load_config", return_value=config):
            resp = await client.get("/api/health/push")

        assert resp.status_code == 200
        data = resp.json()
        assert data["configured"] is True
        assert data["consecutive_failures"] == 2
        assert data["last_success_at"] is None
        assert data["last_failure_at"] is not None
        for secret in ("pw", "ntfy.example.com", "secret-topic", "tk_secret"):
            assert secret not in resp.text

    @pytest.mark.parametrize(("error", "status"), [(ValueError("unparsable"), 400), (OSError("disk"), 503)])
    async def test_push_endpoint_maps_an_unloadable_config_like_every_route(
        self, client: AsyncClient, error: Exception, status: int
    ) -> None:
        with patch("sova.dashboard.routers.health.load_config", side_effect=error):
            resp = await client.get("/api/health/push")

        assert resp.status_code == status
        assert str(error) not in resp.text
