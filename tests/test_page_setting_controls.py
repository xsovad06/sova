"""Pages carry their own setting controls (#1461): each renders placeholders that the core scripts'
mountSettingControls() (core/setting-controls.js) turns into settingSwitch()/settingStepper() controls, labelled from
the settings registry so they read the same as the Settings page.

The controls' save, pending, error and revert behavior is tested in test_setting_controls.py;
these tests check that each page declares the right keys and drops the old instructions.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from sova.dashboard.settings_meta import get_meta
from tests.conftest import csrf_request_headers as _csrf_request_headers
from tests.conftest import page_source

pytestmark = pytest.mark.usefixtures("reset_db_rows")

SUPERVISOR_SWITCHES = (
    "supervisor.auto_triage",
    "supervisor.auto_research",
    "supervisor.auto_develop",
    "supervisor.auto_address_review",
    "supervisor.auto_review",
    "supervisor.auto_integrate",
    "supervisor.auto_rebase",
    "supervisor.require_approval",
    "supervisor.respect_dependencies",
    "supervisor.respect_ownership",
    "supervisor.file_overlap_gate",
    "supervisor.llm_planning",
    "supervisor.auto_queue",
)


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=dashboard_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        ac.headers.update(_csrf_request_headers(ac))
        yield ac


_STATIC = Path(__file__).parent.parent / "sova" / "dashboard" / "static"
_WORK_JS_DIR = _STATIC / "js" / "pages" / "work"
_HEADER_JS = _WORK_JS_DIR / "header.js"
_TEMPLATES = Path(__file__).parent.parent / "sova" / "dashboard" / "templates"


def _switch_keys(html: str) -> list[str]:
    return re.findall(r'data-setting-switch="([^"]+)"', html)


def _stepper(html: str, key: str) -> str:
    match = re.search(r'<span[^>]*data-setting-stepper="' + re.escape(key) + r'"[^>]*>', html)
    assert match, f"no stepper placeholder for {key}"
    return match.group(0)


class TestSupervisorPage:
    async def test_shows_the_on_off_switch_and_all_13_switches(self, client: AsyncClient) -> None:
        html = (await client.get("/supervisor")).text

        keys = _switch_keys(html)
        assert keys[0] == "supervisor.enabled", "the on/off switch sits in the header, before the panel"
        assert sorted(keys[1:]) == sorted(SUPERVISOR_SWITCHES)

    async def test_switch_labels_come_from_the_settings_registry(self, client: AsyncClient) -> None:
        html = (await client.get("/supervisor")).text

        for key in SUPERVISOR_SWITCHES:
            meta = get_meta(key)
            assert meta is not None, key
            assert f'data-setting-switch="{key}" data-label="{meta.label}"' in html

    async def test_on_off_saves_through_the_settings_path_only(self, client: AsyncClient) -> None:
        """The save starts or stops the daemon itself; separate start/stop calls would race it."""
        source = page_source("supervisor")
        # The rendered page too: a partial or macro it includes is not in the page source.
        html = (await client.get("/supervisor")).text

        assert "mountSettingControls(document" in source
        for text in (source, html):
            assert "/supervisor/start" not in text
            assert "/supervisor/stop" not in text
            assert "toggleSupervisor" not in text


class TestWorkPage:
    async def test_shows_running_of_limit_instead_of_free_slots(self, client: AsyncClient) -> None:
        html = (await client.get("/work")).text

        assert 'id="hdr-agents-running"' in html
        assert 'id="hdr-agents-limit"' in html
        assert 'id="slots-info"' not in html


class TestCostsPage:
    async def test_header_has_the_per_issue_spending_limit_in_5_usd_steps(self, client: AsyncClient) -> None:
        html = (await client.get("/costs")).text

        tag = _stepper(html, "agent.max_issue_budget")
        assert 'data-min="5"' in tag
        assert 'data-step="5"' in tag
        assert 'data-prefix="$"' in tag
        assert "mountSettingControls(document)" in page_source("costs")


class TestCodeRabbitSwitch:
    async def test_the_header_tile_hosts_the_review_trigger_switch(self, client: AsyncClient) -> None:
        html = (await client.get("/work")).text

        assert "cr-quota-widget" not in html
        opening = re.search(r'<div\b[^>]*id="hdr-coderabbit-tile"[^>]*>', html)
        assert opening, "the header carries the CodeRabbit tile"
        assert re.search(r"\shidden(?=[\s=>])", opening.group(0)), "hidden until the project is known to use CodeRabbit"
        assert 'id="hdr-coderabbit-switch"' in html[opening.end() :]
        header_js = _HEADER_JS.read_text(encoding="utf-8")
        assert "settingSwitch('external_reviews.coderabbit.trigger_review'" in header_js

    def test_the_other_tiles_take_the_room_a_hidden_tile_leaves(self) -> None:
        """No CodeRabbit tile when it is not in external_reviews.tools (header.js hides it, see the tile-state
        scenario in test_dashboard_agents_modules): the header is a wrapping flex row and every tile grows, so the
        rest fill the row instead of leaving a fixed gap."""
        template = (_TEMPLATES / "work.html").read_text(encoding="utf-8")
        css = (_STATIC / "style.css").read_text(encoding="utf-8")

        assert re.search(r'<section id="work-header" class="[^"]*\bflex\b[^"]*\bflex-wrap\b', template)
        assert not re.search(r"grid-cols-\d", template[: template.index("</section>")]), "a fixed grid keeps the gap"
        for tile in ("narrow", "mid", "wide"):
            match = re.search(r"\.sova-work-stat-" + tile + r"\s*\{\s*flex:\s*([\d.]+)", css)
            assert match, f"the {tile} tile needs a flex-grow rule"
            assert float(match.group(1)) > 0, f"the {tile} tile must grow into freed space"
        assert re.search(r"\.sova-work-stat\[hidden\]\s*\{\s*display:\s*none", css), "a hidden tile takes no room"

    def test_the_old_quota_widget_and_its_script_are_gone(self) -> None:
        sources = [
            _TEMPLATES / "work.html",
            *sorted(_WORK_JS_DIR.glob("*.js")),
            *sorted((_STATIC / "js" / "pages" / "agents").glob("*.js")),
        ]
        for path in sources:
            text = path.read_text(encoding="utf-8")
            for gone in ("_loadCrQuota", "_syncCrQuota", "sync-cr-quota", "cr-quota"):
                assert gone not in text, f"{path.name} still has {gone}"
        header = _HEADER_JS.read_text(encoding="utf-8")
        assert "300000" not in header, "the quota no longer polls every 5 minutes"
        assert "5 * 60 * 1000" not in header, "the quota no longer polls every 5 minutes"


class TestCodeRabbitAvailableWording:
    def test_work_supervisor_and_home_share_the_unlimited_and_available_wording(self) -> None:
        """One phrase for no limit ("No limit") and one for the figure ("N of M available") on every display."""
        header = _HEADER_JS.read_text(encoding="utf-8")
        supervisor = page_source("supervisor")
        home = page_source("home")

        for name, text in (("header.js", header), ("supervisor", supervisor), ("home", home)):
            assert "'No limit'" in text, f"{name} words an unlimited quota as No limit"
            assert "Unlimited" not in text, f"{name}: Unlimited would differ from the other displays"
        assert "' available'" in home, "home words the figure as available"
        assert "of ${limit} available" in supervisor, "supervisor words the figure as available"
        assert "' available" in header, "the Work tile reads 'of M available ...'"


class TestOversightPage:
    async def test_header_switch_replaces_the_disabled_banner(self, client: AsyncClient) -> None:
        html = (await client.get("/oversight")).text

        assert _switch_keys(html) == ["oversight.enabled"]
        assert 'id="disabled-banner"' not in html
        assert "Enable it in Settings" not in html
        assert "/settings#oversight" in html, "the page keeps its Settings link"

    def test_starting_label_is_bounded_to_a_window_after_the_enable_save(self) -> None:
        source = page_source("oversight")

        assert "STARTING_WINDOW_MS" in source
        assert "'Not running'" in source, "an enabled agent that is not running is shown, not left as Starting"


class TestDependenciesPage:
    async def test_switch_replaces_the_instruction_and_turning_on_starts_a_scan(self, client: AsyncClient) -> None:
        html = (await client.get("/dependency-health")).text

        assert _switch_keys(html) == ["dependency_health.enabled"]
        assert "in Settings to scan" not in html
        assert "if (on) refreshSnapshot();" in page_source("dependency_health")

    async def test_a_scan_started_by_the_switch_shows_scanning_runs_once_and_reports_failure(
        self, client: AsyncClient
    ) -> None:
        html = (await client.get("/dependency-health")).text
        source = page_source("dependency_health")

        assert 'id="loading-state"' in html
        assert "showState('loading-state')" in source, "the off panel is replaced while the scan runs"
        assert "if (_scanInFlight) return _scanInFlight;" in source, "a second trigger joins the running scan"
        assert "!snapshot.enabled || !!_scanInFlight" in source, "loadAll keeps Rescan disabled mid-scan"
        assert "showToast('Scan failed: '" in source, "a failed scan is visible, not only in the console"


class TestPageKeysSave:
    """Every key a page control writes is saved by POST /settings/config and applies without a restart.

    The service is mocked as in test_settings_api.py's settings route tests: in this harness the write and the
    config read use different stores. The read-back after a save is covered by test_setting_controls.py.
    """

    @pytest.fixture
    def saved(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
        from unittest.mock import AsyncMock, MagicMock

        calls: list[tuple[str, str]] = []

        async def update_config(_project_dir: object, *, key: str, value: str, provider: object = None) -> dict:
            calls.append((key, value))
            return {"status": "ok", "key": key, "value": value}

        monkeypatch.setattr(
            "sova.dashboard.routers.settings.settings_service",
            MagicMock(update_config=AsyncMock(side_effect=update_config)),
        )
        monkeypatch.setattr("sova.runs.pool.sync_max_concurrent", lambda *a, **kw: None)
        return calls

    @pytest.mark.parametrize(
        ("key", "value", "sent"),
        [
            ("max_parallel_agents", 3, "3"),
            ("agent.max_issue_budget", 80, "80"),
            ("external_reviews.coderabbit.trigger_review", True, "true"),
            ("dependency_health.enabled", True, "true"),
            ("supervisor.auto_triage", True, "true"),
            ("supervisor.enabled", False, "false"),
            ("oversight.enabled", False, "false"),
        ],
    )
    async def test_saves_and_needs_no_restart(
        self, client: AsyncClient, saved: list[tuple[str, str]], key: str, value: object, sent: str
    ) -> None:
        from unittest.mock import patch

        with patch("sova.dashboard.services.settings_service.reload_all_configs", return_value=None):
            resp = await client.post("/api/settings/config", json={"key": key, "value": value})

        assert resp.status_code == 200
        assert resp.json().get("status") == "ok"
        assert "restart_required" not in resp.json(), f"{key} applies live, so its control must not warn"
        assert saved == [(key, sent)]

    async def test_oversight_switch_starts_and_stops_the_agent(
        self, client: AsyncClient, saved: list[tuple[str, str]]
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.config.models import ProjectConfig

        agent = MagicMock()
        agent.running = False
        agent.stop = AsyncMock(side_effect=lambda: setattr(agent, "running", False))
        agent.start = MagicMock(side_effect=lambda: setattr(agent, "running", True))
        agent.reload_config = MagicMock(side_effect=lambda cfg: setattr(agent, "enabled", cfg.oversight.enabled))

        def config_with(enabled: bool) -> ProjectConfig:
            cfg = ProjectConfig()
            cfg.oversight.enabled = enabled
            return cfg

        with patch("sova.dashboard.services.daemon_registry.get_oversight_agent", return_value=agent):
            with patch("sova.dashboard.services.settings_service.load_config", return_value=config_with(True)):
                on = await client.post("/api/settings/config", json={"key": "oversight.enabled", "value": True})
            assert agent.running is True
            with patch("sova.dashboard.services.settings_service.load_config", return_value=config_with(False)):
                off = await client.post("/api/settings/config", json={"key": "oversight.enabled", "value": False})

        assert agent.running is False
        agent.start.assert_called_once()
        agent.stop.assert_awaited_once()
        for resp in (on, off):
            assert resp.json().get("status") == "ok"
            assert "lifecycle_error" not in resp.json()


def test_a_spending_limit_of_zero_is_refused_with_a_message(tmp_path) -> None:
    """agent.max_issue_budget must be above 0; the Costs stepper shows the message and returns to the stored value."""
    from decimal import Decimal

    from sova.dashboard.services.settings_service import _validate_config_consistency

    assert _validate_config_consistency(tmp_path, "agent.max_issue_budget", Decimal("0"))
    assert _validate_config_consistency(tmp_path, "agent.max_issue_budget", Decimal("5")) is None


class TestSingleProjectResolution:
    """In single-project mode (`sova dashboard --project X`) a request carries no project context. The config read
    and the save must both fall back to the startup project, not the server's working directory: otherwise a
    control's read-back after a save shows the defaults of whatever directory the server started in."""

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("get", "/api/settings/config", None),
            ("get", "/api/settings/config/grouped", None),
            ("post", "/api/settings/config", {"key": "max_parallel_agents", "value": 3}),
            ("post", "/api/settings/config/reset", {"key": "max_parallel_agents"}),
        ],
    )
    async def test_uses_the_startup_project_without_a_request_project(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path, method: str, path: str, body: object
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        startup_project = tmp_path / "startup-project"
        seen: list[object] = []
        service = MagicMock(
            get_config=MagicMock(side_effect=lambda project_dir, **_: seen.append(project_dir) or {}),
            _get_raw_config=MagicMock(side_effect=lambda project_dir: seen.append(project_dir) or {}),
            get_secret_locations=MagicMock(return_value={}),
            update_config=AsyncMock(side_effect=lambda project_dir, **kw: seen.append(project_dir) or {"status": "ok"}),
            get_grouped_settings=MagicMock(side_effect=lambda project_dir: seen.append(project_dir) or {"groups": []}),
            reset_config=AsyncMock(side_effect=lambda project_dir, **kw: seen.append(project_dir) or {"status": "ok"}),
        )
        monkeypatch.setattr("sova.dashboard.routers.settings.apply_config_update", AsyncMock())
        monkeypatch.setattr("sova.dashboard.routers.settings.settings_service", service)
        monkeypatch.setattr("sova.dashboard.routers.settings.get_project_dir", lambda: None, raising=False)
        monkeypatch.setattr("sova.dashboard.routers.settings.get_default_project_dir", lambda: startup_project)

        resp = await (client.post(path, json=body) if method == "post" else client.get(path))

        assert resp.status_code == 200
        assert seen, "the endpoint never reached settings_service"
        assert all(p == startup_project for p in seen), seen


class TestStatusPollsDoNotOverwriteASave:
    """A status poll that starts before a save and answers after it carries the pre-save value. The header switch
    must skip that answer (as the Agents page's limit does), or it flips back until the next poll."""

    @pytest.mark.parametrize(
        ("page", "setter"),
        [
            ("oversight", r"enabledSwitch\.sovaSetValue"),
            ("supervisor", r"enabledSwitch\.sovaSetValue"),
            ("dependency_health", r"scanSwitch\.sovaSetValue"),
        ],
    )
    async def test_the_poll_compares_the_save_count_before_pushing_its_value(
        self, client: AsyncClient, page: str, setter: str
    ) -> None:
        source = page_source(page)

        assert re.search(r"(const|var) savesBefore = settingSaveCount\(\);", source)
        assert re.search(r"settingSaveCount\(\) === savesBefore\)\s*" + setter, source)
        assert source.index("savesBefore = settingSaveCount()") < source.index("sovaSetValue")
