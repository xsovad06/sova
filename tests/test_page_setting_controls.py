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

from tests.conftest import csrf_request_headers as _csrf_request_headers
from tests.conftest import page_source

pytestmark = pytest.mark.usefixtures("reset_db_rows")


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


class TestCodeRabbitSwitch:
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
            "sova.dashboard.routers.settings.store",
            MagicMock(update_config=AsyncMock(side_effect=update_config)),
        )
        monkeypatch.setattr("sova.runs.pool.sync_max_concurrent", lambda *a, **kw: None)
        return calls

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
