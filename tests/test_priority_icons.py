"""Tests for priority icon static files and rendering."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from sova.adapters.priority import Priority
from sova.dashboard.app import priority_icon
from sova.work.display import display_payload, priorities_payload
from tests.conftest import DASHBOARD_DIR, agents_page_source, page_source
from tests.core_js import core_js

# Derived from the registry, so a new Priority level fails these tests until its icon ships.
_ICON_NAMES = [p.icon for p in Priority]


def _template_source(template: str) -> str:
    """A page's template plus its ES modules, so a check on a moved page still reads the page's JS.

    "agents.html" stands for the Work page, whose modules span pages/agents/ and pages/work/. Any other page with a
    `static/js/pages/<page>/` folder reads through page_source(), so a page moved later needs no edit here.
    """
    if template == "agents.html":
        return agents_page_source()
    stem = template.removesuffix(".html")
    if (DASHBOARD_DIR / "static" / "js" / "pages" / stem).is_dir():
        return page_source(stem)
    return (DASHBOARD_DIR / "templates" / template).read_text(encoding="utf-8")


# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def client(dashboard_app) -> AsyncClient:
    """Create test client."""
    app = dashboard_app
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestPriorityIcons:
    """Test priority icon static files are served correctly."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("icon", _ICON_NAMES)
    async def test_icon_is_served(self, client: AsyncClient, icon: str) -> None:
        resp = await client.get(f"/static/priority/{icon}.svg")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/svg+xml"
        assert b"<svg" in resp.content

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("icon", "color"),
        [
            pytest.param("blocker", b"ff5630", id="blocker-red"),
            pytest.param("undefined", b"7a8699", id="undefined-gray"),
        ],
    )
    async def test_icon_has_color(self, client: AsyncClient, icon: str, color: bytes) -> None:
        resp = await client.get(f"/static/priority/{icon}.svg")
        assert color in resp.content


class TestPriorityIconFiles:
    """Test priority icon files exist and have correct structure."""

    def test_all_icon_files_exist(self) -> None:
        icon_dir = Path(__file__).parent.parent / "sova" / "dashboard" / "static" / "priority"
        assert icon_dir.exists()

        for icon in _ICON_NAMES:
            icon_path = icon_dir / f"{icon}.svg"
            assert icon_path.exists(), f"Missing priority icon: {icon}.svg"
            assert icon_path.stat().st_size > 0, f"Empty priority icon: {icon}.svg"

    @pytest.mark.parametrize("icon", ["blocker", "undefined"])
    def test_icon_structure(self, icon: str) -> None:
        icon_path = Path(__file__).parent.parent / "sova" / "dashboard" / "static" / "priority" / f"{icon}.svg"
        content = icon_path.read_text()

        assert "<svg" in content
        assert 'xmlns="http://www.w3.org/2000/svg"' in content
        assert 'viewBox="0 0 16 16"' in content


class TestPriorityIconGlobal:
    """Test the priority_icon Jinja global (registered in app.py) renders correctly."""

    @pytest.mark.parametrize(
        "priority,expected_icon,expected_alt",
        [
            (None, "undefined", "Undefined"),
            ("", "undefined", "Undefined"),
            ("blocker", "blocker", "Blocker"),
            ("critical", "critical", "Critical"),
            ("high", "high", "High"),
            ("medium", "medium", "Medium"),
            ("low", "low", "Low"),
            ("unknown_value", "undefined", "Undefined"),
        ],
    )
    def test_renders_correct_icon(self, priority: str | None, expected_icon: str, expected_alt: str) -> None:
        html = priority_icon(priority)
        assert f"/static/priority/{expected_icon}.svg" in html
        assert f'alt="{expected_alt} priority"' in html

    def test_case_insensitive(self) -> None:
        html = priority_icon("CRITICAL")
        assert "/static/priority/critical.svg" in html

    def test_custom_size(self) -> None:
        html = priority_icon("high", "12")
        assert 'width="12" height="12"' in html

    def test_not_a_macro_import(self) -> None:
        """priority_icon is a registered Jinja global, not a _components.html macro."""
        components_path = Path(__file__).parent.parent / "sova" / "dashboard" / "templates" / "_components.html"
        content = components_path.read_text()
        assert "macro priority_icon" not in content

    @pytest.mark.parametrize("template", ["supervisor.html", "agents.html", "queue.html"])
    def test_template_uses_shared_priorityIconUrl(self, template: str) -> None:
        """Verify templates call priorityIconUrl (defined in core/priority.js) without redefining it."""
        content = _template_source(template)
        assert "priorityIconUrl(" in content

    @pytest.mark.parametrize("template", ["supervisor.html", "agents.html", "queue.html"])
    def test_template_uses_shared_priorityDisplayName_for_alt_text(self, template: str) -> None:
        """Every client-rendered priority icon's alt text must come from the
        shared priorityDisplayName() helper, so it never disagrees with the
        server-rendered priority_icon() global on the same enum value.
        """
        content = _template_source(template)
        assert "priorityDisplayName(" in content
        assert "function priorityIconUrl" not in content

    def test_shared_helper_in_the_core(self) -> None:
        """priorityIconUrl is defined in core/priority.js and sourced from window.SOVA_DISPLAY.priorities."""
        content = core_js("priority.js")
        assert "function priorityIconUrl(" in content
        assert "priorities" in content
        assert "window.SOVA_DISPLAY" in content or "displayRow(" in content


class TestPrioritiesPayload:
    """The display registry's priority levels, emitted as window.SOVA_DISPLAY.priorities."""

    def test_includes_all_six_levels(self) -> None:
        assert set(priorities_payload()) == {p.value for p in Priority}

    def test_entries_have_the_shape_every_registry_table_has_plus_rank_and_icon(self) -> None:
        """A priority is read through displayRow() like every other value: {label, color}, plus its rank and icon."""
        for value, entry in priorities_payload().items():
            assert set(entry) == {"label", "color", "rank", "icon"}
            assert entry["label"] == Priority(value).display_name

    def test_declaration_order_is_rank_order(self) -> None:
        ranks = [entry["rank"] for entry in priorities_payload().values()]
        assert ranks == sorted(ranks)

    def test_base_html_renders_window_sova_display(self) -> None:
        base_path = Path(__file__).parent.parent / "sova" / "dashboard" / "templates" / "base.html"
        content = base_path.read_text()
        assert "window.SOVA_DISPLAY = " in content

    @pytest.mark.asyncio
    async def test_rendered_page_emits_unescaped_json(self, client: AsyncClient) -> None:
        """Jinja autoescape is on for HTML: if display_json() ever returned a
        plain str instead of Markup, the page would emit HTML-escaped JSON
        (&#34; instead of ") and silently break window.SOVA_DISPLAY for every
        page. Render a real page and check the raw response body.
        """
        resp = await client.get("/work")
        assert resp.status_code == 200
        match = re.search(r"window\.SOVA_DISPLAY = (\{.*?\});\n", resp.text, re.DOTALL)
        assert match is not None, "the page does not assign window.SOVA_DISPLAY"
        assert "&#34;" not in match.group(1)
        assert json.loads(match.group(1)) == display_payload()


class TestUndefinedPriorityRendering:
    """Verify undefined.svg is rendered when priority is missing in JS templates."""

    def test_supervisor_graph_renders_icon_without_priority(self) -> None:
        content = page_source("supervisor")
        idx = content.find("Priority icon at bottom-left")
        assert idx != -1, "Priority icon comment not found in the supervisor page"
        block = content[idx : idx + 400]
        assert "if (n.priority)" not in block, "Supervisor graph still guards icon rendering behind if(n.priority)"

    def test_queue_always_renders_priority_icon(self) -> None:
        content = page_source("queue")
        assert "priority ? '<img" not in content, "Queue page conditionally renders priority icon"

    def test_agents_planner_renders_icon_without_priority(self) -> None:
        content = agents_page_source()
        assert "priorityIconUrl(t.priority)" in content, "Agents template must call priorityIconUrl for planner tasks"
        assert "t.priority ? '<img" not in content, "Agents planner conditionally renders priority icon"
