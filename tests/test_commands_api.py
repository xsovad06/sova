"""Commands API routes: the catalog behind the Commands page.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import AsyncClient
from structlog.testing import capture_logs

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")

_SERVICE = "sova.dashboard.services.command_catalog_service"


# ---------------------------------------------------------------------------
# Commands API
# ---------------------------------------------------------------------------


class TestCommandsAPI:
    async def test_get_command_by_name(self, client):
        """GET /api/commands/{name} returns a single command."""
        resp = await client.get("/api/commands/develop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "develop"
        assert "content" in data
        assert len(data["content"]) > 0
        assert "category" in data

    async def test_get_command_path_traversal(self, client):
        """GET /api/commands/{name} rejects path-traversal names."""
        for name in ["../etc/passwd", "foo/bar", "..\\windows", "name..ext"]:
            resp = await client.get(f"/api/commands/{name}")
            assert resp.status_code in (404, 422), f"Expected 404/422 for {name!r}, got {resp.status_code}"

    @pytest.mark.parametrize(
        ("old", "new"),
        [("/api/roles/commands", "/api/commands"), ("/api/roles/commands/develop", "/api/commands/develop")],
    )
    async def test_the_old_paths_redirect(self, client: AsyncClient, old: str, new: str) -> None:
        resp = await client.get(old)

        assert resp.status_code == 301
        assert resp.headers["location"] == new

    async def test_commands_page(self, client):
        """GET /commands returns the commands browser page."""
        resp = await client.get("/commands")
        assert resp.status_code == 200
        assert "Commands" in resp.text

    async def test_list_commands_without_a_project_ignores_the_cwd(self, client, tmp_path, monkeypatch):
        """No project selected means the canonical catalog only: the cwd's own .claude/commands is not the project's."""
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.mkdir(parents=True)
        (installed_dir / "develop.md").write_text("---\nname: develop\n---\nlocal copy", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sova.dashboard.routers.commands.get_default_project_dir", lambda: None)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp = await client.get("/api/commands")

        assert resp.status_code == 200
        cmd = next(c for c in resp.json()["commands"] if c["name"] == "develop")
        assert cmd["has_local_drift"] is False
        command_catalog_service._cmd_cache.clear()

    async def test_list_commands_symlink_rejected(self, client, tmp_path, monkeypatch):
        """Symlinked command files in the installed directory are skipped."""
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.mkdir(parents=True)
        target = tmp_path / "secret.txt"
        target.write_text("secret data", encoding="utf-8")
        symlink = installed_dir / "evil.md"
        symlink.symlink_to(target)
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp = await client.get("/api/commands")
        assert resp.status_code == 200
        data = resp.json()
        names = {c["name"] for c in data["commands"]}
        assert "evil" not in names
        command_catalog_service._cmd_cache.clear()

    async def test_an_installed_command_that_is_not_utf8_is_skipped(
        self, client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One unreadable file must not turn the whole Commands page into a 500, and the log names it."""
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.mkdir(parents=True)
        (installed_dir / "develop.md").write_bytes(b"---\nname: develop\n---\n\xff\xfe")
        (installed_dir / "review.md").write_text("---\nname: review\n---\nlocal copy", encoding="utf-8")
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        with capture_logs() as logs:
            resp = await client.get("/api/commands")
        command_catalog_service._cmd_cache.clear()

        assert resp.status_code == 200
        commands = {c["name"]: c for c in resp.json()["commands"]}
        assert commands["develop"]["installed_path"] is None
        assert commands["develop"]["content"], "the canonical text is shown instead"
        assert commands["review"]["has_local_drift"] is True
        unreadable = [e["path"] for e in logs if e["event"] == "commands.installed_unreadable"]
        assert unreadable == [str(installed_dir / "develop.md")]
