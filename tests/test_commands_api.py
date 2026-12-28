"""Commands API routes: the catalog behind the Commands page.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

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
    async def test_list_commands(self, client):
        """GET /api/commands returns discovered commands with content and metadata."""
        resp = await client.get("/api/commands")
        assert resp.status_code == 200
        data = resp.json()
        assert "commands" in data
        assert len(data["commands"]) > 0
        names = {c["name"] for c in data["commands"]}
        assert "develop" in names
        cmd = next(c for c in data["commands"] if c["name"] == "develop")
        assert "content" in cmd
        assert len(cmd["content"]) > 0
        assert "installed_path" in cmd
        assert "has_local_drift" in cmd
        assert isinstance(cmd["has_local_drift"], bool)

    async def test_get_command_by_name(self, client):
        """GET /api/commands/{name} returns a single command."""
        resp = await client.get("/api/commands/develop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "develop"
        assert "content" in data
        assert len(data["content"]) > 0
        assert "category" in data

    async def test_get_command_not_found(self, client):
        """GET /api/commands/{name} returns 404 for unknown command."""
        resp = await client.get("/api/commands/nonexistent-command-xyz")
        assert resp.status_code == 404

    async def test_the_command_detail_route_documents_its_404(self, client: AsyncClient) -> None:
        operation = (await client.get("/openapi.json")).json()["paths"]["/api/commands/{name}"]["get"]

        assert operation["responses"]["404"]["description"] == "Command not found"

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

    async def test_a_self_referential_commands_directory_serves_the_canonical_catalog(
        self, client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.parent.mkdir()
        installed_dir.symlink_to(installed_dir)
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp = await client.get("/api/commands")
        command_catalog_service._cmd_cache.clear()

        assert resp.status_code == 200
        assert resp.json()["commands"]

    async def test_commands_page(self, client):
        """GET /commands returns the commands browser page."""
        resp = await client.get("/commands")
        assert resp.status_code == 200
        assert "Commands" in resp.text

    async def test_list_commands_with_project_dir(self, client, tmp_path, monkeypatch):
        """GET /api/commands with project_dir loads installed commands and detects drift."""
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.mkdir(parents=True)
        (installed_dir / "develop.md").write_text("---\nname: develop\n---\nlocal copy", encoding="utf-8")
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp = await client.get("/api/commands")
        assert resp.status_code == 200
        data = resp.json()
        cmd = next((c for c in data["commands"] if c["name"] == "develop"), None)
        assert cmd is not None
        assert cmd["installed_path"] == ".claude/commands/develop.md"
        assert cmd["has_local_drift"] is True
        command_catalog_service._cmd_cache.clear()

    async def test_list_commands_in_single_project_mode_uses_the_default_project_dir(
        self, client, tmp_path, monkeypatch
    ):
        """With no per-request project, the single-project default supplies the installed commands and drift.

        This endpoint used to read only the per-request contextvar, which single-project mode never sets, so it
        served the canonical catalog with no drift metadata there. The shared resolver's default fallback is
        an intended behaviour change of the project-dir consolidation, pinned here.
        """
        installed_dir = tmp_path / ".claude" / "commands"
        installed_dir.mkdir(parents=True)
        (installed_dir / "develop.md").write_text("---\nname: develop\n---\nlocal copy", encoding="utf-8")
        monkeypatch.setattr("sova.dashboard.routers.commands.get_default_project_dir", lambda: tmp_path)
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp = await client.get("/api/commands")

        assert resp.status_code == 200
        cmd = next(c for c in resp.json()["commands"] if c["name"] == "develop")
        assert cmd["installed_path"] == ".claude/commands/develop.md"
        assert cmd["has_local_drift"] is True
        command_catalog_service._cmd_cache.clear()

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

    async def test_list_commands_ttl_cache(self, client, monkeypatch):
        """Second call within TTL returns cached result without re-discovering."""
        from sova.dashboard.services import command_catalog_service

        command_catalog_service._cmd_cache.clear()
        resp1 = await client.get("/api/commands")
        assert resp1.status_code == 200
        count1 = len(resp1.json()["commands"])
        resp2 = await client.get("/api/commands")
        assert resp2.status_code == 200
        assert len(resp2.json()["commands"]) == count1
        command_catalog_service._cmd_cache.clear()

    async def test_command_entry_to_dict_without_installed(self):
        """_command_entry_to_dict with no installed content returns canonical body."""
        from sova.commands.catalog import CommandEntry
        from sova.dashboard.services.command_catalog_service import _command_entry_to_dict

        entry = CommandEntry(
            name="test-cmd",
            description="A test",
            category="test",
            user_invocable=True,
            path=Path("/nonexistent/test-cmd.md"),
        )
        result = _command_entry_to_dict(entry)
        assert result["name"] == "test-cmd"
        assert result["content"] == ""
        assert result["installed_path"] is None
        assert result["has_local_drift"] is False

    async def test_command_entry_to_dict_with_installed_no_drift(self, tmp_path):
        """_command_entry_to_dict detects no drift when installed matches canonical."""
        from sova.commands.catalog import CommandEntry
        from sova.dashboard.services.command_catalog_service import _command_entry_to_dict

        cmd_file = tmp_path / "my-cmd.md"
        cmd_file.write_text("---\nname: my-cmd\n---\nbody", encoding="utf-8")
        entry = CommandEntry(
            name="my-cmd",
            description="desc",
            category="dev",
            user_invocable=True,
            path=cmd_file,
        )
        result = _command_entry_to_dict(entry, {"my-cmd": "---\nname: my-cmd\n---\nbody"})
        assert result["has_local_drift"] is False
        assert result["installed_path"] == ".claude/commands/my-cmd.md"
        assert result["content"] == "---\nname: my-cmd\n---\nbody"

    async def test_command_entry_to_dict_with_drift(self, tmp_path):
        """_command_entry_to_dict detects drift when installed differs from canonical."""
        from sova.commands.catalog import CommandEntry
        from sova.dashboard.services.command_catalog_service import _command_entry_to_dict

        cmd_file = tmp_path / "my-cmd.md"
        cmd_file.write_text("canonical body", encoding="utf-8")
        entry = CommandEntry(
            name="my-cmd",
            description="desc",
            category="dev",
            user_invocable=True,
            path=cmd_file,
        )
        result = _command_entry_to_dict(entry, {"my-cmd": "different local body"})
        assert result["has_local_drift"] is True
        assert result["content"] == "different local body"

    async def test_get_command_detail_traversal_direct(self):
        """get_command_detail rejects path-traversal names at the service level."""
        from sova.dashboard.services.command_catalog_service import get_command_detail

        assert get_command_detail("../etc/passwd") is None
        assert get_command_detail("foo/bar") is None
        assert get_command_detail("..\\windows") is None

    async def test_get_command_detail_valid_name(self):
        """get_command_detail returns a command dict for a valid name."""
        from sova.dashboard.services.command_catalog_service import _cmd_cache, get_command_detail

        _cmd_cache.clear()
        result = get_command_detail("develop")
        assert result is not None
        assert result["name"] == "develop"
        _cmd_cache.clear()

    async def test_commands_endpoint_resolves_the_project_dir_from_the_request_context(
        self, client, tmp_path, monkeypatch
    ):
        """GET /api/commands hands command_catalog_service the contextvar project, as a string."""
        from sova.config.context import clear_project_context, set_project_context

        set_project_context(tmp_path, "slug")
        try:
            with patch(
                "sova.dashboard.routers.commands.command_catalog_service.get_available_commands", return_value=[]
            ) as mock:
                resp = await client.get("/api/commands")
        finally:
            clear_project_context()

        assert resp.status_code == 200
        mock.assert_called_once_with(str(tmp_path))

    async def test_commands_endpoint_falls_back_to_the_single_project_default(self, client, tmp_path):
        """With no request context the single-project default resolves, not None."""
        with (
            patch("sova.dashboard.routers.commands.get_default_project_dir", return_value=tmp_path),
            patch(
                "sova.dashboard.routers.commands.command_catalog_service.get_available_commands", return_value=[]
            ) as mock,
        ):
            resp = await client.get("/api/commands")

        assert resp.status_code == 200
        mock.assert_called_once_with(str(tmp_path))

    async def test_command_detail_endpoint_keeps_none_without_any_project(self, client):
        """No context and no default means no project: command_catalog_service serves the canonical catalog.

        The server's own cwd must not stand in for a project, or a dashboard started from an
        unrelated directory with its own .claude/commands/ would serve those as the project's.
        """
        with (
            patch("sova.dashboard.routers.commands.get_default_project_dir", return_value=None),
            patch(
                "sova.dashboard.routers.commands.command_catalog_service.get_command_detail", return_value={"name": "x"}
            ) as mock,
        ):
            resp = await client.get("/api/commands/x")

        assert resp.status_code == 200
        mock.assert_called_once_with("x", None)

    async def test_commands_endpoint_keeps_none_without_any_project(self, client):
        with (
            patch("sova.dashboard.routers.commands.get_default_project_dir", return_value=None),
            patch(
                "sova.dashboard.routers.commands.command_catalog_service.get_available_commands", return_value=[]
            ) as mock,
        ):
            resp = await client.get("/api/commands")

        assert resp.status_code == 200
        mock.assert_called_once_with(None)
