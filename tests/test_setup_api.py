"""Setup wizard, installation, Jira setup and milestones API routes.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

import sova.config.registry as reg_mod
from sova.adapters.base import Milestone
from sova.adapters.starter_milestones import create_starter_milestones
from sova.commands.distribution import UpdateResult
from sova.commands.manifest import ManifestEntry, create_manifest, file_hash, read_manifest, write_manifest
from sova.commands.tech_guidance import get_tech_guidelines_dir
from sova.dashboard.app import create_app
from sova.dashboard.routers.setup import _is_safe_sync_filename
from sova.dashboard.services.setup_service import TomlConfig, _read_existing_toml, _validate_jira_base_url
from sova.db.models import ProjectSetting
from sova.db.session import get_session
from sova.git.artifact_refresh import WorktreeRefresh
from sova.settings import model_profile
from tests.conftest import csrf_request_headers as _csrf_request_headers

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.mark.usefixtures("setup_root_tmp")
class TestSetupAPI:
    async def test_scan_project(self, client: AsyncClient, tmp_path) -> None:
        # Create a minimal Python project
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        (tmp_path / ".git").mkdir()
        resp = await client.post("/api/setup/scan", json={"project_path": str(tmp_path)})
        assert resp.status_code == 200
        data = resp.json()
        assert data["project_name"] == tmp_path.name
        assert "python" in data["tech_stack"]
        assert data["already_installed"] is False

        # A detection that could not read the project is not reported as "no type".
        with patch("sova.dashboard.services.setup_service.detect_persona", side_effect=PermissionError("no access")):
            unreadable = await client.post("/api/setup/scan", json={"project_path": str(tmp_path)})
        assert unreadable.status_code == 200
        assert unreadable.json()["persona"] is None

    @pytest.mark.parametrize(
        ("files", "persona"),
        [
            ({"backend/manage.py": "", "Pipfile": 'django = "*"\n'}, "django"),
            ({"backend/manage.py": "", "backend/Pipfile": 'django = "*"\n'}, "django"),
            ({"Pipfile": 'fastapi = "*"\n'}, "fastapi"),
            ({"app/requirements.txt": "fastapi\n"}, "fastapi"),
            ({"package.json": '{"dependencies": {"react": "^18.0.0"}}'}, "node"),
            ({"go.mod": "module x\n"}, "go"),
            ({}, None),
        ],
    )
    async def test_wizard_and_settings_page_name_the_same_type(
        self, client: AsyncClient, tmp_path: Path, monkeypatch, files: dict[str, str], persona: str | None
    ) -> None:
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text(text, encoding="utf-8")
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)

        scan = await client.post("/api/setup/scan", json={"project_path": str(tmp_path)})
        settings = await client.get("/api/settings/detected-stack")

        assert scan.json()["persona"] == (persona or "")
        if persona in ("django", "fastapi"):
            assert scan.json()["tech_stack"] == ["python", persona]
        assert settings.json()["detected"] == persona

    async def test_install_nonexistent_directory(self, client: AsyncClient, tmp_path: Path) -> None:
        resp = await client.post(
            "/api/setup/install",
            json={"project_path": str(tmp_path / "nonexistent_sova_test_dir_xyz")},
        )
        assert resp.status_code == 404
        data = resp.json()
        assert "Directory not found" in data["detail"]

    async def test_install_adds_the_technology_guidance(
        self, client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "reg" / "projects.json")
        monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "reg")
        monkeypatch.setattr("sova.db.session.init_db", AsyncMock())
        monkeypatch.setattr("sova.cli.commands.project.get_session", AsyncMock(side_effect=RuntimeError("no database")))
        project = tmp_path / "proj"
        project.mkdir()
        (project / "Pipfile").write_text('fastapi = "*"\n', encoding="utf-8")
        (project / "sova.toml").write_text('github_repo = "owner/myapp"\ngithub_user = "owner"\n', encoding="utf-8")

        resp = await client.post("/api/setup/install", json={"project_path": str(project)})

        assert resp.status_code == 200
        assert [path.name for path in (project / ".claude" / "guidance").glob("*.md")] == ["fastapi.md"]
        manifest = read_manifest(project / ".claude" / "guidance")
        assert manifest is not None
        assert manifest.commands["fastapi.md"].managed

    async def test_configure_invalidates_config_cache_only_after_a_write(
        self, client: AsyncClient, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "reg" / "projects.json")
        monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "reg")
        project = tmp_path / "proj"
        project.mkdir()
        with patch("sova.config.loader.invalidate_config_cache") as invalidate:
            resp = await client.post(
                "/api/setup/configure", json={"project_path": str(project), "github_repo": "user/test"}
            )
        assert resp.status_code == 200
        invalidate.assert_called_once_with(project.resolve())

        monkeypatch.setenv("SOVA_DATABASE_URL", "mysql+aiomysql://user:pw@host/db")
        with patch("sova.config.loader.invalidate_config_cache") as invalidate:
            resp = await client.post(
                "/api/setup/configure", json={"project_path": str(project), "github_repo": "user/test"}
            )
        assert resp.status_code == 422
        invalidate.assert_not_called()

    async def test_sync_commands_success(self, client: AsyncClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        fake_result = UpdateResult(updated=3, skipped=1, conflicts=["foo.md"])
        with patch("sova.dashboard.routers.setup.asyncio.to_thread", return_value=fake_result):
            resp = await client.post("/api/setup/commands/sync")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["updated"] == 3
        assert data["skipped"] == 1
        assert data["conflicts"] == ["foo.md"]

    async def test_sync_commands_refreshes_worktrees_and_reports_them(
        self, client: AsyncClient, tmp_path, monkeypatch
    ) -> None:
        """The sync writes the primary checkout only; idle worktrees are refreshed after it (#1516)."""
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        monkeypatch.setattr("sova.commands.distribution.update_commands", lambda *a, **kw: UpdateResult(updated=1))
        refresh = AsyncMock(return_value=WorktreeRefresh(refreshed=["feat/a"], busy=["feat/b"], committed_copy=["a"]))
        monkeypatch.setattr("sova.git.artifact_refresh.refresh_worktree_artifacts", refresh)

        resp = await client.post("/api/setup/commands/sync")

        assert resp.status_code == 200
        assert resp.json()["worktrees"] == {
            "refreshed": ["feat/a"],
            "busy": ["feat/b"],
            "committed_copy": ["a"],
            "failed": [],
            "error": None,
            "summary": "Worktrees: 1 refreshed, 1 busy. 1 branch keeps a committed copy until rebased: a.",
        }
        refresh.assert_awaited_once_with(tmp_path)

    async def test_guideline_only_sync_leaves_worktrees_alone(self, client: AsyncClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        refresh = AsyncMock()
        monkeypatch.setattr("sova.git.artifact_refresh.refresh_worktree_artifacts", refresh)

        resp = await client.post("/api/setup/commands/sync", json={"guideline_filenames": []})

        assert resp.status_code == 200
        assert resp.json()["worktrees"] is None
        refresh.assert_not_awaited()

    async def test_sync_commands_missing_project_dir(self, client: AsyncClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path / "missing")
        resp = await client.post("/api/setup/commands/sync")
        assert (resp.status_code, resp.json()) == (400, {"detail": "Project directory not found"})

    async def test_sync_commands_without_any_project_is_refused_with_503(
        self, client: AsyncClient, monkeypatch
    ) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: None)
        monkeypatch.setattr("sova.runs.pool.get_default_project_dir", lambda: None)
        resp = await client.post("/api/setup/commands/sync")
        assert (resp.status_code, resp.json()) == (503, {"detail": "No project is configured for this dashboard"})

    @pytest.mark.parametrize(
        ("field", "filename"),
        [
            pytest.param("filenames", "../../etc/passwd", id="path-traversal-filename"),
            pytest.param("guideline_filenames", "/etc/passwd", id="absolute-path-guideline-filename"),
        ],
    )
    async def test_sync_commands_rejects_unsafe_filename(
        self, client: AsyncClient, tmp_path, monkeypatch, field: str, filename: str
    ) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)

        resp = await client.post("/api/setup/commands/sync", json={field: [filename]})
        assert resp.status_code == 400
        assert f"Invalid {field}" in resp.json()["detail"]

    async def test_sync_commands_omitted_guideline_filenames_skips_guidelines(
        self, client: AsyncClient, tmp_path, monkeypatch
    ) -> None:
        """A present body that omits guideline_filenames must not sync guidelines, even if installed."""
        rules_dir = tmp_path / ".claude" / "rules"
        rules_dir.mkdir(parents=True)
        create_manifest(rules_dir, {})

        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        monkeypatch.setattr(
            "sova.commands.distribution.update_commands",
            lambda *a, **kw: UpdateResult(updated=1),
        )

        def fail_if_called(*_a, **_kw):
            raise AssertionError("update_guidelines must not be called")

        monkeypatch.setattr("sova.commands.distribution.update_guidelines", fail_if_called)

        resp = await client.post("/api/setup/commands/sync", json={"filenames": ["develop.md"]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["guidelines"]["updated"] == 0


@pytest.mark.usefixtures("setup_root_tmp")
class TestSetupModelProfile:
    """The saved model profile (#1323) on the setup wizard's configure and install routes."""

    @pytest.fixture(autouse=True)
    def _profile_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Point the profile at this test's own directory, so none of these tests can touch the real one."""
        path = tmp_path / "profile-home" / "model-profile.json"
        monkeypatch.setattr(model_profile, "profile_path", lambda: path)
        assert tmp_path in model_profile.profile_path().parents
        return path

    @staticmethod
    def _write_profile(data: object) -> None:
        path = model_profile.profile_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")

    @staticmethod
    async def _stored_settings(project: Path) -> dict[str, object]:
        async with await get_session(project_dir=project) as session:
            rows = (await session.execute(select(ProjectSetting))).scalars().all()
        return {row.key: json.loads(row.value) for row in rows}

    @staticmethod
    async def _configure(client: AsyncClient, project: Path, **fields: object):
        return await client.post(
            "/api/setup/configure", json={"project_path": str(project), "github_repo": "u/t", **fields}
        )

    async def test_configure_without_agent_model_or_profile_stores_no_model_row(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        project = tmp_path / "proj"
        project.mkdir()

        resp = await self._configure(client, project)

        assert resp.status_code == 200, resp.text
        stored = await self._stored_settings(project)
        # No row: the built-in default model applies, and a later change to that default still reaches it.
        assert "agent.model" not in stored
        assert "agent.max_budget" in stored

    async def test_reconfigure_without_agent_model_keeps_the_stored_model(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        project = tmp_path / "proj"
        project.mkdir()
        first = await self._configure(client, project, agent_model="claude-haiku-5-5")
        self._write_profile({"agent.model": "claude-sonnet-5-5"})

        resp = await self._configure(client, project)

        assert (first.status_code, resp.status_code) == (200, 200), resp.text
        assert (await self._stored_settings(project))["agent.model"] == "claude-haiku-5-5"

    async def test_configure_reports_a_failed_profile_without_the_exception_text(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        self._write_profile({"roles.reviewer_model": "claude-opus-5-5"})
        project = tmp_path / "proj"
        project.mkdir()

        with patch.object(model_profile, "get_session", side_effect=SQLAlchemyError("/secret/path.db")):
            resp = await self._configure(client, project)

        assert resp.status_code == 200, resp.text
        assert "could not be applied" in resp.json()["warning"]
        assert "/secret/path.db" not in resp.text
        stored = await self._stored_settings(project)
        # The wizard's own settings were written, and no profile row was.
        assert "agent.max_budget" in stored
        assert "roles.reviewer_model" not in stored

    async def test_configure_expands_profile_routes_and_skips_an_unknown_task_for_a_project_with_no_models(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        project = tmp_path / "proj"
        project.mkdir()
        # A first configure that chose no model, so the profile written afterwards still applies.
        first = await self._configure(client, project)
        self._write_profile(
            {
                "llm.routing.review": "profile-model",
                "llm.routing.develop": "claude-sonnet-5-5",
                "llm.routing.no_such_task": "claude-sonnet-5-5",
            }
        )

        resp = await self._configure(client, project)

        assert (first.status_code, resp.status_code) == (200, 200), resp.text
        stored = await self._stored_settings(project)
        assert stored["llm.routing.develop"] == "claude-sonnet-5-5"
        assert stored["llm.routing.review"] == "profile-model"
        assert "llm.routing.no_such_task" not in stored
        assert "llm.routing.no_such_task" in resp.json()["warning"]


class TestSyncFilenameValidation:
    """Direct unit coverage for the path-traversal guard, independent of the endpoint."""

    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            pytest.param("develop.md", True, id="legitimate-filename"),
            pytest.param("../../etc/passwd", False, id="relative-traversal"),
            pytest.param("..", False, id="bare-dotdot"),
            pytest.param("/etc/passwd", False, id="leading-forward-slash"),
            pytest.param("\\windows\\system32", False, id="leading-backslash"),
            # Known limitation: ``".." in name`` matches any substring, so ``v1..2.md`` is rejected although it has
            # no separator. Fails closed; pinned so a future regex change is deliberate, not an accident.
            pytest.param("v1..2.md", False, id="merely-containing-dotdot-substring"),
            # The ``{skill}/SKILL.md`` exception is accepted by the validator even though this endpoint never syncs
            # skills (update_commands/update_guidelines only pass command and guideline filenames through).
            pytest.param("my-skill/SKILL.md", True, id="skill-md-pattern"),
            pytest.param("a/b/SKILL.md", False, id="skill-pattern-with-extra-path-segment"),
        ],
    )
    def test_is_safe_sync_filename(self, filename: str, expected: bool) -> None:
        assert _is_safe_sync_filename(filename) is expected


class TestTomlConfigGeneration:
    """Tests for TomlConfig dataclass defaults."""

    def test_default_toml_config(self) -> None:
        cfg = TomlConfig()
        assert cfg.base_branch == "main"
        assert cfg.task_source == "github"
        assert cfg.agent_model is None
        assert cfg.max_budget == "10.00"
        assert cfg.ai_coauthor is True

    def test_toml_config_jira_defaults(self) -> None:
        cfg = TomlConfig()
        assert cfg.jira_base_url == ""
        assert cfg.jira_email == ""
        assert cfg.jira_project_key == ""
        assert cfg.jira_component == ""
        assert cfg.jira_status_mapping is None
        assert cfg.jira_track_agent_work is False


class TestJiraSetupAPI:
    async def test_jira_test_connection_success(self, client) -> None:
        with patch("sova.dashboard.services.setup_service._jira_api_get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = MagicMock(
                status_code=200, json=lambda: {"displayName": "Test User", "emailAddress": "e@x.com"}
            )
            resp = await client.post(
                "/api/setup/jira/test",
                json={"base_url": "https://test.atlassian.net", "email": "e@x.com", "api_token": "t"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["display_name"] == "Test User"

    async def test_jira_projects_success(self, client) -> None:
        with patch("sova.dashboard.services.setup_service._jira_api_get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = MagicMock(
                status_code=200, json=lambda: [{"key": "PROJ", "name": "My Project", "lead": {"displayName": "Lead"}}]
            )
            resp = await client.post(
                "/api/setup/jira/projects",
                json={"base_url": "https://test.atlassian.net", "email": "e@x.com", "api_token": "t"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert len(data["projects"]) == 1
        assert data["projects"][0]["key"] == "PROJ"

    async def test_jira_statuses_success(self, client) -> None:
        with patch("sova.dashboard.services.setup_service._jira_api_get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = MagicMock(
                status_code=200,
                json=lambda: [
                    {
                        "statuses": [
                            {"name": "To Do", "statusCategory": {"name": "To Do"}},
                            {"name": "In Progress", "statusCategory": {"name": "In Progress"}},
                        ],
                    }
                ],
            )
            resp = await client.post(
                "/api/setup/jira/statuses",
                json={
                    "base_url": "https://test.atlassian.net",
                    "email": "e@x.com",
                    "api_token": "t",
                    "project_key": "TEST",
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert len(data["statuses"]) == 2
        assert "To Do" in data["suggested_mapping"]


class TestJiraSSRFPrevention:
    """Verify _validate_jira_base_url rejects internal/private addresses."""

    @pytest.mark.parametrize(
        ("url", "match"),
        [
            pytest.param("https://localhost/jira", "local address", id="localhost"),
            pytest.param("https://127.0.0.1/jira", "local address", id="loopback-ip"),
            pytest.param("https://10.0.0.1/jira", "private/reserved", id="private-10-range"),
            pytest.param("https://172.16.0.1/jira", "private/reserved", id="private-172-range"),
            pytest.param("https://192.168.1.1/jira", "private/reserved", id="private-192-range"),
            pytest.param("https://169.254.1.1/jira", "private/reserved", id="link-local"),
            pytest.param("http://example.atlassian.net", "only https", id="http-scheme"),
            pytest.param("https://[::1]/jira", "local address", id="ipv6-loopback"),
        ],
    )
    def test_rejects_unsafe_url(self, url: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _validate_jira_base_url(url)

    def test_accepts_valid_atlassian_url(self) -> None:
        # Mock DNS resolution to return a public IP
        with patch(
            "socket.getaddrinfo",
            return_value=[
                (2, 1, 6, "", ("104.192.141.1", 0)),
            ],
        ):
            result = _validate_jira_base_url("https://mycompany.atlassian.net")
        assert result == "https://mycompany.atlassian.net"


# ---------------------------------------------------------------------------
# create_starter_milestones
# ---------------------------------------------------------------------------


class TestCreateStarterMilestones:
    async def test_creates_milestones_skips_existing(self, tmp_path: Path) -> None:
        mock_adapter = AsyncMock()
        mock_adapter.list_milestones.return_value = [
            Milestone(title="Phase 1: Now", state="open"),
        ]
        mock_adapter.create_milestone.return_value = Milestone(title="Phase 2: Next", state="open")

        with (
            patch("sova.adapters.starter_milestones.load_config"),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
        ):
            result = await create_starter_milestones(tmp_path)

        assert result["status"] == "ok"
        assert "Phase 1: Now" in result["skipped"]
        assert len(result["created"]) == 3  # Phase 2, 3, 4
        # Verify descriptions are passed to create_milestone
        for call in mock_adapter.create_milestone.call_args_list:
            assert "description" in call.kwargs
            assert call.kwargs["description"]  # non-empty

    async def test_returns_error_when_no_config(self, tmp_path: Path) -> None:
        with patch(
            "sova.adapters.starter_milestones.load_config",
            side_effect=FileNotFoundError("sova.toml not found"),
        ):
            result = await create_starter_milestones(tmp_path)

        assert result["status"] == "error"
        assert "config" in result["detail"].lower()

    async def test_permission_error_captured(self, tmp_path: Path) -> None:
        mock_adapter = AsyncMock()
        mock_adapter.list_milestones.return_value = []
        mock_adapter.create_milestone.side_effect = PermissionError("Insufficient permissions")

        with (
            patch("sova.adapters.starter_milestones.load_config"),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
        ):
            result = await create_starter_milestones(tmp_path)

        assert result["status"] == "ok"
        assert len(result["failed"]) == 4
        assert "permissions" in result["failed"][0]["error"].lower()


# ---------------------------------------------------------------------------
# _read_existing_toml
# ---------------------------------------------------------------------------


class TestReadExistingToml:
    def test_returns_empty_when_no_file(self, tmp_path: Path) -> None:
        assert _read_existing_toml(tmp_path) == {}

    def test_reads_flat_and_nested_keys(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text('github_repo = "owner/repo"\n\n[task_source]\ntype = "github"\n')
        result = _read_existing_toml(tmp_path)
        assert result["github_repo"] == "owner/repo"
        assert result["task_source.type"] == "github"

    def test_returns_empty_on_invalid_toml(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text("invalid toml {{{{")
        assert _read_existing_toml(tmp_path) == {}


# ---------------------------------------------------------------------------
# create_starter_milestones: adapter error paths
# ---------------------------------------------------------------------------


class TestCreateStarterMilestonesAdapterError:
    async def test_returns_error_when_adapter_fails(self, tmp_path: Path) -> None:
        with (
            patch("sova.adapters.starter_milestones.load_config"),
            patch("sova.adapters.create_adapter", side_effect=ValueError("missing repo")),
        ):
            result = await create_starter_milestones(tmp_path)

        assert result["status"] == "error"

    async def test_returns_error_when_list_milestones_fails(self, tmp_path: Path) -> None:
        mock_adapter = AsyncMock()
        mock_adapter.list_milestones.side_effect = RuntimeError("network error")

        with (
            patch("sova.adapters.starter_milestones.load_config"),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
        ):
            result = await create_starter_milestones(tmp_path)

        assert result["status"] == "error"
        assert "milestones" in result["detail"].lower()


# ---------------------------------------------------------------------------
# Milestones endpoint
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("setup_root_tmp")
class TestMilestonesEndpoint:
    async def test_create_milestones_success(self, client, tmp_path: Path) -> None:
        with patch(
            "sova.adapters.starter_milestones.create_starter_milestones",
            new_callable=AsyncMock,
            return_value={"status": "ok", "created": ["Phase 1: Now"], "skipped": [], "failed": []},
        ):
            resp = await client.post(
                "/api/setup/milestones/create",
                json={"project_path": str(tmp_path)},
            )

        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Installation status / sync API
# ---------------------------------------------------------------------------


class TestInstallationAPI:
    @pytest.fixture
    async def install_client(self, tmp_path, monkeypatch):
        """Dashboard client with a project that has commands and guidelines installed."""
        project_dir = tmp_path / "myproject"
        project_dir.mkdir()
        (project_dir / ".claude").mkdir()

        # Create sova.toml
        (project_dir / "sova.toml").write_text(
            'github_repo = "owner/myapp"\ngithub_user = "owner"\ntest_cmd = "pytest"\nlint_cmd = "ruff"\n'
        )

        commands_dir = project_dir / ".claude" / "commands"
        commands_dir.mkdir(parents=True, exist_ok=True)
        rules_dir = project_dir / ".claude" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)

        # Install a few fake commands with manifest
        (commands_dir / "develop.md").write_text("# Develop\n")
        create_manifest(commands_dir, {"develop.md": "abc123"})

        # Install a guideline with manifest
        (rules_dir / "security.md").write_text("# Security\n")
        create_manifest(rules_dir, {"security.md": "def456"})

        # Set the request context so ActiveProject resolves to the tmp project, as a hub /p/{slug}/ request would.
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: project_dir)

        app = create_app(project_dir=project_dir)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            ac.headers.update(_csrf_request_headers(ac))
            yield ac

    async def test_installation_status_returns_200(self, install_client: AsyncClient) -> None:
        resp = await install_client.get("/api/settings/installation/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "commands" in data
        assert "guidelines" in data
        assert "total_updates" in data
        assert "has_updates" in data
        assert isinstance(data["commands"]["changed"], list)
        assert isinstance(data["commands"]["new"], list)
        assert isinstance(data["commands"]["removed"], list)
        assert isinstance(data["guidelines"]["changed"], list)

    async def test_technology_guidance_is_synced_and_reviewed_as_a_guideline(
        self, install_client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "myproject"
        (project / "Pipfile").write_text('fastapi = "*"\n', encoding="utf-8")
        installed = project / ".claude" / "guidance" / "fastapi.md"
        refresh = AsyncMock(return_value=WorktreeRefresh())
        monkeypatch.setattr("sova.git.artifact_refresh.refresh_worktree_artifacts", refresh)

        async def rows() -> list[tuple[str, str]]:
            files = (await install_client.get("/api/settings/installation/diff")).json()["files"]
            return [(f["category"], f["status"]) for f in files if f["filename"] == "fastapi.md"]

        async def pending() -> list[str]:
            return (await install_client.get("/api/settings/installation/status")).json()["guidelines"]["new"]

        assert "fastapi.md" in await pending()
        assert await rows() == [("guideline", "new")]

        # The review dialog sends the ticked names; an idle worktree gets the new file as well.
        resp = await install_client.post("/api/setup/commands/sync", json={"guideline_filenames": ["fastapi.md"]})
        assert resp.json()["guidelines"]["updated"] == 1
        assert installed.is_file()
        assert "fastapi.md" not in await pending()
        assert await rows() == []
        refresh.assert_awaited_once()

        installed.write_text("Edited here.\n", encoding="utf-8")
        assert await rows() == [("guideline", "local_modified")]

        # A selective sync after a type change still leaves one file.
        installed.write_bytes((get_tech_guidelines_dir() / "fastapi.md").read_bytes())
        (project / "backend").mkdir()
        (project / "backend" / "manage.py").write_text("", encoding="utf-8")
        (project / "Pipfile").write_text('django = "*"\n', encoding="utf-8")
        await install_client.post("/api/setup/commands/sync", json={"guideline_filenames": ["django.md"]})
        assert [path.name for path in installed.parent.glob("*.md")] == ["django.md"]

        with patch("sova.commands.tech_guidance.detect_persona", side_effect=PermissionError("no access")):
            status = (await install_client.get("/api/settings/installation/status")).json()
            full = (await install_client.post("/api/setup/commands/sync")).json()
        assert "could not be determined" in status["guidance_warning"]
        assert "could not be determined" in full["guidance_warning"]
        assert [path.name for path in installed.parent.glob("*.md")] == ["django.md"]

    async def test_a_project_without_managed_guidelines_gets_no_technology_guidance(
        self, client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "Pipfile").write_text('fastapi = "*"\n', encoding="utf-8")
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)

        await client.post("/api/setup/commands/sync")

        assert (tmp_path / ".claude" / "commands").is_dir()
        assert not (tmp_path / ".claude" / "guidance").exists()

    async def test_selective_sync_drops_retired_file_less_entries(
        self, install_client: AsyncClient, tmp_path: Path
    ) -> None:
        """A retired entry whose file is gone leaves the diff after a sync of any other file (issue #1350)."""
        for subdir in ("commands", "rules"):
            target = tmp_path / "myproject" / ".claude" / subdir
            manifest = read_manifest(target)
            assert manifest is not None
            manifest.commands["retired.md"] = ManifestEntry(hash="gone", managed=True)
            write_manifest(target, manifest)

        def removed_rows(files: list[dict]) -> set[tuple[str, str]]:
            return {(f["category"], f["filename"]) for f in files if f["status"] == "removed"}

        before = await install_client.get("/api/settings/installation/diff")
        assert removed_rows(before.json()["files"]) == {("command", "retired.md"), ("guideline", "retired.md")}

        resp = await install_client.post(
            "/api/setup/commands/sync", json={"filenames": ["standup.md"], "guideline_filenames": ["security.md"]}
        )
        assert resp.status_code == 200

        after = await install_client.get("/api/settings/installation/diff")
        assert removed_rows(after.json()["files"]) == set()

    async def test_full_sync_removes_retired_entries_and_reports_them(
        self, install_client: AsyncClient, tmp_path: Path
    ) -> None:
        """A no-body sync drops a file-less retired entry and deletes an unedited retired file (issue #1350)."""
        claude_dir = tmp_path / "myproject" / ".claude"
        commands = read_manifest(claude_dir / "commands")
        assert commands is not None
        commands.commands["gone.md"] = ManifestEntry(hash="gone", managed=True)
        write_manifest(claude_dir / "commands", commands)
        rules = read_manifest(claude_dir / "rules")
        assert rules is not None
        (claude_dir / "rules" / "retired.md").write_text("Old rule.\n", encoding="utf-8")
        rules.commands["retired.md"] = ManifestEntry(hash=file_hash("Old rule.\n"), managed=True)
        write_manifest(claude_dir / "rules", rules)

        resp = await install_client.post("/api/setup/commands/sync")

        assert resp.status_code == 200
        data = resp.json()
        assert data["commands"]["removed"] == ["gone.md"]
        assert data["guidelines"]["removed"] == ["retired.md"]
        assert not (claude_dir / "rules" / "retired.md").exists()
        for subdir, gone in (("commands", "gone.md"), ("rules", "retired.md")):
            manifest = read_manifest(claude_dir / subdir)
            assert manifest is not None
            assert gone not in manifest.commands
        diff = await install_client.get("/api/settings/installation/diff")
        assert [f["filename"] for f in diff.json()["files"] if f["status"] == "removed"] == []

    async def test_full_sync_keeps_a_locally_edited_retired_file_and_reports_it(
        self, install_client: AsyncClient, tmp_path: Path
    ) -> None:
        """The bulk dashboard sync keeps an edited retired file on disk and reports it as a conflict (issue #1350)."""
        claude_dir = tmp_path / "myproject" / ".claude"
        manifest = read_manifest(claude_dir / "commands")
        assert manifest is not None
        manifest.commands["retired.md"] = ManifestEntry(hash=file_hash("Old.\n"), managed=True)
        write_manifest(claude_dir / "commands", manifest)
        (claude_dir / "commands" / "retired.md").write_text("Edited locally.\n", encoding="utf-8")

        resp = await install_client.post("/api/setup/commands/sync")

        assert resp.status_code == 200
        data = resp.json()
        assert "retired.md" in data["commands"]["conflicts"]
        assert data["commands"]["removed"] == []
        assert (claude_dir / "commands" / "retired.md").read_text(encoding="utf-8") == "Edited locally.\n"

    async def test_selective_sync_never_deletes_an_unedited_retired_file(
        self, install_client: AsyncClient, tmp_path: Path
    ) -> None:
        """A sync with a selection only drops file-less entries; a tracked retired file survives (issue #1350)."""
        claude_dir = tmp_path / "myproject" / ".claude"
        for subdir in ("commands", "rules"):
            target = claude_dir / subdir
            manifest = read_manifest(target)
            assert manifest is not None
            (target / "retired.md").write_text("Old.\n", encoding="utf-8")
            manifest.commands["retired.md"] = ManifestEntry(hash=file_hash("Old.\n"), managed=True)
            write_manifest(target, manifest)

        resp = await install_client.post(
            "/api/setup/commands/sync", json={"filenames": ["standup.md"], "guideline_filenames": ["security.md"]}
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["commands"]["removed"] == []
        assert data["guidelines"]["removed"] == []
        for subdir in ("commands", "rules"):
            assert (claude_dir / subdir / "retired.md").read_text(encoding="utf-8") == "Old.\n"
            manifest = read_manifest(claude_dir / subdir)
            assert manifest is not None
            assert "retired.md" in manifest.commands
