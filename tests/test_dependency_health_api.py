"""Tests for the dependency health dashboard API router."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.awareness import dependency_scan as scan
from sova.dashboard.services import dependency_health_service as svc
from tests.conftest import csrf_request_headers as _csrf_request_headers

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
def app():
    from sova.dashboard.app import create_app

    with (
        patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock),
        patch("sova.dashboard.app.list_projects", return_value={}),
    ):
        return create_app(project_dir=Path.cwd())


def _fake_snapshot(enabled: bool = True) -> scan.DependencyHealthSnapshot:
    packages = [
        scan.PackageHealth("requests", "pypi", "2.30.0", "2.31.0", "minor", False, False, None, "Apache-2.0", 15),
    ]
    return scan.DependencyHealthSnapshot(
        enabled=enabled,
        generated_at="2026-01-01T00:00:00+00:00",
        ecosystems=["pypi"],
        total=1,
        up_to_date=0,
        major_behind=0,
        deprecated=0,
        vulnerable=0,
        stale=0,
        health_percent=0.0,
        packages=packages,
    )


class TestDependencyHealthRouter:
    async def test_snapshot_endpoint(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=_fake_snapshot())):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/snapshot")
        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is True
        assert data["total"] == 1
        assert "packages" not in data

    async def test_snapshot_disabled(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=_fake_snapshot(enabled=False))):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/snapshot")
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False

    async def test_packages_endpoint(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=_fake_snapshot())):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/packages")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["packages"]) == 1
        assert data["packages"][0]["name"] == "requests"

    async def test_package_detail_found(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=_fake_snapshot())):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/packages/requests")
        assert resp.status_code == 200
        assert resp.json()["name"] == "requests"

    async def test_package_detail_not_found(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=_fake_snapshot())):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/packages/nonexistent")
        assert resp.status_code == 404

    async def test_package_detail_scoped_npm_name(self, app) -> None:
        packages = [
            scan.PackageHealth("@scope/pkg", "npm", "1.0.0", "1.0.0", "up_to_date", False, False, None, None, 0)
        ]
        snapshot = scan.DependencyHealthSnapshot(
            enabled=True,
            generated_at="2026-01-01T00:00:00+00:00",
            ecosystems=["npm"],
            total=1,
            up_to_date=1,
            major_behind=0,
            deprecated=0,
            vulnerable=0,
            stale=0,
            health_percent=100.0,
            packages=packages,
        )
        with patch.object(svc, "get_snapshot", new=AsyncMock(return_value=snapshot)):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/packages/@scope/pkg")
        assert resp.status_code == 200
        assert resp.json()["name"] == "@scope/pkg"

    async def test_refresh_endpoint_forces_rescan(self, app) -> None:
        mock_get_snapshot = AsyncMock(return_value=_fake_snapshot())
        with patch.object(svc, "get_snapshot", new=mock_get_snapshot):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/dependency-health/refresh")
        assert resp.status_code == 200
        assert mock_get_snapshot.call_args.kwargs["force_refresh"] is True

    async def test_snapshot_error_returns_500(self, app) -> None:
        with patch.object(svc, "get_snapshot", new=AsyncMock(side_effect=RuntimeError("boom"))):
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/snapshot")
        assert resp.status_code == 500

    async def test_unreadable_manifest_returns_422_naming_the_file(self, app, tmp_path) -> None:
        manifest = tmp_path / "requirements.txt"
        error = scan.ManifestUnreadableError(manifest)
        with patch.object(svc, "get_snapshot", new=AsyncMock(side_effect=error)):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/snapshot")
        assert resp.status_code == 422
        assert str(manifest) in resp.json()["detail"]

    async def test_unreadable_manifest_warns_once_per_version_without_a_traceback(self, app, tmp_path) -> None:

        manifest = tmp_path / "requirements-once.txt"
        manifest.write_bytes(b"\xff\xfe")
        error = scan.ManifestUnreadableError(manifest)
        with (
            patch.object(svc, "get_snapshot", new=AsyncMock(side_effect=error)),
            patch.object(svc, "log") as mock_log,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                for _ in range(3):
                    resp = await client.get("/api/dependency-health/snapshot")
                    assert resp.status_code == 422
                manifest.write_bytes(b"\xff\xfe\xfd")
                await client.get("/api/dependency-health/snapshot")

        assert mock_log.warning.call_count == 2
        assert mock_log.debug.call_count == 2
        assert all("exc_info" not in call.kwargs for call in mock_log.warning.call_args_list)

    async def test_a_clean_scan_forgets_the_projects_warned_manifests(self, tmp_path) -> None:
        """The table is not pruned by anything else, so it would grow by one entry per distinct path."""
        from sova.utils.dedup_log import warn_key

        manifest = tmp_path / "requirements-fixed.txt"
        manifest.write_bytes(b"\xff")
        elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere.txt"
        elsewhere.write_bytes(b"\xff")
        svc._note_unreadable_manifest(manifest)
        svc._note_unreadable_manifest(elsewhere)
        assert warn_key(manifest) in svc._warned_manifests

        with (
            patch.object(svc, "resolve_project_dir_or_none", return_value=tmp_path),
            patch("sova.config.loader.load_config"),
            patch.object(svc, "get_snapshot", new=AsyncMock(return_value="snapshot")),
        ):
            assert await svc.get_project_snapshot() == "snapshot"

        assert warn_key(manifest) not in svc._warned_manifests
        assert warn_key(elsewhere) in svc._warned_manifests
        svc._warned_manifests.pop(warn_key(elsewhere), None)

    async def test_snapshot_no_project_selected_returns_400(self, app) -> None:
        with patch("sova.dashboard.services.dependency_health_service.get_default_project_dir", return_value=None):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/dependency-health/snapshot")
        assert resp.status_code == 400
        assert resp.json()["detail"] == "No project selected"


class TestDependencyHealthPage:
    async def test_page_route_renders(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/dependency-health")
        assert resp.status_code == 200
        assert b"Dependency Health" in resp.content
        # The empty state's hint keeps its file names as code, not escaped markup.
        assert b"Supported: <code>package.json</code>" in resp.content
        assert b"&lt;code&gt;" not in resp.content

    async def test_multi_project_page_route_renders(self, tmp_path) -> None:
        from sova.config.registry import register_project, unregister_project
        from sova.dashboard.app import create_app

        multi_app = create_app(multi_project=True)
        project_dir = tmp_path / "test-project"
        project_dir.mkdir()
        slug = register_project(project_dir)
        try:
            async with AsyncClient(transport=ASGITransport(app=multi_app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get(f"/p/{slug}/dependency-health")
            assert resp.status_code == 200
            assert b"Dependency Health" in resp.content
        finally:
            unregister_project(slug)
