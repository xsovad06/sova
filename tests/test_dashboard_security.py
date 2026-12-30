"""Tests for sova.dashboard.security: origin/CSRF guard for state-changing endpoints."""

from __future__ import annotations

import time

import pytest
from fastapi import Depends, FastAPI, Request, Response
from fastapi.testclient import TestClient

from sova.dashboard.security import (
    CSRF_TOKEN_MAX_AGE_SECONDS,
    build_allowed_hosts,
    build_allowed_origins,
    is_wildcard_host,
    issue_csrf_cookie,
    require_same_origin_csrf,
    sign_csrf_token,
    validate_origin,
    verify_signed_csrf_token,
)
from sova.utils.origin import CSRF_COOKIE_NAME, CSRF_HEADER_NAME, is_loopback_host


class TestIsLoopbackHost:
    def test_127_0_0_1_is_loopback(self) -> None:
        assert is_loopback_host("127.0.0.1") is True

    def test_unparseable_host_is_not_loopback(self) -> None:
        assert is_loopback_host("not-an-ip") is False


class TestIsWildcardHost:
    def test_unparseable_host_is_not_wildcard(self) -> None:
        assert is_wildcard_host("not-an-ip") is False


class TestBuildAllowedOrigins:
    def test_non_loopback_bind_only_accepts_configured_host(self) -> None:
        origins = build_allowed_origins("192.168.1.5", 8111)
        assert origins == frozenset({"http://192.168.1.5:8111", "https://192.168.1.5:8111"})


class TestBuildAllowedHosts:
    def test_non_loopback_bind_only_accepts_configured_host(self) -> None:
        assert build_allowed_hosts("192.168.1.5") == ["192.168.1.5"]


def _request(headers: dict[str, str], method: str = "POST") -> Request:
    """Build a bare Request carrying only the headers under test."""
    raw = [(key.lower().encode(), value.encode()) for key, value in headers.items()]
    return Request({"type": "http", "method": method, "path": "/", "headers": raw})


class TestValidateOrigin:
    def test_falls_back_to_referer_when_origin_absent(self) -> None:
        allowed = frozenset({"http://127.0.0.1:8111"})
        request = _request({"referer": "http://127.0.0.1:8111/agents"})
        assert validate_origin(request, allowed) is True

    def test_both_absent_is_rejected(self) -> None:
        allowed = frozenset({"http://127.0.0.1:8111"})
        request = _request({})
        assert validate_origin(request, allowed) is False


@pytest.fixture
def guarded_app() -> FastAPI:
    """A minimal app with one route guarded by require_same_origin_csrf."""
    test_app = FastAPI()
    test_app.state.is_loopback_bind = True
    test_app.state.allowed_origins = build_allowed_origins("127.0.0.1", 8111)
    test_app.state.csrf_fail_closed = False

    @test_app.post("/guarded", dependencies=[Depends(require_same_origin_csrf)])
    def guarded() -> dict:
        return {"ok": True}

    @test_app.get("/guarded-read", dependencies=[Depends(require_same_origin_csrf)])
    def guarded_read() -> dict:
        return {"ok": True}

    @test_app.get("/issue-cookie")
    def issue_cookie(response: Response, request: Request) -> dict:
        token = issue_csrf_cookie(response, request)
        return {"token": token}

    return test_app


class TestRequireSameOriginCsrf:
    def test_same_origin_missing_csrf_header_is_rejected(self, guarded_app: FastAPI) -> None:
        client = TestClient(guarded_app)
        client.cookies.set(CSRF_COOKIE_NAME, "matching-token")
        response = client.post("/guarded", headers={"Origin": "http://127.0.0.1:8111"})
        assert response.status_code == 403

    def test_valid_same_origin_request_with_matching_csrf_is_accepted(self, guarded_app: FastAPI) -> None:
        client = TestClient(guarded_app)
        client.cookies.set(CSRF_COOKIE_NAME, "matching-token")
        response = client.post(
            "/guarded",
            headers={"Origin": "http://127.0.0.1:8111", CSRF_HEADER_NAME: "matching-token"},
        )
        assert response.status_code == 200
        assert response.json() == {"ok": True}

    def test_issue_csrf_cookie_is_not_httponly_and_is_samesite_strict(self, guarded_app: FastAPI) -> None:
        """HttpOnly must stay off so the dashboard's own JS can echo the token back."""
        client = TestClient(guarded_app)
        set_cookie = client.get("/issue-cookie").headers["set-cookie"]
        assert "HttpOnly" not in set_cookie
        assert "SameSite=strict" in set_cookie

    def test_get_request_bypasses_the_guard_entirely(self, guarded_app: FastAPI) -> None:
        """A GET is a no-op for the guard (#1204): this is what makes it safe to
        register once at router level, covering every route it carries, since a
        router mixes mutating and read-only routes."""
        client = TestClient(guarded_app)
        response = client.get("/guarded-read")
        assert response.status_code == 200

    def test_get_request_is_refused_when_fail_closed(self, guarded_app: FastAPI) -> None:
        """A non-loopback bind without a secret cannot verify a token, so reads fail closed too."""
        guarded_app.state.csrf_fail_closed = True
        client = TestClient(guarded_app)
        response = client.get("/guarded-read")
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Reverse proxy (Tailscale Serve) access: dashboard.proxy_origins (issue #1454)
# ---------------------------------------------------------------------------

_PROXY_ORIGIN = "https://mac.example.ts.net"
_PROXY_HOST = "mac.example.ts.net"
_LOGIN = "owner@github"


class TestProxyOriginsConfig:
    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("http://mac.example.ts.net", id="plain-http"),
            pytest.param("mac.example.ts.net", id="no-scheme"),
            pytest.param("https://mac.example.ts.net/agents", id="path"),
            pytest.param("https://mac.example.ts.net?x=1", id="query"),
            pytest.param("https://user@mac.example.ts.net", id="userinfo"),
            pytest.param("https://localhost", id="localhost"),
            pytest.param("https://127.0.0.1", id="loopback-ip"),
            pytest.param("https://[::1]", id="ipv6-loopback"),
            pytest.param("https://0.0.0.0", id="wildcard"),
            pytest.param("https://*", id="glob-any-host"),
            pytest.param("https://*.example.ts.net", id="glob-subdomain"),
            pytest.param("https://mac.example.ts.net:notaport", id="bad-port"),
            pytest.param("https://", id="no-host"),
        ],
    )
    def test_invalid_entry_is_rejected(self, raw: str) -> None:
        from pydantic import ValidationError

        from sova.config.models import DashboardConfig

        with pytest.raises(ValidationError):
            DashboardConfig(proxy_origins=[raw])

    def test_empty_login_is_rejected(self) -> None:
        from pydantic import ValidationError

        from sova.config.models import DashboardConfig

        with pytest.raises(ValidationError):
            DashboardConfig(proxy_allowed_logins=["  "])


def _proxied_headers(login: str | None = _LOGIN, **extra: str) -> dict[str, str]:
    headers = {"host": _PROXY_HOST, **extra}
    if login is not None:
        headers["tailscale-user-login"] = login
    return headers


def _stub_work_items_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the status socket's producer off `gh` and the database.

    The producer lists issues through `gh` and reads the shared in-memory database from TestClient's portal loop.
    A connection opened there outlives the loop, and its worker thread then fails inside whichever later test
    triggers its garbage collection (a PytestUnhandledThreadExceptionWarning), so these tests need none of it.
    """
    from unittest.mock import AsyncMock

    from sova.dashboard.routers import agents as agents_router

    monkeypatch.setattr(agents_router, "_refresh_work_items_snapshot", AsyncMock())
    monkeypatch.setattr(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"}))
    monkeypatch.setattr(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"}))
    monkeypatch.setattr("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[]))


@pytest.fixture
def _stub_db_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep `/healthz` off a real database: these tests check the identity gate, not readiness.

    The probe has a 2 s budget, so on a loaded CI runner a first-use SQLite create answered 503
    and failed an assertion about the proxy identity check. Not autouse: a test of the DB-unhealthy
    path of `/healthz` must see the real probe, so only the identity tests request this.
    """

    async def _db_ok(project_dir=None, **_: object) -> str:
        return "ok"

    monkeypatch.setattr("sova.dashboard.app.check_db_health", _db_ok)


@pytest.fixture
def proxied_app(tmp_path, monkeypatch: pytest.MonkeyPatch, _stub_db_probe: None) -> FastAPI:
    """A real dashboard app with one proxy origin and one allowed login."""
    from sova.dashboard.app import create_app

    monkeypatch.setenv("SOVA_DASHBOARD_PROXY_ORIGINS", f'["{_PROXY_ORIGIN}"]')
    monkeypatch.setenv("SOVA_DASHBOARD_PROXY_ALLOWED_LOGINS", f'["{_LOGIN}"]')
    monkeypatch.setattr("sova.runs.pool._default_project_dir", None)
    app = create_app(project_dir=tmp_path, host="127.0.0.1", port=8111)

    @app.post("/__test/guarded", dependencies=[Depends(require_same_origin_csrf)])
    def _guarded() -> dict:
        return {"ok": True}

    @app.get("/__test/cookie")
    def _cookie(response: Response, request: Request) -> dict:
        return {"token": issue_csrf_cookie(response, request)}

    return app


class TestProxyIdentityAccess:
    """The access matrix from issue #1454's acceptance criteria, against `create_app()`."""

    @pytest.mark.parametrize("host", [_PROXY_HOST, "127.0.0.1:8111"])
    def test_funnel_request_is_refused_on_any_host(self, proxied_app: FastAPI, host: str) -> None:
        client = TestClient(proxied_app)
        headers = {"host": host, "tailscale-user-login": _LOGIN, "tailscale-funnel-request": "?1"}
        response = client.get("/healthz", headers=headers)
        assert response.status_code == 403
        assert response.json()["detail"] == "Requests through Tailscale Funnel are refused"

    # Serve forwards the client's own Host, so a tailnet client can send a loopback one through it;
    # the headers Serve adds still mark the request as proxied (measured live, issue #1454).
    @pytest.mark.parametrize(
        "marker",
        [
            pytest.param({"x-forwarded-for": "100.64.0.9"}, id="x-forwarded-for"),
            pytest.param({"x-forwarded-proto": "https"}, id="x-forwarded-proto"),
            pytest.param({"x-forwarded-host": "127.0.0.1:8111"}, id="x-forwarded-host"),
            pytest.param({"forwarded": "for=100.64.0.9;proto=https"}, id="forwarded"),
            pytest.param({"tailscale-user-login": "intruder@github"}, id="other-login"),
        ],
    )
    def test_loopback_host_with_proxy_headers_still_needs_allowed_login(
        self, proxied_app: FastAPI, marker: dict[str, str]
    ) -> None:
        client = TestClient(proxied_app, base_url="http://127.0.0.1:8111")
        response = client.get("/healthz", headers=marker)
        assert response.status_code == 403
        assert response.json()["detail"] == "Proxied request without an allowed Tailscale login"

    def test_websocket_with_loopback_host_and_proxy_headers_is_refused(self, proxied_app: FastAPI) -> None:
        from starlette.websockets import WebSocketDisconnect

        client = TestClient(proxied_app, base_url="http://127.0.0.1:8111")
        headers = {"origin": "http://127.0.0.1:8111", "x-forwarded-for": "100.64.0.9"}
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/api/ws/agents/status", headers=headers),
        ):
            pass
        assert exc_info.value.code == 1008

    def test_unknown_host_is_still_refused(self, proxied_app: FastAPI) -> None:
        client = TestClient(proxied_app)
        response = client.get("/healthz", headers={"host": "evil.example.ts.net", "tailscale-user-login": _LOGIN})
        assert response.status_code == 400

    def test_proxy_host_with_explicit_port_is_still_checked(self, proxied_app: FastAPI) -> None:
        client = TestClient(proxied_app)
        response = client.get("/healthz", headers={"host": f"{_PROXY_HOST}:443"})
        assert response.status_code == 403

    def test_websocket_with_allowed_login_and_proxy_origin_connects(
        self, proxied_app: FastAPI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _stub_work_items_refresh(monkeypatch)
        client = TestClient(proxied_app, base_url=_PROXY_ORIGIN)
        with client.websocket_connect("/api/ws/agents/status", headers=_proxied_headers(origin=_PROXY_ORIGIN)) as ws:
            assert ws.receive_json()["type"] == "status_update"


@pytest.mark.usefixtures("reset_db_rows", "_stub_db_probe")
class TestProxyWithoutAllowedLogins:
    def test_every_proxied_request_is_refused_and_startup_warns(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from structlog.testing import capture_logs

        from sova.dashboard.app import create_app

        monkeypatch.setenv("SOVA_DASHBOARD_PROXY_ORIGINS", f'["{_PROXY_ORIGIN}"]')
        monkeypatch.setattr("sova.runs.pool._default_project_dir", None)
        with capture_logs() as logs:
            app = create_app(project_dir=tmp_path, host="127.0.0.1", port=8111)
        assert any(e["event"] == "dashboard.proxy_no_allowed_logins" for e in logs)
        client = TestClient(app, base_url=_PROXY_ORIGIN)
        assert client.get("/healthz", headers=_proxied_headers()).status_code == 403
        assert TestClient(app, base_url="http://127.0.0.1:8111").get("/healthz").status_code == 200


# ---------------------------------------------------------------------------
# Signed CSRF token on a non-loopback bind (issue #1568)
# ---------------------------------------------------------------------------

_LAN_HOST = "192.168.1.5"
_LAN_ORIGIN = f"http://{_LAN_HOST}:8111"
# Long and varied enough for is_strong_csrf_secret(), which a non-loopback bind requires.
_SECRET = "Kq7vN2xR9mPz4LwT8bYc1HdF6sJg3AeU"


@pytest.fixture
def signed_app() -> FastAPI:
    """`guarded_app`'s routes on a non-loopback bind that has a CSRF secret."""
    test_app = FastAPI()
    test_app.state.is_loopback_bind = False
    test_app.state.allowed_origins = build_allowed_origins(_LAN_HOST, 8111)
    test_app.state.csrf_fail_closed = False
    test_app.state.csrf_signing_secret = _SECRET

    @test_app.post("/guarded", dependencies=[Depends(require_same_origin_csrf)])
    def guarded() -> dict:
        return {"ok": True}

    @test_app.get("/guarded-read", dependencies=[Depends(require_same_origin_csrf)])
    def guarded_read() -> dict:
        return {"ok": True}

    @test_app.get("/issue-cookie")
    def issue_cookie(response: Response, request: Request) -> dict:
        return {"token": issue_csrf_cookie(response, request)}

    return test_app


class TestSignedCsrfToken:
    def test_token_round_trips_only_under_its_own_secret(self) -> None:
        token = sign_csrf_token(_SECRET)
        assert verify_signed_csrf_token(token, _SECRET) is True
        assert verify_signed_csrf_token(token, "other") is False
        assert verify_signed_csrf_token(token, "") is False
        assert verify_signed_csrf_token("", _SECRET) is False

    @pytest.mark.parametrize("method", ["POST", "GET"])
    def test_an_expired_token_is_rejected(self, signed_app: FastAPI, method: str) -> None:
        expired = sign_csrf_token(_SECRET, issued_at=int(time.time()) - CSRF_TOKEN_MAX_AGE_SECONDS - 60)
        client = TestClient(signed_app, base_url=_LAN_ORIGIN)
        client.cookies.set(CSRF_COOKIE_NAME, expired)
        path = "/guarded" if method == "POST" else "/guarded-read"
        response = client.request(method, path, headers={"Origin": _LAN_ORIGIN, CSRF_HEADER_NAME: expired})
        assert response.status_code == 403

    def test_a_read_without_a_cookie_is_rejected(self, signed_app: FastAPI) -> None:
        assert TestClient(signed_app, base_url=_LAN_ORIGIN).get("/guarded-read").status_code == 403

    def test_no_cookie_is_issued_to_a_foreign_origin(self, signed_app: FastAPI) -> None:
        client = TestClient(signed_app, base_url=_LAN_ORIGIN)
        response = client.get("/issue-cookie", headers={"Origin": "http://evil.example.com"})
        assert response.json() == {"token": None}
        assert "set-cookie" not in response.headers


@pytest.fixture
def lan_app(tmp_path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """A real dashboard app bound to a LAN address with a CSRF secret configured."""
    from sova.dashboard.app import create_app

    monkeypatch.setenv("SOVA_DASHBOARD_CSRF_SECRET", _SECRET)
    monkeypatch.setattr("sova.runs.pool._default_project_dir", None)
    return create_app(project_dir=tmp_path, host=_LAN_HOST, port=8111)


class TestNonLoopbackBind:
    @pytest.mark.usefixtures("reset_db_rows")
    def test_a_cookie_past_half_its_life_is_renewed_on_any_request(self, lan_app: FastAPI) -> None:
        aging = sign_csrf_token(_SECRET, issued_at=int(time.time()) - CSRF_TOKEN_MAX_AGE_SECONDS // 2 - 60)
        client = TestClient(lan_app, base_url=_LAN_ORIGIN)
        client.cookies.set(CSRF_COOKIE_NAME, aging)
        response = client.get("/api/agents/active")
        assert response.status_code == 200
        renewed = response.cookies[CSRF_COOKIE_NAME]
        assert renewed != aging
        assert verify_signed_csrf_token(renewed, _SECRET)
        # A young cookie is left alone, and a forged one is never swapped for a valid one.
        young = TestClient(lan_app, base_url=_LAN_ORIGIN)
        young.cookies.set(CSRF_COOKIE_NAME, renewed)
        assert "set-cookie" not in young.get("/api/agents/active").headers
        forged = TestClient(lan_app, base_url=_LAN_ORIGIN)
        forged.cookies.set(CSRF_COOKIE_NAME, "abc")
        assert "set-cookie" not in forged.get("/healthz").headers

    @pytest.mark.usefixtures("reset_db_rows")
    def test_a_fail_closed_healthz_names_no_project(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The probe needs no token on a fail-closed bind, so it reports one aggregate db result."""
        import sova.config.registry as reg_mod
        from sova.dashboard.app import create_app

        monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "registry" / "projects.json")
        monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "registry")
        project = tmp_path / "proj"
        (project / ".claude").mkdir(parents=True)
        reg_mod.register_project(project, slug="private-slug")

        async def _db_ok(project_dir=None, **_: object) -> str:
            return "ok"

        # No real session: the TestClient's loop closes after the request and would strand a connection.
        monkeypatch.setattr("sova.dashboard.app.check_db_health", _db_ok)
        app = create_app(multi_project=True, host="0.0.0.0", port=8111)
        assert app.state.csrf_fail_closed is True
        response = TestClient(app, base_url=_LAN_ORIGIN).get("/healthz")
        assert "private-slug" not in response.text
        assert response.json()["checks"]["db"] == "ok"
        assert not any(key.startswith("db_") for key in response.json()["checks"])

    @pytest.mark.usefixtures("reset_db_rows")
    def test_hub_project_list_needs_the_signed_cookie(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        import sova.config.registry as reg_mod
        from sova.dashboard.app import create_app

        monkeypatch.setattr(reg_mod, "_REGISTRY_FILE", tmp_path / "registry" / "projects.json")
        monkeypatch.setattr(reg_mod, "_REGISTRY_DIR", tmp_path / "registry")
        monkeypatch.setenv("SOVA_DASHBOARD_CSRF_SECRET", _SECRET)
        client = TestClient(create_app(multi_project=True, host=_LAN_HOST, port=8111), base_url=_LAN_ORIGIN)
        assert client.get("/api/projects").status_code == 403
        client.get("/")
        assert client.get("/api/projects").status_code == 200


class TestFailClosedExemptions:
    @pytest.mark.parametrize(
        ("path", "exempt"),
        [
            ("/healthz", True),
            ("/api/health", True),
            ("/api/health/connectivity", True),
            ("/api/telemetry/ingest", True),
            ("/api/mcp", True),
            ("/p/alpha/api/mcp", True),
            ("/a2a/tasks/sova-run-1/cancel", True),
            ("/.well-known/agent.json", True),
            ("/a2a/planner/agent.json", True),
            ("/p/alpha/a2a/tasks/sova-run-1/cancel", True),
            ("/p/alpha/a2a/planner/agent.json", True),
            ("/p/alpha/a2a/tasks", False),
            ("/p/alpha/healthz", False),
            ("/p//a2a/planner/agent.json", False),
            ("/a2a/tasks", False),
            ("/a2a/tasks/sova-run-1", False),
            ("/a2a/tasks//cancel", False),
            ("/a2a//agent.json", False),
            ("/.well-known/other.json", False),
            ("/", False),
            ("/work", False),
            ("/api/projects", False),
            ("/api/scheduler/digest", False),
            ("/api/telemetry/ingest/x", False),
            ("/p/alpha/api/mcp/x", False),
            ("/p//api/mcp", False),
            ("/a2a", False),
        ],
    )
    def test_exempt_paths(self, path: str, exempt: bool) -> None:
        from sova.dashboard.security import is_fail_closed_exempt

        assert is_fail_closed_exempt(path) is exempt


class TestStartupLogs:
    @pytest.mark.parametrize(
        ("host", "secret", "events"),
        [
            pytest.param(_LAN_HOST, "", ["dashboard.nonloopback_no_secret"], id="no-secret"),
            pytest.param(_LAN_HOST, "1", ["dashboard.csrf_secret_too_weak"], id="weak-secret"),
            pytest.param("0.0.0.0", "1", ["dashboard.nonloopback_no_secret"], id="wildcard"),
            pytest.param(_LAN_HOST, _SECRET, [], id="strong-secret"),
        ],
    )
    def test_fail_closed_event_names_the_fix(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch, host: str, secret: str, events: list[str]
    ) -> None:
        from structlog.testing import capture_logs

        from sova.dashboard.app import create_app

        monkeypatch.setenv("SOVA_DASHBOARD_CSRF_SECRET", secret)
        with capture_logs() as logs:
            create_app(project_dir=tmp_path, host=host, port=8111)
        names = {"dashboard.nonloopback_no_secret", "dashboard.csrf_secret_too_weak"}
        assert [e["event"] for e in logs if e["event"] in names] == events

    def test_logins_without_origins_are_reported(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        from structlog.testing import capture_logs

        from sova.dashboard.app import create_app

        monkeypatch.setenv("SOVA_DASHBOARD_PROXY_ALLOWED_LOGINS", '["owner@github"]')
        with capture_logs() as logs:
            create_app(project_dir=tmp_path)
        assert [e["event"] for e in logs if e["event"].startswith("dashboard.proxy_")] == [
            "dashboard.proxy_logins_ignored"
        ]
