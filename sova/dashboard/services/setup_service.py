"""Setup service: project scanning, detection, and configuration.

Provides the business logic for the setup wizard: directory browsing,
tech stack detection, and the configuration a new project starts with.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import re
import shutil
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import httpx

from sova.config.legacy_toml import import_legacy_config
from sova.config.loader import load_config
from sova.config.root import is_project_dir, owning_config_dir
from sova.dashboard.services.health_service import invalidate_health_checks_cache
from sova.knowledge.personas import detect_persona, is_django_project, requirements_mention
from sova.settings.store import shared_key_usage
from sova.utils.env import configured_passthrough, scrub_agent_env
from sova.utils.formatting import decimal_to_json
from sova.utils.logging import get_logger
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.ipc.runtime import AgentRuntime
    from sova.llm.backends import Backend
    from sova.llm.provider import LLMProvider

log = get_logger(component="dashboard.setup")


class AuthStatusResponse(TypedDict):
    """``GET /auth/status``: the configured LLM provider's auth state, as ``get_auth_status()`` reports it.

    ``account`` holds the provider's ``_ACCOUNT_FIELDS`` it reported, or None when it reported none.
    """

    provider: str
    authenticated: bool
    detail: str
    account: dict[str, Any] | None
    api_key_configured: bool
    routing_warnings: list[str]
    checked_at: str
    cached: bool


class ReconnectAvailability(TypedDict):
    """Whether a CLI-owned reconnect flow can run here (``reconnect_availability()``); ``reason`` is "" when it can."""

    can_reconnect: bool
    reason: str
    detail: str


class LLMProviderCandidate(TypedDict):
    """One ``llm.provider`` candidate on the Connections page; ``routing_backend`` is on ``claude-code`` only."""

    id: str
    label: str
    active: bool
    requires_model: bool
    configured_model: str
    configured_api_base: str
    available: bool
    detail: str
    routing_backend: NotRequired[str]


class RuntimeCandidate(TypedDict):
    """One ``agent.runtime`` candidate on the Connections page."""

    id: str
    label: str
    active: bool
    available: bool
    detail: str


class SharedKeyState(TypedDict):
    """The machine-level OpenAI key: whether it exists, whether this project uses it, and which projects do."""

    entry_exists: bool
    in_use: bool
    projects: list[str]
    shadowed: list[str]
    unreadable: list[str]
    registry_readable: bool


class ConnectionCatalogResponse(TypedDict):
    """``GET /connections``: every LLM provider and agent runtime with its readiness state."""

    llm_providers: list[LLMProviderCandidate]
    runtimes: list[RuntimeCandidate]
    api_key_configured: bool
    keyring_available: bool
    shared_key: SharedKeyState
    reconnect: ReconnectAvailability
    checked_at: str


_PACKAGE_JSON = "package.json"
_PYPROJECT_TOML = "pyproject.toml"
_REQUIREMENTS_TXT = "requirements.txt"

# TTL matches the provider-status-widget.js poll interval so a poll never
# re-probes the CLI more than once per interval.
_AUTH_STATUS_CACHE_TTL = 60.0
_auth_status_cache: dict[str, tuple[float, dict]] = {}
# project dir -> single-flight lock, mirroring coderabbit_quota.py's per-repo
# lock so concurrent uncached requests for the same project share one probe
# instead of each spawning duplicate `claude --version` / `claude auth status` calls.
_auth_status_locks: dict[str, asyncio.Lock] = {}

# The footer's `github_user` is read during template rendering, which runs synchronously on the event
# loop, and `load_config()` opens SQLite with a busy timeout. Caching a successful read per project
# keeps that blocking path to at most one hit per TTL instead of one per page render.
_GITHUB_USER_CACHE_TTL = 60.0
_github_user_cache: dict[str, tuple[float, str]] = {}

# Allowlist, not a denylist: the account payload is whatever `claude auth
# status --json` happens to print, so a field a future CLI version adds (a
# token, a session id) would otherwise be served verbatim by an endpoint that
# is explicitly forbidden from exposing secret material. Only these six fields
# are part of the verified contract in issue #933.
_ACCOUNT_FIELDS = ("email", "authMethod", "apiProvider", "orgId", "orgName", "subscriptionType")

_PROJECT_MARKERS = (
    ".git",
    _PACKAGE_JSON,
    _PYPROJECT_TOML,
    "Cargo.toml",
    "go.mod",
    "manage.py",
    "Makefile",
    _REQUIREMENTS_TXT,
)

_SKIP_DIRS = frozenset(
    {
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "dist",
        "build",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "target",
    }
)


def browse_directory(path: str) -> dict:
    """List directories for the project browser."""
    resolved = Path(path).expanduser().resolve() if path else Path.home()
    if not resolved.is_dir():
        resolved = resolved.parent

    entries: list[dict] = []

    # Parent directory
    if resolved != resolved.parent:
        entries.append({"name": "..", "path": str(resolved.parent), "is_project": False})

    try:
        for child in sorted(resolved.iterdir()):
            if not child.is_dir():
                continue
            name = child.name
            if name.startswith(".") and name != ".claude":
                continue
            if name in _SKIP_DIRS:
                continue

            is_project = any((child / marker).exists() for marker in _PROJECT_MARKERS)
            has_sova = is_project_dir(child)

            entries.append(
                {
                    "name": name,
                    "path": str(child),
                    "is_project": is_project,
                    "has_sova": has_sova,
                }
            )
    except PermissionError:
        pass

    return {"current": str(resolved), "entries": entries}


class SettingsUnreadableError(RuntimeError):
    """The stored settings could not be read, so nothing says whether SOVA is installed.

    ``user_message`` is author-written and names no URL or path, so a route may answer with it.
    """

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


def _installed_config(project: Path) -> tuple[bool, dict[str, Any]]:
    """Whether SOVA is installed in *project* itself, and the settings it has, by dotted key.

    Raises ``LegacyConfigError`` or ``SettingsUnreadableError`` instead of answering for a project it cannot read.
    """
    from sova.config.db_loader import _flatten_config_dict, config_db_unreadable_reason, read_stored_settings

    installed = is_project_dir(project)
    file_values: dict[str, Any] = {}
    # A directory of a linked worktree uses another checkout's config, which is not what is installed here.
    if owning_config_dir(project) == project:
        # Before the direct database read below; a project with no database yet answers with the old file's values.
        file_values = import_legacy_config(project).values
    stored = read_stored_settings(project)
    if stored is None:
        raise SettingsUnreadableError(config_db_unreadable_reason(project) or "The settings database could not be read")
    return installed or bool(stored), _flatten_config_dict(stored or file_values)


async def scan_project(project_path: str) -> dict:
    """Scan a project to detect tech stack, repo, and suggest config.

    Raises ``LegacyConfigError`` or ``SettingsUnreadableError`` for an installed project whose settings it cannot read.
    """
    project = Path(project_path).expanduser().resolve()
    if not project.is_dir():
        return {"error": f"Directory not found: {project}"}

    stack = await asyncio.to_thread(_detect_tech_stack, project)
    persona: str | None
    try:
        persona = await asyncio.to_thread(detect_persona, project) or ""
    except OSError:
        log.warning("setup.scan.persona_undetermined", project=str(project), exc_info=True)
        persona = None
    github_repo = await _detect_github_repo(project)
    base_branch = await _detect_base_branch(project)
    test_cmd = _detect_cmd(project, "test", "test", "")
    lint_cmd = _detect_cmd(project, "lint", "lint", "")
    format_cmd = _detect_cmd(project, "format", "format", "")

    already_installed, config = await asyncio.to_thread(_installed_config, project)
    existing_config = {k: str(v) for k, v in config.items()}

    return {
        "project_path": str(project),
        "project_name": project.name,
        "tech_stack": stack,
        "persona": persona,
        "github_repo": github_repo,
        "base_branch": base_branch,
        "test_cmd": test_cmd,
        "lint_cmd": lint_cmd,
        "format_cmd": format_cmd,
        "already_installed": already_installed,
        "existing_config": existing_config,
    }


@dataclass
class SetupConfig:
    """The configuration values the setup wizard submits."""

    github_repo: str = ""
    github_user: str = ""
    base_branch: str = "main"
    test_cmd: str = "make test"
    lint_cmd: str = "make lint"
    format_cmd: str = "make format"
    task_source: str = "github"
    # None stores no agent.model row: the saved model profile, else the built-in default, then applies.
    agent_model: str | None = None
    max_budget: str = "10.00"
    branch_naming: str = "conventional"
    commit_format: str = "conventional"
    ai_coauthor: bool = True
    pr_title_format: str = "conventional"
    # Jira-specific fields
    jira_base_url: str = ""
    jira_email: str = ""
    jira_project_key: str = ""
    jira_component: str = ""
    jira_status_mapping: dict[str, str] | None = None
    jira_track_agent_work: bool = False


def generate_config_dict(config: SetupConfig) -> dict:
    """Generate a config dict from wizard form data for DB storage.

    Maps ``[branch]`` and ``[pr]`` fields to the correct ``ProjectConfig``
    fields: ``commit.branch_naming``, ``commit.pr_title_format``,
    ``commit.ai_coauthor``.
    """
    result: dict = {
        "github_repo": config.github_repo,
        "github_user": config.github_user,
        "base_branch": config.base_branch,
        "test_cmd": config.test_cmd,
        "lint_cmd": config.lint_cmd,
        "format_cmd": config.format_cmd,
        "task_source": {"type": config.task_source},
        "agent": {"max_budget": config.max_budget}
        if config.agent_model is None
        else {"model": config.agent_model, "max_budget": config.max_budget},
        "review": {"enabled": True},
        "commit": {
            "format": config.commit_format,
            "ai_coauthor": config.ai_coauthor,
            "branch_naming": config.branch_naming,
            "pr_title_format": config.pr_title_format,
        },
        "triage": {"auto_label": True, "min_confidence": 0.7},
        "roles": {"default": "developer"},
    }

    if config.task_source == "jira":
        jira_fields: dict = {}
        for key, value in [
            ("jira_base_url", config.jira_base_url),
            ("jira_email", config.jira_email),
            ("jira_project_key", config.jira_project_key),
            ("jira_component", config.jira_component),
        ]:
            if value:
                jira_fields[key] = value
        if config.jira_track_agent_work:
            jira_fields["jira_track_agent_work"] = True
        if config.jira_status_mapping:
            jira_fields["jira_status_mapping"] = config.jira_status_mapping
        result["task_source"].update(jira_fields)

    return result


# Detection helpers --------------------------------------------------------


def _detect_tech_stack(project: Path) -> list[str]:
    stack: list[str] = []
    frameworks = []
    # A file the scan cannot read leaves its framework unnamed; the wizard still answers.
    try:
        if is_django_project(project):
            frameworks.append("django")
    except OSError:
        log.warning("setup.scan.django_undetermined", project=str(project), exc_info=True)
    try:
        if requirements_mention(project, "fastapi"):
            frameworks.append("fastapi")
    except OSError:
        log.warning("setup.scan.fastapi_undetermined", project=str(project), exc_info=True)
    if frameworks or any((project / f).exists() for f in (_REQUIREMENTS_TXT, _PYPROJECT_TOML, "setup.py", "Pipfile")):
        stack += ["python", *frameworks]
    if (project / _PACKAGE_JSON).exists():
        stack.append("javascript")
        try:
            pkg = (project / _PACKAGE_JSON).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            pkg = ""
        if '"react"' in pkg:
            stack.append("react")
        if '"next"' in pkg:
            stack.append("nextjs")
        if (project / "tsconfig.json").exists():
            stack.append("typescript")
        from sova.utils.package_json import has_dependency

        if has_dependency(project, "@patternfly/react-core"):
            stack.append("patternfly")
    if (project / "go.mod").exists():
        stack.append("go")
    if (project / "Cargo.toml").exists():
        stack.append("rust")
    try:
        manifests = list(project.rglob("__manifest__.py"))
        if any("'name'" in m.read_text(encoding="utf-8", errors="ignore") for m in manifests[:5]):
            stack.append("odoo")
    except OSError:
        pass
    return stack


async def _detect_github_repo(project: Path) -> str:
    result = await run("git", "remote", "get-url", "origin", cwd=project, timeout=5)
    if result.success:
        m = re.search(r"github\.com[^:/]*[:/]([^/]+/[^/.]+)", result.stdout.strip())
        if m:
            return m.group(1)
    return ""


async def _detect_base_branch(project: Path) -> str:
    for branch in ["main", "master", "develop", "dev"]:
        result = await run("git", "rev-parse", "--verify", branch, cwd=project, timeout=5)
        if result.success:
            return branch
    return "main"


def _detect_cmd(project: Path, makefile_target: str, pkg_script: str, fallback: str) -> str:
    makefile = project / "Makefile"
    if makefile.exists() and re.search(
        rf"^{makefile_target}:", makefile.read_text(encoding="utf-8", errors="ignore"), re.MULTILINE
    ):
        return f"make {makefile_target}"
    pkg = project / _PACKAGE_JSON
    if pkg.exists() and f'"{pkg_script}"' in pkg.read_text(encoding="utf-8", errors="ignore"):
        return f"npm run {pkg_script}"
    return fallback


_SUGGESTED_STATUS_MAPPING: dict[str, str] = {
    "To Do": "backlog",
    "Backlog": "backlog",
    "Open": "backlog",
    "New": "needs_spec",
    "Refinement": "needs_spec",
    "In Progress": "in_progress",
    "In Development": "in_progress",
    "Code Review": "in_review",
    "Review": "in_review",
    "In Review": "in_review",
    "Done": "done",
    "Closed": "done",
    "Resolved": "done",
}


def _validate_jira_base_url(base_url: str) -> str:
    """Validate and normalize a Jira base URL.

    Ensures the URL uses HTTPS and the hostname is not a private/internal
    address. Rejects localhost, loopback, link-local, and RFC-1918 private
    IP ranges to prevent SSRF.
    """
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(base_url.rstrip("/"))
    if parsed.scheme != "https":
        raise ValueError(f"Invalid Jira URL scheme: {parsed.scheme!r} (only https is allowed)")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Jira URL must include a hostname")

    # Block well-known internal hostnames
    _blocked = {"localhost", "localhost.localdomain", "127.0.0.1", "::1", "[::1]"}
    if hostname.lower() in _blocked:
        raise ValueError(f"Jira URL must not point to a local address: {hostname!r}")

    # Resolve hostname and reject private/reserved IPs
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        # Not a literal IP: resolve DNS
        try:
            resolved = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
            for _family, _type, _proto, _canonname, sockaddr in resolved:
                addr = ipaddress.ip_address(sockaddr[0])
                if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
                    raise ValueError(f"Jira URL hostname {hostname!r} resolves to a private/reserved address: {addr}")
        except socket.gaierror:
            # Cannot resolve: allow (the actual HTTP request will fail)
            pass
    else:
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
            raise ValueError(f"Jira URL must not point to a private/reserved address: {hostname!r}")

    return f"https://{hostname}{f':{parsed.port}' if parsed.port else ''}"


async def _jira_api_get(base_url: str, email: str, api_token: str, endpoint: str) -> httpx.Response:
    """Make an authenticated GET request to the Jira REST API v3."""
    validated_base = _validate_jira_base_url(base_url)
    credentials = base64.b64encode(f"{email}:{api_token}".encode()).decode()
    headers = {
        "Authorization": f"Basic {credentials}",
        "Accept": "application/json",
    }
    # endpoint is always a hardcoded constant from callers (e.g. "myself", "project")
    url = f"{validated_base}/rest/api/3/{endpoint}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        return await client.get(url, headers=headers)


async def test_jira_connection(base_url: str, email: str, api_token: str) -> dict:
    """Test Jira connection credentials by calling /rest/api/3/myself."""
    try:
        resp = await _jira_api_get(base_url, email, api_token, "myself")
        if resp.status_code == 200:
            data = resp.json()
            return {
                "status": "ok",
                "display_name": data.get("displayName", ""),
                "email": data.get("emailAddress", ""),
            }
        return {"status": "error", "detail": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    except Exception as e:  # noqa: BLE001 (connection test reports any failure to the user)
        log.exception("jira_test.failed")
        return {"status": "error", "detail": str(e)}


async def discover_jira_projects(base_url: str, email: str, api_token: str) -> dict:
    """List accessible Jira projects."""
    try:
        resp = await _jira_api_get(base_url, email, api_token, "project")
        if resp.status_code != 200:
            return {"status": "error", "detail": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        projects = [
            {
                "key": p.get("key", ""),
                "name": p.get("name", ""),
                "lead": (p.get("lead") or {}).get("displayName", ""),
            }
            for p in resp.json()
        ]
        return {"status": "ok", "projects": projects}
    except httpx.HTTPError as e:
        return {"status": "error", "detail": str(e)}


def _validate_jira_project_key(project_key: str) -> str:
    """Validate and return a safe Jira project key (uppercase letters + optional digits)."""
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,255}", project_key):
        raise ValueError(f"Invalid Jira project key: {project_key!r}")
    return project_key


async def discover_jira_statuses(
    base_url: str,
    email: str,
    api_token: str,
    project_key: str,
) -> dict:
    """Discover workflow statuses for a Jira project and suggest mapping."""
    try:
        safe_key = _validate_jira_project_key(project_key)
        resp = await _jira_api_get(base_url, email, api_token, f"project/{safe_key}/statuses")
        if resp.status_code != 200:
            return {"status": "error", "detail": f"HTTP {resp.status_code}: {resp.text[:200]}"}

        # Parse statuses from all issue types
        seen: set[str] = set()
        statuses: list[dict[str, str]] = []
        for issue_type in resp.json():
            for s in issue_type.get("statuses", []):
                name = s.get("name", "")
                if name and name not in seen:
                    seen.add(name)
                    category = s.get("statusCategory", {}).get("name", "")
                    statuses.append({"name": name, "category": category})

        suggested_mapping = {
            s["name"]: _SUGGESTED_STATUS_MAPPING[s["name"]] for s in statuses if s["name"] in _SUGGESTED_STATUS_MAPPING
        }

        return {"status": "ok", "statuses": statuses, "suggested_mapping": suggested_mapping}
    except ValueError as e:
        return {"status": "error", "detail": str(e)}
    except httpx.HTTPError as e:
        return {"status": "error", "detail": str(e)}


def get_github_user(project_dir: Path | None) -> str | None:
    """The project's configured ``github_user`` for the sidebar footer: ``""`` when unset, ``None`` when unreadable.

    A config failure returns ``None`` rather than raising, so a broken or missing config only drops the
    footer's account segment instead of crashing every page render, and is never cached, so the next render
    retries. A successful read is cached per project for ``_GITHUB_USER_CACHE_TTL`` seconds. Falls back to
    the single-project default when no project is scoped.
    """
    from sova.runs.pool import get_default_project_dir

    resolved_dir = project_dir or get_default_project_dir()
    cache_key = str(resolved_dir)
    now = time.monotonic()
    cached = _github_user_cache.get(cache_key)
    if cached and (now - cached[0]) < _GITHUB_USER_CACHE_TTL:
        return cached[1]

    try:
        cfg = load_config(resolved_dir)
        user = (cfg.github_user or "").strip()
    except Exception:  # noqa: BLE001 (a broken config must only hide the footer's account segment)
        log.debug("setup.github_user_unavailable", exc_info=True)
        return None
    _github_user_cache[cache_key] = (now, user)
    return user


async def get_auth_status(project_dir: Path) -> AuthStatusResponse:
    """Assemble the read-only LLM provider auth status for the dashboard widget.

    Cached per project directory for ``_AUTH_STATUS_CACHE_TTL`` seconds so the
    CLI auth probe isn't re-run on every widget poll. A ``create_provider``
    ``ValueError`` (unknown/misconfigured provider type) is a routine
    misconfigured state, reported here rather than raised, mirroring
    ``sova/utils/diagnostics.py:_check_llm_provider``. Any other exception
    (e.g. config load failure) propagates so the router can turn it into a
    503 (a genuine service failure, not a status to report).
    """
    from sova.llm.provider import create_provider
    from sova.utils.env import PROVIDER_ROUTING_VARS

    cache_key = str(project_dir.resolve())
    now = time.monotonic()
    cached = _auth_status_cache.get(cache_key)
    if cached and (now - cached[0]) < _AUTH_STATUS_CACHE_TTL:
        return {**cached[1], "cached": True}

    lock = _auth_status_locks.setdefault(cache_key, asyncio.Lock())
    async with lock:
        # Recheck after acquiring: another task may have refreshed while we waited
        now = time.monotonic()
        cached = _auth_status_cache.get(cache_key)
        if cached and (now - cached[0]) < _AUTH_STATUS_CACHE_TTL:
            return {**cached[1], "cached": True}

        cfg = await asyncio.to_thread(load_config, project_dir)
        result = {
            "provider": cfg.llm.provider,
            "authenticated": False,
            "detail": "",
            "account": None,
            "api_key_configured": bool(cfg.llm.api_key),
            "routing_warnings": sorted(PROVIDER_ROUTING_VARS & os.environ.keys()),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            provider = create_provider(cfg.llm, project_dir)
        except ValueError as exc:
            result["detail"] = str(exc)
        else:
            result["authenticated"], result["detail"] = await provider.check_available()
            get_auth_details = getattr(provider, "get_auth_details", None)
            account = await get_auth_details() if get_auth_details is not None else None
            if get_auth_details is not None:
                # check_available() fails open on an unreadable/unknown auth
                # probe so agent spawning isn't blocked; the widget must not
                # report that same fail-open case as a confirmed login. Only
                # a get_auth_details() payload counts as authenticated here.
                result["authenticated"] = account is not None
            if account is not None:
                account = {k: account[k] for k in _ACCOUNT_FIELDS if k in account}
            result["account"] = account

        _auth_status_cache[cache_key] = (time.monotonic(), result)
        return {**result, "cached": False}


def _invalidate_auth_status_cache(project_dir: Path) -> None:
    """Drop the cached /auth/status result so the next read re-probes immediately.

    Called after a reconnect completes or a candidate is activated: both
    change the real answer right away, and waiting out ``_AUTH_STATUS_CACHE_TTL``
    would show stale state on the page that just caused the change.
    """
    _auth_status_cache.pop(str(project_dir.resolve()), None)


# Connections page: provider/runtime catalog ---------------------------------

# Display order matches the dashboard's "AI provider for SOVA calls" list.
_LLM_PROVIDER_LABELS: dict[str, str] = {
    "claude-code": "Claude Code (Anthropic subscription)",
    "anthropic": "Anthropic API",
    "openai": "OpenAI",
    "ollama": "Ollama (local)",
    "vertex": "Google Vertex AI",
    "litellm": "LiteLLM (generic routing)",
    "hybrid": "Hybrid (generic routing)",
}

# These three have no shared default model (see LLMConfig's cross-field
# validator): an inactive candidate catalog entry can't construct a real
# LLMConfig for them without one, so the catalog check bypasses LLMConfig
# entirely and talks to the provider class directly (see _check_llm_candidate).
# Must match sova/config/models.py:_VENDOR_MODEL_EXAMPLES exactly, as
# _LLM_PROVIDER_LABELS/_RUNTIME_LABELS above must match the LLMConfig.provider
# and AgentConfig.runtime Literals (all three pinned by
# tests/test_connections_api.py::TestConnectionsAPI::test_catalog_tables_match_config).
_LLM_MODEL_REQUIRED = frozenset({"openai", "ollama", "vertex"})

_RUNTIME_LABELS: dict[str, str] = {
    "claude-code": "Claude Code",
    "aider": "Aider",
    "codex": "Codex",
}

# Placeholder passed to LiteLLMProvider for an inactive model-required
# candidate's catalog readiness check: check_available() for openai/ollama/
# vertex never reads self.model (it checks vendor credentials/connectivity
# instead), so this value is never actually sent anywhere.
_CATALOG_PLACEHOLDER_MODEL = "unconfigured"

# Hard upper bound on how long a `claude auth login` subprocess may run
# before it is killed and reported as timed out (no browser callback).
_RECONNECT_TIMEOUT = 300.0
# Hard upper bound on a flow's post-login re-check (gh auth status, a non-interactive token refresh), so a
# stalled network can never leave a session "running" after its child has exited.
_POST_CHECK_TIMEOUT = 60.0
_CANCEL_GRACE_PERIOD = 2.0
_EXIT_POLL_INTERVAL = 0.05


async def _wait_for_exit(process: asyncio.subprocess.Process, timeout: float) -> None:
    """Wait until *process* has exited, or raise TimeoutError after *timeout* seconds.

    ``Process.wait()`` resolves only once every pipe to the child has closed as well. A browser that gh launched
    inherits gh's piped stdout and can outlive gh, so waiting on it would report a finished login as a timeout and
    block the watcher. ``returncode`` is set the moment the child itself exits, so poll that instead.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while process.returncode is None:
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError
        await asyncio.sleep(_EXIT_POLL_INTERVAL)


def _build_llm_candidate_provider(
    provider_id: str, cfg, project_dir: Path, *, model: str = "", api_base: str = ""
) -> LLMProvider:
    """Construct the provider class for *provider_id* without going through LLMConfig.

    ``create_provider(cfg.llm)`` takes the project's single, already-validated
    ``LLMConfig``, which only ever describes the *active* provider. A catalog
    entry for every other candidate needs the same ``check_available()``
    contract without that validated object (openai/ollama/vertex require a
    non-empty model at the ``LLMConfig`` level, which an inactive candidate
    may not have), so this builds the provider class directly instead.

    The resolved API key is scoped to ``(project_dir, provider_id)``, not the
    project's currently-active provider: this lets an operator probe a
    not-yet-active candidate's own previously-saved credential (issue #1148).

    The legacy unscoped keyring entry and the plaintext database value are
    both artifacts of whichever provider was active at the time they were
    written (``cfg.llm.api_key`` is a single, unscoped database row, not
    keyed by provider). Both are therefore only passed as fallbacks when
    *provider_id* is the project's currently-active provider; an inactive
    candidate (e.g. probing "openai" while "anthropic" is active) must
    resolve purely from its own scoped keyring entry, never fall through to
    a different vendor's leftover legacy/database credential (CodeRabbit,
    issue #1148). The shared key is no such leftover: a project may opt in
    to it before it activates OpenAI, so that probe reads it.
    """
    from sova.llm.keyring_store import resolve_secret, scoped_secret_name, shared_name_for

    is_active = provider_id == cfg.llm.provider
    legacy_name = "llm.api_key" if is_active else None
    db_value = cfg.llm.api_key if is_active else None

    if provider_id == "claude-code":
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        return ClaudeCodeProvider()

    if provider_id == "anthropic":
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        scoped_name = scoped_secret_name("llm.api_key", project_dir, provider_id)
        api_key = resolve_secret(scoped_name, db_value, legacy_name=legacy_name)
        return AnthropicAPIProvider(model=model, api_key=api_key)

    from sova.llm.litellm_provider import LiteLLMProvider

    scoped_name = scoped_secret_name("llm.api_key", project_dir, provider_id)
    # A base named only by the request has no approval to receive the shared key; the saved one does.
    saved_base = cfg.llm.api_base if is_active else ""
    shared_name = shared_name_for("llm.api_key", cfg.llm.api_key, provider_id) if api_base in ("", saved_base) else None
    api_key = (
        resolve_secret(scoped_name, db_value, legacy_name=legacy_name, shared_name=shared_name)
        if provider_id == "openai"
        else ""
    )
    return LiteLLMProvider(
        model=model or "claude-sonnet-4-6", api_base=api_base or None, vendor=provider_id, api_key=api_key or None
    )


async def _check_llm_candidate(provider_id: str, cfg, project_dir: Path) -> dict:
    """Run check_available() for one llm.provider catalog candidate.

    Never raises: any construction or probe failure is reported as
    unavailable rather than breaking the whole catalog response.
    """
    is_active = provider_id == cfg.llm.provider
    model = cfg.llm.model if is_active and cfg.llm.model else _CATALOG_PLACEHOLDER_MODEL
    api_base = cfg.llm.api_base if is_active else ""
    try:
        provider = _build_llm_candidate_provider(provider_id, cfg, project_dir, model=model, api_base=api_base)
        available, detail = await provider.check_available()
    except Exception as exc:  # noqa: BLE001 (a broken candidate reports unavailable, never breaks the catalog)
        log.info("setup.connections.llm_candidate_check_failed", provider=provider_id, exc_info=True)
        return {"available": False, "detail": str(exc)}
    return {"available": available, "detail": detail}


async def _check_runtime_candidate(runtime_id: str, cfg) -> dict:
    """Run check_available() for one agent.runtime catalog candidate. Never raises."""
    from sova.ipc.runtime import create_runtime

    try:
        runtime = create_runtime(runtime_id, codex=cfg.codex)
        available, detail = await runtime.check_available()
    except Exception as exc:  # noqa: BLE001 (a broken candidate reports unavailable, never breaks the catalog)
        log.info("setup.connections.runtime_candidate_check_failed", runtime=runtime_id, exc_info=True)
        return {"available": False, "detail": str(exc)}
    return {"available": available, "detail": detail}


def _claude_cli_backend() -> Backend:
    """Return the backend a spawned Claude CLI child would actually route to.

    Detected from that child's scrubbed environment, not this (parent) process's
    raw ``os.environ``, for the same reason ``sova/llm/client.py:resolve_alias``
    does it: ``sova.ipc.runtime``/``sova.llm.providers.claude_code`` strip
    ``CLAUDE_CODE_USE_VERTEX``/``CLAUDE_CODE_USE_BEDROCK`` unless
    ``agent.env_passthrough`` opts them back in, so a routing var set in the
    server's own environment but never forwarded is not actual routing. Reading
    the raw environment here would make the Connections page hide the
    ``claude auth login`` button and tell the operator to refresh Google ADC on
    a deployment whose CLI is really firstParty (CodeRabbit, PR #1106).

    ``routing_env_vars_present()`` is a raw-``os.environ`` pre-check so the
    config load behind ``configured_passthrough()`` is only paid when one of the
    two vars is actually set.
    """
    from sova.llm.backends import detect_backend, routing_env_vars_present

    env = scrub_agent_env(passthrough=configured_passthrough()) if routing_env_vars_present() else None
    return detect_backend(SimpleNamespace(provider="claude-code"), env=env)


async def get_connection_catalog(project_dir: Path, *, is_loopback_bind: bool = True) -> ConnectionCatalogResponse:
    """List every supported LLM provider and agent runtime with its readiness state.

    Backs the Connections page. Every candidate is probed concurrently (each
    ``check_available()`` is an independent CLI/network call), and a failing
    candidate never prevents the others from reporting.

    ``is_loopback_bind`` feeds ``reconnect_availability()`` so the page can
    suppress/replace the `claude auth login` button when this dashboard
    session cannot complete it. Defaults to ``True`` (today's assumed-local
    behavior) for any caller that does not thread the dashboard's own bind
    signal through.
    """
    from sova.llm import keyring_store

    cfg = await asyncio.to_thread(load_config, project_dir)

    llm_ids = list(_LLM_PROVIDER_LABELS)
    runtime_ids = list(_RUNTIME_LABELS)
    llm_checks, runtime_checks = await asyncio.gather(
        asyncio.gather(*(_check_llm_candidate(pid, cfg, project_dir) for pid in llm_ids)),
        asyncio.gather(*(_check_runtime_candidate(rid, cfg) for rid in runtime_ids)),
    )
    usage = await asyncio.to_thread(shared_key_usage, project_dir)

    # Vertex/Bedrock CLI routing is a property of the environment, not of
    # whichever llm.provider happens to be active, so it is reported on the
    # claude-code candidate regardless of whether that candidate is active.
    routing_backend = str(_claude_cli_backend())

    llm_candidates: list[LLMProviderCandidate] = []
    for provider_id, check in zip(llm_ids, llm_checks, strict=True):
        is_active = provider_id == cfg.llm.provider
        entry: LLMProviderCandidate = {
            "id": provider_id,
            "label": _LLM_PROVIDER_LABELS[provider_id],
            "active": is_active,
            "requires_model": provider_id in _LLM_MODEL_REQUIRED,
            "configured_model": cfg.llm.model if is_active else "",
            # Prefilled into the page's api base input so a Validate click on the
            # active candidate probes the host it is really configured against,
            # rather than silently falling back to the vendor default.
            "configured_api_base": cfg.llm.api_base if is_active else "",
            "available": check["available"],
            "detail": check["detail"],
        }
        if provider_id == "claude-code":
            entry["routing_backend"] = routing_backend
        llm_candidates.append(entry)

    runtime_candidates: list[RuntimeCandidate] = [
        {
            "id": runtime_id,
            "label": _RUNTIME_LABELS[runtime_id],
            "active": runtime_id == cfg.agent.runtime,
            "available": check["available"],
            "detail": check["detail"],
        }
        for runtime_id, check in zip(runtime_ids, runtime_checks, strict=True)
    ]

    return {
        "llm_providers": llm_candidates,
        "runtimes": runtime_candidates,
        "api_key_configured": bool(cfg.llm.api_key),
        "keyring_available": keyring_store.is_keyring_available(),
        "shared_key": {
            "entry_exists": usage.entry_exists,
            "in_use": cfg.llm.api_key == keyring_store.SHARED_MARKER,
            "projects": list(usage.projects),
            "shadowed": list(usage.shadowed),
            "unreadable": list(usage.unreadable),
            "registry_readable": usage.registry_readable,
        },
        "reconnect": reconnect_availability(is_loopback_bind=is_loopback_bind),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


# Connections page: validate / activate / test -------------------------------


async def _build_llm_candidate_for_request(
    project_dir: Path, provider: str, model: str, api_base: str
) -> tuple[LLMProvider | None, dict | None]:
    """Turn a (provider, model, api_base) request triple into a probe-ready provider.

    Shared by validate_llm_candidate and test_llm_candidate: both reject the
    same empty-model case for a model-required provider and report a
    construction failure rather than raising. Returns ``(provider, None)`` on
    success and ``(None, error)`` otherwise; *model* and *api_base* must
    already be stripped.
    """
    if provider in _LLM_MODEL_REQUIRED and not model:
        return None, {"ok": False, "reason": "missing_model", "detail": f"'{provider}' requires an explicit model"}

    cfg = await asyncio.to_thread(load_config, project_dir)
    try:
        return _build_llm_candidate_provider(provider, cfg, project_dir, model=model, api_base=api_base), None
    except Exception as exc:  # noqa: BLE001 (construction failure is reported, not raised, to the caller)
        return None, {"ok": False, "reason": "create_failed", "detail": str(exc)}


async def _probe_availability(candidate: LLMProvider | AgentRuntime) -> dict:
    """Run check_available() on a candidate, in the validate endpoints' result shape.

    Shared by the LLM and runtime validate paths, which distinguish the same
    two failure modes: the probe itself blew up (check_failed) versus the probe
    answered that the candidate is not usable (not_authenticated).
    """
    try:
        available, detail = await candidate.check_available()
    except Exception as exc:  # noqa: BLE001 (probe failure is reported, not raised, to the caller)
        return {"ok": False, "reason": "check_failed", "detail": str(exc)}
    if not available:
        return {"ok": False, "reason": "not_authenticated", "detail": detail}
    return {"ok": True, "detail": detail}


async def validate_llm_candidate(project_dir: Path, provider: str, *, model: str = "", api_base: str = "") -> dict:
    """Free readiness probe for a candidate llm.provider, never persisting anything.

    Returns ``{"ok": True, "detail": ...}`` or ``{"ok": False, "reason": ..., "detail": ...}``.
    ``reason`` is one of: unknown_provider, missing_model, create_failed,
    check_failed, not_authenticated.
    """
    if provider not in _LLM_PROVIDER_LABELS:
        return {"ok": False, "reason": "unknown_provider", "detail": f"Unknown provider: {provider!r}"}

    model = model.strip()
    api_base = api_base.strip()
    candidate, error = await _build_llm_candidate_for_request(project_dir, provider, model, api_base)
    if error is not None:
        return error

    result = await _probe_availability(candidate)
    if not result["ok"] or provider not in _LLM_MODEL_REQUIRED:
        return result

    hint = await _unknown_model_hint(candidate, provider, model)
    if hint:
        result["detail"] = f"{result['detail']}; {hint}" if result["detail"] else hint
    return result


def _model_id_variants(model: str) -> set[str]:
    """Spell *model* every way an enumeration source may report the same model.

    The configured ``llm.model`` and the enumerated catalog do not always speak
    the same dialect: litellm's Vertex AI IDs carry a ``vertex_ai/`` prefix the
    Vertex publisher catalog does not (the same normalization
    ``sova/llm/client.py:resolve_alias`` applies), and Ollama's tag list always
    spells an untagged pull as ``<name>:latest``.
    """
    bare = model.removeprefix("vertex_ai/")
    return {model, bare, f"{model}:latest", f"{bare}:latest"}


async def _unknown_model_hint(candidate: LLMProvider, provider: str, model: str) -> str:
    """Return a hint when *model* is absent from the vendor's enumerated catalog, else "".

    Advisory, never a rejection. ``list_available_models()`` is best-effort
    discovery that falls back to ``CURATED_MODELS`` (four Anthropic IDs) when
    no vendor source is configured at all, which is the normal case for plain
    OpenAI with no ``api_base``. Treating that answer as authoritative rejected
    every documented openai/ollama/vertex config outright
    (``llm.model="gpt-5"`` is not in the curated Anthropic list), so an
    operator could never activate the three providers that require a model.
    Entries sourced ``"curated"`` are therefore dropped, which turns the
    fallback into "nothing to compare against" rather than a wrong answer.
    """
    try:
        models = await candidate.list_available_models()
    except Exception:  # noqa: BLE001 (enumeration is best-effort; a failure here yields no hint)
        return ""
    known_ids = {m.id for m in models if m.source != "curated"}
    if not known_ids or _model_id_variants(model) & known_ids:
        return ""
    return f"'{model}' was not in the enumerated catalog for {provider}, so it may be a typo"


async def activate_llm_candidate(project_dir: Path, provider: str, *, model: str = "", api_base: str = "") -> dict:
    """Persist *provider* as llm.provider, but only after it re-validates clean.

    All three keys are written with exactly what the card submitted, including
    an empty model or api_base: skipping an empty value would leave the old
    vendor's pin behind, so switching from openai (``llm.model="gpt-5"``) to
    anthropic would build an ``AnthropicAPIProvider(model="gpt-5")`` that fails
    on every call. Both readers of ``llm.model`` fall back when it is empty
    (``cost_service`` to ``agent.model``, ``reviewer`` to its own default), so
    clearing it is safe.

    All three keys are written in a single, all-or-nothing DB transaction via
    ``store.update_config_many()`` instead of three sequential
    ``update_config()`` calls: the combined resulting config is validated
    once, so there is no write-order dependency between a model-required
    target needing its model set first and a clear of llm.model needing the
    provider switched first, and a failure partway through the write can
    never leave a partial mix of the old provider plus the new model
    persisted (issue #1148).
    """
    validation = await validate_llm_candidate(project_dir, provider, model=model, api_base=api_base)
    if not validation["ok"]:
        return {"status": "error", **validation}

    from sova.settings import store

    model = model.strip()
    api_base = api_base.strip()
    result = await store.update_config_many(
        project_dir, {"llm.provider": provider, "llm.model": model, "llm.api_base": api_base}
    )
    if "error" in result:
        return {"status": "error", "reason": "persist_failed", "detail": result["error"]}

    # Unlike POST /settings/config (which dispatches to _reload_all_configs()
    # on every write), this path writes straight through update_config_many()
    # and must reload the in-process provider itself: otherwise the running
    # server keeps serving LLM calls through the old provider until an
    # unrelated settings write happens to touch the llm.* prefix.
    from sova.llm.client import reload_provider_async

    cfg = await asyncio.to_thread(load_config, project_dir)
    await reload_provider_async(cfg, project_dir)

    _invalidate_auth_status_cache(project_dir)
    return {"status": "ok", "provider": provider}


async def test_llm_candidate(project_dir: Path, provider: str, *, model: str = "", api_base: str = "") -> dict:
    """Run one real, billable invoke() call against a candidate LLM provider.

    Distinct from validate_llm_candidate (a free check_available() probe):
    this is the one action in the Connections page explicitly labeled as
    spending money, never triggered implicitly by validate or activate.

    Rejects an unknown provider for the same reason validate_llm_candidate
    does, and more urgently: without the check, an id outside the catalog falls
    through ``_build_llm_candidate_provider``'s LiteLLM branch and reaches a
    real, billable invoke() against the caller-supplied api_base.
    """
    if provider not in _LLM_PROVIDER_LABELS:
        return {"ok": False, "reason": "unknown_provider", "detail": f"Unknown provider: {provider!r}"}

    model = model.strip()
    api_base = api_base.strip()
    candidate, error = await _build_llm_candidate_for_request(project_dir, provider, model, api_base)
    if error is not None:
        return error

    try:
        result = await candidate.invoke("Reply with exactly one word: pong", max_tokens=8, timeout=30.0)
    except Exception as exc:  # noqa: BLE001 (invocation failure is reported, not raised, to the caller)
        return {"ok": False, "reason": "invoke_failed", "detail": str(exc)}

    return {
        "ok": True,
        "text": result.text.strip(),
        "model": result.model,
        # decimal_to_json() at the JSON boundary: the cost stays a Decimal
        # through the invoke path and is serialized as a string for display,
        # never as a float (see sova/utils/formatting.py).
        "cost_usd": decimal_to_json(result.cost_usd),
    }


async def validate_runtime_candidate(project_dir: Path, runtime: str) -> dict:
    """Free readiness probe for a candidate agent.runtime, never persisting anything."""
    if runtime not in _RUNTIME_LABELS:
        return {"ok": False, "reason": "unknown_runtime", "detail": f"Unknown runtime: {runtime!r}"}

    from sova.ipc.runtime import create_runtime

    cfg = await asyncio.to_thread(load_config, project_dir)

    try:
        candidate = create_runtime(runtime, codex=cfg.codex)
    except Exception as exc:  # noqa: BLE001 (construction failure is reported, not raised, to the caller)
        return {"ok": False, "reason": "create_failed", "detail": str(exc)}

    return await _probe_availability(candidate)


async def activate_runtime_candidate(project_dir: Path, runtime: str) -> dict:
    """Persist *runtime* as agent.runtime, but only after it re-validates clean."""
    validation = await validate_runtime_candidate(project_dir, runtime)
    if not validation["ok"]:
        return {"status": "error", **validation}

    from sova.settings import store

    result = await store.update_config(project_dir, key="agent.runtime", value=runtime)
    if "error" in result:
        return {"status": "error", "reason": "persist_failed", "detail": result["error"]}

    # Mirrors activate_llm_candidate(): this path writes straight through
    # update_config() rather than POST /settings/config, so it must reload
    # the in-process runtime itself.
    from sova.ipc.runtime import reload_runtime

    cfg = await asyncio.to_thread(load_config, project_dir)
    reload_runtime(cfg)

    _invalidate_auth_status_cache(project_dir)
    response = {"status": "ok", "runtime": runtime}
    if "warning" in result:
        response["warning"] = result["warning"]
    return response


def _is_headless_environment() -> bool:
    """Return True when this server process has no display to open a browser on.

    POSIX convention only: a GUI session sets ``DISPLAY`` (X11) or
    ``WAYLAND_DISPLAY`` (Wayland), and ``BROWSER`` is an explicit operator
    override for either. Always False on Windows/macOS, where that
    convention does not apply and no equivalent headless signal is checked.
    A separate function (rather than inlined in ``reconnect_availability``)
    so tests can patch this one signal directly, the same way
    ``_claude_cli_backend`` is mocked for the routing-backend signal.
    """
    if sys.platform in ("win32", "darwin"):
        return False
    return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("BROWSER"))


def reconnect_availability(*, is_loopback_bind: bool, flow: str = "claude") -> ReconnectAvailability:
    """Determine whether a CLI-owned reconnect flow (`claude auth login` by default) can run.

    Combines three independent signals (issue #1148, design decision 4): the
    dashboard's own loopback-only bind (the same ``app.state.is_loopback_bind``
    signal ``sova/dashboard/security.py`` uses to distinguish local from
    remote access), whether this server process itself has any browser to
    open (POSIX with neither ``DISPLAY`` nor ``WAYLAND_DISPLAY`` set and no
    ``BROWSER`` override; always assumed available on non-POSIX, where that
    convention does not apply), and the absence of ``CLAUDE_CODE_USE_VERTEX``/
    ``CLAUDE_CODE_USE_BEDROCK`` routing on the Claude CLI child this process
    would actually spawn (``_claude_cli_backend()``, already environment-aware
    rather than reading this process's raw ``os.environ``). A browser-based
    `claude auth login` cannot complete from a non-loopback dashboard session
    (the browser opens on the server's own machine, not the operator's) or a
    headless server process (an SSH session or container bound to loopback
    still has no display to open a browser on), and it is not how a Vertex-
    or Bedrock-routed CLI authenticates at all.

    The loopback and headless checks apply to every flow; the Vertex and Bedrock restriction is
    specific to the ``claude`` flow, so ``gh`` and ``google`` skip it.

    Returns ``{"can_reconnect": bool, "reason": "" | "non_loopback" |
    "headless" | "vertex_routed" | "bedrock_routed", "detail": str}`` so the
    frontend can suppress the login button and show accurate guidance
    instead of a button that can never succeed.
    """
    from sova.llm.backends import Backend

    if not is_loopback_bind:
        return {
            "can_reconnect": False,
            "reason": "non_loopback",
            "detail": "The dashboard is not bound to loopback; reconnect cannot be completed from this session.",
        }

    if _is_headless_environment():
        return {
            "can_reconnect": False,
            "reason": "headless",
            "detail": "This server process has no display to open a browser on; reconnect cannot run here.",
        }

    if flow != "claude":
        return {"can_reconnect": True, "reason": "", "detail": ""}

    backend = _claude_cli_backend()
    if backend == Backend.VERTEX:
        return {
            "can_reconnect": False,
            "reason": "vertex_routed",
            "detail": (
                "This Claude CLI is routed through Vertex AI; set up Application Default Credentials "
                "instead of `claude auth login`."
            ),
        }
    if backend == Backend.BEDROCK:
        return {
            "can_reconnect": False,
            "reason": "bedrock_routed",
            "detail": (
                "This Claude CLI is routed through Bedrock; configure AWS credentials instead of `claude auth login`."
            ),
        }
    return {"can_reconnect": True, "reason": "", "detail": ""}


# Connections page: CLI-owned reconnect flows (claude, gh, google) -----------

# The line gh prints in a non-tty child is "! One-time code (XXXX-XXXX) copied to clipboard", or
# "! First copy your one-time code: XXXX-XXXX" when it cannot reach a clipboard (verified against gh 2.102).
_GH_CODE_PATTERN = re.compile(r"one-time code\W{1,4}([A-Z0-9]{4}-[A-Z0-9]{4})\b", re.IGNORECASE)
# The code line is a few dozen characters: scanning a short rolling window keeps the buffer bounded.
_CODE_SCAN_WINDOW = 512
# One of these in the dashboard's own environment overrides any stored gh login, so a sign-in could never turn
# the row green: the flow is refused up front (reason env_token) and scrubbed from the child as defense in depth.
_GH_TOKEN_VARS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")
_GOOGLE_PROVIDERS = frozenset({"gmail", "gcal"})


def _available() -> dict:
    return {"can_reconnect": True, "reason": "", "detail": ""}


def _unavailable(reason: str, detail: str) -> dict:
    return {"can_reconnect": False, "reason": reason, "detail": detail}


def _cli_availability(binary: str) -> dict:
    if shutil.which(binary) is None:
        return _unavailable("cli_missing", f"{binary} CLI not found")
    return _available()


# The three coroutines marked NOSONAR(S7503) below do no awaiting of their own, but stay
# coroutines (accepted exception, issue #1193): _ReconnectFlow.check and .on_success are
# awaited uniformly for every flow, and the google check and the gh and google finishers do await.
async def _check_claude_flow(project_dir: Path, is_loopback_bind: bool) -> dict:  # NOSONAR(S7503)
    availability = reconnect_availability(is_loopback_bind=is_loopback_bind)
    return availability if not availability["can_reconnect"] else _cli_availability("claude")


async def _check_gh_flow(project_dir: Path, is_loopback_bind: bool) -> dict:  # NOSONAR(S7503)
    availability = reconnect_availability(is_loopback_bind=is_loopback_bind, flow="gh")
    if not availability["can_reconnect"]:
        return availability
    availability = _cli_availability("gh")
    if not availability["can_reconnect"]:
        return availability
    if any(os.environ.get(var) for var in _GH_TOKEN_VARS):
        return _unavailable(
            "env_token",
            "GH_TOKEN/GITHUB_TOKEN is set in the dashboard environment and overrides any login; "
            "unset it and restart the dashboard",
        )
    return _available()


async def _check_google_flow(project_dir: Path, is_loopback_bind: bool) -> dict:
    """Server-side gating for Google authorization, so a direct POST gets the same rejection the UI shows."""
    from sova.awareness.auth import google_oauth

    availability = reconnect_availability(is_loopback_bind=is_loopback_bind, flow="google")
    if not availability["can_reconnect"]:
        return availability
    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
    except Exception:  # noqa: BLE001 (any load or validation failure means the flow cannot be gated)
        log.warning("setup.google_flow_config_failed", exc_info=True)
        return _unavailable("config_error", "Could not load the project config")
    if not cfg.awareness.enabled or not _GOOGLE_PROVIDERS.intersection(cfg.awareness.providers):
        return _unavailable("not_configured", "No Google awareness provider (gmail, gcal) is configured")
    if google_oauth.InstalledAppFlow is None:
        return _unavailable(
            "extra_missing", "Google auth libraries not installed. Install with: pip install sova[awareness]"
        )
    if not google_oauth.DEFAULT_CREDENTIALS_PATH.is_file():
        return _unavailable(
            "credentials_missing",
            f"google_credentials.json not found at {google_oauth.DEFAULT_CREDENTIALS_PATH}. "
            "Download an OAuth Desktop client from the Google Cloud console and save it there first.",
        )
    return _available()


def _claude_argv(_project_dir: Path) -> list[str]:
    return [shutil.which("claude") or "claude", "auth", "login"]


def _gh_argv(_project_dir: Path) -> list[str]:
    return [shutil.which("gh") or "gh", "auth", "login", "--web"]


def _google_argv(project_dir: Path) -> list[str]:
    # -P keeps the child's working directory (usually the managed project repo) off sys.path, so a sova/, google/
    # or stdlib-shadowing module there is never imported in place of the installed one (requires Python 3.11+).
    return [sys.executable, "-P", "-m", "sova.awareness.auth.authorize", str(project_dir)]


async def _finish_claude(project_dir: Path) -> str:  # NOSONAR(S7503)
    _invalidate_auth_status_cache(project_dir)
    return ""


async def _gh_logged_in() -> bool:
    """The probe the health panel uses (`_check_gh_cli()`): does `gh auth status` pass."""
    return (await run("gh", "auth", "status")).success


async def _already_logged_in_gh(project_dir: Path) -> bool:
    """True when gh already has a login, so no device-code page needs opening (and the stale health row is dropped)."""
    if not await _gh_logged_in():
        return False
    invalidate_health_checks_cache(project_dir)
    return True


async def _finish_gh(project_dir: Path) -> str:
    """Exit code 0 is not proof of a login: re-run the probe the health panel uses."""
    if not await _gh_logged_in():
        return "gh auth login finished but gh auth status still reports no login"
    invalidate_health_checks_cache(project_dir)
    return ""


async def _finish_google(project_dir: Path) -> str:
    """Re-derive the real state: drop the stale credential cache, then run the non-interactive provider check."""
    from sova.awareness.auth import google_oauth

    cfg = await asyncio.to_thread(load_config, project_dir)
    google_oauth.forget_cached_credentials(cfg.awareness)
    try:
        await asyncio.to_thread(google_oauth.authenticate_google, cfg.awareness, interactive=False)
    except Exception:  # noqa: BLE001 (any failure of the re-check means no usable token)
        log.warning("setup.google_recheck_failed", exc_info=True)
        return "Google authorization finished but no usable token was found"
    invalidate_health_checks_cache(project_dir)
    return ""


@dataclass(frozen=True)
class _ReconnectFlow:
    """One interactive login the dashboard can drive: how to check, spawn, read and verify it."""

    name: str
    label: str  # names the child in failure details
    check: Callable[[Path, bool], Awaitable[dict]]
    argv: Callable[[Path], list[str]]
    on_success: Callable[[Path], Awaitable[str]]  # "" when the post-check passes, else the failure detail
    code_pattern: re.Pattern[str] | None = None  # when set, the child's output is scanned for a one-time code
    # When it returns True the login is already in place: no child is spawned and the session is born completed.
    already_done: Callable[[Path], Awaitable[bool]] | None = None
    extra_scrub: tuple[str, ...] = ()


_FLOWS: dict[str, _ReconnectFlow] = {
    "claude": _ReconnectFlow("claude", "claude auth login", _check_claude_flow, _claude_argv, _finish_claude),
    "gh": _ReconnectFlow(
        "gh",
        "gh auth login",
        _check_gh_flow,
        _gh_argv,
        _finish_gh,
        code_pattern=_GH_CODE_PATTERN,
        already_done=_already_logged_in_gh,
        extra_scrub=_GH_TOKEN_VARS,
    ),
    "google": _ReconnectFlow("google", "Google authorization", _check_google_flow, _google_argv, _finish_google),
}
RECONNECT_FLOWS = tuple(_FLOWS)


@dataclass
class _ReconnectSession:
    process: asyncio.subprocess.Process | None  # None for a session born completed, with no child to run
    started_at: float = field(default_factory=time.monotonic)
    status: str = "running"  # running | completed | failed | timeout | cancelled
    detail: str = ""
    # The gh one-time code, held in memory only while running: never logged, cleared on every terminal state.
    code: str = ""
    # Strong reference to the _watch_reconnect task. asyncio only holds a weak
    # one, so without this the watcher can be garbage-collected mid-wait,
    # leaving status pinned at "running" forever: get_reconnect_status() would
    # never report an outcome and start_reconnect()'s single-flight check would
    # reject every later reconnect for this project.
    watcher: asyncio.Task | None = None
    reader: asyncio.Task | None = None


# Keyed by (flow, resolved project dir string). A session is present for as long as a
# reconnect has ever been started for that flow and project (including after it
# finished), so get_reconnect_status() can report the terminal outcome once
# instead of going back to "idle" the instant the subprocess exits.
_reconnect_sessions: dict[tuple[str, str], _ReconnectSession] = {}
# One lock per flow guards the check-then-insert in start_reconnect() so two concurrent calls
# for the same flow and project can never both pass the "no session running" check and
# each spawn a subprocess. Held only for that brief check-and-insert, not for the
# subprocess's lifetime. Different flows are independent credentials and may run together.
_flow_start_locks: dict[str, asyncio.Lock] = {name: asyncio.Lock() for name in _FLOWS}


def _session_key(flow: str, project_dir: Path) -> tuple[str, str]:
    return (flow, str(project_dir.resolve()))


async def _read_flow_code(session: _ReconnectSession, pattern: re.Pattern[str]) -> None:
    """Scan the child's output for its one-time code, then keep draining so it never blocks on a full pipe."""
    stream = session.process.stdout if session.process is not None else None
    if stream is None:
        return
    window = ""
    try:
        while chunk := await stream.read(1024):
            # Once found, or once the session left "running" (cancel clears the code), only drain.
            if session.code or session.status != "running":
                continue
            window = (window + chunk.decode("utf-8", errors="ignore"))[-_CODE_SCAN_WINDOW:]
            match = pattern.search(window)
            if match:
                session.code = match.group(1)
                window = ""
    except (OSError, ValueError):
        log.debug("setup.reconnect_output_read_failed", exc_info=True)


async def _watch_reconnect(session: _ReconnectSession, project_dir: Path, flow: _ReconnectFlow) -> None:
    """Wait for the reconnect subprocess, applying the hard timeout.

    Runs as a background task so start_reconnect() can return immediately;
    get_reconnect_status() polls `session.status` rather than this task.
    """
    try:
        await _await_reconnect_outcome(session, project_dir, flow)
    finally:
        # No exit path may leave the session "running": the single-flight check would reject every later start.
        if session.status == "running":
            session.status = "failed"
            session.detail = f"{flow.label} ended unexpectedly"
        session.code = ""
        # The reader is left to finish on its own: it only drains once the session is terminal, and it ends at EOF
        # when the last writer closes. Cancelling it would stop the drain while a browser that gh launched may still
        # hold the pipe's write end, so that browser would block once the pipe buffer fills.


async def _await_reconnect_outcome(session: _ReconnectSession, project_dir: Path, flow: _ReconnectFlow) -> None:
    process = session.process
    if process is None:  # a session born completed has no child and no watcher; never reached
        return
    try:
        await _wait_for_exit(process, _RECONNECT_TIMEOUT)
    except TimeoutError:
        if session.status != "cancelled":
            session.status = "timeout"
            session.detail = "Reconnect timed out waiting for browser login"
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        # Bounded so the watcher always reaches its finally block, which clears the one-time code.
        with contextlib.suppress(TimeoutError):
            await _wait_for_exit(process, _CANCEL_GRACE_PERIOD)
        return

    if session.status == "cancelled":
        return
    if process.returncode != 0:
        session.status = "failed"
        session.detail = f"{flow.label} exited with code {process.returncode}"
        return
    try:
        failure = await asyncio.wait_for(flow.on_success(project_dir), timeout=_POST_CHECK_TIMEOUT)
    except Exception:  # noqa: BLE001 (a raising or hung post-check must still end the session)
        log.warning("setup.reconnect_post_check_failed", flow=flow.name, exc_info=True)
        failure = f"{flow.label} finished but the post-check could not run"
    if session.status == "cancelled":
        return
    session.status = "failed" if failure else "completed"
    session.detail = failure


async def start_reconnect(project_dir: Path, *, is_loopback_bind: bool = True, flow: str = "claude") -> dict:
    """Start a CLI-owned login subprocess (claude, gh or google) for local reconnect.

    Single-flight per project and flow: a second call while one is already running is
    rejected rather than spawning a duplicate subprocess. No login token is
    ever read by SOVA; only the subprocess's exit code is observed (plus the gh
    one-time code, which GitHub intends to be shown to the user), and the
    real post-login state is re-derived afterward by the flow's own probe.

    Rejected up front, before ever spawning a subprocess, when the flow's check
    reports this session cannot complete it (a non-loopback dashboard bind, a
    headless server, a missing CLI, or flow-specific gating such as a Vertex or
    Bedrock-routed Claude CLI or a missing google_credentials.json): see
    ``reconnect_availability()`` for why a browser-based login cannot succeed
    in those cases (issue #1148).
    """
    spec = _FLOWS[flow]
    availability = await spec.check(project_dir, is_loopback_bind)
    if not availability["can_reconnect"]:
        return {"status": "error", "reason": availability["reason"], "detail": availability["detail"]}

    # The probe touches no session state, so it runs before the lock: a stalled probe must never hold the lock
    # and queue every later start behind it. A probe that raises or hangs falls through to spawning the login.
    already_done = False
    if spec.already_done is not None:
        try:
            already_done = await asyncio.wait_for(spec.already_done(project_dir), timeout=_POST_CHECK_TIMEOUT)
        except Exception:  # noqa: BLE001 (a raising or hung pre-check must not fail the start)
            log.warning("setup.reconnect_precheck_failed", flow=flow, exc_info=True)

    cache_key = _session_key(flow, project_dir)
    async with _flow_start_locks[flow]:
        existing = _reconnect_sessions.get(cache_key)
        if existing is not None and existing.status == "running":
            return {"status": "error", "reason": "already_in_progress", "detail": "A reconnect is already in progress"}

        if already_done:
            _reconnect_sessions[cache_key] = _ReconnectSession(process=None, status="completed")
            log.info("setup.reconnect_already_done", flow=flow)
            return {"status": "ok"}

        scan_output = spec.code_pattern is not None
        process = await asyncio.create_subprocess_exec(
            *spec.argv(project_dir),
            env=scrub_agent_env(passthrough=configured_passthrough(), extra_scrub=spec.extra_scrub),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE if scan_output else asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.STDOUT if scan_output else asyncio.subprocess.DEVNULL,
        )
        session = _ReconnectSession(process=process)
        _reconnect_sessions[cache_key] = session
        if spec.code_pattern is not None:
            session.reader = asyncio.create_task(_read_flow_code(session, spec.code_pattern))
        session.watcher = asyncio.create_task(_watch_reconnect(session, project_dir, spec))
    log.info("setup.reconnect_started", flow=flow)
    return {"status": "ok"}


def get_reconnect_status(project_dir: Path, flow: str = "claude") -> dict:
    """Report the current/last reconnect session's status for this project and flow."""
    session = _reconnect_sessions.get(_session_key(flow, project_dir))
    if session is None:
        return {"status": "idle"}
    result = {
        "status": session.status,
        "detail": session.detail,
        "elapsed_seconds": round(time.monotonic() - session.started_at, 1),
    }
    if _FLOWS[flow].code_pattern is not None:
        result["code"] = session.code
    return result


async def get_reconnect_flow_availability(project_dir: Path, *, is_loopback_bind: bool) -> dict[str, dict]:
    """Report, per flow, whether it can start from this session, so a control is only offered when it can."""
    checks = await asyncio.gather(
        *(spec.check(project_dir, is_loopback_bind) for spec in _FLOWS.values()), return_exceptions=True
    )
    result: dict[str, dict] = {}
    for name, check in zip(_FLOWS, checks):
        if isinstance(check, BaseException):
            # One flow's failure must not hide the others' controls; the detail never echoes the exception.
            log.warning("setup.reconnect_availability_failed", flow=name, exc_info=check)
            check = _unavailable("check_failed", "Could not check whether this sign-in can run")
        result[name] = check
    return result


async def cancel_reconnect(project_dir: Path, flow: str = "claude") -> dict:
    """Terminate an in-flight reconnect subprocess so it never outlives the page."""
    session = _reconnect_sessions.get(_session_key(flow, project_dir))
    if session is None or session.status != "running":
        return {"status": "error", "detail": "No reconnect in progress"}

    process = session.process
    if process is None:  # born completed, so never "running"; kept for the type checker
        return {"status": "error", "detail": "No reconnect in progress"}
    session.status = "cancelled"
    session.code = ""
    with contextlib.suppress(ProcessLookupError):
        process.terminate()
    try:
        await _wait_for_exit(process, _CANCEL_GRACE_PERIOD)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    return {"status": "ok"}
