"""No code outside sova/llm/ may call an LLM provider directly, bypassing LLMProvider/create_provider().

1. AST import scans of the whole ``sova/`` tree, so a new direct HTTP or SDK client anywhere fails CI.
2. A scan for the construction of a concrete provider class (``LiteLLMProvider``, ``AnthropicAPIProvider``,
   ``ClaudeCodeProvider``) outside ``sova/llm/``, which bypasses ``create_provider()`` as thoroughly.
3. Behavioral tests for the capability gate (``sova.llm.backends.is_anthropic_capable``) by which the rebase consensus
   and the LLM suggestion service decide whether to run at all.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

from sova.config.models import LLMConfig
from sova.llm.backends import is_anthropic_capable, is_anthropic_model_id

REPO_ROOT = Path(__file__).parent.parent
SOVA_ROOT = REPO_ROOT / "sova"

# Modules outside sova/llm/ that need a direct HTTP/SDK client for something other than an LLM call: the Jira REST API,
# push notifications, registry lookups, the setup wizard's connection checks, the MCP operator tools' loopback client,
# and awareness' Google OAuth flow. Add an entry only after confirming it is no LLM provider call.
_ALLOWED_HTTP_IMPORT_USERS: dict[str, frozenset[Path]] = {
    "httpx": frozenset(
        {
            SOVA_ROOT / "adapters" / "jira.py",
            SOVA_ROOT / "awareness" / "dependency_scan.py",
            SOVA_ROOT / "dashboard" / "routers" / "setup.py",
            SOVA_ROOT / "dashboard" / "services" / "setup_service.py",
            SOVA_ROOT / "ipc" / "notifications.py",
            SOVA_ROOT / "mcp" / "operator.py",
        }
    ),
    "google.auth": frozenset({SOVA_ROOT / "awareness" / "auth" / "google_oauth.py"}),
}

# Each is an LLM provider SDK or an HTTP client that can reach one, so only sova/llm/ and the audited call sites above
# may import it. Two entries have two segments, because their bare root has legitimate uses: "urllib.parse" against
# "urllib.request", and other "google.*" packages against "google.auth". "requests" and "aiohttp" are listed although
# nothing outside sova/llm/ imports them, so a future addition is caught.
_LLM_CAPABLE_IMPORT_ROOTS: frozenset[str] = frozenset(
    {"anthropic", "openai", "litellm", "requests", "aiohttp", "urllib.request", "google.auth"}
)

# Concrete LLMProvider subclasses: direct construction outside sova/llm/
# bypasses create_provider() exactly as a raw HTTP/SDK call would.
_PROVIDER_CLASS_NAMES: frozenset[str] = frozenset({"LiteLLMProvider", "AnthropicAPIProvider", "ClaudeCodeProvider"})

# Call sites that legitimately construct a provider class outside sova/llm/: sova/git/rebase.py builds one
# LiteLLMProvider per configured consensus model (see _load_consensus_config), and
# sova/dashboard/services/setup_service.py builds a candidate provider to validate it before persisting
# (docs/architecture/provider-connections-candidate.md).
_ALLOWED_PROVIDER_CONSTRUCTION_USERS: frozenset[Path] = frozenset(
    {
        SOVA_ROOT / "git" / "rebase.py",
        SOVA_ROOT / "dashboard" / "services" / "setup_service.py",
    }
)

# Endpoint path fragments that only sova/llm/ may construct. The API path, not the bare hostname:
# sova/supervisor/network_health.py legitimately probes "api.anthropic.com" for reachability.
_ANTHROPIC_ENDPOINT_FRAGMENTS = (
    "api.anthropic.com/v1/messages",
    "publishers/anthropic/models",
)


@cache
def _modules_outside_llm() -> dict[Path, ast.Module]:
    """Map every ``sova/`` module outside ``sova/llm/`` to its parsed AST.

    Cached, since parsing several hundred files per test is the whole cost here. A file that fails to parse is skipped,
    so a syntax error elsewhere does not mask this module's own failures.
    """
    modules: dict[Path, ast.Module] = {}
    for path in SOVA_ROOT.rglob("*.py"):
        if "llm" in path.relative_to(SOVA_ROOT).parts:
            continue
        try:
            modules[path] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:  # pragma: no cover (committed source always parses)
            continue
    return modules


@cache
def _sources_outside_llm() -> dict[Path, str]:
    """Map every ``sova/`` module outside ``sova/llm/`` to its source text.

    Used by the two substring-based checks (hardcoded endpoints, direct
    provider-module file assertions) that don't need import-statement
    precision.
    """
    return {
        path: path.read_text(encoding="utf-8")
        for path in SOVA_ROOT.rglob("*.py")
        if "llm" not in path.relative_to(SOVA_ROOT).parts
    }


def _imported_roots(tree: ast.Module) -> set[str]:
    """Return every imported module identifier in *tree*, at both granularities.

    ``import a.b.c`` contributes ``"a"`` and ``"a.b"``, so a check for ``"urllib.request"`` can tell it from
    ``"urllib.parse"``. A relative import contributes nothing: it can never reach an external SDK.
    """
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                roots.add(parts[0])
                if len(parts) > 1:
                    roots.add(f"{parts[0]}.{parts[1]}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            roots.add(parts[0])
            if len(parts) > 1:
                roots.add(f"{parts[0]}.{parts[1]}")
    return roots


def _constructed_class_names(tree: ast.Module) -> set[str]:
    """Return every bare name directly called as ``Name(...)`` in *tree*.

    Catches ``LiteLLMProvider(...)`` and ``from x import LiteLLMProvider as Y;
    Y(...)`` would be missed, but no call site in this repo aliases a provider
    import, and the allowlist below is reviewed by file, not by alias.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return names


class TestNoDirectProviderCallsOutsideLlm:
    def test_llm_capable_sdks_only_imported_inside_llm(self) -> None:
        offenders = [
            f"{path.relative_to(REPO_ROOT)} (imports {sorted(hit)})"
            for path, tree in _modules_outside_llm().items()
            for hit in [_imported_roots(tree) & _LLM_CAPABLE_IMPORT_ROOTS]
            if hit
            if not any(path in allowed for root, allowed in _ALLOWED_HTTP_IMPORT_USERS.items() if root in hit)
        ]
        assert offenders == [], (
            f"An LLM-capable SDK/HTTP client must only be imported inside sova/llm/: {offenders}. "
            "Route the call through sova.llm.client.invoke()/create_provider() instead, or if it is "
            "genuinely unrelated to any LLM provider, add it to _ALLOWED_HTTP_IMPORT_USERS deliberately (#924)."
        )

    def test_anthropic_endpoints_only_hardcoded_inside_llm(self) -> None:
        offenders = [
            f"{path.relative_to(REPO_ROOT)} ({fragment!r})"
            for path, text in _sources_outside_llm().items()
            for fragment in _ANTHROPIC_ENDPOINT_FRAGMENTS
            if fragment in text
        ]
        assert offenders == [], (
            f"An Anthropic/Vertex-for-Claude endpoint was hardcoded outside sova/llm/: {offenders}. "
            "Use create_provider()/LLMProvider.invoke() instead of a raw request (#924)."
        )

    def test_httpx_users_outside_llm_are_all_known_and_audited(self) -> None:
        allowed = _ALLOWED_HTTP_IMPORT_USERS["httpx"]
        actual = {path for path, tree in _modules_outside_llm().items() if "httpx" in _imported_roots(tree)}
        unexpected = actual - allowed
        assert unexpected == set(), (
            f"New httpx usage outside sova/llm/: {sorted(str(p) for p in unexpected)}. "
            "If this is a genuine LLM call, route it through create_provider() instead. "
            "If it is legitimate non-LLM HTTP (e.g. a REST integration), add it to "
            "_ALLOWED_HTTP_IMPORT_USERS deliberately (#924)."
        )
        missing = allowed - actual
        assert missing == set(), f"Allow-listed httpx users no longer import httpx, remove stale entries: {missing}"

    def test_provider_classes_only_constructed_inside_llm_or_audited_sites(self) -> None:
        offenders = [
            f"{path.relative_to(REPO_ROOT)} (constructs {sorted(hit)})"
            for path, tree in _modules_outside_llm().items()
            if path not in _ALLOWED_PROVIDER_CONSTRUCTION_USERS
            for hit in [_constructed_class_names(tree) & _PROVIDER_CLASS_NAMES]
            if hit
        ]
        assert offenders == [], (
            f"A concrete LLMProvider subclass was constructed directly outside sova/llm/: {offenders}. "
            "Route through sova.llm.provider.create_provider() instead, or add the call site to "
            "_ALLOWED_PROVIDER_CONSTRUCTION_USERS deliberately after confirming why it must construct "
            "a provider itself (#924)."
        )
        missing = {
            path
            for path in _ALLOWED_PROVIDER_CONSTRUCTION_USERS
            if path in _modules_outside_llm()
            and not (_constructed_class_names(_modules_outside_llm()[path]) & _PROVIDER_CLASS_NAMES)
        }
        assert missing == set(), (
            f"Allow-listed provider-construction users no longer do so, remove stale entries: {missing}"
        )

    def test_rebase_uses_llm_provider_invoke_not_raw_http(self) -> None:
        path = SOVA_ROOT / "git" / "rebase.py"
        text = path.read_text(encoding="utf-8")
        assert "httpx" not in text
        assert "import anthropic" not in text


class TestIsAnthropicModelId:
    @pytest.mark.parametrize("tier", ["opus", "sonnet", "haiku", "fast", "smart", "cheap"])
    def test_bare_tier_names_are_anthropic(self, tier: str) -> None:
        assert is_anthropic_model_id(tier) is True

    @pytest.mark.parametrize("region_prefix", ["eu.", "apac."])
    def test_non_us_bedrock_region_prefixed_ids_are_anthropic(self, region_prefix: str) -> None:
        """AWS also publishes "eu."/"apac." cross-region inference profiles, not just "us.";
        missing these let a Bedrock-pinned consensus model survive the rebase.py containment
        gate under a non-Anthropic-capable llm.provider (#924)."""
        assert is_anthropic_model_id(f"{region_prefix}anthropic.claude-sonnet-4-5-20250929-v1:0") is True

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            pytest.param("claude-sonnet-4-6", True, id="claude-prefixed-id"),
            # A multi-hop litellm route (e.g. a proxy vendor fronting Anthropic) can carry the Anthropic marker one
            # segment deeper than the first path component; checking only model.split("/", 1)[1] as a whole would
            # miss this and silently reach Anthropic through an "openrouter"-style route (#924).
            pytest.param(
                "openrouter/anthropic/claude-3-opus", True, id="multi-segment-litellm-route-with-anthropic-marker"
            ),
            # The "ollama/" prefix is rejected, not stripped: a local model is not Anthropic whatever it was named.
            pytest.param("ollama/claude-sonnet-4-6", False, id="locally-served-model-named-claude"),
            pytest.param("", False, id="empty-string"),
        ],
    )
    def test_model_id_classification(self, model: str, expected: bool) -> None:
        assert is_anthropic_model_id(model) is expected


class TestIsAnthropicCapable:
    @pytest.mark.parametrize(
        ("provider", "model", "expected"),
        [
            pytest.param("claude-code", None, True, id="claude-code-always-capable"),
            pytest.param("anthropic", "claude-sonnet-4-6", True, id="anthropic-always-capable"),
            pytest.param("vertex", "vertex_ai/claude-sonnet-4-5", True, id="vertex-with-claude-model-is-capable"),
            # llm.provider="vertex" is generic LiteLLM Vertex routing, not Claude-only: _VENDOR_MODEL_EXAMPLES
            # documents "vertex_ai/gemini-2.5-pro" as its example model.
            pytest.param(
                "vertex", "vertex_ai/gemini-2.5-pro", False, id="vertex-with-non-anthropic-model-is-not-capable"
            ),
            pytest.param("litellm", "claude-sonnet-4-6", True, id="litellm-with-anthropic-model-is-capable"),
            pytest.param("hybrid", "claude-opus-4-1", True, id="hybrid-with-anthropic-model-is-capable"),
            pytest.param("litellm", "gpt-5", False, id="litellm-with-non-anthropic-model-is-not-capable"),
            # A stale llm.model left over from a provider switch must not leak through: openai always forwards to
            # OpenAI regardless of what cfg.model says (#924).
            pytest.param(
                "openai", "claude-sonnet-4-6", False, id="openai-is-never-capable-even-with-anthropic-model-string"
            ),
            pytest.param("ollama", "ollama/claude-sonnet-4-6", False, id="ollama-is-never-capable"),
        ],
    )
    def test_is_anthropic_capable(self, provider: str, model: str | None, expected: bool) -> None:
        cfg = LLMConfig(provider=provider) if model is None else LLMConfig(provider=provider, model=model)
        assert is_anthropic_capable(cfg) is expected
