"""LLM Provider abstraction layer.

Defines the abstract interface that all LLM backends must implement.
The default provider (ClaudeCodeProvider) wraps the Claude Code CLI.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from sova.llm.errors import ComponentMisconfiguredError, CredentialRejectedError
from sova.llm.models import (
    CURATED_MODELS,
    BatchRequest,
    BatchResult,
    LLMResult,
    ModelInfo,
    StreamEvent,
)
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import LLMConfig

log = get_logger(component="llm.provider")


def _resolve_primary_root(cwd: Path) -> Path | None:
    """Resolve the primary worktree root synchronously (for fallback restoration)."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=5,
        )
        if result.returncode != 0:
            return None
        common = Path(result.stdout.strip())
        if not common.is_absolute():
            common = (cwd / common).resolve()
        root = common.parent if common.name == ".git" else common.parent.parent
        if root == cwd:
            return None
        return root
    except Exception:  # noqa: BLE001 (subprocess+path ops, silent fallback)
        log.debug("llm.resolve_primary_root_failed", exc_info=True)
        return None


def _assert_command_exists(command: str, cwd: Path) -> Path:
    """Fail fast if a slash command file is missing from the target project; return its path.

    Inside a worktree it first restores the ``.claude/`` artifacts from the primary checkout, since rebase stash
    operations can destroy them.
    """
    name = command.lstrip("/")
    if not name or "/" in name or "\\" in name or ".." in name:
        raise RuntimeError(f"Invalid slash command: {command!r}")
    cmd_path = cwd / ".claude" / "commands" / f"{name}.md"
    if not cmd_path.is_file():
        project_root = _resolve_primary_root(cwd)
        if project_root:
            try:
                from sova.git.worktree import ensure_claude_artifacts

                ensure_claude_artifacts(project_root, cwd)
                if cmd_path.is_file():
                    log.info("llm.command_restored", command=command, cwd=str(cwd))
                    return cmd_path
            except (RuntimeError, OSError):
                log.debug("llm.command_restore_failed", command=command, cwd=str(cwd), exc_info=True)
        raise RuntimeError(
            f"Command {command} not found at {cmd_path}. Run 'sova commands update --project {cwd}' to install it."
        )
    return cmd_path


@dataclass(frozen=True)
class ProviderCapabilities:
    """Feature flags a caller can introspect instead of assuming Claude-CLI behavior.

    Every field defaults to ``False``, so a provider is never assumed more capable than it has proven to be.
    """

    supports_cli_fallback: bool = False
    supports_budget_cap: bool = False
    reports_cost: bool = False
    dynamic_models: bool = False
    # invoke_command() runs the command's own body with repository and shell tools. Without it only the command's name
    # is sent, so a step whose command must read code or call gh has to reach an AgentRuntime instead.
    runs_commands_with_tools: bool = False


class LLMProvider(ABC):
    """Abstract interface for LLM providers.

    All LLM interactions in SOVA flow through this interface, enabling
    provider-agnostic code in workflow steps and roles.
    """

    @abstractmethod
    async def invoke(
        self,
        prompt: str,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        cwd: Path | str | None = None,
        max_budget_usd: Decimal | None = None,
        timeout: float | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        tools: bool = False,
    ) -> LLMResult:
        """Run a prompt and return the parsed result, tool-free unless *tools* is True.

        A tool-free turn is right for a prompt that carries its whole input, and the only safe one for a prompt that
        quotes tracker or repository text. Pass ``tools=True`` only for a turn that must read or edit the checkout or
        run the project's slash commands.

        ``ClaudeCodeProvider`` isolates a tool-free turn: no tools, hooks or MCP servers, ``ISOLATED_SYSTEM_PROMPT``
        unless *system_prompt* is given, and one fixed empty directory instead of *cwd*, so the checkout's path and git
        state stay out of the prompt. A provider that never loads workspace context has nothing to isolate.
        """
        ...

    @abstractmethod
    async def invoke_streaming(
        self,
        prompt: str,
        *,
        model: str | None = None,
        cwd: Path | str | None = None,
        max_budget_usd: Decimal | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Run a prompt with streaming output, yielding events."""
        ...
        yield  # pragma: no cover (required for async generator typing)

    async def invoke_command(
        self,
        command: str,
        args: str = "",
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        cwd: Path | str | None = None,
        max_budget_usd: Decimal | None = None,
        timeout: float | None = None,
    ) -> LLMResult:
        """Run a slash command (e.g., /develop, /review).

        Default implementation constructs a prompt and delegates to invoke().
        Providers that support native command dispatch can override this.
        """
        if command.startswith("/") and cwd:
            await asyncio.to_thread(_assert_command_exists, command, Path(cwd))
        prompt = f"{command} {args}".strip() if args else command
        log.info("llm.invoke_command", command=command, args_len=len(args), model=model)
        # A slash command runs in the checkout with the project's commands loaded, and most of them edit files.
        return await self.invoke(
            prompt,
            model=model,
            fallback_model=fallback_model,
            cwd=cwd,
            max_budget_usd=max_budget_usd,
            timeout=timeout,
            tools=True,
        )

    async def invoke_batch(
        self,
        requests: list[BatchRequest],
        *,
        poll_interval: int = 60,
        timeout: float = 86400,
    ) -> list[BatchResult]:
        """Submit a batch of prompts and return results in input order.

        Default implementation calls invoke() sequentially.
        Batch-capable providers override this.
        """
        results: list[BatchResult] = []
        deadline = time.monotonic() + timeout
        for req in requests:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                results.append(BatchResult(request=req, error=f"Batch timeout of {timeout:g}s exhausted"))
                continue
            try:
                r = await self.invoke(
                    req.prompt,
                    model=req.model or None,
                    timeout=remaining,
                    system_prompt=req.system or None,
                    max_tokens=req.max_tokens,
                )
                results.append(BatchResult(request=req, result=r))
            except Exception as exc:  # noqa: BLE001 (arbitrary provider error)
                log.warning("llm.batch_item_failed", custom_id=req.custom_id, error=str(exc), exc_info=True)
                rejected = isinstance(exc, CredentialRejectedError)
                results.append(BatchResult(request=req, error=str(exc), credential_rejected=rejected))
        return results

    # Async with no await inside: callers await it without knowing the provider, and the overriding implementations do
    # real async I/O.
    async def list_available_models(self, *, allow_probe: bool = True) -> list[ModelInfo]:  # NOSONAR(S7503)
        """Return the models this provider knows how to reach: here, the curated static list.

        Concrete, so a subclass without enumeration keeps working. ``allow_probe=False`` asks for the curated answer
        with no extra work (a dashboard poll, a doctor smoke pass).
        """
        return list(CURATED_MODELS)

    def normalize_model_name(self, model: str) -> str:
        """Map generic model tiers (fast/smart/cheap) to provider-specific IDs.

        Default implementation returns the model unchanged. Providers can
        override to map generic tiers to provider-specific identifiers.
        """
        return model

    @abstractmethod
    async def check_available(self) -> tuple[bool, str]:
        """Check if this provider is available and configured.

        Returns:
            Tuple of (available, detail_message).
        """
        ...

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Declare what this provider can reliably guarantee: nothing, until a provider overrides it."""
        return ProviderCapabilities()


async def get_model_capabilities() -> dict[str, list[str] | str]:
    """Model IDs of layer 1 (the coding-agent runtime) and layer 2 (the LLM provider), or "unavailable" per layer.

    "unavailable" means not installed, configured or authenticated; a list, even an empty one, means reachable. Each
    layer is probed under its own ``try`` and timeout, so one that raises or hangs never answers for the other, and both
    run concurrently, so the worst case is one timeout.
    """
    layer1, layer2 = await asyncio.gather(
        _layer_or_unavailable("layer1", _enumerate_runtime_models),
        _layer_or_unavailable("layer2", _enumerate_provider_models),
    )
    return {"layer1": layer1, "layer2": layer2}


# A copy of _ENUMERATION_TIMEOUT_SECONDS in sova/settings/model_catalog.py, for the same probes: sova.llm sits below
# sova.settings in the layers contract and cannot import it.
CAPABILITY_PROBE_TIMEOUT = 45.0


async def _layer_or_unavailable(
    layer: str,
    enumerate_models: Callable[[], Awaitable[list[str] | None]],
) -> list[str] | str:
    """Run one layer's enumeration, degrading any failure to ``"unavailable"``."""
    try:
        models = await asyncio.wait_for(enumerate_models(), timeout=CAPABILITY_PROBE_TIMEOUT)
    # TimeoutError is itself an Exception subclass, so one clause covers the
    # wait_for timeout and any provider/runtime error alike (and avoids the
    # parent/child catch tuple SonarCloud S5713 flags).
    except Exception as exc:  # noqa: BLE001 (a capability view must report, never raise)
        log.warning("llm.capability_probe_failed", layer=layer, error=str(exc), exc_info=True)
        return "unavailable"
    return models if models is not None else "unavailable"


async def _enumerate_runtime_models() -> list[str] | None:
    """Layer-1: the coding-agent runtime's own catalog, or ``None`` if unreachable."""
    from sova.ipc.runtime import get_runtime

    return await get_runtime().list_available_models()


async def _enumerate_provider_models() -> list[str] | None:
    """Layer-2: the configured LLM provider's catalog, or ``None`` if unreachable."""
    from sova.llm.client import get_provider

    provider = get_provider()
    available, _ = await provider.check_available()
    if not available:
        return None
    return [m.id for m in await provider.list_available_models(allow_probe=True)]


# Providers whose key create_provider() resolves through _resolve_scoped_api_key(), so rebuilding one can pick up a
# key rotated in the keyring.
KEYRING_KEY_PROVIDERS = frozenset({"openai", "anthropic"})


def _resolve_scoped_api_key(cfg: LLMConfig, project_dir: Path | None) -> str:
    """Resolve ``llm.api_key`` for this project and the active provider (issue #1148), in ``resolve_secret()``'s order.

    The scope is the checkout that owns the config: a ``sova run`` started inside a linked worktree (every
    PR run is) resolves its project from the working directory, and the worktree's own path names no
    keyring entry, so the call went out with no key at all.
    """
    from sova.config.context import resolve_project_dir
    from sova.config.root import owning_config_dir
    from sova.llm.keyring_store import LLM_API_KEY, resolve_secret, scoped_secret_name, shared_name_for

    resolved_dir = owning_config_dir(resolve_project_dir(project_dir))
    scoped_name = scoped_secret_name(LLM_API_KEY, resolved_dir, cfg.provider)
    return resolve_secret(
        scoped_name,
        cfg.api_key,
        legacy_name=LLM_API_KEY,
        shared_name=shared_name_for(LLM_API_KEY, cfg.api_key, cfg.provider),
    )


def create_provider(cfg: LLMConfig, project_dir: Path | None = None) -> LLMProvider:
    """Create an LLM provider instance from the whole ``llm`` config section.

    The whole :class:`~sova.config.models.LLMConfig`, not picked arguments, so a new field cannot silently no-op at a
    call site that never forwards it (docs/model-selection-risk-assessment.md, R12).

    ``api_key`` is resolved for this project and provider by ``_resolve_scoped_api_key`` (OS keyring first, then the
    database), then from ``ANTHROPIC_API_KEY`` for the Anthropic API. For ``openai`` it is passed to ``LiteLLMProvider``
    as an argument, never put into ``os.environ``, where every subprocess SOVA spawns would inherit it. ``model`` and
    ``fallback_model`` go through ``cfg.model_aliases`` first.

    *project_dir* scopes the keyring lookup and defaults to the request's project or the current working directory.
    Raises ``ValueError`` for an unknown provider type and ``ImportError`` when its SDK is not installed.
    """
    if cfg.provider == "claude-code":
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        return ClaudeCodeProvider()

    if cfg.provider in ("litellm", "hybrid", "openai", "ollama", "vertex"):
        from sova.llm.client import resolve_alias
        from sova.llm.litellm_provider import LiteLLMProvider

        # The vendor-specific types are LiteLLM under a more discoverable name.
        # LLMConfig._default_model_for_litellm guarantees cfg.model is set for
        # them, so the Claude default below only ever applies to litellm/hybrid.
        model = resolve_alias(cfg.model, cfg) if cfg.model else cfg.model
        fallback_model = resolve_alias(cfg.fallback_model, cfg) if cfg.fallback_model else cfg.fallback_model
        openai_key = _resolve_scoped_api_key(cfg, project_dir) if cfg.provider == "openai" else ""
        return LiteLLMProvider(
            model=model or "claude-sonnet-4-6",
            fallback_model=fallback_model or None,
            api_base=cfg.api_base or None,
            vendor=cfg.provider,
            api_key=openai_key or None,
        )

    if cfg.provider == "anthropic":
        from sova.llm.client import resolve_alias
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        model = resolve_alias(cfg.model, cfg) if cfg.model else cfg.model
        api_key = _resolve_scoped_api_key(cfg, project_dir)
        return AnthropicAPIProvider(model=model or "", api_key=api_key)

    available = ["claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex"]
    raise ComponentMisconfiguredError(f"Unknown LLM provider: {cfg.provider!r}. Available: {', '.join(available)}")


def _measure_ms(start: float) -> int:
    """Convert a time.monotonic() start to elapsed milliseconds."""
    return int((time.monotonic() - start) * 1000)
