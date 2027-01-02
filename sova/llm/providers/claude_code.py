"""Claude Code CLI provider: the default SOVA LLM backend."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

# Aliased to the provider's historical name: imported as `_build_args` by
# tests/test_llm.py and tests/test_model_fallback_cli.py.
from sova.llm.cli_args import build_claude_cli_args as _build_args
from sova.llm.cli_args import tool_turn_start, write_system_prompt_file
from sova.llm.cli_output_parsing import extract_claude_cli_failure_detail
from sova.llm.client import _try_load_config_async, cached_enumeration, get_availability_cache
from sova.llm.egress import scan_and_redact
from sova.llm.errors import ConfigurationError, LLMInvocationError, LLMTimeoutError, classify_error
from sova.llm.models import CURATED_MODELS, LLMResult, ModelInfo, StreamEvent, build_claude_cli_result
from sova.llm.provider import LLMProvider, ProviderCapabilities
from sova.utils.env import GIT_LOCATION_VARS, configured_passthrough, scrub_agent_env
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run, write_stdin_and_close

log = get_logger(component="llm.provider.claude_code")

# Auth status is a local keychain read; a slow one means something is wrong.
_AUTH_CHECK_TIMEOUT = 15.0

# A probe is a real (minimal) LLM turn, not a local status read, so it gets a
# longer allowance than _AUTH_CHECK_TIMEOUT, but still short enough that a
# hung model never stalls enumeration for long.
_MODEL_PROBE_TIMEOUT = 20.0

# Generic tier -> Claude model ID mapping
_MODEL_ALIASES: dict[str, str] = {
    "fast": "sonnet",
    "smart": "opus",
    "cheap": "haiku",
}


class ClaudeCodeProvider(LLMProvider):
    """LLM provider that wraps the Claude Code CLI (``claude -p``)."""

    def __init__(self) -> None:
        # `_probed` tells "check_available() never ran" (probe fresh) from "it ran and found no auth data" (do not probe
        # again): `_last_auth_probe` is None in both cases. Set at the top of every check_available() call, so
        # get_auth_details() reuses that outcome instead of spawning a second CLI process.
        self._probed = False
        self._last_auth_probe: dict | None = None

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_cli_fallback=True,
            supports_budget_cap=True,
            reports_cost=True,
            dynamic_models=True,
            runs_commands_with_tools=True,
        )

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
        isolated = not tools
        started = time.monotonic()
        spawn_cwd = cwd
        if isolated:
            try:
                async with asyncio.timeout(timeout):
                    spawn_cwd = await asyncio.to_thread(_isolated_cwd)
            except TimeoutError:
                raise LLMTimeoutError(
                    f"Claude CLI timed out after {timeout}s preparing the isolated directory"
                ) from None
            if timeout is not None:
                # One deadline across the directory preparation and the subprocess.
                timeout = max(timeout - (time.monotonic() - started), 0.001)
        # Not a pipeline step's start: a turn with tools here is a slash command (invoke_command()), which needs them.
        start = tool_turn_start(await _try_load_config_async(cwd)) if tools else None
        system_prompt_path = write_system_prompt_file(system_prompt) if system_prompt else None
        try:
            args = _build_args(
                model=model,
                fallback_model=fallback_model,
                max_budget_usd=max_budget_usd,
                output_format="json",
                system_prompt_file=system_prompt_path,
                isolated=isolated,
                start=start,
            )

            log.info("llm.invoke", model=model, prompt_len=len(prompt), isolated=isolated)

            result = await run(
                *args,
                cwd=spawn_cwd,
                timeout=timeout,
                env=_cli_env(isolated=isolated) | (start.env if start is not None else {}),
                stdin=prompt,
            )
        finally:
            if system_prompt_path is not None:
                system_prompt_path.unlink(missing_ok=True)

        # Try to parse output first - Claude CLI may exit 1 for fallback warnings
        # but still produce valid JSON output.
        partial = _partial_success_payload(result)
        if partial is not None:
            try:
                parsed = _parse_result(partial)
            except (RuntimeError, KeyError):
                parsed = None
            if parsed is not None:
                log.warning(
                    "llm.invoke.exit_code_nonzero_but_output_valid",
                    exit_code=result.returncode,
                )
                log.info(
                    "llm.invoke.completed",
                    model=parsed.model or model,
                    cost_usd=str(parsed.cost_usd),
                    input_tokens=parsed.input_tokens,
                    output_tokens=parsed.output_tokens,
                    duration_ms=parsed.duration_ms,
                )
                return parsed

        # Handle normal success case
        if result.success and result.stdout.strip():
            try:
                parsed = _parse_json_output(result.stdout)
            except RuntimeError as exc:
                log.error("llm.invoke.failed", exit_code=result.returncode, detail=str(exc)[:200])
                raise
            log.info(
                "llm.invoke.completed",
                model=parsed.model or model,
                cost_usd=str(parsed.cost_usd),
                input_tokens=parsed.input_tokens,
                output_tokens=parsed.output_tokens,
                duration_ms=parsed.duration_ms,
            )
            return parsed

        # No valid output - raise error
        if not result.success:
            detail = _extract_failure_detail(result)
            redacted_detail = scan_and_redact(detail).redacted_text[:200]
            log.error("llm.invoke.failed", exit_code=result.returncode, detail=redacted_detail)
            message = f"Claude CLI failed (exit {result.returncode}): {redacted_detail}"
            raise classify_error(redacted_detail)(message)

        # Success but empty output - shouldn't happen. A structural provider
        # fault, never a transient capacity or billing condition, so it is typed
        # directly rather than run through classify_error.
        log.error("llm.invoke.failed", exit_code=result.returncode, detail="succeeded with no output")
        raise LLMInvocationError("Claude CLI succeeded but produced no output")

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
        proc = await _start_streaming_process(prompt, model=model, cwd=cwd, max_budget_usd=max_budget_usd)

        previous_text = ""
        got_result = False
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break

                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue

                try:
                    data = json.loads(line_str)
                except json.JSONDecodeError:
                    continue

                if data.get("type") == "result":
                    parsed = _parse_result(data)
                    yield StreamEvent(type="result", text=parsed.text, result=parsed)
                    got_result = True
                    break

                if data.get("type") == "assistant":
                    content_blocks = data.get("message", {}).get("content", [])
                    full_text = ""
                    for block in content_blocks:
                        if block.get("type") == "text":
                            full_text += block.get("text", "")

                    if full_text and full_text != previous_text:
                        delta = full_text[len(previous_text) :]
                        previous_text = full_text
                        yield StreamEvent(type="content", text=delta)
        finally:
            stderr_bytes = await proc.stderr.read() if proc.stderr else b""
            await proc.wait()
            if not got_result and proc.returncode and proc.returncode != 0:
                stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                redacted_stderr = scan_and_redact(stderr_text).redacted_text[:500]
                message = f"Claude CLI streaming failed (exit {proc.returncode}): {redacted_stderr}"
                raise classify_error(redacted_stderr)(message)

    def normalize_model_name(self, model: str) -> str:
        return _MODEL_ALIASES.get(model, model)

    async def list_available_models(self, *, allow_probe: bool = True) -> list[ModelInfo]:
        """Probe the curated candidate list and return the ones that actually work.

        The CLI has no model listing, so each candidate costs a minimal ``claude -p`` turn: at most one per
        ``(identity, model)`` per process, and none without ``allow_probe`` or a login.
        """
        if not allow_probe:
            return list(CURATED_MODELS)

        # Probed fresh, not through get_auth_details(), which reuses what check_available() cached: after an account
        # switch that would store or serve another account's catalog.
        auth = await _probe_auth()
        if auth is None or auth.get("loggedIn") is not True:
            return list(CURATED_MODELS)

        identity = _claude_code_enumeration_identity(auth)
        return await cached_enumeration(identity, lambda: _probe_curated_models(identity))

    async def check_available(self) -> tuple[bool, str]:
        # Cleared on every path, so a failing call invalidates an earlier successful probe and get_auth_details() never
        # serves stale account data.
        self._probed = True
        self._last_auth_probe = None

        claude_path = shutil.which("claude")
        if not claude_path:
            return False, "claude CLI not found, install: https://docs.anthropic.com/en/docs/claude-code"
        result = await run(
            "claude",
            "--version",
            env=scrub_agent_env(passthrough=configured_passthrough()),
            timeout=_AUTH_CHECK_TIMEOUT,
        )
        if not result.success:
            return False, "claude CLI found but --version failed"
        version = result.stdout.strip().split("\n")[0]
        self._last_auth_probe = await _probe_auth()
        authenticated, auth_detail = _interpret_auth_probe(self._last_auth_probe)
        if not authenticated:
            return False, f"{version} but {auth_detail}"
        return True, f"{version} ({auth_detail})"

    async def get_auth_details(self) -> dict | None:
        """Return the parsed ``claude auth status --json`` payload, or ``None`` unless it says ``loggedIn`` is true.

        Reuses the outcome of an earlier ``check_available()`` on this instance, whatever it was, instead of spawning a
        second CLI process. ``None`` covers a partial or failed probe too: never build an account identity from one.
        """
        data = self._last_auth_probe if self._probed else await _probe_auth()
        if data is None or data.get("loggedIn") is not True:
            return None
        return data


# ---------------------------------------------------------------------------
# Internal helpers (moved from client.py)
# ---------------------------------------------------------------------------


async def _probe_auth() -> dict | None:
    """Run ``claude auth status --json`` once and return the parsed payload, or ``None`` when there is none.

    A logged-out CLI exits 1 while still printing ``{"loggedIn": false, ...}``, so a non-zero exit keeps its payload
    only when that says ``false``: a failed probe can report a logout but never a login.
    """
    try:
        result = await run(
            "claude",
            "auth",
            "status",
            "--json",
            env=scrub_agent_env(passthrough=configured_passthrough()),
            timeout=_AUTH_CHECK_TIMEOUT,
        )
    except OSError:
        # A fresh get_auth_details() call (no preceding check_available()) can
        # reach here with the CLI missing: create_subprocess_exec raises
        # FileNotFoundError before a ShellResult exists to report failure.
        log.debug("llm.auth_probe.failed", exc_info=True)
        return None
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if not result.success and data.get("loggedIn") is not False:
        return None
    return data


def _claude_code_enumeration_identity(auth: dict) -> str:
    """Return the enumeration cache key for an authenticated account.

    Scoped by email (not the whole auth payload) so two deployments logged in
    as different accounts in the same process never share a probed model set.
    """
    email = str(auth.get("email") or "").strip()
    return f"claude-code:{email or 'unknown'}"


async def _probe_model(model_id: str, cwd: Path) -> bool:
    """Run a minimal claude -p turn with *model_id* and report whether it worked.

    Judged by the same _partial_success_payload() guard as invoke(), not a bare exit-code check: a stricter probe would
    drop a model invoke() accepts. A timeout or an OSError counts as unavailable.

    Isolated (``--safe-mode --tools ""``, in *cwd*, its caller's _isolated_cwd()): bypassPermissions mode would
    otherwise let a contributor-controlled worktree execute commands with the user's privileges merely by being probed.
    Not ``--bare``, which forces API-key-only auth and would break subscription/OAuth accounts.
    """
    try:
        result = await run(
            *_build_args(model=model_id, output_format="json", isolated=True),
            cwd=cwd,
            timeout=_MODEL_PROBE_TIMEOUT,
            env=_cli_env(isolated=True),
            stdin="hi",
        )
    except OSError:
        log.debug("llm.model_probe.failed", model=model_id, exc_info=True)
        return False
    return result.success or _partial_success_payload(result) is not None


async def _probe_curated_models(identity: str) -> list[ModelInfo] | None:
    """Probe every curated candidate on *identity* and return the working ones.

    Outcomes are cached per model, so a later enumeration does not pay for another full pass. Returns ``None``, never
    ``[]``, when no candidate worked: that is an account- or CLI-level outage, and caching it would leave every caller
    with an empty model list.

    An unusable isolated directory is a local setup fault that says nothing about any model: it is logged once, and
    ``None`` makes the next enumeration probe again.
    """
    cache = get_availability_cache()
    working: list[ModelInfo] = []
    probe_cwd: Path | None = None
    for candidate in CURATED_MODELS:
        outcome = cache.get_probe_outcome(identity, candidate.id)
        if outcome is None:
            if probe_cwd is None:
                try:
                    probe_cwd = await asyncio.to_thread(_isolated_cwd)
                except ConfigurationError:
                    log.warning("llm.model_probe.not_run", identity=identity, exc_info=True)
                    return None
            outcome = await _probe_model(candidate.id, probe_cwd)
            cache.set_probe_outcome(identity, candidate.id, outcome)
        if outcome:
            working.append(replace(candidate, source="probed"))
    return working or None


def _cli_env(*, isolated: bool) -> dict[str, str]:
    """Return the scrubbed environment for a Claude CLI child.

    An isolated call also drops ``GIT_LOCATION_VARS``: a ``GIT_DIR`` inherited from a git hook that launched SOVA would
    point the CLI back at that repository from inside the empty _isolated_cwd().
    """
    return scrub_agent_env(
        passthrough=configured_passthrough(),
        extra_scrub=GIT_LOCATION_VARS if isolated else (),
    )


def _isolated_cwd() -> Path:
    """Return the one fixed, empty, non-git directory isolated CLI calls run in, creating it if needed.

    In the caller's cwd the CLI tells the model that checkout's path and git state, which is often not the PR branch it
    reviews. Fixed rather than fresh per call, because the CLI's transcripts, filed by cwd, are the only record of what
    an isolated call sent and returned. ``XDG_CACHE_HOME`` moves it (docs/architecture/llm-cli-shared-argv.md).

    A directory that cannot be created, sits inside a Git worktree or cannot be checked raises ``ConfigurationError``: a
    silent fallback to the caller's cwd would reopen the leak while looking like success. Blocking filesystem work:
    async callers run it through ``asyncio.to_thread()``.
    """
    cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(cache_home) if cache_home and Path(cache_home).is_absolute() else Path.home() / ".cache"
    path = base / "sova" / "isolated-cwd"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigurationError(f"Cannot create the isolated Claude CLI working directory {path}: {exc}") from exc
    try:
        resolved = path.resolve()
        git_owner = next((d for d in (resolved, *resolved.parents) if (d / ".git").exists()), None)
    except OSError as exc:
        raise ConfigurationError(
            f"Cannot check whether the isolated Claude CLI working directory {path} is inside a Git worktree: {exc}"
        ) from exc
    if git_owner is not None:
        raise ConfigurationError(
            f"The isolated Claude CLI working directory {path} is inside the Git worktree {git_owner};"
            " set XDG_CACHE_HOME to a directory outside any Git worktree"
        )
    return path


def _partial_success_payload(result: ShellResult) -> dict | None:
    """Return the JSON payload of a nonzero exit that still succeeded, else None.

    The Claude CLI exits nonzero for incidental conditions (a fallback warning) while still writing a complete result.
    Only a JSON *object* qualifies, since callers call ``.get()`` on it. Shared by invoke() and _probe_model(), so the
    probe cannot end up stricter than the call it predicts.
    """
    if result.success or not result.stdout.strip() or result.stderr.strip():
        return None
    try:
        data = json.loads(result.stdout)
    except ValueError:  # JSONDecodeError subclasses ValueError
        return None
    if not isinstance(data, dict) or data.get("is_error") or data.get("terminal_reason"):
        return None
    return data


def _interpret_auth_probe(data: dict | None) -> tuple[bool, str]:
    """Interpret an already-fetched ``claude auth status --json`` payload.

    A logged-out CLI passes ``--version`` and then fails every agent run, so installation alone is not readiness. Fails
    open: a CLI build without the ``auth`` subcommand, or with output this does not understand, reports as available.
    """
    if data is None:
        return True, "auth state unknown"
    logged_in = data.get("loggedIn")
    if logged_in is False:
        return False, "not authenticated (run: claude auth login)"
    if logged_in is not True:
        return True, "auth state unknown"

    email = str(data.get("email") or "").strip()
    subscription = str(data.get("subscriptionType") or "").strip()
    if email and subscription:
        return True, f"{email}, {subscription}"
    return True, email or subscription or "authenticated"


def _extract_failure_detail(result: ShellResult) -> str:
    """Extract the best available error detail from a failed Claude CLI run.

    Delegates to ``sova.llm.cli_output_parsing``, shared with the
    AgentRuntime dispatch path (``sova.core.agent_dispatch``), which spawns
    the same CLI and must apply the same stdout-first precedence.
    """
    return extract_claude_cli_failure_detail(stdout=result.stdout, stderr=result.stderr)


def _parse_json_output(stdout: str) -> LLMResult:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise LLMInvocationError(f"Failed to parse Claude CLI JSON output: {exc}") from exc
    return _parse_result(data)


def _parse_result(data: dict) -> LLMResult:
    # Shared with ClaudeCodeRuntime.parse_output(), so the two cannot drift apart on the CLI's field names.
    return build_claude_cli_result(data, stop_reason=data.get("stop_reason", ""))


async def _start_streaming_process(
    prompt: str,
    *,
    model: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
) -> asyncio.subprocess.Process:
    start = tool_turn_start(await _try_load_config_async(cwd))
    args = _build_args(model=model, max_budget_usd=max_budget_usd, output_format="stream-json", start=start)

    log.info("llm.stream", model=model, prompt_len=len(prompt))

    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env=_cli_env(isolated=False) | start.env,
    )
    await write_stdin_and_close(proc, prompt)
    return proc
