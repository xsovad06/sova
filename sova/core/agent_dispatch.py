"""Dispatch boundary between the text-only LLMProvider path and AgentRuntime.

A step that only needs a text response (triage, research, review) goes
through ``sova.llm.client.invoke_command()``, which calls the configured
``LLMProvider``. A step that needs to actually edit files
(``BaseStep.requires_tools = True``, e.g. ``DevelopStep``) must instead go
through the configured ``AgentRuntime`` (``sova.ipc.runtime.get_runtime()``):
some ``LLMProvider`` implementations (LiteLLM, the Anthropic API) are pure
text-completion backends with no mechanism to edit a working tree at all, so
routing a tool-using step to one of them does not fail, it just silently
produces a chat response with zero file changes, discovered only later by
``validate_output()``'s diff check (wasting the request in the meantime).

``dispatch_command()`` (for a slash command) and ``dispatch_prompt()`` (for a
step-assembled prompt) are the chokepoints every tool-using step must call
instead of ``invoke_command()``/``invoke()`` directly. Neither ever falls back
from AgentRuntime to LLMProvider: when the configured runtime's CLI is not
installed or not runnable, they raise immediately rather than silently
degrading to a text-only call that cannot do the work (Design Decision 3 in
issue #1125, the no-implicit-fallback rule already established for model
selection in docs/model-selection-architecture.md). This check does not probe
authentication: see ``_require_runtime()``.

Both tool paths run the same pre-flight the ``invoke*`` entry points run
(``sova.llm.client.prepare_invocation()``), so bypassing the LLMProvider does
not also bypass the runaway call guard, ``llm.routing`` task-type routing,
alias resolution, or the configured timeout default. They likewise reuse the
``invoke*`` path's own model fallback walk
(``sova.llm.client.walk_model_chain()``) and its budget-cap pre-check, so
``agent.fallback_models`` still applies and an already-exhausted budget still
raises ``BillingError`` instead of spawning an uncapped agent.
"""

from __future__ import annotations

import asyncio
import functools
import os
import re
import time
import weakref
from collections.abc import Awaitable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from sova.commands.catalog import parse_frontmatter
from sova.core.check_cache import PIPELINE_STAGE_ENV_KEY
from sova.core.full_check import agent_wait_dir, agent_waits_excluded, turn_owner
from sova.core.render import render_generated_files
from sova.ipc.claude_stream import KIND_PROGRESS
from sova.ipc.codex import CodexStreamParser
from sova.ipc.codex_recovery import record_codex_session
from sova.ipc.codex_rollout import valid_session_id
from sova.ipc.runtime import AgentRuntime, create_runtime, get_runtime, resolve_runtime_model_pin
from sova.llm import client
from sova.llm.cli_output_parsing import extract_claude_cli_failure_detail
from sova.llm.egress import scan_and_redact
from sova.llm.errors import (
    SANDBOX_START_FAILURE,
    BillingError,
    ConfigurationError,
    LLMInvocationError,
    LLMTimeoutError,
    SandboxUnavailableError,
    classify_error,
)
from sova.llm.models import LLMResult, StreamUsage, accumulate_llm_result, estimate_streamed_usage
from sova.llm.provider import _assert_command_exists
from sova.llm.routing import task_type_model_compatible
from sova.utils.check_turn import CHECK_WAIT_DIR_ENV_KEY
from sova.utils.env import with_pytest_worker_cap
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.core.context import ExecutionContext
    from sova.core.steps.base import BaseStep
    from sova.ipc.control import AgentProcess, FileAgentProcess

log = get_logger(component="core.agent_dispatch")

# The Claude Code CLI's own argument placeholder, as it appears in a rendered
# command body under .claude/commands/. See _assemble_prompt(). Excludes a
# backtick-quoted occurrence, which is a prose reference back to the slot
# (e.g. "where issue-number matches `$ARGUMENTS`"), not the slot itself: a
# command body can refer to its own placeholder more than once, and only the
# bare, unquoted occurrence is the substitution point.
_ARGUMENTS_PLACEHOLDER = "$ARGUMENTS"
_ARGUMENTS_PLACEHOLDER_RE = re.compile(r"(?<!`)" + re.escape(_ARGUMENTS_PLACEHOLDER) + r"(?!`)")

# litellm vendor-prefix dialect. "vertex_ai/" is the one case where the bare
# id under the prefix is still a real Claude model id (Claude Code's own
# Vertex routing is env-based, not prefix-based), so it is stripped rather
# than rejected. Every other recognized prefix here names a model the Claude
# CLI cannot serve under any spelling: llm.provider and agent.runtime are
# independently configurable, so client.prepare_invocation()'s
# provider-scoped resolution can hand this path a litellm-dialect id (e.g.
# llm.provider="vertex" with the default agent.runtime="claude-code", or an
# llm.routing entry naming a local model).
_LITELLM_VERTEX_PREFIX = "vertex_ai/"
_LITELLM_FOREIGN_VENDOR_PREFIXES = ("openai/", "ollama/", "gemini/", "mistral/", "cohere/", "bedrock/", "azure/")

# Task types _ensure_task_type_model_compatible() applies to: only the fix
# loops that have a dev-model escalation path to fall back to (issue #780).
# Every other tool-using task type (develop, address_review, ...) keeps the fail-loud
# _sanitize_model_for_runtime() check in _dispatch_to_runtime(): a model the runtime cannot
# serve raises AgentRuntimeUnavailableError naming the config keys to fix, never a silent
# downgrade to the dev model.
_TASK_TYPE_MODEL_COMPATIBILITY_SCOPE: frozenset[str] = frozenset({"validate", "monitor_ci"})


class AgentRuntimeUnavailableError(RuntimeError):
    """Raised when a tool-using step has no usable AgentRuntime to dispatch to.

    Distinct from a generic RuntimeError so callers that want to tell this
    configuration failure apart from an in-flight agent error (a timeout, a
    bad exit code) can do so without string matching.
    """


def _resolve_command_body(command: str, cwd: Path) -> str:
    """Read the canonical markdown body for *command* out of ``cwd``.

    Strips YAML frontmatter when present, since that is metadata for command
    discovery/rendering, not instructions for the agent. A runtime with no
    slash-command concept of its own (Codex) needs the literal body text, not
    a bare ``"/develop"`` reference it cannot resolve on its own.

    Locating and validating the file is delegated to the same
    ``_assert_command_exists()`` the LLMProvider path uses, so the tool path
    gets its name validation and worktree ``.claude/`` restore attempt rather
    than a second copy of the ``.claude/commands/`` layout.
    """
    cmd_path = _assert_command_exists(command, cwd)
    content = read_text_or_none(cmd_path)
    if content is None:
        raise RuntimeError(f"Command file {cmd_path} exists but could not be read as UTF-8 text")
    parsed = parse_frontmatter(content)
    return parsed[1].strip() if parsed is not None else content.strip()


def _assemble_prompt(body: str, args: str) -> str:
    """Substitute *args* into *body* the way the Claude Code CLI would.

    A rendered command body carries the CLI's own ``$ARGUMENTS`` placeholder at
    the point the task belongs (``.claude/commands/develop.md`` puts it under
    "**Task to develop**:", and later steps refer back to it), and the CLI
    substitutes it when it expands a ``/command`` reference. The AgentRuntime
    path spawns the body as a literal prompt, so it has to do that
    substitution itself: appending the args instead would leave the agent
    reading a bare ``$ARGUMENTS`` where its task should be, and every
    instruction referring back to that placeholder would dangle.

    A body with no placeholder (not every command takes arguments inline)
    keeps the appended form, which is what the CLI's own prompt assembly
    produces for those.

    Only the bare, unquoted placeholder is substituted
    (``_ARGUMENTS_PLACEHOLDER_RE``): a backtick-quoted occurrence is prose
    referring back to the real slot, not a second slot, and substituting it
    too would duplicate the (potentially multi-KB) args payload into the
    instruction text and garble the sentence around it.
    """
    if _ARGUMENTS_PLACEHOLDER_RE.search(body):
        return _ARGUMENTS_PLACEHOLDER_RE.sub(lambda _m: args, body).strip()
    return f"{body}\n\n{args}".strip() if args else body


def _sanitize_model_for_claude_cli(model: str | None) -> str | None:
    """Make *model* servable by a bare ``claude --model`` invocation, or raise.

    ``client.prepare_invocation()`` resolves a model through ``llm.provider``
    (e.g. a Vertex-routed ``agent.fallback_models`` entry, or an
    ``llm.routing`` route naming a litellm-prefixed local model), which is
    independently configurable from ``agent.runtime``. Handing a
    litellm-dialect id straight to the Claude CLI fails inside the spawned
    process with an opaque model error instead of a clear configuration one.
    """
    if model is None or "/" not in model:
        return model
    prefix, _, rest = model.partition("/")
    vendor = f"{prefix}/"
    if vendor == _LITELLM_VERTEX_PREFIX:
        return rest
    if vendor in _LITELLM_FOREIGN_VENDOR_PREFIXES:
        raise AgentRuntimeUnavailableError(
            f"Resolved model {model!r} is routed to {prefix!r} via llm.provider/llm.routing, but "
            'agent.runtime="claude-code" cannot serve it. Configure a Claude-compatible model for '
            "this step (llm.model_aliases / agent.fallback_models / llm.routing), or set "
            "agent.runtime to a runtime that can reach that vendor."
        )
    return model


def _sanitize_model_for_runtime(runtime: AgentRuntime, model: str | None) -> str | None:
    """Scope ``_sanitize_model_for_claude_cli()`` to the runtime it actually applies to.

    Only ``ClaudeCodeRuntime`` spawns a bare ``claude --model`` CLI that
    cannot parse a litellm vendor prefix; a different runtime either ignores
    this argument entirely (see ``AgentRuntime.honours_model_override``) or
    accepts a different model dialect.
    """
    if runtime.name != "claude-code":
        return model
    return _sanitize_model_for_claude_cli(model)


async def _worktree_fingerprint(cwd: Path) -> str | None:
    """Return a cheap fingerprint of *cwd*'s git state, or ``None`` if unavailable.

    Used by ``_dispatch_to_runtime()`` to detect whether a side-effecting
    agent process edited the worktree before failing. Unlike the LLMProvider
    path, where a failed attempt has no effect on the working tree, a failed
    attempt here is a real coding agent that may have already edited,
    staged, or committed files, so retrying the identical prompt on the next
    fallback model would run against a half-modified tree with no snapshot
    or reset.
    """
    from sova.utils.shell import run

    head = await run("git", "rev-parse", "HEAD", cwd=cwd)
    status = await run("git", "status", "--porcelain", cwd=cwd)
    if not head.success or not status.success:
        return None
    return f"{head.stdout.strip()}\n{status.stdout}"


# Seconds an AgentRuntime.check_available() answer is trusted before being
# re-probed. check_available() spawns a subprocess (e.g. `claude --version`,
# up to a several-second timeout); a multi-attempt fix loop (DevelopStep,
# ValidateStep, MonitorCIStep) calls _require_runtime() once per attempt, so
# without this a single step could pay that probe cost many times over for an
# answer that does not change within one step's lifetime.
_RUNTIME_AVAILABILITY_TTL_SECONDS = 30.0

# Keyed by the runtime instance itself, not id(runtime): reload_runtime() swaps
# the module-level singleton to a new instance on a config change, and a plain
# id()-keyed dict risks a stale hit after the old instance is garbage
# collected and CPython reuses its id for an unrelated object (observed in
# practice with short-lived fake runtimes across tests). A WeakKeyDictionary
# ties each entry's lifetime to the actual runtime object, so that collision
# cannot happen, and entries for a discarded runtime are reclaimed for free.
_runtime_availability_cache: weakref.WeakKeyDictionary[AgentRuntime, tuple[float, bool, str]] = (
    weakref.WeakKeyDictionary()
)


async def _require_runtime(step: BaseStep, runtime: AgentRuntime | None = None) -> AgentRuntime:
    """Return the configured runtime, or raise if it cannot actually run.

    The no-implicit-fallback rule: a tool-using step whose runtime is not
    installed or not runnable fails here, rather than degrading to an
    LLMProvider that has no way to edit files.

    This does not probe authentication. ``check_available()`` is implemented
    per runtime: today only ``CodexRuntime`` checks login state (``codex
    login status``); ``ClaudeCodeRuntime`` and ``AiderRuntime`` only run
    ``<cli> --version``, so an installed-but-unauthenticated Claude Code CLI
    passes this gate and fails later, inside the spawned process, which is
    outside this function's reach.
    """
    runtime = runtime if runtime is not None else get_runtime()
    cached = _runtime_availability_cache.get(runtime)
    if cached is not None and cached[0] > time.monotonic():
        _, available, detail = cached
    else:
        available, detail = await runtime.check_available()
        _runtime_availability_cache[runtime] = (
            time.monotonic() + _RUNTIME_AVAILABILITY_TTL_SECONDS,
            available,
            detail,
        )
    if not available:
        raise AgentRuntimeUnavailableError(
            f"Step {step.name!r} requires tool execution but agent runtime {runtime.name!r} is "
            f"not installed or not runnable: {detail}. Configure 'agent.runtime' to a working "
            "coding-agent CLI; a text-only LLM provider cannot execute this step's file edits."
        )
    return runtime


def _guard_prompt_or_raise(prompt: str, cfg: ProjectConfig | None) -> None:
    """Run ``guard_prompt()`` and re-raise a rejection as a classified ``LLMError``.

    ``invoke()``/``invoke_command()`` let ``PromptInjectionError`` (a bare
    ``Exception``, not a ``RuntimeError``) propagate uncaught, which is fine
    there because nothing downstream of them catches ``RuntimeError``
    specifically. Every migrated step's ``except RuntimeError`` handler
    (``AddressReviewStep.execute()`` and peers) does catch specifically that,
    so on the tool path a guard rejection must arrive as an ``LLMError``
    (itself a ``RuntimeError``) or it escapes the step's own error handling
    entirely instead of becoming an ordinary failed ``StepResult``.
    """
    from sova.llm.guard import PromptInjectionError, guard_prompt

    try:
        guard_prompt(prompt, config=cfg)
    except PromptInjectionError as exc:
        raise LLMInvocationError(str(exc)) from exc


def _raise_if_budget_cap_unsupported(runtime: AgentRuntime, max_budget_usd: Decimal | None) -> None:
    """Raise before spawning a runtime that cannot enforce ``max_budget_usd`` itself.

    The runtime-path twin of ``sova.llm.client._raise_if_budget_cap_unsupported``,
    and it has to be its own check rather than a reuse: capability is the
    *runtime's* (``AgentRuntime.enforces_budget_cap``), and the configured
    LLMProvider's answer is unrelated here, so a cap-supporting provider must
    not vouch for a runtime that logs "budget not enforced" and spawns anyway
    (``CodexRuntime``, ``AiderRuntime``).

    Every step passes ``max_budget - ctx.cost_usd``, so a non-positive value
    means the run is already over budget and there is nothing left to spend.

    This only covers the already-exhausted case. ``CodexRuntime.spawn()``
    layers its own, stricter check for a non-exhausted budget on top: it
    refuses *any* ``max_budget_usd`` at all (not just <= 0) unless
    ``codex.allow_unenforced_budget`` is set. That check lives inside
    ``CodexRuntime`` rather than here because today it is Codex-specific
    (``AiderRuntime``, the other non-enforcing runtime, still proceeds on a
    positive budget with only a logged warning, matching this function's own
    behavior); keep the two in sync if a second runtime needs the same
    opt-in gate, rather than letting a third one-off check appear.
    """
    if max_budget_usd is None or max_budget_usd > 0:
        return
    if runtime.enforces_budget_cap:
        return
    raise BillingError(
        f"Remaining budget ${max_budget_usd} is exhausted and agent runtime "
        f"{runtime.name!r} cannot enforce a budget cap natively{_codex_billing_hint(runtime)}"
    )


def _codex_billing_hint(runtime: AgentRuntime) -> str:
    """For Codex, the fix when the spend is an estimate of a subscription session priced as metered (#1394)."""
    if runtime.name != "codex":
        return ""
    from sova.ipc.codex_runtime import exhausted_budget_hint

    return f"; {exhausted_budget_hint()}"


def _stamp_runtime_report(result: LLMResult, runtime: AgentRuntime, ctx: ExecutionContext | None) -> None:
    """Record what a runtime that ignores the model override says it ran."""
    # Never written to ctx.resolved_model: it is the Claude model id later text-only steps ask for, so a runtime's
    # name there would leak into their calls. The step-scoped runtime_model is preferred only for this step's
    # CostRecord (issue #1128), and is always set so Codex spend is never labelled as Claude spend.
    # runtime_name routes the result's usage to that record through ctx.add_usage().
    result.runtime_name = runtime.name
    if ctx is not None:
        if result.model:
            ctx.runtime_model = result.model
            ctx.runtime_model_reason = f"runtime:{runtime.name} reported model"
        else:
            ctx.runtime_model = runtime.name
            ctx.runtime_model_reason = f"runtime:{runtime.name} reported no model"


@dataclass(frozen=True)
class _AgentStart:
    """How a step's agent starts besides its model, budget and environment, and whether SOVA renders after it."""

    config: ProjectConfig | None = None  # what a Claude agent loads at start, for a dispatch with no run context
    read_only: bool = False
    sandboxable: bool = True  # False for a step that declares agent_outside_sandbox
    pipeline_step: bool = True  # False for a step that declares agent_keeps_full_toolset
    renders: bool = True  # False for a caller whose worktree must not be rendered (render_cmd)


_DEFAULT_START = _AgentStart()


def _step_start(
    step: BaseStep,
    ctx: ExecutionContext | None,
    config: ProjectConfig | None,
    *,
    read_only: bool = False,
    renders: bool = True,
) -> _AgentStart:
    """The spawn settings of *step*'s agent, refused when its config was read without the stored ``agent.sandbox``."""
    sandboxable = not step.agent_outside_sandbox
    if ctx is None and sandboxable:
        if config is None:
            log.warning("agent_dispatch.sandbox_setting_unknown", step=step.name)
        elif config.lacks_stored_settings:
            raise ConfigurationError(
                f"sova_configuration_error: the stored settings could not be read, so agent.sandbox is unknown for "
                f"step {step.name}"
            )
    return _AgentStart(
        config=config,
        read_only=read_only,
        sandboxable=sandboxable,
        pipeline_step=not step.agent_keeps_full_toolset,
        renders=renders,
    )


def _render_command(runtime: AgentRuntime, start: _AgentStart, ctx: ExecutionContext | None) -> str:
    """The command SOVA runs after this call to regenerate files its sandboxed agent cannot write, or "" for none.

    Decides both the prompt line and the render, so the agent is never told about a render that does not follow. The
    text comes from the run's own config, never from the worktree, where the agent could have changed it.
    """
    if start.read_only or not start.renders or ctx is None or ctx.worktree_dir is None:
        return ""
    if not runtime.starts_sandboxed(ctx.config, sandboxable=start.sandboxable):
        return ""
    return ctx.config.render_cmd.strip()


def _render_note(command: str) -> str:
    return (
        f"\n\nGenerated files: after you finish, SOVA itself runs `{command}` in this worktree to regenerate the "
        "checked-in generated files (such as rendered command and skill files). Edit only their canonical sources, do "
        "not edit or regenerate the generated files, and do not treat a test that fails only because they are out of "
        "date with their sources as yours to fix."
    )


async def _with_render_after(
    call: Awaitable[LLMResult],
    command: str,
    ctx: ExecutionContext | None,
    runtime: AgentRuntime,
    *,
    model: str | None,
    pin: tuple[str, str] | None,
    route_honoured: bool,
    task_type: str | None,
) -> LLMResult:
    """Await *call*, then run the render *command*, if any.

    Also after an error, but not after a cancellation or when the sandboxed agent could not start.
    """
    if ctx is None or not command:
        return await call
    try:
        result = await call
    except SandboxUnavailableError:
        raise
    except Exception:
        # What a failed agent edited stays in the worktree, and a later step may commit it.
        await render_generated_files(ctx, command)
        raise
    try:
        await render_generated_files(ctx, command)
    except asyncio.CancelledError:
        # The step never sees this result, so nothing else would bill the turn the agent completed.
        _bill_failed_result(
            ctx, runtime, result, model=model, pin=pin, route_honoured=route_honoured, task_type=task_type
        )
        raise
    return result


async def _dispatch_to_runtime(
    runtime: AgentRuntime,
    prompt: str,
    *,
    cfg: ProjectConfig | None,
    cwd: Path,
    model: str | None,
    fallback_model: str | None,
    max_budget_usd: Decimal | None,
    timeout: float,
    ctx: ExecutionContext | None = None,
    pin: tuple[str, str] | None = None,
    route_honoured: bool = False,
    task_type: str | None = None,
    start: _AgentStart = _DEFAULT_START,
) -> LLMResult:
    """Spawn *prompt* on *runtime*, walking the configured model fallback chain.

    The shared tail of ``dispatch_command()`` and ``dispatch_prompt()``. Both
    reuse ``sova.llm.client.walk_model_chain()`` rather than spawning the
    resolved model once, so ``agent.fallback_models`` keeps working for a
    tool-using step: without it, a rate-limited or unavailable primary model
    failed the whole step while the provider path would have hopped to the next
    candidate. Each hop is handed the following candidate as its
    runtime-level ``fallback_model``, exactly as the provider path hands it to
    the CLI, so a runtime with its own inner fallback agrees with this one.

    Two divergences from the LLMProvider path's walk, both because the
    executor here is a side-effecting coding agent rather than a stateless
    completion call:

    - ``runtime.honours_model_override`` gates whether the walk runs at all.
      Codex ignores ``spawn(model=...)`` entirely, so walking
      ``agent.fallback_models`` for it would re-run a byte-identical agent
      invocation once per candidate for a model that never changes.
    - ``_is_eligible()`` blocks a fallback hop once a failed attempt is found
      to have already changed the worktree (see ``_worktree_fingerprint()``):
      unlike the provider path, a failed attempt here may have already
      edited, staged, or committed files, and retrying the identical prompt
      on the next model would run against that half-modified tree with no
      snapshot or reset.

    *pin* is forwarded to every attempt's ``_run_agent_process()`` call, so a
    failed terminal result is billed under the same runtime-attribution
    predicate a successful one would get (see ``_run_agent_process()``).
    *route_honoured*/*task_type* are forwarded the same way, for the same
    reason on the routed-spend side.

    Once the call ended, also in an error, SOVA regenerates the files a sandboxed agent cannot write
    (``_render_command()``). A cancelled call renders nothing.
    """
    _raise_if_budget_cap_unsupported(runtime, max_budget_usd)
    render_command = _render_command(runtime, start, ctx)
    if render_command:
        prompt += _render_note(render_command)
    if ctx is not None:
        ctx.render_changed_tree = False
    tree_changed = False

    async def _attempt(
        candidate: str | None,
        next_hop: str | None,
        attempt_timeout: float,
        attempt_budget: Decimal | None,
    ) -> LLMResult:
        nonlocal tree_changed
        baseline = await _worktree_fingerprint(cwd)
        try:
            with agent_wait_dir() as check_wait_dir:
                return await _run_agent_process(
                    runtime,
                    prompt,
                    cwd=cwd,
                    model=_sanitize_model_for_runtime(runtime, candidate),
                    fallback_model=_sanitize_model_for_runtime(runtime, next_hop),
                    max_budget_usd=attempt_budget,
                    timeout=attempt_timeout,
                    ctx=ctx,
                    pin=pin,
                    route_honoured=route_honoured,
                    task_type=task_type,
                    start=start,
                    check_wait_dir=check_wait_dir,
                )
        except Exception:
            if baseline is not None:
                after = await _worktree_fingerprint(cwd)
                tree_changed = after is not None and after != baseline
            raise

    with_render = functools.partial(
        _with_render_after,
        command=render_command,
        ctx=ctx,
        runtime=runtime,
        model=model,
        pin=pin,
        route_honoured=route_honoured,
        task_type=task_type,
    )

    async def _single_attempt() -> LLMResult:
        result = await _attempt(model, fallback_model, timeout, max_budget_usd)
        _stamp_runtime_report(result, runtime, ctx)
        return result

    if not runtime.honours_model_override:
        return await with_render(_single_attempt())

    def _is_eligible(exc: Exception) -> bool:
        if tree_changed:
            log.warning(
                "agent_dispatch.fallback_blocked_worktree_changed",
                runtime=runtime.name,
                error_type=type(exc).__name__,
            )
        return not tree_changed

    chain = client.walk_model_chain(
        _attempt,
        primary=model,
        cfg=cfg,
        caller_fallback=fallback_model,
        timeout=timeout,
        max_budget_usd=max_budget_usd,
        # Scoped by runtime name, not client.provider_identity(cfg): the
        # executor here is runtime.spawn(), independently configurable from
        # llm.provider (agent.runtime="codex" with llm.provider="claude-code"
        # is a valid combination), so a model marked unavailable on one must
        # never suppress it on the other.
        identity=f"runtime:{runtime.name}:{client.provider_identity(cfg)}",
        is_eligible=_is_eligible,
        # The identity function, not client's default (get_provider()'s own
        # normalize_model_name): the executor here is runtime.spawn(), not
        # the configured LLMProvider, so de-duplicating/availability-filtering
        # the chain must never construct a provider the runtime path has no
        # other use for (and which can fail to construct on its own, e.g. a
        # litellm provider with a missing optional dependency, failing a
        # tool-using step whose runtime is perfectly healthy).
        normalize=lambda m: m,
        excluded_seconds=(lambda: ctx.check_wait_seconds) if ctx is not None else None,
    )
    return await with_render(chain)


def _ensure_task_type_model_compatible(
    runtime: AgentRuntime,
    cfg: ProjectConfig | None,
    task_type: str | None,
    dev_model: str | None,
    routed_model: str | None,
) -> tuple[str | None, bool]:
    """Fall back *routed_model* to *dev_model* when *runtime* cannot honour a configured task-type route.

    Catches what ``_sanitize_model_for_runtime()`` would otherwise raise or
    silently no-op on: a route naming a model family the runtime's own
    (already-cached) catalog does not carry, or a runtime whose
    ``honours_model_override`` is False, for which a configured route would
    never actually change what runs anyway. Scoped to the models an operator
    actually routed: the default empty ``llm.routing`` (and a *cfg* that
    failed to load) leaves every dispatch byte-identical to today.

    Compatibility is judged on the form the spawn will actually receive, not
    the raw routed id: *routed_model* is run through
    ``_sanitize_model_for_runtime()`` first (the same sanitizer
    ``_dispatch_to_runtime()`` applies right before spawning), so a
    ``vertex_ai/``-prefixed route is compared to the runtime's catalog with
    that prefix already stripped, matching what the Claude CLI is actually
    handed. A route the sanitizer itself rejects (a foreign vendor prefix
    ``agent.runtime="claude-code"`` cannot serve at all) is incompatible by
    construction, with no catalog lookup needed.

    Never probes the runtime's catalog: ``AgentRuntime.cached_models()``, not
    ``list_available_models()``, so this hot path pays no probe. A pipeline
    process never warms that cache, so the answer there comes from the
    runtime's static ``declared_models()``; a runtime that declares nothing
    reports no catalog at all and *routed_model* fails open as compatible.

    The fallback itself is resolved through ``client.select_model()``, the
    same ``llm.model_aliases``/backend-aware chokepoint every other model on
    this path goes through: *dev_model* is the raw ``model`` argument passed
    into ``dispatch_command()``/``dispatch_prompt()``, which can be a bare,
    unresolved alias (e.g. ``agent.model = "opus"``), and handing that
    straight to a Vertex/Bedrock-routed backend is the #1033 failure mode
    ``client.prepare_invocation()`` exists to prevent.

    Scoped to ``_TASK_TYPE_MODEL_COMPATIBILITY_SCOPE``: a task type outside
    it (every tool-using step other than the validate/monitor_ci fix loops)
    falls through unchanged here and keeps hitting the fail-loud
    ``_sanitize_model_for_runtime()`` check downstream in
    ``_dispatch_to_runtime()`` instead of silently downgrading to the dev
    model.

    Returns ``(model_to_dispatch, route_honoured)``. *route_honoured* is the
    single source of truth ``dispatch_command()``/``dispatch_prompt()`` tag
    onto the eventual ``LLMResult.routed_task_type_model`` for
    ``ExecutionContext.add_usage()`` to split spend on (issue #780 review):
    comparing the *reported* model id against ``resolved_model`` after the
    fact cannot tell a route this function already swapped back to
    *dev_model* from one that merely resolves to *dev_model* verbatim under
    a route/agent-model family pin (``sova.llm.routing.pin_to_configured_model``),
    so it is False in both of those cases, not just the swapped-back one.
    """
    if (
        cfg is None
        or not task_type
        or task_type not in _TASK_TYPE_MODEL_COMPATIBILITY_SCOPE
        or cfg.llm.routing.get(task_type) is None
    ):
        return routed_model, False
    if runtime.honours_model_override:
        try:
            spawn_candidate = _sanitize_model_for_runtime(runtime, routed_model)
        except AgentRuntimeUnavailableError:
            spawn_candidate = None
        if spawn_candidate is not None and task_type_model_compatible(spawn_candidate, runtime.cached_models()):
            return routed_model, routed_model != dev_model
    log.warning(
        "agent_dispatch.task_type_model_incompatible",
        runtime=runtime.name,
        task_type=task_type,
        routed_model=routed_model,
        dev_model=dev_model,
    )
    return client.select_model(dev_model, cfg), False


def _apply_runtime_model_pin(
    runtime: AgentRuntime,
    cfg: ProjectConfig | None,
    ctx: ExecutionContext | None,
    routed_model: str | None,
) -> tuple[str | None, tuple[str, str] | None]:
    """Return the model to hand *runtime*, and the ``(model, reason)`` pin when one applied.

    The role comes from *ctx*; without one (a direct test call) there is no
    role to pin for. *cfg* is ``prepare_invocation()``'s fresh load, so a pin
    saved mid-run applies from the next step, the same as an ``llm.routing``
    change; ``ctx.config`` (the run-start snapshot) covers a failed reload.
    """
    if ctx is None:
        return routed_model, None
    pin = resolve_runtime_model_pin(runtime, cfg if cfg is not None else ctx.config, ctx.role)
    if pin is None:
        return routed_model, None
    log.info("agent_dispatch.runtime_model_pin", runtime=runtime.name, model=pin[0], routed=routed_model, reason=pin[1])
    return pin[0], pin


def _attribute_pinned_result(
    result: LLMResult, runtime: AgentRuntime, ctx: ExecutionContext | None, pin: tuple[str, str] | None
) -> None:
    """Route a pinned dispatch's spend to the runtime CostRecord, under the model that ran.

    The provider CostRecord is labelled ``ctx.resolved_model``, which a pin
    deliberately leaves alone (later text-only steps read it), so without the
    ``runtime_name`` tag the pinned model's tokens would be recorded under the
    routed model's name. Same mechanism as the model-ignoring branch of
    ``_dispatch_to_runtime()`` (issue #1128).
    """
    if pin is None or ctx is None:
        return
    result.runtime_name = runtime.name
    ctx.runtime_model = result.model or pin[0]
    ctx.runtime_model_reason = pin[1]


# Cap on how many non-result stdout lines _run_agent_process() retains for a
# failure-detail fallback. A develop/address-review agent can run for tens of
# minutes and emit far more content than any failure message needs; bounding
# this keeps the buffer itself from becoming a memory concern on a runaway
# turn that never reaches a terminal result event.
_STDOUT_FAILURE_BUFFER_MAX_LINES = 200


async def _run_agent_process(
    runtime: AgentRuntime,
    prompt: str,
    *,
    cwd: Path,
    model: str | None,
    fallback_model: str | None,
    max_budget_usd: Decimal | None,
    timeout: float | None,
    ctx: ExecutionContext | None = None,
    pin: tuple[str, str] | None = None,
    route_honoured: bool = False,
    task_type: str | None = None,
    start: _AgentStart = _DEFAULT_START,
    check_wait_dir: Path | None = None,
) -> LLMResult:
    """Spawn *prompt* on *runtime* and wait for its terminal result.

    Mirrors ``LLMProvider.invoke()``'s contract: raises a classified
    ``LLMError`` subclass on failure (so existing ``except RuntimeError``
    fix-loop handling in step code needs no AgentRuntime-specific branch),
    and raises ``LLMTimeoutError`` distinctly on timeout (matching the
    "fix_llm_timeout" vs "fix_llm_failed" marker convention in
    ``sova.llm.errors.format_fix_llm_failure``).

    Every exit from the wait, not just a timeout or a cancellation, stops the
    spawned process before propagating: a parser raising on a malformed line,
    or any other error out of the drain tasks, would otherwise leave the agent
    running and still editing the worktree after this call has already failed
    the step, with nothing left holding a handle to kill it.

    A terminal result event that reports a failed turn (``LLMResult.is_error``,
    i.e. ``stop_reason == "error"``) is raised as a classified error rather
    than returned: the agent told us it failed, and returning it as a success
    would hand the step an empty-but-"successful" turn to act on.

    *ctx*, when given, feeds every "content" stream event to
    ``ctx.output_writer`` as it arrives: without it, a long tool-using step
    produces no incremental output anywhere (content events were parsed and
    discarded), leaving the dashboard run log silent until the whole step
    finishes.

    *pin*, when given, is the role-level model pin ``_apply_runtime_model_pin()``
    resolved for this dispatch. A failed terminal result is billed with the
    same runtime-attribution predicate the success path applies (see
    ``_dispatch_to_runtime()`` and ``_attribute_pinned_result()``), so a
    failed turn never lands in a different CostRecord bucket than an
    otherwise-identical successful one would have.

    *route_honoured*/*task_type* mirror the success path's own
    ``result.routed_task_type_model`` tagging (``dispatch_command()``/
    ``dispatch_prompt()``, right after ``_dispatch_to_runtime()`` returns): a
    failed turn that dispatch resolved onto a configured ``llm.routing[task_type]``
    route is billed into ``ctx.routed_spend`` the same way a successful one
    would be, instead of silently landing in the step's base-model
    CostRecord. Only applies when *pin* is ``None``, matching the callers'
    own precedence (a role-level runtime pin always outranks a task-type
    route).

    *check_wait_dir*, when given, is where the agent's own full check announces that it waits for the
    machine-wide turn: that time counts against neither *timeout* nor the step's deadline.
    """
    # Marks the spawned agent as an autonomous pipeline dispatch, distinct
    # from a human's own interactive session or the dashboard's one-off
    # start_command() spawn (neither goes through this module). Lets a
    # command's full-check instruction (develop.md, review.md, pr.md) reuse
    # an identical check an earlier call site in this cycle already ran; see
    # sova.core.check_cache.should_skip(). The pytest worker cap reaches the
    # agent's own `make check` the same way (sova.utils.env.with_pytest_worker_cap()).
    spawn_env = with_pytest_worker_cap(
        {**os.environ, PIPELINE_STAGE_ENV_KEY: "1"}, ctx.config if ctx is not None else None
    )
    if check_wait_dir is not None:
        spawn_env[CHECK_WAIT_DIR_ENV_KEY] = str(check_wait_dir)
    if ctx is not None:
        turn_owner(ctx).mark_env(spawn_env)
    proc = await runtime.spawn(
        prompt,
        cwd,
        env=spawn_env,
        model=model,
        fallback_model=fallback_model,
        max_budget_usd=max_budget_usd,
        read_only=start.read_only,
        # Not the dispatch's own read, which follows cwd: a config file the agent can write in its worktree, or a read
        # without the database, must not decide what the next agent loads and may do.
        config=ctx.config if ctx is not None else start.config,
        pipeline_step=start.pipeline_step,
        sandboxable=start.sandboxable,
    )
    parser = runtime.create_stream_parser()
    parse_line = parser.parse_line if parser is not None else runtime.parse_output
    codex_parser = parser if isinstance(parser, CodexStreamParser) else None
    result: LLMResult | None = None
    stdout_lines: list[str] = []
    seen_session = ""
    # Every thread of this spawn whose terminal result was folded into ``result``: a spawn can run several
    # (CodexStreamParser._reset_for_thread()), and each one's tokens reach the step's CostRecord with ``result``.
    sessions_with_result: set[str] = set()
    # The latest usage each assistant message reported, by message id (the CLI repeats it as the message grows).
    # Read only when the dispatch times out before a terminal result: that result is otherwise the spend's source.
    streamed_usage: dict[str, StreamUsage] = {}
    # The parts of each message the agent wrote, by message id in stream order (LLMResult.messages).
    agent_messages: dict[str, list[str]] = {}

    async def _drain_stdout() -> None:
        nonlocal result, seen_session
        async for line in proc.stdout_lines():
            event = parse_line(line)
            if codex_parser is not None and codex_parser.session_id != seen_session:
                # Persisted at thread.started, before any usage is known, so a run killed before turn.completed
                # can still recover this spawn's spend from its rollout file (issue #1395). Never awaited here:
                # a write waiting on the database lock must not stop stdout being read. The engine waits for it
                # (ctx.codex_session_writes) before the step records its spend.
                seen_session = codex_parser.session_id
                _start_codex_session_write(ctx, codex_parser)
            if event is None:
                continue
            if event.usage is not None:
                streamed_usage[event.usage.message_id] = event.usage
            if event.message is not None:
                agent_messages.setdefault(event.message.message_id, []).append(event.message.text)
            if event.type == "result" and event.result is not None:
                if (
                    codex_parser is not None
                    and valid_session_id(codex_parser.session_id) is not None
                    and _reported_usage(event.result)
                ):
                    # Only a valid id (an invalid one has no entry on the step) whose result carries tokens: a
                    # failure event with no usage field leaves the session unbilled, so recovery reads its rollout.
                    sessions_with_result.add(codex_parser.session_id)
                # accumulate, not overwrite: a spawn that runs several turns
                # (Codex or Claude Code) reports each turn's own token usage, not
                # a thread-cumulative total, so a later turn.completed would
                # otherwise silently drop every earlier turn's spend.
                result = accumulate_llm_result(result, event.result)
                continue
            # A decoded agent event (``event.lines``: its text and tool calls) is the agent's own
            # output, not the CLI's error, and classify_error() would read a word in it ("rate_limit",
            # "is not available") as the failure's category. A progress line is the CLI's own note
            # (a Codex reconnect), so it stays: it is what explains a stream that ended without a result.
            cli_note = not event.lines or KIND_PROGRESS in event.kinds
            if event.text and cli_note and len(stdout_lines) < _STDOUT_FAILURE_BUFFER_MAX_LINES:
                stdout_lines.append(event.text)
            if event.type == "content" and event.text and ctx is not None and ctx.output_writer is not None:
                for text in event.lines or [event.text]:
                    ctx.output_writer.write_line(text)
                if ctx.output_writer.should_flush():
                    await ctx.output_writer.flush()

    stderr_lines: list[str] = []

    async def _drain_stderr() -> None:
        async for line in proc.stderr_lines():
            stderr_lines.append(line)

    try:
        async with asyncio.timeout(timeout) as scope, agent_waits_excluded(ctx, scope, check_wait_dir):
            # TaskGroup, not asyncio.gather(): when one drain task raises (the
            # parser-error case this function handles below), a TaskGroup
            # cancels its sibling and waits for it before propagating, so the
            # other task is never left pending past this block. gather() alone
            # leaves a failed sibling running until something else happens to
            # await it (here, only incidentally via _stop_quietly() killing the
            # process), which otherwise surfaces as an unawaited pending task.
            async with asyncio.TaskGroup() as tg:
                tg.create_task(_drain_stdout())
                tg.create_task(_drain_stderr())
            await proc.wait()
    except TimeoutError as exc:
        await _stop_quietly(proc, runtime, cause="agent_dispatch_timeout")
        # The CLI was stopped before its "result" event, so its own cost figure never arrives. What the stream
        # already reported is billed as an estimate instead: recorded at nothing, a timed-out attempt read as
        # free and stayed invisible to agent.max_budget (issue #1735). Left alone once a result did arrive (a
        # Codex turn that completed and then lingered is recovered from its rollout file).
        if result is None and ctx is not None:
            # A failure while estimating or billing must never replace the timeout: callers classify and retry on
            # LLMTimeoutError, so the estimate is best-effort and the error below is always reached.
            try:
                # One result per model, billed least expensive first so the leading model is the one recorded
                # last (a runtime's own model label is overwritten by each bill) and its share keeps its own name.
                for streamed in reversed(estimate_streamed_usage(streamed_usage.values())):
                    log.info(
                        "agent_dispatch.timeout_usage_estimated",
                        runtime=runtime.name,
                        model=streamed.model,
                        cost_usd=str(streamed.cost_usd),
                        cost_source=streamed.cost_source.value,
                        messages=sum(1 for usage in streamed_usage.values() if usage.model == streamed.model),
                    )
                    _bill_failed_result(
                        ctx, runtime, streamed, model=model, pin=pin, route_honoured=route_honoured, task_type=task_type
                    )
            except Exception:  # noqa: BLE001 (the estimate is best-effort, the timeout must still surface)
                log.warning("agent_dispatch.timeout_usage_estimate_failed", runtime=runtime.name, exc_info=True)
        raise LLMTimeoutError(f"Agent runtime {runtime.name!r} timed out after {timeout}s") from exc
    except asyncio.CancelledError:
        await _stop_quietly(proc, runtime, cause="agent_dispatch_cancelled")
        raise
    except ExceptionGroup as eg:
        # A real failure inside _drain_stdout()/_drain_stderr() (a parser
        # error, not a CancelledError) surfaces from the TaskGroup wrapped in
        # an ExceptionGroup, even though only one of the two tasks ever raises
        # in practice. Unwrapped back to that original exception so
        # downstream classification (classify_error/resolve_error_category,
        # which inspect the exception's own message) sees the real error
        # rather than ExceptionGroup's own generic "N sub-exception(s)" text.
        await _stop_quietly(proc, runtime, cause="agent_dispatch_error")
        raise eg.exceptions[0] from eg
    except BaseException:
        # Any other way out of the wait (e.g. proc.wait() itself failing) is
        # still an abandoned subprocess if it is not killed here.
        await _stop_quietly(proc, runtime, cause="agent_dispatch_error")
        raise

    if result is not None and ctx is not None:
        # A terminal result reaches the step's own CostRecord, so recovery must not record any thread folded into
        # it again: a successful one through the step's own ctx.add_usage(), a failed one through the add_usage()
        # below (persisted by the engine's failure path too).
        ctx.codex_sessions_billed.update(sessions_with_result)
        ctx.codex_sessions_counted.update(sessions_with_result)

    # A Codex turn succeeded only when it completed and its process then exited cleanly: an ``error`` event the
    # parser classed as a reconnect note never ends a turn (CodexStreamParser), so the exit code is what still
    # catches a CLI that failed after reporting the turn. Only an exit code the CLI chose (positive) fails it: a
    # signal (negative) is a stop from outside, often a process that lingered after its turn was already reported
    # and billed, and failing that turn would rerun and pay for it again. The final agent message is not required:
    # a tool-using step's work is the tree it changed, which the step's own gate checks, so a completed turn that
    # ended on a tool call is returned with an empty answer.
    exited_cleanly = codex_parser is None or proc.returncode is None or proc.returncode <= 0
    if result is not None and not result.is_error and exited_cleanly:
        result.messages = ["\n".join(parts) for parts in agent_messages.values()]
        return result

    if result is not None:
        if result.is_error:
            detail = result.text.strip() or "agent reported a terminal failure with no detail"
        else:
            # Redacted whole before the tail is cut: the cut could drop a secret's label (``api_key=``) and keep
            # its value, which the scan of the final detail below would no longer recognize.
            stderr_tail = scan_and_redact("\n".join(stderr_lines).strip()).redacted_text[-300:]
            detail = "agent process exited nonzero after its turn completed" + (
                f": {stderr_tail}" if stderr_tail else ""
            )
        if ctx is not None:
            _bill_failed_result(
                ctx, runtime, result, model=model, pin=pin, route_honoured=route_honoured, task_type=task_type
            )
    else:
        # Stdout-first, matching the documented "Failure capture must prefer
        # stdout's structured error over stderr" decision
        # (sova/llm/providers/claude_code.py:_extract_failure_detail()): the
        # CLI writes its real error to stdout, while stderr often carries
        # only an incidental warning. "\n".join(stdout_lines) covers content
        # events other than the agent's own decoded output (see _drain_stdout()); extract_claude_cli_failure_detail()
        # additionally tries to parse that joined text as a structured JSON
        # payload the way the provider's own stdout fallback does.
        stdout_text = "\n".join(stdout_lines).strip()
        stderr_text = "\n".join(stderr_lines).strip()
        detail = extract_claude_cli_failure_detail(stdout=stdout_text, stderr=stderr_text)
        if detail in ("(no error detail captured)", "(no error detail captured beyond warnings)"):
            detail = "agent process exited without a terminal result event"
    detail = scan_and_redact(detail).redacted_text[:500]
    message = f"Agent runtime {runtime.name!r} failed (exit {proc.returncode}): {detail}"
    category = SandboxUnavailableError if detail.startswith(SANDBOX_START_FAILURE) else classify_error(detail)
    raise category(message)


def _bill_failed_result(
    ctx: ExecutionContext,
    runtime: AgentRuntime,
    result: LLMResult,
    *,
    model: str | None,
    pin: tuple[str, str] | None,
    route_honoured: bool,
    task_type: str | None,
) -> None:
    """Add a failed or timed-out dispatch's spend to *ctx*, attributed as its successful turn would be.

    The agent still spent real money before reporting a terminal failure (run #998: all four findings fixed,
    then an error turn), or before a timeout stopped it. Billing it here, rather than discarding it along with
    the raised error, keeps per-run/per-issue budget caps accurate for a productive-but-ultimately-failing
    dispatch. Tagged with the same predicate the success path applies (_dispatch_to_runtime()'s
    ``not runtime.honours_model_override`` branch, and _attribute_pinned_result()'s pinned branch): a
    model-honouring runtime's failed turn with no pin is billed like an unpinned successful one (provider
    cost_source, not the runtime bucket), since untagging it unconditionally here previously misattributed it to
    a provider that never ran.
    """
    if not runtime.honours_model_override:
        result.runtime_name = runtime.name
        if result.model:
            ctx.runtime_model = result.model
            ctx.runtime_model_reason = f"runtime:{runtime.name} reported model"
        else:
            ctx.runtime_model = runtime.name
            ctx.runtime_model_reason = f"runtime:{runtime.name} reported no model"
    elif pin is not None:
        result.runtime_name = runtime.name
        ctx.runtime_model = result.model or pin[0]
        ctx.runtime_model_reason = pin[1]
    routed_reason = None
    if pin is None and route_honoured and task_type is not None:
        result.routed_task_type_model = model
        routed_reason = f"task_type:{task_type} routed to {model}"
    ctx.add_usage(result, routed_reason=routed_reason)


def _reported_usage(result: LLMResult) -> bool:
    """Whether *result* reports any token usage (a Codex ``turn.failed`` may carry none)."""
    return bool(result.input_tokens or result.output_tokens or result.cache_read_tokens)


# Strong references to in-flight session writes, so one outlives the dispatch that started it (a cancelled or
# killed spawn is exactly the one whose entry recovery needs).
_SESSION_WRITES: set[asyncio.Task[bool]] = set()


def _start_codex_session_write(ctx: ExecutionContext | None, parser: CodexStreamParser) -> asyncio.Task[bool] | None:
    """Start recording the Codex session *parser* just saw on the running step, when there is one to record it on.

    The session id, model and cost source are read now, before the parser moves on to a later thread. The write
    is added to ``ctx.codex_session_writes`` for the engine to wait on before the step records its spend.
    """
    if ctx is None or ctx.step_exec_id is None or not parser.session_id:
        return None
    if valid_session_id(parser.session_id) is None:
        # record_codex_session() would reject it, so it is no spawn recovery can read: not "started" either.
        log.warning("codex_recovery.session_id_rejected", step_exec_id=ctx.step_exec_id)
        return None
    ctx.codex_sessions_started.add(parser.session_id)
    task = asyncio.create_task(
        record_codex_session(
            ctx.project_dir,
            ctx.step_exec_id,
            parser.session_id,
            model=parser.model,
            cost_source=parser.cost_source,
        )
    )
    _SESSION_WRITES.add(task)
    task.add_done_callback(_SESSION_WRITES.discard)
    ctx.codex_session_writes.append(task)
    return task


# Bound for the shielded cleanup kill in _stop_quietly(). Generous relative to
# a SIGTERM/SIGKILL round-trip, but still much shorter than any step timeout,
# so a wedged stop() cannot block cleanup indefinitely.
_STOP_QUIETLY_TIMEOUT_SECONDS = 15.0


async def _stop_quietly(proc: AgentProcess | FileAgentProcess, runtime: AgentRuntime, *, cause: str) -> None:
    """Stop *proc*, never letting the stop itself replace the real failure.

    ``_run_agent_process()`` calls this from exception handlers, where a raise
    out of ``proc.stop()`` would discard the timeout, cancellation, or parser
    error that is the actual cause and report a kill failure instead.

    Shielded and bounded: called from an ``except asyncio.CancelledError``
    branch, ``proc.stop()`` is itself a cancellable await inside an
    already-cancelling task. A second cancellation (the ``sova run`` SIGTERM
    handler's grace timer, or an outer cancel scope that does not wait for
    cleanup) would otherwise interrupt the kill before SIGTERM/SIGKILL is
    sent, leaving the spawned agent (started with ``start_new_session=True``,
    so it does not die with the parent) running and still editing the
    worktree, the exact outcome this handler exists to prevent. A failure or
    timeout inside the shielded stop is logged and suppressed; a
    ``CancelledError`` from this function's own await (once the shield/timeout
    itself is cancelled) is deliberately not swallowed, so an outer
    cancellation is never silently absorbed.
    """
    try:
        await asyncio.shield(
            asyncio.wait_for(
                proc.stop(cause=cause, requester="agent_dispatch"),
                timeout=_STOP_QUIETLY_TIMEOUT_SECONDS,
            )
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (cleanup must never mask the failure that triggered it)
        log.warning("agent_dispatch.stop_failed", runtime=runtime.name, cause=cause, exc_info=True)


async def dispatch_command(
    step: BaseStep,
    command: str,
    args: str = "",
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
    timeout: float | None = None,
    ctx: ExecutionContext | None = None,
) -> LLMResult:
    """Run a slash command, routing through AgentRuntime when *step* needs tools.

    ``step.requires_tools`` is the capability flag (``BaseStep``'s own
    semantics: does this step edit files), so a text-only step keeps calling
    ``sova.llm.client.invoke_command()`` through the configured
    ``LLMProvider`` unchanged. A tool-using step always goes through
    ``sova.ipc.runtime.get_runtime()`` instead, regardless of which
    ``LLMProvider`` the project configured, and fails immediately (no silent
    fallback) when that runtime is not actually usable.

    *ctx*, when passed, feeds the spawned agent's incremental stdout into
    ``ctx.output_writer`` (see ``_run_agent_process()``), so a long tool-using
    step is observable in the dashboard run log before it finishes rather than
    silent until it does. Optional because not every caller holds a full
    ``ExecutionContext`` (e.g. a direct test call); omitting it only disables
    the live feed, not dispatch itself.
    """
    if not step.requires_tools:
        return await client.invoke_command(
            command,
            args,
            model=model,
            fallback_model=fallback_model,
            task_type=task_type,
            cwd=cwd,
            max_budget_usd=max_budget_usd,
            timeout=timeout,
        )

    runtime = await _require_runtime(step)
    resolved_cwd = Path(cwd) if cwd is not None else Path.cwd()
    body = await asyncio.to_thread(_resolve_command_body, command, resolved_cwd)

    cfg, resolved_model, resolved_timeout = await client.prepare_invocation(
        model=model, task_type=task_type, timeout=timeout, cwd=cwd
    )
    original_args = args
    if args:
        # Guarded and compressed exactly as invoke_command() does it, so moving
        # a step to the tool path does not drop the injection check or restore
        # the uncompressed payload (develop's args carry a whole spec section).
        _guard_prompt_or_raise(f"{command} {args}".strip(), cfg)
        args = client.maybe_compress(args, cwd, cfg=cfg)

    prompt = _assemble_prompt(body, args)
    # Pin resolved first: a role-level roles.developer_runtime_model pin
    # outranks a task-type route for a tool-using step (design decision 6,
    # issue #780), so when one applies the compatibility check never runs
    # and never logs a warning about a route that had no bearing on what
    # actually gets spawned (issue #780 review).
    resolved_model, pin = _apply_runtime_model_pin(runtime, cfg, ctx, resolved_model)
    route_honoured = False
    if pin is None:
        resolved_model, route_honoured = _ensure_task_type_model_compatible(
            runtime, cfg, task_type, model, resolved_model
        )
    start = _step_start(step, ctx, cfg)
    log.info("agent_dispatch.invoke", step=step.name, command=command, runtime=runtime.name)
    result = await _dispatch_to_runtime(
        runtime,
        prompt,
        cfg=cfg,
        cwd=resolved_cwd,
        model=resolved_model,
        fallback_model=fallback_model,
        max_budget_usd=max_budget_usd,
        timeout=resolved_timeout,
        ctx=ctx,
        pin=pin,
        route_honoured=route_honoured,
        task_type=task_type,
        start=start,
    )
    _attribute_pinned_result(result, runtime, ctx, pin)
    if route_honoured:
        result.routed_task_type_model = resolved_model
    # original_args vs args (not the assembled prompt): compression ran only
    # on args, and record_compression_savings()'s identity check needs the
    # exact pre/post pair maybe_compress() saw, not the whole templated body.
    client.record_compression_savings(result, original_args, args)
    return result


async def dispatch_prompt(
    step: BaseStep,
    prompt: str,
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
    timeout: float | None = None,
    ctx: ExecutionContext | None = None,
) -> LLMResult:
    """Run a raw *prompt*, routing through AgentRuntime when *step* needs tools.

    The prompt-level sibling of ``dispatch_command()``, for a tool-using step
    that assembles its own prompt rather than naming a slash command: today
    ``DevelopStep``'s inner fix loop, which asks the agent to edit source
    files until the project's check command passes. That loop is as
    tool-dependent as the ``/develop`` invocation it follows, so leaving it on
    ``sova.llm.client.invoke()`` would reintroduce the exact silent
    degradation ``requires_tools`` exists to prevent, one call later.

    See ``dispatch_command()`` for *ctx*.
    """
    if not step.requires_tools:
        return await client.invoke(
            prompt,
            model=model,
            fallback_model=fallback_model,
            task_type=task_type,
            cwd=cwd,
            max_budget_usd=max_budget_usd,
            timeout=timeout,
        )
    return await dispatch_runtime_prompt(
        step,
        prompt,
        model=model,
        fallback_model=fallback_model,
        task_type=task_type,
        cwd=cwd,
        max_budget_usd=max_budget_usd,
        timeout=timeout,
        ctx=ctx,
    )


async def dispatch_runtime_prompt(
    step: BaseStep,
    prompt: str,
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    config_dir: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
    timeout: float | None = None,
    ctx: ExecutionContext | None = None,
    read_only: bool = False,
    run_config: ProjectConfig | None = None,
    renders: bool = True,
) -> LLMResult:
    """Run *prompt* on the configured AgentRuntime, whatever *step*.requires_tools says.

    ``dispatch_prompt()``'s tool path, callable directly: always by conflict
    resolution (``sova/git/rebase.py``), and by ``ResearchStep`` when the
    configured ``LLMProvider`` is text-only. *read_only* asks the
    runtime to deny writes (and, for Codex, network) to the whole process tree,
    for an analysis whose result the calling step persists itself. *run_config* is the run's own config, from a
    caller with no *ctx* to pass: the agent starts with it. *renders* is False for a worktree SOVA must not run
    ``render_cmd`` in after the call.
    """
    if config_dir is not None:
        cfg, resolved_model, resolved_timeout = await client.prepare_invocation(
            model=model, task_type=task_type, timeout=timeout, cwd=config_dir
        )
        # With no run's config to start from, a read without the stored settings would drop agent.sandbox or a path the
        # sandbox must hide.
        if cfg is None or (run_config is None and cfg.lacks_stored_settings):
            raise RuntimeError(f"Cannot load agent runtime configuration from {config_dir}")
        # The run's snapshot picks the runtime too: one chosen from a later read could ignore its agent.sandbox.
        start_config = cfg if run_config is None else run_config
        runtime = await _require_runtime(step, create_runtime(start_config.agent.runtime, codex=start_config.codex))
    else:
        runtime = await _require_runtime(step)
        cfg, resolved_model, resolved_timeout = await client.prepare_invocation(
            model=model, task_type=task_type, timeout=timeout, cwd=cwd
        )
        start_config = cfg if run_config is None else run_config
    if read_only and not runtime.enforces_read_only:
        log.warning(
            "agent_dispatch.read_only_unenforced",
            step=step.name,
            runtime=runtime.name,
            message=f"{runtime.name} treats read_only as advisory: the prompt alone keeps the agent from writing",
        )
    start = _step_start(step, ctx, start_config, read_only=read_only, renders=renders)
    _guard_prompt_or_raise(prompt, cfg)
    original_prompt = prompt
    prompt = client.maybe_compress(prompt, cwd, cfg=cfg)

    # Pin resolved first: see the matching comment in dispatch_command().
    resolved_model, pin = _apply_runtime_model_pin(runtime, cfg, ctx, resolved_model)
    route_honoured = False
    if pin is None:
        resolved_model, route_honoured = _ensure_task_type_model_compatible(
            runtime, cfg, task_type, model, resolved_model
        )
    log.info(
        "agent_dispatch.invoke_prompt",
        step=step.name,
        runtime=runtime.name,
        prompt_len=len(prompt),
        read_only=read_only,
    )
    result = await _dispatch_to_runtime(
        runtime,
        prompt,
        cfg=cfg,
        cwd=Path(cwd) if cwd is not None else Path.cwd(),
        model=resolved_model,
        fallback_model=fallback_model,
        max_budget_usd=max_budget_usd,
        timeout=resolved_timeout,
        ctx=ctx,
        pin=pin,
        route_honoured=route_honoured,
        task_type=task_type,
        start=start,
    )
    _attribute_pinned_result(result, runtime, ctx, pin)
    if route_honoured:
        result.routed_task_type_model = resolved_model
    client.record_compression_savings(result, original_prompt, prompt)
    return result
