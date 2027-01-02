"""Dispatch boundary between the text-only LLMProvider path and AgentRuntime.

Every step that edits files (``BaseStep.requires_tools = True``) must call ``dispatch_command()`` (a slash command) or
``dispatch_prompt()`` (a step-assembled prompt), never ``sova.llm.client`` directly: some providers (LiteLLM, the
Anthropic API) have no way to edit a tree, so such a step would not fail, it would get a chat answer and no file
changes.

There is no fallback from AgentRuntime to LLMProvider: an unusable runtime raises at once. The tool path runs the same
pre-flight as ``invoke*()`` (call guard, ``llm.routing``, alias resolution, default timeout), the same model fallback
walk and the same budget check (docs/architecture/agent-tools-never-degrade.md).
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

# The Claude Code CLI's own argument placeholder in a rendered command body. A backtick-quoted occurrence is prose that
# refers back to the slot, not the slot itself.
_ARGUMENTS_PLACEHOLDER = "$ARGUMENTS"
_ARGUMENTS_PLACEHOLDER_RE = re.compile(r"(?<!`)" + re.escape(_ARGUMENTS_PLACEHOLDER) + r"(?!`)")

# litellm vendor prefixes. Under "vertex_ai/" the bare id is still a real Claude model id (Claude Code's own Vertex
# routing goes by environment), so that prefix is stripped. Every other one names a model the Claude CLI cannot serve;
# it gets here because llm.provider and agent.runtime are configured apart.
_LITELLM_VERTEX_PREFIX = "vertex_ai/"
_LITELLM_FOREIGN_VENDOR_PREFIXES = ("openai/", "ollama/", "gemini/", "mistral/", "cohere/", "bedrock/", "azure/")

# The fix loops, the only task types with an escalation path to the dev model. For every other tool-using one, a model
# the runtime cannot serve fails loudly in _sanitize_model_for_runtime() and is never silently downgraded.
_TASK_TYPE_MODEL_COMPATIBILITY_SCOPE: frozenset[str] = frozenset({"validate", "monitor_ci"})


class AgentRuntimeUnavailableError(RuntimeError):
    """Raised when a tool-using step has no usable AgentRuntime to dispatch to.

    Distinct from a generic RuntimeError so callers that want to tell this
    configuration failure apart from an in-flight agent error (a timeout, a
    bad exit code) can do so without string matching.
    """


def _resolve_command_body(command: str, cwd: Path) -> str:
    """Read the canonical markdown body for *command* out of ``cwd``, without its frontmatter.

    A runtime with no slash commands of its own (Codex) needs the text, not a bare ``"/develop"``.
    ``_assert_command_exists()`` is the provider path's own check, so both share the name validation and the
    ``.claude/`` restore attempt in a worktree.
    """
    cmd_path = _assert_command_exists(command, cwd)
    content = read_text_or_none(cmd_path)
    if content is None:
        raise RuntimeError(f"Command file {cmd_path} exists but could not be read as UTF-8 text")
    parsed = parse_frontmatter(content)
    return parsed[1].strip() if parsed is not None else content.strip()


def _assemble_prompt(body: str, args: str) -> str:
    """Substitute *args* into *body* the way the Claude Code CLI would.

    The runtime gets the body as a literal prompt, so a ``$ARGUMENTS`` left in it would stand where the agent's task
    should be, and every later reference to it would dangle. Only the bare placeholder is substituted: a backtick-quoted
    one is prose, and the args can be several KB. A body without a placeholder gets the args appended, as the CLI does.
    """
    if _ARGUMENTS_PLACEHOLDER_RE.search(body):
        return _ARGUMENTS_PLACEHOLDER_RE.sub(lambda _m: args, body).strip()
    return f"{body}\n\n{args}".strip() if args else body


def _sanitize_model_for_claude_cli(model: str | None) -> str | None:
    """Make *model* servable by a bare ``claude --model`` invocation, or raise.

    The id was resolved through ``llm.provider``, which is configured apart from ``agent.runtime``. A litellm-dialect id
    handed to the Claude CLI fails inside the process with an opaque model error.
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
    """Apply ``_sanitize_model_for_claude_cli()`` to the Claude Code runtime only.

    Every other runtime ignores the model argument (``AgentRuntime.honours_model_override``) or speaks another dialect.
    """
    if runtime.name != "claude-code":
        return model
    return _sanitize_model_for_claude_cli(model)


async def _worktree_fingerprint(cwd: Path) -> str | None:
    """Return a cheap fingerprint of *cwd*'s git state, or ``None`` if unavailable.

    Tells whether a failed agent had already changed the worktree: retrying the same prompt on the next fallback model
    would then run against a half-modified tree.
    """
    from sova.utils.shell import run

    head = await run("git", "rev-parse", "HEAD", cwd=cwd)
    status = await run("git", "status", "--porcelain", cwd=cwd)
    if not head.success or not status.success:
        return None
    return f"{head.stdout.strip()}\n{status.stdout}"


# How long a check_available() answer is trusted. The check spawns a subprocess, and a fix loop asks once per attempt.
_RUNTIME_AVAILABILITY_TTL_SECONDS = 30.0

# Keyed by the runtime instance, not id(runtime): reload_runtime() swaps the instance, and CPython can reuse the id of a
# collected one for another object.
_runtime_availability_cache: weakref.WeakKeyDictionary[AgentRuntime, tuple[float, bool, str]] = (
    weakref.WeakKeyDictionary()
)


async def _require_runtime(step: BaseStep, runtime: AgentRuntime | None = None) -> AgentRuntime:
    """Return the configured runtime, or raise if it is not installed or not runnable.

    Says nothing about sign-in: only ``CodexRuntime.check_available()`` checks that, so a Claude Code CLI that is not
    signed in passes here and fails inside the spawned process.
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

    ``PromptInjectionError`` is no ``RuntimeError``, which is what the steps catch: unwrapped it would escape their
    error handling instead of becoming a failed ``StepResult``.
    """
    from sova.llm.guard import PromptInjectionError, guard_prompt

    try:
        guard_prompt(prompt, config=cfg)
    except PromptInjectionError as exc:
        raise LLMInvocationError(str(exc)) from exc


def _raise_if_budget_cap_unsupported(runtime: AgentRuntime, max_budget_usd: Decimal | None) -> None:
    """Raise before spawning a runtime that cannot enforce ``max_budget_usd`` itself, when nothing is left of it.

    A check of its own, apart from ``sova.llm.client``'s: the cap is the *runtime's* to enforce, so a provider that can
    must not vouch for one that cannot. Every step passes ``max_budget - ctx.cost_usd``, so a non-positive value means
    the run is over budget.

    ``CodexRuntime.spawn()`` is stricter: it refuses any budget unless ``codex.allow_unenforced_budget`` is set. Keep
    the two in sync if a second runtime needs that opt-in, rather than adding a third check.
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
    # Never written to ctx.resolved_model: that is the Claude model id later text-only steps ask for. runtime_model
    # labels only this step's CostRecord, and is always set, so Codex spend is never labelled as Claude spend.
    # runtime_name routes the usage to that record through ctx.add_usage().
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

    Like the provider path, each hop is handed the next candidate as its ``fallback_model``, so a runtime with a
    fallback of its own agrees with this one. Two differences, because a coding agent has side effects:

    - A runtime that ignores ``spawn(model=...)`` (Codex) is not walked at all: every hop would rerun the same agent.
    - No hop follows a failed attempt that changed the worktree (``_worktree_fingerprint()``): the next model would
      start on that half-modified tree.

    *pin*, *route_honoured* and *task_type* go to every attempt, so a failed turn is billed as its successful one would
    be.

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
        # By runtime name, not client.provider_identity(cfg) alone: llm.provider is configured apart from agent.runtime,
        # so a model marked unavailable on one must never be suppressed on the other.
        identity=f"runtime:{runtime.name}:{client.provider_identity(cfg)}",
        is_eligible=_is_eligible,
        # Not client's default, which asks get_provider(): the runtime path has no other use for a provider, and
        # building one can fail (a missing optional dependency) while the runtime is perfectly healthy.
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

    Judged on the id the spawn receives (after ``_sanitize_model_for_runtime()``) and against ``cached_models()``, which
    never probes; a runtime that declares no catalog counts as compatible. A task type outside
    ``_TASK_TYPE_MODEL_COMPATIBILITY_SCOPE`` passes unchanged and fails loudly in ``_dispatch_to_runtime()``.
    *dev_model* may be a bare alias, so the fallback goes through ``client.select_model()``.

    Returns ``(model_to_dispatch, route_honoured)``. *route_honoured* decides how spend is split, and is False too for a
    route that resolves to *dev_model* itself: comparing model ids afterwards could not tell the two apart
    (docs/architecture/fix-loop-one-cheap-try.md).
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

    *cfg* is ``prepare_invocation()``'s fresh load, so a pin saved mid-run applies from the next step; ``ctx.config``
    (the run-start snapshot) covers a failed reload. Without *ctx* there is no role to pin for.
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

    The provider CostRecord is labelled ``ctx.resolved_model``, which a pin leaves alone because later text-only steps
    read it, so without the ``runtime_name`` tag the spend would be recorded under the routed model's name.
    """
    if pin is None or ctx is None:
        return
    result.runtime_name = runtime.name
    ctx.runtime_model = result.model or pin[0]
    ctx.runtime_model_reason = pin[1]


# Bounds the stdout lines kept for a failure's detail, so a runaway turn that never reports a result costs no memory.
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

    Fails the way ``LLMProvider.invoke()`` does: ``LLMTimeoutError`` on a timeout, another classified ``LLMError``
    otherwise, also for a terminal result that reports a failed turn. Every exit from the wait stops the spawned process
    first: a raise out of a parser would otherwise leave the agent editing the worktree with nobody left to kill it.

    *ctx* gets the "content" events as they arrive, so the dashboard's run log is not silent until the step ends. *pin*,
    *route_honoured* and *task_type* bill a failed turn into the same CostRecord bucket as its successful one.

    *check_wait_dir* is where the agent's own full check announces that it waits for the machine-wide turn: that time
    counts against neither *timeout* nor the step's deadline.
    """
    # Marks the agent as an autonomous pipeline dispatch, which lets its full-check instruction reuse an identical check
    # of this cycle (sova.core.check_cache.should_skip()). Its own `make check` gets the pytest worker cap the same way.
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
                # Persisted at thread.started, so a run killed before turn.completed can still recover this spawn's
                # spend from its rollout file (docs/architecture/codex-recovered-spend.md). Never awaited here: a write
                # waiting on the database lock must not stop stdout being read. The engine waits for it before the step
                # records its spend.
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
                # A spawn that runs several turns reports each turn's own usage, not a cumulative total, so overwriting
                # would drop every earlier turn's spend.
                result = accumulate_llm_result(result, event.result)
                continue
            # A decoded agent event is the agent's own output, not the CLI's error: classify_error() would take a word
            # in it ("rate_limit") for the failure's category. A progress line is the CLI's own note (a Codex reconnect)
            # and stays, since it explains a stream that ended without a result.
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
            # Not asyncio.gather(): when one drain task raises, a TaskGroup cancels the other and waits for it, where
            # gather() leaves it running.
            async with asyncio.TaskGroup() as tg:
                tg.create_task(_drain_stdout())
                tg.create_task(_drain_stderr())
            await proc.wait()
    except TimeoutError as exc:
        await _stop_quietly(proc, runtime, cause="agent_dispatch_timeout")
        # The CLI was stopped before its "result" event, so its own cost figure never arrives. What the stream already
        # reported is billed as an estimate, or a timed-out attempt would read as free and stay invisible to
        # agent.max_budget (#1735). Left alone once a result did arrive (a Codex turn that completed and then lingered
        # is recovered from its rollout file).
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
        # Unwrapped, so classify_error() reads the drain task's own message and not ExceptionGroup's generic one.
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

    # A Codex turn succeeded only when it completed and its process then exited cleanly: an ``error`` event classed as a
    # reconnect note never ends a turn, so only the exit code catches a CLI that failed after reporting it. Only a code
    # the CLI chose (positive) fails the turn: a signal is a stop from outside, often of a process that lingered after
    # its turn was billed, and failing that turn would pay for it again. No final message is required either: the work
    # is the changed tree, which the step's gate checks.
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
        # Stdout first: the CLI writes its real error there, while stderr often carries only an incidental warning (see
        # extract_claude_cli_failure_detail()).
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

    The agent spent real money before it failed (run #998 fixed all four findings, then ended in an error turn), so
    dropping it would falsify the run's and the issue's budget caps. A failed turn with no pin on a runtime that honours
    the model goes to the provider's share, never to the runtime's.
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

    Shielded and bounded: it runs inside a task that may already be cancelling, and a second cancellation (the
    ``sova run`` SIGTERM handler's grace timer) would interrupt the kill before a signal is sent. The agent has its own
    session, so it would survive this process and keep editing the worktree. A failed or timed-out stop is logged; a
    ``CancelledError`` of this function's own await is re-raised, so an outer cancellation is never absorbed.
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
    """Run a slash command, through AgentRuntime when *step* needs tools, else through the configured LLMProvider.

    *ctx* feeds the agent's output into the run log while it works, and carries the role's model pin and the billing of
    a failed or timed-out attempt: without it the command still runs, but none of these apply.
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
    # The pin first: a role-level runtime pin outranks a task-type route, so when one applies the compatibility check
    # must not warn about a route that decides nothing.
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

    ``dispatch_command()``'s sibling for a step that assembles its own prompt, such as ``DevelopStep``'s fix loop. See
    there for *ctx*.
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

    ``dispatch_prompt()``'s tool path, callable directly: by conflict resolution (``sova/git/rebase.py``), and by
    ``ResearchStep`` when the configured ``LLMProvider`` is text-only. *read_only* makes the runtime deny writes (for
    Codex, network too) to the whole process tree. *run_config* is the run's own config, from a caller with no *ctx*.
    *renders* is False for a worktree SOVA must not run ``render_cmd`` in after the call.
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
