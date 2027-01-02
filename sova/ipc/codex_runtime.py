"""Codex agent runtime: the Codex CLI backend for the AgentRuntime ABC.

``sova.ipc.runtime`` resolves ``CodexRuntime`` lazily inside ``create_runtime()``: importing this module from there at
module level would be a cycle.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from sova.config.models import CodexConfig, ProjectConfig
from sova.ipc.codex import CodexStreamParser
from sova.ipc.control import AgentProcess, FileAgentProcess
from sova.ipc.runtime import (
    _HEADLESS_PREAMBLE_CORE,
    _HEADLESS_PREAMBLE_EXECUTE_SUFFIX,
    _VERSION_CHECK_TIMEOUT,
    CONVERSATION_MCP_SERVER,
    AgentRuntime,
    ConversationTurnUnsupportedError,
    StreamParser,
    _check_cli_available,
    _inject_agent_marker,
    _spawn_agent_process,
)
from sova.llm.egress import scan_and_redact
from sova.llm.errors import BillingError, ConfigurationError
from sova.llm.models import CostSource, StreamEvent, load_litellm_price_table
from sova.utils.env import (
    ANTHROPIC_CREDENTIAL_VARS,
    ORCHESTRATOR_ONLY_VARS,
)
from sova.utils.file_lock import LockTimeoutError, file_lock
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run

# Same component as before the move out of sova.ipc.runtime, so log filters keep matching Codex events.
log = get_logger(component="ipc.runtime")

# Codex gets the provider-neutral core only, no Claude-specific tail. See CodexRuntime.transform_prompt().
_HEADLESS_PREAMBLE_CODEX = _HEADLESS_PREAMBLE_CORE + _HEADLESS_PREAMBLE_EXECUTE_SUFFIX

# codex login status is a local keychain/credential-store read, matching the
# rationale for _AUTH_CHECK_TIMEOUT in the Claude Code provider.
_CODEX_AUTH_PROBE_TIMEOUT = _VERSION_CHECK_TIMEOUT

_AUTH_UNKNOWN_DETAIL = "auth state unknown"


def _resolve_codex_api_key(env: Mapping[str, str] | None = None) -> str | None:
    """Read ``CODEX_API_KEY`` from ``env``, the caller's curated child environment, else from the process environment.

    A per-project key in ``env`` must not be silently replaced by the server's own. A blank value counts as absent.
    """
    source = os.environ if env is None else env
    value = source.get("CODEX_API_KEY", "").strip()
    return value or None


def _api_key_login_marker() -> Path:
    """The file recording that SOVA logged the Codex CLI in with an API key, so every project's spend is metered.

    Machine-wide like the login itself, and one per ``CODEX_HOME``, which has its own login.
    """
    # Resolved, so a trailing slash, a symlink or a relative spelling names the same record.
    codex_home = os.path.realpath(os.path.expanduser(os.environ.get("CODEX_HOME") or str(Path.home() / ".codex")))
    digest = hashlib.sha256(codex_home.encode("utf-8")).hexdigest()[:12]
    return Path.home() / ".config" / "sova" / f"codex-api-key-login-{digest}"


def _api_key_login_recorded() -> bool:
    """Whether the API-key login record exists. One that cannot be checked counts, so spend is never hidden."""
    try:
        # stat(), not exists(): Python 3.14's exists() answers False for a permission error.
        _api_key_login_marker().stat()
    except FileNotFoundError:
        return False
    except OSError:
        log.warning("codex.login_record_unreadable", exc_info=True)
    return True


# Longer than a login plus its status probe, so a waiter outlasts one healthy holder.
_CODEX_LOGIN_LOCK_TIMEOUT = 60.0


def _api_key_login_lock() -> AbstractAsyncContextManager[None]:
    """Serializes every change to the login record with the CLI login or status it reflects, per ``CODEX_HOME``."""
    return file_lock(_api_key_login_marker().with_suffix(".lock"), timeout=_CODEX_LOGIN_LOCK_TIMEOUT)


def _resolve_codex_cost_source(billing_mode: str = "unknown") -> CostSource:
    """Whether a Codex spawn is subscription-backed or metered per token.

    Metered (``ESTIMATED``) unless *billing_mode* says "subscription": a missing ``CODEX_API_KEY`` is no evidence of
    one, since ``codex login --api-key`` stores a metered key this check cannot see, and its spend would read as free. A
    set ``CODEX_API_KEY`` or an API-key login SOVA made overrides the declaration.

    Reads the environment on every call instead of caching on ``self``: ``CodexRuntime`` is a singleton, and one spawn's
    auth mode must not leak into another's.

    Known limitation: it reads the server's own environment, not the child environment a caller passed to
    ``spawn(env=...)``, which ``create_stream_parser()`` cannot see. The two agree for every caller today; one with a
    per-project ``CODEX_API_KEY`` would need a per-spawn context in the ABC.
    """
    if _resolve_codex_api_key() is not None or billing_mode != "subscription":
        return CostSource.ESTIMATED
    # An API-key login SOVA made since then (#1733) overrides the declaration: that login is metered.
    return CostSource.ESTIMATED if _api_key_login_recorded() else CostSource.SUBSCRIPTION


def exhausted_budget_hint() -> str:
    """Why Codex spend counted against an exhausted budget, and the fix that applies (issue #1394).

    A set ``CODEX_API_KEY`` always bills metered and wins over ``codex.billing_mode``, so the subscription advice
    would change nothing there and is left out.
    """
    if _resolve_codex_api_key() is not None:
        return "Codex spend on the metered CODEX_API_KEY counts toward it as an estimate"
    if _api_key_login_recorded():
        return (
            "the Codex CLI is logged in with a metered API key, so its spend counts toward it as an estimate; to use "
            'a ChatGPT subscription, run codex login and set codex.billing_mode = "subscription"'
        )
    return (
        "Codex spend counts toward it as an estimate unless codex.billing_mode is declared, so on a ChatGPT "
        'subscription set codex.billing_mode = "subscription"'
    )


def build_codex_parser(config: CodexConfig, *, max_content_chars: int | None = None) -> CodexStreamParser:
    """A ``CodexStreamParser`` for one spawn under *config*: its billing resolution and its configured model.

    Shared by ``CodexRuntime.create_stream_parser()`` and the reviewer's repo-context sub-call, which runs the CLI
    directly: both need the configured model as the fallback for a stream that names none, or a metered turn
    would resolve no price entry and record $0 ``UNKNOWN``.
    """
    if max_content_chars is None:
        return CodexStreamParser(cost_source=_resolve_codex_cost_source(config.billing_mode), model=config.model)
    return CodexStreamParser(
        max_content_chars=max_content_chars,
        cost_source=_resolve_codex_cost_source(config.billing_mode),
        model=config.model,
    )


# Whether the "billing mode undeclared, so estimated" notice was already logged in this process.
_UNDECLARED_BILLING_LOGGED = False


def _log_undeclared_billing_once(config: CodexConfig) -> None:
    """Warn once per process that an undeclared billing mode is now priced as metered (issue #1394).

    Before #1394 such a spawn counted $0; a ChatGPT-subscription user who never set ``codex.billing_mode`` now
    sees estimated dollars count toward ``agent.max_budget`` and the per-issue budget, so the change is named once.
    """
    global _UNDECLARED_BILLING_LOGGED
    if _UNDECLARED_BILLING_LOGGED or config.billing_mode != "unknown" or _resolve_codex_api_key() is not None:
        return
    _UNDECLARED_BILLING_LOGGED = True
    log.warning(
        "codex.billing_mode_undeclared",
        hint="codex.billing_mode is unknown, so this Codex session's cost is estimated from its tokens and counts "
        "toward agent.max_budget and the per-issue budget; on a ChatGPT subscription, set "
        'codex.billing_mode = "subscription"',
    )


async def warm_codex_pricing(config: CodexConfig) -> None:
    """Load LiteLLM's price table in a worker thread when a spawn under *config* is metered.

    The stream parser prices each metered turn synchronously on the event loop, and LiteLLM's first import takes
    seconds (and may fetch the remote cost map); warming it here keeps that off the loop. A no-op otherwise. Also
    names, once per process, an undeclared billing mode being priced as metered.
    """
    if config.billing_mode == "subscription" and _resolve_codex_api_key() is None:
        await _forget_replaced_api_key_login()
    if _resolve_codex_cost_source(config.billing_mode) is CostSource.ESTIMATED:
        _log_undeclared_billing_once(config)
        await asyncio.to_thread(load_litellm_price_table)


def _codex_exec_args(prompt: str | None, *, model: str | None, sandbox: str, network_access: bool = False) -> list[str]:
    """Build the ``codex exec --json --sandbox ... [--model M] [-- PROMPT]`` argv.

    Shared by ``CodexRuntime.spawn()`` and ``ReviewerRole._gather_repo_context()``, so the two cannot diverge.
    ``prompt`` goes on argv as given, without ``transform_prompt()``: the reviewer's sub-call deliberately skips the
    headless preamble. ``None`` omits it, for a caller that delivers it on stdin.

    ``"--"`` always precedes the prompt, or one starting with ``"-"`` would be read as an option. ``network_access``
    keeps the workspace-write sandbox and is refused for any other.
    """
    args: list[str] = ["codex", "exec", "--json", "--sandbox", sandbox]
    if network_access:
        if sandbox != "workspace-write":
            raise ConfigurationError("Codex network commands require the workspace-write sandbox")
        args.extend(["--config", "sandbox_workspace_write.network_access=true"])
    if model:
        args.extend(["--model", model])
    if prompt is not None:
        args.extend(["--", prompt])
    return args


def _codex_extra_env(env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """Build the ``extra_env`` override that re-admits ``CODEX_API_KEY``, which ``SCRUBBED_VARS`` strips by default.

    For a ``codex exec`` child and for the reviewer's own ``sova run`` process (``review.repo_context_agent``). It never
    reaches a Claude Code or Aider child: that reviewer process scrubs again at its own spawn boundary.
    """
    api_key = _resolve_codex_api_key(env)
    return {"CODEX_API_KEY": api_key} if api_key else None


async def _probe_codex_auth() -> str | None:
    """Run ``codex login status`` once and return its combined output, or ``None`` when it could not run.

    A local credential read, never a billable call, in the environment a real Codex spawn would see. Neither the output
    nor the exit code has a documented contract, so the raw text goes to the caller.
    """
    probe_env = _inject_agent_marker(None, extra_scrub=ANTHROPIC_CREDENTIAL_VARS, extra_env=_codex_extra_env())
    try:
        result = await run("codex", "login", "status", env=probe_env, timeout=_CODEX_AUTH_PROBE_TIMEOUT)
    except OSError:
        log.debug("codex.auth_probe_failed", exc_info=True)
        return None
    if result.timed_out:
        return None
    return f"{result.stdout}\n{result.stderr}".strip()


_CODEX_CHATGPT_LOGIN_RE = re.compile(r"^\s*logged in\b.*\bchatgpt\b", re.MULTILINE | re.IGNORECASE)


async def _forget_replaced_api_key_login() -> None:
    """Drop the API-key login record once the CLI reports a ChatGPT login: the operator ran ``codex login`` since.

    Any other answer keeps the record, so an unreadable status counts spend rather than hiding it.
    """
    if not _api_key_login_recorded():
        return
    marker = _api_key_login_marker()
    try:
        async with _api_key_login_lock():
            if _CODEX_CHATGPT_LOGIN_RE.search(await _probe_codex_auth() or ""):
                marker.unlink(missing_ok=True)
    except OSError:
        log.warning("codex.login_record_not_removed", path=str(marker), exc_info=True)


# `codex login --with-api-key` only stores the key; the margin covers a keychain that asks to be unlocked.
_CODEX_LOGIN_TIMEOUT = 30.0
_MAX_LOGIN_DETAIL_CHARS = 200
_LOGIN_FAILED_EVENT = "codex.login_failed"
# Shortest piece of a key treated as an echo of it: a CLI may print a masked form such as "sk-p****wxyz".
_KEY_ECHO_CHARS = 4


@dataclass(frozen=True)
class CodexLoginResult:
    """Outcome of storing an API key in the Codex CLI. ``detail`` never holds any part of the key."""

    status: Literal["updated", "skipped", "failed"]
    detail: str = ""


def _redact_key_echo(text: str, api_key: str) -> str:
    """Drop every word of *text* sharing a run of ``_KEY_ECHO_CHARS`` characters with *api_key*, then other secrets."""
    pieces = {api_key[i : i + _KEY_ECHO_CHARS] for i in range(max(1, len(api_key) - _KEY_ECHO_CHARS + 1))}
    words = ("[REDACTED]" if any(piece in word for piece in pieces) else word for word in text.split())
    return scan_and_redact(" ".join(words)).redacted_text


async def _run_api_key_login(api_key: str) -> ShellResult | None:
    """Run ``codex login --with-api-key`` with the key on stdin; None when the CLI could not be started."""
    env = _inject_agent_marker(None, extra_scrub=ANTHROPIC_CREDENTIAL_VARS)
    try:
        return await run(
            "codex",
            "login",
            "--with-api-key",
            env=env,
            timeout=_CODEX_LOGIN_TIMEOUT,
            stdin=api_key,
            log_stderr=False,
        )
    except OSError:
        log.warning(_LOGIN_FAILED_EVENT, reason="spawn", exc_info=True)
        return None


async def login_codex_with_api_key(api_key: str) -> CodexLoginResult:
    """Replace the Codex CLI's stored login with *api_key*, through ``codex login --with-api-key``.

    The key goes to the child on stdin only, never in argv or its environment. Never raises: the caller has already
    saved the key for SOVA, and reports a failure here without undoing that.

    The login makes every project's Codex spend metered, so it is recorded first (``_api_key_login_marker()``) and
    not attempted when it cannot be. A timed-out attempt keeps the record: it may have replaced the login.
    """
    if shutil.which("codex") is None:
        return CodexLoginResult("skipped", "the Codex CLI is not installed")
    marker = _api_key_login_marker()
    try:
        async with _api_key_login_lock():
            already_recorded = _api_key_login_recorded()
            marker.touch()
            return await _login_and_settle_record(api_key, marker, already_recorded)
    except LockTimeoutError:
        log.warning(_LOGIN_FAILED_EVENT, reason="lock", exc_info=True)
        return CodexLoginResult("failed", "another Codex login may still be running; try again")
    except OSError:
        log.warning(_LOGIN_FAILED_EVENT, reason="record", path=str(marker), exc_info=True)
        return CodexLoginResult("failed", f"the metered login could not be recorded in {marker.parent}")


async def _login_and_settle_record(api_key: str, marker: Path, already_recorded: bool) -> CodexLoginResult:
    """Run the login, dropping the record this attempt made when it cannot have replaced the CLI's login."""
    result = await _run_api_key_login(api_key)
    if result is not None and result.success:
        log.info("codex.login_updated")
        return CodexLoginResult("updated")
    if not already_recorded and (result is None or not result.timed_out):
        with contextlib.suppress(OSError):  # a leftover record is dropped once the CLI reports a ChatGPT login
            marker.unlink(missing_ok=True)
    if result is None:
        return CodexLoginResult("failed", "the Codex CLI could not be started")
    detail = _redact_key_echo(result.stderr.strip() or result.stdout.strip(), api_key)[:_MAX_LOGIN_DETAIL_CHARS]
    detail = detail or f"exit code {result.returncode}"
    log.warning(_LOGIN_FAILED_EVENT, reason="exit", returncode=result.returncode, detail=detail)
    return CodexLoginResult("failed", detail)


_CODEX_STDIN_PROBE_TIMEOUT = _VERSION_CHECK_TIMEOUT

# Codex's system and managed configuration layers: `--ignore-user-config` skips only $CODEX_HOME/config.toml, and
# the layers merge, so an MCP server defined here would sit beside the one a conversation turn passes.
CODEX_SYSTEM_CONFIG_FILES = (Path("/etc/codex/config.toml"), Path("/etc/codex/managed_config.toml"))


def codex_project_config_files(cwd: str | Path) -> list[Path]:
    """The project-scoped ``.codex/config.toml`` candidates Codex merges for a run in *cwd*: *cwd* and each parent."""
    start = Path(cwd).resolve()
    return [directory / ".codex" / "config.toml" for directory in (start, *start.parents)]


def codex_system_mcp_files(files: Iterable[Path] = CODEX_SYSTEM_CONFIG_FILES) -> list[str]:
    """The Codex config files that define MCP servers. An unreadable one is listed too: it fails closed."""
    found: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            found.append(str(path))
            continue
        if data.get("mcp_servers"):
            found.append(str(path))
    return found


# Next to "stdin" in one clause, these mean it is not supported ("PROMPT is not read from stdin"). Checked per clause,
# so an unrelated "not" elsewhere in --help does not count.
_STDIN_NEGATION_MARKERS = (
    "not ",
    "cannot",
    "can't",
    "no stdin",
    "unsupported",
    "doesn't",
    "does not",
    "won't",
    "never",
)

# How clap names the PROMPT positional on its definition line. Required, not just the word "stdin", so another option's
# mention of stdin is not read as PROMPT's.
_PROMPT_ARG_MARKERS = ("<prompt>", "[prompt]")


class CodexStdinProbeAmbiguousError(RuntimeError):
    """``codex exec --help`` succeeded, but no PROMPT argument line was found in it.

    A probe that could not run falls back to argv. Here the CLI changed its ``--help``, so neither answer is known, and
    falling back would silently reopen the argv-visibility hazard for every later spawn: fail loudly instead.
    """


def _prompt_argument_blocks(lines: list[str]) -> Iterator[str]:
    """Yield every PROMPT argument block: its definition line plus wrapped continuation lines.

    clap wraps a long description onto more deeply indented lines, so the "stdin" mention is often not on the marker
    line itself. The usage line carries a ``[prompt]`` marker too but describes nothing, so it is skipped. Yields
    nothing when no line carries a marker.
    """
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("usage:"):
            continue
        # At the start of the line only: in another option's definition ("--template <PROMPT>") the marker would let
        # that option's description stand in for PROMPT's own.
        if not any(stripped.startswith(marker) for marker in _PROMPT_ARG_MARKERS):
            continue
        indent = len(line) - len(line.lstrip())
        block = [line]
        for cont in lines[idx + 1 :]:
            if not cont.strip():
                break
            cont_indent = len(cont) - len(cont.lstrip())
            if cont_indent <= indent:
                break
            block.append(cont)
        yield "\n".join(block)


async def _probe_codex_stdin_prompt_support() -> bool:
    """Check whether the installed Codex CLI documents a stdin-delivered prompt, from ``codex exec --help``.

    Never guesses from a version number, which would go wrong on a later release. A probe that could not run answers
    False: without stdin support the child would hang on a terminal read, which is worse than a prompt visible on argv.
    Only PROMPT's own description counts, and a negated mention of stdin is a confirmed no. Real output without any
    PROMPT line raises ``CodexStdinProbeAmbiguousError`` (docs/architecture/openai-key-scrubbing.md).
    """
    probe_env = _inject_agent_marker(None, extra_scrub=ANTHROPIC_CREDENTIAL_VARS)
    try:
        result = await run("codex", "exec", "--help", env=probe_env, timeout=_CODEX_STDIN_PROBE_TIMEOUT)
    except OSError:
        log.debug("codex.stdin_probe_failed", exc_info=True)
        return False

    if result.timed_out or not result.success:
        return False

    lines = result.stdout.lower().splitlines()
    found_any = False
    for block in _prompt_argument_blocks(lines):
        found_any = True
        # Per clause: in "if not provided as an argument, read from stdin" the "not" has nothing to do with stdin. The
        # block's lines are joined first, so a sentence wrapped between "not read" and "from stdin" stays one clause.
        joined = " ".join(block.splitlines())
        for clause in re.split(r"[.,]", joined):
            if "stdin" in clause and not any(marker in clause for marker in _STDIN_NEGATION_MARKERS):
                return True

    if not found_any:
        raise CodexStdinProbeAmbiguousError(
            "codex exec --help did not contain a recognizable PROMPT argument line; "
            "cannot confirm stdin prompt delivery support"
        )
    return False


# The positive status is also a line of its own: a mid-line mention ("Error: No API key configured") is not one.
_CODEX_API_KEY_CONFIGURED_RE = re.compile(r"^\s*api key configured\b", re.MULTILINE)
_CODEX_NO_API_KEY_RE = re.compile(r"^\s*(?:no api key(?: configured)?|api key not configured)\b", re.MULTILINE)


def _interpret_codex_auth_probe(text: str | None) -> tuple[bool | None, str]:
    """Interpret ``codex login status`` output as ``(authenticated, detail)``.

    ``None`` when it cannot be read with confidence (another CLI build, a probe that never ran). Callers fail open then:
    a CLI variation must never block agent spawning. The output has no documented format, so JSON is tried first, then
    the text is scanned.
    """
    if not text:
        return None, _AUTH_UNKNOWN_DETAIL

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        for key in ("loggedIn", "logged_in", "authenticated"):
            # Strict identity, not truthiness: a null or string value is a
            # shape this code does not understand, and must fall through to
            # "unknown" (fail open) rather than be read as a definite logout.
            if data.get(key) is True:
                return True, "authenticated"
            if data.get(key) is False:
                return False, "not authenticated (run: codex login)"
        # A dict this code could not read is unknown, full stop. Falling back
        # to the phrase scan here would scan the JSON source itself, where a
        # key name ("authenticated") matches regardless of its value.
        return None, _AUTH_UNKNOWN_DETAIL

    lowered = text.lower()
    negatives = ("not logged in", "not authenticated", "logged out", "no credentials")
    # codex-cli's "No API key configured" is a status line of its own. Anchored to the line start,
    # a ChatGPT login whose status mentions an API key, or "proxy not configured", is not a logout.
    if any(phrase in lowered for phrase in negatives) or _CODEX_NO_API_KEY_RE.search(lowered):
        return False, "not authenticated (run: codex login)"
    # codex-cli 0.166 replaced "Logged in using an API key" with "API key configured",
    # adding that the key itself is only checked on the first request.
    if _CODEX_API_KEY_CONFIGURED_RE.search(lowered):
        return True, "API key configured"
    if any(phrase in lowered for phrase in ("logged in", "authenticated")):
        return True, "authenticated"

    return None, _AUTH_UNKNOWN_DETAIL


def _toml_string(value: str) -> str:
    """*value* as a TOML basic string: quotes, backslashes and control characters escaped, everything else literal.

    ``json.dumps()`` is not TOML: it writes a character outside the Basic Multilingual Plane as a surrogate pair
    (two ``\\u`` escapes), which TOML rejects, so a checkout path holding one would break the whole override.
    """
    out = []
    for char in value:
        if char in ('"', "\\"):
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


class CodexRuntime(AgentRuntime):
    """Runtime that spawns Codex CLI (https://developers.openai.com/codex/) processes through ``codex exec``.

    Credentials: Codex keeps its own login (``codex login``), which SOVA never reads or copies. A ``CODEX_API_KEY`` in
    SOVA's environment goes only to the Codex child that needs it (``_codex_extra_env()``).

    Prompt: on stdin when the installed CLI documents that (``_resolve_stdin_capable()``), else on argv, where ``ps``
    and ``pkill -f`` see it. So the preamble never spells out a ``sova run N`` example, and SOVA processes must never be
    reaped by matching prompt text.

    Model and sandbox come from ``CodexConfig``: the ``model`` passed to ``spawn()`` is a Claude id and is never
    forwarded. ``read_only=True`` overrides ``codex.sandbox`` for that one call.

    ``parse_output()`` uses one stateful parser held on this singleton, so it serves a single stream only;
    ``create_stream_parser()`` gives each spawned process its own (see ``sova/ipc/codex.py``).
    """

    def __init__(self, config: CodexConfig | None = None) -> None:
        super().__init__()
        self._config = config if config is not None else CodexConfig()
        # For parse_output() only. Its cost source is resolved once, so a later CODEX_API_KEY or codex.billing_mode
        # change is not seen here; every real spawn gets a fresh create_stream_parser().
        self._parser = CodexStreamParser(
            model=self._config.model,
            cost_source=_resolve_codex_cost_source(self._config.billing_mode),
        )
        # None until the first spawn probes. An ambiguous outcome is cached too, as the exception instance: an
        # unreadable --help costs one subprocess per instance, not one per spawn.
        self._stdin_capable: bool | CodexStdinProbeAmbiguousError | None = None
        # Without it, concurrent first spawns would each probe and the last result would win, possibly replacing an
        # ambiguous outcome with a plain False.
        self._stdin_capable_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "codex"

    @property
    def enforces_read_only(self) -> bool:
        return True

    @property
    def honours_model_override(self) -> bool:
        return False

    def transform_prompt(self, prompt: str) -> str:
        """Prepend the provider-neutral headless guardrail preamble.

        See ``_HEADLESS_PREAMBLE_CODEX`` and the class docstring above for
        why this is a subset of Claude Code's ``_HEADLESS_PREAMBLE`` rather
        than the same text.
        """
        return _HEADLESS_PREAMBLE_CODEX + prompt

    async def _resolve_stdin_capable(self) -> bool:
        """Whether the installed Codex CLI supports a stdin-delivered prompt, probed once per instance.

        A cached ``CodexStdinProbeAmbiguousError`` is raised again on every call.
        """
        if self._stdin_capable is None:
            async with self._stdin_capable_lock:
                if self._stdin_capable is None:
                    try:
                        self._stdin_capable = await _probe_codex_stdin_prompt_support()
                    except CodexStdinProbeAmbiguousError as exc:
                        self._stdin_capable = exc
        if isinstance(self._stdin_capable, CodexStdinProbeAmbiguousError):
            raise self._stdin_capable
        return self._stdin_capable

    async def spawn(
        self,
        prompt: str,
        cwd: str | Path,
        *,
        env: dict[str, str] | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        max_budget_usd: Decimal | None = None,
        output_dir: Path | None = None,
        run_label: str | None = None,
        read_only: bool = False,
        network_access: bool = False,
        config: ProjectConfig | None = None,
        pipeline_step: bool = False,
        sandboxable: bool = False,
    ) -> AgentProcess | FileAgentProcess:
        if fallback_model is not None:
            log.warning(
                "codex.fallback_model_not_supported",
                fallback_model=fallback_model,
                hint="Codex CLI does not support a fallback model; the input is ignored",
            )

        if max_budget_usd is not None:
            if not self._config.allow_unenforced_budget:
                # A configuration fault, not a billing one: no fallback model changes it, and workflow.py's
                # is_billing_failure would walk the whole chain. "sova_configuration_error" is one of
                # sova.llm.errors._CONFIGURATION_PATTERNS, scanned before the billing patterns; keep that token if this
                # message is reworded.
                raise ConfigurationError(
                    f"sova_configuration_error: Codex CLI cannot enforce a budget cap "
                    f"(requested ${max_budget_usd}); set codex.allow_unenforced_budget = true "
                    "to spawn anyway with cost unbounded"
                )
            if max_budget_usd <= 0:
                # The opt-in lets one spawn overrun what is left, never spawn once nothing is left: a retrying step
                # would keep launching metered spawns past the budget. agent_dispatch._raise_if_budget_cap_unsupported()
                # refuses this on the step path; this covers a direct caller too.
                raise BillingError(
                    f"Remaining budget ${max_budget_usd} is exhausted and the Codex CLI cannot enforce a budget cap; "
                    f"{exhausted_budget_hint()}"
                )
            log.warning(
                "codex.budget_not_enforced",
                budget=str(max_budget_usd),
                hint="Codex CLI does not support budget caps; this spawn's cost is not limited despite "
                "codex.allow_unenforced_budget being set (its estimated cost is checked between steps)",
            )

        await warm_codex_pricing(self._config)

        sandbox = "read-only" if read_only else self._config.sandbox
        codex_model = self._config.model
        transformed_prompt = self.transform_prompt(prompt)

        stdin_capable = await self._resolve_stdin_capable()
        stdin_payload: str | None = None
        if stdin_capable:
            # No PROMPT positional at all: the probe confirmed this CLI reads
            # it from stdin when omitted, so the prompt never touches argv.
            args = _codex_exec_args(None, model=codex_model, sandbox=sandbox, network_access=network_access)
            stdin_payload = transformed_prompt
        else:
            args = _codex_exec_args(
                transformed_prompt, model=codex_model, sandbox=sandbox, network_access=network_access
            )

        log.info(
            "codex.spawn",
            cwd=str(cwd),
            model=codex_model,
            prompt_len=len(transformed_prompt),
            read_only=read_only,
            sandbox=sandbox,
            network_access=network_access,
            prompt_delivery="stdin" if stdin_capable else "argv",
        )

        return await _spawn_agent_process(
            args,
            cwd,
            env,
            output_dir,
            run_label,
            extra_scrub=ANTHROPIC_CREDENTIAL_VARS | ORCHESTRATOR_ONLY_VARS,
            extra_env=_codex_extra_env(env),
            stdin_payload=stdin_payload,
        )

    async def spawn_conversation_turn(
        self,
        prompt: str,
        cwd: str | Path,
        *,
        mcp_command: list[str],
        env: dict[str, str] | None = None,
        model: str | None = None,
        max_budget_usd: Decimal | None = None,
        resume_session: str | None = None,
    ) -> AgentProcess | FileAgentProcess:
        """A conversation turn in Codex's read-only sandbox, with the read-only SOVA MCP server as its tool source.

        Never resumes: ``codex exec resume`` takes no ``--sandbox`` flag, so the caller replays the transcript. Codex
        cannot enforce a budget cap, so *max_budget_usd* is not forwarded; the model comes from ``codex.model``.

        An MCP server runs outside the sandbox, so none from the operator's own config may load.
        ``--ignore-user-config`` skips ``$CODEX_HOME/config.toml`` (a ``--config mcp_servers=...`` override alone is
        merged into that table, so the operator's servers would survive it), and ``--ignore-rules`` skips the execpolicy
        rules. The system (``/etc/codex``) and project (``.codex/config.toml``) layers merge in regardless, so a turn is
        refused while one of them defines an MCP server.

        The prompt (prior messages, tracker text) is never put on argv: without confirmed stdin delivery the turn fails.
        """
        # The system layers and the project layers (.codex/config.toml in the checkout and its parents) merge in
        # whatever --ignore-user-config says, so a turn is refused while any of them defines an MCP server.
        layer_files = [*CODEX_SYSTEM_CONFIG_FILES, *codex_project_config_files(cwd)]
        configured_mcp = await asyncio.to_thread(codex_system_mcp_files, layer_files)
        if configured_mcp:
            raise ConversationTurnUnsupportedError(
                f"A Codex configuration layer defines MCP servers ({', '.join(configured_mcp)}), which a read-only "
                "conversation turn cannot exclude"
            )
        if not await self._resolve_stdin_capable():
            # The probe cannot tell a CLI without stdin support from one whose --help timed out, so the verdict is
            # not kept: the next turn probes again instead of being refused for as long as this instance lives.
            self._stdin_capable = None
            raise ConversationTurnUnsupportedError(
                "This Codex CLI does not document reading the prompt from stdin, and a conversation turn never puts "
                "its prompt on the command line; upgrade the Codex CLI (npm install -g @openai/codex)"
            )
        args = _codex_exec_args(None, model=self._config.model, sandbox="read-only")
        # Right after the ``exec`` subcommand, wherever _codex_exec_args() puts it.
        exec_at = args.index("exec") + 1
        args[exec_at:exec_at] = ["--ignore-user-config", "--ignore-rules"]
        command = ", ".join(_toml_string(part) for part in mcp_command[1:])
        server = f"{{command = {_toml_string(mcp_command[0])}, args = [{command}]}}"
        args.extend(["--config", f"mcp_servers={{{CONVERSATION_MCP_SERVER} = {server}}}"])
        log.info("codex.spawn_conversation", cwd=str(cwd), model=self._config.model, sandbox="read-only")
        return await _spawn_agent_process(
            args,
            cwd,
            env,
            None,
            None,
            extra_scrub=ANTHROPIC_CREDENTIAL_VARS | ORCHESTRATOR_ONLY_VARS,
            extra_env=_codex_extra_env(env),
            stdin_payload=prompt,
        )

    def parse_output(self, line: str) -> StreamEvent | None:
        return self._parser.parse_line(line)

    def create_stream_parser(self) -> StreamParser:
        return build_codex_parser(self._config)

    def stream_reader_drain_timeout(self) -> float:
        return self._config.reader_drain_timeout

    async def check_available(self) -> tuple[bool, str]:
        available, version_detail = await _check_cli_available("codex", "npm install -g @openai/codex")
        if not available:
            return False, version_detail

        probe = await _probe_codex_auth()
        authenticated, auth_detail = _interpret_codex_auth_probe(probe)
        if _resolve_codex_api_key() is not None:
            auth_detail = f"{auth_detail}, CODEX_API_KEY set"

        if authenticated is False:
            return False, f"{version_detail} but {auth_detail}"
        return True, f"{version_detail} ({auth_detail})"

    async def _probe_models(self) -> list[str] | None:
        """The one configured Codex model, or ``[]`` when ``codex.model`` is empty.

        The CLI lists no models, and this runtime ignores a caller's override (``honours_model_override``), so it runs
        exactly this one. Empty means the CLI's own default, which SOVA cannot name.
        """
        model = self._config.model.strip()
        return [model] if model else []
