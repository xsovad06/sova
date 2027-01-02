"""Environment sanitization for LLM subprocesses and project check commands.

A third-party provider routing variable in the server's environment silently redirects every child away from
``llm.provider``. Only scrubbing where the child is spawned fixes that: an agent inherits from the server, not from the
user's shell profile (docs/architecture/subprocess-env-scrubbing.md).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from sova.utils.agent_leases import active_agent_count
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="utils.env")


# Select the orchestrator's own database. A project's checks, and a coding agent that runs them, must not inherit it:
# their own databases would turn into the orchestrator's. A nested `sova run` still needs it, so it is never in
# SCRUBBED_VARS. Of the agents only Codex loses it, a deliberate trade: it runs the suite itself, and in return its
# `sova config get` and `sova checks record` calls resolve the project's default database (docs/openai-only-runbook.md).
ORCHESTRATOR_ONLY_VARS: frozenset[str] = frozenset({"SOVA_DATABASE_URL"})


def scrub_orchestrator_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment minus ORCHESTRATOR_ONLY_VARS, and nothing else.

    A pure scrub: it never reads a config, so a git-only call (a rebase continue) that runs no
    project suite does not resolve settings from the ambient working directory.
    """
    source = os.environ if env is None else env
    return {key: value for key, value in source.items() if key not in ORCHESTRATOR_ONLY_VARS}


def scrub_check_env(
    env: Mapping[str, str] | None = None,
    *,
    config: ProjectConfig | None = None,
    project_dir: Path | None = None,
    quiet: bool = False,
    solo: bool = False,
) -> dict[str, str]:
    """Return scrub_orchestrator_env() plus the pytest worker cap, for a call that may run the project's suite.

    The cap is read from *config*, else the config of *project_dir*, else that of the current folder, which in a server
    may be another project: pass one wherever it is in hand. *quiet* logs the decision at DEBUG, for a git helper that
    only needs a hook capped. *solo* gives a check that holds the machine-wide turn (``sova.utils.check_turn``) the
    share of one running check.
    """
    return with_pytest_worker_cap(scrub_orchestrator_env(env), config, project_dir, quiet=quiet, solo=solo)


# pytest-xdist reads this for `-n auto`, which alone starts one worker per core for every concurrent check. Set in the
# environment of every check and agent, it caps the workers without touching the command, so `make check` stays the
# exact CI invocation (#1209) and CI, which never sets it, keeps every core.
PYTEST_WORKERS_ENV_KEY = "PYTEST_XDIST_AUTO_NUM_WORKERS"
# Exported beside PYTEST_WORKERS_ENV_KEY when SOVA sets it, so a nested SOVA process can tell what it inherited. CONFIG
# (`testing.check_workers`) holds for the subtree unless a nested project sets its own. COMPUTED was sized for the
# agents running when the process was spawned, so every check recomputes it. No marker: the operator's value.
WORKER_CAP_SOURCE_ENV_KEY = "SOVA_WORKER_CAP_SOURCE"
WORKER_CAP_SOURCE_CONFIG = "config"
WORKER_CAP_SOURCE_COMPUTED = "computed"


# Mirrors ProjectConfig.max_parallel_agents' default, for a config that cannot be loaded.
DEFAULT_MAX_PARALLEL_AGENTS = 2

MIN_PYTEST_WORKERS = 2

# Constants, not config: tuned after measurement, and `testing.check_workers` stays the one operator
# override. The reserve is memory left for the OS, the agents' own Claude processes and the dashboard;
# the estimate is one pytest-xdist worker's resident set under SOVA's own suite.
MEMORY_RESERVE_BYTES = 4 * 1024**3
WORKER_MEMORY_BYTES = 512 * 1024**2


def pytest_worker_count(check_workers: int, max_parallel_agents: int, *, cpu_count: int | None = None) -> int:
    """Workers for one check from static inputs: ``check_workers``, else the cores split by *max_parallel_agents*.

    The degraded mode of ``decide_pytest_workers()`` when the live agent count or the available memory
    cannot be read. At least 2.
    """
    if check_workers > 0:
        return check_workers
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(MIN_PYTEST_WORKERS, cpus // max(1, max_parallel_agents))


# The log event every worker-cap decision is reported under, whichever source decided it.
_WORKER_CAP_EVENT = "env.worker_cap"


def worker_shares(*, cpu_count: int, available_bytes: int, active_agents: int) -> tuple[int, int]:
    """The (cpu share, memory share) of workers one of *active_agents* agents may start.

    The memory share counts only what is left once ``MEMORY_RESERVE_BYTES`` is set aside, and is 0 below it.
    """
    active = max(1, active_agents)
    cpu_share = cpu_count // active
    mem_share = max(0, available_bytes - MEMORY_RESERVE_BYTES) // active // WORKER_MEMORY_BYTES
    return cpu_share, mem_share


def auto_workers(*, cpu_count: int, available_bytes: int, active_agents: int) -> int:
    """``max(2, min(cpu share, memory share))``: the workers one of *active_agents* agents may start."""
    cpu_share, mem_share = worker_shares(
        cpu_count=cpu_count, available_bytes=available_bytes, active_agents=active_agents
    )
    return max(MIN_PYTEST_WORKERS, min(cpu_share, mem_share))


def _log_cap(quiet: bool, **fields: object) -> None:
    """Log a worker-cap decision: INFO for a real check or agent spawn, DEBUG for a *quiet* git helper."""
    (log.debug if quiet else log.info)(_WORKER_CAP_EVENT, **fields)


def _auto_pytest_workers(max_parallel_agents: int, *, quiet: bool = False, solo: bool = False) -> int:
    """``max(2, min(cpu share, memory share))`` for the agents active now, or the static split when unreadable.

    With *solo* the divisor is 1: no other full check runs, so the leases of waiting agents do not count. Every decision
    is logged as ``env.worker_cap``, a degraded one with its reason.
    """
    cpus = os.cpu_count() or 1
    if solo:
        max_parallel_agents = 1
    try:
        active = 1 if solo else active_agent_count()
    except OSError as exc:
        return _degraded_workers(max_parallel_agents, f"leases unreadable: {exc}")
    try:
        available = int(psutil.virtual_memory().available)
    except Exception as exc:  # noqa: BLE001 (psutil raises OSError or its own errors and any means unknown)
        return _degraded_workers(max_parallel_agents, f"memory unreadable: {exc}")
    cpu_share, mem_share = worker_shares(cpu_count=cpus, available_bytes=available, active_agents=active)
    workers = auto_workers(cpu_count=cpus, available_bytes=available, active_agents=active)
    _log_cap(
        quiet,
        source="computed",
        workers=workers,
        cpu_cores=cpus,
        active_agents=active,
        solo=solo,
        available_mb=available // 1024**2,
        cpu_share=cpu_share,
        mem_share=mem_share,
        # The tighter share, and whether it was below the floor (so `workers` is the floor, not the share).
        limited_by="memory" if mem_share < cpu_share else "cpu",
        floor_applied=min(cpu_share, mem_share) < MIN_PYTEST_WORKERS,
    )
    return workers


def _degraded_workers(max_parallel_agents: int, reason: str) -> int:
    workers = pytest_worker_count(0, max_parallel_agents)
    log.warning(_WORKER_CAP_EVENT, source="fallback", workers=workers, reason=reason)
    return workers


def _cap_config(config: ProjectConfig | None, project_dir: Path | None) -> ProjectConfig | None:
    """*config*, else the config loaded for *project_dir* (cwd when None), else None when it cannot be loaded.

    A config that cannot be loaded degrades to the defaults (``testing.check_workers = 0``,
    ``max_parallel_agents = 2``) rather than failing the spawn, as configured_passthrough() does.
    """
    if config is not None:
        return config
    try:
        # Lazy on purpose: utils is the bottom layer, so this is a baselined upward edge (#1274 removes it)
        # and a module-level import would load the config stack with every `import sova.utils.env`.
        from sova.config.loader import load_config

        return load_config(project_dir)
    except Exception:  # noqa: BLE001 (config may fail for many reasons; the cap falls back to its defaults)
        log.debug("env.worker_cap_config_unavailable", exc_info=True)
        # Not ProjectConfig(): a bad SOVA_* override makes that constructor raise again.
        return None


def decide_pytest_workers(
    config: ProjectConfig | None = None,
    project_dir: Path | None = None,
    *,
    inherited: str | None = None,
    quiet: bool = False,
    solo: bool = False,
) -> tuple[int | str, str]:
    """The (workers, marker) for one check: ``testing.check_workers``, else *inherited*, else the machine split.

    Reads *config*, or the config loaded for *project_dir* (cwd when None). *inherited* is a value a parent SOVA process
    set from its config. *solo* sizes the split for one running check.
    """
    cfg = _cap_config(config, project_dir)
    if cfg is not None and cfg.testing.check_workers > 0:
        _log_cap(quiet, source="config", workers=cfg.testing.check_workers)
        return cfg.testing.check_workers, WORKER_CAP_SOURCE_CONFIG
    if inherited is not None:
        _log_cap(quiet, source="inherited", workers=inherited)
        return inherited, WORKER_CAP_SOURCE_CONFIG
    max_parallel = cfg.max_parallel_agents if cfg is not None else DEFAULT_MAX_PARALLEL_AGENTS
    return _auto_pytest_workers(max_parallel, quiet=quiet, solo=solo), WORKER_CAP_SOURCE_COMPUTED


def with_pytest_worker_cap(
    env: dict[str, str],
    config: ProjectConfig | None = None,
    project_dir: Path | None = None,
    *,
    quiet: bool = False,
    solo: bool = False,
) -> dict[str, str]:
    """Set PYTEST_WORKERS_ENV_KEY in *env* (in place, and returned) unless the operator already set it.

    A blank value counts as unset, as in pytest-xdist. What an inherited value is worth depends on its marker (see
    WORKER_CAP_SOURCE_ENV_KEY).
    """
    existing = env.get(PYTEST_WORKERS_ENV_KEY, "").strip()
    marker = env.get(WORKER_CAP_SOURCE_ENV_KEY)
    if existing and marker not in (WORKER_CAP_SOURCE_CONFIG, WORKER_CAP_SOURCE_COMPUTED):
        _log_cap(quiet, source="operator", workers=existing)
        return env
    inherited = existing if existing and marker == WORKER_CAP_SOURCE_CONFIG else None
    workers, source = decide_pytest_workers(config, project_dir, inherited=inherited, quiet=quiet, solo=solo)
    env[PYTEST_WORKERS_ENV_KEY] = str(workers)
    env[WORKER_CAP_SOURCE_ENV_KEY] = source
    return env


# Third-party provider routing and model pinning. SOVA owns both, so inheriting one of these is always a
# misconfiguration: the Claude CLI would talk to Vertex AI or Bedrock whatever SOVA configured.
PROVIDER_ROUTING_VARS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "AWS_BEARER_TOKEN_BEDROCK",
        "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
        "CLAUDE_CODE_SKIP_VERTEX_AUTH",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLOUD_ML_REGION",
    }
)

# Identity of an enclosing interactive Claude Code session. These leak in when
# the SOVA server is started from inside a Claude Code session; a spawned agent
# that inherits them reports as, and can talk to, the parent session.
PARENT_SESSION_VARS: frozenset[str] = frozenset(
    {
        "CLAUDECODE",
        "CLAUDE_AGENT_SDK_VERSION",
        "CLAUDE_CODE_CHILD_SESSION",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_EXECPATH",
        "CLAUDE_CODE_MESSAGING_SOCKET",
        "CLAUDE_CODE_MESSAGING_TOKEN",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_SSE_PORT",
    }
)

# The server's own service-manager environment. An agent that inherits it and starts a nested ``sova server`` would
# believe it runs under the service: it would leave its agents running at shutdown, take over SIGHUP, reopen the outer
# server's log files, and send READY=1 to the outer unit. Keep in sync with the names read in
# ``sova/scheduler/service.py``.
SERVICE_MANAGER_VARS: frozenset[str] = frozenset(
    {
        "NOTIFY_SOCKET",
        "WATCHDOG_USEC",
        "WATCHDOG_PID",
        "SOVA_SERVER_LOG",
        "SOVA_SERVER_ERR_LOG",
    }
)

# Scrubbed from every spawned child. CodexRuntime re-injects it for its own spawn; agent.env_passthrough is no way to do
# that, since it is global and would hand the key to Claude Code and Aider children too
# (docs/architecture/codex-credential-ownership.md).
CODEX_CREDENTIAL_VARS: frozenset[str] = frozenset({"CODEX_API_KEY"})

# Scrubbed from every spawned child, since no agent runtime signs in with it. The one exception is spawn_direct()
# (sova/ipc/runtime.py): its pipeline child may read the key in-process for an OpenAI-backed litellm model. AiderRuntime
# deliberately gets no such exception, because its model comes from agent.model, which names a Claude model; if that
# changes, scope one to its own spawn() (docs/architecture/openai-key-scrubbing.md).
OPENAI_CREDENTIAL_VARS: frozenset[str] = frozenset({"OPENAI_API_KEY"})

SCRUBBED_VARS: frozenset[str] = (
    PROVIDER_ROUTING_VARS | PARENT_SESSION_VARS | SERVICE_MANAGER_VARS | CODEX_CREDENTIAL_VARS | OPENAI_CREDENTIAL_VARS
)

# Never re-admitted, even when agent.env_passthrough names one: that list is for provider routing (Vertex, Bedrock), not
# for handing a credential to every spawned child.
_PASSTHROUGH_INELIGIBLE: frozenset[str] = CODEX_CREDENTIAL_VARS | OPENAI_CREDENTIAL_VARS | SERVICE_MANAGER_VARS

# Deliberately not in SCRUBBED_VARS: the anthropic provider reads ANTHROPIC_API_KEY from the environment. A caller whose
# child belongs to another provider (Codex) passes these as scrub_agent_env()'s ``extra_scrub``.
ANTHROPIC_CREDENTIAL_VARS: frozenset[str] = frozenset({"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"})

# Variables that make git read a repository other than the one at ``cwd`` (a git hook exports GIT_DIR). Not in
# ``SCRUBBED_VARS``: an agent working in a worktree may legitimately need them. A caller that must keep a child
# off whatever repository launched SOVA passes them as ``extra_scrub``, or filters them out itself.
GIT_LOCATION_VARS: frozenset[str] = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
    }
)


def configured_passthrough() -> tuple[str, ...]:
    """Read ``agent.env_passthrough``; any config failure means nothing is passed through.

    Spawning must keep working without a config (a bare worktree, an uninstalled project).
    """
    try:
        # Lazy on purpose: baselined upward edge from the bottom layer (see _cap_config).
        from sova.config.loader import load_config

        return tuple(load_config().agent.env_passthrough)
    except Exception:  # noqa: BLE001 (config may fail for many reasons; scrubbing defaults to strict)
        log.debug("env.passthrough_unavailable", exc_info=True)
        return ()


def scrub_agent_env(
    env: Mapping[str, str] | None = None,
    *,
    passthrough: Iterable[str] = (),
    extra_scrub: Iterable[str] = (),
) -> dict[str, str]:
    """Return a copy of ``env`` (None: this process's) with inherited provider overrides removed.

    *passthrough* (``agent.env_passthrough``) keeps variables scrubbed by default, for a deployment that routes the
    Claude CLI through Vertex AI or Bedrock on purpose; a name in ``_PASSTHROUGH_INELIGIBLE`` is scrubbed anyway.
    *extra_scrub* removes more for this one spawn and wins over *passthrough*: that list is global, and must not bring
    back a credential a caller excluded.
    """
    source = os.environ if env is None else env
    keep = {name.strip() for name in passthrough if name and name.strip()} - _PASSTHROUGH_INELIGIBLE
    always_remove = {name.strip() for name in extra_scrub if name and name.strip()}

    result: dict[str, str] = {}
    removed: list[str] = []
    for key, value in source.items():
        if key in always_remove:
            removed.append(key)
            continue
        if key in SCRUBBED_VARS and key not in keep:
            removed.append(key)
            continue
        result[key] = value

    if removed:
        # Names only. Values may be credentials and are never logged.
        log.info("env.scrubbed", removed=sorted(removed), passthrough=sorted(keep))
    return result
