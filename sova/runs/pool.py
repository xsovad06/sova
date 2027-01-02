"""Agent pool: data models, slot management, and project-scoped agent collections.

Owns the in-memory registry of running agents per project.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.context import get_project_dir, get_project_slug
from sova.config.loader import load_config
from sova.llm.phase_usage import PhaseTally
from sova.utils.logging import get_logger
from sova.work.state import COMMAND_PREFIX

if TYPE_CHECKING:
    from sova.core.output import OutputWriter
    from sova.ipc.control import AgentProcess, FileAgentProcess
    from sova.ipc.runtime import StreamParser
    from sova.llm.models import CostSource
    from sova.monitoring.collector import ResourceCollector
    from sova.monitoring.writer import ResourceWriter

log = get_logger(component="dashboard.pool")

_DEFAULT_SLUG = "__default__"

# How many stderr lines a run without a dashboard writer keeps for finalization to store.
STDERR_TAIL_LINES = 500

MAX_RECENTLY_COMPLETED = 5
RECENTLY_COMPLETED_TTL = 30.0


def _strip_command_prefix(role: str | None) -> str:
    """Extract the bare command name from a `command:/name ...` role string, "" when it names none."""
    parts = (role or "").removeprefix(COMMAND_PREFIX).removeprefix("/").split()
    return parts[0] if parts else ""


@dataclass
class AgentState:
    """Per-agent process state (one per running agent)."""

    run_id: int
    issue: str
    role: str
    process: AgentProcess | FileAgentProcess
    output_lines: deque[str] = field(default_factory=lambda: deque(maxlen=5000))
    # Lines buffered over the run's life. Unlike len(output_lines) it keeps counting once the deque
    # evicts, so a log viewer can tell exactly how many lines a snapshot has that its stream also sent.
    output_seq: int = 0
    # The moment each line in ``output_lines`` was buffered, index-aligned with it (same cap). ``buffer()`` is the
    # only writer of ``output_lines``, ``output_times`` and ``output_seq``, so the three never drift apart.
    output_times: deque[datetime] = field(default_factory=lambda: deque(maxlen=5000))
    # Set by ``get_output()`` the first time it finds ``output_times`` out of step with ``output_lines``. Once the two
    # have drifted, equal lengths (both deques at the cap) no longer prove alignment, so no time is served again.
    times_misaligned: bool = False
    output_writer: OutputWriter | None = None
    # The last stderr lines of a run whose own engine persists its output (``output_writer`` is None): the dashboard
    # never stores that process's stderr as it arrives, so finalization writes these after the engine's rows.
    stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=STDERR_TAIL_LINES))
    reader_task: asyncio.Task | None = None
    stderr_task: asyncio.Task | None = None
    started_at: float = field(default_factory=time.monotonic)
    started_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_result_cost: float | None = None
    pr_number: int | None = None
    pre_run_sha: str | None = None
    # Local HEAD of the resolved worktree at spawn time, captured when pre_run_sha could not be (no PR number, or an
    # unreadable head), so `_check_pr_diff_guard()` still has a baseline.
    pre_run_head_sha: str | None = None
    # How many findings an address-pr run left for the operator to decide, set when its outcome was validated; None when
    # that could not be read.
    decisions_left: int | None = 0
    prompt: str | None = None
    project_dir: Path = field(default_factory=Path.cwd)
    # Where the process actually runs. For a PR-based command never `project_dir` (the spawn aborts when the two resolve
    # equal), so a git-diff guard must use this to inspect the PR's own branch.
    worktree_path: Path | None = None
    resource_collector: ResourceCollector | None = None
    resource_writer: ResourceWriter | None = None
    resource_flush_task: asyncio.Task | None = None
    # Per-process runtime stream parser (e.g. CodexStreamParser), set at spawn
    # time from AgentRuntime.create_stream_parser(). None for runtimes with no
    # per-process state (Claude Code, Aider), which parse inline instead.
    stream_parser: StreamParser | None = None
    # Resolved once at spawn time from AgentRuntime.stream_reader_drain_timeout()
    # when stream_parser is not None; None means the runtime declared no
    # tuning of its own and the caller should use its own default.
    stream_reader_drain_timeout: float | None = None
    # Set when the runtime's own stream reports a terminal failure (Codex's turn.failed), so _wait_and_finalize() never
    # finalizes one as success, whatever the exit code.
    stream_failure: str | None = None
    # Runtime-reported session/thread id (e.g. Codex's thread id), recorded
    # for diagnostics only. Never implies a turn was resumed.
    runtime_session_id: str | None = None
    # The model the runtime's terminal result reported. None until one arrives, so a cost record never claims a model
    # this agent did not confirm.
    runtime_model: str | None = None
    # Token usage from the runtime's terminal result. None until one arrives, which is not 0: a run that used no tokens
    # of a kind is another fact than one that never reported.
    last_result_input_tokens: int | None = None
    last_result_output_tokens: int | None = None
    last_result_cache_read_tokens: int | None = None
    last_result_cache_write_tokens: int | None = None
    # Codex-only breakdown of last_result_output_tokens (never a separate
    # addend; see LLMResult.reasoning_output_tokens). None on every
    # non-Codex runtime, which never populates the field at all.
    last_result_reasoning_tokens: int | None = None
    # Provenance of last_result_cost (e.g. CostSource.ESTIMATED/SUBSCRIPTION
    # for Codex), set alongside the token fields above. None until a terminal
    # event arrives, mirroring their own "never arrived" convention.
    last_result_cost_source: CostSource | None = None
    # The AgentRuntime this process was spawned through (AgentRuntime.name); None for a direct-spawn role. Only a
    # fallback for cost attribution when the stream reported no model, rather than the Claude Code default.
    runtime_name: str | None = None
    # Claude Code result events' num_turns, summed across a session's segments. None until one reports it, and for
    # Codex, which reports no turn count.
    last_result_num_turns: int | None = None
    # Model calls, tokens and time per phase of a command:* run, fed by _parse_stream_line() and stored as
    # TaskRun.phase_usage. Built here from the role, so the spawn path needs no change.
    phase_tally: PhaseTally | None = None

    def __post_init__(self) -> None:
        if self.phase_tally is None and self.role.startswith("command:"):
            self.phase_tally = PhaseTally(started_at=self.started_at)

    def buffer(self, text: str, stamp: datetime) -> None:
        """Append one output line with its write time and count it: the only writer of the three output fields."""
        self.output_lines.append(text)
        self.output_times.append(stamp)
        self.output_seq += 1


@dataclass
class CompletedAgent:
    """Recently completed agent kept briefly for UI transition."""

    run_id: int
    issue: str
    role: str
    status: str
    cost: float
    completed_at: float = field(default_factory=time.monotonic)


@dataclass
class ProjectAgents:
    """Per-project collection of running agents."""

    agents: dict[int, AgentState] = field(default_factory=dict)
    recently_completed: deque[CompletedAgent] = field(
        default_factory=lambda: deque(maxlen=MAX_RECENTLY_COMPLETED),
    )
    max_concurrent: int = 2
    project_dir: Path = field(default_factory=Path.cwd)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_projects: dict[str, ProjectAgents] = {}
_projects_lock = threading.Lock()
_default_project_dir: Path | None = None


def _new_pool_project_dir(slug: str, *, explicit: bool) -> Path:
    """The directory a new pool for *slug* is created with.

    The ambient directory belongs to the ambient slug only. An explicit *slug* of another project takes its registered
    path, or the default directory with a warning: a pool is cached under its slug for good, so the ambient one would
    run one project's agents in another's directory. Without an ambient slug (single-project mode) the ambient directory
    is kept.
    """
    ambient = get_project_dir()
    ambient_slug = get_project_slug()
    foreign = explicit and ambient_slug != slug
    if slug == _DEFAULT_SLUG or (ambient is not None and not foreign):
        return ambient or _default_project_dir or Path.cwd()

    from sova.config.registry import get_project_path

    registered = get_project_path(slug)
    if registered is not None:
        return registered
    if foreign and ambient_slug is not None:
        log.warning("pool.unregistered_slug", slug=slug, ambient_slug=ambient_slug)
        return _default_project_dir or Path.cwd()
    return ambient or _default_project_dir or Path.cwd()


def get_project_agents(slug: str | None = None) -> ProjectAgents:
    """Get or create agent collection for a project slug."""
    explicit = slug is not None
    if slug is None:
        slug = get_project_slug() or _DEFAULT_SLUG

    with _projects_lock:
        pa = _projects.get(slug)
        if pa is None:
            resolved = _new_pool_project_dir(slug, explicit=explicit).resolve()
            max_conc = read_max_parallel(resolved)
            pa = _projects.setdefault(
                slug,
                ProjectAgents(project_dir=resolved, max_concurrent=max_conc),
            )

    return pa


def current_project_dir() -> Path:
    """The resolved project directory of the agent pool the current request's project context selects."""
    return Path(get_project_agents().project_dir)


def read_max_parallel(project_dir: Path) -> int:
    """Read max_parallel_agents from config, falling back to dataclass default."""
    try:
        return load_config(project_dir).max_parallel_agents
    except Exception:  # noqa: BLE001 (config may fail for many reasons (missing file, bad TOML, import errors))
        log.warning("pool.max_parallel_config_failed", project_dir=str(project_dir), exc_info=True)
        return ProjectAgents.max_concurrent


def get_default_project_dir() -> Path | None:
    """Return the default project directory (single-project mode)."""
    return _default_project_dir


# The project the server started in (both modes): its config built the global LLM provider and agent runtime.
_server_project_dir: Path | None = None


def set_server_project_dir(path: Path | None) -> None:
    """Record the project whose config the server's global provider and runtime were built from."""
    global _server_project_dir  # noqa: PLW0603
    _server_project_dir = path.resolve() if path is not None else None


def get_server_project_dir() -> Path | None:
    """The project the server started in, or None before a ``create_app()`` lifespan has run."""
    return _server_project_dir


def set_project_dir(path: Path) -> None:
    """Set the default project directory (single-project mode)."""
    global _default_project_dir
    _default_project_dir = path
    pa = get_project_agents(_DEFAULT_SLUG)
    pa.project_dir = path.resolve()


def sync_max_concurrent(project_dir: Path | None = None, slug: str | None = None) -> None:
    """Read max_parallel_agents from config and apply to the in-memory pool."""
    try:
        cfg = load_config(project_dir)
        pa = get_project_agents(slug)
        if cfg.max_parallel_agents != pa.max_concurrent:
            log.info(
                "pool.max_concurrent.updated",
                old=pa.max_concurrent,
                new=cfg.max_parallel_agents,
            )
            pa.max_concurrent = cfg.max_parallel_agents
    except Exception:  # noqa: BLE001 (slot count keeps its previous value when config is unavailable)
        log.warning("pool.max_concurrent.sync_failed", exc_info=True)


def list_all_pools() -> dict[str, ProjectAgents]:
    """Return all initialized project pools (projects that have been accessed this session)."""
    with _projects_lock:
        return dict(_projects)


def _prune_completed(pa: ProjectAgents, now: float | None = None) -> None:
    """Remove expired entries from recently_completed."""
    if now is None:
        now = time.monotonic()
    while pa.recently_completed and (now - pa.recently_completed[0].completed_at) > RECENTLY_COMPLETED_TTL:
        pa.recently_completed.popleft()


def _evict_completed_for_issue(pa: ProjectAgents, issue: str) -> None:
    """Remove completed entries for *issue* so they don't linger when a new run starts.

    Must be called inside ``pa._lock``.
    """
    pa.recently_completed = deque(
        (ca for ca in pa.recently_completed if ca.issue != issue),
        maxlen=MAX_RECENTLY_COMPLETED,
    )
