"""Run a pipeline's full check in its machine-wide turn (issue #1749).

The glue between ``sova.utils.check_turn`` and a pipeline step: the wait stops the step's clock, is written to the
run's output so it is never read as a hang, and ends in an error of its own when ``develop.check_queue_timeout`` is
reached. Every step that runs the project's whole check or test command goes through ``full_check_turn()``; a
targeted test run and a git hook do not.
"""

from __future__ import annotations

import asyncio
import re
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from pathlib import Path
from typing import NamedTuple

from sova.config.models import DevelopConfig, ProjectConfig
from sova.core.context import ExecutionContext, timeout_paused
from sova.core.output import FULL_CHECK_LINE_PREFIX
from sova.llm.errors import format_check_queue_timeout
from sova.utils.check_turn import (
    CheckTurn,
    TurnOwner,
    TurnState,
    acquire_check_turn,
    release_check_turn,
    wait_is_announced,
)
from sova.utils.env import scrub_check_env
from sova.utils.logging import get_logger

log = get_logger(component="full_check")

# The notices about a wait. The watchdog reads them back from the stored output (parse_wait_line()), so that the time
# a run waits does not count as time stuck on its step.
_WAITING = "waiting for its turn,"
_TURN_TAKEN = "turn taken after waiting"
_NOT_STARTED = "not started after waiting"
_NO_TURN = "no turn after waiting"
_AGENT_WAITING = "the agent's own check is waiting,"
_AGENT_WAITED = "the agent's own check waited"
_WAIT_LINE = re.compile(
    rf"{re.escape(FULL_CHECK_LINE_PREFIX)}(?:(?P<open>{_WAITING})|(?P<agent_open>{_AGENT_WAITING})"
    rf"|(?P<agent>{_AGENT_WAITED})"
    rf"|{_TURN_TAKEN}|{_NOT_STARTED}|{_NO_TURN}) (?P<seconds>\d+)s"
)

# Seconds between two looks at whether an agent's own check waits for the turn.
_AGENT_WAIT_POLL_SECONDS = 0.5
# The last look before a deadline is this early, so a wait that starts just before it still pauses it.
_DEADLINE_LEAD_SECONDS = 0.05
# Seconds between two notices of one open agent wait, well under the watchdog's thresholds.
_AGENT_WAIT_REPORT_SECONDS = 60.0


class WaitReport(NamedTuple):
    """What one stored line says about a wait for the turn."""

    seconds: int  # waited so far
    is_open: bool  # the wait goes on
    by_agent: bool = False  # a wait of the agent's own check, never one with a wait of the pipeline


def parse_wait_line(line: str) -> WaitReport | None:
    """The wait *line* reports, or None for a line that reports none."""
    match = _WAIT_LINE.match(line)
    if match is None:
        return None
    return WaitReport(
        int(match["seconds"]),
        is_open=match["open"] is not None or match["agent_open"] is not None,
        by_agent=match["agent_open"] is not None or match["agent"] is not None,
    )


class CheckQueueTimeoutError(RuntimeError):
    """The turn did not come within ``develop.check_queue_timeout``, so the check was never started."""


def _write_line(ctx: ExecutionContext, message: str) -> None:
    if ctx.output_writer is not None:
        ctx.output_writer.write_full_check_line(message)


def turn_owner(ctx: ExecutionContext) -> TurnOwner:
    """How the run of *ctx* is named to the checks that wait for it."""
    return TurnOwner(
        project=ctx.project_dir.name,
        run_id=str(ctx.task_run_id) if ctx.task_run_id is not None else "",
        issue=str(ctx.issue_number),
    )


@asynccontextmanager
async def full_check_turn(ctx: ExecutionContext, *, check: str) -> AsyncIterator[CheckTurn]:
    """Hold the machine-wide turn for the block, which must run one full check and nothing else.

    *check* names the check in the log. Start the check's own timeout inside the block. Raises
    ``CheckQueueTimeoutError`` when the turn did not come in time. When the turn cannot be taken at all, the
    block runs without it and a warning says why.
    """
    max_wait = ctx.config.develop.check_queue_timeout

    had_to_wait = False

    def on_wait(holder: str, waited: float) -> None:
        nonlocal had_to_wait
        had_to_wait = True
        log.info("full_check.waiting", check=check, holder=holder, waited_seconds=int(waited))
        _write_line(ctx, f"{_WAITING} {int(waited)}s so far. Another full check is running: {holder}")

    with ctx.step_clock_paused():
        turn = await acquire_check_turn(turn_owner(ctx), max_wait=max_wait, on_wait=on_wait)
    try:
        if turn.state is TurnState.TIMED_OUT:
            error = format_check_queue_timeout(turn.waited_seconds, max_wait, turn.holder)
            log.warning("full_check.queue_timeout", check=check, holder=turn.holder, waited=int(turn.waited_seconds))
            _write_line(ctx, f"{_NOT_STARTED} {int(turn.waited_seconds)}s. {error}")
            raise CheckQueueTimeoutError(error)
        if turn.state is TurnState.UNAVAILABLE:
            log.warning("full_check.turn_unavailable", check=check, reason=turn.reason)
            if had_to_wait:
                _write_line(ctx, f"{_NO_TURN} {int(turn.waited_seconds)}s")  # closes the wait reported above
            _write_line(ctx, f"running without the machine-wide turn, {turn.reason}")
        elif had_to_wait:
            log.info("full_check.turn_taken", check=check, waited_seconds=int(turn.waited_seconds))
            _write_line(ctx, f"{_TURN_TAKEN} {int(turn.waited_seconds)}s")
        yield turn
    finally:
        release_check_turn(turn)


def full_check_env(config: ProjectConfig, turn: CheckTurn) -> dict[str, str]:
    """The environment of the check that runs in *turn*: the whole machine's worker share when it runs alone."""
    return turn.mark_env(scrub_check_env(config=config, solo=turn.runs_alone))


@contextmanager
def agent_wait_dir() -> Iterator[Path | None]:
    """A temporary folder in which an agent's `sova checks turn` announces its wait, None when it cannot be made."""
    try:
        folder = tempfile.TemporaryDirectory(prefix="sova-check-wait-", ignore_cleanup_errors=True)
    except OSError:
        log.warning("full_check.agent_wait_dir_failed", exc_info=True)
        yield None
        return
    with folder as path:
        yield Path(path)


@asynccontextmanager
async def agent_waits_excluded(
    ctx: ExecutionContext | None, scope: asyncio.Timeout, wait_dir: Path | None
) -> AsyncIterator[None]:
    """Pause *scope* and the step's clock while the agent running in the block waits for the check turn.

    The agent's check is another process, so its wait is read from *wait_dir* (``agent_wait_dir()``). One agent's
    waits are left out up to ``develop.check_queue_timeout`` in total, so asking again and again cannot keep it alive.
    """
    if wait_dir is None:
        yield
        return
    watcher = asyncio.create_task(_exclude_agent_waits(ctx, scope, wait_dir))
    try:
        yield
    finally:
        watcher.cancel()
        (outcome,) = await asyncio.gather(watcher, return_exceptions=True)
        if isinstance(outcome, Exception):
            log.warning("full_check.agent_wait_watch_failed", error=str(outcome))


async def _exclude_agent_waits(ctx: ExecutionContext | None, scope: asyncio.Timeout, wait_dir: Path) -> None:
    left: float = (ctx.config.develop if ctx is not None else DevelopConfig()).check_queue_timeout
    while left > 0:
        if not wait_is_announced(wait_dir):
            await asyncio.sleep(_until_next_look(scope, ctx))
            continue
        start = time.monotonic()
        next_report = 0.0
        try:
            with timeout_paused(scope), ctx.step_clock_paused() if ctx is not None else nullcontext():
                while wait_is_announced(wait_dir) and (waited := time.monotonic() - start) < left:
                    if ctx is not None and waited >= next_report:
                        _write_line(ctx, f"{_AGENT_WAITING} {int(waited)}s so far")
                        next_report = waited + _AGENT_WAIT_REPORT_SECONDS
                    await asyncio.sleep(_AGENT_WAIT_POLL_SECONDS)
        finally:  # the agent may end, cancelling this watcher, before its wait is seen to be over
            waited = time.monotonic() - start
            left -= waited
            log.info("full_check.agent_waited", waited_seconds=int(waited))
            if ctx is not None:
                _write_line(ctx, f"{_AGENT_WAITED} {int(waited)}s for its turn")


def _until_next_look(scope: asyncio.Timeout, ctx: ExecutionContext | None) -> float:
    """Seconds to sleep before looking for an agent's wait again: less when a deadline is about to expire."""
    scopes = (scope, ctx.step_timeout_scope if ctx is not None else None)
    deadlines = [when for s in scopes if s is not None and not s.expired() and (when := s.when()) is not None]
    if not deadlines:
        return _AGENT_WAIT_POLL_SECONDS
    remaining = min(deadlines) - asyncio.get_running_loop().time()
    return min(_AGENT_WAIT_POLL_SECONDS, max(remaining - _DEADLINE_LEAD_SECONDS, 0.01))
