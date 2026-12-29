"""Process management utilities."""

import asyncio
import contextlib
import os
import time

import psutil

from sova.utils.logging import get_logger

log = get_logger(component="utils.process")

_TREE_POLL_SECONDS = 0.05

# Seconds a SIGKILLed tree gets to disappear; longer means a process stuck in the kernel.
_TREE_KILL_SECONDS = 5.0


def is_process_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running.

    A ``PermissionError`` means the process exists but is owned by another
    user, so it still counts as alive; any other ``OSError`` (including
    ``ProcessLookupError``) means dead. A non-positive ``pid`` is never alive:
    ``os.kill(0, 0)`` signals the caller's own process group and
    ``os.kill(-1, 0)`` every process the caller may signal, and both succeed,
    so a ``TaskRun`` carrying pid 0 would otherwise read as live forever.

    Known limitation: this only proves that *some* process holds the PID. If a
    dead agent's PID is recycled by another user's process (a root daemon, for
    example), the ``PermissionError`` branch reports it alive, so its run keeps
    holding a slot, the ``already_running`` gate keeps blocking its issue, and
    the watchdog never finalizes it. Closing that gap needs a start-time check
    (psutil ``create_time`` against ``TaskRun.started_at``), which is not done here.
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


async def stop_process(proc: asyncio.subprocess.Process, *, grace: float) -> None:
    """End one child process: SIGTERM, up to *grace* seconds, then SIGKILL.

    The SIGKILL is sent even when the caller is cancelled during the grace period, and is not waited for. A process
    that is gone, or whose PID now belongs to another user, is left alone. Its own children are not signalled: see
    ``ProcessTree`` for that.
    """
    try:
        proc.terminate()
    except OSError:
        return
    ended = False
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace)
        ended = True
    except TimeoutError:
        log.debug("process.grace_expired", pid=proc.pid, grace=grace)
    finally:
        if not ended:
            with contextlib.suppress(OSError):
                proc.kill()


def _process_tree(roots: list[psutil.Process]) -> list[psutil.Process]:
    """*roots* and all their descendants that still run."""
    tree: dict[psutil.Process, None] = {}
    for root in roots:
        if root in tree:
            continue  # its descendants came with an earlier root's
        tree[root] = None
        with contextlib.suppress(psutil.Error):
            tree.update(dict.fromkeys(root.children(recursive=True)))
    return [proc for proc in tree if _still_runs(proc)]


def _still_runs(proc: psutil.Process) -> bool:
    """Whether *proc* still executes. A zombie does not: it only waits for its parent to collect it."""
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True  # it exists and cannot be inspected


async def _wait_gone(procs: list[psutil.Process], seconds: float) -> list[psutil.Process]:
    """Wait up to *seconds* for *procs* to end and return those that did not.

    Polls instead of ``psutil.wait_procs()``, which would collect the exit status asyncio waits for.
    """
    deadline = time.monotonic() + seconds
    while (left := [proc for proc in procs if _still_runs(proc)]) and time.monotonic() < deadline:
        await asyncio.sleep(_TREE_POLL_SECONDS)
    return left


class ProcessTree:
    """A child process and everything it starts, for a child that shares its parent's process group.

    ``sova.utils.shell`` kills a child that leads its own group instead. Call ``refresh()`` now and then while the
    child runs: a descendant seen once is still known after its own parent has exited, when nothing links it to
    *pid* any more. One that starts and loses its parent between two calls is missed.
    """

    def __init__(self, pid: int) -> None:
        self._known: list[psutil.Process] = []
        with contextlib.suppress(psutil.NoSuchProcess):
            self._known = [psutil.Process(pid)]

    def refresh(self) -> None:
        """Add what started since the last look and drop what has ended."""
        self._known = _process_tree(self._known)

    async def stop(self, *, grace: float) -> bool:
        """End the whole tree: SIGTERM, up to *grace* seconds, then SIGKILL for what is left.

        Returns whether every known process has ended. The SIGKILL is sent even when the caller is cancelled
        during the grace period.
        """
        self.refresh()
        for proc in self._known:
            with contextlib.suppress(psutil.Error):
                proc.terminate()
        try:
            await _wait_gone(self._known, grace)
        finally:
            self.refresh()  # with what the survivors started meanwhile
            for proc in self._known:
                with contextlib.suppress(psutil.Error):
                    proc.kill()
        left = await _wait_gone(self._known, _TREE_KILL_SECONDS)
        if left:
            log.warning("process.tree_survived_kill", pids=[proc.pid for proc in left])
        return not left
