"""Tests for process management utilities."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import subprocess
from collections.abc import AsyncIterator
from unittest.mock import MagicMock, patch

import psutil
import pytest

from sova.utils.process import ProcessTree, is_process_alive, stop_process
from tests.process_fakes import is_running


class TestIsProcessAlive:
    def test_process_lookup_error_means_dead(self) -> None:
        with patch("sova.utils.process.os.kill", side_effect=ProcessLookupError):
            assert is_process_alive(12345) is False

    def test_permission_error_means_alive(self) -> None:
        with patch("sova.utils.process.os.kill", side_effect=PermissionError):
            assert is_process_alive(12345) is True

    def test_successful_signal_means_alive(self) -> None:
        with patch("sova.utils.process.os.kill", return_value=None):
            assert is_process_alive(12345) is True

    def test_other_oserror_means_dead(self) -> None:
        """Any OSError that is not PermissionError keeps the original "dead" reading."""
        with patch("sova.utils.process.os.kill", side_effect=OSError(22, "Invalid argument")):
            assert is_process_alive(12345) is False

    @pytest.mark.parametrize("pid", [0, -1])
    def test_non_positive_pid_is_dead_without_signalling(self, pid: int) -> None:
        """os.kill(0, 0) and os.kill(-1, 0) address process groups and always succeed."""
        with patch("sova.utils.process.os.kill", return_value=None) as kill:
            assert is_process_alive(pid) is False
        kill.assert_not_called()


@contextlib.asynccontextmanager
async def _child(script: str) -> AsyncIterator[asyncio.subprocess.Process]:
    """Run *script* in sh, ready once it has printed a line. It never outlives the test, and no wait on it hangs."""
    proc = await asyncio.create_subprocess_exec("sh", "-c", script, stdout=asyncio.subprocess.PIPE)
    assert proc.stdout is not None
    try:
        async with asyncio.timeout(30):
            await proc.stdout.readline()
            yield proc
    finally:
        if proc.returncode is None:
            proc.kill()
        # Reads to the end of stdout: a killed shell's last `sleep` still holds the pipe, and since Python 3.14.7
        # wait() no longer waits for that (gh-119710), which would leave the transport open when the loop closes.
        await proc.communicate()


_IGNORES_SIGTERM = "trap '' TERM; echo ready; while :; do sleep 0.05; done"


class TestStopProcess:
    async def test_a_process_that_ends_at_sigterm_is_not_killed(self) -> None:
        async with _child("echo ready; exec sleep 60") as proc:
            await stop_process(proc, grace=60)
            assert proc.returncode == -signal.SIGTERM

    async def test_a_process_that_ignores_sigterm_is_killed_after_the_grace_period(self) -> None:
        async with _child(_IGNORES_SIGTERM) as proc:
            await stop_process(proc, grace=0.2)
            assert await proc.wait() == -signal.SIGKILL

    async def test_a_cancelled_caller_still_kills_the_process(self) -> None:
        """A server cancels its shutdown a second time when it runs out of time: the agent must not outlive it."""
        async with _child(_IGNORES_SIGTERM) as proc:
            stopping = asyncio.create_task(stop_process(proc, grace=60))
            await asyncio.sleep(0)  # let it send the SIGTERM and start waiting
            stopping.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stopping
            assert await proc.wait() == -signal.SIGKILL

    @pytest.mark.parametrize("error", [ProcessLookupError(), PermissionError()])
    async def test_a_process_that_cannot_be_signalled_is_left_alone(self, error: OSError) -> None:
        """It is gone, or its PID was recycled to another user's process."""
        proc = MagicMock()
        proc.terminate.side_effect = error

        await stop_process(proc, grace=60)

        proc.wait.assert_not_called()
        proc.kill.assert_not_called()


def _spawn(script: str) -> tuple[subprocess.Popen[str], int]:
    """Start *script* in sh and return it with the pid it prints once it is ready."""
    proc = subprocess.Popen(["sh", "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    return proc, int(proc.stdout.readline())


class TestProcessTree:
    async def test_a_descendant_that_ignores_sigterm_is_killed(self) -> None:
        """The shell dies at SIGTERM and leaves its child, which only SIGKILL ends."""
        proc, child = _spawn("(trap '' TERM; while :; do sleep 0.1; done) & echo $!; wait")
        with proc:
            assert await ProcessTree(proc.pid).stop(grace=0.3) is True
            assert not is_running(child)
        assert proc.returncode == -signal.SIGTERM

    async def test_a_tree_that_ends_at_sigterm_is_not_waited_for(self) -> None:
        proc, _ = _spawn("echo $$; exec sleep 60")
        with proc:
            assert await asyncio.wait_for(ProcessTree(proc.pid).stop(grace=60), timeout=10) is True

    async def test_a_cancellation_during_the_grace_period_still_kills(self) -> None:
        proc, _ = _spawn("trap '' TERM; echo $$; while :; do sleep 0.1; done")
        with proc:
            stop = asyncio.create_task(ProcessTree(proc.pid).stop(grace=60))
            await asyncio.sleep(0.2)
            stop.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stop
            assert await asyncio.to_thread(proc.wait, 10) == -signal.SIGKILL

    async def test_a_process_that_is_already_gone_is_stopped(self) -> None:
        with patch("sova.utils.process.psutil.Process", side_effect=psutil.NoSuchProcess(1)):
            assert await ProcessTree(12345).stop(grace=1) is True

    async def test_a_process_that_survives_sigkill_is_reported(self) -> None:
        stuck = MagicMock(pid=7)
        stuck.children.side_effect = psutil.AccessDenied(7)
        stuck.status.side_effect = psutil.AccessDenied(7)  # it cannot be inspected, so it counts as running
        with (
            patch("sova.utils.process.psutil.Process", return_value=stuck),
            patch("sova.utils.process._TREE_KILL_SECONDS", 0.05),
            patch("sova.utils.process.log") as log,
        ):
            assert await ProcessTree(7).stop(grace=0.05) is False
        stuck.terminate.assert_called_once_with()
        stuck.kill.assert_called_once_with()
        log.warning.assert_called_once_with("process.tree_survived_kill", pids=[7])

    async def test_a_process_that_ends_while_it_is_looked_at_is_gone(self) -> None:
        ended = MagicMock(pid=7)
        ended.children.return_value = []
        ended.status.side_effect = psutil.NoSuchProcess(7)
        with patch("sova.utils.process.psutil.Process", return_value=ended):
            assert await ProcessTree(7).stop(grace=60) is True
        ended.kill.assert_not_called()

    async def test_a_descendant_seen_once_is_stopped_after_its_parent_has_exited(self) -> None:
        proc, child = _spawn("(trap '' TERM; while :; do sleep 0.1; done) & echo $!; read _")
        with proc:
            tree = ProcessTree(proc.pid)
            tree.refresh()
            proc.kill()
            proc.wait()
            assert is_process_alive(child)
            assert await tree.stop(grace=0.2) is True
            assert not is_running(child)
