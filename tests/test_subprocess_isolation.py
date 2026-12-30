"""Tests for subprocess isolation (start_new_session flag)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


def _mock_proc(pid: int = 100, *, with_streams: bool = False) -> AsyncMock:
    """Create a mock subprocess with optional stdout/stderr streams."""
    proc = AsyncMock()
    proc.pid = pid
    proc.returncode = None
    if with_streams:
        proc.stdout = AsyncMock()
        proc.stderr = AsyncMock()
    # Shaped like a real StreamWriter: write/close are sync, drain is async.
    # Only ClaudeCodeRuntime.spawn() writes a stdin payload, but every
    # runtime shares _spawn_agent_process()/_spawn_with_file_output(), so
    # every mock proc needs this to avoid an unawaited-coroutine warning.
    proc.stdin = MagicMock()
    proc.stdin.drain = AsyncMock()
    return proc


class TestSubprocessIsolation:
    """Verify that agent subprocesses use start_new_session=True for process group isolation."""

    async def test_spawn_direct_pipe_path_uses_start_new_session(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import spawn_direct

        proc = _mock_proc(with_streams=True)
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=proc) as mock_exec:
            await spawn_direct(["sova", "run", "42"], cwd=tmp_path, env=None)
        assert mock_exec.call_args[1].get("start_new_session") is True
