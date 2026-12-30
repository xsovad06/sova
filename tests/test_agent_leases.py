"""Tests for sova.utils.agent_leases: the machine-wide count of active pipeline runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from sova.utils import agent_leases
from sova.utils.agent_leases import (
    LEASE_ENV_KEY,
    acquire_lease,
    active_agent_count,
    live_lease_pids,
    release_lease,
)


@pytest.fixture
def lease_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "leases"
    monkeypatch.setattr(agent_leases, "_LEASE_DIR", path)
    monkeypatch.delenv(LEASE_ENV_KEY, raising=False)
    return path


def _write_lease(directory: Path, pid: int, create_time: float | None, name: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if create_time is None:
        create_time = psutil.Process(pid).create_time()
    if name is None:
        name = psutil.Process(pid).name()
    path = directory / f"{pid}.json"
    path.write_text(json.dumps({"pid": pid, "create_time": create_time, "name": name}), encoding="utf-8")
    return path


class TestLiveLeases:
    def test_a_live_lease_is_counted(self, lease_dir: Path) -> None:
        _write_lease(lease_dir, os.getpid(), None)
        assert live_lease_pids() == {os.getpid()}

    def test_a_reused_pid_is_rejected_by_its_create_time(self, lease_dir: Path) -> None:
        path = _write_lease(lease_dir, os.getpid(), psutil.Process().create_time() - 3600)
        assert live_lease_pids() == set()
        assert not path.exists()

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "{not json",
            "[]",
            '{"pid": "x", "create_time": 1, "name": "python"}',
            '{"pid": 1}',
            '{"pid": 1, "create_time": 1}',
            '{"pid": -1, "create_time": 1, "name": "python"}',
            '{"pid": 0, "create_time": 1, "name": "python"}',
            '{"pid": 1, "create_time": NaN, "name": "python"}',
            '{"pid": 1, "create_time": 1, "name": 7}',
        ],
    )
    def test_a_corrupt_file_is_stale(self, lease_dir: Path, content: str) -> None:
        lease_dir.mkdir()
        path = lease_dir / "99.json"
        path.write_text(content, encoding="utf-8")
        assert live_lease_pids() == set()
        assert not path.exists()

    def test_a_non_utf8_file_is_stale(self, lease_dir: Path) -> None:
        lease_dir.mkdir()
        path = lease_dir / "99.json"
        path.write_bytes(b"\xff\xfe")
        assert live_lease_pids() == set()
        assert not path.exists()

    def test_an_unreadable_lease_is_counted_live_and_kept(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A lease that cannot be read is unknown, not stale: it counts as an agent and the file stays."""
        path = _write_lease(lease_dir, os.getpid(), None)

        def deny(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "read_text", deny)
        assert agent_leases._live_leases() == {path: None}
        assert path.exists()

    def test_a_lease_released_during_the_count_is_skipped(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_lease(lease_dir, os.getpid(), None)

        def gone(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
            raise FileNotFoundError(str(self))

        monkeypatch.setattr(Path, "read_text", gone)
        assert live_lease_pids() == set()

    def test_a_failed_prune_does_not_fail_the_count(self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_lease(lease_dir, os.getpid(), None)
        (lease_dir / "7.json").write_text("junk", encoding="utf-8")

        def refuse(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError("read-only")

        monkeypatch.setattr(Path, "unlink", refuse)
        assert live_lease_pids() == {os.getpid()}


class TestActiveAgentCount:
    def test_an_unleased_caller_adds_one_to_the_leases(self, lease_dir: Path) -> None:
        _write_lease(lease_dir, os.getppid(), None)
        assert active_agent_count() == 2

    def test_each_pipeline_of_one_process_counts_as_an_agent(self, lease_dir: Path) -> None:
        """`sova parallel` and the server's WatchLoop run several pipelines in one process (issue #1157)."""
        leases = [acquire_lease(inherit=False) for _ in range(3)]
        try:
            assert len({lease for lease in leases}) == 3
            assert live_lease_pids() == {os.getpid()}
            assert active_agent_count() == 3
        finally:
            for lease in leases:
                release_lease(lease)
        assert active_agent_count() == 1

    def test_a_caller_outside_a_concurrent_pipeline_is_not_covered_by_it(self, lease_dir: Path) -> None:
        """The server's WatchLoop holds inherit=False leases; a dashboard request spawns an independent agent."""
        import asyncio

        async def scenario() -> tuple[int, int]:
            inside_counts: list[int] = []
            release_pipeline = asyncio.Event()
            pipeline_started = asyncio.Event()

            async def pipeline() -> None:
                with agent_leases.pipeline_lease(inherit=False):
                    inside_counts.append(active_agent_count())
                    pipeline_started.set()
                    await release_pipeline.wait()

            task = asyncio.create_task(pipeline())
            await pipeline_started.wait()
            # A sibling task, created outside the block, is the request handler: it belongs to no pipeline.
            outside = await asyncio.create_task(asyncio.to_thread(active_agent_count))
            release_pipeline.set()
            await task
            return inside_counts[0], outside

        inside, outside = asyncio.run(scenario())
        assert inside == 1
        assert outside == 2

    def test_a_process_nested_in_a_leased_run_is_already_in_the_count(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_lease(lease_dir, os.getppid(), None)
        monkeypatch.setenv(LEASE_ENV_KEY, str(os.getppid()))
        assert active_agent_count() == 1

    def test_a_marker_is_trusted_when_the_ancestors_cannot_be_read(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unreadable ancestors keep the pre-check behaviour: the marked lease is the caller's own run."""
        _write_lease(lease_dir, os.getppid(), None)
        monkeypatch.setenv(LEASE_ENV_KEY, str(os.getppid()))

        def deny(self: psutil.Process) -> list[psutil.Process]:
            raise psutil.AccessDenied(os.getpid())

        monkeypatch.setattr(psutil.Process, "parents", deny)
        assert active_agent_count() == 1

    def test_a_marker_without_a_live_lease_counts_the_spawn(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(LEASE_ENV_KEY, str(os.getpid()))
        assert active_agent_count() == 1


class TestAcquireAndRelease:
    def test_release_removes_the_lease_and_the_marker(self, lease_dir: Path) -> None:
        path = acquire_lease()
        release_lease(path)
        assert path is not None
        assert not path.exists()
        assert LEASE_ENV_KEY not in os.environ

    def test_an_unreadable_own_process_runs_without_a_lease(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def deny(pid: int) -> psutil.Process:
            raise psutil.AccessDenied(pid)

        monkeypatch.setattr(agent_leases.psutil, "Process", deny)
        assert acquire_lease() is None
        assert LEASE_ENV_KEY not in os.environ
        assert not lease_dir.exists()

    def test_a_write_failure_runs_without_a_lease(self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*args: object, **kwargs: object) -> None:
            raise OSError("read-only file system")

        monkeypatch.setattr(agent_leases, "write_text_atomic", refuse)
        assert acquire_lease() is None
        assert LEASE_ENV_KEY not in os.environ
        assert active_agent_count() == 1

    def test_a_failed_release_is_logged_not_raised(self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = acquire_lease()

        def refuse(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError("busy")

        with monkeypatch.context() as patched:
            patched.setattr(Path, "unlink", refuse)
            release_lease(path)
        assert path is not None
        assert path.exists()
        assert live_lease_pids() == {os.getpid()}


class TestPipelineLease:
    def test_the_lease_is_held_in_the_block_and_released_after(self, lease_dir: Path) -> None:
        with agent_leases.pipeline_lease() as lease:
            assert lease is not None
            assert lease.exists()
            assert active_agent_count() == 1
        assert not lease.exists()


class TestLeaseForAChild:
    """The dashboard's command agents (`claude -p`) are spawned, not run in-process: the supervisor leases for them."""

    def _child(self) -> subprocess.Popen[bytes]:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"], stdout=subprocess.PIPE
        )
        assert child.stdout is not None
        assert child.stdout.readline().strip() == b"up"
        return child

    def _stop(self, child: subprocess.Popen[bytes]) -> None:
        child.kill()
        child.wait(timeout=10)
        assert child.stdout is not None
        child.stdout.close()

    def test_a_dead_child_lease_is_pruned(self, lease_dir: Path) -> None:
        child = self._child()
        lease = agent_leases.acquire_lease_for(child.pid)
        assert lease is not None
        self._stop(child)
        assert live_lease_pids() == set()
        assert not lease.exists()

    def test_a_process_under_a_leased_child_counts_once_and_takes_no_lease(
        self, lease_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A `sova` or check inside the leased agent: the ancestor's lease is its own run."""
        child_lease = _write_lease(lease_dir, os.getppid(), None)
        supervised = child_lease.rename(lease_dir / f"{os.getppid()}-abc{agent_leases._SUPERVISED_SUFFIX}")
        assert active_agent_count() == 1
        assert acquire_lease() is None
        assert supervised.exists()
