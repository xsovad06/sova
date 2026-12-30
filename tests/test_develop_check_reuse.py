"""DevelopStep's inner check loop reuses the develop agent's own recorded full check.

The develop agent runs the full check command and records a pass in the check
cache (``develop.md``). The step then ran the same command again on the same
files. Its first run is now skipped when a pass is recorded for the identical
worktree content and command; a run after a fix cycle always happens, since
the fix changed what the recorded pass verified.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import DevelopConfig, ProjectConfig
from sova.core.check_cache import PIPELINE_STAGE_ENV_KEY, has_recorded_pass, record_result
from sova.core.context import ExecutionContext
from sova.core.steps.develop import DevelopStep
from tests.conftest import InvariantRepo

CHECK_CMD = "make check"


@pytest.fixture(autouse=True)
def _outside_a_pipeline_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The step process never has SOVA_PIPELINE_STAGE, so the reuse must not depend on it."""
    monkeypatch.delenv(PIPELINE_STAGE_ENV_KEY, raising=False)


def _ctx(worktree: Path) -> ExecutionContext:
    adapter = MagicMock()
    adapter.repo = "test/repo"
    return ExecutionContext(
        project_dir=worktree,
        config=ProjectConfig(check_cmd=CHECK_CMD, develop=DevelopConfig(guard_test_weakening=False)),
        adapter=adapter,
        issue_number="42",
        role="developer",
        worktree_dir=worktree,
    )


def _check_runs(mock_run: AsyncMock) -> int:
    return sum(1 for call in mock_run.call_args_list if call.args[:3] == ("sh", "-c", CHECK_CMD))


class TestHasRecordedPass:
    async def test_false_once_the_worktree_changed(self, invariant_repo: InvariantRepo) -> None:
        await record_result(invariant_repo.dir, CHECK_CMD, passed=True)
        invariant_repo.write("README.md", "# edited\n")

        assert await has_recorded_pass(invariant_repo.dir, CHECK_CMD) is False


class TestFirstCheckReusesTheAgentsPass:
    async def test_recorded_pass_for_the_same_state_skips_the_command(self, invariant_repo: InvariantRepo) -> None:
        await record_result(invariant_repo.dir, CHECK_CMD, passed=True)

        with patch("sova.core.steps.develop.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(timed_out=False, success=True, stdout="", stderr="")  # command -v probe
            ctx = _ctx(invariant_repo.dir)
            passed, summary = await DevelopStep()._run_inner_check_loop(ctx)

        assert passed is True
        assert summary == "checks passed (reused the recorded run)"
        assert _check_runs(mock_run) == 0

    async def test_a_failed_lookup_runs_the_command(self, invariant_repo: InvariantRepo) -> None:
        with (
            patch("sova.core.steps.develop.recorded_report_stamp", AsyncMock(side_effect=OSError("disk"))),
            patch("sova.core.steps.develop.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = MagicMock(timed_out=False, success=True, stdout="ok", stderr="")
            passed, _summary = await DevelopStep()._run_inner_check_loop(_ctx(invariant_repo.dir))

        assert passed is True
        assert _check_runs(mock_run) == 1


class TestInnerLoopRecordsItsOwnFullPass:
    """The loop owns the one full check, and records it for later call sites."""

    async def test_a_padded_check_cmd_is_run_and_recorded_stripped(self, invariant_repo: InvariantRepo) -> None:
        """The loop's spelling equals the one build_variables() renders into pr.md, so pr.md can reuse it."""
        ctx = _ctx(invariant_repo.dir)
        ctx.config = ProjectConfig(check_cmd="make ci \n", develop=DevelopConfig(guard_test_weakening=False))

        with patch("sova.core.steps.develop.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(timed_out=False, success=True, stdout="ok", stderr="")
            passed, _ = await DevelopStep()._run_inner_check_loop(ctx)

        assert passed is True
        assert await has_recorded_pass(invariant_repo.dir, "make ci") is True
        assert await has_recorded_pass(invariant_repo.dir, "make ci \n") is False

    async def test_a_failed_snapshot_does_not_consume_the_agents_note(self, invariant_repo: InvariantRepo) -> None:
        """Without a snapshot the record excludes nothing, instead of reading the agent's should-skip note."""
        from sova.core.check_cache import PENDING_FILENAME, should_skip

        worktree = invariant_repo.dir
        with patch.dict("os.environ", {PIPELINE_STAGE_ENV_KEY: "1"}):
            await should_skip(worktree, CHECK_CMD)  # the agent's note
        (worktree / "agent_file.py").write_text("v1", encoding="utf-8")

        await DevelopStep()._record_full_pass(_ctx(worktree), CHECK_CMD, None)

        assert (worktree / ".claude" / "agent-control" / PENDING_FILENAME).exists()
        (worktree / "agent_file.py").write_text("v2", encoding="utf-8")
        assert await has_recorded_pass(worktree, CHECK_CMD) is False

    async def test_a_file_the_fix_agent_creates_stays_content(self, invariant_repo: InvariantRepo) -> None:
        """A fix cycle writes an untracked source file before the passing re-run: it is content, not an output."""
        worktree = invariant_repo.dir
        step = DevelopStep()
        outcomes = [
            MagicMock(timed_out=False, success=False, stdout="FAILED", stderr=""),
            MagicMock(timed_out=False, success=True, stdout="", stderr=""),
        ]

        async def fake_run(*args: str, **_kwargs: object) -> MagicMock:
            if args[:3] == ("sh", "-c", CHECK_CMD):
                return outcomes.pop(0)
            return MagicMock(timed_out=False, success=True, stdout="ok", stderr="")

        async def fix(*_args: object, **_kwargs: object) -> str | None:
            (worktree / "new_module.py").write_text("VALUE = 1\n", encoding="utf-8")
            return None

        with (
            patch("sova.core.steps.develop.run", AsyncMock(side_effect=fake_run)),
            patch.object(step, "_try_fix_cycle", AsyncMock(side_effect=fix)),
        ):
            passed, summary = await step._run_inner_check_loop(_ctx(worktree))

        assert (passed, summary) == (True, "checks passed after 1 fix cycle(s)")
        assert await has_recorded_pass(worktree, CHECK_CMD) is True
        (worktree / "new_module.py").write_text("VALUE = 2\n", encoding="utf-8")
        assert await has_recorded_pass(worktree, CHECK_CMD) is False
