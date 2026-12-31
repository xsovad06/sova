"""Tests for sova.supervisor.rebase."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sova.core.state import TaskStatus
from sova.db.models import Base, IssueLifecycle, TaskRun
from sova.git.pr import PRLookupError
from sova.git.pr_checkout import PRCheckout, PRCheckoutCheck
from sova.git.rebase import RebaseFailure, RebaseResult
from sova.supervisor import rebase as rebase_module
from sova.supervisor.rebase import (
    PRE_PUSH_HOOK_TIMEOUT,
    REBASE_MAX_COMMITS,
    ROLE_SUPERVISOR_REBASE,
    RebaseOperations,
    _already_attempted,
    _create_rebase_run,
    _finalize_run,
    _find_running_rival,
    _get_pr_info,
    _run_pre_push_hook,
    _update_run_cost,
    _write_manual_handoff,
    attempt_auto_rebase,
    running_rebase_stale_after,
)
from sova.supervisor.rebase import _lifecycle_pr_number as _real_lifecycle_pr_number
from sova.utils.shell import run, run_checked

# Fails when it gets no ref line, and prints the line it got.
_NEEDS_REF_HOOK = """#!/usr/bin/env bash
read -r line || { echo "no ref line"; exit 1; }
echo "$line"
"""

# No pushed commit means nothing to check, as for a push of only deletions. Else its one check fails.
_SKIPS_WITHOUT_REF_HOOK = """#!/usr/bin/env bash
pushed=0
while read -r _lref _lsha _rref _rsha; do pushed=$((pushed + 1)); done
if [ "$pushed" -eq 0 ]; then exit 0; fi
echo "lint failed"
exit 1
"""


async def _git(cwd: Path, *args: str) -> str:
    return (await run_checked("git", *args, cwd=cwd)).stdout.strip()


async def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    await _git(path, "init", "-q", "-b", "main")
    await _git(path, "config", "user.email", "test@example.com")
    await _git(path, "config", "user.name", "Test User")
    await _git(path, "commit", "-q", "--allow-empty", "-m", "init")


def _write_hook(repo: Path, script: str) -> None:
    hook = repo / ".githooks" / "pre-push"
    hook.parent.mkdir()
    hook.write_text(script, encoding="utf-8")
    hook.chmod(0o755)


def _make_ops(**overrides: object) -> RebaseOperations:
    """Build a RebaseOperations with every collaborator mocked to a success shape.

    Replaces the old pattern of 8-13 stacked ``@patch("sova.supervisor.rebase.X")``
    decorators per test: a test overrides just the attributes relevant to the
    behavior under test on one object instead of patching each function.
    """
    defaults: dict[str, object] = dict(
        load_config=MagicMock(),
        get_pr_info=AsyncMock(),
        already_attempted=AsyncMock(return_value=False),
        create_worktree=AsyncMock(),
        find_worktree_by_branch=AsyncMock(return_value=None),
        branch_start_point=AsyncMock(return_value="feat/x"),
        verify_checkout=AsyncMock(return_value=PRCheckoutCheck(PRCheckout.READY)),
        check_worktree_active_agent=AsyncMock(return_value=None),
        cleanup_worktree=AsyncMock(),
        rebase_with_conflict_resolution=AsyncMock(),
        create_rebase_run=AsyncMock(),
        find_running_rival=AsyncMock(return_value=None),
        update_run_cost=AsyncMock(),
        finalize_run=AsyncMock(),
        run_pre_push_hook=AsyncMock(return_value={"passed": True, "output": ""}),
        run=AsyncMock(return_value=MagicMock(success=True, stdout="", stderr="")),
        write_manual_handoff=MagicMock(),
    )
    defaults.update(overrides)
    return RebaseOperations(**defaults)


@pytest.fixture(autouse=True)
def _clear_rebase_locks():
    """Every test function gets a fresh event loop, but `_rebase_locks` is a
    module-level dict that outlives any single test. Reusing an `asyncio.Lock`
    created on a prior test's (now-closed) loop breaks contention on the next
    test that reuses the same pr_number (55 in most fixtures here). Clearing
    before each test forces a fresh Lock bound to the current loop."""
    rebase_module._rebase_locks.clear()
    yield
    rebase_module._rebase_locks.clear()


@pytest.fixture(autouse=True)
def _no_real_gh_token_lookup():
    """`_get_pr_info()` resolves a per-user GH_TOKEN through `gh auth token`; keep tests off the real gh CLI."""
    with patch("sova.supervisor.rebase.resolve_gh_env", new_callable=AsyncMock, return_value=None):
        yield


@pytest.fixture(autouse=True)
def lifecycle_pr():
    """The PR the issue's lifecycle records: none unless a test sets one."""
    with patch("sova.supervisor.rebase._lifecycle_pr_number", new_callable=AsyncMock, return_value=None) as mock:
        yield mock


def _mock_session_factory():
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    factory = MagicMock(return_value=mock_session)
    return factory, mock_session


class TestAlreadyAttempted:
    async def test_no_runs_returns_false(self) -> None:
        factory, session = _mock_session_factory()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        session.execute = AsyncMock(return_value=mock_result)
        assert await _already_attempted(55, "abc123", factory) is False

    async def test_matching_sha_returns_true(self) -> None:
        factory, session = _mock_session_factory()
        mock_run = MagicMock()
        mock_run.handoff_json = {"head_sha": "abc123"}
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_run]
        session.execute = AsyncMock(return_value=mock_result)
        assert await _already_attempted(55, "abc123", factory) is True


class TestGetPrInfo:
    @patch("sova.supervisor.rebase.find_pr_for_issue_checked", new_callable=AsyncMock)
    async def test_no_pr_returns_none(self, mock_find: AsyncMock) -> None:
        mock_find.return_value = None
        result = await _get_pr_info(42, "owner/repo", "user", MagicMock())
        assert result is None


def _view(state: str, branch: str = "feat/recorded") -> MagicMock:
    data = {"state": state, "headRefName": branch, "headRefOid": "abc123", "baseRefName": "main"}
    return MagicMock(success=True, stdout=json.dumps(data))


@patch("sova.supervisor.rebase.run", new_callable=AsyncMock)
@patch("sova.supervisor.rebase.find_pr_for_issue_checked", new_callable=AsyncMock)
class TestGetPrInfoFromLifecycle:
    @pytest.mark.parametrize(
        "view",
        [
            MagicMock(success=False, stdout="", stderr="Could not resolve to a PullRequest"),
            MagicMock(success=True, stdout="not json"),
            MagicMock(success=True, stdout='{"headRefName": "feat/x", "headRefOid": "abc123"}'),
            MagicMock(success=True, stdout='{"state": "OPEN", "headRefName": "feat/x"}'),
        ],
    )
    async def test_unreadable_recorded_pr_raises_without_searching(
        self, mock_find, mock_run, lifecycle_pr, view: MagicMock
    ) -> None:
        lifecycle_pr.return_value = 77
        mock_run.return_value = view

        with pytest.raises(PRLookupError):
            await _get_pr_info(42, "owner/repo", "user", MagicMock())
        mock_find.assert_not_awaited()

    @pytest.mark.parametrize("state", ["CLOSED", "MERGED"])
    async def test_recorded_pr_no_longer_open_and_empty_search_returns_none(
        self, mock_find, mock_run, lifecycle_pr, state: str
    ) -> None:
        lifecycle_pr.return_value = 77
        mock_find.return_value = None
        mock_run.return_value = _view(state)

        assert await _get_pr_info(42, "owner/repo", "user", MagicMock()) is None
        mock_find.assert_awaited_once()

    async def test_unreadable_lifecycle_warns_and_uses_the_searched_pr(self, mock_find, mock_run, lifecycle_pr) -> None:
        lifecycle_pr.side_effect = OSError("database is locked")
        mock_find.return_value = MagicMock(number=88)
        mock_run.return_value = _view("OPEN", "feat/searched")

        with patch.object(rebase_module, "log") as mock_log:
            result = await _get_pr_info(42, "owner/repo", "user", MagicMock())

        assert (result["number"], result["branch"]) == (88, "feat/searched")
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args.kwargs["issue"] == 42
        assert mock_log.warning.call_args.kwargs["error"] == "database is locked"

    async def test_unreadable_lifecycle_and_empty_search_raises(self, mock_find, mock_run, lifecycle_pr) -> None:
        lifecycle_pr.side_effect = OSError("database is locked")
        mock_find.return_value = None

        with pytest.raises(PRLookupError, match="lifecycle could not be checked"):
            await _get_pr_info(42, "owner/repo", "user", MagicMock())
        mock_find.assert_awaited_once()
        mock_run.assert_not_awaited()


class TestRunPrePushHook:
    async def test_no_hook_returns_passed(self, tmp_path: Path) -> None:
        result = await _run_pre_push_hook(tmp_path, "feat/x")
        assert result["passed"] is True

    async def test_hook_failure(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        _write_hook(tmp_path, "#!/usr/bin/env bash\necho 'lint errors'\nexit 1\n")
        result = await _run_pre_push_hook(tmp_path, "feat/x")
        assert result["passed"] is False
        assert "lint errors" in result["output"]

    async def test_hook_gets_the_ref_line_git_sends(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        _write_hook(tmp_path, _NEEDS_REF_HOOK)
        head = await _git(tmp_path, "rev-parse", "HEAD")

        result = await _run_pre_push_hook(tmp_path, "feat/x")

        assert result["passed"] is True, result["output"]
        assert result["output"].split() == ["refs/heads/feat/x", head, "refs/heads/feat/x", "0" * 40]


@patch("sova.supervisor.rebase.run", new_callable=AsyncMock)
@patch("sova.supervisor.rebase.find_pr_for_issue_checked", new_callable=AsyncMock)
class TestGetPrInfoByNumber:
    """A PR that links no issue is named by its own number: nothing is looked up or searched for."""

    async def test_open_pr_is_read_directly(self, mock_find, mock_run, lifecycle_pr) -> None:
        mock_run.return_value = _view("OPEN", "feat/plan-card")

        result = await _get_pr_info(None, "owner/repo", "user", MagicMock(), pr_number=1875)

        assert (result["number"], result["branch"], result["base_branch"]) == (1875, "feat/plan-card", "main")
        assert mock_run.await_args.args[:4] == ("gh", "pr", "view", "1875")
        lifecycle_pr.assert_not_awaited()
        mock_find.assert_not_awaited()

    @pytest.mark.parametrize("state", ["CLOSED", "MERGED"])
    async def test_pr_no_longer_open_returns_none_without_a_search(self, mock_find, mock_run, state: str) -> None:
        mock_run.return_value = _view(state)

        assert await _get_pr_info(None, "owner/repo", "user", MagicMock(), pr_number=1875) is None
        mock_find.assert_not_awaited()

    async def test_unreadable_pr_raises(self, _mock_find, mock_run) -> None:
        mock_run.return_value = MagicMock(success=False, stdout="", stderr="HTTP 502")

        with pytest.raises(PRLookupError):
            await _get_pr_info(None, "owner/repo", "user", MagicMock(), pr_number=1875)


class TestWriteManualHandoff:
    @patch("sova.supervisor.rebase.write_handoff_file")
    def test_a_pr_with_no_issue_leaves_the_shared_handoff_file_alone(self, mock_write: MagicMock, tmp_path) -> None:
        """Every issue-less handoff shares handoff.json, which may hold another PR's pending one."""
        _write_manual_handoff(tmp_path, None, 55, "feat/branch", "Failed")
        mock_write.assert_not_called()

    @patch("sova.supervisor.rebase.write_handoff_file")
    def test_includes_validation_error(self, mock_write: MagicMock, tmp_path: Path) -> None:
        _write_manual_handoff(tmp_path, 42, 55, "feat/branch", "Failed", validation_error="lint errors")
        handoff = mock_write.call_args[0][1]
        assert handoff.details["validation_error"] == "lint errors"


class TestAttemptAutoRebase:
    async def test_running_rival_skips_with_in_progress_reason(self) -> None:
        ops = _make_ops()
        ops.load_config.return_value.github_repo = "owner/repo"
        ops.load_config.return_value.github_user = "user"
        ops.load_config.return_value.base_branch = "main"
        ops.get_pr_info.return_value = {"number": 55, "branch": "feat/x", "head_sha": "abc123", "base_branch": "main"}
        ops.create_rebase_run.return_value = MagicMock(id=2)
        ops.find_running_rival.return_value = MagicMock(started_at=datetime(2026, 11, 19, 9, 30, tzinfo=timezone.utc))
        factory, _ = _mock_session_factory()
        result = await attempt_auto_rebase(42, Path("/fake"), factory, retry_failed=True, ops=ops)
        assert result["status"] == "skipped"
        assert result["reason"] == "Rebase for PR #55 is already running (started 09:30 UTC)"
        assert "Already attempted" not in result["reason"]
        ops.finalize_run.assert_awaited_once()
        assert ops.finalize_run.await_args.args[1] == TaskStatus.FAILED
        assert ops.finalize_run.await_args.kwargs["attempted"] is False
        ops.create_worktree.assert_not_called()
        ops.rebase_with_conflict_resolution.assert_not_called()

    async def test_attempt_finalized_between_check_and_claim_skips(self) -> None:
        """A rival that finishes after the first check but before the claim is caught by the re-check."""
        ops = _make_ops()
        ops.load_config.return_value.github_repo = "owner/repo"
        ops.load_config.return_value.github_user = "user"
        ops.load_config.return_value.base_branch = "main"
        ops.get_pr_info.return_value = {"number": 55, "branch": "feat/x", "head_sha": "abc123", "base_branch": "main"}
        ops.already_attempted.side_effect = [False, True]
        ops.create_rebase_run.return_value = MagicMock(id=2)
        ops.find_running_rival.return_value = None
        factory, _ = _mock_session_factory()
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "skipped"
        assert "Already attempted" in result["reason"]
        assert ops.finalize_run.await_args.kwargs["attempted"] is False
        ops.create_worktree.assert_not_called()
        ops.rebase_with_conflict_resolution.assert_not_called()

    async def test_setup_exception_returns_dict(self) -> None:
        """Setup exceptions (before task_run created) return failed dict, not propagate."""
        ops = _make_ops()
        ops.load_config.return_value.github_repo = "owner/repo"
        ops.load_config.return_value.github_user = "user"
        ops.load_config.return_value.base_branch = "main"
        ops.get_pr_info.return_value = {"number": 55, "branch": "feat/x", "head_sha": "abc123", "base_branch": "main"}
        ops.already_attempted.side_effect = RuntimeError("db crash")
        factory, _ = _mock_session_factory()
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "failed"
        assert "db crash" in result["error"]
        assert result["cause"] == "unexpected"

    async def test_no_ops_uses_module_collaborators_at_call_time(self) -> None:
        """Callers (dashboard, progression daemon) pass no `ops`; the defaults must
        resolve when called, so patching a module-level name still takes effect."""
        factory, _ = _mock_session_factory()
        with patch.object(rebase_module, "load_config") as mock_load:
            mock_load.return_value.github_repo = ""
            result = await attempt_auto_rebase(42, Path("/fake"), factory)
        assert result == {"status": "skipped", "reason": "No github_repo configured"}
        mock_load.assert_called_once_with(Path("/fake"))


class TestRoleSupervisorRebaseConstant:
    def test_constant_value(self) -> None:
        assert ROLE_SUPERVISOR_REBASE == "supervisor:rebase"


class TestAttemptAutoRebasePrLookup:
    async def test_lookup_error_returns_failed_and_warns(self) -> None:
        factory, _ = _mock_session_factory()
        ops = _make_ops(get_pr_info=AsyncMock(side_effect=PRLookupError("gh pr view failed: boom")))
        with patch.object(rebase_module, "log") as mock_log:
            result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "failed"
        assert result["pr_number"] is None
        assert "gh pr view failed: boom" in result["error"]
        assert result["cause"] == "pr_lookup"
        mock_log.warning.assert_called_once()
        mock_log.exception.assert_not_called()
        ops.create_rebase_run.assert_not_called()

    async def test_confirmed_empty_search_is_skipped_without_warning(self) -> None:
        factory, _ = _mock_session_factory()
        ops = _make_ops(get_pr_info=AsyncMock(return_value=None))
        with patch.object(rebase_module, "log") as mock_log:
            result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result == {"status": "skipped", "reason": "No open PR found for issue #42"}
        mock_log.warning.assert_not_called()

    async def test_a_pr_that_is_not_open_is_named_in_the_skip(self) -> None:
        factory, _ = _mock_session_factory()
        ops = _make_ops(get_pr_info=AsyncMock(return_value=None))
        result = await attempt_auto_rebase(None, Path("/fake"), factory, pr_number=1875, ops=ops)
        assert result == {"status": "skipped", "reason": "PR #1875 is not open"}

    async def test_a_pr_from_a_fork_is_skipped_before_a_run_starts(self) -> None:
        """Its branch name can match a branch of this repository, which the push would then overwrite."""
        view = _view("OPEN", "feat/x")
        view.stdout = json.dumps({**json.loads(view.stdout), "isCrossRepository": True})
        ops = _make_ops(get_pr_info=_get_pr_info)

        with patch.object(rebase_module, "run", AsyncMock(return_value=view)) as mock_run:
            result = await attempt_auto_rebase(None, Path("/fake"), MagicMock(), pr_number=1875, ops=ops)

        assert "isCrossRepository" in mock_run.await_args.args[-1]
        assert (result["status"], result["pr_number"]) == ("skipped", 1875)
        assert "fork" in result["reason"]
        ops.create_rebase_run.assert_not_awaited()

    async def test_neither_an_issue_nor_a_pr_is_a_caller_error(self) -> None:
        factory, ops = MagicMock(), _make_ops()
        with pytest.raises(ValueError, match="issue or a PR"):
            await attempt_auto_rebase(None, Path("/fake"), factory, ops=ops)

    @pytest.mark.parametrize("error", [PRLookupError("boom"), RuntimeError("boom")])
    async def test_a_failed_lookup_by_number_names_the_pr(self, error: Exception) -> None:
        factory, _ = _mock_session_factory()
        ops = _make_ops(get_pr_info=AsyncMock(side_effect=error))
        result = await attempt_auto_rebase(None, Path("/fake"), factory, pr_number=55, ops=ops)
        assert (result["status"], result["pr_number"]) == ("failed", 55)

    async def test_non_lookup_setup_error_returns_failed_and_logs_exception(self) -> None:
        """A non-PRLookupError raised during setup takes the generic branch, not the lookup one."""
        factory, _ = _mock_session_factory()
        ops = _make_ops(get_pr_info=AsyncMock(side_effect=RuntimeError("config exploded")))
        with patch.object(rebase_module, "log") as mock_log:
            result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result == {"status": "failed", "pr_number": None, "error": "config exploded", "cause": "setup"}
        mock_log.exception.assert_called_once()
        mock_log.warning.assert_not_called()
        ops.create_rebase_run.assert_not_called()


class TestUpdateRunCost:
    async def test_updates_cost(self) -> None:
        factory, session = _mock_session_factory()
        mock_run = MagicMock()
        mock_run.total_cost_usd = Decimal("0.00")
        session.get = AsyncMock(return_value=mock_run)
        await _update_run_cost(1, Decimal("0.05"), factory)
        assert mock_run.total_cost_usd == Decimal("0.05")
        session.commit.assert_awaited_once()


class TestFinalizeRun:
    async def test_no_run_found(self) -> None:
        factory, session = _mock_session_factory()
        session.get = AsyncMock(return_value=None)
        await _finalize_run(999, "done", None, "abc123", factory)
        session.commit.assert_not_awaited()


class TestAttemptAutoRebaseExecution:
    def _setup_mocks(self):
        factory, session = _mock_session_factory()
        mock_task_run = MagicMock()
        mock_task_run.id = 1
        pr_info = dict(number=55, branch="feat/x", head_sha="abc123def", base_branch="main")
        return factory, session, mock_task_run, pr_info

    def _cfg_mock(self, ops: RebaseOperations) -> None:
        ops.load_config.return_value.github_repo = "owner/repo"
        ops.load_config.return_value.github_user = "user"
        ops.load_config.return_value.base_branch = "main"
        ops.load_config.return_value.worktree.copy_files = []

    async def test_empty_pr_base_branch_falls_back_to_config(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.load_config.return_value.base_branch = "develop"
        ops.get_pr_info.return_value = {**pr_info, "base_branch": ""}
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            MagicMock(success=True, conflicts_resolved=0),
            Decimal("0"),
        )
        await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert ops.rebase_with_conflict_resolution.call_args.args[0] == "develop"

    async def test_rebase_failure_writes_handoff(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (MagicMock(success=False, error="conflict"), Decimal("0.03"))
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "failed"
        ops.cleanup_worktree.assert_awaited_once()
        ops.write_manual_handoff.assert_called_once()

    async def test_keeps_a_worktree_that_could_not_be_put_back(self, tmp_path: Path) -> None:
        factory, _session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.create_worktree.return_value = MagicMock(path=tmp_path / "wt")
        ops.create_rebase_run.return_value = mock_task_run
        failed = MagicMock(success=False, error="not undone", cause=RebaseFailure.UNRESTORED, unresolved_files=())
        ops.rebase_with_conflict_resolution.return_value = (failed, Decimal("0"))

        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)

        assert result["cause"] == RebaseFailure.UNRESTORED
        ops.cleanup_worktree.assert_not_awaited()

    async def test_reuses_existing_worktree_for_branch(self) -> None:
        """When the branch is already checked out in another worktree (e.g. the
        developer's persistent worktree), reuse it instead of trying to create
        a second, colliding worktree, and never clean up a worktree we don't own."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        existing_path = Path("/fake/.claude/worktrees/991")
        ops.find_worktree_by_branch.return_value = existing_path
        ops.check_worktree_active_agent.return_value = None
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            MagicMock(success=True, conflicts_resolved=1),
            Decimal("0.01"),
        )
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "success"
        ops.create_worktree.assert_not_awaited()
        ops.cleanup_worktree.assert_not_awaited()

    async def test_skips_when_existing_worktree_busy(self) -> None:
        """A worktree with a live agent PID must never be touched by auto-rebase."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.find_worktree_by_branch.return_value = Path("/fake/.claude/worktrees/991")
        ops.check_worktree_active_agent.return_value = 12345
        ops.create_rebase_run.return_value = mock_task_run
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "skipped"
        assert "actively in use" in result["reason"]

    async def test_fails_when_worktree_safety_check_errors(self) -> None:
        """A DB failure while checking worktree safety fails closed rather than reusing blindly."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.find_worktree_by_branch.return_value = Path("/fake/.claude/worktrees/991")
        ops.check_worktree_active_agent.side_effect = RuntimeError("DB query failed")
        ops.create_rebase_run.return_value = mock_task_run
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "failed"
        assert "DB query failed" in result["error"]
        assert result["cause"] == "worktree_check"

    async def test_skips_when_branch_checked_out_in_main_worktree(self) -> None:
        """A branch checked out in the main project checkout (no dedicated worktree)
        must never be reused or collided into a second create_worktree() call."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.find_worktree_by_branch.return_value = Path("/fake")
        ops.create_rebase_run.return_value = mock_task_run
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "skipped"
        assert "main project checkout" in result["reason"]
        ops.create_worktree.assert_not_awaited()

    async def test_fails_closed_when_worktree_status_check_errors(self) -> None:
        """An unreadable git status must fail closed (skip reuse), not assume clean."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.find_worktree_by_branch.return_value = Path("/fake/.claude/worktrees/991")
        ops.check_worktree_active_agent.return_value = None
        ops.create_rebase_run.return_value = mock_task_run
        ops.run.return_value = MagicMock(success=False, stdout="", stderr="fatal: not a git repository")
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "skipped"
        assert "uncommitted changes" in result["reason"]

    async def test_branch_worktree_lookup_failure_falls_back_to_create(self, tmp_path: Path) -> None:
        """A failed find_worktree_by_branch lookup (e.g. git error) falls back to creating a dedicated worktree."""
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        ops.find_worktree_by_branch.side_effect = OSError("git not found")
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            MagicMock(success=True, conflicts_resolved=1),
            Decimal("0.01"),
        )
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "success"
        ops.create_worktree.assert_awaited_once()
        ops.cleanup_worktree.assert_awaited_once()

    async def test_hook_that_reads_refs_blocks_the_push_of_a_bad_rebase(self, tmp_path: Path) -> None:
        """A real rebase and hook. core.hooksPath is unset, so git's own push does not run the hook a second time."""
        origin, project = tmp_path / "origin.git", tmp_path / "project"
        await _init_repo(project)
        _write_hook(project, _SKIPS_WITHOUT_REF_HOOK)
        await _git(project, "add", ".githooks")
        await _git(project, "commit", "-q", "-m", "add hook")
        await _git(tmp_path, "init", "-q", "--bare", str(origin))
        await _git(project, "remote", "add", "origin", str(origin))
        await _git(project, "branch", "feat/x")
        await _git(project, "commit", "-q", "--allow-empty", "-m", "main moved")
        worktree = tmp_path / "wt"
        await _git(project, "worktree", "add", "-q", str(worktree), "feat/x")
        (worktree / "feature.txt").write_text("feature\n", encoding="utf-8")
        await _git(worktree, "add", "feature.txt")
        await _git(worktree, "commit", "-q", "-m", "feature")
        await _git(project, "push", "-q", "origin", "main", "feat/x")
        pushed_head = await _git(worktree, "rev-parse", "HEAD")

        factory, _session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops(
            rebase_with_conflict_resolution=rebase_module.rebase_with_conflict_resolution,
            run_pre_push_hook=_run_pre_push_hook,
            run=run,
        )
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.create_worktree.return_value = MagicMock(path=worktree)
        ops.create_rebase_run.return_value = mock_task_run

        result = await attempt_auto_rebase(42, project, factory, ops=ops)

        assert await _git(worktree, "rev-parse", "HEAD") != pushed_head  # the rebase itself went through
        assert (result["status"], result.get("cause")) == ("failed", "checks")
        assert "lint failed" in ops.write_manual_handoff.call_args.kwargs["validation_error"]
        assert await _git(origin, "rev-parse", "feat/x") == pushed_head

    async def test_rebase_step_failure_carries_its_cause_and_files(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            RebaseResult(
                success=False,
                error="Unresolved conflicts after 2 attempts: a.py",
                cause=RebaseFailure.CONFLICTS,
                unresolved_files=("a.py",),
                recovery_ref="refs/sova/snapshot/0123",
            ),
            Decimal("0.05"),
        )
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)

        assert (result["status"], result["cause"], result["unresolved_files"]) == ("failed", "conflicts", ["a.py"])
        assert result["recovery_ref"] == "refs/sova/snapshot/0123"
        ops.run_pre_push_hook.assert_not_called()

    async def test_push_stale_info_skipped(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            MagicMock(success=True, conflicts_resolved=1),
            Decimal("0.01"),
        )
        ops.run.return_value = MagicMock(success=False, stdout="", stderr="stale info detected")
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "skipped"

    async def test_cancelled_rebase_finalizes_run_and_reraises(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.side_effect = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        ops.finalize_run.assert_awaited_once_with(1, "failed", "Rebase cancelled", "abc123def", factory)
        ops.cleanup_worktree.assert_awaited_once()

    async def test_worktree_cleanup_failure_non_fatal(self, tmp_path: Path) -> None:
        factory, session, mock_task_run, pr_info = self._setup_mocks()
        ops = _make_ops()
        self._cfg_mock(ops)
        ops.get_pr_info.return_value = pr_info
        ops.already_attempted.return_value = False
        wt_info = MagicMock()
        wt_info.path = tmp_path / "wt"
        ops.create_worktree.return_value = wt_info
        ops.create_rebase_run.return_value = mock_task_run
        ops.rebase_with_conflict_resolution.return_value = (
            MagicMock(success=True, conflicts_resolved=1),
            Decimal("0.01"),
        )
        ops.cleanup_worktree.side_effect = OSError("cleanup failed")
        result = await attempt_auto_rebase(42, Path("/fake"), factory, ops=ops)
        assert result["status"] == "success"


class TestRunningRebaseStaleAfter:
    def test_scales_with_the_configured_timeout(self) -> None:
        short, long = MagicMock(), MagicMock()
        short.llm.cli_timeout = 300
        long.llm.cli_timeout = 1800
        assert running_rebase_stale_after(long) > running_rebase_stale_after(short)
        assert running_rebase_stale_after(short) > timedelta(seconds=REBASE_MAX_COMMITS * 300 + PRE_PUSH_HOOK_TIMEOUT)

    @pytest.mark.parametrize("value", [0, None, "bad"])
    def test_unusable_timeout_falls_back_to_the_default(self, value: object) -> None:
        cfg = MagicMock()
        cfg.llm.cli_timeout = value
        default = MagicMock()
        default.llm.cli_timeout = rebase_module.DEFAULT_RESOLUTION_TIMEOUT
        assert running_rebase_stale_after(cfg) == running_rebase_stale_after(default)


@pytest.fixture
async def real_session_factory(tmp_path: Path):
    """A file-backed SQLite session factory, so two callers hold separate connections as two processes would."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'rebase.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def _real_ops(pr_info: dict, **overrides: object) -> RebaseOperations:
    """Mocked collaborators except the DB-backed ones, which run against the real session factory."""
    ops = _make_ops(
        already_attempted=_already_attempted,
        create_rebase_run=_create_rebase_run,
        find_running_rival=_find_running_rival,
        update_run_cost=_update_run_cost,
        finalize_run=_finalize_run,
        **overrides,
    )
    ops.load_config.return_value.github_repo = "owner/repo"
    ops.load_config.return_value.github_user = "user"
    ops.load_config.return_value.base_branch = "main"
    ops.load_config.return_value.worktree.copy_files = []
    ops.get_pr_info.return_value = pr_info
    return ops


_PR_INFO = {"number": 55, "branch": "feat/x", "head_sha": "abc123def", "base_branch": "main"}


class TestRebaseWithRealDatabase:
    @pytest.fixture
    def worktree(self, tmp_path: Path) -> MagicMock:
        info = MagicMock()
        info.path = tmp_path / "wt"
        return info

    async def test_failed_rebase_blocks_scheduler_but_not_manual_retry(
        self, real_session_factory, worktree: MagicMock
    ) -> None:
        failing = MagicMock(success=False, error="unresolved conflict", conflicts_resolved=0)
        ops = _real_ops(
            _PR_INFO,
            create_worktree=AsyncMock(return_value=worktree),
            rebase_with_conflict_resolution=AsyncMock(return_value=(failing, Decimal("0.01"))),
        )

        first = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, ops=ops)
        assert first["status"] == "failed"
        async with real_session_factory() as session:
            row = (await session.execute(TaskRun.__table__.select())).one()
        assert row.status == TaskStatus.FAILED
        assert row.handoff_json == {"head_sha": "abc123def", "attempted": True}

        scheduler = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=False, ops=ops)
        assert scheduler["status"] == "skipped"
        assert "Already attempted" in scheduler["reason"]
        assert ops.rebase_with_conflict_resolution.await_count == 1

        manual = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=True, ops=ops)
        assert manual["status"] == "failed"
        assert ops.rebase_with_conflict_resolution.await_count == 2

    async def test_a_pr_with_no_issue_is_rebased_by_its_number(self, real_session_factory, worktree: MagicMock) -> None:
        ok = MagicMock(success=True, conflicts_resolved=1)
        ops = _real_ops(
            {},
            create_worktree=AsyncMock(return_value=worktree),
            rebase_with_conflict_resolution=AsyncMock(return_value=(ok, Decimal("0"))),
        )
        ops.get_pr_info = _get_pr_info

        with patch.object(rebase_module, "run", AsyncMock(return_value=_view("OPEN", "feat/plan-card"))):
            result = await attempt_auto_rebase(None, Path("/fake"), real_session_factory, pr_number=1875, ops=ops)

        assert result == {"status": "success", "pr_number": 1875, "conflicts_resolved": 1}
        lease = "--force-with-lease=refs/heads/feat/plan-card:abc123"
        assert ops.run.await_args.args == ("git", "push", "origin", "feat/plan-card", lease)
        async with real_session_factory() as session:
            row = (await session.execute(TaskRun.__table__.select())).one()
        assert (row.issue_number, row.pr_number, row.status) == (None, 1875, TaskStatus.DONE)

    async def test_jira_keyed_pr_the_search_cannot_match_is_rebased(
        self, real_session_factory, worktree: MagicMock
    ) -> None:
        """#1727: the lifecycle names the PR; its `codex/<key>-...` branch and Jira-only body defeat the search."""
        async with real_session_factory() as session, session.begin():
            session.add(IssueLifecycle(issue_number="50990", pr_number=123))
        branch = "codex/RHCLOUD-50990-fix"
        ok = MagicMock(success=True, conflicts_resolved=1)
        ops = _real_ops(
            {},
            create_worktree=AsyncMock(return_value=worktree),
            rebase_with_conflict_resolution=AsyncMock(return_value=(ok, Decimal("0"))),
        )
        ops.get_pr_info = _get_pr_info

        with (
            patch.object(rebase_module, "_lifecycle_pr_number", _real_lifecycle_pr_number),
            patch.object(rebase_module, "run", AsyncMock(return_value=_view("OPEN", branch))),
            patch.object(rebase_module, "find_pr_for_issue_checked", AsyncMock(return_value=None)) as mock_find,
        ):
            result = await attempt_auto_rebase(50990, Path("/fake"), real_session_factory, ops=ops)

        assert result == {"status": "success", "pr_number": 123, "conflicts_resolved": 1}
        lease = f"--force-with-lease=refs/heads/{branch}:abc123"
        assert ops.run.await_args.args == ("git", "push", "origin", branch, lease)
        mock_find.assert_not_awaited()

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param({"hook": {"passed": False, "output": "lint failed"}}, id="pre_push_failure"),
            pytest.param({"push": MagicMock(success=False, stderr="denied")}, id="push_failure"),
            pytest.param({"raises": RuntimeError("boom")}, id="exception"),
        ],
    )
    async def test_every_failure_path_persists_a_retryable_failed_run(
        self, real_session_factory, worktree: MagicMock, failure: dict
    ) -> None:
        ok = MagicMock(success=True, conflicts_resolved=1)
        rebase = AsyncMock(return_value=(ok, Decimal("0")))
        if "raises" in failure:
            rebase = AsyncMock(side_effect=failure["raises"])
        ops = _real_ops(
            _PR_INFO,
            create_worktree=AsyncMock(return_value=worktree),
            rebase_with_conflict_resolution=rebase,
            run_pre_push_hook=AsyncMock(return_value=failure.get("hook", {"passed": True, "output": ""})),
        )
        ops.run = AsyncMock(
            side_effect=lambda *a, **k: (
                failure.get("push", MagicMock(success=True, stdout="", stderr=""))
                if "push" in a
                else MagicMock(success=True, stdout="", stderr="")
            )
        )

        result = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, ops=ops)
        assert result["status"] == "failed"
        async with real_session_factory() as session:
            row = (await session.execute(TaskRun.__table__.select())).one()
        assert row.status == TaskStatus.FAILED
        assert row.handoff_json["attempted"] is True

        blocked = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=False, ops=ops)
        assert blocked["status"] == "skipped"
        retried = await attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=True, ops=ops)
        assert "Already attempted" not in retried.get("reason", "")

    async def test_two_concurrent_callers_with_separate_locks_run_one_rebase(
        self, real_session_factory, worktree: MagicMock
    ) -> None:
        """The daemon and the dashboard each hold their own lock registry: only the DB claim can stop the second."""
        gate = asyncio.Event()

        async def slow_rebase(*args: object, **kwargs: object):
            await gate.wait()
            return MagicMock(success=True, conflicts_resolved=0), Decimal("0")

        def make_ops() -> RebaseOperations:
            return _real_ops(
                _PR_INFO,
                create_worktree=AsyncMock(return_value=worktree),
                rebase_with_conflict_resolution=AsyncMock(side_effect=slow_rebase),
            )

        ops_a, ops_b = make_ops(), make_ops()
        # Separate lock registries: each call sees its own lock, as two processes would.
        locks = {"a": asyncio.Lock(), "b": asyncio.Lock()}
        callers = iter(["a", "b"])

        def fake_lock(_pr: int) -> asyncio.Lock:
            return locks[next(callers)]

        with patch.object(rebase_module, "_get_rebase_lock", side_effect=fake_lock):
            task_a = asyncio.create_task(
                attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=True, ops=ops_a)
            )
            task_b = asyncio.create_task(
                attempt_auto_rebase(42, Path("/fake"), real_session_factory, retry_failed=True, ops=ops_b)
            )
            # Let both reach the claim before either rebase may finish.
            for _ in range(200):
                await asyncio.sleep(0.01)
                async with real_session_factory() as session:
                    rows = (await session.execute(TaskRun.__table__.select())).all()
                if len(rows) == 2 and any(r.status != TaskStatus.RUNNING for r in rows):
                    break
            gate.set()
            results = await asyncio.gather(task_a, task_b)

        statuses = sorted(r["status"] for r in results)
        assert statuses == ["skipped", "success"]
        skipped = next(r for r in results if r["status"] == "skipped")
        assert "already running" in skipped["reason"]
        assert (
            ops_a.rebase_with_conflict_resolution.await_count + ops_b.rebase_with_conflict_resolution.await_count == 1
        )

    async def test_stale_running_row_does_not_block(self, real_session_factory) -> None:
        old = datetime.now(timezone.utc) - running_rebase_stale_after(MagicMock()) - timedelta(minutes=1)
        async with real_session_factory() as session:
            session.add(TaskRun(role=ROLE_SUPERVISOR_REBASE, pr_number=55, status=TaskStatus.RUNNING, started_at=old))
            await session.commit()
        newer = await _create_rebase_run(42, 55, "feat/x", real_session_factory)
        assert (
            await _find_running_rival(
                newer.id, 55, real_session_factory, stale_after=running_rebase_stale_after(MagicMock())
            )
            is None
        )

    async def test_fresh_running_row_blocks_a_later_claim_only(self, real_session_factory) -> None:
        stale_after = running_rebase_stale_after(MagicMock())
        first = await _create_rebase_run(42, 55, "feat/x", real_session_factory)
        second = await _create_rebase_run(42, 55, "feat/x", real_session_factory)
        assert await _find_running_rival(first.id, 55, real_session_factory, stale_after=stale_after) is None
        rival = await _find_running_rival(second.id, 55, real_session_factory, stale_after=stale_after)
        assert rival is not None
        assert rival.id == first.id
        # A different PR is never a rival.
        assert await _find_running_rival(second.id, 56, real_session_factory, stale_after=stale_after) is None


class TestRebaseKeepsThePushedCommits:
    """A rebase force-pushes, so it must start from the PR's pushed head, whatever this machine holds of the branch."""

    @pytest.fixture
    async def repos(self, tmp_path: Path) -> tuple[Path, Path]:
        """``project`` (SOVA's checkout) and ``other`` (the machine the PR is pushed from), sharing one origin.

        The PR branch ``feat/x`` has one commit on origin, and main has moved past its fork point.
        """
        await _git(tmp_path, "init", "-q", "--bare", "-b", "main", "origin.git")
        other = tmp_path / "other"
        await _init_repo(other)
        await _git(other, "remote", "add", "origin", str(tmp_path / "origin.git"))
        await _git(other, "push", "-q", "origin", "main")
        await _git(other, "checkout", "-q", "-b", "feat/x")
        await self._commit(other, "first")
        await _git(other, "push", "-q", "origin", "feat/x")
        project = tmp_path / "project"
        await _git(tmp_path, "clone", "-q", "origin.git", "project")
        await _git(project, "config", "user.email", "test@example.com")
        await _git(project, "config", "user.name", "Test User")
        await _git(other, "checkout", "-q", "main")
        await self._commit(other, "main moved")
        await _git(other, "push", "-q", "origin", "main")
        await _git(other, "checkout", "-q", "feat/x")
        return project, other

    @staticmethod
    async def _commit(repo: Path, name: str) -> None:
        (repo / name).write_text(name, encoding="utf-8")
        await _git(repo, "add", name)
        await _git(repo, "commit", "-q", "-m", name)

    @staticmethod
    async def _rebase(project: Path, other: Path, factory: object, **overrides: object) -> dict:
        info = {**_PR_INFO, "head_sha": await _git(other, "rev-parse", "feat/x")}
        ops = rebase_module._default_ops()
        ops.load_config = MagicMock()
        ops.load_config.return_value.github_repo = "owner/repo"
        ops.load_config.return_value.worktree.copy_files = []
        ops.get_pr_info = AsyncMock(return_value=info)
        ops.write_manual_handoff = MagicMock()
        for name, value in overrides.items():
            setattr(ops, name, value)
        with patch("sova.git.worktree.ensure_claude_artifacts"):
            return await attempt_auto_rebase(None, project, factory, pr_number=55, ops=ops)

    @staticmethod
    async def _pushed(other: Path) -> list[str]:
        await _git(other, "fetch", "-q", "origin")
        return (await _git(other, "log", "--format=%s", "origin/feat/x")).splitlines()

    @pytest.mark.parametrize("local", ["none", "behind"])
    async def test_a_branch_this_machine_lacks_or_holds_behind_is_rebased_from_origin(
        self, repos: tuple[Path, Path], real_session_factory, local: str
    ) -> None:
        project, other = repos
        if local == "behind":
            await _git(project, "branch", "feat/x", "origin/feat/x")
        await self._commit(other, "second")
        await _git(other, "push", "-q", "origin", "feat/x")
        await _git(project, "fetch", "-q", "origin")

        result = await self._rebase(project, other, real_session_factory)

        assert result["status"] == "success"
        assert await self._pushed(other) == ["second", "first", "main moved", "init"]

    @pytest.mark.parametrize("has_worktree", [True, False])
    async def test_a_local_copy_that_never_held_the_pushed_commits_is_not_pushed(
        self, repos: tuple[Path, Path], real_session_factory, has_worktree: bool
    ) -> None:
        project, other = repos
        await _git(project, "branch", "feat/x", "main")
        await _git(project, "worktree", "add", "-q", str(project / "wt"), "feat/x")
        await self._commit(project / "wt", "unrelated")
        if not has_worktree:
            await _git(project, "worktree", "remove", str(project / "wt"))

        result = await self._rebase(project, other, real_session_factory)

        assert (result["status"], result["cause"]) == ("failed", "checkout")
        assert await self._pushed(other) == ["first", "init"]
        async with real_session_factory() as session:
            row = (await session.execute(TaskRun.__table__.select())).one()
        assert (row.status, row.handoff_json["attempted"]) == (TaskStatus.FAILED, False)
        # A worktree the rebase created for itself must not keep the branch checked out.
        assert len((await _git(project, "worktree", "list")).splitlines()) == (2 if has_worktree else 1)

    async def test_a_fetch_that_cannot_run_is_an_unfetched_refusal(
        self, repos: tuple[Path, Path], real_session_factory
    ) -> None:
        project, other = repos
        await _git(project, "update-ref", "-d", "refs/remotes/origin/feat/x")

        with patch("sova.git.pr_checkout._fetch_head", AsyncMock(side_effect=OSError("cannot spawn git"))):
            result = await self._rebase(project, other, real_session_factory)

        assert (result["status"], result["cause"]) == ("failed", "unfetched")

    async def test_a_branch_that_cannot_be_fetched_creates_nothing(
        self, repos: tuple[Path, Path], real_session_factory
    ) -> None:
        project, other = repos
        await _git(project, "update-ref", "-d", "refs/remotes/origin/feat/x")
        await _git(project, "remote", "set-url", "origin", str(project / "gone.git"))

        result = await self._rebase(project, other, real_session_factory)

        assert (result["status"], result["cause"]) == ("failed", "unfetched")
        assert await _git(project, "branch", "--list", "feat/x") == ""

    async def test_a_commit_pushed_and_fetched_during_the_rebase_is_kept(
        self, repos: tuple[Path, Path], real_session_factory
    ) -> None:
        """A plain lease trusts origin/<branch>, which any fetch in the shared repository moves."""
        project, other = repos

        async def push_from_elsewhere(*_args: object, **_kwargs: object) -> dict:
            await self._commit(other, "late")
            await _git(other, "push", "-q", "origin", "feat/x")
            await _git(project, "fetch", "-q", "origin")
            return {"passed": True, "output": ""}

        result = await self._rebase(project, other, real_session_factory, run_pre_push_hook=push_from_elsewhere)

        assert result == {"status": "skipped", "pr_number": 55, "reason": "Branch HEAD changed during rebase"}
        assert await self._pushed(other) == ["late", "first", "init"]
