"""Tests for SOVA git operations module."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.config.models import ProjectConfig
from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.git.diff import parse_diff_lines
from sova.git.operations import (
    CheckConclusion,
    CheckStatus,
    CICheck,
    DivergenceStatus,
    PRInfo,
    PRStatus,
    UnknownCommitError,
    assign_pr,
    check_branch_divergence,
    commit,
    create_branch,
    create_pr,
    find_pr_for_issue,
    get_ci_checks,
    get_ci_checks_for_sha,
    get_ci_failure_logs,
    get_current_branch,
    get_pr_body,
    get_pr_branch,
    get_pr_branch_and_head_sha,
    get_pr_diff,
    get_pr_files,
    get_pr_head_sha,
    get_pr_status,
    get_pr_title_body_state,
    is_push_rejection,
    list_dropped_commits,
    push,
    rebase,
    rebase_with_conflict_resolution,
    sha_has_workflow_runs,
    sync_branch,
    update_pr_body,
)
from sova.git.pr import _parse_run_id
from sova.git.rebase import RebaseFailure
from sova.git.worktree import (
    WorktreeInfo,
    _copy_claude_artifacts,
    _copy_worktree_files,
    _ensure_compose_project_name,
    check_worktree_active_agent,
    cleanup_worktree,
    create_worktree,
    find_worktree_by_branch,
    get_primary_worktree_root,
    list_worktrees,
    resolve_worktree_conflict,
)
from sova.utils.env import PYTEST_WORKERS_ENV_KEY, WORKER_CAP_SOURCE_ENV_KEY, scrub_check_env
from sova.utils.shell import ShellResult
from tests.conftest import InvariantRepo

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shell_ok(stdout: str = "", stderr: str = "") -> ShellResult:
    return ShellResult(returncode=0, stdout=stdout, stderr=stderr)


def _shell_fail(stderr: str = "error", returncode: int = 1) -> ShellResult:
    return ShellResult(returncode=returncode, stdout="", stderr=stderr)


# ---------------------------------------------------------------------------
# Git Operations: branch management
# ---------------------------------------------------------------------------


class TestGetCurrentBranch:
    async def test_returns_branch_name(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="feat/my-feature\n")

            branch = await get_current_branch(cwd=Path("/repo"))

            assert branch == "feat/my-feature"
            mock_run.assert_called_once()

    async def test_strips_whitespace(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="  main  \n")

            branch = await get_current_branch()
            assert branch == "main"

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not a git repo")

            with pytest.raises(RuntimeError, match="Failed to get current branch"):
                await get_current_branch()


class TestCreateBranch:
    async def test_creates_branch_from_base(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await create_branch("feat/login", base="main", cwd=Path("/repo"))

            calls = [c[0] for c in mock_run.call_args_list]
            # Should checkout base first, then create new branch
            assert any("main" in args for args in calls)
            assert any("feat/login" in args for args in calls)

    async def test_creates_branch_default_cwd(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await create_branch("fix/bug", base="main")
            assert mock_run.called


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestSyncBranch:
    async def test_fetches_and_resets(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash
                _shell_ok(),  # checkout
            ]

            await sync_branch("main", cwd=Path("/repo"))

            checked_calls = [c[0] for c in mock_checked.call_args_list]
            assert any("fetch" in args for args in checked_calls)
            assert any("reset" in args and "--keep" in args for args in checked_calls)

    async def test_stashes_and_restores_dirty_worktree(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="Saved working directory"),  # stash (dirty)
                _shell_ok(),  # checkout
                _shell_ok(),  # stash pop
            ]

            await sync_branch("main", cwd=Path("/repo"))

            stash_pop_call = mock_run.call_args_list[-1][0]
            assert "stash" in stash_pop_call and "pop" in stash_pop_call

    async def test_skips_stash_pop_when_worktree_clean(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (clean)
                _shell_ok(),  # checkout
            ]

            await sync_branch("main", cwd=Path("/repo"))

            run_calls = [c[0] for c in mock_run.call_args_list]
            assert not any("pop" in args for args in run_calls)

    async def test_stash_pop_failure_warns_but_does_not_raise(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="Saved working directory"),  # stash (dirty)
                _shell_ok(),  # checkout
                _shell_fail(stderr="CONFLICT in file.py"),  # stash pop conflict
            ]

            with capture_logs() as logs:
                await sync_branch("main", cwd=Path("/repo"))  # must not raise

        warnings = [e["event"] for e in logs if e["log_level"] == "warning"]
        assert warnings == ["git.sync_branch.stash_pop_failed"]
        assert logs[-1]["stderr"] == "CONFLICT in file.py"


class TestSyncBranchRuntimeFiles:
    """sync_branch() stashes the operator's work but leaves SOVA's runtime files in place (issue #1402)."""

    @pytest.mark.usefixtures("stub_collision_cleanup")
    async def test_stash_excludes_runtime_paths_by_pathspec(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [_shell_ok(), _shell_ok(stdout="No local changes to save"), _shell_ok()]

            await sync_branch("main", cwd=Path("/repo"))

            unstage_args = mock_run.call_args_list[0][0]
            assert unstage_args[:4] == ("git", "reset", "-q", "--")
            assert ".sova/" in unstage_args
            assert ".claude/sova.db*" in unstage_args
            assert ".claude/specs/" not in unstage_args
            stash_args = mock_run.call_args_list[1][0]
            assert stash_args[:3] == ("git", "stash", "--include-untracked")
            pathspecs = stash_args[stash_args.index("--") + 1 :]
            assert pathspecs[0] == ":/"
            assert ":(exclude).sova/" in pathspecs
            assert ":(exclude).claude/sova.db*" in pathspecs
            assert ":(exclude).claude/sova.log*" in pathspecs
            assert ":(exclude).claude/specs/" not in pathspecs

    @pytest.mark.usefixtures("stub_collision_cleanup")
    async def test_stash_failure_raises_before_checkout_or_reset(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [_shell_ok(), _shell_fail(stderr="unknown option"), _shell_ok()]

            with pytest.raises(RuntimeError, match="git stash"):
                await sync_branch("main", cwd=Path("/repo"))

            assert mock_run.call_count == 2
            checked_calls = [c[0] for c in mock_checked.call_args_list]
            assert not any("reset" in args for args in checked_calls)

    @pytest.mark.usefixtures("stub_collision_cleanup")
    async def test_reset_failure_restores_stash_and_raises(self) -> None:
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_checked.side_effect = [_shell_ok(), RuntimeError("reset --keep refused")]
            mock_run.side_effect = [
                _shell_ok(),
                _shell_ok(stdout="Saved working directory"),
                _shell_ok(),
                _shell_ok(),
            ]

            with pytest.raises(RuntimeError, match="reset --keep refused"):
                await sync_branch("main", cwd=Path("/repo"))

            assert mock_run.call_args_list[-1][0] == ("git", "stash", "pop")

    async def test_real_repo_keeps_runtime_files_and_restores_operator_work(
        self, invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sova.git.branch as branch_module

        # sync_branch's own git calls read os.environ: give them the fixture's isolated config and identity.
        for key, value in invariant_repo.env.items():
            if key.startswith("GIT_"):
                monkeypatch.setenv(key, value)
        work = invariant_repo.dir
        invariant_repo.write("tracked.txt", "v1\n")
        invariant_repo.land_on_main("chore(docs): add tracked file")

        (work / ".claude").mkdir()
        (work / ".sova").mkdir()
        db = work / ".claude" / "sova.db"
        wal = work / ".claude" / "sova.db-wal"
        baseline = work / ".sova" / "baseline.json"
        for runtime_file in (db, wal, baseline):
            runtime_file.write_text("live", encoding="utf-8")
        (work / "tracked.txt").write_text("operator edit\n", encoding="utf-8")
        (work / "notes.txt").write_text("operator untracked\n", encoding="utf-8")

        seen_during_stash: dict[str, bool] = {}
        real_run = branch_module.run

        async def spy_run(*args: str, **kwargs: Any) -> Any:
            if args[:2] == ("git", "checkout"):
                seen_during_stash["db"] = db.exists()
                seen_during_stash["wal"] = wal.exists()
                seen_during_stash["baseline"] = baseline.exists()
                seen_during_stash["notes_stashed"] = not (work / "notes.txt").exists()
            return await real_run(*args, **kwargs)

        with patch("sova.git.branch.run", side_effect=spy_run):
            await sync_branch("main", cwd=work)

        assert seen_during_stash == {"db": True, "wal": True, "baseline": True, "notes_stashed": True}
        assert (work / "tracked.txt").read_text(encoding="utf-8") == "operator edit\n"
        assert (work / "notes.txt").read_text(encoding="utf-8") == "operator untracked\n"
        assert db.read_text(encoding="utf-8") == "live"

    @staticmethod
    def _use_repo_git_env(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> None:
        for key, value in invariant_repo.env.items():
            if key.startswith("GIT_"):
                monkeypatch.setenv(key, value)

    async def test_real_repo_stashes_and_restores_uncommitted_edit_to_tracked_spec(
        self, invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`.claude/specs/` is stashed like any operator work, so a tracked spec's edits survive the reset."""
        self._use_repo_git_env(invariant_repo, monkeypatch)
        work = invariant_repo.dir
        invariant_repo.write(".claude/specs/7-thing.md", "v1\n")
        invariant_repo.land_on_main("chore(docs): add spec")
        invariant_repo.write("other.txt", "upstream\n")
        invariant_repo.commit("chore(docs): upstream change")
        invariant_repo.git("push", "-q", "origin", "main")
        invariant_repo.git("reset", "-q", "--hard", "HEAD~1")

        spec = work / ".claude" / "specs" / "7-thing.md"
        spec.write_text("rewritten by research\n", encoding="utf-8")

        await sync_branch("main", cwd=work)

        assert spec.read_text(encoding="utf-8") == "rewritten by research\n"
        assert (work / "other.txt").read_text(encoding="utf-8") == "upstream\n"
        assert invariant_repo.git("stash", "list") == ""

    async def test_real_repo_untracked_spec_that_origin_now_tracks_does_not_block_sync(
        self, invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SpecStep leaves the spec untracked in the primary checkout; once the PR merges, origin tracks it.

        The stash must move the untracked copy out of the way, or the checkout and reset abort with
        "untracked working tree file would be overwritten" on every later sync (review of #1402).
        """
        self._use_repo_git_env(invariant_repo, monkeypatch)
        work = invariant_repo.dir
        invariant_repo.write("base.txt", "base\n")
        invariant_repo.land_on_main("chore(docs): base")
        invariant_repo.write(".claude/specs/7-thing.md", "spec\n")
        invariant_repo.commit("chore(docs): merge spec")
        invariant_repo.git("push", "-q", "origin", "main")
        invariant_repo.git("reset", "-q", "--hard", "HEAD~1")

        spec = work / ".claude" / "specs" / "7-thing.md"
        assert not spec.exists()
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text("spec\n", encoding="utf-8")

        await sync_branch("main", cwd=work)

        assert spec.read_text(encoding="utf-8") == "spec\n"
        assert invariant_repo.git("stash", "list") == ""
        assert invariant_repo.git("status", "--porcelain") == ""

    async def test_real_repo_staged_runtime_and_spec_files_do_not_strand_operator_work(
        self, invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A staged file under an excluded path must not make the stash pop fail (review of #1402).

        The pathspec stash still records the whole index, so without unstaging first, `reset --keep`
        turns the staged file into an untracked one and `git stash pop` aborts, leaving the operator's
        edit in the stash.
        """
        self._use_repo_git_env(invariant_repo, monkeypatch)
        work = invariant_repo.dir
        invariant_repo.write("t.txt", "v1\n")
        invariant_repo.write(".claude/specs/a.md", "spec\n")
        invariant_repo.land_on_main("chore(docs): add files")

        (work / "t.txt").write_text("operator edit\n", encoding="utf-8")
        invariant_repo.write(".claude/specs/b.md", "new spec\n")
        invariant_repo.write(".sova/test-baseline.json", "{}\n")
        invariant_repo.write(".claude/sova.db", "live")
        invariant_repo.git("add", ".claude/specs/b.md", ".sova/test-baseline.json", "-f", ".claude/sova.db")

        await sync_branch("main", cwd=work)

        assert (work / "t.txt").read_text(encoding="utf-8") == "operator edit\n"
        assert invariant_repo.git("stash", "list") == ""
        assert (work / ".claude" / "specs" / "b.md").read_text(encoding="utf-8") == "new spec\n"
        assert (work / ".sova" / "test-baseline.json").exists()
        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"
        # The runtime files were unstaged; the operator's staged spec comes back as it was (stashed like any work).
        assert invariant_repo.git("diff", "--cached", "--name-only") == ".claude/specs/b.md"


class TestRebase:
    async def test_rebases_onto_base(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await rebase("main", cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "rebase" in call_args
            assert "main" in call_args


class TestRebaseStashRealRepo:
    """The address-review rebase stash against a real repository (review of #1402)."""

    @staticmethod
    def _env(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> None:
        for key, value in invariant_repo.env.items():
            if key.startswith("GIT_"):
                monkeypatch.setenv(key, value)

    async def test_dirty_tracked_spec_is_stashed_and_restored(
        self, invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`.claude/specs/` is not excluded here: an unstashed tracked edit would make `git rebase` refuse."""
        self._env(invariant_repo, monkeypatch)
        work = invariant_repo.dir
        invariant_repo.write(".claude/specs/7-thing.md", "v1\n")
        invariant_repo.land_on_main("chore(docs): add spec")
        invariant_repo.start_branch("feat/work")
        invariant_repo.write("feature.txt", "feature\n")
        invariant_repo.commit("feat(core): feature")
        invariant_repo.git("checkout", "-q", "main")
        invariant_repo.write("upstream.txt", "upstream\n")
        invariant_repo.land_on_main("chore(docs): upstream")
        invariant_repo.git("checkout", "-q", "feat/work")

        spec = work / ".claude" / "specs" / "7-thing.md"
        spec.write_text("edited\n", encoding="utf-8")
        invariant_repo.write(".claude/sova.db", "live")
        invariant_repo.write(".sova/test-baseline.json", "{}\n")
        invariant_repo.git("add", "-f", ".sova/test-baseline.json", ".claude/sova.db")

        result, _cost = await rebase_with_conflict_resolution("main", cwd=work)

        assert result.success, result.error
        assert spec.read_text(encoding="utf-8") == "edited\n"
        assert (work / "upstream.txt").exists()
        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"
        assert invariant_repo.git("stash", "list") == ""


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestRebaseWithConflictResolution:
    async def test_clean_rebase_succeeds(self) -> None:
        with patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_ok(),  # rebase (no conflicts)
            ]
            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))
            assert result.success
            assert cost == Decimal("0")

    async def test_multi_commit_rebase_resolves_each_commit(self) -> None:
        from sova.llm.models import LLMResult

        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.agent_dispatch.dispatch_runtime_prompt", new_callable=AsyncMock) as mock_llm,
        ):
            mock_llm.return_value = LLMResult(text="resolved", model="test", cost_usd=Decimal("0.01"))
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout="file1.py"),  # initial conflicted check (before loop)
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # commit 1 resolved after LLM
                _shell_fail(stderr="could not apply"),  # continue pauses on commit 2
                _shell_ok(stdout="file2.py"),  # update conflicted for next iteration
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # commit 2 resolved after LLM
                _shell_fail(stderr="could not apply"),  # continue pauses on commit 3
                _shell_ok(stdout="file3.py"),  # update conflicted for next iteration
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # commit 3 resolved after LLM
                _shell_ok(),  # final continue succeeds (rebase done)
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"), max_attempts=3)

            assert result.success
            assert result.conflicts_resolved == 3
            assert mock_llm.await_count == 3
            assert mock_llm.await_args.kwargs["renders"] is False  # the sources are half-rebased
            assert cost == Decimal("0.03")

            continue_calls = [
                c for c in mock_run.call_args_list if len(c[0]) >= 3 and c[0][1] == "rebase" and "--continue" in c[0]
            ]
            assert len(continue_calls) == 3
            assert mock_run.call_args_list[-1][0][2] == "--continue"

    async def test_max_commits_cap_aborts(self) -> None:
        from sova.llm.models import LLMResult

        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.agent_dispatch.dispatch_runtime_prompt", new_callable=AsyncMock) as mock_llm,
        ):
            mock_llm.return_value = LLMResult(text="resolved", model="test", cost_usd=Decimal("0.01"))
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout="file.py"),  # initial conflicted check (before loop)
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # commit 1 resolved after LLM
                _shell_fail(stderr="could not apply"),  # continue pauses (iter 0 done)
                _shell_ok(stdout="file.py"),  # update conflicted for iter 1
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # commit 2 resolved after LLM
                _shell_fail(stderr="could not apply"),  # continue pauses (loop cap reached)
                _shell_ok(stdout="file.py"),  # update conflicted (consumed before for...else fires)
                _shell_ok(),  # abort
            ]

            result, cost = await rebase_with_conflict_resolution(
                "main", cwd=Path("/repo"), max_attempts=3, max_commits=2
            )

            assert not result.success
            assert result.cause == RebaseFailure.COMMIT_CAP
            assert "commits" in result.error.lower()

    async def test_per_commit_retry_exhaustion_aborts(self) -> None:
        from sova.llm.models import LLMResult

        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.agent_dispatch.dispatch_runtime_prompt", new_callable=AsyncMock) as mock_llm,
        ):
            mock_llm.return_value = LLMResult(text="tried", model="test", cost_usd=Decimal("0.01"))
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout="file.py"),  # initial conflicted check (before loop)
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout="file.py"),  # still conflicted after LLM attempt 1
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout="file.py"),  # still conflicted after LLM attempt 2
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout="file.py"),  # still conflicted after LLM attempt 3 (exhausted)
                _shell_ok(),  # abort
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"), max_attempts=3)

            assert not result.success
            assert result.cause == RebaseFailure.CONFLICTS
            assert "file.py" in result.unresolved_files
            assert "file.py" in result.error

    async def test_continue_fails_when_no_conflicts_breaks(self) -> None:
        """When no conflicted files remain but rebase --continue fails, loop breaks and aborts."""
        from sova.llm.models import LLMResult

        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.agent_dispatch.dispatch_runtime_prompt", new_callable=AsyncMock) as mock_llm,
        ):
            mock_llm.return_value = LLMResult(text="resolved", model="test", cost_usd=Decimal("0.01"))
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout="file.py"),  # commit 1 conflicted
                _shell_ok(),  # stage the resolution
                _shell_ok(stdout=""),  # resolved after LLM
                _shell_fail(stderr="could not apply"),  # continue pauses on commit 2
                _shell_ok(stdout=""),  # no conflicts on commit 2
                _shell_fail(stderr="unexpected error"),  # continue fails anyway
                _shell_ok(),  # abort
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"), max_attempts=3)

            assert not result.success
            assert result.cause == RebaseFailure.GIT
            assert "could not be completed" in result.error

    async def test_stash_command_failure_logs_and_continues(self) -> None:
        """When git stash itself fails, a warning is logged and rebase proceeds without stash guard."""
        with patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_fail(stderr="cannot stash: index unmerged"),  # stash fails
                _shell_ok(),  # rebase succeeds (no pop since stash was never created)
            ]
            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))

        assert result.success
        assert cost == Decimal("0")

    async def test_stash_pop_failure_after_clean_rebase_returns_error(self) -> None:
        """When the stash cannot be applied after a successful rebase, an error is propagated and the entry stays."""
        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.rebase.uuid.uuid4", return_value=MagicMock(hex="1")),
        ):
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="Saved working directory"),  # stash (changes stashed)
                _shell_ok(stdout="ours\0On feat: sova-rebase-1\n"),  # stash list
                _shell_ok(),  # rebase succeeds
                _shell_fail(),  # no untracked files in the stash
                _shell_fail(stderr="CONFLICT (modify/delete): foo.py"),  # stash apply fails
                _shell_ok(stdout="foo.py\n"),  # conflicted files
            ]
            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))

        assert not result.success
        assert result.cause == RebaseFailure.STASH
        assert "Stash restore failed" in result.error
        assert result.unresolved_files == ("foo.py",)

    async def test_llm_failure_aborts_immediately(self) -> None:
        with (
            patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run,
            patch(
                "sova.core.agent_dispatch.dispatch_runtime_prompt",
                new_callable=AsyncMock,
                side_effect=RuntimeError("LLM unavailable"),
            ),
        ):
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout="file.py"),  # initial conflicted check (before loop)
                _shell_ok(),  # abort
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))

            assert not result.success
            assert result.cause == RebaseFailure.RESOLVER
            assert "LLM unavailable" in result.error

    async def test_no_conflicted_files_continue_succeeds(self) -> None:
        """When rebase fails but no files are conflicted, continue should be attempted."""
        with patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout=""),  # _get_conflicted_files returns empty
                _shell_ok(),  # rebase --abort
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))

            assert not result.success
            assert "Rebase failed" in result.error

    async def test_no_conflicted_files_continue_fails_aborts(self) -> None:
        """When no conflicted files remain but continue fails, abort and report error."""
        with patch("sova.git.rebase.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash (nothing to stash)
                _shell_fail(stderr="CONFLICT"),  # rebase fails
                _shell_ok(stdout=""),  # _get_conflicted_files returns empty
                _shell_ok(),  # rebase --abort
            ]

            result, cost = await rebase_with_conflict_resolution("main", cwd=Path("/repo"))

            assert not result.success
            assert result.cause == RebaseFailure.GIT
            assert "Rebase failed" in result.error


# ---------------------------------------------------------------------------
# Git Operations: commit and push
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_stage_all() -> Iterator[AsyncMock]:
    """Stub commit()'s whole-tree add, whose probe runs real git (it has its own real-repo tests)."""
    with patch("sova.git.branch.stage_all_except", new_callable=AsyncMock) as stub:
        yield stub


@pytest.mark.usefixtures("stub_stage_all")
class TestCommit:
    """commit()'s suspicious-file scan now runs through
    sova.git.safety.unstage_suspicious_files(), so its own `run()` calls
    (the staged-name query and the reset) are mocked at that module, not
    sova.git.branch (issue #1260)."""

    async def test_commits_with_message(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="")

                await commit("feat: add login page", cwd=Path("/repo"))

            calls = [c[0] for c in mock_run.call_args_list]
            commit_call = [args for args in calls if "commit" in args]
            assert len(commit_call) >= 1
            assert "feat: add login page" in commit_call[0]

    async def test_commits_specific_files(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="src/app.py\ntests/test_app.py\n")

                await commit("fix: typo", files=["src/app.py", "tests/test_app.py"], cwd=Path("/repo"))

            calls = [c[0] for c in mock_run.call_args_list]
            add_call = [args for args in calls if "add" in args]
            assert len(add_call) >= 1
            assert "src/app.py" in add_call[0]

    async def test_commits_all_when_no_files(self, stub_stage_all: AsyncMock) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="")

                await commit("chore: update", cwd=Path("/repo"))

            # The runtime-path excludes are probed against the repo (tests/test_untracked_collisions.py).
            stub_stage_all.assert_awaited_once_with(RUNTIME_STATE_PATHS, Path("/repo"), extra=())
            assert not [c for c in mock_run.call_args_list if "add" in c[0]]

    async def test_commits_with_no_verify(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="")

                await commit("chore: update", cwd=Path("/repo"), no_verify=True)

            calls = [c[0] for c in mock_run.call_args_list]
            commit_call = [args for args in calls if "commit" in args]
            assert len(commit_call) >= 1
            assert "--no-verify" in commit_call[0]

    async def test_commits_without_no_verify_by_default(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="")

                await commit("chore: update", cwd=Path("/repo"))

            calls = [c[0] for c in mock_run.call_args_list]
            commit_call = [args for args in calls if "commit" in args]
            assert len(commit_call) >= 1
            assert "--no-verify" not in commit_call[0]

    async def test_warns_on_suspicious_staged_files(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout=".venv\n.env\napp.py\n")

                with pytest.raises(RuntimeError, match="Refusing to commit suspicious files"):
                    await commit("chore: update", cwd=Path("/repo"))

    async def test_catches_suspicious_files_in_subdirectories(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="src/.env\nvendor/credentials.json\napp.py\n")

                with pytest.raises(RuntimeError, match="Refusing to commit suspicious files"):
                    await commit("chore: update", cwd=Path("/repo"))

    async def test_warns_on_staged_mcp_json(self) -> None:
        """.mcp.json can hold a plaintext MCP sidecar token (see
        sova/cli/commands/project.py); an autonomous commit must never include it."""
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout=".mcp.json\napp.py\n")

                with pytest.raises(RuntimeError, match="Refusing to commit suspicious files"):
                    await commit("chore: update", cwd=Path("/repo"))

    async def test_raises_when_staged_query_fails(self) -> None:
        """An unverifiable index (e.g. a concurrent index.lock) must fail
        closed, never be read as "nothing suspicious" (issue #1260)."""
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_fail()

                with pytest.raises(RuntimeError, match="Cannot verify"):
                    await commit("chore: update", cwd=Path("/repo"))

    async def test_no_error_on_clean_staged_files(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout="src/app.py\ntests/test.py\n")

                await commit("feat: add app", cwd=Path("/repo"))

            calls = [c[0] for c in mock_run.call_args_list]
            commit_call = [args for args in calls if "commit" in args]
            assert len(commit_call) >= 1


class TestPush:
    async def test_pushes_branch(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "push" in call_args
            assert "feat/login" in call_args

    async def test_pushes_with_force(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", force=True, cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "--force-with-lease" in call_args

    async def test_pushes_with_set_upstream(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", set_upstream=True, cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "-u" in call_args

    async def test_pushes_with_no_verify(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", no_verify=True, cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "--no-verify" in call_args

    async def test_pushes_without_no_verify_by_default(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "--no-verify" not in call_args

    async def test_rejects_empty_branch(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="branch name is empty"):
                await push("", cwd=Path("/repo"))

    async def test_pushes_with_no_github_user_leaves_env_none(self) -> None:
        """No github_user configured: push must inherit the ambient env
        unchanged, matching pre-existing behavior."""
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"))

            assert mock_run.call_args.kwargs["env"] == scrub_check_env()

    async def test_push_and_commit_hooks_do_not_see_the_orchestrator_database_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """git push / git commit run the project's pre-push / pre-commit hooks, so
        SOVA_DATABASE_URL must be absent from the env they get, with or without a resolved GH_TOKEN."""
        monkeypatch.setenv("SOVA_DATABASE_URL", "sqlite+aiosqlite:///pilot.db")
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.resolve_gh_env", new_callable=AsyncMock) as mock_resolve,
            patch("sova.git.safety.run", new_callable=AsyncMock) as mock_safety,
            patch("sova.git.branch.stage_all_except", new_callable=AsyncMock),
        ):
            mock_run.return_value = _shell_ok()
            mock_safety.return_value = _shell_ok(stdout="")

            mock_resolve.return_value = {"GH_TOKEN": "t", "SOVA_DATABASE_URL": "sqlite+aiosqlite:///pilot.db"}
            await push("feat/login", cwd=Path("/repo"), github_user="alice", config=ProjectConfig())
            push_env = mock_run.call_args.kwargs["env"]
            assert "SOVA_DATABASE_URL" not in push_env
            assert push_env["GH_TOKEN"] == "t"

            mock_resolve.return_value = None
            await push("feat/login", cwd=Path("/repo"), github_user="alice")
            assert "SOVA_DATABASE_URL" not in mock_run.call_args.kwargs["env"]

            mock_run.reset_mock()
            await commit("feat: x", cwd=Path("/repo"))
            commit_calls = [c for c in mock_run.call_args_list if "commit" in c[0]]
            assert commit_calls
            assert "SOVA_DATABASE_URL" not in commit_calls[0].kwargs["env"]

    async def test_pushes_resolves_gh_token_for_configured_user(self) -> None:
        """A configured github_user must resolve its GH_TOKEN and forward it
        as the push subprocess's env, so the real `git push` authenticates
        as the same identity check_push_permission() preflighted (relevant
        for HTTPS remotes via gh's git-credential helper, which honors
        GH_TOKEN), instead of silently falling back to whatever ambient
        credential resolves at push time."""
        resolved_env = {"GH_TOKEN": "token-for-alice"}
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.resolve_gh_env", new_callable=AsyncMock, return_value=resolved_env) as mock_resolve,
        ):
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"), github_user="alice")

            mock_resolve.assert_awaited_once_with("alice")
            push_env = dict(mock_run.call_args.kwargs["env"])
            assert PYTEST_WORKERS_ENV_KEY in push_env
            push_env.pop(PYTEST_WORKERS_ENV_KEY)  # the worker cap scrub_check_env() adds, and its source marker
            assert push_env.pop(WORKER_CAP_SOURCE_ENV_KEY) in {"config", "computed"}
            assert push_env == resolved_env

    async def test_pushes_falls_back_to_ambient_env_when_token_unresolved(self) -> None:
        """resolve_gh_env() returns None when token resolution fails (e.g.
        the configured user was never `gh auth login`-ed here); push must
        still proceed under the ambient identity rather than fail."""
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"), github_user="alice")

            assert mock_run.call_args.kwargs["env"] == scrub_check_env()

    async def test_pushes_falls_back_to_ambient_env_when_gh_not_installed(self) -> None:
        """resolve_gh_env() raises OSError (via run()'s create_subprocess_exec)
        when the gh binary is missing. Callers of push() only catch
        RuntimeError, so an uncaught OSError here would crash the whole step
        instead of letting git push through an independently configured HTTPS
        credential helper or SSH key."""
        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.resolve_gh_env", new_callable=AsyncMock, side_effect=FileNotFoundError("gh")),
        ):
            mock_run.return_value = _shell_ok()

            await push("feat/login", cwd=Path("/repo"), github_user="alice")

            assert mock_run.call_args.kwargs["env"] == scrub_check_env()

    async def test_pushes_with_force_and_lease_sha(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", force=True, lease_sha="deadbeef", cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "--force-with-lease=feat/login:deadbeef" in call_args
            assert "--force-with-lease" not in call_args

    async def test_pushes_with_force_and_lease_and_set_upstream(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await push("feat/login", force=True, lease_sha="deadbeef", set_upstream=True, cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert call_args == (
                "git",
                "push",
                "-u",
                "origin",
                "feat/login",
                "--force-with-lease=feat/login:deadbeef",
            )


class TestIsPushRejection:
    @pytest.mark.parametrize(
        "detail",
        [
            "! [rejected] main -> main (non-fast-forward)",
            "hint: Updates were rejected because the remote contains work",
            "! [rejected] feat/x -> feat/x (fetch first)",
            "! [rejected] feat/x -> feat/x (stale info)",
            "NON-FAST-FORWARD",
        ],
    )
    def test_matches_known_rejection_phrasing(self, detail: str) -> None:
        assert is_push_rejection(detail) is True

    @pytest.mark.parametrize(
        "detail",
        [
            "Permission denied (publickey)",
            "Command failed: git push\nExit code: 128\nstderr: fatal: could not read Username",
            "",
        ],
    )
    def test_does_not_match_unrelated_failures(self, detail: str) -> None:
        assert is_push_rejection(detail) is False


class TestCheckBranchDivergence:
    async def test_ancestor_when_remote_reachable_from_head(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # fetch
                _shell_ok(stdout="remote-sha\n"),  # rev-parse FETCH_HEAD
                _shell_ok(stdout="head-sha\n"),  # rev-parse HEAD
                ShellResult(returncode=0, stdout="", stderr=""),  # merge-base --is-ancestor (true)
            ]

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.ANCESTOR
            assert result.remote_sha == "remote-sha"
            assert result.head_sha == "head-sha"

    async def test_diverged_when_remote_not_reachable_from_head(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),
                _shell_ok(stdout="remote-sha\n"),
                _shell_ok(stdout="head-sha\n"),
                ShellResult(returncode=1, stdout="", stderr=""),  # merge-base --is-ancestor (false)
            ]

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.DIVERGED
            assert result.remote_sha == "remote-sha"
            assert result.head_sha == "head-sha"

    async def test_no_remote_ref_on_first_push(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="fatal: couldn't find remote ref feat/login")

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.NO_REMOTE_REF
            assert result.remote_sha is None

    async def test_error_on_unrelated_fetch_failure(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="fatal: unable to access remote")

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.ERROR

    async def test_error_when_rev_parse_fails(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),
                _shell_fail(stderr="fatal: ambiguous argument 'FETCH_HEAD'"),
                _shell_ok(stdout="head-sha\n"),
            ]

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.ERROR

    async def test_error_when_merge_base_fails_unexpectedly(self) -> None:
        """A non-0/1 merge-base exit code (e.g. shallow clone) must be treated
        as an inconclusive error, never as 'diverged'."""
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),
                _shell_ok(stdout="remote-sha\n"),
                _shell_ok(stdout="head-sha\n"),
                ShellResult(returncode=128, stdout="", stderr="fatal: no merge base"),
            ]

            result = await check_branch_divergence("feat/login", cwd=Path("/repo"))

            assert result.status == DivergenceStatus.ERROR


class TestListDroppedCommits:
    async def test_returns_commit_lines(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="abc1234 fix thing\ndef5678 another fix\n")

            dropped = await list_dropped_commits("head-sha", "remote-sha", cwd=Path("/repo"))

            assert dropped == ["abc1234 fix thing", "def5678 another fix"]

    async def test_returns_empty_list_on_failure(self) -> None:
        with patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="fatal: bad object")

            dropped = await list_dropped_commits("head-sha", "remote-sha", cwd=Path("/repo"))

            assert dropped == []


# ---------------------------------------------------------------------------
# Git Operations: PR management
# ---------------------------------------------------------------------------


class TestCreatePR:
    async def test_creates_pr_returns_info(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="https://github.com/user/repo/pull/42\n")

            pr = await create_pr(
                title="feat: add login",
                body="Closes #10",
                base="main",
                head="feat/login",
                repo="user/repo",
            )

            assert pr.number == 42
            assert pr.url == "https://github.com/user/repo/pull/42"

    async def test_creates_pr_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="already exists")

            with pytest.raises(RuntimeError, match="Failed to create PR"):
                await create_pr(
                    title="feat: add login",
                    body="body",
                    base="main",
                    head="feat/login",
                    repo="user/repo",
                )


class TestAssignPR:
    async def test_assigns_pr_to_user(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await assign_pr(42, assignee="xsovad06", repo="user/repo")

            call_args = mock_run.call_args[0]
            assert "pr" in call_args
            assert "edit" in call_args
            assert "--add-assignee" in call_args
            assert "xsovad06" in call_args

    async def test_assign_pr_logs_warning_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not found")

            # Should not raise, just log
            with capture_logs() as logs:
                await assign_pr(42, assignee="xsovad06", repo="user/repo")

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["git.assign_pr.failed"]
        assert warnings[0]["pr"] == 42
        assert warnings[0]["stderr"] == "not found"


class TestFindPRForIssue:
    def setup_method(self) -> None:
        from sova.git import pr
        from sova.supervisor import github_quota

        github_quota._trackers.clear()
        pr._find_pr_cache.clear()

    async def test_finds_pr_by_closes_keyword(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "## Summary\n\nCloses #73",
                    "headRefName": "feat/issue-73",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.number == 82
            call_args = mock_run.call_args[0]
            assert "--search" in call_args

    @staticmethod
    def _body_search_only(body: str):
        """A `run` stand-in where only the body search can see the PR: every `--head` branch lookup is empty.

        A mock that answers every call with the same JSON would let the branch lookup return the PR
        without looking at its body, so a test of the body pattern would pass for the wrong reason.
        """
        pr_json = json.dumps(
            [
                {
                    "number": 83,
                    "url": "https://github.com/user/repo/pull/83",
                    "body": f"## Summary\n\n{body}",
                    "headRefName": "feat/unrelated-branch-name",
                }
            ]
        )

        def _run(*args: str, **kwargs: object):
            return _shell_ok(stdout="[]" if "--head" in args else pr_json)

        return _run

    async def test_finds_pr_whose_closing_reference_is_a_hashless_jira_key(self) -> None:
        """A Jira key needs no '#', and a PR on an unrelated branch name is only linkable by its body."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = self._body_search_only("Closes PROJ-123")

            result = await find_pr_for_issue("PROJ-123", repo="user/repo")

            assert result is not None
            assert result.number == 83

    @pytest.mark.parametrize("body", ["Fixes 73", "Closes 73"])
    async def test_a_hashless_numeric_reference_does_not_link_a_pr(self, body: str) -> None:
        """'Closes 73' is not a GitHub closing reference and could be any number, so only the '#' form links."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = self._body_search_only(body)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None

    async def test_finds_pr_by_branch_name(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 90,
                    "url": "https://github.com/user/repo/pull/90",
                    "body": "Some changes",
                    "headRefName": "feat/issue-73",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.number == 90

    async def test_closing_keyword_preferred_over_epic_part_of_mention(self) -> None:
        """ "Part of #N" is also this repo's own epic-linkage marker, so a
        sub-issue's PR that merely mentions an epic that way must not be
        chosen over another PR in the same result set that actually closes
        it (otherwise the epic would appear to already have a PR, and a
        real PR for it would never get created)."""
        pr_json = json.dumps(
            [
                {
                    "number": 50,
                    "url": "https://github.com/user/repo/pull/50",
                    "body": "## Summary\n- Part of #1300 (epic rollout)",
                    "headRefName": "feat/issue-73",
                },
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "## Issue\n\nCloses #1300",
                    "headRefName": "feat/issue-1300",
                },
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("1300", repo="user/repo")

            assert result is not None
            assert result.number == 82

    async def test_epic_part_of_mention_in_summary_does_not_match(self) -> None:
        """find_pr_for_issue(<epic>) must not adopt a sub-issue's PR that
        merely mentions the epic in "## Summary": the epic is tracked, not
        implemented by any single PR, and the "Part of" match is only valid
        inside the PR's own "## Issue" section."""
        pr_json = json.dumps(
            [
                {
                    "number": 9,
                    "url": "https://github.com/user/repo/pull/9",
                    "body": "## Summary\n- Part of #1300\n\n## Issue\n\nCloses #42",
                    "headRefName": "feat/issue-42",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(stdout=pr_json),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
            ]

            result = await find_pr_for_issue("1300", repo="user/repo")

            assert result is None

    async def test_skips_unrelated_pr(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "Updated 73 modules",
                    "headRefName": "feat/refactor-modules",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(stdout=pr_json),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
            ]

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None

    async def test_returns_none_when_no_pr_found(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None
            assert mock_run.call_count >= 2

    async def test_returns_none_on_body_search_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_fail(stderr="error"),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
            ]

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None

    async def test_returns_first_matching_pr(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "Fixes #73",
                    "headRefName": "feat/issue-73",
                },
                {
                    "number": 80,
                    "url": "https://github.com/user/repo/pull/80",
                    "body": "Closes #73",
                    "headRefName": "feat/issue-73-v2",
                },
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.number == 82

    async def test_find_pr_populates_branch_from_head_ref(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "Closes #73",
                    "headRefName": "feat/issue-73",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.branch == "feat/issue-73"

    async def test_finds_pr_by_part_of_keyword(self) -> None:
        """A 'Part of #N' body (sova/core/steps/_pr_body.py) still dedups as linked,
        even though it deliberately isn't a GitHub auto-close keyword. The branch
        name here deliberately doesn't match the issue, so this only passes if
        the body's "Part of" keyword alone is recognized."""
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "## Issue\n\nPart of #73\n\nNot done in this PR:\n- Some thing",
                    "headRefName": "feat/some-other-branch",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.number == 82

    async def test_falls_back_to_branch_search_when_body_search_empty(self) -> None:
        """JIRA issues: body search fails (no #N), branch search finds the PR."""
        branch_pr_json = json.dumps(
            [
                {
                    "number": 3148,
                    "url": "https://github.com/org/repo/pull/3148",
                    "body": "## JIRA\n\n[PROJ-48809](https://jira.example.com/browse/PROJ-48809)",
                    "headRefName": "feat/issue-48809",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            # Body search returns empty, then 3 concurrent branch lookups
            # (feat/issue-, fix/issue-, issue-) via asyncio.gather
            mock_run.side_effect = [
                _shell_ok(stdout="[]"),
                _shell_ok(stdout=branch_pr_json),
                _shell_ok(stdout="[]"),
                _shell_ok(stdout="[]"),
            ]

            result = await find_pr_for_issue("48809", repo="org/repo")

            assert result is not None
            assert result.number == 3148
            assert mock_run.call_count == 4
            branch_calls = [c for c in mock_run.call_args_list if "--head" in c[0]]
            assert len(branch_calls) == 3

    async def test_branch_fallback_skipped_when_body_search_finds_match(self) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": 82,
                    "url": "https://github.com/user/repo/pull/82",
                    "body": "Closes #73",
                    "headRefName": "feat/issue-73",
                }
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is not None
            assert result.number == 82
            assert mock_run.call_count == 1

    async def test_branch_fallback_returns_none_when_both_empty(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None
            assert mock_run.call_count == 4


class TestResolveLinkedIssue:
    """resolve_linked_issue() (sova/utils/gh.py) must recognize 'Part of #N'
    (sova/core/steps/_pr_body.py's own non-closing marker) alongside the
    GitHub auto-close keywords, so /review-pr resolves to the right issue
    for a PR that only partially satisfies its acceptance criteria."""

    async def test_resolves_closes_keyword(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": "Closes #42"}))
            result = await resolve_linked_issue(99, repo="user/repo")
            assert result == "42"

    async def test_resolves_part_of_marker(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(
                stdout=json.dumps({"body": "Part of #42\n\nNot done in this PR:\n- Some thing"})
            )
            result = await resolve_linked_issue(99, repo="user/repo")
            assert result == "42"

    async def test_closes_preferred_over_epic_part_of_mention(self) -> None:
        """ "Part of #N" also marks epic linkage in this repo; a PR's own
        "Closes #N" must win over an epic mention elsewhere in the body."""
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(
                stdout=json.dumps({"body": "## Summary\n- Part of #1300 (epic rollout)\n\n## Issue\n\nCloses #42"})
            )
            result = await resolve_linked_issue(99, repo="user/repo")
            assert result == "42"

    async def test_part_of_in_issue_section_preferred_over_epic_mention_in_summary(self) -> None:
        """Neither "Part of" reference here is a closing keyword, so a bare
        whole-body search would otherwise return the epic mentioned first in
        "## Summary" instead of the PR's own issue rendered in "## Issue"."""
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(
                stdout=json.dumps(
                    {"body": "## Summary\n- Part of #1300 rollout: adds the parser\n\n## Issue\n\nPart of #42"}
                )
            )
            result = await resolve_linked_issue(99, repo="user/repo")
            assert result == "42"

    async def test_issue_section_wins_over_a_quoted_closing_phrase_earlier_in_the_body(self) -> None:
        """PR #1351: "does not close #12" in Review guidance preceded "Closes #1340" in ## Issue."""
        from sova.utils.gh import resolve_linked_issue

        body = '## Review guidance\n- "does not close #12" still closes #12.\n\n## Issue\n\nCloses #1340\n'
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": body, "headRefName": "feat/issue-1340"}))
            assert await resolve_linked_issue(1351, repo="user/repo") == "1340"

    async def test_branch_issue_breaks_a_tie_between_section_closing_references(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        body = "## Issue\n\nCloses #7\nCloses #1340\n"
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": body, "headRefName": "feat/issue-1340"}))
            assert await resolve_linked_issue(99, repo="user/repo") == "1340"

    async def test_section_part_of_wins_over_a_stray_closing_phrase_outside_the_section(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        body = '## Review guidance\n- "does not close #12" still closes #12.\n\n## Issue\n\nPart of #1340\n'
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": body, "headRefName": "fix/issue-1340"}))
            assert await resolve_linked_issue(99, repo="user/repo") == "1340"

    async def test_part_of_inside_a_code_span_is_ignored(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": "Write `Part of #5` to link.\n"}))
            assert await resolve_linked_issue(99, repo="user/repo") is None

    async def test_returns_none_when_body_has_no_link(self) -> None:
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": None}))
            assert await resolve_linked_issue(99, repo="user/repo") is None

    @pytest.mark.parametrize("response", [_shell_fail(), _shell_ok(stdout="not json"), _shell_ok(stdout="[]")])
    async def test_raises_when_lookup_fails(self, response: ShellResult) -> None:
        """A failed fetch or unparseable body must not read as a PR without a linked issue."""
        from sova.utils.gh import resolve_linked_issue

        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = response
            with pytest.raises(RuntimeError, match="PR #99 body"):
                await resolve_linked_issue(99, repo="user/repo")


class TestClosingKeywordSharing:
    """Every closing-reference pattern builds from one CLOSING_KEYWORDS constant."""

    @pytest.mark.parametrize(
        "keyword",
        ["Closes", "fixes", "RESOLVES", "Close", "Closed", "Fix", "fixed", "Resolve", "resolved"],
    )
    def test_every_pattern_accepts_all_nine_github_keyword_forms(self, keyword: str) -> None:
        from sova.core.steps._pr_body import _closing_keyword_re, _neutralize_inline_closing_keyword
        from sova.utils.gh import CLOSES_RE, closing_pattern_for

        body = f"{keyword} #42"
        assert CLOSES_RE.search(body) is not None
        assert closing_pattern_for("42").search(body) is not None
        assert _closing_keyword_re("42").search(body) is not None
        assert _neutralize_inline_closing_keyword(body, "42") == "addresses #42"

    def test_a_keyword_outside_the_list_matches_no_pattern(self) -> None:
        from sova.utils.gh import CLOSES_RE, closing_pattern_for

        assert CLOSES_RE.search("Addresses #42") is None
        assert closing_pattern_for("42").search("Addresses #42") is None

    def test_per_issue_pattern_binds_to_the_exact_number(self) -> None:
        from sova.utils.gh import closing_pattern_for

        pattern = closing_pattern_for("42")
        assert pattern.search("Closes #42")
        assert pattern.search("Closes #421") is None
        assert pattern.search("Closes #4") is None

    @pytest.mark.parametrize("body", ["Closes 42", "Fixes 42", "fixed 42.", "Fixed 42 flaky tests"])
    def test_per_issue_pattern_needs_the_hash_for_a_numeric_issue(self, body: str) -> None:
        """GitHub does not auto-close on a bare number, and a bare "Fixed 3 tests" is not the PR for #3."""
        from sova.utils.gh import closing_pattern_for

        assert closing_pattern_for("42").search(body) is None

    def test_a_count_in_prose_is_not_a_reference_to_that_issue_number(self) -> None:
        from sova.utils.gh import closing_pattern_for

        assert closing_pattern_for("3").search("Fixed 3 flaky tests") is None
        assert closing_pattern_for("3").search("Fixed #3 flaky tests") is not None

    @pytest.mark.parametrize("body", ["bugfix #12", "disclosed #7", "prefix #12", "unresolved #12"])
    def test_a_keyword_inside_a_longer_word_is_not_a_closing_reference(self, body: str) -> None:
        """No pattern, reader or rewriter, may treat the tail of a longer word as a keyword."""
        from sova.core.steps._pr_body import _closing_keyword_re, _neutralize_inline_closing_keyword
        from sova.utils.gh import CLOSES_RE, closing_pattern_for

        issue = body.rsplit("#", 1)[1]
        assert CLOSES_RE.search(body) is None
        assert closing_pattern_for(issue).search(body) is None
        assert _closing_keyword_re(issue).search(body) is None
        assert _neutralize_inline_closing_keyword(body, issue) == body

    @pytest.mark.parametrize("body", ["Fixes: #42", "closes : #42", "Resolved:  #42"])
    def test_readers_and_rewriter_agree_on_the_optional_colon(self, body: str) -> None:
        """The rewriter always accepted ``Fixes: #42``; a reader that did not left the two disagreeing."""
        from sova.core.steps._pr_body import _closing_keyword_re, _neutralize_inline_closing_keyword
        from sova.utils.gh import CLOSES_RE, closing_pattern_for

        match = CLOSES_RE.search(body)
        assert match is not None
        assert match.group(1) == "42"
        assert closing_pattern_for("42").search(body) is not None
        assert _closing_keyword_re("42").search(body) is not None
        assert _neutralize_inline_closing_keyword(body, "42").startswith("addresses")

    def test_per_issue_pattern_matches_a_jira_key_without_a_hash(self) -> None:
        from sova.utils.gh import closing_pattern_for

        pattern = closing_pattern_for("PROJ-123")
        assert pattern.search("Closes PROJ-123")
        assert pattern.search("Closes PROJ-1234") is None

    def test_closes_re_keeps_the_hash_mandatory(self) -> None:
        """CLOSES_RE captures a numeric GitHub issue, so a bare number is not a reference."""
        from sova.utils.gh import CLOSES_RE

        assert CLOSES_RE.search("Closes 42") is None
        match = CLOSES_RE.search("Fix #42")
        assert match is not None
        assert match.group(1) == "42"


class TestGetPRStatus:
    async def test_returns_pr_status(self) -> None:
        pr_json = json.dumps(
            {
                "number": 42,
                "state": "OPEN",
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "CLEAN",
                "reviewDecision": "APPROVED",
                "url": "https://github.com/user/repo/pull/42",
                "title": "feat: add login",
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            status = await get_pr_status(42, repo="user/repo")

            assert status.number == 42
            assert status.state == "OPEN"
            assert status.mergeable == "MERGEABLE"
            assert status.review_decision == "APPROVED"
            assert status.merge_state == "CLEAN"

    async def test_merge_state_defaults_empty_when_missing(self) -> None:
        pr_json = json.dumps(
            {
                "number": 42,
                "state": "OPEN",
                "mergeable": "MERGEABLE",
                "reviewDecision": "APPROVED",
                "url": "https://github.com/user/repo/pull/42",
                "title": "feat: add login",
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            status = await get_pr_status(42, repo="user/repo")

            assert status.merge_state == ""

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            with pytest.raises(RuntimeError, match="Failed to get PR"):
                await get_pr_status(999, repo="user/repo")


class TestGetPRBody:
    async def test_returns_body(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": "Original body"}))

            body = await get_pr_body(42, repo="user/repo")

            assert body == "Original body"

    async def test_returns_empty_string_when_body_null(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": None}))

            body = await get_pr_body(42, repo="user/repo")

            assert body == ""

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            with pytest.raises(RuntimeError, match="Failed to get body"):
                await get_pr_body(42, repo="user/repo")


class TestGetPRTitleBodyState:
    async def test_returns_title_and_body(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"title": "fix: x", "body": None, "state": "OPEN"}))

            assert await get_pr_title_body_state(42, repo="user/repo") == ("fix: x", "", "OPEN")

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            with pytest.raises(RuntimeError, match="Failed to get title, body and state"):
                await get_pr_title_body_state(42, repo="user/repo")


class TestUpdatePRBody:
    async def test_calls_gh_pr_edit(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await update_pr_body(42, body="New body", repo="user/repo")

            args = mock_run.call_args[0]
            assert args[:5] == ("gh", "pr", "edit", "42", "--repo")
            assert "New body" in args

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            with pytest.raises(RuntimeError, match="Failed to update PR"):
                await update_pr_body(42, body="New body", repo="user/repo")


class TestGetCIChecks:
    async def test_returns_ci_checks(self) -> None:
        checks_json = json.dumps(
            [
                {
                    "name": "tests",
                    "state": "SUCCESS",
                    "link": "https://github.com/runs/1",
                },
                {
                    "name": "lint",
                    "state": "FAILURE",
                    "link": "https://github.com/runs/2",
                },
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 2
            assert checks[0].name == "tests"
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.SUCCESS
            assert checks[1].status == CheckStatus.COMPLETED
            assert checks[1].conclusion == CheckConclusion.FAILURE

    async def test_pending_state_maps_to_in_progress(self) -> None:
        checks_json = json.dumps([{"name": "build", "state": "PENDING", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert checks[0].conclusion is None

    async def test_returns_empty_on_no_checks(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

            checks = await get_ci_checks(42, repo="user/repo")
            assert checks == []

    async def test_returns_none_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            checks = await get_ci_checks(42, repo="user/repo")
            assert checks is None

    async def test_returns_empty_on_no_checks_reported_stderr(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="no checks reported on the 'feat/x' branch\n")

            checks = await get_ci_checks(42, repo="user/repo")
            assert checks == []

    async def test_returns_none_on_transient_failure_stderr(self) -> None:
        """A real fetch failure keeps returning None even though it shares the
        non-zero exit status with the "no checks reported" case, so
        MonitorCIStep's cross-check stays fail-closed for it (#1314)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="HTTP 502: Bad Gateway\n")

            checks = await get_ci_checks(42, repo="user/repo")
            assert checks is None

    async def test_returns_none_on_bad_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="not json")

            checks = await get_ci_checks(42, repo="user/repo")
            assert checks is None

    async def test_skipped_state_maps_to_completed(self) -> None:
        checks_json = json.dumps([{"name": "Fork Gate", "state": "SKIPPED", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.SKIPPED
            assert checks[0].is_completed
            assert not checks[0].is_passed
            assert not checks[0].is_failed

    async def test_timed_out_state_maps_to_failed(self) -> None:
        checks_json = json.dumps([{"name": "Slow Test", "state": "TIMED_OUT", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.TIMED_OUT
            assert checks[0].is_completed
            assert not checks[0].is_passed
            assert checks[0].is_failed

    async def test_action_required_state_maps_to_failed(self) -> None:
        """ACTION_REQUIRED must map the same way via get_ci_checks() (gh pr
        checks) as it does via get_ci_checks_for_sha() (REST check-runs),
        or the two lookup paths classify the same check differently
        (#1175 CodeRabbit review: finding 2)."""
        checks_json = json.dumps([{"name": "Deploy Approval", "state": "ACTION_REQUIRED", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.ACTION_REQUIRED
            assert checks[0].is_completed
            assert not checks[0].is_passed
            assert checks[0].is_failed

    async def test_stale_state_maps_to_neutral(self) -> None:
        checks_json = json.dumps([{"name": "Old Check", "state": "STALE", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.NEUTRAL
            assert not checks[0].is_passed
            assert not checks[0].is_failed

    async def test_queued_state_maps_to_queued(self) -> None:
        checks_json = json.dumps([{"name": "Acme CI Build", "state": "QUEUED", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.QUEUED
            assert checks[0].conclusion is None
            assert not checks[0].is_completed
            assert not checks[0].is_passed
            assert not checks[0].is_failed

    async def test_in_progress_state_maps_correctly(self) -> None:
        checks_json = json.dumps([{"name": "CI Build", "state": "IN_PROGRESS", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert checks[0].conclusion is None
            assert not checks[0].is_completed
            assert not checks[0].is_passed
            assert not checks[0].is_failed

    async def test_neutral_state_maps_to_completed_neutral(self) -> None:
        checks_json = json.dumps([{"name": "Acme CI / integration-tekton", "state": "NEUTRAL", "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.NEUTRAL
            assert checks[0].is_completed
            assert not checks[0].is_passed
            assert not checks[0].is_failed

    async def test_unknown_state_logged_and_defaults_to_in_progress(self) -> None:
        checks_json = json.dumps([{"name": "Mystery", "state": "WEIRD_STATE", "link": ""}])
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.pr.log.warning") as mock_warning,
        ):
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert checks[0].conclusion is None
            mock_warning.assert_called_once_with(
                "git.ci_checks.unknown_state",
                check="Mystery",
                state="WEIRD_STATE",
            )


class TestShaHasWorkflowRuns:
    """Workflow-run corroboration for an empty check list (#1314 CodeRabbit review).

    An empty check list cannot on its own distinguish "CI never triggered
    for this commit" from "the checks have not registered yet", because
    every check lookup reads the same head commit. The workflow-run record
    is created when the workflow is triggered, ahead of its check runs, so
    it is the one independent signal available.
    """

    async def test_returns_false_when_no_runs_exist(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is False
            args = mock_run.await_args.args
            assert args[:3] == ("gh", "run", "list")
            assert "abc123def456" in args

    async def test_returns_true_when_a_run_exists(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps([{"databaseId": 1}]))

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is True

    async def test_returns_none_on_fetch_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="HTTP 502: Bad Gateway\n")

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is None

    async def test_actions_unavailable_reads_as_no_runs(self) -> None:
        """A repository with Actions disabled fails this lookup identically on
        every call, so returning None would leave the caller polling to its
        own timeout for an answer that can never change. Callers only reach
        here after a PR-level lookup against the same repository succeeded,
        so a 404 here is about Actions, not a mistyped repo."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="HTTP 404: Not Found\n")

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is False

    async def test_permission_denied_403_returns_none_not_false(self) -> None:
        """A non-rate-limited 403 (fine-grained token or GitHub App missing
        Actions scope, SAML/SSO or IP-allowlist restriction) means the
        credentials could not read Actions, not that Actions is unavailable
        for the repository, so it must not be read as a confirmed 'no
        runs'."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="HTTP 403: Resource not accessible by personal access token\n")

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is None

    async def test_rate_limit_returns_none_not_false(self) -> None:
        """A 403 from rate limiting must not be read as the Actions-unavailable
        403/404 carve-out: that would report 'no runs' for a commit whose CI
        is still running, just throttled."""
        for stderr in (
            "HTTP 403: API rate limit exceeded for user ID 1\n",
            "HTTP 403: You have exceeded a secondary rate limit\n",
        ):
            with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
                mock_run.return_value = _shell_fail(stderr=stderr)

                assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is None

    async def test_returns_none_on_bad_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="not json")

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is None

    async def test_returns_none_on_non_list_json(self) -> None:
        """`gh run list --json` returns an array; an object means the output is
        not the list this reads, so "no runs" cannot be concluded from it."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout='{"message": "Not Found"}')

            assert await sha_has_workflow_runs("abc123def456", repo="user/repo") is None


class TestGetCIChecksForSha:
    async def test_merges_check_runs_and_statuses(self) -> None:
        check_runs = json.dumps(
            {
                "check_runs": [
                    {
                        "name": "tests",
                        "status": "completed",
                        "conclusion": "success",
                        "details_url": "https://github.com/runs/1",
                        "started_at": "2026-12-24T10:00:00Z",
                        "completed_at": "2026-12-24T10:05:00Z",
                    }
                ]
            }
        )
        statuses = json.dumps(
            {
                "statuses": [
                    {
                        "context": "sonarcloud",
                        "state": "success",
                        "target_url": "https://sonar/1",
                        "created_at": "2026-12-24T11:00:00Z",
                        "updated_at": "2026-12-24T11:05:00Z",
                    },
                ]
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout=statuses)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert len(checks) == 2
            assert [check.started_at for check in checks] == ["2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z"]
            assert [check.completed_at for check in checks] == ["2026-12-24T10:05:00Z", "2026-12-24T11:05:00Z"]
            assert checks[0].name == "tests"
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.SUCCESS
            assert checks[1].name == "sonarcloud"
            assert checks[1].status == CheckStatus.COMPLETED
            assert checks[1].conclusion == CheckConclusion.SUCCESS

            args = mock_run.call_args_list[0][0]
            assert args == (
                "gh",
                "api",
                "repos/user/repo/commits/abc123/check-runs",
                "--method",
                "GET",
                "-f",
                "per_page=100",
            )

    async def test_check_run_queued_and_in_progress(self) -> None:
        check_runs = json.dumps(
            {
                "check_runs": [
                    {"name": "build", "status": "queued", "conclusion": None, "details_url": None},
                    {"name": "deploy", "status": "in_progress", "conclusion": None, "details_url": ""},
                ]
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.QUEUED
            assert checks[0].conclusion is None
            assert checks[0].details_url == ""
            assert checks[1].status == CheckStatus.IN_PROGRESS
            assert checks[1].conclusion is None

    async def test_check_run_stale_conclusion_maps_to_neutral(self) -> None:
        check_runs = json.dumps(
            {"check_runs": [{"name": "old", "status": "completed", "conclusion": "stale", "details_url": ""}]}
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.NEUTRAL

    async def test_check_run_startup_failure_maps_to_failure(self) -> None:
        check_runs = json.dumps(
            {
                "check_runs": [
                    {"name": "build", "status": "completed", "conclusion": "startup_failure", "details_url": ""}
                ]
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.FAILURE
            assert checks[0].is_failed

    async def test_check_run_action_required_is_treated_as_failed(self) -> None:
        """GitHub treats action_required as blocking merge; CICheck.is_failed must agree
        so a poll never reports CI passed while a check is waiting on manual action."""
        check_runs = json.dumps(
            {
                "check_runs": [
                    {
                        "name": "deploy-approval",
                        "status": "completed",
                        "conclusion": "action_required",
                        "details_url": "",
                    }
                ]
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.ACTION_REQUIRED
            assert checks[0].is_failed
            assert not checks[0].is_passed

    async def test_check_run_unknown_conclusion_fails_closed(self) -> None:
        """A completed check run with a conclusion value not in
        _CHECK_RUN_CONCLUSION_MAP (GitHub adding a new value later) must not
        silently land as neither failed nor passed, which would let a poll
        report 'all checks passed' while an unclassified check is blocking.
        It must be logged and defaulted to FAILURE (#1175 CodeRabbit review:
        finding 4)."""
        check_runs = json.dumps(
            {
                "check_runs": [
                    {"name": "build", "status": "completed", "conclusion": "some_future_value", "details_url": ""}
                ]
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.FAILURE
            assert checks[0].is_failed

    async def test_check_run_unknown_status_defaults_to_in_progress(self) -> None:
        """An unrecognized check-run status value defaults to IN_PROGRESS
        (not completed), mirroring get_ci_checks' handling of an unmapped
        state so an unclassified in-flight check never counts as finished
        (#1175 CodeRabbit review: finding 4)."""
        check_runs = json.dumps(
            {"check_runs": [{"name": "build", "status": "some_future_status", "conclusion": None, "details_url": ""}]}
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert not checks[0].is_completed

    async def test_commit_status_unknown_state_defaults_to_in_progress(self) -> None:
        """An unrecognized commit-status state defaults to IN_PROGRESS/None,
        the same safe default as an unmapped check-run status (#1175
        CodeRabbit review: finding 4)."""
        statuses = json.dumps({"statuses": [{"context": "legacy-ci", "state": "weird", "target_url": ""}]})
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout=statuses)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert not checks[0].is_completed

    async def test_commit_status_pending_maps_to_in_progress(self) -> None:
        statuses = json.dumps({"statuses": [{"context": "ci/other", "state": "pending", "target_url": ""}]})
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout=statuses)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.IN_PROGRESS
            assert checks[0].conclusion is None

    async def test_commit_status_error_maps_to_failure(self) -> None:
        statuses = json.dumps({"statuses": [{"context": "ci/other", "state": "error", "target_url": ""}]})
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout=statuses)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == CheckConclusion.FAILURE

    async def test_returns_empty_when_no_checks_registered_yet(self) -> None:
        """A SHA GitHub hasn't registered checks for yet returns [], not None (pending, not a pass)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks == []

    async def test_returns_none_when_check_runs_fetch_fails(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_fail(), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_returns_none_when_status_fetch_fails(self) -> None:
        """A failure on only one of the two endpoints is still an overall fetch failure."""
        check_runs = json.dumps({"check_runs": []})
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=check_runs), _shell_fail()]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_returns_none_on_bad_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="not json"), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_paginates_when_first_page_is_full(self) -> None:
        """A SHA with more than 100 check runs must not silently drop the later pages."""
        page_one = json.dumps(
            {
                "total_count": 101,
                "check_runs": [
                    {"name": f"check-{i}", "status": "completed", "conclusion": "success", "details_url": ""}
                    for i in range(100)
                ],
            }
        )
        page_two = json.dumps(
            {
                "total_count": 101,
                "check_runs": [
                    {"name": "check-100", "status": "completed", "conclusion": "failure", "details_url": ""}
                ],
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=page_one), _shell_ok(stdout="{}"), _shell_ok(stdout=page_two)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert len(checks) == 101
            assert checks[100].name == "check-100"
            assert checks[100].is_failed

            third_call_args = mock_run.call_args_list[2][0]
            assert third_call_args == (
                "gh",
                "api",
                "repos/user/repo/commits/abc123/check-runs",
                "--method",
                "GET",
                "-f",
                "per_page=100",
                "-f",
                "page=2",
            )

    async def test_does_not_paginate_when_total_count_already_reached(self) -> None:
        page_one = json.dumps(
            {
                "total_count": 100,
                "check_runs": [
                    {"name": f"check-{i}", "status": "completed", "conclusion": "success", "details_url": ""}
                    for i in range(100)
                ],
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout=page_one), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert len(checks) == 100
            assert mock_run.call_count == 2

    async def test_returns_none_when_check_run_page_cap_exceeded(self) -> None:
        """Hitting the page cap must return None, not a truncated list: a
        partial result could report 'all completed' while an unfetched check
        is still pending or failing (#1175 CodeRabbit review: finding 4)."""
        full_page = json.dumps(
            {
                "total_count": 10_000,
                "check_runs": [
                    {"name": f"check-{i}", "status": "completed", "conclusion": "success", "details_url": ""}
                    for i in range(100)
                ],
            }
        )
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.pr._MAX_CHECK_PAGES", 2),
        ):
            mock_run.side_effect = [_shell_ok(stdout=full_page), _shell_ok(stdout="{}"), _shell_ok(stdout=full_page)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_paginates_commit_statuses_past_first_page(self) -> None:
        """A SHA with more than 100 commit statuses must not be silently
        truncated to the first page (#1175 CodeRabbit review: finding 4)."""
        page_one = json.dumps(
            {
                "total_count": 101,
                "statuses": [{"context": f"ctx-{i}", "state": "success", "target_url": ""} for i in range(100)],
            }
        )
        page_two = json.dumps(
            {
                "total_count": 101,
                "statuses": [{"context": "ctx-100", "state": "failure", "target_url": ""}],
            }
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout=page_one), _shell_ok(stdout=page_two)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert len(checks) == 101
            assert checks[100].name == "ctx-100"
            assert checks[100].is_failed

    async def test_returns_none_when_status_page_cap_exceeded(self) -> None:
        full_page = json.dumps(
            {
                "total_count": 10_000,
                "statuses": [{"context": f"ctx-{i}", "state": "success", "target_url": ""} for i in range(100)],
            }
        )
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.pr._MAX_CHECK_PAGES", 2),
        ):
            mock_run.side_effect = [_shell_ok(stdout="{}"), _shell_ok(stdout=full_page), _shell_ok(stdout=full_page)]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_raises_unknown_commit_error_when_both_endpoints_confirm(self) -> None:
        """A SHA GitHub has no record of at all (404/422 on BOTH check-runs
        and commit-status) must be distinguished from a transient fetch
        failure, since retrying it can never succeed. Corroboration from
        both endpoints is required: either endpoint alone succeeding proves
        the commit exists (#1175 CodeRabbit review: finding 2)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_fail(stderr="gh: No commit found for SHA: abc123 (HTTP 422)"),
                _shell_fail(stderr="gh: Not Found (HTTP 404)"),
            ]

            with pytest.raises(UnknownCommitError):
                await get_ci_checks_for_sha("abc123", repo="user/repo")

    async def test_does_not_raise_when_only_check_runs_endpoint_reports_404(self) -> None:
        """A 404/422 on check-runs alone, with status succeeding, proves the
        commit exists: that is a Checks API hiccup, not a missing commit, so
        it must return None and be retried like any other transient failure
        (#1175 CodeRabbit review: finding 2)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_fail(stderr="gh: No commit found for SHA: abc123 (HTTP 422)"),
                _shell_ok(stdout="{}"),
            ]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_does_not_raise_when_only_one_failure_carries_404_signature(self) -> None:
        """Both calls failing is not enough on its own: the 404/422 'no such
        commit' signature must be confirmed on BOTH endpoints, not just one,
        or a mixed pair (one 404, one unrelated transient error such as a
        network reset) is misclassified as 'commit does not exist' instead of
        a retryable failure. This is the corroboration contract the
        function's own docstring and the UnknownCommitError class docstring
        already promise (#1175 CodeRabbit review round 4, finding 3)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_fail(stderr="gh: Not Found (HTTP 404)"),
                _shell_fail(stderr="dial tcp: connection reset by peer"),
            ]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_does_not_raise_when_only_status_endpoint_reports_404(self) -> None:
        """A 404 on the commit-status endpoint alone, with check-runs
        succeeding, proves the commit exists and must not be classified as
        unknown (#1175 CodeRabbit review: finding 2)."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(stdout="{}"),
                _shell_fail(stderr="gh: Not Found (HTTP 404)"),
            ]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None

    async def test_transient_failure_still_returns_none_not_raise(self) -> None:
        """A generic fetch failure (no 404/422/"no commit found" signature)
        must stay the pre-existing None contract so callers keep retrying."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_fail(stderr="network error"), _shell_ok(stdout="{}")]

            checks = await get_ci_checks_for_sha("abc123", repo="user/repo")

            assert checks is None


# ---------------------------------------------------------------------------
# CI failure log fetching
# ---------------------------------------------------------------------------


class TestParseRunId:
    def test_extracts_run_id_from_actions_url(self) -> None:
        url = "https://github.com/owner/repo/actions/runs/123456/job/789"
        assert _parse_run_id(url) == "123456"

    def test_returns_none_for_non_actions_url(self) -> None:
        assert _parse_run_id("https://example.com/status") is None

    def test_returns_none_for_empty_url(self) -> None:
        assert _parse_run_id("") is None

    def test_handles_url_with_runs_at_end(self) -> None:
        url = "https://github.com/o/r/actions/runs"
        assert _parse_run_id(url) is None

    def test_strips_query_params_from_run_id(self) -> None:
        url = "https://github.com/o/r/actions/runs/12345?check_suite_focus=true"
        assert _parse_run_id(url) == "12345"

    def test_rejects_non_digit_run_id(self) -> None:
        url = "https://github.com/o/r/actions/runs/not-a-number/job/1"
        assert _parse_run_id(url) is None


class TestGetCIFailureLogs:
    async def test_fetches_logs_for_failed_checks(self) -> None:
        checks = [
            CICheck(
                name="Tests",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/111/job/1",
            ),
            CICheck(
                name="Lint",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/222/job/2",
            ),
        ]
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.utils.gh.run", new_callable=AsyncMock, return_value=_shell_ok()),
        ):
            mock_run.side_effect = [
                _shell_ok(stdout="ERROR: test failed"),
                _shell_ok(stdout="WARNING: unused import"),
            ]
            result = await get_ci_failure_logs(checks, repo="o/r")
        assert "=== Tests (run 111) ===" in result
        assert "ERROR: test failed" in result
        assert "=== Lint (run 222) ===" in result
        assert mock_run.call_count == 2

    async def test_deduplicates_by_run_id(self) -> None:
        checks = [
            CICheck(
                name="A",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/111/job/1",
            ),
            CICheck(
                name="B",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/111/job/2",
            ),
        ]
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.utils.gh.run", new_callable=AsyncMock, return_value=_shell_ok()),
        ):
            mock_run.return_value = _shell_ok(stdout="log output")
            await get_ci_failure_logs(checks, repo="o/r")
        assert mock_run.call_count == 1

    async def test_skips_checks_without_run_id(self) -> None:
        checks = [
            CICheck(
                name="X",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://example.com/no-run-id",
            ),
        ]
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.utils.gh.run", new_callable=AsyncMock, return_value=_shell_ok()),
        ):
            result = await get_ci_failure_logs(checks, repo="o/r")
        assert result == ""
        mock_run.assert_not_awaited()

    async def test_respects_max_log_chars(self) -> None:
        checks = [
            CICheck(
                name="T",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/1/job/1",
            ),
        ]
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.utils.gh.run", new_callable=AsyncMock, return_value=_shell_ok()),
        ):
            mock_run.return_value = _shell_ok(stdout="x" * 10000)
            result = await get_ci_failure_logs(checks, repo="o/r", max_log_chars=200)
        assert len(result) <= 200

    async def test_handles_fetch_failure_gracefully(self) -> None:
        checks = [
            CICheck(
                name="T",
                status=CheckStatus.COMPLETED,
                conclusion=CheckConclusion.FAILURE,
                details_url="https://github.com/o/r/actions/runs/1/job/1",
            ),
        ]
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
            patch("sova.utils.gh.run", new_callable=AsyncMock, return_value=_shell_ok()),
        ):
            mock_run.return_value = _shell_fail()
            result = await get_ci_failure_logs(checks, repo="o/r")
        assert result == ""


# ---------------------------------------------------------------------------
# Worktree management
# ---------------------------------------------------------------------------


class TestCreateWorktree:
    async def test_creates_worktree(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.worktree.Path.mkdir"):
                with patch("sova.git.worktree.Path.exists", return_value=False):
                    with patch("sova.git.worktree._copy_worktree_files"):
                        with patch("sova.git.worktree._copy_claude_artifacts"):
                            with patch("sova.git.worktree._ensure_compose_project_name"):
                                info = await create_worktree(
                                    issue_id="42",
                                    branch="feat/login",
                                    base_branch="main",
                                    project_dir=Path("/repo"),
                                )

                                assert isinstance(info, WorktreeInfo)
                                assert info.issue_id == "42"
                                assert info.branch == "feat/login"
                                assert ".claude/worktrees" in str(info.path)
                                mock_run.assert_called()

    async def test_worktree_path_includes_issue_id(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.worktree.Path.mkdir"):
                with patch("sova.git.worktree.Path.exists", return_value=False):
                    with patch("sova.git.worktree._copy_worktree_files"):
                        with patch("sova.git.worktree._copy_claude_artifacts"):
                            with patch("sova.git.worktree._ensure_compose_project_name"):
                                info = await create_worktree(
                                    issue_id="42",
                                    branch="feat/login",
                                    base_branch="main",
                                    project_dir=Path("/repo"),
                                )

                                assert "42" in str(info.path)

    async def test_reuses_existing_branch(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.run_checked", new_callable=AsyncMock) as mock_run_checked,
        ):
            # First call (git worktree add -b) fails with "already exists"
            mock_run.return_value = _shell_fail(stderr="fatal: a branch named 'feat/login' already exists")
            mock_run_checked.return_value = _shell_ok()
            with patch("sova.git.worktree.Path.mkdir"):
                with patch("sova.git.worktree.Path.exists", return_value=False):
                    with patch("sova.git.worktree._copy_worktree_files"):
                        with patch("sova.git.worktree._copy_claude_artifacts"):
                            with patch("sova.git.worktree._ensure_compose_project_name"):
                                info = await create_worktree(
                                    issue_id="42",
                                    branch="feat/login",
                                    base_branch="main",
                                    project_dir=Path("/repo"),
                                )

                                assert isinstance(info, WorktreeInfo)
                                assert info.branch == "feat/login"
                                # run_checked should have been called for the fallback (without -b)
                                mock_run_checked.assert_called_once()

    async def test_reuse_copies_claude_artifacts(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree_path = project / ".claude" / "worktrees" / "42"
        worktree_path.mkdir(parents=True)

        # Set up .claude/commands in project (simulating post-creation install)
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "simplify.md").write_text("# simplify")

        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            # First call: git rev-parse HEAD -> correct branch
            # Second call: git rev-list count -> 0 (not ahead)
            mock_run.side_effect = [
                _shell_ok(stdout="feat/login\n"),
                _shell_ok(stdout="0\n"),
            ]

            info = await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=project,
            )

        assert info.branch == "feat/login"
        assert (worktree_path / ".claude" / "commands" / "simplify.md").read_text() == "# simplify"


class TestCreateWorktreePathValidation:
    async def test_rejects_dotdot_in_issue_id(self) -> None:
        with pytest.raises(ValueError, match="path traversal"):
            await create_worktree(
                issue_id="../escape",
                branch="feat/x",
                base_branch="main",
                project_dir=Path("/repo"),
            )

    async def test_rejects_slash_in_issue_id(self) -> None:
        with pytest.raises(ValueError, match="path traversal"):
            await create_worktree(
                issue_id="foo/bar",
                branch="feat/x",
                base_branch="main",
                project_dir=Path("/repo"),
            )

    async def test_rejects_absolute_issue_id(self) -> None:
        with pytest.raises(ValueError, match="path traversal"):
            await create_worktree(
                issue_id="/etc/passwd",
                branch="feat/x",
                base_branch="main",
                project_dir=Path("/repo"),
            )


class TestCopyWorktreeFilesValidation:
    def test_skips_path_traversal_in_source(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (project / "safe.txt").write_text("ok")

        _copy_worktree_files(project, worktree, ["../escape.txt", "safe.txt"])

        assert (worktree / "safe.txt").exists()
        assert not (worktree / "escape.txt").exists()

    def test_skips_path_traversal_in_dest(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (project / "safe.txt").write_text("ok")

        _copy_worktree_files(project, worktree, ["safe.txt"])

        assert (worktree / "safe.txt").exists()


class TestCopyClaudeArtifacts:
    def test_copies_commands_and_rules(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        claude = project / ".claude"
        (claude / "commands").mkdir(parents=True)
        (claude / "commands" / "develop.md").write_text("# dev")
        (claude / "rules").mkdir()
        (claude / "rules" / "arch.md").write_text("# arch")

        _copy_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "commands" / "develop.md").read_text() == "# dev"
        assert (worktree / ".claude" / "rules" / "arch.md").read_text() == "# arch"

    def test_copies_claude_files(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        claude = project / ".claude"
        claude.mkdir(parents=True)
        (claude / "settings.local.json").write_text("{}")
        (claude / "settings.json").write_text('{"hooks": {}}')

        _copy_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "settings.local.json").read_text() == "{}"
        assert (worktree / ".claude" / "settings.json").read_text() == '{"hooks": {}}'

    def test_does_not_copy_claude_dir_claude_md(self, tmp_path: Path) -> None:
        """CLAUDE.md lives at the project root, not under .claude/; a stray .claude/CLAUDE.md is not an artifact."""
        project = tmp_path / "project"
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        claude = project / ".claude"
        claude.mkdir(parents=True)
        (claude / "CLAUDE.md").write_text("not the real artifact")

        _copy_claude_artifacts(project, worktree)

        assert not (worktree / ".claude" / "CLAUDE.md").exists()

    def test_copies_root_claude_md(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (project / "CLAUDE.md").write_text("root instructions")

        _copy_claude_artifacts(project, worktree)

        assert (worktree / "CLAUDE.md").read_text() == "root instructions"

    def test_noop_when_no_claude_dir(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        _copy_claude_artifacts(project, worktree)

        assert not (worktree / ".claude").exists()

    def test_skips_missing_subdirs(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        claude = project / ".claude"
        (claude / "commands").mkdir(parents=True)
        (claude / "commands" / "test.md").write_text("# test")

        _copy_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "commands" / "test.md").exists()
        assert not (worktree / ".claude" / "rules").exists()
        assert not (worktree / ".claude" / "agent-memory").exists()


class TestCleanupWorktree:
    async def test_removes_worktree(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()

            await cleanup_worktree(Path("/repo/.claude/worktrees/42"), cwd=Path("/repo"))

            call_args = mock_run.call_args[0]
            assert "worktree" in call_args
            assert "remove" in call_args


class TestPreservePartialWork:
    """preserve_partial_work() (issue #978, revised in #1260): shared by WorkflowEngine
    timeout preservation and the sova run SIGTERM handler.

    Commits (not just stages) so the work survives worktree cleanup and
    stash cycles on the next attempt. The message uses a conventional-commit
    type and scope (``chore(core): ...``) so it passes
    invariants/commit-format.sh, unlike the earlier ``wip:`` message.
    """

    async def test_commits_modified_tracked_file(self, tmp_path: Path) -> None:
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        test_file.write_text("modified")

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is True
        log_result = await run("git", "log", "--oneline", cwd=tmp_path)
        lines = log_result.stdout.strip().splitlines()
        assert len(lines) == 2
        assert "chore(core): preserve partial work from sigterm" in lines[0]
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "test.txt" in committed.stdout

    async def test_commits_new_untracked_file(self, tmp_path: Path) -> None:
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        (tmp_path / "test.txt").write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        (tmp_path / "new_file.py").write_text("new content")

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is True
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "new_file.py" in committed.stdout

    @pytest.mark.parametrize("agent_file", [".claude/commands/develop.md", ".agent-summary.md"])
    async def test_excludes_agent_artifacts(self, tmp_path: Path, agent_file: str) -> None:
        """Mirrored agent infrastructure and an agent's own notes are never
        the task's work: neither may be swept into `git add -A` and reported
        as preserved partial work (issues #1260, #1763)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        (tmp_path / "test.txt").write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        await run("git", "config", "core.excludesFile", os.devnull, cwd=tmp_path)
        (tmp_path / agent_file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / agent_file).write_text("agent file")

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is False
        status = await run("git", "status", "--porcelain", "--untracked-files=all", cwd=tmp_path)
        assert agent_file in status.stdout

    async def test_commits_an_edit_to_a_tracked_file_under_a_note_prefix(self, tmp_path: Path) -> None:
        """A project may track `.agent-*` or `.agents/` files: an edit to one is work, a new note is not (#1763)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run_checked

        await run_checked("git", "init", cwd=tmp_path)
        await run_checked("git", "config", "user.name", "Test", cwd=tmp_path)
        await run_checked("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run_checked("git", "config", "core.excludesFile", os.devnull, cwd=tmp_path)
        tracked = [".agent-rules.md", ".agents/plugins/x.json"]
        for path in tracked:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text("tracked\n")
        await run_checked("git", "add", "-A", cwd=tmp_path)
        await run_checked("git", "commit", "-m", "initial", cwd=tmp_path)
        for path in [*tracked, ".agent-summary.md"]:
            (tmp_path / path).write_text("new\n")
        await run_checked("git", "add", ".agent-summary.md", cwd=tmp_path)

        assert await preserve_partial_work(tmp_path, "sigterm") is True

        committed = await run_checked("git", "show", "--name-only", "--format=", "HEAD", cwd=tmp_path)
        assert committed.stdout.split() == tracked
        status = await run_checked("git", "status", "--porcelain", cwd=tmp_path)
        assert status.stdout.split() == ["??", ".agent-summary.md"]

    async def test_leaves_a_suspicious_tracked_file_under_a_note_prefix_unstaged(self, tmp_path: Path) -> None:
        """A non-ASCII directory, which git quotes in the output the final suspicious-file scan reads (#1763)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run_checked

        await run_checked("git", "init", cwd=tmp_path)
        await run_checked("git", "config", "user.name", "Test", cwd=tmp_path)
        await run_checked("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run_checked("git", "config", "core.excludesFile", os.devnull, cwd=tmp_path)
        secret = tmp_path / ".agents" / "caf\u00e9" / ".env"
        secret.parent.mkdir(parents=True)
        secret.write_text("OLD=1\n")
        await run_checked("git", "add", "-A", cwd=tmp_path)
        await run_checked("git", "commit", "-m", "initial", cwd=tmp_path)
        secret.write_text("NEW=2\n")
        (tmp_path / "src.py").write_text("work\n")

        assert await preserve_partial_work(tmp_path, "sigterm") is True

        committed = await run_checked("git", "show", "--name-only", "--format=", "HEAD", cwd=tmp_path)
        assert committed.stdout.split() == ["src.py"]

    async def test_keeps_the_destination_of_a_staged_move_under_a_note_prefix(self, tmp_path: Path) -> None:
        """Without it the commit would record the deletion alone (#1763)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run_checked

        await run_checked("git", "init", cwd=tmp_path)
        await run_checked("git", "config", "user.name", "Test", cwd=tmp_path)
        await run_checked("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run_checked("git", "config", "core.excludesFile", os.devnull, cwd=tmp_path)
        (tmp_path / "plugin.json").write_text("{}\n")
        await run_checked("git", "add", "-A", cwd=tmp_path)
        await run_checked("git", "commit", "-m", "initial", cwd=tmp_path)
        (tmp_path / ".agents").mkdir()
        await run_checked("git", "mv", "plugin.json", ".agents/plugin.json", cwd=tmp_path)

        assert await preserve_partial_work(tmp_path, "sigterm") is True

        tracked = await run_checked("git", "ls-tree", "-r", "--name-only", "HEAD", cwd=tmp_path)
        assert tracked.stdout.split() == [".agents/plugin.json"]

    async def test_commits_the_first_work_of_a_repository_without_commits(self, tmp_path: Path) -> None:
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run_checked

        await run_checked("git", "init", cwd=tmp_path)
        await run_checked("git", "config", "user.name", "Test", cwd=tmp_path)
        await run_checked("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run_checked("git", "config", "core.excludesFile", os.devnull, cwd=tmp_path)
        (tmp_path / "src.py").write_text("work\n")
        (tmp_path / ".agent-summary.md").write_text("note\n")

        assert await preserve_partial_work(tmp_path, "sigterm") is True

        committed = await run_checked("git", "show", "--name-only", "--format=", "HEAD", cwd=tmp_path)
        assert committed.stdout.split() == ["src.py"]

    async def test_excludes_large_dependency_tree_from_add(self, tmp_path: Path) -> None:
        """A suspicious directory (e.g. `node_modules`) must never be staged
        in the first place, not just cleaned up afterward (issue #1260)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        (tmp_path / "test.txt").write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        nested_nm = tmp_path / "frontend" / "node_modules"
        nested_nm.mkdir(parents=True)
        (nested_nm / "pkg.js").write_text("x")
        (tmp_path / "test.txt").write_text("modified")

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is True
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "test.txt" in committed.stdout
        assert "node_modules" not in committed.stdout
        status = await run("git", "status", "--porcelain", "--untracked-files=all", cwd=tmp_path)
        assert "frontend/node_modules/pkg.js" in status.stdout

    async def test_no_staged_changes_returns_false(self, tmp_path: Path) -> None:
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is False

    async def test_not_a_git_repo_returns_false(self, tmp_path: Path) -> None:
        from sova.git.worktree import preserve_partial_work

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is False

    async def test_none_work_dir_returns_false(self) -> None:
        from sova.git.worktree import preserve_partial_work

        result = await preserve_partial_work(None, "sigterm")

        assert result is False

    async def test_excludes_suspicious_file_while_keeping_legit_changes(self, tmp_path: Path) -> None:
        """A credentials-like file must never be committed as "partial work",
        mirroring branch.commit()'s suspicious-file guard (issue #1260)."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        test_file.write_text("modified")
        (tmp_path / "credentials.json").write_text('{"token": "secret"}')

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is True
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "test.txt" in committed.stdout
        assert "credentials.json" not in committed.stdout
        untracked = await run("git", "status", "--porcelain", cwd=tmp_path)
        assert "credentials.json" in untracked.stdout

    async def test_only_suspicious_file_staged_returns_false(self, tmp_path: Path) -> None:
        """When the only change is a suspicious file, unstaging it must leave
        nothing staged, so the function reports False rather than True."""
        from sova.git.worktree import preserve_partial_work
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test User", cwd=tmp_path)
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        (tmp_path / "credentials.json").write_text('{"token": "secret"}')

        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is False


class TestListWorktrees:
    async def test_lists_worktrees(self) -> None:
        worktree_output = "/repo 0000000 [main]\n/repo/.claude/worktrees/42 abc1234 [feat/login]\n"
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=worktree_output)

            worktrees = await list_worktrees(cwd=Path("/repo"))

            assert len(worktrees) == 2

    async def test_returns_empty_on_failure(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            worktrees = await list_worktrees(cwd=Path("/repo"))
            assert worktrees == []


class TestFindWorktreeByBranch:
    _PORCELAIN = (
        "worktree /repo\n"
        "HEAD abc1234\n"
        "branch refs/heads/main\n"
        "\n"
        "worktree /repo/.claude/worktrees/42\n"
        "HEAD def5678\n"
        "branch refs/heads/feat/login\n"
        "\n"
    )

    async def test_finds_existing_branch(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=self._PORCELAIN)
            result = await find_worktree_by_branch("feat/login", cwd=Path("/repo"))
            assert result == Path("/repo/.claude/worktrees/42")

    async def test_finds_main_branch(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=self._PORCELAIN)
            result = await find_worktree_by_branch("main", cwd=Path("/repo"))
            assert result == Path("/repo")

    async def test_returns_none_for_missing_branch(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=self._PORCELAIN)
            result = await find_worktree_by_branch("feat/nonexistent", cwd=Path("/repo"))
            assert result is None

    async def test_returns_none_on_git_failure(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()
            result = await find_worktree_by_branch("main", cwd=Path("/repo"))
            assert result is None

    async def test_handles_detached_head(self) -> None:
        porcelain = "worktree /repo/.claude/worktrees/99\nHEAD abc1234\ndetached\n\n"
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=porcelain)
            result = await find_worktree_by_branch("feat/something", cwd=Path("/repo"))
            assert result is None

    @pytest.mark.parametrize(
        "branch,expected_path",
        [
            ("feat/FOO-123/add-feature", "/repo/.claude/worktrees/1"),
            ("user/name/WIP", "/repo/.claude/worktrees/2"),
            ("release/v1.0", "/repo/.claude/worktrees/3"),
        ],
    )
    async def test_special_branch_names(self, branch: str, expected_path: str) -> None:
        porcelain = f"worktree {expected_path}\nHEAD abc1234\nbranch refs/heads/{branch}\n\n"
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=porcelain)
            result = await find_worktree_by_branch(branch, cwd=Path("/repo"))
            assert result == Path(expected_path)


class TestResolveWorktreeConflict:
    async def test_no_conflict(self) -> None:
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            # prune succeeds, porcelain shows no match
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout="worktree /repo\nHEAD abc\nbranch refs/heads/main\n\n"),
            ]
            result = await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))
            assert result is None

    async def test_removes_stale_worktree(self) -> None:
        wt_path = Path("/repo/.claude/worktrees/42")
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch.object(Path, "exists", return_value=True),
            patch("sova.git.worktree.check_worktree_active_agent", new_callable=AsyncMock) as mock_check,
        ):
            porcelain = "worktree /repo/.claude/worktrees/42\nHEAD def5678\nbranch refs/heads/feat/login\n\n"
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_ok(stdout="/repo\n"),  # git rev-parse --show-toplevel
                _shell_ok(),  # git worktree remove --force
            ]
            mock_check.return_value = None  # no active agent
            result = await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))
            assert result == wt_path
            mock_check.assert_awaited_once()

    async def test_raises_on_main_worktree(self) -> None:
        """Raise RuntimeError for main worktree conflicts: cannot auto-resolve."""
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            porcelain = "worktree /repo\nHEAD abc1234\nbranch refs/heads/main\n\n"
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_ok(stdout="/repo\n"),  # git rev-parse --show-toplevel
            ]
            with pytest.raises(RuntimeError, match="main worktree"):
                await resolve_worktree_conflict("main", cwd=Path("/repo"))
            # Must NOT have called cleanup_worktree (no remove call)
            remove_calls = [c for c in mock_run.call_args_list if "remove" in c[0]]
            assert remove_calls == []

    async def test_raises_on_toplevel_failure(self) -> None:
        """Fail-closed: if rev-parse --show-toplevel fails, refuse to remove."""
        porcelain = "worktree /repo/.claude/worktrees/42\nHEAD def5678\nbranch refs/heads/feat/login\n\n"
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_fail(stderr="fatal: not a git repository"),  # git rev-parse --show-toplevel
            ]
            with pytest.raises(RuntimeError, match="Cannot verify repository root"):
                await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))
            # Must NOT have called cleanup_worktree (no remove call)
            remove_calls = [c for c in mock_run.call_args_list if "remove" in str(c)]
            assert remove_calls == []

    async def test_handles_stale_ref_no_directory(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch.object(Path, "exists", return_value=False),
        ):
            porcelain = "worktree /repo/.claude/worktrees/42\nHEAD def5678\nbranch refs/heads/feat/login\n\n"
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_ok(stdout="/repo\n"),  # git rev-parse --show-toplevel
            ]
            result = await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))
            assert result == Path("/repo/.claude/worktrees/42")

    async def test_refuses_removal_when_agent_active(self) -> None:
        """Do not remove a worktree that an agent with a live PID is using."""
        import os

        porcelain = "worktree /repo/.claude/worktrees/42\nHEAD def5678\nbranch refs/heads/feat/login\n\n"

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch.object(Path, "exists", return_value=True),
            patch("sova.git.worktree.check_worktree_active_agent", new_callable=AsyncMock) as mock_check,
        ):
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_ok(stdout="/repo\n"),  # git rev-parse --show-toplevel
            ]
            mock_check.return_value = os.getpid()  # simulate live agent

            with pytest.raises(RuntimeError, match="actively using"):
                await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))

            # cleanup_worktree must NOT have been called
            remove_calls = [c for c in mock_run.call_args_list if "remove" in c[0]]
            assert remove_calls == []

    async def test_raises_on_db_failure(self) -> None:
        """Fail-closed: DB query failure blocks worktree removal."""
        porcelain = "worktree /repo/.claude/worktrees/42\nHEAD def5678\nbranch refs/heads/feat/login\n\n"

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch.object(Path, "exists", return_value=True),
            patch(
                "sova.git.worktree.check_worktree_active_agent",
                new_callable=AsyncMock,
                side_effect=RuntimeError("DB query failed"),
            ),
        ):
            mock_run.side_effect = [
                _shell_ok(),  # git worktree prune
                _shell_ok(stdout=porcelain),  # git worktree list --porcelain
                _shell_ok(stdout="/repo\n"),  # git rev-parse --show-toplevel
            ]

            with pytest.raises(RuntimeError, match="DB query failed"):
                await resolve_worktree_conflict("feat/login", cwd=Path("/repo"))

            # cleanup_worktree must NOT have been called
            remove_calls = [c for c in mock_run.call_args_list if "remove" in c[0]]
            assert remove_calls == []


class TestCheckWorktreeActiveAgent:
    """Tests for check_worktree_active_agent()."""

    @staticmethod
    def _make_session_mock(runs: list) -> AsyncMock:
        """Create a mock get_session that returns runs from execute()."""
        from unittest.mock import MagicMock

        mock_session = AsyncMock()
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = runs
        mock_exec_result = MagicMock()
        mock_exec_result.scalars.return_value = mock_scalars
        mock_session.execute = AsyncMock(return_value=mock_exec_result)

        # get_session is async, returns async context manager
        mock_get_session = AsyncMock()
        mock_get_session.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_get_session.return_value.__aexit__ = AsyncMock(return_value=False)
        return mock_get_session

    @staticmethod
    def _make_run_record(worktree_path: str, pid: int) -> object:
        from unittest.mock import MagicMock

        record = MagicMock()
        record.worktree_path = worktree_path
        record.pid = pid
        return record

    async def test_returns_none_when_no_matching_runs(self) -> None:
        mock_gs = self._make_session_mock([])
        with patch("sova.git.worktree.get_session", mock_gs):
            result = await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))
        assert result is None

    async def test_returns_pid_when_active_agent_found(self) -> None:
        record = self._make_run_record("/repo/.claude/worktrees/42", 99999)
        mock_gs = self._make_session_mock([record])
        with (
            patch("sova.git.worktree.get_session", mock_gs),
            patch("os.kill") as mock_kill,
        ):
            mock_kill.return_value = None
            result = await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))
        assert result == 99999

    async def test_skips_dead_pid(self) -> None:
        record = self._make_run_record("/repo/.claude/worktrees/42", 99999)
        mock_gs = self._make_session_mock([record])
        with (
            patch("sova.git.worktree.get_session", mock_gs),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            result = await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))
        assert result is None

    async def test_returns_pid_on_permission_error(self) -> None:
        record = self._make_run_record("/repo/.claude/worktrees/42", 99999)
        mock_gs = self._make_session_mock([record])
        with (
            patch("sova.git.worktree.get_session", mock_gs),
            patch("os.kill", side_effect=PermissionError),
        ):
            result = await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))
        assert result == 99999

    async def test_raises_on_db_failure(self) -> None:
        mock_gs = AsyncMock(side_effect=RuntimeError("DB down"))
        with patch("sova.git.worktree.get_session", mock_gs):
            with pytest.raises(RuntimeError, match="Cannot verify worktree safety"):
                await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))

    async def test_returns_none_for_non_matching_path(self) -> None:
        record = self._make_run_record("/other/path", 99999)
        mock_gs = self._make_session_mock([record])
        with patch("sova.git.worktree.get_session", mock_gs):
            result = await check_worktree_active_agent(Path("/repo/.claude/worktrees/42"))
        assert result is None


class TestResolveWorktreeConflictPruneFailed:
    async def test_logs_warning_on_prune_failure(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.find_worktree_by_branch", new_callable=AsyncMock) as mock_find,
        ):
            mock_run.return_value = _shell_fail(stderr="error: prune failed")
            mock_find.return_value = None

            result = await resolve_worktree_conflict("feat/test", cwd=Path("/repo"))

        assert result is None
        mock_run.assert_awaited_once()


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestSyncBranchWorktreeConflict:
    async def test_returns_early_when_branch_active_in_another_worktree(self) -> None:
        """When git checkout reports 'already used by worktree', sync_branch returns
        early after the plain fetch: no exception, no refspec attempt."""
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
        ):
            mock_checked.return_value = _shell_ok()  # fetch
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash
                _shell_fail(stderr="fatal: 'main' is already used by worktree '/repo'"),
                _shell_ok(),  # fetch refspec
            ]

            await sync_branch("main", cwd=Path("/repo"))  # must not raise

        mock_checked.assert_awaited_once()  # only the fetch, no reset

    async def test_retries_after_worktree_conflict(self) -> None:
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch("sova.git.worktree.resolve_worktree_conflict", new_callable=AsyncMock) as mock_resolve,
        ):
            mock_checked.return_value = _shell_ok()  # fetch + reset
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash
                _shell_fail(stderr="fatal: 'feat/login' is already checked out at '/worktree'"),
                _shell_ok(),  # retry checkout
            ]
            mock_resolve.return_value = Path("/worktree")

            await sync_branch("feat/login", cwd=Path("/repo"))

            mock_resolve.assert_awaited_once_with("feat/login", cwd=Path("/repo"))
            assert mock_run.call_count == 4

    async def test_raises_if_retry_still_fails(self) -> None:
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock),
            patch("sova.git.worktree.resolve_worktree_conflict", new_callable=AsyncMock),
        ):
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash
                _shell_fail(stderr="fatal: 'feat/x' is already checked out at '/wt'"),
                _shell_fail(stderr="fatal: still checked out"),
            ]

            with pytest.raises(RuntimeError):
                await sync_branch("feat/x", cwd=Path("/repo"))

    async def test_resolve_runtime_error_falls_back_to_fetch_refspec(self) -> None:
        """When resolve_worktree_conflict() raises RuntimeError (e.g. branch is main),
        sync_branch falls back to fetch refspec instead of re-raising."""
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch(
                "sova.git.worktree.resolve_worktree_conflict",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Branch checked out in main worktree"),
            ),
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),
                _shell_fail(stderr="fatal: already checked out at /repo"),
                _shell_ok(),
            ]

            await sync_branch("main", cwd=Path("/repo"))

            run_calls = [c[0] for c in mock_run.call_args_list]
            assert any("fetch" in args for args in run_calls)

    async def test_resolve_runtime_error_pops_stash_when_dirty(self) -> None:
        """When resolve_worktree_conflict() raises RuntimeError and we stashed
        dirty changes, the stash must be popped before returning."""
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
            patch(
                "sova.git.worktree.resolve_worktree_conflict",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Branch checked out in main worktree"),
            ),
        ):
            mock_checked.return_value = _shell_ok()
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="Saved working directory"),  # stash (dirty)
                _shell_fail(stderr="fatal: already checked out at /repo"),
                _shell_ok(),  # fetch refspec
                _shell_ok(),  # stash pop
            ]

            await sync_branch("main", cwd=Path("/repo"))

            assert mock_run.await_count == 5
            pop_calls = [c for c in mock_run.call_args_list if c[0] == ("git", "stash", "pop")]
            assert len(pop_calls) == 1

    async def test_returns_cleanly_when_active_in_another_worktree(self) -> None:
        """sync_branch must return without error when the branch is checked out in another
        worktree.  The code attempts a fetch refspec (branch:branch) to keep the local
        ref up to date, then returns regardless of whether that fetch succeeds."""
        with (
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_checked,
        ):
            # stash, checkout fails with 'already used by worktree', fetch refspec succeeds
            mock_run.side_effect = [
                _shell_ok(),  # unstage runtime paths
                _shell_ok(stdout="No local changes to save"),  # stash
                _shell_fail(stderr="fatal: 'main' is already used by worktree '/home/user/proj'"),
                _shell_ok(),  # fetch refspec
            ]
            mock_checked.return_value = _shell_ok()  # initial fetch

            await sync_branch("main", cwd=Path("/worktree"))

        mock_checked.assert_awaited_once()
        assert mock_run.await_count == 4


# ---------------------------------------------------------------------------
# get_primary_worktree_root
# ---------------------------------------------------------------------------


class TestGetPrimaryWorktreeRoot:
    async def test_returns_cwd_for_primary_worktree(self) -> None:
        """When called from the primary worktree, git-common-dir is relative (.git),
        so the function returns the provided cwd unchanged."""
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=".git")
            result = await get_primary_worktree_root(cwd=Path("/project"))
        assert result == Path("/project")

    async def test_resolves_primary_root_from_linked_worktree(self) -> None:
        """When called from a linked worktree, git-common-dir is absolute (points
        to the shared .git inside the primary worktree), so the function returns
        its parent as the primary root."""
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="/project/.git")
            result = await get_primary_worktree_root(cwd=Path("/project/.claude/worktrees/42"))
        assert result == Path("/project")

    async def test_falls_back_to_cwd_on_git_failure(self) -> None:
        """When git rev-parse fails (not a git repo), the function falls back to cwd."""
        with patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not a git repository", returncode=128)
            result = await get_primary_worktree_root(cwd=Path("/some/path"))
        assert result == Path("/some/path")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class TestPRInfo:
    def test_pr_info_fields(self) -> None:
        pr = PRInfo(number=42, url="https://github.com/user/repo/pull/42")
        assert pr.number == 42
        assert pr.url == "https://github.com/user/repo/pull/42"
        assert pr.branch == ""

    def test_pr_info_with_branch(self) -> None:
        pr = PRInfo(number=42, url="https://github.com/user/repo/pull/42", branch="feat/issue-42")
        assert pr.branch == "feat/issue-42"


class TestPRStatus:
    def test_pr_status_fields(self) -> None:
        status = PRStatus(
            number=42,
            state="OPEN",
            mergeable="MERGEABLE",
            review_decision="APPROVED",
            url="https://github.com/user/repo/pull/42",
            title="feat: add login",
        )
        assert status.number == 42
        assert status.is_mergeable
        assert status.is_approved

    def test_not_mergeable(self) -> None:
        status = PRStatus(number=1, state="OPEN", mergeable="CONFLICTING", review_decision="", url="", title="")
        assert not status.is_mergeable

    def test_not_approved(self) -> None:
        status = PRStatus(
            number=1, state="OPEN", mergeable="MERGEABLE", review_decision="CHANGES_REQUESTED", url="", title=""
        )
        assert not status.is_approved


class TestCICheck:
    def test_check_fields(self) -> None:
        check = CICheck(
            name="tests",
            status=CheckStatus.COMPLETED,
            conclusion=CheckConclusion.SUCCESS,
            details_url="https://example.com",
        )
        assert check.name == "tests"
        assert check.is_passed

    def test_failed_check(self) -> None:
        check = CICheck(
            name="lint",
            status=CheckStatus.COMPLETED,
            conclusion=CheckConclusion.FAILURE,
            details_url="",
        )
        assert not check.is_passed

    def test_in_progress_check(self) -> None:
        check = CICheck(
            name="build",
            status=CheckStatus.IN_PROGRESS,
            conclusion=None,
            details_url="",
        )
        assert not check.is_passed
        assert not check.is_completed


class TestCheckStatus:
    def test_all_statuses(self) -> None:
        statuses = {s.value for s in CheckStatus}
        assert "COMPLETED" in statuses
        assert "IN_PROGRESS" in statuses
        assert "QUEUED" in statuses


class TestCheckConclusion:
    def test_all_conclusions(self) -> None:
        conclusions = {c.value for c in CheckConclusion}
        assert "SUCCESS" in conclusions
        assert "FAILURE" in conclusions
        assert "NEUTRAL" in conclusions


class TestWorktreeInfo:
    def test_worktree_info_fields(self) -> None:
        info = WorktreeInfo(
            path=Path("/repo/.claude/worktrees/42"),
            branch="feat/login",
            issue_id="42",
        )
        assert info.path == Path("/repo/.claude/worktrees/42")
        assert info.branch == "feat/login"
        assert info.issue_id == "42"


class TestEnsureComposeProjectName:
    """Test Docker Compose project name injection to prevent port collisions."""

    def test_injects_into_env_when_compose_has_no_name(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("services:\n  db:\n    image: postgres\n")
        (worktree / ".env").write_text("DEBUG=True\n")

        _ensure_compose_project_name(project_dir, worktree)

        env_content = (worktree / ".env").read_text()
        assert "COMPOSE_PROJECT_NAME=my_project" in env_content

    def test_skips_when_compose_already_has_name(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("name: my_project\n\nservices:\n  db:\n    image: postgres\n")
        (worktree / ".env").write_text("DEBUG=True\n")

        _ensure_compose_project_name(project_dir, worktree)

        env_content = (worktree / ".env").read_text()
        assert "COMPOSE_PROJECT_NAME" not in env_content

    def test_skips_when_no_compose_file(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / ".env").write_text("DEBUG=True\n")

        _ensure_compose_project_name(project_dir, worktree)

        env_content = (worktree / ".env").read_text()
        assert "COMPOSE_PROJECT_NAME" not in env_content

    def test_no_duplicate_injection(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("services:\n  db:\n    image: postgres\n")
        (worktree / ".env").write_text("COMPOSE_PROJECT_NAME=existing\n")

        _ensure_compose_project_name(project_dir, worktree)

        env_content = (worktree / ".env").read_text()
        assert env_content.count("COMPOSE_PROJECT_NAME") == 1

    def test_normalizes_project_name(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "My-Project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("services:\n  db:\n    image: postgres\n")
        (worktree / ".env").write_text("")

        _ensure_compose_project_name(project_dir, worktree)

        env_content = (worktree / ".env").read_text()
        assert "COMPOSE_PROJECT_NAME=my_project" in env_content

    def test_legacy_encoded_env_is_extended_without_rewriting_existing_bytes(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("services:\n  db:\n    image: postgres\n")
        legacy = b"GREETING=caf\xe9"
        (worktree / ".env").write_bytes(legacy)

        _ensure_compose_project_name(project_dir, worktree)

        assert (worktree / ".env").read_bytes() == legacy + b"\nCOMPOSE_PROJECT_NAME=my_project\n"

    def test_non_utf8_compose_file_is_still_scanned_for_a_name(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_bytes(b"# caf\xe9\nname: my_project\nservices: {}\n")
        (worktree / ".env").write_text("DEBUG=True\n")

        _ensure_compose_project_name(project_dir, worktree)

        assert "COMPOSE_PROJECT_NAME" not in (worktree / ".env").read_text()

    def test_creates_env_when_absent(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_text("services:\n  db:\n    image: postgres\n")

        _ensure_compose_project_name(project_dir, worktree)

        assert (worktree / ".env").read_text() == "COMPOSE_PROJECT_NAME=my_project\n"


# ---------------------------------------------------------------------------
# PR diff and files
# ---------------------------------------------------------------------------

SAMPLE_DIFF = """\
diff --git a/foo.py b/foo.py
--- a/foo.py
+++ b/foo.py
@@ -1,3 +1,4 @@
+import os
 def hello():
     pass
"""


class TestGetPrDiff:
    async def test_returns_diff(self) -> None:
        with (
            patch("sova.git.pr.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = _shell_ok(stdout=SAMPLE_DIFF)
            result = await get_pr_diff(42, repo="user/repo", github_user="test")

        assert "diff --git" in result
        mock_run.assert_called_once()
        args = mock_run.call_args[0]
        assert "diff" in args
        assert "42" in args

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not found")
            with pytest.raises(RuntimeError, match="Failed to get diff"):
                await get_pr_diff(42, repo="user/repo")


class TestGetPrFiles:
    async def test_returns_file_list(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="foo.py\nbar.py\n")
            result = await get_pr_files(42, repo="user/repo")

        assert result == ["foo.py", "bar.py"]

    async def test_keeps_spaces_that_belong_to_a_filename(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=" leading.py\ntrailing.py \n")
            result = await get_pr_files(42, repo="user/repo")

        assert result == [" leading.py", "trailing.py "]

    async def test_filters_empty_lines(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="foo.py\n\nbar.py\n\n")
            result = await get_pr_files(42, repo="user/repo")

        assert result == ["foo.py", "bar.py"]

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not found")
            with pytest.raises(RuntimeError, match="Failed to get files"):
                await get_pr_files(42, repo="user/repo")

    async def test_network_failure_is_retried(self) -> None:
        # One dropped TLS handshake used to fail the whole review run.
        tls = _shell_fail(stderr='Post "https://api.github.com/graphql": net/http: TLS handshake timeout')
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock, side_effect=[tls, _shell_ok(stdout="a.py\n")]) as run,
            patch("sova.git.pr.asyncio.sleep", new_callable=AsyncMock),
        ):
            assert await get_pr_files(42, repo="user/repo") == ["a.py"]
        assert run.await_count == 2

    async def test_network_failure_gives_up_after_the_retries(self) -> None:
        tls = _shell_fail(stderr='Post "https://api.github.com/graphql": net/http: TLS handshake timeout')
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock, return_value=tls) as run,
            patch("sova.git.pr.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(RuntimeError, match="TLS handshake timeout"),
        ):
            await get_pr_diff(42, repo="user/repo")
        assert run.await_count == 3

    async def test_non_network_failure_is_not_retried(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock, return_value=_shell_fail(stderr="not found")) as run:
            with pytest.raises(RuntimeError):
                await get_pr_files(42, repo="user/repo")
        assert run.await_count == 1


class TestGetPrBranch:
    async def test_returns_branch(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout='{"headRefName": "feat/x"}')
            result = await get_pr_branch(42, repo="user/repo")

        assert result == "feat/x"

    async def test_logs_warning_and_returns_empty_on_command_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run, patch("sova.git.pr.log") as mock_log:
            mock_run.return_value = _shell_fail(stderr="not found")
            result = await get_pr_branch(42, repo="user/repo")

        assert result == ""
        mock_log.warning.assert_called_once_with(
            "git.get_pr_branch.failed", pr=42, reason="gh_command_failed", stderr="not found"
        )

    async def test_logs_warning_and_returns_empty_on_malformed_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run, patch("sova.git.pr.log") as mock_log:
            mock_run.return_value = _shell_ok(stdout="not json")
            result = await get_pr_branch(42, repo="user/repo")

        assert result == ""
        mock_log.warning.assert_called_once_with(
            "git.get_pr_branch.failed", pr=42, reason="json_decode_failed", stdout="not json"
        )

    async def test_logs_warning_and_returns_empty_on_missing_head_ref_name(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run, patch("sova.git.pr.log") as mock_log:
            mock_run.return_value = _shell_ok(stdout="{}")
            result = await get_pr_branch(42, repo="user/repo")

        assert result == ""
        mock_log.warning.assert_called_once_with("git.get_pr_branch.failed", pr=42, reason="missing_head_ref_name")


class TestGetPrHeadSha:
    async def test_returns_sha(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout='{"headRefOid": "abc1234567"}')
            result = await get_pr_head_sha(42, repo="user/repo")

        assert result == "abc1234567"

    async def test_returns_empty_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not found")
            result = await get_pr_head_sha(42, repo="user/repo")

        assert result == ""

    async def test_returns_empty_on_malformed_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="not json")
            result = await get_pr_head_sha(42, repo="user/repo")

        assert result == ""


class TestGetPrBranchAndHeadSha:
    async def test_returns_branch_and_sha_in_one_call(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout='{"headRefName": "feat/x", "headRefOid": "abc1234567"}')
            branch, sha = await get_pr_branch_and_head_sha(42, repo="user/repo")

        assert branch == "feat/x"
        assert sha == "abc1234567"
        assert mock_run.call_count == 1

    async def test_returns_empty_tuple_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail(stderr="not found")
            branch, sha = await get_pr_branch_and_head_sha(42, repo="user/repo")

        assert branch == ""
        assert sha == ""

    async def test_returns_empty_tuple_on_malformed_json(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="not json")
            branch, sha = await get_pr_branch_and_head_sha(42, repo="user/repo")

        assert branch == ""
        assert sha == ""


# ---------------------------------------------------------------------------
# Diff line parser
# ---------------------------------------------------------------------------


class TestParseDiffLines:
    def test_single_file_addition(self) -> None:
        diff = (
            "diff --git a/foo.py b/foo.py\n"
            "new file mode 100644\n"
            "index 0000000..abc1234\n"
            "--- /dev/null\n"
            "+++ b/foo.py\n"
            "@@ -0,0 +1,3 @@\n"
            "+line one\n"
            "+line two\n"
            "+line three\n"
        )
        result = parse_diff_lines(diff)
        assert result == {"foo.py": {1, 2, 3}}

    def test_modification_with_context(self) -> None:
        diff = (
            "diff --git a/bar.py b/bar.py\n"
            "index abc..def 100644\n"
            "--- a/bar.py\n"
            "+++ b/bar.py\n"
            "@@ -10,5 +10,6 @@ def func():\n"
            "     unchanged\n"
            "-    old line\n"
            "+    new line\n"
            "+    extra line\n"
            "     context\n"
            "     more context\n"
        )
        result = parse_diff_lines(diff)
        # Line 10 = context, 11 = new line (replaces old), 12 = extra, 13-14 = context
        assert result == {"bar.py": {10, 11, 12, 13, 14}}

    def test_multi_file_diff(self) -> None:
        diff = (
            "diff --git a/a.py b/a.py\n"
            "index 000..111 100644\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,2 +1,3 @@\n"
            " keep\n"
            "+added\n"
            " also keep\n"
            "diff --git a/b.py b/b.py\n"
            "index 222..333 100644\n"
            "--- a/b.py\n"
            "+++ b/b.py\n"
            "@@ -5,3 +5,3 @@\n"
            "     ctx\n"
            "-    removed\n"
            "+    replaced\n"
            "     ctx2\n"
        )
        result = parse_diff_lines(diff)
        assert result["a.py"] == {1, 2, 3}
        assert result["b.py"] == {5, 6, 7}

    def test_deleted_file(self) -> None:
        diff = (
            "diff --git a/gone.py b/gone.py\n"
            "deleted file mode 100644\n"
            "index abc..000 100644\n"
            "--- a/gone.py\n"
            "+++ /dev/null\n"
            "@@ -1,3 +0,0 @@\n"
            "-line one\n"
            "-line two\n"
            "-line three\n"
        )
        result = parse_diff_lines(diff)
        assert "gone.py" not in result

    def test_empty_diff(self) -> None:
        assert parse_diff_lines("") == {}

    def test_multiple_hunks(self) -> None:
        diff = (
            "diff --git a/multi.py b/multi.py\n"
            "index abc..def 100644\n"
            "--- a/multi.py\n"
            "+++ b/multi.py\n"
            "@@ -1,3 +1,4 @@\n"
            " ctx\n"
            "+new at 2\n"
            " ctx\n"
            " ctx\n"
            "@@ -20,3 +21,4 @@\n"
            " ctx\n"
            "+new at 22\n"
            " ctx\n"
            " ctx\n"
        )
        result = parse_diff_lines(diff)
        assert 2 in result["multi.py"]
        assert 22 in result["multi.py"]

    def test_new_file_metadata_does_not_leak_to_previous_file(self) -> None:
        diff = (
            "diff --git a/existing.py b/existing.py\n"
            "index abc..def 100644\n"
            "--- a/existing.py\n"
            "+++ b/existing.py\n"
            "@@ -1,2 +1,3 @@\n"
            " keep\n"
            "+added\n"
            " also keep\n"
            "diff --git a/brand_new.py b/brand_new.py\n"
            "new file mode 100644\n"
            "index 0000000..abc1234\n"
            "--- /dev/null\n"
            "+++ b/brand_new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+line one\n"
            "+line two\n"
        )
        result = parse_diff_lines(diff)
        assert result["existing.py"] == {1, 2, 3}
        assert result["brand_new.py"] == {1, 2}


class TestListOpenPrs:
    async def test_success(self) -> None:
        from sova.git.pr import list_open_prs

        prs = [{"number": 1, "title": "PR1"}]
        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = json.dumps(prs)

        with patch("sova.git.pr.run", return_value=mock_result), patch("sova.git.pr.resolve_gh_env", return_value={}):
            result = await list_open_prs(repo="owner/repo")
        assert result == prs

    async def test_cli_failure(self) -> None:
        from sova.git.pr import list_open_prs

        mock_result = AsyncMock()
        mock_result.success = False
        mock_result.stderr = "auth error"

        with patch("sova.git.pr.run", return_value=mock_result), patch("sova.git.pr.resolve_gh_env", return_value={}):
            result = await list_open_prs(repo="owner/repo")
        assert result == []

    async def test_json_decode_error(self) -> None:
        from sova.git.pr import list_open_prs

        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = "not json"

        with patch("sova.git.pr.run", return_value=mock_result), patch("sova.git.pr.resolve_gh_env", return_value={}):
            result = await list_open_prs(repo="owner/repo")
        assert result == []


class TestFindPRCachedMiss:
    """find_pr_for_issue_checked(trust_cached_miss=False) looks a cached "no PR" up again but reuses a found PR."""

    @pytest.fixture(autouse=True)
    def _clean_pr_cache(self) -> Iterator[None]:
        """The lookup cache is module-level: cleared before and after each test so none leaks into another."""
        from sova.git import pr

        pr._find_pr_cache.clear()
        yield
        pr._find_pr_cache.clear()

    async def test_a_cached_miss_is_looked_up_again(self) -> None:
        import time

        from sova.git import pr

        pr._find_pr_cache[("acme/widgets", "", "42")] = (time.monotonic(), None)
        found = pr.PRInfo(number=5, url="")
        with (
            patch("sova.git.pr.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch("sova.git.pr._find_pr_for_issue_impl", new_callable=AsyncMock, return_value=(found, False)) as impl,
        ):
            trusted = await pr.find_pr_for_issue_checked("42", repo="acme/widgets")
            fresh = await pr.find_pr_for_issue_checked("42", repo="acme/widgets", trust_cached_miss=False)
        assert trusted is None
        assert fresh == found
        impl.assert_awaited_once()

    async def test_a_cached_hit_is_still_reused(self) -> None:
        import time

        from sova.git import pr

        found = pr.PRInfo(number=5, url="")
        pr._find_pr_cache[("acme/widgets", "", "42")] = (time.monotonic(), found)
        with patch("sova.git.pr._find_pr_for_issue_impl", new_callable=AsyncMock) as impl:
            result = await pr.find_pr_for_issue_checked("42", repo="acme/widgets", trust_cached_miss=False)
        assert result == found
        impl.assert_not_awaited()
