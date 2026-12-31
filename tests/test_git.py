"""Tests for SOVA git operations module."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Awaitable, Callable, Iterator
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.git import pr
from sova.git.diff import parse_diff_lines
from sova.git.operations import (
    CheckConclusion,
    CheckStatus,
    CICheck,
    DivergenceStatus,
    PRDiffTooLargeError,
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
    get_ci_checks_with_head,
    get_ci_failure_logs,
    get_current_branch,
    get_pr_body,
    get_pr_branch,
    get_pr_branch_and_head_sha,
    get_pr_diff,
    get_pr_files,
    get_pr_head_sha,
    get_pr_status,
    is_push_rejection,
    list_dropped_commits,
    push,
    rebase,
    rebase_with_conflict_resolution,
    sha_has_workflow_runs,
    sync_branch,
)
from sova.git.pr import _parse_run_id, list_open_prs
from sova.git.rebase import RebaseFailure
from sova.git.worktree import (
    WorktreeInfo,
    _copy_claude_artifacts,
    _ensure_compose_project_name,
    check_worktree_active_agent,
    create_worktree,
    get_primary_worktree_root,
    list_worktrees,
    preserve_partial_work,
    resolve_worktree_conflict,
)
from sova.llm.models import LLMResult
from sova.supervisor import github_quota
from sova.utils.env import PYTEST_WORKERS_ENV_KEY, WORKER_CAP_SOURCE_ENV_KEY, scrub_check_env
from sova.utils.gh import CLOSES_RE, closing_pattern_for, resolve_linked_issue
from sova.utils.shell import ShellResult, run, run_checked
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


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestSyncBranch:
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

    @staticmethod
    def _use_repo_git_env(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> None:
        for key, value in invariant_repo.env.items():
            if key.startswith("GIT_"):
                monkeypatch.setenv(key, value)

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


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestRebaseWithConflictResolution:
    async def test_max_commits_cap_aborts(self) -> None:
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

    async def test_continue_fails_when_no_conflicts_breaks(self) -> None:
        """When no conflicted files remain but rebase --continue fails, loop breaks and aborts."""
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

    @pytest.mark.parametrize(
        "staged",
        [
            pytest.param(".venv\n.env\napp.py\n", id="top-level"),
            pytest.param("src/.env\nvendor/credentials.json\napp.py\n", id="in-subdirectories"),
            # Can hold a plaintext MCP sidecar token (see sova/cli/commands/project.py), so never committed.
            pytest.param(".mcp.json\napp.py\n", id="mcp-json"),
        ],
    )
    async def test_refuses_suspicious_staged_files(self, staged: str) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok()
            with patch("sova.git.safety.run", new_callable=AsyncMock) as mock_run_soft:
                mock_run_soft.return_value = _shell_ok(stdout=staged)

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


class TestPush:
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

    async def test_rejects_empty_branch(self) -> None:
        with patch("sova.git.branch.run_checked", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="branch name is empty"):
                await push("", cwd=Path("/repo"))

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


class TestIsPushRejection:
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
        github_quota._trackers.clear()
        pr._find_pr_cache.clear()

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

    @pytest.mark.parametrize(
        ("issue", "prs", "expected"),
        [
            pytest.param("73", [(90, "Some changes", "feat/issue-73")], 90, id="branch-name"),
            # "Part of #N" is also this repo's own epic-linkage marker: were a sub-issue's PR that merely mentions
            # the epic chosen, the epic would appear to already have a PR and its real one would never get created.
            pytest.param(
                "1300",
                [
                    (50, "## Summary\n- Part of #1300 (epic rollout)", "feat/issue-73"),
                    (82, "## Issue\n\nCloses #1300", "feat/issue-1300"),
                ],
                82,
                id="closing-keyword-over-epic-part-of-mention",
            ),
            pytest.param(
                "73",
                [(82, "Fixes #73", "feat/issue-73"), (80, "Closes #73", "feat/issue-73-v2")],
                82,
                id="first-of-two-matches",
            ),
            # sova/core/steps/_pr_body.py's marker is deliberately not a GitHub auto-close keyword but still links.
            # The branch deliberately doesn't match the issue, so only the body's keyword can.
            pytest.param(
                "73",
                [(82, "## Issue\n\nPart of #73\n\nNot done in this PR:\n- Some thing", "feat/some-other-branch")],
                82,
                id="part-of-keyword-alone",
            ),
        ],
    )
    async def test_finds_the_linked_pr(self, issue: str, prs: list[tuple[int, str, str]], expected: int) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": number,
                    "url": f"https://github.com/user/repo/pull/{number}",
                    "body": body,
                    "headRefName": branch,
                }
                for number, body, branch in prs
            ]
        )
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=pr_json)

            result = await find_pr_for_issue(issue, repo="user/repo")

            assert result is not None
            assert result.number == expected

    @pytest.mark.parametrize(
        ("issue", "number", "body", "branch"),
        [
            # An epic is tracked, not implemented by any single PR: "Part of" only links inside the PR's own "## Issue".
            pytest.param(
                "1300",
                9,
                "## Summary\n- Part of #1300\n\n## Issue\n\nCloses #42",
                "feat/issue-42",
                id="epic-part-of-mention-in-summary",
            ),
            pytest.param("73", 82, "Updated 73 modules", "feat/refactor-modules", id="unrelated-pr"),
        ],
    )
    async def test_skips_a_pr_that_only_mentions_the_issue(
        self, issue: str, number: int, body: str, branch: str
    ) -> None:
        pr_json = json.dumps(
            [
                {
                    "number": number,
                    "url": f"https://github.com/user/repo/pull/{number}",
                    "body": body,
                    "headRefName": branch,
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

            result = await find_pr_for_issue(issue, repo="user/repo")

            assert result is None

    async def test_returns_none_when_no_pr_found(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

            result = await find_pr_for_issue("73", repo="user/repo")

            assert result is None
            assert mock_run.call_count >= 2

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


class TestResolveLinkedIssue:
    """resolve_linked_issue() (sova/utils/gh.py) must recognize 'Part of #N'
    (sova/core/steps/_pr_body.py's own non-closing marker) alongside the
    GitHub auto-close keywords, so /review-pr resolves to the right issue
    for a PR that only partially satisfies its acceptance criteria."""

    async def test_issue_section_wins_over_a_quoted_closing_phrase_earlier_in_the_body(self) -> None:
        """PR #1351: "does not close #12" in Review guidance preceded "Closes #1340" in ## Issue."""
        body = '## Review guidance\n- "does not close #12" still closes #12.\n\n## Issue\n\nCloses #1340\n'
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": body, "headRefName": "feat/issue-1340"}))
            assert await resolve_linked_issue(1351, repo="user/repo") == "1340"

    async def test_branch_issue_breaks_a_tie_between_section_closing_references(self) -> None:
        body = "## Issue\n\nCloses #7\nCloses #1340\n"
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=json.dumps({"body": body, "headRefName": "feat/issue-1340"}))
            assert await resolve_linked_issue(99, repo="user/repo") == "1340"

    @pytest.mark.parametrize("response", [_shell_fail(), _shell_ok(stdout="not json"), _shell_ok(stdout="[]")])
    async def test_raises_when_lookup_fails(self, response: ShellResult) -> None:
        """A failed fetch or unparseable body must not read as a PR without a linked issue."""
        with patch("sova.utils.gh.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = response
            with pytest.raises(RuntimeError, match="PR #99 body"):
                await resolve_linked_issue(99, repo="user/repo")


class TestClosingKeywordSharing:
    """Every closing-reference pattern builds from one CLOSING_KEYWORDS constant."""

    def test_a_keyword_outside_the_list_matches_no_pattern(self) -> None:
        assert CLOSES_RE.search("Addresses #42") is None
        assert closing_pattern_for("42").search("Addresses #42") is None

    def test_closes_re_keeps_the_hash_mandatory(self) -> None:
        """CLOSES_RE captures a numeric GitHub issue, so a bare number is not a reference."""
        assert CLOSES_RE.search("Closes 42") is None
        match = CLOSES_RE.search("Fix #42")
        assert match is not None
        assert match.group(1) == "42"


class TestGetPRStatus:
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

    async def test_raises_on_failure(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_fail()

            with pytest.raises(RuntimeError, match="Failed to get body"):
                await get_pr_body(42, repo="user/repo")


class TestGetCIChecks:
    async def test_returns_empty_on_no_checks(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout="[]")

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

    @pytest.mark.parametrize(
        ("name", "state", "conclusion", "is_failed"),
        [
            pytest.param("Fork Gate", "SKIPPED", CheckConclusion.SKIPPED, False, id="skipped"),
            pytest.param("Slow Test", "TIMED_OUT", CheckConclusion.TIMED_OUT, True, id="timed-out"),
            # Must map as get_ci_checks_for_sha() (REST check-runs) maps it, or the two lookup paths classify
            # the same check differently (#1175 CodeRabbit review: finding 2).
            pytest.param(
                "Deploy Approval", "ACTION_REQUIRED", CheckConclusion.ACTION_REQUIRED, True, id="action-required"
            ),
            pytest.param("Old Check", "STALE", CheckConclusion.NEUTRAL, False, id="stale"),
            pytest.param("Acme CI / integration-tekton", "NEUTRAL", CheckConclusion.NEUTRAL, False, id="neutral"),
        ],
    )
    async def test_finished_state_maps_to_its_conclusion(
        self, name: str, state: str, conclusion: CheckConclusion, is_failed: bool
    ) -> None:
        checks_json = json.dumps([{"name": name, "state": state, "link": ""}])
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = _shell_ok(stdout=checks_json)

            checks = await get_ci_checks(42, repo="user/repo")

            assert len(checks) == 1
            assert checks[0].status == CheckStatus.COMPLETED
            assert checks[0].conclusion == conclusion
            assert checks[0].is_completed
            assert not checks[0].is_passed
            assert checks[0].is_failed is is_failed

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


def _rollup_page(oid: str, *contexts: dict) -> str:
    return json.dumps({"oid": oid, "statusCheckRollup": {"contexts": {"nodes": list(contexts)}} if contexts else None})


def _rollup_run(conclusion: str | None, started: str | None, *, event: str = "pull_request", run_id: int = 1) -> dict:
    return {
        "name": "test",
        "status": "COMPLETED" if conclusion else "WAITING",
        "conclusion": conclusion,
        "detailsUrl": f"https://github.com/user/repo/actions/runs/{run_id}/job/1",
        "startedAt": started,
        "checkSuite": {"workflowRun": {"event": event, "workflow": {"name": "CI"}}},
    }


class TestGetCIChecksWithHead:
    """The PR-level checks and the commit they are of, in one call (issue #1868)."""

    @staticmethod
    async def _read(result: ShellResult) -> tuple[list[CICheck] | None, str]:
        with patch("sova.git.pr.run", new_callable=AsyncMock, return_value=result) as mock_run:
            found = await get_ci_checks_with_head(42, repo="user/repo")
        mock_run.assert_awaited_once()
        command = mock_run.await_args.args
        assert {"--paginate", "owner=user", "name=repo", "number=42"} <= set(command)
        [query] = [arg for arg in command if arg.startswith("query=")]
        assert "$endCursor" in query
        assert "pageInfo{hasNextPage endCursor}" in query
        return found

    async def test_every_page_is_read_and_a_rerun_replaces_the_result_of_its_own_event(self) -> None:
        status = {"context": "jenkins", "state": "PENDING", "targetUrl": "https://ci.example.invalid/1"}
        external = {"name": "sonar", "status": "COMPLETED", "conclusion": "SUCCESS", "detailsUrl": None}
        pages = [
            _rollup_page("abc", _rollup_run("SUCCESS", "2026-01-02T00:00:00Z", run_id=3), status),
            _rollup_page(
                "abc",
                _rollup_run("FAILURE", "2026-01-01T00:00:00Z", run_id=1),
                _rollup_run("FAILURE", "2026-01-01T00:00:00Z", run_id=2, event="push"),
                {**external, "startedAt": None, "checkSuite": {"workflowRun": None}},
            ),
        ]

        checks, head = await self._read(_shell_ok(stdout="\n".join(pages) + "\n"))

        assert head == "abc"
        assert checks is not None
        assert {(check.name, check.conclusion, check.details_url.split("/job/")[0]) for check in checks} == {
            ("test", CheckConclusion.SUCCESS, "https://github.com/user/repo/actions/runs/3"),
            ("test", CheckConclusion.FAILURE, "https://github.com/user/repo/actions/runs/2"),
            ("jenkins", None, "https://ci.example.invalid/1"),
            ("sonar", CheckConclusion.SUCCESS, ""),
        }

    async def test_an_unfinished_check_is_not_completed(self) -> None:
        checks, _ = await self._read(_shell_ok(stdout=_rollup_page("abc", _rollup_run(None, None))))
        assert checks is not None
        assert [check.is_completed for check in checks] == [False]

    async def test_a_head_without_checks_is_an_empty_list(self) -> None:
        assert await self._read(_shell_ok(stdout=_rollup_page("abc"))) == ([], "abc")

    @pytest.mark.parametrize(
        "result",
        [
            _shell_fail(stderr="HTTP 502: Bad Gateway"),
            _shell_ok(stdout=""),
            _shell_ok(stdout="null\n"),
            _shell_ok(stdout="not json"),
            _shell_ok(stdout=_rollup_page("abc", {"name": "test"})),
            _shell_ok(stdout=f"{_rollup_page('abc')}\n{_rollup_page('def')}"),
        ],
        ids=["http", "empty", "null", "not-json", "malformed-check", "a-push-between-two-pages"],
    )
    async def test_an_unreadable_answer_is_never_an_empty_list(self, result: ShellResult) -> None:
        assert await self._read(result) == (None, "")


class TestShaHasWorkflowRuns:
    """Workflow-run corroboration for an empty check list (#1314 CodeRabbit review).

    An empty check list cannot on its own distinguish "CI never triggered
    for this commit" from "the checks have not registered yet", because
    every check lookup reads the same head commit. The workflow-run record
    is created when the workflow is triggered, ahead of its check runs, so
    it is the one independent signal available.
    """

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

    @pytest.mark.parametrize(
        "conclusion",
        [
            pytest.param("startup_failure", id="startup-failure"),
            # Not in _CHECK_RUN_CONCLUSION_MAP (GitHub adding a value later): neither failed nor passed would let a
            # poll report 'all checks passed' while an unclassified check is blocking, so it must be logged and
            # defaulted to FAILURE (#1175 CodeRabbit review: finding 4).
            pytest.param("some_future_value", id="unknown-conclusion-fails-closed"),
        ],
    )
    async def test_check_run_conclusion_maps_to_failure(self, conclusion: str) -> None:
        check_runs = json.dumps(
            {"check_runs": [{"name": "build", "status": "completed", "conclusion": conclusion, "details_url": ""}]}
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

    @pytest.mark.parametrize(
        "stderr",
        [
            # With status succeeding the commit exists: a Checks API hiccup, not a missing commit
            # (#1175 CodeRabbit review: finding 2).
            pytest.param("gh: No commit found for SHA: abc123 (HTTP 422)", id="no-commit-signature"),
            pytest.param("network error", id="transient-failure"),
        ],
    )
    async def test_does_not_raise_when_only_check_runs_endpoint_fails(self, stderr: str) -> None:
        """Must stay the None contract, so callers keep retrying."""
        with patch("sova.git.pr.run", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [_shell_fail(stderr=stderr), _shell_ok(stdout="{}")]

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


# ---------------------------------------------------------------------------
# CI failure log fetching
# ---------------------------------------------------------------------------


class TestParseRunId:
    def test_extracts_run_id_from_actions_url(self) -> None:
        url = "https://github.com/owner/repo/actions/runs/123456/job/789"
        assert _parse_run_id(url) == "123456"

    def test_returns_none_for_non_actions_url(self) -> None:
        assert _parse_run_id("https://example.com/status") is None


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
    @pytest.mark.parametrize("issue_id", ["../escape", "foo/bar", "/etc/passwd"], ids=["dotdot", "slash", "absolute"])
    async def test_rejects_path_traversal_in_issue_id(self, issue_id: str) -> None:
        with pytest.raises(ValueError, match="path traversal"):
            await create_worktree(
                issue_id=issue_id,
                branch="feat/x",
                base_branch="main",
                project_dir=Path("/repo"),
            )


class TestCopyClaudeArtifacts:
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


class TestPreservePartialWork:
    """preserve_partial_work() (issue #978, revised in #1260): shared by WorkflowEngine
    timeout preservation and the sova run SIGTERM handler.

    Commits (not just stages) so the work survives worktree cleanup and
    stash cycles on the next attempt. The message uses a conventional-commit
    type and scope (``chore(core): ...``) so it passes
    invariants/commit-format.sh, unlike the earlier ``wip:`` message.
    """

    @pytest.mark.parametrize("agent_file", [".claude/commands/develop.md", ".agent-summary.md"])
    async def test_excludes_agent_artifacts(self, tmp_path: Path, agent_file: str) -> None:
        """Mirrored agent infrastructure and an agent's own notes are never
        the task's work: neither may be swept into `git add -A` and reported
        as preserved partial work (issues #1260, #1763)."""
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

    async def test_excludes_large_dependency_tree_from_add(self, tmp_path: Path) -> None:
        """A suspicious directory (e.g. `node_modules`) must never be staged
        in the first place, not just cleaned up afterward (issue #1260)."""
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

    async def test_not_a_git_repo_returns_false(self, tmp_path: Path) -> None:
        result = await preserve_partial_work(tmp_path, "sigterm")

        assert result is False

    async def test_none_work_dir_returns_false(self) -> None:
        result = await preserve_partial_work(None, "sigterm")

        assert result is False

    async def test_excludes_suspicious_file_while_keeping_legit_changes(self, tmp_path: Path) -> None:
        """A credentials-like file must never be committed as "partial work",
        mirroring branch.commit()'s suspicious-file guard (issue #1260)."""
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


class TestResolveWorktreeConflict:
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


class TestCheckWorktreeActiveAgent:
    """Tests for check_worktree_active_agent()."""

    @staticmethod
    def _make_session_mock(runs: list) -> AsyncMock:
        """Create a mock get_session that returns runs from execute()."""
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
        record = MagicMock()
        record.worktree_path = worktree_path
        record.pid = pid
        return record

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


# ---------------------------------------------------------------------------
# get_primary_worktree_root
# ---------------------------------------------------------------------------


class TestGetPrimaryWorktreeRoot:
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

    def test_non_utf8_compose_file_is_still_scanned_for_a_name(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "my_project"
        project_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()

        (worktree / "docker-compose.yml").write_bytes(b"# caf\xe9\nname: my_project\nservices: {}\n")
        (worktree / ".env").write_text("DEBUG=True\n")

        _ensure_compose_project_name(project_dir, worktree)

        assert "COMPOSE_PROJECT_NAME" not in (worktree / ".env").read_text()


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


def _too_large(limit: str) -> str:
    return (
        f"could not find pull request diff: HTTP 406: Sorry, the diff exceeded the {limit} "
        "(https://api.github.com/repos/user/repo/pulls/42)\nPullRequest.diff too_large\n"
    )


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


class TestPrDiffRefusal:
    @pytest.mark.parametrize(("read", "what"), [(get_pr_diff, "diff"), (get_pr_files, "files")])
    @pytest.mark.parametrize(
        ("stderr", "error"),
        [
            (_too_large("maximum number of lines (20000)"), PRDiffTooLargeError),
            (
                _too_large("maximum number of files (300). Consider using 'List pull requests files' API"),
                PRDiffTooLargeError,
            ),
            ("could not find pull request diff: HTTP 406: Not Acceptable", RuntimeError),
            ("HTTP 422: Validation Failed\nPullRequest.diff too_large", RuntimeError),
            ("not found", RuntimeError),
        ],
    )
    async def test_only_the_406_too_large_answer_is_the_size_refusal(
        self, read: Callable[..., Awaitable[object]], what: str, stderr: str, error: type[RuntimeError]
    ) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock, return_value=_shell_fail(stderr=stderr)):
            with pytest.raises(RuntimeError) as raised:
                await read(42, repo="user/repo")

        assert type(raised.value) is error
        assert str(raised.value).startswith(f"Failed to get {what} for PR #42: {stderr.splitlines()[0]}")


class TestGetPrFiles:
    async def test_network_failure_is_retried(self) -> None:
        # One dropped TLS handshake used to fail the whole review run.
        tls = _shell_fail(stderr='Post "https://api.github.com/graphql": net/http: TLS handshake timeout')
        with (
            patch("sova.git.pr.run", new_callable=AsyncMock, side_effect=[tls, _shell_ok(stdout="a.py\n")]) as run,
            patch("sova.git.pr.asyncio.sleep", new_callable=AsyncMock),
        ):
            assert await get_pr_files(42, repo="user/repo") == ["a.py"]
        assert run.await_count == 2

    async def test_non_network_failure_is_not_retried(self) -> None:
        with patch("sova.git.pr.run", new_callable=AsyncMock, return_value=_shell_fail(stderr="not found")) as run:
            with pytest.raises(RuntimeError):
                await get_pr_files(42, repo="user/repo")
        assert run.await_count == 1


class TestGetPrBranch:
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


class TestListOpenPrs:
    async def test_cli_failure(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = False
        mock_result.stderr = "auth error"

        with patch("sova.git.pr.run", return_value=mock_result), patch("sova.git.pr.resolve_gh_env", return_value={}):
            result = await list_open_prs(repo="owner/repo")
        assert result == []

    async def test_json_decode_error(self) -> None:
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
        pr._find_pr_cache.clear()
        yield
        pr._find_pr_cache.clear()

    async def test_a_cached_hit_is_still_reused(self) -> None:
        found = pr.PRInfo(number=5, url="")
        pr._find_pr_cache[("acme/widgets", "", "42")] = (time.monotonic(), found)
        with patch("sova.git.pr._find_pr_for_issue_impl", new_callable=AsyncMock) as impl:
            result = await pr.find_pr_for_issue_checked("42", repo="acme/widgets", trust_cached_miss=False)
        assert result == found
        impl.assert_not_awaited()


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
