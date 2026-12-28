"""Tests covering uncovered paths in sova/git/worktree.py."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from sova.git.worktree import (
    WORKTREE_DIR,
    WorktreeInfo,
    _copy_claude_artifacts,
    _copy_worktree_files,
    cleanup_stale_worktrees,
    cleanup_worktree,
    create_worktree,
    drop_vanished_preserved_files,
    ensure_worktree_usable,
    git_tracked_paths,
    missing_claude_artifacts,
    preserve_partial_work,
    tracked_paths,
)
from sova.utils.shell import ShellResult
from sova.utils.shell import run as run_shell
from sova.utils.shell import run_checked as run_shell_checked
from tests.conftest import InvariantRepo


def _shell_ok(stdout: str = "", stderr: str = "") -> ShellResult:
    return ShellResult(returncode=0, stdout=stdout, stderr=stderr)


def _shell_fail(stderr: str = "error", returncode: int = 1) -> ShellResult:
    return ShellResult(returncode=returncode, stdout="", stderr=stderr)


class TestCreateWorktreeStaleRemoval:
    async def test_removes_stale_worktree_on_wrong_branch(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.mkdir"),
            patch("sova.git.worktree.Path.exists", return_value=True),
            patch("sova.git.worktree._copy_claude_artifacts"),
            patch("sova.git.worktree._ensure_compose_project_name"),
        ):
            mock_run.side_effect = [
                _shell_ok(stdout="wrong-branch\n"),
                _shell_ok(),
                _shell_ok(),
                _shell_ok(),
            ]
            info = await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=Path("/repo"),
            )
            assert info.branch == "feat/login"
            remove_calls = [c for c in mock_run.call_args_list if "remove" in str(c)]
            assert len(remove_calls) >= 1

    async def test_reuses_worktree_with_commits_ahead(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.mkdir"),
            patch("sova.git.worktree.Path.exists", return_value=True),
            patch("sova.git.worktree._copy_claude_artifacts"),
            patch("sova.git.worktree._ensure_compose_project_name"),
        ):
            mock_run.side_effect = [
                _shell_ok(stdout="feat/login\n"),
                _shell_ok(stdout="3\n"),
            ]
            info = await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=Path("/repo"),
            )
            assert isinstance(info, WorktreeInfo)
            assert info.branch == "feat/login"


class TestCleanupStaleWorktrees:
    async def test_removes_stale_entries(self, tmp_path: Path) -> None:
        worktrees_dir = tmp_path / ".claude" / "worktrees"
        worktrees_dir.mkdir(parents=True)
        stale = worktrees_dir / "old-42"
        stale.mkdir()
        old_time = time.time() - (5 * 86400)
        os.utime(stale, (old_time, old_time))
        fresh = worktrees_dir / "fresh-99"
        fresh.mkdir()
        with patch("sova.git.worktree.cleanup_worktree", new_callable=AsyncMock):
            removed = await cleanup_stale_worktrees(project_dir=tmp_path, ttl_days=3)
        assert removed == 1

    async def test_returns_zero_when_no_worktrees_dir(self, tmp_path: Path) -> None:
        removed = await cleanup_stale_worktrees(project_dir=tmp_path, ttl_days=3)
        assert removed == 0

    async def test_skips_files_in_worktrees_dir(self, tmp_path: Path) -> None:
        worktrees_dir = tmp_path / ".claude" / "worktrees"
        worktrees_dir.mkdir(parents=True)
        (worktrees_dir / "some-file.txt").write_text("not a dir")
        removed = await cleanup_stale_worktrees(project_dir=tmp_path, ttl_days=0)
        assert removed == 0


class TestCleanupWorktreeFallback:
    async def test_falls_back_to_rmtree_on_git_failure(self, tmp_path: Path) -> None:
        wt_path = tmp_path / "wt"
        wt_path.mkdir()
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.shutil.rmtree") as mock_rmtree,
        ):
            mock_run.side_effect = [
                _shell_fail(stderr="error: not a worktree"),
                _shell_ok(),
            ]
            await cleanup_worktree(wt_path, cwd=tmp_path)
            mock_rmtree.assert_called_once_with(wt_path)


class TestCopyClaudeArtifacts:
    def test_copies_claude_md_file(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "CLAUDE.md").write_text("# Instructions")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        _copy_claude_artifacts(project, worktree)
        assert (worktree / "CLAUDE.md").read_text() == "# Instructions"

    def test_handles_claude_md_copy_error(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "CLAUDE.md").write_text("# Instructions")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        with capture_logs() as logs, patch("sova.git.worktree.shutil.copy2", side_effect=OSError("denied")):
            _copy_claude_artifacts(project, worktree)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["worktree.copy_claude_md.failed"]
        assert not (worktree / "CLAUDE.md").exists()

    def test_handles_copytree_error(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        claude_dir = project / ".claude"
        claude_dir.mkdir(parents=True)
        (claude_dir / "commands").mkdir()
        (claude_dir / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        with capture_logs() as logs, patch("sova.git.worktree.shutil.copytree", side_effect=OSError("denied")):
            _copy_claude_artifacts(project, worktree)

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["worktree.copy_claude_dir.failed"]
        assert warnings[0]["dir"] == "commands"
        assert not (worktree / ".claude" / "commands" / "dev.md").exists()

    def test_handles_copy_file_error(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        claude_dir = project / ".claude"
        claude_dir.mkdir(parents=True)
        (claude_dir / "settings.json").write_text("{}")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        with capture_logs() as logs, patch("sova.git.worktree.shutil.copy2", side_effect=OSError("denied")):
            _copy_claude_artifacts(project, worktree)

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["worktree.copy_claude_file.failed"]
        assert warnings[0]["file"] == "settings.json"
        assert not (worktree / ".claude" / "settings.json").exists()

    def test_skips_claude_md_when_already_exists(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "CLAUDE.md").write_text("# Primary instructions")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / "CLAUDE.md").write_text("# Worktree-specific")
        _copy_claude_artifacts(project, worktree)
        assert (worktree / "CLAUDE.md").read_text() == "# Worktree-specific"

    def test_copies_skills_directory(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        claude_dir = project / ".claude"
        skills_dir = claude_dir / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "testing-patterns").mkdir()
        (skills_dir / "testing-patterns" / "skill.md").write_text("test skill")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        _copy_claude_artifacts(project, worktree)
        wt_skill = worktree / ".claude" / "skills" / "testing-patterns" / "skill.md"
        assert wt_skill.exists()
        assert wt_skill.read_text() == "test skill"

    def test_reruns_cleanly_when_worktree_command_symlinks_same_global_target(self, tmp_path: Path) -> None:
        global_target = tmp_path / "global-commands"
        global_target.mkdir()
        shared_cmd = global_target / "optimize-knowledge.md"
        shared_cmd.write_text("shared command")

        project = tmp_path / "project"
        commands_dir = project / ".claude" / "commands"
        commands_dir.mkdir(parents=True)
        (commands_dir / "optimize-knowledge.md").symlink_to(shared_cmd)
        (commands_dir / "regular.md").write_text("regular command")

        worktree = tmp_path / "worktree"
        worktree.mkdir()
        wt_commands = worktree / ".claude" / "commands"
        wt_commands.mkdir(parents=True)
        (wt_commands / "optimize-knowledge.md").symlink_to(shared_cmd)

        with patch("sova.git.worktree.log.warning") as mock_warning:
            _copy_claude_artifacts(project, worktree)

        assert (wt_commands / "regular.md").read_text() == "regular command"
        assert (wt_commands / "optimize-knowledge.md").resolve() == shared_cmd.resolve()
        mock_warning.assert_not_called()


class TestEnsureClaudeArtifactsAlias:
    def test_backward_compat_alias_exists(self) -> None:
        from sova.git.worktree import _copy_claude_artifacts, ensure_claude_artifacts

        assert _copy_claude_artifacts is ensure_claude_artifacts


class TestCopyWorktreeFilesTraversal:
    def test_rejects_source_path_traversal(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        escaped_file = tmp_path / "escaped.txt"
        escaped_file.write_text("sensitive data")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        with patch("sova.git.worktree.shutil.copy2") as mock_copy:
            _copy_worktree_files(project, worktree, ["../escaped.txt"])
        mock_copy.assert_not_called()

    def test_skips_nonexistent_source(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        with capture_logs() as logs:
            _copy_worktree_files(project, worktree, ["missing.txt"])

        assert list(worktree.iterdir()) == []
        assert [e for e in logs if e["log_level"] == "warning"] == []

    def test_copies_valid_file(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "config.toml").write_text("key = true")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        _copy_worktree_files(project, worktree, ["config.toml"])
        assert (worktree / "config.toml").read_text() == "key = true"


class TestCopyClaudeFileOSError:
    def test_copy_settings_local_oserror(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        claude_dir = project / ".claude"
        claude_dir.mkdir(parents=True)
        (claude_dir / "settings.local.json").write_text("{}")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        original_copy2 = __import__("shutil").copy2

        def selective_copy2(src, dst, *a, **kw):
            if "settings.local.json" in str(src):
                raise OSError("permission denied")
            return original_copy2(src, dst, *a, **kw)

        with patch("sova.git.worktree.shutil.copy2", side_effect=selective_copy2) as mock_copy2:
            _copy_claude_artifacts(project, worktree)
        mock_copy2.assert_called_once_with(
            claude_dir / "settings.local.json",
            worktree / ".claude" / "settings.local.json",
        )


class TestCopyWorktreeFilesDestTraversal:
    def test_rejects_dest_path_traversal(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        src_file = project / "ok.txt"
        src_file.write_text("data")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        escape_target = tmp_path / "escaped.txt"
        symlink = worktree / "ok.txt"
        symlink.symlink_to(escape_target)
        with patch("sova.git.worktree.shutil.copy2") as mock_copy2:
            _copy_worktree_files(project, worktree, ["ok.txt"])
        mock_copy2.assert_not_called()


class TestCopyWorktreeFilesDirConflict:
    def test_raises_when_regular_file_blocks_dir_symlink(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        src_dir = project / "mydir"
        src_dir.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / "mydir").write_text("i am a file")
        with pytest.raises(FileExistsError, match="regular file already exists"):
            _copy_worktree_files(project, worktree, ["mydir"])


class TestCreateWorktreeCheckedOutElsewhere:
    @pytest.mark.parametrize(
        "stderr",
        [
            "fatal: 'feat/login' is already checked out at '/other/wt'",
            "fatal: 'feat/login' is already used by worktree at '/other/wt'",
        ],
    )
    async def test_raises_on_branch_conflict(self, stderr: str) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.exists", return_value=False),
            patch("sova.git.worktree.Path.mkdir"),
        ):
            mock_run.return_value = _shell_fail(stderr=stderr)
            with pytest.raises(RuntimeError):
                await create_worktree(
                    issue_id="42",
                    branch="feat/login",
                    base_branch="main",
                    project_dir=Path("/repo"),
                )


class TestCreateWorktreeStaleRegistrationRecovery:
    async def test_prune_before_create_failure_is_logged_and_nonfatal(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.exists", return_value=False),
            patch("sova.git.worktree.Path.mkdir"),
            patch("sova.git.worktree._copy_claude_artifacts"),
            patch("sova.git.worktree._ensure_compose_project_name"),
            patch("sova.git.worktree.log") as mock_log,
        ):
            mock_run.side_effect = [
                _shell_fail(stderr="fatal: transient prune error"),
                _shell_ok(),
            ]
            info = await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=Path("/repo"),
            )
            assert info.branch == "feat/login"
            mock_log.warning.assert_any_call(
                "worktree.prune_before_create_failed", stderr="fatal: transient prune error"
            )

    async def test_retries_and_recovers_on_stale_registration(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.exists", return_value=False),
            patch("sova.git.worktree.Path.mkdir"),
            patch("sova.git.worktree._copy_claude_artifacts"),
            patch("sova.git.worktree._ensure_compose_project_name"),
            patch("sova.git.worktree.log") as mock_log,
        ):
            mock_run.side_effect = [
                _shell_ok(),  # Layer 1 prune
                _shell_fail(
                    stderr="fatal: '/repo/.claude/worktrees/42' is missing but already registered"
                ),  # first add fails
                _shell_ok(),  # Layer 2 retry prune
                _shell_ok(),  # retried add succeeds
            ]
            info = await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=Path("/repo"),
            )
            assert info.branch == "feat/login"
            assert mock_run.call_count == 4
            mock_log.info.assert_any_call(
                "worktree.stale_registration_recovered",
                path=str(Path("/repo") / WORKTREE_DIR / "42"),
                branch="feat/login",
            )

    async def test_retry_failure_falls_through_to_existing_error_handling(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.exists", return_value=False),
            patch("sova.git.worktree.Path.mkdir"),
        ):
            mock_run.side_effect = [
                _shell_ok(),  # Layer 1 prune
                _shell_fail(stderr="fatal: is missing but already registered"),  # first add fails
                _shell_ok(),  # Layer 2 retry prune
                _shell_fail(stderr="fatal: is already checked out at '/other/wt'"),  # retry also fails
            ]
            with pytest.raises(RuntimeError):
                await create_worktree(
                    issue_id="42",
                    branch="feat/login",
                    base_branch="main",
                    project_dir=Path("/repo"),
                )
            assert mock_run.call_count == 4


class TestCreateWorktreeCopyFiles:
    async def test_copy_files_param_triggers_copy(self) -> None:
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.worktree.Path.exists", return_value=False),
            patch("sova.git.worktree.Path.mkdir"),
            patch("sova.git.worktree._copy_worktree_files") as mock_copy,
            patch("sova.git.worktree._copy_claude_artifacts"),
            patch("sova.git.worktree._ensure_compose_project_name"),
        ):
            mock_run.return_value = _shell_ok()
            await create_worktree(
                issue_id="42",
                branch="feat/login",
                base_branch="main",
                project_dir=Path("/repo"),
                copy_files=["sova.toml"],
            )
            mock_copy.assert_called_once_with(
                Path("/repo"),
                Path("/repo") / WORKTREE_DIR / "42",
                ["sova.toml"],
            )


class TestMissingClaudeArtifacts:
    def test_no_claude_dir_in_project_reports_nothing_missing(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        assert missing_claude_artifacts(project, worktree) == []

    def test_healthy_worktree_reports_nothing_missing(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        (project / "CLAUDE.md").write_text("# Instructions")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        _copy_claude_artifacts(project, worktree)
        assert missing_claude_artifacts(project, worktree) == []

    def test_missing_commands_dir_is_reported(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        assert missing_claude_artifacts(project, worktree) == [".claude/commands"]

    def test_empty_commands_dir_counts_as_missing(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        (worktree / ".claude" / "commands").mkdir(parents=True)
        assert missing_claude_artifacts(project, worktree) == [".claude/commands"]

    def test_project_without_optional_dir_is_never_flagged(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        _copy_claude_artifacts(project, worktree)
        # Project never had .claude/skills; a worktree missing it is healthy.
        assert not (project / ".claude" / "skills").exists()
        assert missing_claude_artifacts(project, worktree) == []

    def test_broken_symlink_counts_as_missing(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "CLAUDE.md").write_text("# Instructions")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / "CLAUDE.md").symlink_to(tmp_path / "does-not-exist.md")
        assert missing_claude_artifacts(project, worktree) == ["CLAUDE.md"]

    def test_valid_symlink_counts_as_present(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "CLAUDE.md").write_text("# Instructions")
        shared = tmp_path / "shared-CLAUDE.md"
        shared.write_text("# Shared")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / "CLAUDE.md").symlink_to(shared)
        assert missing_claude_artifacts(project, worktree) == []

    def test_missing_settings_json_is_reported(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude").mkdir(parents=True)
        (project / ".claude" / "settings.json").write_text("{}")
        worktree = tmp_path / "worktree"
        (worktree / ".claude").mkdir(parents=True)
        assert missing_claude_artifacts(project, worktree) == [".claude/settings.json"]

    def test_broken_symlink_inside_commands_dir_counts_as_missing(self, tmp_path: Path) -> None:
        """A broken symlink entry inside .claude/commands must not satisfy the subset check."""
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        (worktree / ".claude" / "commands").mkdir(parents=True)
        (worktree / ".claude" / "commands" / "dev.md").symlink_to(tmp_path / "does-not-exist.md")
        assert missing_claude_artifacts(project, worktree) == [".claude/commands"]

    def test_valid_symlink_inside_commands_dir_counts_as_present(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        shared = tmp_path / "shared-dev.md"
        shared.write_text("cmd")
        worktree = tmp_path / "worktree"
        (worktree / ".claude" / "commands").mkdir(parents=True)
        (worktree / ".claude" / "commands" / "dev.md").symlink_to(shared)
        assert missing_claude_artifacts(project, worktree) == []


class TestGitTrackedPaths:
    """`tracked_paths()` fails safe to the empty set; `git_tracked_paths()` says when git could not answer."""

    def test_tracked_file_is_listed(self, tmp_path: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        (tmp_path / "a.md").write_text("x")
        subprocess.run(["git", "add", "a.md"], cwd=tmp_path, check=True)

        assert git_tracked_paths(tmp_path, "a.md") == {"a.md"}

    def test_directory_that_is_not_a_repository_tracks_nothing(self, tmp_path: Path) -> None:
        assert git_tracked_paths(tmp_path, ".claude") == set()

    def test_git_failure_is_none_while_tracked_paths_stays_empty(self, tmp_path: Path) -> None:
        with patch("sova.git.worktree.subprocess.run", side_effect=subprocess.TimeoutExpired("git", 10)):
            assert git_tracked_paths(tmp_path) is None
            assert tracked_paths(tmp_path) == set()


class TestEnsureWorktreeUsable:
    async def test_healthy_worktree_returns_unchanged(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()
        _copy_claude_artifacts(project, worktree)

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()) as mock_run,
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock) as mock_create,
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result == worktree
        mock_run.assert_awaited_once_with("git", "rev-parse", "--git-dir", cwd=worktree)
        mock_create.assert_not_awaited()

    async def test_missing_artifacts_are_repopulated(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()

        with patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result == worktree
        assert (worktree / ".claude" / "commands" / "dev.md").read_text() == "cmd"

    async def test_outdated_untracked_copy_is_refreshed(self, tmp_path: Path) -> None:
        """A gitignored .claude/ copy made at creation must pick up a later sync in the primary checkout."""
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "address-pr.md").write_text("old recipe")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()
        _copy_claude_artifacts(project, worktree)
        (project / ".claude" / "commands" / "address-pr.md").write_text("current recipe")

        with patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result == worktree
        assert (worktree / ".claude" / "commands" / "address-pr.md").read_text() == "current recipe"

    async def test_refresh_leaves_agent_memory_and_settings_alone(self, tmp_path: Path) -> None:
        """A lesson written to the worktree's copy must not be overwritten by a reuse refresh."""
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        (project / ".claude" / "agent-memory").mkdir()
        (project / ".claude" / "agent-memory" / "common-mistakes.md").write_text("primary")
        (project / ".claude" / "settings.json").write_text("{}")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()
        _copy_claude_artifacts(project, worktree)
        (worktree / ".claude" / "agent-memory" / "common-mistakes.md").write_text("worktree lesson")
        (worktree / ".claude" / "settings.json").write_text('{"local": true}')

        with patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()):
            await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert (worktree / ".claude" / "agent-memory" / "common-mistakes.md").read_text() == "worktree lesson"
        assert (worktree / ".claude" / "settings.json").read_text() == '{"local": true}'

    async def test_failed_refresh_keeps_a_worktree_missing_nothing(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()
        _copy_claude_artifacts(project, worktree)

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()),
            patch("sova.git.worktree.ensure_claude_artifacts", side_effect=OSError("permission denied")),
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result == worktree

    async def test_missing_directory_recreates_worktree(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"
        fake_info = WorktreeInfo(path=worktree, branch="feat/issue-42", issue_id="42")

        with patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info) as mock_create:
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == worktree
        mock_create.assert_awaited_once_with(
            issue_id="42",
            branch="feat/issue-42",
            base_branch="HEAD",
            project_dir=project,
        )

    async def test_broken_git_linkage_recreates_worktree(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        fake_info = WorktreeInfo(path=worktree, branch="feat/issue-42", issue_id="worktree")

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info) as mock_create,
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == worktree
        mock_create.assert_awaited_once()

    async def test_noncanonical_path_cleans_up_old_location_on_recreate(self, tmp_path: Path) -> None:
        """A worktree found via find_worktree_by_branch can live anywhere on disk.

        Recreating always targets the canonical .claude/worktrees/<name> path,
        so the non-canonical original must be explicitly cleaned up first
        rather than silently orphaned (never reclaimed by
        cleanup_stale_worktrees, which only scans the canonical directory).
        """
        project = tmp_path / "project"
        project.mkdir()
        # A worktree living outside the canonical .claude/worktrees/ layout,
        # e.g. one created manually or via Claude Code's EnterWorktree flow.
        worktree = tmp_path / "elsewhere" / "42"
        worktree.mkdir(parents=True)
        canonical_path = project / ".claude" / "worktrees" / "42"
        fake_info = WorktreeInfo(path=canonical_path, branch="feat/issue-42", issue_id="42")

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.worktree.cleanup_worktree", new_callable=AsyncMock) as mock_cleanup,
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info) as mock_create,
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == canonical_path
        mock_cleanup.assert_awaited_once_with(worktree, cwd=project)
        mock_create.assert_awaited_once_with(
            issue_id="42",
            branch="feat/issue-42",
            base_branch="HEAD",
            project_dir=project,
        )

    async def test_canonical_path_does_not_trigger_cleanup_on_recreate(self, tmp_path: Path) -> None:
        """When the worktree already lives at the canonical path, no relocation cleanup is needed."""
        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"
        worktree.mkdir(parents=True)
        fake_info = WorktreeInfo(path=worktree, branch="feat/issue-42", issue_id="42")

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.worktree.cleanup_worktree", new_callable=AsyncMock) as mock_cleanup,
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info),
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == worktree
        mock_cleanup.assert_not_awaited()

    async def test_unusable_with_unknown_branch_returns_none(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"

        with patch("sova.git.worktree.create_worktree", new_callable=AsyncMock) as mock_create:
            result = await ensure_worktree_usable(project, worktree, branch="")

        assert result is None
        mock_create.assert_not_awaited()

    async def test_recreate_failure_returns_none(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"

        with patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result is None

    async def test_unrepairable_missing_artifacts_returns_none(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".git").touch()

        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()),
            patch("sova.git.worktree.ensure_claude_artifacts"),
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result is None

    async def test_unrepairable_noncritical_artifact_still_returns_worktree(self, tmp_path: Path) -> None:
        """A non-.claude/commands artifact that can't be repopulated must not discard the worktree."""
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        (project / ".claude" / "rules").mkdir(parents=True)
        (project / ".claude" / "rules" / "arch.md").write_text("rules")
        worktree = tmp_path / "worktree"
        (worktree / ".claude" / "commands").mkdir(parents=True)
        (worktree / ".claude" / "commands" / "dev.md").write_text("cmd")
        (worktree / ".git").touch()
        # rules is entirely absent from the worktree and stays that way: the
        # repopulate attempt is mocked to a no-op, matching a real unrepairable
        # failure (e.g. permission denied) rather than a transient one.
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=_shell_ok()),
            patch("sova.git.worktree.ensure_claude_artifacts"),
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-1")

        assert result == worktree
        assert not (worktree / ".claude" / "rules").exists()

    async def test_is_dir_permission_error_triggers_recreate(self, tmp_path: Path) -> None:
        """An OSError from Path.is_dir() on the worktree path is treated as needing recreate, not raised."""
        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"
        fake_info = WorktreeInfo(path=worktree, branch="feat/issue-42", issue_id="42")
        real_is_dir = Path.is_dir

        def _raise_for_worktree(self: Path) -> bool:
            if self == worktree:
                raise PermissionError("denied")
            return real_is_dir(self)

        with (
            patch.object(Path, "is_dir", _raise_for_worktree),
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info) as mock_create,
        ):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == worktree
        mock_create.assert_awaited_once()


class TestResolveIssueWorktreeOSErrorHandling:
    """A filesystem probe failure inside _resolve_issue_worktree() must degrade to project_dir, never raise.

    Regression coverage: the issue-id-based worktree reuse block had no
    try/except around ``candidate.is_dir()`` or the ``ensure_worktree_usable()``
    call, so a PermissionError there would propagate out of
    ``_resolve_issue_worktree()`` and crash ``start_agent()``/``start_command()``
    instead of degrading to ``project_dir``.
    """

    async def test_candidate_is_dir_oserror_falls_through(self, tmp_path: Path) -> None:
        from sova.runs.context import _resolve_issue_worktree

        project = tmp_path / "project"
        project.mkdir()
        worktree = project / ".claude" / "worktrees" / "42"
        real_is_dir = Path.is_dir

        def _raise_for_worktree(self: Path) -> bool:
            if self == worktree:
                raise PermissionError("denied")
            return real_is_dir(self)

        with patch.object(Path, "is_dir", _raise_for_worktree):
            result = await _resolve_issue_worktree("42", project)

        assert result == project

    async def test_ensure_worktree_usable_oserror_falls_through(self, tmp_path: Path) -> None:
        from sova.runs.context import _resolve_issue_worktree

        project = tmp_path / "project"
        worktree = project / ".claude" / "worktrees" / "42"
        worktree.mkdir(parents=True)

        with patch(
            "sova.runs.context.ensure_worktree_usable",
            new_callable=AsyncMock,
            side_effect=PermissionError("denied"),
        ):
            result = await _resolve_issue_worktree("42", project)

        assert result == project

    async def test_unusable_issue_id_worktree_is_not_reprobed_via_branch_lookup(self, tmp_path: Path) -> None:
        """When the branch-based lookup resolves to the same path already probed via the
        issue-id branch, it must not be probed a second time (duplicate git subprocess +
        possible repopulate attempt for a result already known).
        """
        from sova.runs.context import _resolve_issue_worktree

        project = tmp_path / "project"
        worktree = project / ".claude" / "worktrees" / "42"
        worktree.mkdir(parents=True)

        with (
            patch(
                "sova.runs.context.ensure_worktree_usable",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_usable,
            patch(
                "sova.runs.context.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=worktree,
            ),
        ):
            result = await _resolve_issue_worktree("42", project, branch_name="feat/issue-42")

        assert result == project
        mock_usable.assert_awaited_once()


class TestEnsureWorktreeUsableRealWorktree:
    """Integration-style tests against a real git repo and a real, git-linked worktree.

    Regression coverage for a bug where ensure_worktree_usable() mocked out at
    the unit-test level hid the caller's real fallthrough behavior: a real,
    still-checked-out worktree that ensure_worktree_usable() could not repair
    used to make _resolve_issue_worktree() (sova/runs/context.py)
    fall through to creating a brand-new worktree under a different identity
    for a branch git already has checked out elsewhere, which git refuses.
    """

    async def _init_repo(self, project: Path) -> None:
        await run_shell("git", "init", "-q", "-b", "main", cwd=project)
        await run_shell("git", "config", "user.email", "test@example.com", cwd=project)
        await run_shell("git", "config", "user.name", "Test User", cwd=project)
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "dev.md").write_text("cmd")
        (project / ".claude" / "rules").mkdir(parents=True)
        (project / ".claude" / "rules" / "arch.md").write_text("rules")
        (project / "README.md").write_text("hello")
        await run_shell("git", "add", "-A", cwd=project)
        await run_shell("git", "commit", "-q", "-m", "init", cwd=project)

    async def test_real_worktree_missing_unrepairable_noncritical_artifact_is_reused(self, tmp_path: Path) -> None:
        """A real, git-valid worktree missing only .claude/rules (unrepairable) is reused, not discarded."""
        project = tmp_path / "project"
        project.mkdir()
        await self._init_repo(project)

        info = await create_worktree(issue_id="42", branch="feat/issue-42", base_branch="HEAD", project_dir=project)
        worktree = info.path
        assert (worktree / ".claude" / "rules" / "arch.md").is_file()

        shutil.rmtree(worktree / ".claude" / "rules")
        real_copytree = shutil.copytree

        def _fail_on_rules(src: str, dst: str, **kwargs: object) -> str:
            if Path(src).name == "rules":
                raise OSError("permission denied")
            return real_copytree(src, dst, **kwargs)

        with patch("sova.git.worktree.shutil.copytree", side_effect=_fail_on_rules):
            result = await ensure_worktree_usable(project, worktree, branch="feat/issue-42")

        assert result == worktree
        assert not (worktree / ".claude" / "rules").exists()

    async def test_resolver_falls_back_to_project_dir_without_conflicting_create(self, tmp_path: Path) -> None:
        """_resolve_issue_worktree must not attempt a conflicting create_worktree() call.

        The branch is genuinely checked out at a real worktree whose
        .claude/commands (critical) cannot be repopulated. The resolver must
        fall back to project_dir directly rather than trying to create a
        second worktree for the same already-checked-out branch under a
        different identity, which git would refuse.
        """
        from sova.runs.context import _resolve_issue_worktree

        project = tmp_path / "project"
        project.mkdir()
        await self._init_repo(project)

        info = await create_worktree(issue_id="pr-99", branch="feat/issue-42", base_branch="HEAD", project_dir=project)
        worktree = info.path
        shutil.rmtree(worktree / ".claude" / "commands")

        with patch("sova.git.worktree.ensure_claude_artifacts"):
            result = await _resolve_issue_worktree("", project, branch_name="feat/issue-42", pr_number=99)

        assert result == project

    async def test_missing_git_file_recreates_worktree_not_walk_up_false_positive(self, tmp_path: Path) -> None:
        """A worktree whose ``.git`` file was deleted entirely must be recreated, not reused.

        The canonical worktree location is nested directly under project_dir,
        which has its own ``.git``. With no ``.git`` marker of its own left
        behind, git's repository discovery would otherwise walk upward and
        resolve to the *primary* checkout's repository, making a naive
        ``git rev-parse --git-dir`` probe run from the worktree directory
        report success even though the directory has no independent worktree
        linkage. This must be caught before ensure_worktree_usable() reports
        the directory as usable.
        """
        project = tmp_path / "project"
        project.mkdir()
        await self._init_repo(project)

        info = await create_worktree(issue_id="55", branch="feat/issue-55", base_branch="HEAD", project_dir=project)
        worktree = info.path
        assert (worktree / ".git").exists()

        (worktree / ".git").unlink()

        # Confirm the walk-up would otherwise silently succeed against the
        # primary checkout's repository, which is exactly the false positive
        # this test guards against.
        walked_up = await run_shell("git", "rev-parse", "--git-dir", cwd=worktree)
        assert walked_up.success

        result = await ensure_worktree_usable(project, worktree, branch="feat/issue-55")

        assert result == worktree
        assert (worktree / ".git").exists()
        head = await run_shell("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=worktree)
        assert head.stdout.strip() == "feat/issue-55"
        # The original worktree (and its branch checkout) must be left alone:
        # no second worktree should have been created anywhere.
        list_result = await run_shell("git", "worktree", "list", "--porcelain", cwd=project)
        assert list_result.stdout.count("worktree ") == 2  # project_dir itself + the one real worktree

    async def test_directory_deleted_registration_intact_recreates_worktree(self, tmp_path: Path) -> None:
        """A worktree directory removed out from under git, with the registration still intact, is recreated.

        ``git worktree list --porcelain`` keeps reporting a worktree whose
        directory was deleted directly (``rm -rf``, a failed cleanup, disk
        recovery) rather than via ``git worktree remove``. This must go
        through the real recreate path (prune-then-add inside
        create_worktree()) end to end, with no mocking, unlike
        test_missing_directory_recreates_worktree above which only proves the
        caller's branching logic against a fully mocked create_worktree().
        """
        project = tmp_path / "project"
        project.mkdir()
        await self._init_repo(project)

        info = await create_worktree(issue_id="66", branch="feat/issue-66", base_branch="HEAD", project_dir=project)
        worktree = info.path
        assert worktree.is_dir()

        list_before = await run_shell("git", "worktree", "list", "--porcelain", cwd=project)
        assert str(worktree) in list_before.stdout

        shutil.rmtree(worktree)
        assert not worktree.exists()
        # The registration survives a direct directory removal: git only
        # forgets it on `git worktree remove`/`prune`.
        list_after_rm = await run_shell("git", "worktree", "list", "--porcelain", cwd=project)
        assert str(worktree) in list_after_rm.stdout

        result = await ensure_worktree_usable(project, worktree, branch="feat/issue-66")

        assert result == worktree
        assert worktree.is_dir()
        assert (worktree / ".git").exists()
        head = await run_shell("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=worktree)
        assert head.stdout.strip() == "feat/issue-66"
        list_result = await run_shell("git", "worktree", "list", "--porcelain", cwd=project)
        assert list_result.stdout.count("worktree ") == 2  # project_dir itself + the recreated worktree


class TestEnsureClaudeArtifactsNeverOverwritesTracked:
    """A destination the worktree's branch tracks must survive an artifact sync.

    ensure_claude_artifacts() exists to supply .claude/ content a worktree would
    otherwise lack. It used to overwrite unconditionally via copytree's
    dirs_exist_ok, which replaced a branch's committed .claude/rules/*.md with
    the primary checkout's copy: the agent then committed that revert as its own
    change (issue #1090, observed on PR #1085). The same overwrite propagated a
    dirty primary checkout's .claude/commands/ into every worktree, where
    RearrangeCommitsStep's gate read it as the agent's uncommitted work.
    """

    @staticmethod
    def _git(cwd: Path, *args: str) -> None:
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)

    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "wt"
        repo.mkdir()
        self._git(repo, "init", "-q")
        self._git(repo, "config", "user.email", "t@example.com")
        self._git(repo, "config", "user.name", "t")
        return repo

    def test_tracked_rules_file_is_not_overwritten(self, tmp_path: Path) -> None:
        from sova.git.worktree import ensure_claude_artifacts

        project = tmp_path / "project"
        (project / ".claude" / "rules").mkdir(parents=True)
        (project / ".claude" / "rules" / "architecture.md").write_text("PRIMARY VERSION")

        worktree = self._repo(tmp_path)
        (worktree / ".claude" / "rules").mkdir(parents=True)
        (worktree / ".claude" / "rules" / "architecture.md").write_text("BRANCH VERSION")
        self._git(worktree, "add", ".claude/rules/architecture.md")
        self._git(worktree, "commit", "-qm", "branch doc")

        ensure_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "rules" / "architecture.md").read_text() == "BRANCH VERSION"

    def test_untracked_file_is_still_copied(self, tmp_path: Path) -> None:
        """The gitignored case this function exists for must keep working."""
        from sova.git.worktree import ensure_claude_artifacts

        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "develop.md").write_text("PRIMARY COMMAND")

        worktree = self._repo(tmp_path)

        ensure_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "commands" / "develop.md").read_text() == "PRIMARY COMMAND"

    def test_tracked_and_untracked_siblings_are_handled_independently(self, tmp_path: Path) -> None:
        from sova.git.worktree import ensure_claude_artifacts

        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "tracked.md").write_text("PRIMARY")
        (project / ".claude" / "commands" / "fresh.md").write_text("PRIMARY FRESH")

        worktree = self._repo(tmp_path)
        (worktree / ".claude" / "commands").mkdir(parents=True)
        (worktree / ".claude" / "commands" / "tracked.md").write_text("BRANCH")
        self._git(worktree, "add", ".claude/commands/tracked.md")
        self._git(worktree, "commit", "-qm", "branch command")

        ensure_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "commands" / "tracked.md").read_text() == "BRANCH"
        assert (worktree / ".claude" / "commands" / "fresh.md").read_text() == "PRIMARY FRESH"

    def test_tracked_but_deleted_file_is_restored(self, tmp_path: Path) -> None:
        """Tracking protects existing content, not a gap.

        A destination the branch tracks but that is missing from disk has nothing
        to preserve, so it must be copied. Skipping it leaves the gap permanent,
        and ensure_worktree_usable() (issue #976) treats an unrepairable
        .claude/commands as fatal and falls back to running the agent in the
        primary checkout, which is precisely what both it and this function exist
        to prevent.
        """
        from sova.git.worktree import ensure_claude_artifacts

        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "develop.md").write_text("PRIMARY COMMAND")

        worktree = self._repo(tmp_path)
        (worktree / ".claude" / "commands").mkdir(parents=True)
        installed = worktree / ".claude" / "commands" / "develop.md"
        installed.write_text("BRANCH VERSION")
        self._git(worktree, "add", ".claude/commands/develop.md")
        self._git(worktree, "commit", "-qm", "branch command")

        # Still tracked in the index, but gone from disk: the issue-976 scenario.
        installed.unlink()

        ensure_claude_artifacts(project, worktree)

        assert installed.read_text() == "PRIMARY COMMAND"

    def test_falls_back_to_copying_when_git_is_unavailable(self, tmp_path: Path) -> None:
        """A failed `git ls-files` must not skip a worktree's setup entirely."""
        from sova.git.worktree import ensure_claude_artifacts

        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        (project / ".claude" / "commands" / "develop.md").write_text("PRIMARY COMMAND")

        worktree = tmp_path / "not-a-repo"
        worktree.mkdir()

        ensure_claude_artifacts(project, worktree)

        assert (worktree / ".claude" / "commands" / "develop.md").read_text() == "PRIMARY COMMAND"


_REASON = "develop (timeout)"


@pytest.fixture
def branch(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> InvariantRepo:
    """A feature branch off origin/main, with git's isolated config exported to the code under test."""
    for key, value in invariant_repo.env.items():
        if key.startswith("GIT_"):
            monkeypatch.setenv(key, value)
    invariant_repo.start_branch()
    return invariant_repo


async def _preserve(repo: InvariantRepo, *, run_id: int | None = 7, step_name: str = "develop") -> bool:
    return await preserve_partial_work(repo.dir, _REASON, run_id=run_id, step_name=step_name)


def _changes(repo: InvariantRepo) -> list[str]:
    """Every path change in every commit ahead of main, as ``A\tpath`` lines."""
    return repo.git("log", "--format=", "--name-status", "--no-renames", "origin/main..HEAD").splitlines()


def _commits_ahead(repo: InvariantRepo) -> int:
    return int(repo.git("rev-list", "--count", "origin/main..HEAD"))


def _push(repo: InvariantRepo) -> None:
    repo.git("push", "-q", "origin", "HEAD")


def _fetch_only(repo: InvariantRepo, *refspecs: str) -> None:
    repo.git("config", "--unset-all", "remote.origin.fetch")
    for refspec in refspecs:
        repo.git("config", "--add", "remote.origin.fetch", refspec)


def _push_without_a_tracking_ref(repo: InvariantRepo) -> None:
    _fetch_only(repo, "+refs/heads/main:refs/remotes/origin/main")
    _push(repo)
    assert repo.git("for-each-ref", "--contains", "HEAD", "refs/remotes") == ""


def _exclude_a_branch_from_fetches(repo: InvariantRepo) -> None:
    _fetch_only(repo, "+refs/heads/*:refs/remotes/origin/*", "^refs/heads/private")


def _add_a_remote_without_a_refspec(repo: InvariantRepo) -> None:
    repo.git("config", "remote.mirror.url", str(repo.origin))


def _detach(repo: InvariantRepo) -> None:
    repo.git("checkout", "-q", "--detach")


def _leave_an_am_unfinished(repo: InvariantRepo) -> None:
    (repo.dir / ".git" / "rebase-apply").mkdir()


def _leave_a_rebase_unfinished(repo: InvariantRepo) -> None:
    (repo.dir / ".git" / "rebase-merge").mkdir()


def _leave_a_merge_unfinished(repo: InvariantRepo) -> None:
    repo.git("checkout", "-q", "-b", "side", "origin/main")
    repo.write("side.py", "side\n")
    repo.commit("feat(core): side")
    repo.git("checkout", "-q", "-")
    repo.git("merge", "-q", "--no-commit", "--no-ff", "side")
    assert (repo.dir / ".git" / "MERGE_HEAD").exists()


def _reword_without_a_trailer(repo: InvariantRepo) -> None:
    repo.git("commit", "-q", "--amend", "-m", repo.git("log", "-1", "--format=%s"))


def _reword_to_another_subject(repo: InvariantRepo) -> None:
    repo.git("commit", "-q", "--amend", "-m", "feat(core): work", "-m", repo.git("log", "-1", "--format=%b"))


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _reject_every_commit(repo: InvariantRepo) -> None:
    _script(repo.dir / ".git" / "hooks" / "commit-msg", "exit 1")


# What makes the HEAD preserve commit one that must not be rewritten.
_NOT_AMENDABLE = pytest.mark.parametrize(
    ("change_head", "caller"),
    [
        pytest.param(_push, {}, id="pushed"),
        pytest.param(_push_without_a_tracking_ref, {}, id="pushed-without-a-tracking-ref"),
        pytest.param(_exclude_a_branch_from_fetches, {}, id="branches-left-out-of-fetches"),
        pytest.param(_add_a_remote_without_a_refspec, {}, id="remote-without-a-refspec"),
        pytest.param(_detach, {}, id="detached-head"),
        pytest.param(_leave_an_am_unfinished, {}, id="am-in-progress"),
        pytest.param(_leave_a_rebase_unfinished, {}, id="rebase-in-progress"),
        pytest.param(_leave_a_merge_unfinished, {}, id="merge-in-progress"),
        pytest.param(_reword_without_a_trailer, {}, id="no-trailer"),
        pytest.param(_reword_to_another_subject, {}, id="another-subject"),
        pytest.param(lambda repo: None, {"run_id": 8}, id="another-run"),
        pytest.param(lambda repo: None, {"step_name": "address_review"}, id="another-step"),
        pytest.param(lambda repo: None, {"run_id": None}, id="caller-without-a-run"),
    ],
)


class TestPreserveAmendsItsOwnCommit:
    """A second timeout in one step amends the first one's commit instead of stacking another (#1797)."""

    async def test_a_file_added_then_deleted_is_in_no_commit(self, branch: InvariantRepo) -> None:
        branch.write("feature.py", "v1\n")
        branch.write("scratch.py", "tmp\n")
        assert await _preserve(branch) is True
        subject = branch.git("log", "-1", "--format=%s")

        branch.write("feature.py", "v2\n")
        (branch.dir / "scratch.py").unlink()
        assert await _preserve(branch) is True

        assert _changes(branch) == ["A\tfeature.py"]
        assert _commits_ahead(branch) == 1
        assert branch.git("show", "HEAD:feature.py") == "v2"
        assert branch.git("log", "-1", "--format=%s") == subject == f"chore(core): preserve partial work from {_REASON}"

    async def test_the_commit_stays_when_the_second_preserve_undoes_the_first(self, branch: InvariantRepo) -> None:
        branch.write("scratch.py", "tmp\n")
        assert await _preserve(branch) is True

        (branch.dir / "scratch.py").unlink()
        assert await _preserve(branch) is True

        assert _changes(branch) == []
        assert _commits_ahead(branch) == 1

    async def test_a_clean_worktree_leaves_head_alone(self, branch: InvariantRepo) -> None:
        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        head = branch.git("rev-parse", "HEAD")

        assert await _preserve(branch) is False

        assert branch.git("rev-parse", "HEAD") == head

    @_NOT_AMENDABLE
    async def test_any_other_head_gets_a_new_commit(
        self, branch: InvariantRepo, change_head: Callable[[InvariantRepo], None], caller: dict[str, object]
    ) -> None:
        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        change_head(branch)
        head = branch.git("rev-parse", "HEAD")

        branch.write("feature.py", "v2\n")
        assert await _preserve(branch, **caller) is True

        assert branch.git("rev-parse", "HEAD~1") == head
        assert branch.git("show", "HEAD:feature.py") == "v2"

    async def test_callers_without_a_run_never_share_a_commit(self, branch: InvariantRepo) -> None:
        for content in ("v1\n", "v2\n"):
            branch.write("feature.py", content)
            assert await _preserve(branch, run_id=None) is True

        assert _commits_ahead(branch) == 2

    async def test_a_commit_on_top_of_the_preserve_is_not_rewritten(self, branch: InvariantRepo) -> None:
        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        branch.write("other.py", "x\n")
        head = branch.commit("feat(core): work")
        branch.write("feature.py", "v2\n")

        assert await _preserve(branch) is True

        assert branch.git("rev-parse", "HEAD~1") == head

    @pytest.mark.parametrize("lookup", ["for-each-ref", "remote"])
    async def test_an_unanswered_push_lookup_counts_as_pushed(self, branch: InvariantRepo, lookup: str) -> None:
        async def fail_the_lookup(*args: str, **kwargs: object) -> ShellResult:
            if lookup in args:
                return _shell_fail()
            return await run_shell(*args, **kwargs)

        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        head = branch.git("rev-parse", "HEAD")
        branch.write("feature.py", "v2\n")

        with patch("sova.git.worktree.run", side_effect=fail_the_lookup):
            assert await _preserve(branch) is True

        assert branch.git("rev-parse", "HEAD~1") == head

    async def test_a_failed_amend_is_reported_and_keeps_head(self, branch: InvariantRepo) -> None:
        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        head = branch.git("rev-parse", "HEAD")
        _reject_every_commit(branch)
        branch.write("feature.py", "v2\n")

        assert await _preserve(branch) is False

        assert branch.git("rev-parse", "HEAD") == head
        assert (branch.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"


class TestDropVanishedPreservedFiles:
    """A scratch file a timeout preserved and a normal pass deleted leaves the preserve commit (#1797)."""

    async def _drop(self, repo: InvariantRepo, *, run_id: int | None = 7, step_name: str = "develop") -> None:
        await drop_vanished_preserved_files(repo.dir, run_id=run_id, step_name=step_name)

    async def test_drops_only_the_vanished_files(self, branch: InvariantRepo) -> None:
        for path in ("kept1.py", "kept[1].py", "staged-delete.py", "old-name.py"):
            branch.write(path, f"{path}\n")
        await _preserve(branch)

        # Read as a glob, this name would pull the edit to kept1.py into the amend.
        (branch.dir / "kept[1].py").unlink()
        branch.git("rm", "-q", "staged-delete.py")
        branch.git("mv", "old-name.py", "new-name.py")
        branch.write("kept1.py", "edited\n")
        branch.write("staged.py", "staged\n")
        branch.git("add", "staged.py")
        branch.write("untracked.py", "untracked\n")
        await self._drop(branch)

        assert _changes(branch) == ["A\tkept1.py"]
        assert _commits_ahead(branch) == 1
        assert branch.git("show", "HEAD:kept1.py") == "kept1.py"
        assert sorted(branch.git("status", "--porcelain").splitlines()) == [
            "?? untracked.py",
            "A  new-name.py",
            "A  staged.py",
            "M kept1.py",
        ]

    async def test_ignores_tracked_files_the_preserve_changed_or_deleted(self, branch: InvariantRepo) -> None:
        branch.write("changed.py", "v1\n")
        branch.write("deleted.py", "v1\n")
        branch.commit("feat(core): work")
        branch.write("changed.py", "v2\n")
        branch.write("scratch.py", "tmp\n")
        (branch.dir / "deleted.py").unlink()
        await _preserve(branch)

        (branch.dir / "changed.py").unlink()
        (branch.dir / "scratch.py").unlink()
        await self._drop(branch)

        preserved = branch.git("show", "--format=", "--name-status", "HEAD").splitlines()
        assert preserved == ["M\tchanged.py", "D\tdeleted.py"]

    @_NOT_AMENDABLE
    async def test_leaves_any_other_head_alone(
        self, branch: InvariantRepo, change_head: Callable[[InvariantRepo], None], caller: dict[str, object]
    ) -> None:
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)
        change_head(branch)
        head = branch.git("rev-parse", "HEAD")

        (branch.dir / "scratch.py").unlink()
        await self._drop(branch, **caller)

        assert branch.git("rev-parse", "HEAD") == head

    @pytest.mark.parametrize("staged", [False, True], ids=["untracked", "staged"])
    async def test_drops_a_file_replaced_by_a_directory(self, branch: InvariantRepo, staged: bool) -> None:
        branch.write("feature.py", "v1\n")
        branch.write("scratch", "tmp\n")
        await _preserve(branch)

        (branch.dir / "scratch").unlink()
        branch.write("scratch/a.py", "a\n")
        if staged:
            branch.git("add", "-A")
        await self._drop(branch)

        assert _changes(branch) == ["A\tfeature.py"]
        assert branch.git("status", "--porcelain") == ("A  scratch/a.py" if staged else "?? scratch/")
        assert (branch.dir / "scratch" / "a.py").read_text(encoding="utf-8") == "a\n"

    async def test_keeps_newer_staged_content_of_a_vanished_file(self, branch: InvariantRepo) -> None:
        branch.write("scratch.py", "v1\n")
        branch.write("gone.py", "tmp\n")
        await _preserve(branch)

        branch.write("scratch.py", "v2\n")
        branch.git("add", "scratch.py")
        (branch.dir / "scratch.py").unlink()
        (branch.dir / "gone.py").unlink()
        await self._drop(branch)

        assert _changes(branch) == ["A\tscratch.py"]
        assert branch.git("show", ":scratch.py") == "v2"

    async def test_a_commit_made_during_the_check_is_not_rewritten(self, branch: InvariantRepo) -> None:
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)
        (branch.dir / "scratch.py").unlink()

        async def commit_first(*args: str, **kwargs: object) -> ShellResult:
            if "diff-tree" in args:
                branch.git("commit", "-q", "--allow-empty", "-m", "feat(core): concurrent")
            return await run_shell_checked(*args, **kwargs)

        with patch("sova.git.worktree.run_checked", side_effect=commit_first):
            await self._drop(branch)

        assert branch.git("log", "-1", "--format=%s") == "feat(core): concurrent"

    async def test_leaves_head_alone_when_nothing_vanished(self, branch: InvariantRepo) -> None:
        branch.write("feature.py", "v1\n")
        await _preserve(branch)
        head = branch.git("rev-parse", "HEAD")

        branch.write("feature.py", "v2\n")
        await self._drop(branch)

        assert branch.git("rev-parse", "HEAD") == head

    async def test_keeps_an_added_submodule(self, branch: InvariantRepo) -> None:
        """Its path is a directory from the start, which is not a file replaced by one."""
        branch.git("clone", "-q", str(branch.origin), "nested")
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)

        (branch.dir / "scratch.py").unlink()
        await self._drop(branch)

        assert _changes(branch) == ["A\tnested"]

    async def test_runs_no_hook(self, branch: InvariantRepo) -> None:
        """A hook can outlast the step deadline while git holds a lock."""
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)
        ran = branch.dir / ".git" / "hook-ran"
        for hook in ("pre-commit", "commit-msg", "post-commit", "post-index-change", "reference-transaction"):
            _script(branch.dir / ".git" / "hooks" / hook, f"echo {hook} >> '{ran}'\nexit 1")

        (branch.dir / "scratch.py").unlink()
        await self._drop(branch)

        assert not ran.exists()
        assert _changes(branch) == []

    async def test_keeps_the_message_and_signs_as_configured(
        self, branch: InvariantRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)
        message = branch.git("log", "-1", "--format=%B")
        signer = _script(
            tmp_path / "bin" / "gpg",
            # git before 2.35 finds SIG_CREATED only after a newline, so another status line goes first.
            "cat > /dev/null\necho '[GNUPG:] BEGIN_SIGNING' >&2\necho '[GNUPG:] SIG_CREATED ' >&2\n"
            "echo '-----BEGIN PGP SIGNATURE-----'\necho '-----END PGP SIGNATURE-----'",
        )
        branch.git("config", "gpg.format", "openpgp")
        branch.git("config", "gpg.program", str(signer))
        # The suite turns signing off through these variables, which win over the repository's own config.
        for name in [name for name, value in os.environ.items() if value == "commit.gpgsign"]:
            monkeypatch.setenv(name.replace("_KEY_", "_VALUE_"), "true")

        (branch.dir / "scratch.py").unlink()
        await self._drop(branch)

        assert _changes(branch) == []
        assert branch.git("log", "-1", "--no-show-signature", "--format=%B") == message
        assert "BEGIN PGP SIGNATURE" in branch.git("cat-file", "commit", "HEAD")

    @pytest.mark.parametrize(
        ("locked", "scratch_status"),
        [("index", "D scratch.py"), ("refs/heads/{branch}", "D  scratch.py")],
        ids=["index-locked", "branch-locked"],
    )
    async def test_a_failed_amend_leaves_an_uncommitted_deletion(
        self, branch: InvariantRepo, locked: str, scratch_status: str
    ) -> None:
        branch.write("scratch.py", "tmp\n")
        await _preserve(branch)
        head = branch.git("rev-parse", "HEAD")
        (branch.dir / "scratch.py").unlink()
        lock = branch.dir / ".git" / f"{locked.format(branch=branch.git('branch', '--show-current'))}.lock"
        lock.touch()

        with capture_logs() as logs:
            await self._drop(branch)
        lock.unlink()

        assert "worktree.partial_work.drop_vanished_failed" in {entry["event"] for entry in logs}
        assert branch.git("rev-parse", "HEAD") == head
        assert branch.git("status", "--porcelain") == scratch_status


class TestDropVanishedPreservedFilesCancelled:
    """The step deadline can fire at any point of the cleanup, and the engine then preserves in the same worktree."""

    async def _cancel_at(
        self, repo: InvariantRepo, at: Callable[[tuple[str, ...], dict[str, object]], bool], *, fail: bool = False
    ) -> None:
        """Cancel the cleanup, twice, while the git command that *at* picks is running."""
        started = asyncio.Event()

        async def slow(*args: str, **kwargs: object) -> ShellResult:
            if at(args, kwargs):
                started.set()
                await asyncio.sleep(0.2)
                if fail:
                    raise RuntimeError("index is locked")
            return await run_shell_checked(*args, **kwargs)

        with patch("sova.git.worktree.run_checked", side_effect=slow):
            cleanup = asyncio.create_task(drop_vanished_preserved_files(repo.dir, run_id=7, step_name="develop"))
            async with asyncio.timeout(30):
                await started.wait()
            for _ in range(2):
                cleanup.cancel()
                await asyncio.sleep(0)
            with contextlib.suppress(asyncio.CancelledError):
                await cleanup
        assert cleanup.cancelled()

    @staticmethod
    def _on_the_real_index(args: tuple[str, ...], kwargs: dict[str, object]) -> bool:
        return "update-index" in args and kwargs["env"] is None

    async def _preserved_then_deleted(self, repo: InvariantRepo) -> str:
        repo.write("feature.py", "v1\n")
        repo.write("scratch.py", "tmp\n")
        await _preserve(repo)
        (repo.dir / "scratch.py").unlink()
        return repo.git("rev-parse", "HEAD")

    async def test_before_a_lock_is_taken_nothing_moves(self, branch: InvariantRepo) -> None:
        head = await self._preserved_then_deleted(branch)

        await self._cancel_at(branch, lambda args, _kwargs: "write-tree" in args)

        assert branch.git("rev-parse", "HEAD") == head
        assert branch.git("status", "--porcelain") == "D scratch.py"
        assert await _preserve(branch) is True
        assert _changes(branch) == ["A\tfeature.py"]

    async def test_once_a_lock_is_taken_it_finishes_first(self, branch: InvariantRepo) -> None:
        await self._preserved_then_deleted(branch)

        await self._cancel_at(branch, self._on_the_real_index)

        assert _changes(branch) == ["A\tfeature.py"]
        assert branch.git("status", "--porcelain") == ""
        assert list((branch.dir / ".git").rglob("*.lock")) == []

    async def test_a_failure_after_the_cancel_is_logged(self, branch: InvariantRepo) -> None:
        head = await self._preserved_then_deleted(branch)

        with capture_logs() as logs:
            await self._cancel_at(branch, self._on_the_real_index, fail=True)

        assert "worktree.partial_work.drop_vanished_failed" in {entry["event"] for entry in logs}
        assert branch.git("rev-parse", "HEAD") == head
