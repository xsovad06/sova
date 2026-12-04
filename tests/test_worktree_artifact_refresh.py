"""A command sync also refreshes the rendered commands and skills in every idle worktree (issue #1516).

The sync writes only the primary checkout, so an interactive session in a
worktree kept following the recipes it was created with. The refresh never
overwrites a file the branch tracks (a rebase changes those), never touches a
worktree a live agent runs in, and reports each case by branch.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.git.artifact_refresh import WorktreeRefresh, refresh_worktree_artifacts


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def primary(tmp_path: Path) -> Path:
    repo = tmp_path / "primary"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    _write(repo / ".gitignore", ".claude/worktrees/\n")
    _write(repo / "README.md", "readme\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def _add_worktree(primary: Path, name: str, branch: str) -> Path:
    path = primary / ".claude" / "worktrees" / name
    _git(primary, "worktree", "add", "-q", "-b", branch, str(path))
    return path


@pytest.fixture
def no_agents() -> object:
    with patch("sova.git.artifact_refresh.active_agent_worktrees", AsyncMock(return_value={})) as mock:
        yield mock


@pytest.mark.usefixtures("no_agents")
class TestRefreshWorktreeArtifacts:
    async def test_untracked_copies_in_an_idle_worktree_are_refreshed(self, primary: Path) -> None:
        worktree = _add_worktree(primary, "1", "feat/a")
        _write(worktree / ".claude" / "commands" / "pr.md", "old recipe\n")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")
        _write(primary / ".claude" / "skills" / "review" / "SKILL.md", "synced skill\n")
        _write(primary / ".claude" / "rules" / "local.md", "rules stay out of the refresh\n")

        result = await refresh_worktree_artifacts(primary)

        assert result.payload() == {
            "refreshed": ["feat/a"],
            "busy": [],
            "committed_copy": [],
            "failed": [],
            "error": None,
            "summary": "Worktrees: 1 refreshed.",
        }
        assert (worktree / ".claude" / "commands" / "pr.md").read_text(encoding="utf-8") == "synced recipe\n"
        assert (worktree / ".claude" / "skills" / "review" / "SKILL.md").read_text(encoding="utf-8") == "synced skill\n"
        assert not (worktree / ".claude" / "rules").exists()

    async def test_tracked_copy_is_left_byte_identical_and_its_branch_named(self, primary: Path) -> None:
        _write(primary / ".claude" / "commands" / "pr.md", "committed recipe\n")
        _git(primary, "add", ".claude/commands/pr.md")
        _git(primary, "commit", "-q", "-m", "commit commands")
        worktree = _add_worktree(primary, "2", "feat/b")
        # What a sync leaves in a project that commits .claude/commands/: modified, not committed.
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")

        result = await refresh_worktree_artifacts(primary)

        assert result.refreshed == ["feat/b"]
        assert result.committed_copy == ["feat/b"]
        assert (worktree / ".claude" / "commands" / "pr.md").read_bytes() == b"committed recipe\n"

    async def test_tracked_copy_matching_the_primary_is_not_named(self, primary: Path) -> None:
        _write(primary / ".claude" / "commands" / "pr.md", "current recipe\n")
        _git(primary, "add", ".claude/commands/pr.md")
        _git(primary, "commit", "-q", "-m", "commit commands")
        _add_worktree(primary, "3", "feat/c")

        result = await refresh_worktree_artifacts(primary)

        assert result.committed_copy == []

    async def test_tracked_runtime_skill_that_differs_names_its_branch(self, primary: Path) -> None:
        """Under Codex the runtime's own skills directory is preserved too, so a differing tracked copy is reported."""
        runtime_skill = Path(".agents") / "skills" / "review" / "SKILL.md"
        _write(primary / runtime_skill, "committed skill\n")
        _git(primary, "add", "-f", str(runtime_skill))
        _git(primary, "commit", "-q", "-m", "commit runtime skills")
        worktree = _add_worktree(primary, "10", "feat/h")
        _write(primary / runtime_skill, "synced skill\n")

        skills_dir = primary / ".agents" / "skills"
        adapter = type("Adapter", (), {"name": "codex", "skills_dir": lambda self, root: root / ".agents" / "skills"})()
        with patch("sova.git.artifact_refresh._active_runtime_skills_dirs", return_value=(skills_dir, adapter)):
            result = await refresh_worktree_artifacts(primary)

        assert result.committed_copy == ["feat/h"]
        assert (worktree / runtime_skill).read_bytes() == b"committed skill\n"

    async def test_tracked_runtime_skill_matching_the_primary_is_not_named(self, primary: Path) -> None:
        runtime_skill = Path(".agents") / "skills" / "review" / "SKILL.md"
        _write(primary / runtime_skill, "current skill\n")
        _git(primary, "add", "-f", str(runtime_skill))
        _git(primary, "commit", "-q", "-m", "commit runtime skills")
        _add_worktree(primary, "11", "feat/i")

        skills_dir = primary / ".agents" / "skills"
        adapter = type("Adapter", (), {"name": "codex", "skills_dir": lambda self, root: root / ".agents" / "skills"})()
        with patch("sova.git.artifact_refresh._active_runtime_skills_dirs", return_value=(skills_dir, adapter)):
            result = await refresh_worktree_artifacts(primary)

        assert result.committed_copy == []

    async def test_worktree_with_a_live_agent_is_left_alone(self, primary: Path, no_agents: AsyncMock) -> None:
        busy = _add_worktree(primary, "4", "feat/busy")
        idle = _add_worktree(primary, "5", "feat/idle")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")
        no_agents.return_value = {str(busy.resolve()): 4242}

        result = await refresh_worktree_artifacts(primary)

        assert result.busy == ["feat/busy"]
        assert result.refreshed == ["feat/idle"]
        assert not (busy / ".claude" / "commands" / "pr.md").exists()
        assert (idle / ".claude" / "commands" / "pr.md").is_file()

    async def test_unreadable_agent_list_touches_no_worktree(self, primary: Path, no_agents: AsyncMock) -> None:
        worktree = _add_worktree(primary, "6", "feat/d")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")
        no_agents.side_effect = RuntimeError("Cannot read which worktrees have a running agent: locked")

        result = await refresh_worktree_artifacts(primary)

        # The client-facing text is fixed: the database error stays in the server log.
        assert result.error == "the running agents could not be read"
        assert "locked" not in result.summary()
        assert result.refreshed == []
        assert not (worktree / ".claude" / "commands").exists()

    async def test_failed_copy_is_reported_not_counted_as_refreshed(self, primary: Path) -> None:
        _add_worktree(primary, "7", "feat/e")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")

        with patch("sova.git.artifact_refresh.ensure_claude_artifacts", return_value=["commands"]):
            result = await refresh_worktree_artifacts(primary)

        assert result.failed == ["feat/e"]
        assert result.refreshed == []

    async def test_unknown_tracking_status_fails_closed_before_any_copy(self, primary: Path) -> None:
        worktree = _add_worktree(primary, "8", "feat/f")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")

        with patch("sova.git.artifact_refresh.git_tracked_paths", return_value=None):
            result = await refresh_worktree_artifacts(primary)

        assert result.failed == ["feat/f"]
        assert result.refreshed == []
        assert not (worktree / ".claude" / "commands" / "pr.md").exists()

    async def test_failed_runtime_skill_copy_is_reported_not_counted_as_refreshed(self, primary: Path) -> None:
        _add_worktree(primary, "9", "feat/g")
        _write(primary / ".claude" / "commands" / "pr.md", "synced recipe\n")

        with patch("sova.git.worktree._mirror_runtime_skills", return_value=False):
            result = await refresh_worktree_artifacts(primary)

        assert result.failed == ["feat/g"]
        assert result.refreshed == []

    async def test_project_without_worktrees_reports_nothing(self, primary: Path, no_agents: AsyncMock) -> None:
        result = await refresh_worktree_artifacts(primary)

        assert result == WorktreeRefresh()
        no_agents.assert_not_awaited()


class TestSummary:
    def test_counts_and_committed_branches(self) -> None:
        refresh = WorktreeRefresh(refreshed=["a", "b"], busy=["c"], committed_copy=["b"])

        assert refresh.summary() == "Worktrees: 2 refreshed, 1 busy. 1 branch keeps a committed copy until rebased: b."

    def test_nothing_to_report_is_empty(self) -> None:
        assert WorktreeRefresh().summary() == ""

    def test_error(self) -> None:
        assert WorktreeRefresh(error="db locked").summary() == "Worktrees were not refreshed: db locked"
