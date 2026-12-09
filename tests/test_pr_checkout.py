"""A run on a PR edits only a worktree checked out on that PR's branch, with commits of its own (#1666)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.core.steps.ensure_worktree import EnsureWorktreeStep
from sova.git.pr_checkout import PRCheckout, check_pr_checkout, free_worktree_id
from sova.runs.context import _resolve_issue_worktree
from tests.core_helpers import _make_ctx
from tests.process_fakes import add_worktree, init_pr_repo


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _commit(cwd: Path, name: str) -> None:
    (cwd / name).write_text(f"{name}\n", encoding="utf-8")
    _git(cwd, "add", name)
    _git(cwd, "commit", "-q", "-m", f"chore(core): {name}")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A project on main with two PR branches and one that has no commits of its own, all pushed to a bare origin."""
    return init_pr_repo(tmp_path)


def _push_from_elsewhere(project: Path, branch: str, name: str) -> None:
    """Someone else pushes a commit to *branch*: the project's own branch and origin/<branch> stay where they were."""
    other = project.parent / f"other-{name}"
    _git(project.parent, "clone", "-q", "-b", branch, str(project.parent / "origin.git"), other.name)
    _git(other, "config", "user.email", "test@example.com")
    _git(other, "config", "user.name", "Test User")
    _git(other, "config", "commit.gpgsign", "false")
    _git(other, "config", "core.hooksPath", "/dev/null")
    _commit(other, name)
    _git(other, "push", "-q", "origin", branch)


_worktree = add_worktree


class TestCheckPrCheckout:
    @pytest.mark.parametrize(
        ("checked_out", "branch", "base", "expected"),
        [
            ("feat/new", "feat/new", "main", PRCheckout.READY),
            ("feat/new", "feat/new", "", PRCheckout.READY),
            ("feat/old", "feat/new", "main", PRCheckout.OTHER_BRANCH),
            ("feat/empty", "feat/empty", "main", PRCheckout.AT_BASE),
            ("feat/new", "feat/new", "develop", PRCheckout.UNKNOWN),
        ],
        ids=["on-branch", "no-base-check", "other-branch", "at-base", "missing-origin-base"],
    )
    async def test_states(self, repo: Path, checked_out: str, branch: str, base: str, expected: PRCheckout) -> None:
        wt = _worktree(repo, "42", checked_out)
        assert (await check_pr_checkout(wt, branch, base)).state is expected

    async def test_detached_head_is_unknown(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _git(wt, "checkout", "-q", "--detach")
        check = await check_pr_checkout(wt, "feat/new", "main")
        assert check.state is PRCheckout.UNKNOWN
        assert not check.ready

    async def test_unreadable_directory_is_unknown(self, tmp_path: Path) -> None:
        plain = tmp_path / "not-a-repo"
        plain.mkdir()
        assert (await check_pr_checkout(plain, "feat/new", "main")).state is PRCheckout.UNKNOWN

    async def test_git_os_error_reading_the_branch_is_unknown(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        with patch("sova.git.pr_checkout.run", new=AsyncMock(side_effect=OSError("no git"))):
            check = await check_pr_checkout(wt, "feat/new", "main")
        assert check.state is PRCheckout.UNKNOWN
        assert "cannot read the branch" in check.reason

    async def test_merge_base_os_error_is_unknown(self, repo: Path) -> None:
        from sova.utils.shell import ShellResult

        wt = _worktree(repo, "42", "feat/new")
        on_branch = ShellResult(returncode=0, stdout="feat/new\n", stderr="")
        with patch("sova.git.pr_checkout.run", new=AsyncMock(side_effect=[on_branch, OSError("no git")])):
            check = await check_pr_checkout(wt, "feat/new", "main")
        assert check.state is PRCheckout.UNKNOWN
        assert "cannot compare feat/new with origin/main" in check.reason


class TestCheckPrHead:
    """With ``pr_head`` the checkout must hold the pushed PR head; it is never reset to catch up."""

    async def test_checkout_on_the_pushed_head_is_ready(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True)).ready

    async def test_local_commits_after_the_pushed_head_are_ready(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _commit(wt, "local.txt")
        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True)).ready

    async def test_a_local_rebase_of_the_pushed_head_is_ready(self, repo: Path) -> None:
        """A run that rebased the PR and failed to push still holds every pushed commit, by patch."""
        _git(repo, "checkout", "-q", "main")
        _commit(repo, "moved.txt")
        _git(repo, "push", "-q", "origin", "main")
        wt = _worktree(repo, "42", "feat/new")
        _git(wt, "rebase", "-q", "main")
        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True)).ready

    async def test_checkout_behind_the_pushed_head_is_reported_and_left_alone(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        head = _git(wt, "rev-parse", "HEAD")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")

        check = await check_pr_checkout(wt, "feat/new", "main", pr_head=True)

        assert check.state is PRCheckout.BEHIND_HEAD
        assert "is behind the pushed PR head" in check.reason
        assert _git(wt, "rev-parse", "HEAD") == head

    async def test_a_local_amend_of_the_pushed_head_is_ready(self, repo: Path) -> None:
        """RearrangeCommitsStep folds fixes into pushed commits; a run that then fails before PushStep resumes."""
        wt = _worktree(repo, "42", "feat/new")
        (wt / "new.txt").write_text("folded fix\n", encoding="utf-8")
        _git(wt, "commit", "-q", "-a", "--amend", "--no-edit")

        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True)).ready

    async def test_a_conflicted_rebase_of_the_pushed_head_is_ready(self, repo: Path) -> None:
        """A rebase whose conflict resolution rewrote the pushed commit's patch is still the newer PR."""
        _git(repo, "checkout", "-q", "main")
        (repo / "new.txt").write_text("main's version\n", encoding="utf-8")
        _git(repo, "add", "new.txt")
        _git(repo, "commit", "-q", "-m", "chore(core): conflicting")
        _git(repo, "push", "-q", "origin", "main")
        wt = _worktree(repo, "42", "feat/new")
        rebase = subprocess.run(["git", "rebase", "-q", "main"], cwd=wt, capture_output=True, text=True)
        assert rebase.returncode != 0
        (wt / "new.txt").write_text("resolved\n", encoding="utf-8")
        _git(wt, "add", "new.txt")
        _git(wt, "-c", "core.editor=true", "rebase", "--continue")

        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True)).ready

    async def test_a_pushed_head_the_checkout_never_held_is_diverged(self, repo: Path) -> None:
        """Someone pushed to the PR while this checkout amended its own copy: their commit is not here."""
        wt = _worktree(repo, "42", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        (wt / "new.txt").write_text("local amend\n", encoding="utf-8")
        _git(wt, "commit", "-q", "-a", "--amend", "--no-edit")
        head = _git(wt, "rev-parse", "HEAD")

        check = await check_pr_checkout(wt, "feat/new", "main", pr_head=True)

        assert check.state is PRCheckout.DIVERGED
        assert "never held" in check.reason
        assert _git(wt, "rev-parse", "HEAD") == head

    async def test_without_fetch_the_last_fetched_head_is_used(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        assert (await check_pr_checkout(wt, "feat/new", "main", pr_head=True, fetch=False)).ready

    async def test_unfetchable_head_is_unknown(self, repo: Path) -> None:
        _git(repo, "branch", "feat/local", "feat/new")
        wt = _worktree(repo, "42", "feat/local")
        check = await check_pr_checkout(wt, "feat/local", "main", pr_head=True)
        assert check.state is PRCheckout.UNKNOWN
        assert "cannot fetch" in check.reason

    async def test_head_comparison_failure_is_unknown(self, repo: Path) -> None:
        from sova.utils.shell import ShellResult

        wt = _worktree(repo, "42", "feat/new")
        on_branch = ShellResult(returncode=0, stdout="feat/new\n", stderr="")
        fetched = ShellResult(returncode=0, stdout="", stderr="")
        answers = [on_branch, fetched, OSError("no git")]
        with patch("sova.git.pr_checkout.run", new=AsyncMock(side_effect=answers)):
            check = await check_pr_checkout(wt, "feat/new", pr_head=True)
        assert check.state is PRCheckout.UNKNOWN
        assert "cannot compare" in check.reason


class TestFreeWorktreeId:
    async def test_skips_a_directory_holding_another_branch_and_an_empty_id(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        assert await free_worktree_id(repo, "feat/new", ["42", "--", "pr-101"]) == "pr-101"

    async def test_a_directory_on_the_branch_itself_is_free(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/new")
        assert await free_worktree_id(repo, "feat/new", ["42"]) == "42"

    async def test_a_leftover_directory_is_not_free(self, repo: Path) -> None:
        (repo / ".claude" / "worktrees" / "42").mkdir(parents=True)
        assert await free_worktree_id(repo, "feat/new", ["42"]) == ""

    async def test_an_unreadable_directory_is_not_free(self, repo: Path) -> None:
        with patch.object(Path, "exists", side_effect=OSError("denied")):
            assert await free_worktree_id(repo, "feat/new", ["42"]) == ""


class TestEnsureWorktreeStepRejectsWrongCheckout:
    async def test_issue_worktree_on_the_other_pr_is_left_alone_for_a_pr_worktree(self, repo: Path) -> None:
        """Two open PRs on #42: the run continues PR 101 (feat/new) while worktrees/42 holds PR 100 (feat/old)."""
        old = _worktree(repo, "42", "feat/old")
        (old / "wip.txt").write_text("unpushed work of the other PR\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=old)

        step = EnsureWorktreeStep()
        assert await step.can_skip(ctx) is False
        result = await step.execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == repo / ".claude" / "worktrees" / "pr-101"
        assert _git(ctx.worktree_dir, "branch", "--show-current") == "feat/new"
        assert _git(old, "branch", "--show-current") == "feat/old"
        assert (old / "wip.txt").read_text(encoding="utf-8") == "unpushed work of the other PR\n"

    async def test_occupied_pr_directory_is_left_alone_for_a_branch_worktree(self, repo: Path) -> None:
        """worktrees/42 and worktrees/pr-101 both hold other branches: neither is force-removed."""
        old = _worktree(repo, "42", "feat/old")
        other = _worktree(repo, "pr-101", "feat/empty")
        (other / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")

        result = await EnsureWorktreeStep().execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == repo / ".claude" / "worktrees" / "feat-new"
        assert _git(old, "branch", "--show-current") == "feat/old"
        assert (other / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_no_free_directory_fails_without_removing_any(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        other = _worktree(repo, "pr-101", "feat/empty")
        (repo / ".claude" / "worktrees" / "feat-new").mkdir()
        (other / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")

        result = await EnsureWorktreeStep().execute(ctx)

        assert not result.success
        assert "free worktree ID" in result.error
        assert (other / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_clean_checkout_behind_the_pushed_head_is_fast_forwarded(self, repo: Path) -> None:
        """GitHub's "Update branch" or a human push moved the PR: a clean checkout catches up, fetching once."""
        from sova.git import pr_checkout

        wt = _worktree(repo, "42", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)

        spy = AsyncMock(wraps=pr_checkout.run)
        step = EnsureWorktreeStep()
        with patch("sova.git.pr_checkout.run", new=spy):
            assert await step.can_skip(ctx) is False
            result = await step.execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == wt
        assert (wt / "pushed.txt").exists()
        assert _git(wt, "rev-parse", "HEAD") == _git(wt, "rev-parse", "origin/feat/new")
        assert sum(1 for c in spy.await_args_list if c.args[:2] == ("git", "fetch")) == 1

    async def test_dirty_checkout_behind_the_pushed_head_fails_before_any_edit(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        head = _git(wt, "rev-parse", "HEAD")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        (wt / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)

        step = EnsureWorktreeStep()
        assert await step.can_skip(ctx) is False
        result = await step.execute(ctx)

        assert not result.success
        assert "does not reset or discard" in result.error
        assert _git(wt, "rev-parse", "HEAD") == head
        assert (wt / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_diverged_checkout_fails_before_any_edit(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        (wt / "new.txt").write_text("local amend\n", encoding="utf-8")
        _git(wt, "commit", "-q", "-a", "--amend", "--no-edit")
        head = _git(wt, "rev-parse", "HEAD")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)

        result = await EnsureWorktreeStep().execute(ctx)

        assert not result.success
        assert "diverged" in result.error
        assert _git(wt, "rev-parse", "HEAD") == head

    async def test_amended_checkpoint_worktree_resumes(self, repo: Path) -> None:
        """A run that folded fixes into the pushed commits and failed before PushStep is not blocked on resume."""
        wt = _worktree(repo, "42", "feat/new")
        (wt / "new.txt").write_text("folded fix\n", encoding="utf-8")
        _git(wt, "commit", "-q", "-a", "--amend", "--no-edit")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)

        assert await EnsureWorktreeStep().can_skip(ctx) is True

    async def test_a_skipped_ready_check_is_not_reused_by_a_later_execute(self, repo: Path) -> None:
        """can_skip() answering True leaves nothing behind: a later execute() verifies the worktree again."""
        wt = _worktree(repo, "42", "feat/new")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)
        step = EnsureWorktreeStep()

        assert await step.can_skip(ctx) is True
        _git(wt, "checkout", "-q", "--detach")
        result = await step.execute(ctx)

        assert not result.success

    async def test_checkpoint_worktree_on_the_pushed_head_is_used_as_is(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)

        step = EnsureWorktreeStep()
        result = await step.execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == wt
        assert (await step.validate_output(ctx)).passed

    async def test_dirty_worktree_found_by_branch_behind_the_pushed_head_is_refused(self, repo: Path) -> None:
        wt = _worktree(repo, "pr-101", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        (wt / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")

        result = await EnsureWorktreeStep().execute(ctx)

        assert not result.success
        assert "pushed PR head" in result.error
        assert ctx.worktree_dir is None
        assert not (wt / "pushed.txt").exists()

    async def test_failed_branch_lookup_keeps_a_dirty_worktree_on_the_branch(self, repo: Path) -> None:
        """The lookup by branch fails while worktrees/42 is on feat/new with uncommitted work: it is used as is."""
        wt = _worktree(repo, "42", "feat/new")
        (wt / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")
        lookup = AsyncMock(side_effect=RuntimeError("git worktree list failed"))
        create = AsyncMock(side_effect=AssertionError("create_worktree must not run over it"))
        with (
            patch("sova.core.steps.ensure_worktree.find_worktree_by_branch", new=lookup),
            patch("sova.core.steps.ensure_worktree.create_worktree", new=create),
        ):
            result = await EnsureWorktreeStep().execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == wt
        assert (wt / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_failed_branch_lookup_still_creates_a_free_worktree(self, repo: Path) -> None:
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")
        lookup = AsyncMock(side_effect=RuntimeError("git worktree list failed"))
        with patch("sova.core.steps.ensure_worktree.find_worktree_by_branch", new=lookup):
            result = await EnsureWorktreeStep().execute(ctx)

        assert result.success, result.error
        assert ctx.worktree_dir == repo / ".claude" / "worktrees" / "42"
        assert _git(ctx.worktree_dir, "branch", "--show-current") == "feat/new"

    async def test_worktree_creation_failure_is_reported(self, repo: Path) -> None:
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new")
        create = AsyncMock(side_effect=RuntimeError("git worktree add failed"))
        with patch("sova.core.steps.ensure_worktree.create_worktree", new=create):
            result = await EnsureWorktreeStep().execute(ctx)

        assert not result.success
        assert result.error == "git worktree add failed"
        assert ctx.worktree_dir is None

    async def test_resumed_checkpoint_worktree_on_its_branch_is_done(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/new", worktree_dir=wt)
        assert await EnsureWorktreeStep().can_skip(ctx) is True

    @pytest.mark.parametrize("detach", [False, True], ids=["at-base", "detached"])
    async def test_base_only_or_detached_checkout_fails_before_any_edit(self, repo: Path, detach: bool) -> None:
        wt = _worktree(repo, "42", "feat/empty")
        if detach:
            _git(wt, "checkout", "-q", "--detach")
        head = _git(wt, "rev-parse", "HEAD")
        ctx = _make_ctx(repo, issue_number="42", pr_number=101, branch_name="feat/empty", worktree_dir=wt)

        step = EnsureWorktreeStep()
        assert await step.can_skip(ctx) is False
        result = await step.execute(ctx)

        assert not result.success
        assert "does not reset or discard" in result.error
        assert _git(wt, "rev-parse", "HEAD") == head


class TestIsProjectDir:
    def test_no_path_is_not_the_project(self, tmp_path: Path) -> None:
        from sova.core.steps.ensure_worktree import _is_project_dir

        assert _is_project_dir(None, tmp_path) is False

    def test_unresolvable_path_is_not_the_project(self, tmp_path: Path) -> None:
        from sova.core.steps.ensure_worktree import _is_project_dir

        with patch.object(Path, "resolve", side_effect=OSError("loop")):
            assert _is_project_dir(tmp_path, tmp_path) is False


class TestResolveIssueWorktreeChecksTheBranch:
    async def test_issue_worktree_on_another_branch_is_not_used(self, repo: Path) -> None:
        old = _worktree(repo, "42", "feat/old")

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101)

        assert cwd == repo / ".claude" / "worktrees" / "pr-101"
        assert _git(cwd, "branch", "--show-current") == "feat/new"
        assert _git(old, "branch", "--show-current") == "feat/old"

    async def test_occupied_pr_directory_is_not_removed(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        other = _worktree(repo, "pr-101", "feat/empty")
        (other / "wip.txt").write_text("uncommitted\n", encoding="utf-8")

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101)

        assert cwd == repo / ".claude" / "worktrees" / "feat-new"
        assert _git(cwd, "branch", "--show-current") == "feat/new"
        assert (other / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_no_free_directory_stays_in_the_project(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        other = _worktree(repo, "pr-101", "feat/empty")
        (repo / ".claude" / "worktrees" / "feat-new").mkdir()
        (other / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        reasons: list[str] = []

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101, reasons=reasons)

        assert cwd == repo
        assert (other / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"
        assert len(reasons) == 1
        for name in ("42", "pr-101", "feat-new"):
            assert str(repo / ".claude" / "worktrees" / name) in reasons[0]

    @pytest.mark.parametrize("detach", [False, True], ids=["at-base", "detached"])
    async def test_base_only_or_detached_issue_worktree_stays_in_the_project(self, repo: Path, detach: bool) -> None:
        """A command run never reaches EnsureWorktreeStep, so the base-only checkout is refused before the spawn."""
        wt = _worktree(repo, "42", "feat/empty")
        if detach:
            _git(wt, "checkout", "-q", "--detach")
        head = _git(wt, "rev-parse", "HEAD")
        reasons: list[str] = []

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/empty", pr_number=101, reasons=reasons)

        assert cwd == repo
        assert reasons
        assert "fix the checkout by hand" in reasons[0]
        assert _git(wt, "rev-parse", "HEAD") == head

    async def test_issue_worktree_on_the_pr_branch_is_used(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        assert await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101) == wt

    async def test_failed_branch_lookup_keeps_a_dirty_fallback_worktree(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        wt = _worktree(repo, "pr-101", "feat/new")
        (wt / "wip.txt").write_text("uncommitted\n", encoding="utf-8")
        lookup = AsyncMock(side_effect=RuntimeError("git worktree list failed"))
        create = AsyncMock(side_effect=AssertionError("create_worktree must not run over it"))
        with (
            patch("sova.runs.context.find_worktree_by_branch", new=lookup),
            patch("sova.git.worktree.create_worktree", new=create),
        ):
            cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101)

        assert cwd == wt
        assert (wt / "wip.txt").read_text(encoding="utf-8") == "uncommitted\n"

    async def test_unreadable_worktree_marker_counts_as_taken(self, repo: Path) -> None:
        """An OSError probing worktrees/42/.git is handled like the directory probe, never raised."""
        _worktree(repo, "42", "feat/old")
        marker = repo / ".claude" / "worktrees" / "42" / ".git"
        real_exists = Path.exists

        def exists(self: Path, *args: object, **kwargs: object) -> bool:
            if self == marker:
                raise OSError("stale mount")
            return real_exists(self, *args, **kwargs)

        with patch.object(Path, "exists", new=exists):
            cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101)

        assert cwd == repo / ".claude" / "worktrees" / "pr-101"
        assert _git(cwd, "branch", "--show-current") == "feat/new"

    async def test_unread_pr_branch_never_picks_a_worktree_by_directory_name(self, repo: Path) -> None:
        _worktree(repo, "42", "feat/old")
        assert await _resolve_issue_worktree("42", repo, branch_name="", pr_number=101) == repo


class TestResolveIssueWorktreeStartPointAndHead:
    @staticmethod
    def _push_new_branch(project: Path, branch: str) -> None:
        """Someone else pushes a branch this project never had locally."""
        other = project.parent / "other-new-branch"
        _git(project.parent, "clone", "-q", str(project.parent / "origin.git"), other.name)
        for key, value in (("user.email", "test@example.com"), ("user.name", "Test User"), ("commit.gpgsign", "false")):
            _git(other, "config", key, value)
        _git(other, "checkout", "-q", "-b", branch, "origin/main")
        _commit(other, "remote-only.txt")
        _git(other, "push", "-q", "origin", branch)

    async def test_branch_pushed_from_elsewhere_starts_from_origin_not_head(self, repo: Path) -> None:
        self._push_new_branch(repo, "feat/remote")

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/remote", pr_number=7)

        assert cwd != repo
        assert _git(cwd, "branch", "--show-current") == "feat/remote"
        assert (cwd / "remote-only.txt").exists()

    async def test_pr_branch_found_nowhere_creates_nothing(self, repo: Path) -> None:
        reasons: list[str] = []

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/ghost", pr_number=7, reasons=reasons)

        assert cwd == repo
        assert any("exists neither locally nor on origin" in r for r in reasons)
        assert _git(repo, "branch", "--list", "feat/ghost") == ""

    async def test_command_worktree_behind_the_pushed_head_is_fast_forwarded(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101)

        assert cwd == wt
        assert (wt / "pushed.txt").exists()

    async def test_command_worktree_diverged_from_the_pushed_head_is_refused(self, repo: Path) -> None:
        wt = _worktree(repo, "42", "feat/new")
        _commit(wt, "local.txt")
        _git(wt, "reset", "-q", "--hard", "HEAD~1")
        _commit(wt, "other-local.txt")
        _push_from_elsewhere(repo, "feat/new", "pushed.txt")
        head = _git(wt, "rev-parse", "HEAD")
        reasons: list[str] = []

        cwd = await _resolve_issue_worktree("42", repo, branch_name="feat/new", pr_number=101, reasons=reasons)

        assert cwd == repo
        assert reasons
        assert _git(wt, "rev-parse", "HEAD") == head
