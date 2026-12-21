"""Tests for sova.core.steps._commit_fold: folding a hook fix into its branch commit."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.core.steps import _commit_fold
from sova.core.steps._commit_fold import fold_fix_into_branch, force_add_paths, resolve_fixup_target
from sova.utils.shell import run

BASE = "main"


async def _git(*args: str, cwd: Path) -> None:
    result = await run("git", *args, cwd=cwd)
    assert result.success, f"git {args} failed: {result.stderr}"


def _git_sync(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture(scope="module")
def _base_repo_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repo with one base commit on main, mirrored to refs/remotes/origin/main; built once per module."""
    cwd = tmp_path_factory.mktemp("commit-fold-base")
    _git_sync("init", "-q", "-b", BASE, cwd=cwd)
    _git_sync("config", "user.email", "test@example.com", cwd=cwd)
    _git_sync("config", "user.name", "Test User", cwd=cwd)
    # Neutralize a developer's global git config: commit.gpgsign would make
    # every `git commit` here try to sign (hang on a GPG prompt, or fail),
    # and core.hooksPath would run this repository's own pre-commit hooks
    # against these throwaway trees.
    _git_sync("config", "commit.gpgsign", "false", cwd=cwd)
    _git_sync("config", "core.hooksPath", "/dev/null", cwd=cwd)
    (cwd / "base.txt").write_text("base\n", encoding="utf-8")
    _git_sync("add", "base.txt", cwd=cwd)
    _git_sync("commit", "-q", "-m", "chore(core): base", cwd=cwd)
    _git_sync("update-ref", "refs/remotes/origin/main", _git_sync("rev-parse", "HEAD", cwd=cwd), cwd=cwd)
    return cwd


@pytest.fixture
def base_repo(tmp_path: Path, _base_repo_template: Path) -> Path:
    """tmp_path as a copy of the module's base repo (copying beats re-running git init and the first commit)."""
    shutil.copytree(_base_repo_template, tmp_path, symlinks=True, dirs_exist_ok=True)
    # Refresh the copied index: it keeps the original's inode and ctime, which plumbing reads as modified.
    subprocess.run(["git", "update-index", "-q", "--refresh"], cwd=tmp_path, check=True)
    return tmp_path


async def _commit_file(cwd: Path, name: str, content: str, message: str) -> str:
    (cwd / name).write_text(content)
    await _git("add", name, cwd=cwd)
    await _git("commit", "-m", message, cwd=cwd)
    return (await run("git", "rev-parse", "HEAD", cwd=cwd)).stdout.strip()


async def _commit_ignored_spec(cwd: Path) -> Path:
    """Commit a spec force-added under the gitignored `.claude/specs/`, as SOVA commits every spec."""
    specs = cwd / ".claude" / "specs"
    specs.mkdir(parents=True)
    (cwd / ".gitignore").write_text(".claude/specs/\n", encoding="utf-8")
    (specs / "1-spec.md").write_text("spec\n", encoding="utf-8")
    (specs / "2-gone.md").write_text("gone\n", encoding="utf-8")
    await _git("add", ".gitignore", cwd=cwd)
    await _git("add", "-f", ".claude/specs/1-spec.md", ".claude/specs/2-gone.md", cwd=cwd)
    await _git("commit", "-m", "docs(core): add spec", cwd=cwd)
    return specs


class TestFoldFixIntoBranch:
    @pytest.mark.usefixtures("base_repo")
    async def test_no_diff_and_no_fixup_commit_is_a_noop(self, tmp_path: Path) -> None:
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is False
        log_result = await run("git", "log", "--oneline", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert len(log_result.stdout.strip().splitlines()) == 1

    @pytest.mark.usefixtures("base_repo")
    async def test_folds_uncommitted_fix_into_the_commit_that_touched_the_file(self, tmp_path: Path) -> None:
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        await _commit_file(tmp_path, "b.py", "b\n", "feat(core): add b")

        # Simulate the fix agent editing a.py and leaving it uncommitted.
        (tmp_path / "a.py").write_text("a\nfixed\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        subjects = log_result.stdout.strip().splitlines()
        assert subjects == ["feat(core): add b", "feat(core): add a"]
        content = (tmp_path / "a.py").read_text()
        assert content == "a\nfixed\n"
        status = await run("git", "status", "--porcelain", cwd=tmp_path)
        assert status.stdout.strip() == ""

    @pytest.mark.usefixtures("base_repo")
    async def test_fix_touching_multiple_commits_falls_back_to_head(self, tmp_path: Path) -> None:
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        await _commit_file(tmp_path, "b.py", "b\n", "feat(core): add b")

        (tmp_path / "a.py").write_text("a\nfixed\n")
        (tmp_path / "b.py").write_text("b\nfixed\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        subjects = log_result.stdout.strip().splitlines()
        # Both fixes landed in HEAD ("add b"), not split across commits.
        assert subjects == ["feat(core): add b", "feat(core): add a"]
        diff = await run("git", "diff", "HEAD~1", "HEAD", "--name-only", cwd=tmp_path)
        assert "a.py" in diff.stdout
        assert "b.py" in diff.stdout

    @pytest.mark.usefixtures("base_repo")
    async def test_new_untracked_file_falls_back_to_head(self, tmp_path: Path) -> None:
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")

        (tmp_path / "new_file.py").write_text("new\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert log_result.stdout.strip().splitlines() == ["feat(core): add a"]

    @pytest.mark.usefixtures("base_repo")
    async def test_first_branch_commit_can_still_be_folded(self, tmp_path: Path) -> None:
        """Edge case: the fixup target is the only commit on the branch, so the
        rebase root is the merge-base itself, not a parent within base..HEAD."""
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")

        (tmp_path / "a.py").write_text("a\nfixed\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert log_result.stdout.strip().splitlines() == ["feat(core): add a"]
        assert (tmp_path / "a.py").read_text() == "a\nfixed\n"

    @pytest.mark.usefixtures("base_repo")
    async def test_folds_a_reword_commit_the_agent_made_itself(self, tmp_path: Path) -> None:
        """When the fix agent reworded a commit's message directly via
        `git commit --fixup=reword:<sha>`, SOVA still runs the autosquash."""
        target = await _commit_file(tmp_path, "a.py", "a\n", "Add a (bad subject)")
        await _commit_file(tmp_path, "b.py", "b\n", "feat(core): add b")

        editor = tmp_path.parent / "editor.sh"
        editor.write_text(
            '#!/bin/sh\nFILE="$1"\nHEADER=$(head -n1 "$FILE")\n'
            '{ printf "%s\\n\\n" "$HEADER"; echo "feat(core): add a"; } > "$FILE"\n'
        )
        editor.chmod(0o755)
        reword = await run(
            "git",
            "commit",
            "--fixup",
            f"reword:{target}",
            "--allow-empty",
            cwd=tmp_path,
            env={"GIT_EDITOR": str(editor), "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
        assert reword.success, reword.stderr

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert log_result.stdout.strip().splitlines() == ["feat(core): add b", "feat(core): add a"]

    @pytest.mark.usefixtures("base_repo")
    async def test_never_folds_into_a_commit_already_on_the_base_branch(self, tmp_path: Path) -> None:
        """With no branch commit of its own, there is nothing to fold into.

        HEAD is itself the base commit here, so falling back to HEAD would
        target a commit on origin/main: autosquash cannot reach it (it sits
        outside the merge-base..HEAD range) and would leave the ``fixup!``
        commit on the branch.
        """
        # Modify the base-branch file without any new branch commit: the only
        # commit that touched base.txt is the one already on origin/main.
        (tmp_path / "base.txt").write_text("base\nfixed\n")

        assert await resolve_fixup_target(tmp_path, BASE) is None

    @pytest.mark.usefixtures("base_repo")
    async def test_no_branch_commit_leaves_the_fix_staged_and_folds_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "base.txt").write_text("base\nfixed\n")
        head_before = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        head_after = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()
        assert head_after == head_before, "the base commit must never be rewritten"
        subjects = await run("git", "log", "--format=%s", "-5", cwd=tmp_path)
        assert "fixup!" not in subjects.stdout
        assert (tmp_path / "base.txt").read_text() == "base\nfixed\n"

    @pytest.mark.usefixtures("base_repo")
    async def test_failed_autosquash_unwinds_the_fixup_commit(self, tmp_path: Path) -> None:
        """A fixup that cannot be replayed must leave no marker commit behind.

        `_autosquash` is stubbed to the aborted-rebase outcome (a conflict
        leaves the pre-rebase HEAD, fixup commit included). The fold must
        report failure and restore the pre-fold state (the fix staged, no
        extra commit) rather than letting a "fixup! ..." commit, which no
        conventional-commit hook accepts, reach git push.
        """
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        head_before = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()

        (tmp_path / "a.py").write_text("a\nfixed\n")

        with patch("sova.core.steps._commit_fold._autosquash", new_callable=AsyncMock, return_value=False):
            assert await fold_fix_into_branch(tmp_path, BASE) is False

        assert (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip() == head_before
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert log_result.stdout.strip().splitlines() == ["feat(core): add a"]
        # The fix itself survives, staged, for the hook retry.
        assert (tmp_path / "a.py").read_text() == "a\nfixed\n"
        staged = await run("git", "diff", "--cached", "--name-only", cwd=tmp_path)
        assert staged.stdout.strip() == "a.py"

    @pytest.mark.usefixtures("base_repo")
    async def test_marker_commit_surviving_a_clean_rebase_is_reported_as_not_folded(self, tmp_path: Path) -> None:
        """A fixup! whose target is outside the rebase range is replayed as an
        ordinary commit, so the rebase exits 0 while the marker survives.

        The marker here is empty (created with --allow-empty, carrying no
        real content), so the fold drops it outright rather than leaving an
        unpushable "fixup! ..." subject on the branch.
        """
        base_sha = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        # An agent-authored fixup aimed at a commit already on origin/main.
        await _git("commit", "--allow-empty", "--fixup", base_sha, cwd=tmp_path)

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert "fixup!" not in log_result.stdout
        assert log_result.stdout.strip().splitlines() == ["feat(core): add a"]

    @pytest.mark.usefixtures("base_repo")
    async def test_non_empty_stranded_marker_is_logged_and_left_in_place(self, tmp_path: Path) -> None:
        """A surviving marker that carries real content cannot be safely
        dropped or rewritten here, so it is left in place rather than lost,
        but the fold still reports failure."""
        base_sha = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        # A non-empty fixup aimed at a commit already on origin/main: its
        # target is unreachable, so autosquash can never place it, and its
        # real content means it is never dropped either.
        (tmp_path / "b.py").write_text("b\n")
        await _git("add", "b.py", cwd=tmp_path)
        await _git("commit", "--fixup", base_sha, cwd=tmp_path)

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        subjects = log_result.stdout.strip().splitlines()
        assert any(s.startswith("fixup!") for s in subjects)
        assert (tmp_path / "b.py").read_text() == "b\n"

    @pytest.mark.usefixtures("base_repo")
    async def test_non_ascii_path_folds_into_the_commit_that_touched_it(self, tmp_path: Path) -> None:
        """A non-ASCII filename must not be matched as a quoted, C-escaped
        literal string against branch history, which would silently fall
        back to HEAD instead of the commit that actually owns the file."""
        await _commit_file(tmp_path, "héllo.txt", "hello\n", "feat(core): add hello")
        await _commit_file(tmp_path, "b.py", "b\n", "feat(core): add b")

        (tmp_path / "héllo.txt").write_text("hello\nfixed\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        subjects = log_result.stdout.strip().splitlines()
        assert subjects == ["feat(core): add b", "feat(core): add hello"]
        # The fix must land in the earlier commit (HEAD~1, "add hello"), not
        # be stapled into HEAD ("add b") because the quoted path failed to
        # match any branch commit and fell back there.
        diff = await run("git", "diff", "HEAD~1", "HEAD", "--name-only", cwd=tmp_path)
        assert diff.stdout.strip() == "b.py"
        show = await run("git", "show", "HEAD~1:héllo.txt", cwd=tmp_path)
        assert show.stdout == "hello\nfixed\n"

    @pytest.mark.usefixtures("base_repo")
    async def test_suspicious_staged_file_blocks_the_fold(self, tmp_path: Path) -> None:
        """`git add -A` sweeps in whatever else the agent left behind, so the
        shared suspicious-path guard must stop a credential file being folded
        into a branch commit and pushed with it."""
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")

        (tmp_path / "a.py").write_text("a\nfixed\n")
        (tmp_path / ".env").write_text("TOKEN=secret\n")

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        assert log_result.stdout.strip().splitlines() == ["feat(core): add a"]
        tracked = await run("git", "ls-tree", "-r", "--name-only", "HEAD", cwd=tmp_path)
        assert ".env" not in tracked.stdout
        # The index must be restored to its pre-fold state, not left staged:
        # `git add -A` swept in a.py alongside .env, and the abort must not
        # leave the legitimate fix staged while hiding the real blocker.
        staged = await run("git", "diff", "--cached", "--name-only", cwd=tmp_path)
        assert staged.stdout.strip() == ""

    @pytest.mark.usefixtures("base_repo")
    async def test_our_fixup_folds_even_when_an_unrelated_empty_marker_survives_autosquash(
        self, tmp_path: Path
    ) -> None:
        """Our own fixup commit must not be unwound just because a stray,
        unrelated agent-authored marker also needed cleanup.

        The autosquash itself succeeds (our fixup for "add a" is squashed
        correctly); a separate empty marker aimed at the base commit (outside
        the rebase range) is replayed verbatim and then dropped by the
        stranded-marker cleanup. The completed fold must still be reported
        as folded, not reset back to a staged diff.
        """
        base_sha = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        # An unrelated, agent-authored empty marker aimed at a commit already
        # on origin/main: autosquash can never place it, so it survives.
        await _git("commit", "--allow-empty", "--fixup", base_sha, cwd=tmp_path)

        (tmp_path / "a.py").write_text("a\nfixed\n")

        folded = await fold_fix_into_branch(tmp_path, BASE)

        assert folded is True
        log_result = await run("git", "log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path)
        subjects = log_result.stdout.strip().splitlines()
        assert subjects == ["feat(core): add a"]
        assert (tmp_path / "a.py").read_text() == "a\nfixed\n"
        status = await run("git", "status", "--porcelain", cwd=tmp_path)
        assert status.stdout.strip() == ""

    @pytest.mark.usefixtures("base_repo")
    async def test_tracked_file_in_an_ignored_folder_folds_into_its_commit(self, tmp_path: Path) -> None:
        """Issue #1721: `git add` refuses a tracked path under an ignored folder unless forced, which logged
        `add_failed` and folded nothing. An untracked file beside it must still never be staged."""
        specs = await _commit_ignored_spec(tmp_path)
        await _commit_file(tmp_path, "a.py", "a\n", "feat(core): add a")
        (specs / "1-spec.md").write_text("spec\nfixed\n", encoding="utf-8")
        (specs / "2-gone.md").unlink()
        (tmp_path / "a.py").write_text("a\nfixed\n", encoding="utf-8")
        (specs / "3-untracked.md").write_text("never staged\n", encoding="utf-8")

        assert await fold_fix_into_branch(tmp_path, BASE) is True

        assert _git_sync("log", "--format=%s", f"origin/{BASE}..HEAD", cwd=tmp_path).splitlines() == [
            "feat(core): add a",
            "docs(core): add spec",
        ]
        assert _git_sync("show", "HEAD:.claude/specs/1-spec.md", cwd=tmp_path) == "spec\nfixed"
        assert _git_sync("show", "HEAD:a.py", cwd=tmp_path) == "a\nfixed"
        assert _git_sync("ls-tree", "-r", "--name-only", "HEAD", "--", ".claude/specs", cwd=tmp_path) == (
            ".claude/specs/1-spec.md"
        )

    @pytest.mark.usefixtures("base_repo")
    async def test_aborted_fold_restages_a_tracked_file_in_an_ignored_folder(self, tmp_path: Path) -> None:
        specs = await _commit_ignored_spec(tmp_path)
        (specs / "1-spec.md").write_text("spec\nstaged\n", encoding="utf-8")
        await _git("add", "-f", ".claude/specs/1-spec.md", cwd=tmp_path)
        (tmp_path / ".env").write_text("TOKEN=secret\n", encoding="utf-8")

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        assert _git_sync("diff", "--cached", "--name-only", cwd=tmp_path) == ".claude/specs/1-spec.md"

    @pytest.mark.usefixtures("base_repo")
    async def test_an_ignored_file_in_a_new_folder_is_never_folded(self, tmp_path: Path) -> None:
        """The forced add is safe only while each untracked file is listed on its own: a new folder listed as one
        `newpkg/` entry would be staged whole, its ignored files included."""
        (tmp_path / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
        await _git("add", ".gitignore", cwd=tmp_path)
        await _git("commit", "-m", "feat(core): ignore bytecode", cwd=tmp_path)
        (tmp_path / "newpkg").mkdir()
        (tmp_path / "newpkg" / "a.py").write_text("a\n", encoding="utf-8")
        (tmp_path / "newpkg" / "a.pyc").write_text("ignored\n", encoding="utf-8")

        assert await fold_fix_into_branch(tmp_path, BASE) is True

        assert _git_sync("ls-tree", "-r", "--name-only", "HEAD", "--", "newpkg", cwd=tmp_path) == "newpkg/a.py"
        assert _git_sync("ls-files", "newpkg", cwd=tmp_path) == "newpkg/a.py"

    @pytest.mark.usefixtures("base_repo")
    async def test_a_glob_named_file_resolves_to_its_own_commit(self, tmp_path: Path) -> None:
        """The history lookup reads a path literally: `ignored/*.md` is not a glob that selects another commit."""
        (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
        await _git("add", ".gitignore", cwd=tmp_path)
        await _git("commit", "-m", "feat(core): ignore", cwd=tmp_path)
        (tmp_path / "ignored").mkdir()
        (tmp_path / "ignored" / "*.md").write_text("a\n", encoding="utf-8")
        await _git("--literal-pathspecs", "add", "-f", "ignored/*.md", cwd=tmp_path)
        await _git("commit", "-m", "docs(core): add glob", cwd=tmp_path)
        glob_sha = _git_sync("rev-parse", "HEAD", cwd=tmp_path)
        (tmp_path / "ignored" / "other.md").write_text("b\n", encoding="utf-8")
        await _git("add", "-f", "ignored/other.md", cwd=tmp_path)
        await _git("commit", "-m", "docs(core): add other", cwd=tmp_path)
        await _commit_file(tmp_path, "tip.py", "t\n", "feat(core): add tip")

        assert await resolve_fixup_target(tmp_path, BASE, ["ignored/*.md"]) == glob_sha

    @pytest.mark.usefixtures("base_repo")
    async def test_aborted_fold_restores_the_exact_staged_content(self, tmp_path: Path) -> None:
        """A partially staged file comes back with only its staged content, not the unstaged hunk merged in."""
        await _commit_file(tmp_path, "a.py", "one\n", "feat(core): add a")
        (tmp_path / "a.py").write_text("one\ntwo\n", encoding="utf-8")
        await _git("add", "a.py", cwd=tmp_path)
        (tmp_path / "a.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
        (tmp_path / ".env").write_text("TOKEN=secret\n", encoding="utf-8")

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        assert _git_sync("show", ":a.py", cwd=tmp_path) == "one\ntwo"
        assert (tmp_path / "a.py").read_text(encoding="utf-8") == "one\ntwo\nthree\n"

    @pytest.mark.usefixtures("base_repo")
    async def test_aborted_fold_keeps_a_staged_rename_staged(self, tmp_path: Path) -> None:
        """`git diff --cached --name-only` lists a rename by its new path only; restoring just that path would
        bring the old one back into the index and leave the rename as an unstaged deletion."""
        await _commit_file(tmp_path, "old.py", "x\n", "feat(core): add old")
        await _git("mv", "old.py", "new.py", cwd=tmp_path)
        (tmp_path / ".env").write_text("TOKEN=secret\n", encoding="utf-8")

        assert await fold_fix_into_branch(tmp_path, BASE) is False

        assert _git_sync("diff", "--cached", "--name-status", "--no-renames", cwd=tmp_path).splitlines() == [
            "A\tnew.py",
            "D\told.py",
        ]
        assert _git_sync("ls-files", "old.py", cwd=tmp_path) == ""

    async def test_unavailable_repo_fails_open(self, tmp_path: Path) -> None:
        """A nonexistent cwd must not raise; the caller treats it as nothing folded."""
        missing = tmp_path / "does-not-exist"
        assert await fold_fix_into_branch(missing, BASE) is False


class TestForceAddPaths:
    """The shared staging call: bounded to what each path names, and never half-applied."""

    @pytest.mark.usefixtures("base_repo")
    async def test_a_symlink_retargeted_to_a_directory_is_staged_as_the_link(self, tmp_path: Path) -> None:
        (tmp_path / "target").mkdir()
        (tmp_path / "link").symlink_to("base.txt")
        await _git("add", "link", cwd=tmp_path)
        await _git("commit", "-m", "feat(core): add link", cwd=tmp_path)
        (tmp_path / "link").unlink()
        (tmp_path / "link").symlink_to("target")

        result = await force_add_paths(tmp_path, ["link"])

        assert result.success
        assert _git_sync("diff", "--cached", "--name-only", cwd=tmp_path) == "link"
        assert _git_sync("ls-files", "--stage", "link", cwd=tmp_path).startswith("120000")

    @pytest.mark.usefixtures("base_repo")
    async def test_a_failed_index_lookup_fails_the_call_instead_of_skipping_the_path(self, tmp_path: Path) -> None:
        await _commit_file(tmp_path, "pkg", "a file\n", "feat(core): add pkg")
        (tmp_path / "pkg").unlink()
        (tmp_path / "pkg").mkdir()

        with patch.object(_commit_fold, "_index_entry_modes", AsyncMock(return_value=None)) as lookup:
            result = await force_add_paths(tmp_path, ["pkg"])

        lookup.assert_awaited_once()
        assert not result.success
        assert "index lookup failed" in result.stderr
        assert _git_sync("diff", "--cached", "--name-only", cwd=tmp_path) == ""

    @pytest.mark.usefixtures("base_repo")
    async def test_a_name_with_replaced_bytes_is_refused_before_anything_is_staged(self, tmp_path: Path) -> None:
        (tmp_path / "ok.py").write_text("ok\n", encoding="utf-8")

        result = await force_add_paths(tmp_path, ["ok.py", "bad\ufffd.py"])

        assert not result.success
        assert "not valid UTF-8" in result.stderr
        assert _git_sync("diff", "--cached", "--name-only", cwd=tmp_path) == ""

    @pytest.mark.usefixtures("base_repo")
    async def test_a_failed_add_puts_back_the_deletion_it_had_staged(self, tmp_path: Path) -> None:
        """A tracked file turned into a directory is unstaged first; a failing add must not leave that alone."""
        await _commit_file(tmp_path, "slot", "a file\n", "feat(core): add slot")
        (tmp_path / "slot").unlink()
        (tmp_path / "slot").mkdir()
        (tmp_path / "slot" / "ok.py").write_text("ok\n", encoding="utf-8")
        (tmp_path / "other.py").write_text("other\n", encoding="utf-8")
        real_run = _commit_fold.run

        async def failing_add(*args: str, **kwargs: object) -> object:
            if "add" in args:
                return await real_run("git", "--bogus-flag", **kwargs)
            return await real_run(*args, **kwargs)

        with patch.object(_commit_fold, "run", failing_add):
            result = await force_add_paths(tmp_path, ["slot", "other.py"])

        assert not result.success
        assert _git_sync("diff", "--cached", "--name-only", cwd=tmp_path) == ""
        assert _git_sync("ls-files", "slot", cwd=tmp_path) == "slot"


class TestStagedDeletionOfAnIgnoredName:
    @pytest.mark.usefixtures("base_repo")
    async def test_a_kept_ignored_file_is_not_staged_back_over_a_staged_deletion(self, tmp_path: Path) -> None:
        specs = await _commit_ignored_spec(tmp_path)
        await _git("rm", "--cached", "-q", ".claude/specs/2-gone.md", cwd=tmp_path)
        (specs / "1-spec.md").write_text("spec\nfixed\n", encoding="utf-8")
        assert (specs / "2-gone.md").exists()

        status = await _commit_fold._status_or_none(tmp_path)

        assert status is not None
        assert sorted(status.changed) == [".claude/specs/1-spec.md", ".claude/specs/2-gone.md"]
        assert status.adds == [".claude/specs/1-spec.md"]
        assert status.removed == [".claude/specs/2-gone.md"]
        assert (await force_add_paths(tmp_path, status.adds)).success
        assert _git_sync("diff", "--cached", "--name-status", cwd=tmp_path).splitlines() == [
            "M\t.claude/specs/1-spec.md",
            "D\t.claude/specs/2-gone.md",
        ]
