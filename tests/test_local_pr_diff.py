"""Issue #1856: a PR whose diff GitHub refuses as too large is reviewed from local git at the same head commit."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.review.comments import ReviewFinding, ReviewResult
from sova.git.diff import LocalDiffFailure, LocalDiffUnreadable, LocalPRDiff, parse_diff_lines, read_local_pr_diff
from sova.roles.reviewer import ReviewerRole
from sova.utils.shell import ShellResult, run
from tests.process_fakes import copy_git_template, disable_background_maintenance, git

_BODY = "\n".join(f"line {i}" for i in range(1, 61)) + "\n"
_CHANGED = ["blob.bin", "café.py", "gone.txt", "mod.py", "moved.txt", "new.py", "sp ace.py"]
_STALE_REF = "refs/remotes/origin/deleted"

_LINES_REFUSAL = (
    "could not find pull request diff: HTTP 406: Sorry, the diff exceeded the maximum number of lines (20000) "
    "(https://api.github.com/repos/o/r/pulls/7)\nPullRequest.diff too_large\n"
)
_FILES_REFUSAL = (
    "could not find pull request diff: HTTP 406: Sorry, the diff exceeded the maximum number of files (300). Consider "
    "using 'List pull requests files' API or locally cloning the repository instead. "
    "(https://api.github.com/repos/o/r/pulls/7)\nPullRequest.diff too_large\n"
)


def _edited(*lines: int) -> str:
    return "".join(f"{'edited' if i in lines else 'line'} {i}\n" for i in range(1, 61))


def _commit(root: Path, message: str, env: Mapping[str, str], files: Mapping[str, str | bytes] | None = None) -> None:
    for name, content in (files or {}).items():
        (root / name).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    git(root, "add", "-A", env=env)
    git(root, "commit", "-q", "-m", message, env=env)


def _build(root: Path, env: Mapping[str, str]) -> None:
    """A bare ``origin.git``, the ``author`` clone that pushed to it, and a ``project`` clone made before the PR.

    PR 7 targets ``release``, which is not the default branch and has moved on since; the PR has moved on too, one
    commit past ``author``'s ``reviewed`` branch. PR 8 has a history of its own; PR 9 adds nothing to ``release``.
    """
    author, project = root / "author", root / "project"
    git(root, "init", "-q", "--bare", "-b", "main", "origin.git", env=env)
    git(root, "clone", "-q", str(root / "origin.git"), "author", env=env)
    git(author, "checkout", "-q", "-B", "main", env=env)
    names = ("mod.py", "old.py", "café.py", "sp ace.py", "plain.txt", "gone.txt")
    base = {name: f"{name}\n{_BODY}" if name.endswith(".txt") else _BODY for name in names}
    _commit(author, "base", env, {**base, "blob.bin": b"\0one"})
    git(author, "push", "-q", "origin", "main", "main:release", "main:deleted", env=env)
    git(root, "clone", "-q", str(root / "origin.git"), "project", env=env)
    disable_background_maintenance(project, env)

    git(author, "checkout", "-q", "-b", "reviewed", env=env)
    git(author, "mv", "old.py", "new.py", env=env)
    git(author, "mv", "plain.txt", "moved.txt", env=env)
    git(author, "rm", "-q", "gone.txt", env=env)
    edits = {name: _edited(5) for name in ("new.py", "café.py", "sp ace.py")} | {"mod.py": _edited(5, 20)}
    _commit(author, "pr", env, {**edits, "blob.bin": b"\0two"})
    git(author, "checkout", "-q", "-b", "tip", env=env)
    _commit(author, "pushed after the review began", env, {"later.py": "later\n"})
    git(author, "checkout", "-q", "-b", "release", "main", env=env)
    _commit(author, "base only", env, {"base_only.py": "x\n", "mod.py": _edited(40)})
    git(author, "checkout", "-q", "--orphan", "unrelated", env=env)
    _commit(author, "unrelated", env, {"mod.py": "other\n"})
    refs = ("tip:refs/pull/7/head", "unrelated:refs/pull/8/head", "main:refs/pull/9/head")
    git(author, "push", "-q", "origin", "release", ":deleted", *refs, env=env)


@dataclass(frozen=True)
class Repos:
    author: Path
    project: Path

    def sha(self, rev: str) -> str:
        return git(self.author, "rev-parse", rev)

    def base_ref(self) -> str:
        """Where the project's own copy of the PR's base stands: it moves only when the project fetches."""
        return git(self.project, "rev-parse", "refs/remotes/origin/release")


@pytest.fixture
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repos:
    monkeypatch.setattr("sova.git.diff._PR_FETCH_RETRY_DELAY_SECONDS", 0)
    root = copy_git_template(_build, tmp_path)
    return Repos(root / "author", root / "project")


class TestReadLocalPRDiff:
    async def test_reads_the_prs_own_changes_at_the_expected_head_whatever_the_git_settings(self, repos: Repos) -> None:
        expected = git(repos.author, "-c", "core.quotePath=false", "diff", "-M", "main", "reviewed") + "\n"
        for key, value in {
            "diff.noprefix": "true",
            "diff.context": "10",
            "diff.interHunkContext": "60",
            "diff.renames": "false",
            "diff.external": "false",
            "color.ui": "always",
            "diff.renameLimit": "1",
            "diff.upper.textconv": "tr a-z A-Z <",
        }.items():
            git(repos.project, "config", key, value)
        (repos.project / ".git" / "info" / "attributes").write_text("*.py diff=upper\n", encoding="utf-8")

        local = await read_local_pr_diff(repos.project, 7, "release", repos.sha("reviewed"))

        assert isinstance(local, LocalPRDiff)
        assert sorted(local.files) == _CHANGED
        assert local.patch == expected
        commentable = {name: set(range(2, 9)) for name in ("mod.py", "new.py", "café.py", "sp ace.py")}
        commentable["mod.py"] |= set(range(17, 24))
        assert parse_diff_lines(local.patch) == commentable

    async def test_changes_nothing_but_the_base_branchs_tracking_ref(self, repos: Repos) -> None:
        project = repos.project
        git(project, "config", "--add", "remote.origin.fetch", "+refs/pull/*/head:refs/remotes/origin/pr/*")
        (project / "mod.py").write_text("staged\n", encoding="utf-8")
        git(project, "add", "mod.py")
        (project / "café.py").write_text("unstaged\n", encoding="utf-8")
        (project / ".git" / "FETCH_HEAD").write_text("another agent's fetch\n", encoding="utf-8")

        def state() -> dict[str, object]:
            refs = dict(line.split()[::-1] for line in git(project, "show-ref", "--head").splitlines())
            refs.pop("refs/remotes/origin/release")
            return {
                "refs": refs,
                "status": git(project, "status", "--porcelain"),
                "staged": git(project, "ls-files", "--stage"),
                "fetch_head": (project / ".git" / "FETCH_HEAD").read_text(encoding="utf-8"),
            }

        before = state()
        local = await read_local_pr_diff(project, 7, "release", repos.sha("reviewed"))

        assert isinstance(local, LocalPRDiff)
        assert state() == before
        assert repos.base_ref() == repos.sha("release")

    @pytest.mark.parametrize(
        ("pr", "base", "head", "failure"),
        [
            (7, "release", "", LocalDiffFailure.HEAD_UNKNOWN),
            (7, "", "reviewed", LocalDiffFailure.BASE_UNKNOWN),
            # The project still holds the ref it once fetched for this branch.
            (7, "deleted", "reviewed", LocalDiffFailure.FETCH_FAILED),
            (6, "release", "reviewed", LocalDiffFailure.FETCH_FAILED),
            (7, "release", "f" * 40, LocalDiffFailure.HEAD_ABSENT),
            (8, "release", "unrelated", LocalDiffFailure.NO_MERGE_BASE),
            (9, "release", "main", LocalDiffFailure.EMPTY_DIFF),
        ],
    )
    async def test_an_unreadable_diff_names_its_reason(
        self, repos: Repos, pr: int, base: str, head: str, failure: LocalDiffFailure
    ) -> None:
        assert git(repos.project, "show-ref", _STALE_REF)
        sha = repos.sha(head) if head and head != "f" * 40 else head

        local = await read_local_pr_diff(repos.project, pr, base, sha)

        assert isinstance(local, LocalDiffUnreadable)
        assert local.failure is failure
        assert local.reason

    @pytest.mark.parametrize("released", [True, False], ids=["released", "still held"])
    async def test_a_base_ref_another_fetch_has_locked_fails_the_read_unless_released(
        self, repos: Repos, released: bool
    ) -> None:
        lock = repos.project / ".git" / "refs" / "remotes" / "origin" / "release.lock"
        lock.touch()
        pause = AsyncMock(side_effect=lambda _delay: lock.unlink() if released else None)

        with patch("sova.git.diff.asyncio.sleep", pause):
            local = await read_local_pr_diff(repos.project, 7, "release", repos.sha("reviewed"))

        pause.assert_awaited_once()
        if released:
            assert isinstance(local, LocalPRDiff)
            assert repos.base_ref() == repos.sha("release")
            return
        assert isinstance(local, LocalDiffUnreadable)
        assert local.failure is LocalDiffFailure.FETCH_FAILED
        assert "release" in local.reason

    async def test_a_failing_git_diff_is_not_an_empty_one(self, repos: Repos) -> None:
        async def cut_short(*args: str, **kwargs: object) -> ShellResult:
            if "diff" in args and "--name-only" not in args:
                return ShellResult(128, "diff --git a/mod.py b/mod.py\n", "fatal: unable to read")
            return await run(*args, **kwargs)

        with patch("sova.utils.shell.run", cut_short):
            local = await read_local_pr_diff(repos.project, 7, "release", repos.sha("reviewed"))

        assert isinstance(local, LocalDiffUnreadable)
        assert local.failure is LocalDiffFailure.DIFF_FAILED


def _refused(stderr: str) -> ShellResult:
    return ShellResult(returncode=1, stdout="", stderr=stderr)


@dataclass
class ReviewRun:
    """One reviewer run over PR 7 against a fake ``gh``; the model's part is a fixed finding on line 5 of café.py."""

    success: bool
    error: str | None
    reviewed: AsyncMock
    posted: AsyncMock
    warnings: dict[str, dict]


async def _review(repos: Repos, *, head: str, diff: ShellResult, files: ShellResult) -> ReviewRun:
    async def gh(*args: str, **_: object) -> ShellResult:
        if args[:3] == ("gh", "pr", "diff"):
            return files if "--name-only" in args else diff
        assert args[:3] == ("gh", "pr", "view"), args
        view = {
            "headRefName": "feat/x",
            "headRefOid": head,
            "baseRefName": "release",
            "title": "t",
            "body": "",
            "state": "OPEN",
        }
        return ShellResult(returncode=0, stdout=json.dumps(view), stderr="")

    adapter = AsyncMock()
    ctx = ExecutionContext(
        project_dir=repos.project, config=ProjectConfig(), adapter=adapter, issue_number="", pr_number=7
    )
    finding = ReviewFinding(file="café.py", line=5, severity=6, category="bug", description="wrong", suggestion="fix")
    run_review = AsyncMock(return_value=ReviewResult(findings=[finding], summary="s"))
    with (
        patch("sova.git.pr.run", gh),
        patch("sova.git.pr.asyncio.sleep", AsyncMock()),
        patch.object(ReviewerRole, "_read_review_history", AsyncMock(return_value=None)),
        patch.object(ReviewerRole, "_run_review", run_review),
        patch.object(ReviewerRole, "_write_verdict_label", AsyncMock()),
        patch.object(ReviewerRole, "_write_handoff", AsyncMock()),
        patch("sova.roles.reviewer.log") as log,
    ):
        result = await ReviewerRole().execute(ctx)
    warnings = {call.args[0]: call.kwargs for call in log.warning.call_args_list}
    return ReviewRun(result.success, result.error, run_review, adapter.post_pr_review, warnings)


class TestReviewerFallback:
    @pytest.mark.parametrize(
        ("diff", "files"),
        [
            (_refused(_LINES_REFUSAL), _refused(_LINES_REFUSAL)),
            (_refused(_FILES_REFUSAL), _refused(_FILES_REFUSAL)),
            # The PR grew past the limit between the two reads: the served diff is not paired with a local file list.
            (ShellResult(0, "diff --git a/served.py b/served.py\n", ""), _refused(_LINES_REFUSAL)),
        ],
        ids=["lines", "files", "only the file list"],
    )
    async def test_a_refused_diff_is_reviewed_from_local_git(
        self, repos: Repos, diff: ShellResult, files: ShellResult
    ) -> None:
        head = repos.sha("reviewed")

        run = await _review(repos, head=head, diff=diff, files=files)

        assert run.success, run.error
        _, _, reviewed_diff, reviewed_files = run.reviewed.await_args.args
        assert "+edited 5\n" in reviewed_diff
        assert "served.py" not in reviewed_diff
        assert sorted(reviewed_files) == _CHANGED
        (comment,) = run.posted.await_args.kwargs["comments"]
        assert (comment["path"], comment["line"]) == ("café.py", 5)
        logged = run.warnings["reviewer.diff_read_from_local_git"]
        assert (logged["pr"], logged["head_sha"]) == (7, head)
        assert "exceeded the maximum number of" in logged["refusal"]

    @pytest.mark.parametrize(
        "stderr",
        [
            "could not find pull request diff: HTTP 404: Not Found (https://api.github.com/repos/o/r/pulls/7)",
            "HTTP 401: Bad credentials (https://api.github.com/graphql)",
            "HTTP 403: API rate limit exceeded for user ID 1. (https://api.github.com/repos/o/r/pulls/7)",
            'Get "https://api.github.com/repos/o/r/pulls/7": net/http: TLS handshake timeout',
        ],
        ids=["not found", "authentication", "rate limit", "network"],
    )
    async def test_any_other_failure_ends_the_run_without_reading_local_git(self, repos: Repos, stderr: str) -> None:
        before = repos.base_ref()

        run = await _review(repos, head=repos.sha("reviewed"), diff=_refused(stderr), files=_refused(stderr))

        assert (run.success, run.error) == (False, f"Failed to get diff for PR #7: {stderr}")
        assert repos.base_ref() == before
        run.reviewed.assert_not_awaited()

    @pytest.mark.parametrize(
        ("head", "failure"), [("", LocalDiffFailure.HEAD_UNKNOWN), ("f" * 40, LocalDiffFailure.HEAD_ABSENT)]
    )
    async def test_a_head_local_git_lacks_fails_the_run(
        self, repos: Repos, head: str, failure: LocalDiffFailure
    ) -> None:
        run = await _review(repos, head=head, diff=_refused(_LINES_REFUSAL), files=_refused(_LINES_REFUSAL))

        assert not run.success
        assert "GitHub refused the diff of PR #7 as too large and the local copy could not be read: " in run.error
        assert run.warnings["reviewer.local_diff_failed"]["failure"] is failure
        run.reviewed.assert_not_awaited()
        run.posted.assert_not_awaited()
