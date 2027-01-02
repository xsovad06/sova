"""``rebase_with_conflict_resolution()`` against a real repository: uncommitted work survives success and failure."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from sova.commands.manifest import MANIFEST_FILENAME
from sova.commands.self_render import RENDERED_SUBDIR, render_self
from sova.commands.skill_render import render_self_skills
from sova.git import rebase as rebase_module
from sova.git.rebase import RebaseFailure, RebaseResult, rebase_with_conflict_resolution
from sova.llm.models import LLMResult
from sova.utils.shell import ShellResult, run
from tests.conftest import InvariantRepo


@pytest.fixture
def invariant_repo(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> InvariantRepo:
    """The shared repository, its git identity and config exported: the rebase runs git with this process's own."""
    for key, value in invariant_repo.env.items():
        if key.startswith("GIT_"):
            monkeypatch.setenv(key, value)
    return invariant_repo


@pytest.fixture
def repo(invariant_repo: InvariantRepo) -> InvariantRepo:
    """A branch with one commit and with staged, unstaged and untracked work on top."""
    invariant_repo.write("shared.py", "".join(f"line {i}\n" for i in range(20)))
    invariant_repo.write("feature.py", "v0\n")
    invariant_repo.land_on_main("feat(docs): add files")
    invariant_repo.start_branch()
    invariant_repo.write("feature.py", "v1\n")
    invariant_repo.commit("feat(docs): feature")
    invariant_repo.write("feature.py", "v2\n")
    invariant_repo.git("add", "feature.py")
    invariant_repo.write("shared.py", (invariant_repo.dir / "shared.py").read_text(encoding="utf-8") + "mine\n")
    invariant_repo.write("notes/new.py", "new\n")
    return invariant_repo


def _state(repo: InvariantRepo) -> tuple[str, ...]:
    """The branch, its tip, the status, the staged and unstaged differences and the untracked content."""
    untracked = repo.dir / "notes/new.py"
    return (
        repo.git("branch", "--show-current"),
        repo.git("rev-parse", "HEAD"),
        repo.git("status", "--porcelain", "--untracked-files=all"),
        repo.git("diff", "--cached"),
        repo.git("diff"),
        untracked.read_text(encoding="utf-8") if untracked.exists() else "missing",
    )


def _work(repo: InvariantRepo) -> tuple[list[str], str]:
    """The status of every changed file and what is staged, which a rebase leaves as they are."""
    status = repo.git("status", "--porcelain", "-z", "--untracked-files=all")
    # git() strips the space that starts the first entry when nothing of it is staged.
    entries = [entry if entry[2] == " " else f" {entry}" for entry in status.split("\0") if entry]
    return entries, repo.git("diff", "--cached", "--no-renames")


def _assert_nothing_left_behind(repo: InvariantRepo) -> None:
    assert repo.git("stash", "list") == ""
    assert repo.git("for-each-ref", "refs/sova") == ""
    assert not (repo.dir / ".git/rebase-merge").exists()


async def _rebase(repo: InvariantRepo, **kwargs: object) -> RebaseResult:
    result, _cost = await rebase_with_conflict_resolution("main", cwd=repo.dir, **kwargs)  # type: ignore[arg-type]
    return result


async def test_uncommitted_and_untracked_work_is_the_same_on_the_new_base(repo: InvariantRepo) -> None:
    repo.write("feature.py", "v3\n")  # v2 is staged
    repo.git("rm", "-q", "--cached", "README.md")
    before = _work(repo)
    repo.move_base({"shared.py": "top\n" + "".join(f"line {i}\n" for i in range(20)), "base.py": "base\n"})

    result = await _rebase(repo)

    assert result.success, result.error
    assert _work(repo) == before
    assert before[0] == ["D  README.md", "MM feature.py", " M shared.py", "?? README.md", "?? notes/new.py"]
    assert repo.git("merge-base", "HEAD", "origin/main") == repo.git("rev-parse", "origin/main")
    assert (repo.dir / "base.py").exists()
    assert (repo.dir / "shared.py").read_text(encoding="utf-8").splitlines()[::21] == ["top", "mine"]
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v3\n"
    assert (repo.dir / "README.md").exists()
    assert (repo.dir / "notes/new.py").read_text(encoding="utf-8") == "new\n"
    _assert_nothing_left_behind(repo)


async def test_staged_work_that_no_longer_applies_comes_back_unstaged(repo: InvariantRepo) -> None:
    """The base added the same new file, which only the index cannot take."""
    repo.write("added.py", "same\n")
    repo.git("add", "added.py")
    repo.move_base({"added.py": "same\n"})

    with capture_logs() as logs:
        result = await _rebase(repo)

    assert result.success, result.error
    assert _work(repo) == ([" M feature.py", " M shared.py", "?? notes/new.py"], "")
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    assert "git.rebase.index_not_reapplied" in {entry["event"] for entry in logs if entry["log_level"] == "warning"}
    _assert_nothing_left_behind(repo)


@pytest.mark.parametrize(
    ("base", "cause", "files"),
    [
        ({"feature.py": "theirs\n"}, RebaseFailure.RESOLVER, ("feature.py",)),
        ({"shared.py": "theirs\n"}, RebaseFailure.UNCOMMITTED, ("shared.py",)),
        ({"notes/new.py": "theirs\n"}, RebaseFailure.UNCOMMITTED, ("notes/new.py",)),
        ({"notes": "a file\n"}, RebaseFailure.UNCOMMITTED, ("notes/new.py",)),
        ({"plan/a.py": "theirs\n"}, RebaseFailure.UNCOMMITTED, ("plan",)),
    ],
    ids=["commit", "uncommitted", "untracked", "untracked-under-a-file", "untracked-file-over-a-folder"],
)
async def test_a_failed_rebase_restores_everything_and_names_the_files(
    repo: InvariantRepo, base: dict[str, str], cause: RebaseFailure, files: tuple[str, ...]
) -> None:
    repo.move_base(base)
    if files == ("plan",):
        repo.write("plan", "my plan\n")
    before = _state(repo)

    with patch.object(rebase_module, "_resolve_conflicts_with_llm", AsyncMock(side_effect=RuntimeError("no model"))):
        result = await _rebase(repo)

    assert (result.success, result.cause, result.unresolved_files) == (False, cause, files)
    assert _state(repo) == before
    if files == ("plan",):
        assert (repo.dir / "plan").read_text(encoding="utf-8") == "my plan\n"
    _assert_nothing_left_behind(repo)


async def test_an_untracked_file_the_base_adds_with_the_same_content_is_no_conflict(repo: InvariantRepo) -> None:
    repo.write("notes/other.py", "other\n")
    repo.move_base({"notes/new.py": "new\n"})

    result = await _rebase(repo)

    assert result.success, result.error
    assert repo.git("status", "--porcelain", "--untracked-files=all").splitlines() == [
        "M  feature.py",
        " M shared.py",
        "?? notes/other.py",
    ]
    _assert_nothing_left_behind(repo)


async def test_a_file_marked_with_intent_to_add_does_not_stop_the_rebase(repo: InvariantRepo) -> None:
    repo.git("add", "-N", "notes/new.py")
    repo.move_base({"base.py": "base\n"})

    result = await _rebase(repo)

    assert result.success, result.error
    assert (repo.dir / "notes/new.py").read_text(encoding="utf-8") == "new\n"
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    assert (repo.dir / "shared.py").read_text(encoding="utf-8").endswith("mine\n")
    assert _work(repo)[0] == ["M  feature.py", " M shared.py", "?? notes/new.py"]
    _assert_nothing_left_behind(repo)


def _command(name: str, *edited: int) -> str:
    """A command recipe of eight paragraphs, far enough apart that edits to two of them merge."""
    body = "".join(f"Paragraph {number}{' as edited' if number in edited else ''}.\n\n" for number in range(8))
    return f"---\nname: {name}\ndescription: The {name} command\n---\n\n{body}"


@pytest.mark.parametrize("on_branch", ["alpha", "beta"], ids=["the-same-command", "its-neighbour"])
async def test_two_branches_that_edit_commands_leave_nothing_to_merge_in_the_manifests(
    invariant_repo: InvariantRepo, on_branch: str
) -> None:
    """A hash of the copy would differ on each side and fit neither merged text, so the manifests hold none (#1883)."""
    repo = invariant_repo

    def render() -> dict[str, str]:
        """What `make commands-render skills-render` writes, by path."""
        render_self(root=repo.dir)
        render_self_skills(root=repo.dir)
        files = [path for folder in (RENDERED_SUBDIR, ".agents/skills") for path in (repo.dir / folder).rglob("*")]
        return {str(path.relative_to(repo.dir)): path.read_text(encoding="utf-8") for path in files if path.is_file()}

    (repo.dir / "skills").mkdir()
    for name in ("alpha", "beta"):
        repo.write(f"commands/{name}.md", _command(name))
    assert {f"{RENDERED_SUBDIR}/{MANIFEST_FILENAME}", f".agents/skills/{MANIFEST_FILENAME}"} <= render().keys()
    repo.land_on_main("feat(docs): add commands")
    repo.write("commands/alpha.md", _command("alpha", 1))
    base = {"commands/alpha.md": _command("alpha", 1), **render()}
    repo.git("checkout", "-q", "--", ".")
    repo.start_branch()
    repo.write(f"commands/{on_branch}.md", _command(on_branch, 6))
    render()
    repo.commit("feat(docs): edit a command")
    repo.move_base(base)

    with patch.object(rebase_module, "_resolve_conflicts_with_llm", AsyncMock()) as resolver:
        result = await _rebase(repo)

    assert (result.success, result.conflicts_resolved) == (True, 0), result.error
    resolver.assert_not_called()
    merged = _command("alpha", 1, 6) if on_branch == "alpha" else _command("beta", 6)
    assert (repo.dir / f"commands/{on_branch}.md").read_text(encoding="utf-8") == merged
    render()
    assert repo.git("status", "--porcelain") == "", "a fresh render changes what the rebase left"


def _on_git(trigger: Callable[[tuple[str, ...]], bool], action: Callable[[], None]) -> AbstractContextManager[object]:
    """Patch the module's ``run`` so that *action* happens once, right before the first git call *trigger* accepts."""
    pending = [action]

    async def git(*args: str, **kwargs: object) -> ShellResult:
        if pending and trigger(args):
            pending.pop()()
        return await run(*args, **kwargs)

    return patch.object(rebase_module, "run", git)


@pytest.mark.parametrize("moment", ["rebase", "drop"])
async def test_two_worktrees_each_get_their_own_work_back(repo: InvariantRepo, moment: str) -> None:
    """Every worktree pushes to the one stash list of the repository, at any moment."""
    second = repo.dir.parent / "second"
    repo.git("worktree", "add", "-q", "-b", "feat/second", str(second), "main")
    (second / "feature.py").write_text("work of the second worktree\n", encoding="utf-8")
    repo.move_base({"base.py": "base\n"})

    def stash_in_the_second_worktree() -> None:
        repo.git("stash", "push", "-q", "-m", "second", cwd=second)

    wanted = {"rebase": ("git", "rebase"), "drop": ("git", "stash", "drop")}[moment]
    with _on_git(lambda args: args[: len(wanted)] == wanted, stash_in_the_second_worktree):
        result = await _rebase(repo)

    assert result.success, result.error
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    assert repo.git("stash", "list", "--format=%gs") == "On feat/second: second"
    repo.git("stash", "pop", "-q", cwd=second)
    assert (second / "feature.py").read_text(encoding="utf-8") == "work of the second worktree\n"


async def test_a_cancelled_rebase_is_undone(repo: InvariantRepo) -> None:
    repo.move_base({"feature.py": "theirs\n"})
    before = _state(repo)
    resolving = asyncio.Event()

    async def resolve(*_args: object, **_kwargs: object) -> None:
        repo.write("feature.py", "half resolved\n")
        repo.write("scratch.py", "the resolver's\n")
        resolving.set()
        await asyncio.sleep(60)

    with patch.object(rebase_module, "_resolve_conflicts_with_llm", resolve):
        task = asyncio.create_task(_rebase(repo))
        await asyncio.wait_for(resolving.wait(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


async def test_work_that_cannot_be_put_back_stays_recoverable(repo: InvariantRepo) -> None:
    repo.move_base({"shared.py": "theirs\n"})
    reported: list[str] = []

    with patch.object(rebase_module, "restore_snapshot", AsyncMock(return_value="git could not put the files back")):
        result = await _rebase(repo, on_unrestored=reported.append)

    ref = repo.git("for-each-ref", "--format=%(refname)", "refs/sova")
    assert (result.cause, result.recovery_ref) == (RebaseFailure.UNRESTORED, ref)
    assert ref in result.error
    assert len(reported) == 1
    assert ref in reported[0]
    assert repo.git("show", f"{ref}:notes/new.py") == "new"
    assert len(repo.git("stash", "list").splitlines()) == 1
    # What the dashboard tells the user to run.
    repo.git("reset", "-q", "--hard", ref)
    repo.git("reset", "-q", f"{ref}~1")
    assert repo.git("log", "-1", "--format=%s") == "feat(docs): feature"
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    assert (repo.dir / "shared.py").read_text(encoding="utf-8").endswith("mine\n")
    assert (repo.dir / "notes/new.py").read_text(encoding="utf-8") == "new\n"


@pytest.mark.parametrize("unreadable", ["conflicts", "operation"])
async def test_a_git_state_that_cannot_be_read_blocks(repo: InvariantRepo, unreadable: str) -> None:
    asked = {"conflicts": "_get_conflicted_files", "operation": "unfinished_operation"}[unreadable]

    assert await rebase_module.blocking_git_state(repo.dir, rebase_needed=True) == ""
    with patch.object(rebase_module, asked, AsyncMock(return_value=None)):
        found = await rebase_module.blocking_git_state(repo.dir, rebase_needed=True)

    assert "git could not read" in found


@pytest.mark.parametrize("why", ["detached", "unfinished"])
async def test_nothing_is_attempted_without_a_required_restore_point(repo: InvariantRepo, why: str) -> None:
    repo.move_base({"base.py": "base\n"})
    if why == "detached":
        repo.git("checkout", "-q", "--detach")
    else:
        Path(repo.dir / ".git/MERGE_HEAD").write_text(repo.git("rev-parse", "HEAD") + "\n", encoding="utf-8")
    before = _state(repo)

    result = await _rebase(repo, require_restore_point=True)

    assert (result.success, result.cause) == (False, RebaseFailure.RESTORE_POINT)
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


async def test_a_folder_git_cannot_read_blocks(tmp_path: Path) -> None:
    found = await rebase_module.blocking_git_state(tmp_path, rebase_needed=True)

    assert found == "a state git could not read, which may be a conflict or an unfinished operation"


def _git_fails(*command: str, calls: range | None = None) -> AbstractContextManager[object]:
    """Patch the module's ``run`` so that ``git *command*`` fails: always, or only for the *calls* counted from 0."""
    seen = itertools.count()

    async def git(*args: str, **kwargs: object) -> ShellResult:
        if args[1 : len(command) + 1] == command and (calls is None or next(seen) in calls):
            return ShellResult(1, "", "git refused")
        return await run(*args, **kwargs)

    return patch.object(rebase_module, "run", git)


def _no_restore_point() -> AbstractContextManager[object]:
    return patch.object(rebase_module, "capture_snapshot", AsyncMock(return_value=None))


async def test_work_that_cannot_be_stashed_stops_the_rebase(repo: InvariantRepo) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _state(repo)

    with _git_fails("stash", "--include-untracked"):
        result = await _rebase(repo)

    assert (result.success, result.cause) == (False, RebaseFailure.GIT)
    assert result.error == "The uncommitted changes could not be stashed"
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


@pytest.mark.parametrize("restore_point", [True, False])
async def test_a_new_stash_entry_that_cannot_be_read_stops_the_rebase(repo: InvariantRepo, restore_point: bool) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _state(repo)

    with _git_fails("stash", "list", calls=range(1)), nullcontext() if restore_point else _no_restore_point():
        result = await _rebase(repo)

    # The entry is found again and put back, so nothing is left for the user to fetch from the stash.
    assert (result.success, result.cause) == (False, RebaseFailure.GIT)
    assert result.error == "The new stash entry could not be read"
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


async def test_a_stash_that_is_never_readable_is_kept_and_the_work_is_back(repo: InvariantRepo) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _state(repo)

    with _git_fails("stash", "list"):
        result = await _rebase(repo)

    assert (result.success, result.cause) == (False, RebaseFailure.GIT)
    assert _state(repo) == before
    assert len(repo.git("stash", "list").splitlines()) == 1


async def test_untracked_files_that_cannot_be_compared_are_not_written_over(repo: InvariantRepo) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _state(repo)

    with patch.object(rebase_module, "tracked_blobs", AsyncMock(return_value=None)):
        result = await _rebase(repo)

    assert (result.success, result.cause, result.unresolved_files) == (False, RebaseFailure.UNCOMMITTED, ())
    assert result.error.endswith("the untracked files could not be compared")
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


@pytest.mark.parametrize(
    ("base", "conflicting", "left"),
    [
        ({"notes/new.py": "theirs\n"}, "notes/new.py", ""),
        # git's own conflict markers stay for the user to resolve; the whole of the work is also still in the stash.
        ({"notes/new.py": "new\n", "shared.py": "theirs\n"}, "shared.py", "M  feature.py\nUU shared.py"),
    ],
    ids=["untracked", "uncommitted-next-to-the-same-untracked"],
)
async def test_without_a_restore_point_conflicting_work_stays_in_the_stash(
    repo: InvariantRepo, base: dict[str, str], conflicting: str, left: str
) -> None:
    repo.move_base(base)

    with _no_restore_point():
        result = await _rebase(repo)

    assert (result.success, result.cause) == (False, RebaseFailure.STASH)
    assert result.unresolved_files == (conflicting,)
    # The branch is on the new base, whose own copy of the untracked file is in place.
    assert repo.git("merge-base", "HEAD", "origin/main") == repo.git("rev-parse", "origin/main")
    assert (repo.dir / "notes/new.py").read_text(encoding="utf-8") == base["notes/new.py"]
    assert len(repo.git("stash", "list").splitlines()) == 1
    assert repo.git("show", "stash@{0}:feature.py") == "v2"
    assert repo.git("show", "stash@{0}^3:notes/new.py") == "new"
    assert repo.git("status", "--porcelain", "--untracked-files=all") == left


async def test_a_stash_entry_missing_from_the_first_listing_fails_the_rebase(repo: InvariantRepo) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _state(repo)
    listings = itertools.count()

    async def git(*args: str, **kwargs: object) -> ShellResult:
        if args[1:3] == ("stash", "list") and next(listings) == 0:
            return ShellResult(0, "", "")
        return await run(*args, **kwargs)

    with patch.object(rebase_module, "run", git):
        result = await _rebase(repo)

    assert (result.success, result.cause) == (False, RebaseFailure.GIT)
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


async def test_the_recovery_commands_work_on_an_unfinished_rebase(repo: InvariantRepo) -> None:
    repo.move_base({"feature.py": "theirs\n"})
    branch = repo.git("branch", "--show-current")

    async def git(*args: str, **kwargs: object) -> ShellResult:
        if args[1:] in (("rebase", "--abort"), ("rebase", "--quit")):
            return ShellResult(1, "", "git refused")
        return await run(*args, **kwargs)

    with (
        patch.object(rebase_module, "run", git),
        patch.object(rebase_module, "restore_snapshot", AsyncMock(return_value="git could not put the files back")),
        patch.object(rebase_module, "_resolve_conflicts_with_llm", AsyncMock(side_effect=RuntimeError("no model"))),
    ):
        result = await _rebase(repo)

    assert (result.cause, result.recovery_branch) == (RebaseFailure.UNRESTORED, branch)
    assert (repo.dir / ".git/rebase-merge").exists()
    repo.git("rebase", "--quit")
    repo.git("symbolic-ref", "HEAD", f"refs/heads/{result.recovery_branch}")
    repo.git("reset", "-q", "--hard", result.recovery_ref)
    repo.git("reset", "-q", f"{result.recovery_ref}~1")
    assert repo.git("branch", "--show-current") == branch
    assert repo.git("log", "-1", "--format=%s") == "feat(docs): feature"
    assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    assert not (repo.dir / ".git/rebase-merge").exists()


@pytest.mark.parametrize("spent", ["1", "2"])
async def test_the_resolver_gets_only_what_is_left_of_the_budget(repo: InvariantRepo, spent: str) -> None:
    repo.move_base({"feature.py": "theirs\n"})
    budgets: list[Decimal] = []
    costs: list[Decimal] = []

    async def resolve(_files: list[str], **kwargs: Decimal) -> LLMResult:
        budgets.append(kwargs["max_budget_usd"])
        return LLMResult(text="", model="m", cost_usd=Decimal(spent))

    with patch.object(rebase_module, "_resolve_conflicts_with_llm", resolve):
        result, cost = await rebase_with_conflict_resolution(
            "main", cwd=repo.dir, max_budget_usd=Decimal("2"), on_cost=costs.append
        )

    assert not result.success
    assert budgets == ([Decimal("2"), Decimal("1")] if spent == "1" else [Decimal("2")])
    assert cost == sum(costs) == Decimal("2")


@pytest.mark.parametrize("command", [("stash", "list"), ("stash", "drop")], ids=["list", "drop"])
async def test_a_stash_entry_that_cannot_be_dropped_does_not_fail_the_rebase(
    repo: InvariantRepo, command: tuple[str, str]
) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _work(repo)

    # The first listing finds the new entry, the later ones look for its position.
    with _git_fails(*command, calls=range(1 if command[1] == "list" else 0, 9)), capture_logs() as logs:
        result = await _rebase(repo)

    assert result.success, result.error
    assert _work(repo) == before
    assert len(repo.git("stash", "list").splitlines()) == 1
    assert "git.rebase.stash_drop_failed" in {entry["event"] for entry in logs if entry["log_level"] == "warning"}


async def test_a_stash_entry_someone_else_dropped_is_no_failure(repo: InvariantRepo) -> None:
    repo.move_base({"base.py": "base\n"})
    before = _work(repo)
    listings = itertools.count()

    def second_listing(args: tuple[str, ...]) -> bool:
        return args[:3] == ("git", "stash", "list") and next(listings) == 1

    def drop() -> None:
        repo.git("stash", "drop", "-q")

    with _on_git(second_listing, drop), capture_logs() as logs:
        result = await _rebase(repo)

    assert result.success, result.error
    assert _work(repo) == before
    assert "git.rebase.stash_drop_failed" not in {entry["event"] for entry in logs}
    _assert_nothing_left_behind(repo)


async def test_a_rebase_that_cannot_be_aborted_is_still_undone(repo: InvariantRepo) -> None:
    repo.move_base({"feature.py": "theirs\n"})
    before = _state(repo)

    with (
        _git_fails("rebase", "--abort"),
        patch.object(rebase_module, "_resolve_conflicts_with_llm", AsyncMock(side_effect=RuntimeError("no model"))),
    ):
        result = await _rebase(repo)

    assert (result.success, result.cause) == (False, RebaseFailure.RESOLVER)
    assert _state(repo) == before
    _assert_nothing_left_behind(repo)


@pytest.mark.parametrize("failures", [1, 9])
async def test_a_resolved_commit_that_git_does_not_continue_from_is_tried_again(
    repo: InvariantRepo, failures: int
) -> None:
    repo.move_base({"feature.py": "theirs\n"})
    before = _state(repo)

    async def resolve(files: list[str], **_kwargs: object) -> LLMResult:
        repo.write(files[0], "v1\n")
        return LLMResult(text="", model="m")

    with (
        _git_fails("rebase", "--continue", calls=range(failures)),
        patch.object(rebase_module, "_resolve_conflicts_with_llm", resolve),
    ):
        result = await _rebase(repo)

    if failures == 1:
        assert result.success, result.error
        assert result.conflicts_resolved == 1
        assert repo.git("show", "HEAD:feature.py") == "v1"
        assert (repo.dir / "feature.py").read_text(encoding="utf-8") == "v2\n"
    else:
        assert (result.success, result.cause) == (False, RebaseFailure.GIT)
        assert result.error == "Rebase could not be completed: git refused"
        assert _state(repo) == before
    _assert_nothing_left_behind(repo)
