"""Worktree snapshots against a real repository: what counts as a change, and putting a recorded state back."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from sova.git import snapshot as snapshot_module
from sova.git.snapshot import (
    PathChange,
    WorktreeSnapshot,
    capture_snapshot,
    changed_paths,
    pin_snapshot,
    restore_snapshot,
    unpin_snapshot,
)
from sova.utils.shell import ShellResult, run
from tests.conftest import InvariantRepo

_BINARY = bytes(range(256))


@pytest.fixture
def repo(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> InvariantRepo:
    """A dirty worktree: every kind of uncommitted work at once."""
    for key, value in invariant_repo.env.items():
        if key.startswith("GIT_"):
            monkeypatch.setenv(key, value)
    for name in ("edited.py", "deleted.py", "renamed.py", "script.sh", "partly.py"):
        invariant_repo.write(name, f"{name}\n")
    invariant_repo.write(".gitignore", "build/\n")
    (invariant_repo.dir / "logo.bin").write_bytes(b"\x00\x01")
    invariant_repo.land_on_main("feat(docs): add files")
    invariant_repo.start_branch()

    work = invariant_repo.dir
    invariant_repo.write("edited.py", "edited\n")
    (work / "deleted.py").unlink()
    invariant_repo.git("mv", "renamed.py", "moved.py")
    (work / "script.sh").chmod(0o755)
    (work / "logo.bin").write_bytes(_BINARY)
    invariant_repo.write("partly.py", "staged\n")
    invariant_repo.git("add", "partly.py")
    invariant_repo.write("partly.py", "staged\nand more\n")
    invariant_repo.write("pkg/new file é.py", "new\n")
    (work / "link").symlink_to("edited.py")
    invariant_repo.write("build/out.txt", "ignored\n")
    return invariant_repo


async def _capture(repo: InvariantRepo) -> WorktreeSnapshot:
    snapshot = await capture_snapshot(repo.dir)
    assert snapshot is not None
    return snapshot


def _files(repo: InvariantRepo) -> dict[str, tuple[bytes, int]]:
    """Every file outside .git, by content (or link target) and mode."""
    found: dict[str, tuple[bytes, int]] = {}
    for path in sorted(repo.dir.rglob("*")):
        if ".git" in path.relative_to(repo.dir).parts or (path.is_dir() and not path.is_symlink()):
            continue
        content = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
        found[path.relative_to(repo.dir).as_posix()] = (content, path.lstat().st_mode)
    return found


async def test_a_capture_changes_neither_the_index_nor_the_files(repo: InvariantRepo) -> None:
    status, files = repo.git("status", "--porcelain"), _files(repo)

    await _capture(repo)

    assert (repo.git("status", "--porcelain"), _files(repo)) == (status, files)


def _edit(repo: InvariantRepo) -> None:
    repo.write("edited.py", "edited again\n")


def _edit_untracked(repo: InvariantRepo) -> None:
    repo.write("pkg/new file é.py", "newer\n")


def _chmod(repo: InvariantRepo) -> None:
    (repo.dir / "edited.py").chmod(0o755)


def _rename(repo: InvariantRepo) -> None:
    (repo.dir / "edited.py").rename(repo.dir / "other.py")


def _replace_link(repo: InvariantRepo) -> None:
    (repo.dir / "link").unlink()
    repo.write("link", "a file now\n")


def _rewrite_the_same(repo: InvariantRepo) -> None:
    os.utime(repo.dir / "edited.py", (1, 1))
    repo.write("moved.py", "renamed.py\n")


def _stage(repo: InvariantRepo) -> None:
    repo.git("add", "-A")


def _write_ignored_and_runtime(repo: InvariantRepo) -> None:
    repo.write("build/out.txt", "rebuilt\n")
    repo.write(".claude/agent-control/handoff.json", "{}")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_edit, {"edited.py": "M"}),
        (_edit_untracked, {"pkg/new file é.py": "M"}),
        (_chmod, {"edited.py": "M"}),
        (_rename, {"edited.py": "D", "other.py": "A"}),
        (_replace_link, {"link": "T"}),
        (_rewrite_the_same, {}),
        (_stage, {}),
        (_write_ignored_and_runtime, {}),
    ],
)
async def test_only_a_difference_in_content_is_a_change(
    repo: InvariantRepo, change: Callable[[InvariantRepo], None], expected: dict[str, str]
) -> None:
    before = await _capture(repo)
    change(repo)
    after = await _capture(repo)

    changes = await changed_paths(repo.dir, before.tree, after.tree)

    assert changes is not None
    assert {path: found.status for path, found in changes.items()} == expected


async def test_a_change_names_the_blob_on_each_side(repo: InvariantRepo) -> None:
    before = await _capture(repo)
    (repo.dir / "edited.py").rename(repo.dir / "other.py")
    after = await _capture(repo)

    blob = repo.git("hash-object", "other.py")
    assert await changed_paths(repo.dir, before.tree, after.tree) == {
        "edited.py": PathChange("D", blob, "0" * 40),
        "other.py": PathChange("A", "0" * 40, blob),
    }


async def test_trees_that_cannot_be_compared_are_not_unchanged(repo: InvariantRepo) -> None:
    assert await changed_paths(repo.dir, "HEAD", "0" * 40) is None


async def test_unresolved_conflicts_cannot_be_captured(invariant_repo: InvariantRepo) -> None:
    repo = invariant_repo
    repo.start_branch()
    repo.write("README.md", "ours\n")
    repo.commit("docs(docs): ours")
    repo.git("checkout", "-q", "main")
    repo.write("README.md", "theirs\n")
    repo.commit("docs(docs): theirs")
    await run("git", "merge", "-q", "feat/work", cwd=repo.dir, env=repo.env)
    assert repo.git("ls-files", "--unmerged")

    assert await capture_snapshot(repo.dir) is None


async def test_a_folder_outside_a_repository_cannot_be_captured(tmp_path: Path) -> None:
    assert await capture_snapshot(tmp_path) is None
    assert await capture_snapshot(tmp_path / "missing") is None


async def test_restore_brings_back_every_kind_of_work(repo: InvariantRepo) -> None:
    before, status, files = await _capture(repo), repo.git("status", "--porcelain"), _files(repo)
    branch, head = repo.git("branch", "--show-current"), repo.git("rev-parse", "HEAD")

    # A rebase that got far: other commits, another index, none of the work, and files in the way of it.
    repo.git("clean", "-qfd", "-e", "build")
    repo.git("reset", "-q", "--hard")
    repo.git("rm", "-q", "partly.py")
    repo.write("base/only.py", "from the base\n")
    repo.write("link/inside.py", "a folder where the link was\n")
    repo.commit("feat(docs): the base moved")
    repo.write("leftover.py", "written by the resolver\n")

    assert await restore_snapshot(repo.dir, before) == ""

    assert _files(repo) == files
    assert not (repo.dir / "base").exists()
    assert repo.git("status", "--porcelain") == status
    assert (repo.git("branch", "--show-current"), repo.git("rev-parse", "HEAD")) == (branch, head)
    assert repo.git("show", ":partly.py") == "staged"


async def test_restore_never_deletes_a_file_the_recorded_rules_ignore(repo: InvariantRepo) -> None:
    before = await _capture(repo)
    repo.write(".gitignore", "")

    assert await restore_snapshot(repo.dir, before) == ""

    assert (repo.dir / "build/out.txt").exists()
    assert (repo.dir / ".gitignore").read_text(encoding="utf-8") == "build/\n"


async def test_restore_leaves_a_modified_runtime_file_alone(repo: InvariantRepo) -> None:
    repo.write(".claude/sova.db", "v1")
    repo.git("add", "-f", ".claude/sova.db")
    repo.git("commit", "-qm", "chore(docs): track the database")
    before = await _capture(repo)
    repo.write(".claude/sova.db", "written by the server")
    repo.write("edited.py", "changed\n")

    assert await restore_snapshot(repo.dir, before) == ""

    assert (repo.dir / ".claude/sova.db").read_text(encoding="utf-8") == "written by the server"
    assert (repo.dir / "edited.py").read_text(encoding="utf-8") == "edited\n"


async def test_restore_reports_files_it_could_not_put_back(repo: InvariantRepo) -> None:
    before = await _capture(repo)
    repo.write("edited.py", "changed\n")

    async def refuse(*args: str, **kwargs: object) -> ShellResult:
        if args[1] == "read-tree" and "-u" in args:
            return ShellResult(0, "", "")
        if args[1] == "checkout-index":
            return ShellResult(1, "", "disk full")
        return await run(*args, **kwargs)

    checked = snapshot_module.run_checked

    async def refuse_checked(*args: str, **kwargs: object) -> ShellResult:
        return await refuse(*args, **kwargs) if args[1] == "read-tree" else await checked(*args, **kwargs)

    with (
        patch.object(snapshot_module, "run", refuse),
        patch.object(snapshot_module, "run_checked", refuse_checked),
    ):
        assert await restore_snapshot(repo.dir, before) == "some files still differ from their recorded state"


async def test_a_pinned_snapshot_survives_garbage_collection_until_it_is_unpinned(repo: InvariantRepo) -> None:
    before = await _capture(repo)

    ref = await pin_snapshot(repo.dir, before, "test")

    assert repo.git("for-each-ref", "--format=%(refname)", "refs/sova") == ref
    repo.git("prune", "--expire=now")
    assert repo.git("rev-parse", f"{ref}^{{tree}}") == before.tree
    assert repo.git("rev-parse", f"{ref}^2^{{tree}}") == before.index
    await unpin_snapshot(repo.dir, ref)
    assert repo.git("for-each-ref", "refs/sova") == ""


@pytest.mark.parametrize("obstacle", ["locked-index", "no-comparison"])
async def test_restore_says_so_when_git_cannot_do_it(repo: InvariantRepo, obstacle: str) -> None:
    before = await _capture(repo)
    repo.write("edited.py", "changed\n")
    unknown = patch.object(snapshot_module, "changed_paths", AsyncMock(return_value=None))
    if obstacle == "locked-index":
        repo.write(".git/index.lock", "")

    with unknown if obstacle == "no-comparison" else nullcontext(), capture_logs() as logs:
        assert await restore_snapshot(repo.dir, before) == "git could not put the files back"

    assert "git.snapshot.restore_failed" in {entry["event"] for entry in logs if entry["log_level"] == "error"}
    assert (repo.dir / "edited.py").read_text(encoding="utf-8") == "changed\n"


async def test_a_snapshot_git_does_not_have_cannot_be_pinned(repo: InvariantRepo) -> None:
    before = await _capture(repo)
    unknown = WorktreeSnapshot(before.head, before.branch, before.index, "0" * 40)

    with capture_logs() as logs:
        assert await pin_snapshot(repo.dir, unknown, "test") is None

    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == ["git.snapshot.pin_failed"]
    assert repo.git("for-each-ref", "refs/sova") == ""


async def test_a_snapshot_that_cannot_be_unpinned_is_only_logged(repo: InvariantRepo) -> None:
    ref = await pin_snapshot(repo.dir, await _capture(repo), "test")
    assert ref is not None
    repo.write(f".git/{ref}.lock", "")

    with capture_logs() as logs:
        await unpin_snapshot(repo.dir, ref)

    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == ["git.snapshot.unpin_failed"]
    assert repo.git("for-each-ref", "--format=%(refname)", "refs/sova") == ref


async def test_restore_leaves_a_runtime_file_alone_when_head_moved(repo: InvariantRepo) -> None:
    repo.write(".claude/sova.db", "v1")
    repo.git("add", "-f", ".claude/sova.db")
    repo.git("commit", "-qm", "chore(docs): track the database")
    before = await _capture(repo)
    repo.write(".claude/sova.db", "v2")
    repo.git("add", "-f", ".claude/sova.db")
    repo.git("commit", "-qm", "chore(docs): change the database", "--", ".claude/sova.db")
    repo.write(".claude/sova.db", "written by the server")

    assert await restore_snapshot(repo.dir, before) == ""

    assert (repo.dir / ".claude/sova.db").read_text(encoding="utf-8") == "written by the server"


async def test_a_head_that_cannot_be_read_is_not_recorded_as_detached(repo: InvariantRepo) -> None:
    async def git(*args: str, **kwargs: object) -> ShellResult:
        if args[1] == "symbolic-ref":
            return ShellResult(128, "", "git refused")
        return await run(*args, **kwargs)

    with patch.object(snapshot_module, "run", git):
        assert await capture_snapshot(repo.dir) is None
