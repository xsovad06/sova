"""Untracked files that the target ref also tracks must not abort a sync, rebase or stash pop (review of #1402).

Every test runs against a real repository with a real ``origin``: the failures are git's own refusals, which a
mocked ``run`` cannot reproduce. The same holds for runtime paths git already ignores, which must not make the
stash itself fail.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from sova.git import untracked_collisions
from sova.git.artifact_exclusions import INFO_EXCLUDE_ENTRIES, STASH_EXCLUDED_PATHS, exclude_pathspecs
from sova.git.branch import commit, sync_branch
from sova.git.rebase import rebase_with_conflict_resolution
from sova.git.untracked_collisions import (
    DISPLACED_SPECS_DIR,
    clear_conflicting_runtime_files,
    runtime_stash_pathspecs,
    set_aside_conflicting_specs,
    stage_all_except,
)
from sova.git.worktree import preserve_partial_work
from sova.utils.shell import subprocess_error
from tests.conftest import InvariantRepo

SPEC = ".claude/specs/7-thing.md"
BASELINE = ".sova/test-baseline.json"
STAMP = ".claude/sova.db.settings-stamp"


@pytest.fixture
def repo(invariant_repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch) -> InvariantRepo:
    """The repo with git's isolated config and identity exported to the process, as sync_branch reads os.environ."""
    for key, value in invariant_repo.env.items():
        if key.startswith("GIT_"):
            monkeypatch.setenv(key, value)
    return invariant_repo


def _publish_then_rewind(repo: InvariantRepo, path: str, content: str) -> None:
    """Land *path* on origin/main, then rewind the local main so the file is absent locally."""
    repo.write("base.txt", "base\n")
    repo.land_on_main("chore(docs): base")
    repo.write(path, content)
    repo.commit("chore(docs): publish file")
    repo.git("push", "-q", "origin", "main")
    repo.git("reset", "-q", "--hard", "HEAD~1")


def _displaced(work: Path) -> list[Path]:
    directory = work / DISPLACED_SPECS_DIR
    return sorted(directory.iterdir()) if directory.exists() else []


class TestDifferingUntrackedSpec:
    async def test_sync_moves_the_local_copy_aside_and_leaves_no_stash_entry(self, repo: InvariantRepo) -> None:
        """The reviewer appends `## Review Rationale` in the worktree, so the local copy rarely matches origin's."""
        work = repo.dir
        _publish_then_rewind(repo, SPEC, "spec\n\n## Review Rationale\nmerged\n")
        (work / ".claude" / "specs").mkdir(parents=True, exist_ok=True)
        (work / SPEC).write_text("spec\n", encoding="utf-8")
        (work / "notes.txt").write_text("operator untracked\n", encoding="utf-8")

        await sync_branch("main", cwd=work)

        assert repo.git("stash", "list") == ""
        assert (work / SPEC).read_text(encoding="utf-8") == "spec\n\n## Review Rationale\nmerged\n"
        moved = _displaced(work)
        assert len(moved) == 1
        assert moved[0].read_text(encoding="utf-8") == "spec\n"
        assert (work / "notes.txt").read_text(encoding="utf-8") == "operator untracked\n"
        assert repo.git("status", "--porcelain", "--", ".claude/specs") == ""

    async def test_identical_copy_is_deleted_not_moved(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _publish_then_rewind(repo, SPEC, "spec\n")
        (work / ".claude" / "specs").mkdir(parents=True, exist_ok=True)
        (work / SPEC).write_text("spec\n", encoding="utf-8")

        moved = await set_aside_conflicting_specs("origin/main", work)

        assert moved == []
        assert not (work / SPEC).exists()
        assert _displaced(work) == []

    async def test_spec_origin_does_not_track_is_left_alone(self, repo: InvariantRepo) -> None:
        work = repo.dir
        (work / ".claude" / "specs").mkdir(parents=True, exist_ok=True)
        (work / SPEC).write_text("local only\n", encoding="utf-8")

        assert await set_aside_conflicting_specs("origin/main", work) == []
        assert (work / SPEC).read_text(encoding="utf-8") == "local only\n"

    async def test_several_specs_are_each_handled(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.write(".claude/specs/1-a.md", "a\n")
        repo.write(".claude/specs/2-b.md", "b upstream\n")
        repo.commit("chore(docs): publish specs")
        repo.git("push", "-q", "origin", "main")
        repo.git("reset", "-q", "--hard", "HEAD~1")
        (work / ".claude" / "specs").mkdir(parents=True, exist_ok=True)
        (work / ".claude/specs/1-a.md").write_text("a\n", encoding="utf-8")
        (work / ".claude/specs/2-b.md").write_text("b local\n", encoding="utf-8")

        moved = await set_aside_conflicting_specs("origin/main", work)

        assert len(moved) == 1
        assert (work / moved[0]).read_text(encoding="utf-8") == "b local\n"
        assert not (work / ".claude/specs/1-a.md").exists()
        assert not (work / ".claude/specs/2-b.md").exists()


class TestLeakedRuntimeFile:
    async def test_sync_removes_an_untracked_baseline_that_origin_tracks(self, repo: InvariantRepo) -> None:
        """The leak this issue fixes: once a PR carrying the baseline merges, every untracked copy collides."""
        work = repo.dir
        _publish_then_rewind(repo, BASELINE, '{"origin": true}\n')
        (work / ".sova").mkdir(exist_ok=True)
        (work / BASELINE).write_text('{"local": true}\n', encoding="utf-8")
        (work / "notes.txt").write_text("operator untracked\n", encoding="utf-8")

        await sync_branch("main", cwd=work)

        assert (work / BASELINE).read_text(encoding="utf-8") == '{"origin": true}\n'
        assert (work / "notes.txt").read_text(encoding="utf-8") == "operator untracked\n"
        assert repo.git("stash", "list") == ""

    async def test_sync_refuses_to_overwrite_the_database_and_names_it(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _publish_then_rewind(repo, ".claude/sova.db", "leaked\n")
        (work / ".claude").mkdir(exist_ok=True)
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")
        (work / "notes.txt").write_text("operator untracked\n", encoding="utf-8")

        with pytest.raises(RuntimeError, match=r"\.claude/sova\.db"):
            await sync_branch("main", cwd=work)

        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"
        assert (work / "notes.txt").read_text(encoding="utf-8") == "operator untracked\n"
        assert repo.git("stash", "list") == ""

    async def test_untracked_runtime_file_origin_does_not_track_is_untouched(self, repo: InvariantRepo) -> None:
        work = repo.dir
        (work / ".sova").mkdir(exist_ok=True)
        (work / BASELINE).write_text("{}\n", encoding="utf-8")

        assert await clear_conflicting_runtime_files("origin/main", work) == []
        assert (work / BASELINE).exists()

    async def test_unknown_ref_is_not_an_error(self, repo: InvariantRepo) -> None:
        """A failed lookup defers to the caller's own git command, which reports the real error."""
        work = repo.dir
        (work / ".sova").mkdir(exist_ok=True)
        (work / BASELINE).write_text("{}\n", encoding="utf-8")

        assert await clear_conflicting_runtime_files("origin/missing", work) == []
        assert (work / BASELINE).exists()

    async def test_rebase_clears_an_untracked_baseline_the_base_branch_picked_up(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        repo.write("feature.txt", "feature\n")
        repo.commit("feat(core): feature")
        repo.git("checkout", "-q", "main")
        repo.write(BASELINE, '{"origin": true}\n')
        repo.land_on_main("chore(docs): base picks up the leaked baseline")
        repo.git("checkout", "-q", "feat/work")
        (work / ".sova").mkdir(exist_ok=True)
        (work / BASELINE).write_text('{"local": true}\n', encoding="utf-8")

        result, _cost = await rebase_with_conflict_resolution("main", cwd=work)

        assert result.success, result.error
        assert (work / BASELINE).read_text(encoding="utf-8") == '{"origin": true}\n'
        assert repo.git("stash", "list") == ""

    async def test_rebase_reports_a_tracked_database_by_name(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        repo.write("feature.txt", "feature\n")
        repo.commit("feat(core): feature")
        repo.git("checkout", "-q", "main")
        repo.write(".claude/sova.db", "leaked\n")
        repo.land_on_main("chore(docs): base tracks a database")
        repo.git("checkout", "-q", "feat/work")
        (work / ".claude").mkdir(exist_ok=True)
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")

        result, _cost = await rebase_with_conflict_resolution("main", cwd=work)

        assert not result.success
        assert ".claude/sova.db" in (result.error or "")
        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"


class TestDashboardBranchFreeing:
    async def test_ignored_database_the_default_branch_tracks_is_never_overwritten(self, repo: InvariantRepo) -> None:
        """`sova install` ignores the database, so `git status` looks clean and git would overwrite it silently."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from sova.runs.context import _resolve_issue_worktree

        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        repo.write("feature.txt", "feature\n")
        repo.commit("feat(core): feature")
        repo.git("checkout", "-q", "main")
        repo.write(".claude/sova.db", "leaked\n")
        repo.land_on_main("chore(docs): default branch tracks a database")
        repo.git("checkout", "-q", "feat/work")
        (work / ".claude").mkdir(exist_ok=True)
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")
        exclude = work / ".git" / "info" / "exclude"
        exclude.parent.mkdir(exist_ok=True)
        exclude.write_text("/.claude/sova.db*\n", encoding="utf-8")
        assert repo.git("status", "--porcelain") == ""

        create = AsyncMock(return_value=SimpleNamespace(path=work / "wt"))
        with (
            patch("sova.runs.context.find_worktree_by_branch", AsyncMock(return_value=work)),
            patch("sova.git.worktree.create_worktree", create),
        ):
            result = await _resolve_issue_worktree("", work, branch_name="feat/work", pr_number=99)

        assert result == work
        create.assert_not_awaited()
        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"
        assert repo.git("branch", "--show-current") == "feat/work"


# No `sova.db-wal`: the rebase loads SOVA's config, and SQLite deletes a WAL beside a database it cannot read.
RUNTIME_FILES = (
    ".claude/sova.db",
    ".claude/sova.log",
    ".claude/agent-control/state.json",
    ".claude/mcp_secret",
    BASELINE,
)


def _install_ignore_rules_and_runtime_files(work: Path) -> None:
    """Write the `.git/info/exclude` entries `sova install` writes, and the runtime files a live server keeps."""
    exclude = work / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("".join(f"{entry}\n" for entry in INFO_EXCLUDE_ENTRIES), encoding="utf-8")
    for rel in RUNTIME_FILES:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("live", encoding="utf-8")


def _assert_runtime_files_untouched(work: Path) -> None:
    for rel in RUNTIME_FILES:
        assert (work / rel).read_text(encoding="utf-8") == "live", rel


class TestIgnoredRuntimePaths:
    """A pathspec stash whose exclude names an ignored path that exists fails after writing the stash entry.

    `sova install` ignores every runtime path, so before the excludes were pruned, every sync with operator changes
    failed and stranded one stash entry per attempt.
    """

    async def test_drops_only_the_excludes_git_would_refuse(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        pathspecs = await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, work)

        # The runtime files that exist are ignored, so their excludes go; the absent ones are kept.
        assert ":(exclude).claude/sova.db*" not in pathspecs
        assert ":(exclude).claude/agent-control/" not in pathspecs
        assert ":(exclude).sova/" not in pathspecs
        assert ":(exclude).claude/worktrees/" in pathspecs
        repo.git("add", "--dry-run", "--", *pathspecs)  # raises if git still refuses an exclude

    async def test_nothing_ignored_keeps_every_exclude(self, repo: InvariantRepo) -> None:
        (repo.dir / ".claude").mkdir()
        (repo.dir / ".claude" / "sova.db").write_text("live", encoding="utf-8")

        assert await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, repo.dir) == exclude_pathspecs(STASH_EXCLUDED_PATHS)

    async def test_the_timeout_bounds_every_git_call(self, repo: InvariantRepo) -> None:
        _install_ignore_rules_and_runtime_files(repo.dir)
        spy = AsyncMock(side_effect=untracked_collisions.run)

        with patch("sova.git.untracked_collisions.run", spy):
            await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, repo.dir, timeout=7)

        # The probe, the listing of what the dropped excludes covered, and the two scans for modified runtime files.
        assert [call.kwargs["timeout"] for call in spy.await_args_list] == [7] * 4

    async def test_probe_failure_raises_instead_of_guessing(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="probe failed"):
            await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, tmp_path)

    async def test_scan_failure_raises(self, repo: InvariantRepo) -> None:
        _install_ignore_rules_and_runtime_files(repo.dir)
        real_run = untracked_collisions.run

        async def failing_scan(*args: str, **kwargs: Any) -> Any:
            if args[:2] == ("git", "ls-files"):
                return SimpleNamespace(success=False, stdout="", stderr="boom")
            return await real_run(*args, **kwargs)

        with (
            patch("sova.git.untracked_collisions.run", side_effect=failing_scan),
            pytest.raises(RuntimeError, match="ls-files scan failed"),
        ):
            await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, repo.dir)

    async def test_sync_refuses_a_modified_tracked_database_before_stashing(self, repo: InvariantRepo) -> None:
        """No exclude can keep a tracked file under an ignored directory out of the stash, so the sync stops."""
        work = repo.dir
        repo.write(".gitignore", ".claude/\n")
        repo.write(".claude/sova.db", "committed")
        repo.git("add", "-f", ".claude/sova.db")
        repo.land_on_main("chore(docs): a leaked database")
        _install_ignore_rules_and_runtime_files(work)
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        with pytest.raises(RuntimeError, match=r"\.claude/sova\.db"):
            await sync_branch("main", cwd=work)

        assert repo.git("stash", "list") == ""
        assert (work / ".claude" / "sova.db").read_text(encoding="utf-8") == "live"

    async def test_rebase_reports_a_failed_probe_without_stashing(self, repo: InvariantRepo) -> None:
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        _install_ignore_rules_and_runtime_files(repo.dir)

        with patch("sova.git.rebase.runtime_stash_pathspecs", AsyncMock(side_effect=RuntimeError("probe failed"))):
            result, _cost = await rebase_with_conflict_resolution("main", cwd=repo.dir)

        assert not result.success
        assert "probe failed" in (result.error or "")
        assert repo.git("stash", "list") == ""

    async def test_sync_leaves_an_unignored_wal_in_place(self, repo: InvariantRepo) -> None:
        """A `.gitignore` naming only `.claude/sova.db` drops that exclude, but its WAL must still stay out."""
        import sova.git.branch as branch_module

        work = repo.dir
        repo.write(".gitignore", ".claude/sova.db\n")
        repo.land_on_main("chore(docs): ignore the database")
        (work / ".claude").mkdir()
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")
        (work / ".claude" / "sova.db-wal").write_text("wal", encoding="utf-8")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        wal_during_stash: list[bool] = []
        real_run = branch_module.run

        async def spy_run(*args: str, **kwargs: Any) -> Any:
            if args[:2] == ("git", "checkout"):
                wal_during_stash.append((work / ".claude" / "sova.db-wal").exists())
            return await real_run(*args, **kwargs)

        with patch("sova.git.branch.run", side_effect=spy_run):
            await sync_branch("main", cwd=work)

        assert wal_during_stash == [True]
        assert repo.git("stash", "list") == ""
        assert repo.git("diff", "--cached", "--name-only") == "staged.txt"

    @pytest.mark.parametrize(
        "sidecar",
        [
            "sova.db-wal",
            # Dot-separated siblings: the config cache's stamp (#1522), and one no exclusion names by itself.
            "sova.db.settings-stamp",
            "sova.db.tmp",
        ],
    )
    async def test_a_sidecar_created_after_discovery_stays_out_of_the_stash(
        self, repo: InvariantRepo, sidecar: str
    ) -> None:
        """The sidecar excludes are patterns, not the file list scanned earlier, so a later sidecar is covered too."""
        work = repo.dir
        repo.write(".gitignore", ".claude/sova.db\n")
        repo.land_on_main("chore(docs): ignore the database")
        (work / ".claude").mkdir()
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        pathspecs = await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, work)
        (work / ".claude" / sidecar).write_text("live", encoding="utf-8")
        repo.git("stash", "--include-untracked", "--", *pathspecs)

        assert (work / ".claude" / sidecar).read_text(encoding="utf-8") == "live"
        assert repo.git("stash", "show", "--include-untracked", "--name-only") == "staged.txt"

    @pytest.mark.parametrize("stamp_before_probe", [True, False])
    async def test_an_ignored_settings_stamp_stays_out_of_the_stash(
        self, repo: InvariantRepo, stamp_before_probe: bool
    ) -> None:
        """Under the install rules the stamp is ignored; git must accept the stash whenever the stamp appears (#1522).

        Its first write (`invalidate_config_cache()`) can land between the probe and the stash, so the stamp gets no
        literal exclude that git would refuse once the file exists.
        """
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        stamp = work / STAMP
        if stamp_before_probe:
            stamp.write_text("live", encoding="utf-8")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        pathspecs = await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, work)
        stamp.write_text("live", encoding="utf-8")
        repo.git("stash", "--include-untracked", "--", *pathspecs)

        assert stamp.read_text(encoding="utf-8") == "live"
        assert repo.git("stash", "show", "--include-untracked", "--name-only") == "staged.txt"
        assert repo.git("diff", "--cached", "--name-only") == ""
        _assert_runtime_files_untouched(work)

    async def test_a_staged_only_tracked_runtime_file_is_refused(self, repo: InvariantRepo) -> None:
        """The callers unstage first, but a failed unstage must not let a staged runtime change into the stash."""
        work = repo.dir
        repo.write(".gitignore", ".claude/\n")
        repo.write(".claude/sova.db", "committed")
        repo.git("add", "-f", ".claude/sova.db")
        repo.land_on_main("chore(docs): a leaked database")
        (work / ".claude" / "sova.db").write_text("live", encoding="utf-8")
        repo.git("add", "-f", ".claude/sova.db")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        with pytest.raises(RuntimeError, match=r"\.claude/sova\.db"):
            await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, work)

    async def test_sync_with_a_tracked_file_under_an_ignored_runtime_dir(self, repo: InvariantRepo) -> None:
        """No pathspec can exclude it, so it is stashed and restored with the operator's work."""
        work = repo.dir
        repo.write(BASELINE, "{}\n")
        repo.land_on_main("chore(docs): a leaked baseline")
        _install_ignore_rules_and_runtime_files(work)
        (work / BASELINE).write_text('{"local": true}\n', encoding="utf-8")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        await sync_branch("main", cwd=work)

        assert repo.git("stash", "list") == ""
        assert (work / BASELINE).read_text(encoding="utf-8") == '{"local": true}\n'
        assert repo.git("diff", "--cached", "--name-only") == "staged.txt"

    async def test_sync_stashes_and_restores_operator_work(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write("tracked.txt", "v1\n")
        repo.land_on_main("chore(docs): add tracked file")
        _install_ignore_rules_and_runtime_files(work)
        (work / "tracked.txt").write_text("operator edit\n", encoding="utf-8")
        repo.write("staged.txt", "staged\n")
        repo.git("add", "staged.txt")

        await sync_branch("main", cwd=work)

        assert repo.git("stash", "list") == ""
        assert (work / "tracked.txt").read_text(encoding="utf-8") == "operator edit\n"
        assert repo.git("diff", "--cached", "--name-only") == "staged.txt"
        _assert_runtime_files_untouched(work)

    async def test_rebase_stashes_and_restores_operator_work(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        repo.write("feature.txt", "feature\n")
        repo.commit("feat(core): feature")
        repo.git("checkout", "-q", "main")
        repo.write("upstream.txt", "upstream\n")
        repo.land_on_main("chore(docs): upstream")
        repo.git("checkout", "-q", "feat/work")
        _install_ignore_rules_and_runtime_files(work)
        (work / "feature.txt").write_text("operator edit\n", encoding="utf-8")

        result, _cost = await rebase_with_conflict_resolution("main", cwd=work)

        assert result.success, result.error
        assert repo.git("stash", "list") == ""
        assert (work / "upstream.txt").exists()
        assert (work / "feature.txt").read_text(encoding="utf-8") == "operator edit\n"
        _assert_runtime_files_untouched(work)

    async def test_dashboard_branch_freeing_restores_operator_work(self, repo: InvariantRepo) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from sova.runs.context import _locate_issue_worktree

        work = repo.dir
        repo.write("base.txt", "base\n")
        repo.land_on_main("chore(docs): base")
        repo.start_branch("feat/work")
        repo.write("feature.txt", "feature\n")
        repo.commit("feat(core): feature")
        _install_ignore_rules_and_runtime_files(work)
        (work / "base.txt").write_text("operator edit\n", encoding="utf-8")

        create = AsyncMock(return_value=SimpleNamespace(path=work / "wt"))
        with (
            patch("sova.runs.context.find_worktree_by_branch", AsyncMock(return_value=work)),
            patch("sova.git.worktree.create_worktree", create),
        ):
            result = await _locate_issue_worktree("", work, branch_name="feat/work", pr_number=99)

        assert result == work / "wt"
        assert repo.git("branch", "--show-current") == "main"
        assert repo.git("stash", "list") == ""
        assert (work / "base.txt").read_text(encoding="utf-8") == "operator edit\n"
        _assert_runtime_files_untouched(work)


def _committed(repo: InvariantRepo) -> set[str]:
    return set(repo.git("show", "--name-only", "--format=", "HEAD").splitlines())


def _failing_probe() -> Any:
    """Patch the `git add --dry-run` probe to fail without naming an ignored path; other git calls run for real."""
    real_run = untracked_collisions.run

    async def failing_probe(*args: str, **kwargs: Any) -> Any:
        if args[:3] == ("git", "add", "--dry-run"):
            return SimpleNamespace(success=False, stdout="", stderr="fatal: index.lock exists")
        return await real_run(*args, **kwargs)

    return patch("sova.git.untracked_collisions.run", side_effect=failing_probe)


def _failing_unstage(*, targeted: int, full: bool = False) -> Any:
    """Patch `git reset -q`: fail the first *targeted* `-- <paths>` resets and, with *full*, the plain one too."""
    real_run = untracked_collisions.run
    remaining = targeted

    async def failing_run(*args: str, **kwargs: Any) -> Any:
        nonlocal remaining
        if args[:3] == ("git", "reset", "-q"):
            is_targeted = "--" in args
            if (is_targeted and remaining > 0) or (not is_targeted and full):
                if is_targeted:
                    remaining -= 1
                return SimpleNamespace(success=False, returncode=1, stdout="", stderr="fatal: unable to write index")
        return await real_run(*args, **kwargs)

    async def failing_run_checked(*args: str, **kwargs: Any) -> Any:
        result = await failing_run(*args, **kwargs)
        if not result.success:
            raise subprocess_error(args, result)
        return result

    stack = ExitStack()
    stack.enter_context(patch("sova.git.untracked_collisions.run", side_effect=failing_run))
    stack.enter_context(patch("sova.git.untracked_collisions.run_checked", side_effect=failing_run_checked))
    return stack


class TestStageAllExceptFailsClosed:
    """A failure after `git add -A` ran must not leave a tracked runtime change staged (review of #1427)."""

    async def test_failed_unstage_is_rolled_back_before_raising(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write(BASELINE, "{}\n")
        repo.land_on_main("chore(docs): a leaked baseline")
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")

        with _failing_unstage(targeted=1), pytest.raises(RuntimeError, match="unable to write index"):
            await stage_all_except(STASH_EXCLUDED_PATHS, work)

        assert BASELINE not in repo.git("diff", "--cached", "--name-only").splitlines()

    async def test_falls_back_to_a_full_reset_when_the_targeted_one_keeps_failing(self, repo: InvariantRepo) -> None:
        work = repo.dir
        repo.write(BASELINE, "{}\n")
        repo.land_on_main("chore(docs): a leaked baseline")
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")

        with _failing_unstage(targeted=2), pytest.raises(RuntimeError):
            await stage_all_except(STASH_EXCLUDED_PATHS, work)

        assert repo.git("diff", "--cached", "--name-only") == ""

    async def test_a_cleanup_that_also_fails_is_logged_and_the_original_error_raised(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")

        with (
            _failing_unstage(targeted=2, full=True),
            patch.object(untracked_collisions.log, "error") as logged,
            pytest.raises(RuntimeError, match="unable to write index"),
        ):
            await stage_all_except(STASH_EXCLUDED_PATHS, work)

        logged.assert_called_once()
        assert logged.call_args.args[0] == "git.untracked_collisions.index_unsafe"

    @pytest.mark.parametrize("error", [RuntimeError("the probe failed"), OSError("no git")], ids=["probe", "spawn"])
    async def test_a_failed_probe_leaves_no_runtime_path_staged(self, repo: InvariantRepo, error: Exception) -> None:
        repo.write(BASELINE, "{}\n")
        repo.git("add", "-f", BASELINE)

        with (
            patch.object(untracked_collisions, "_probe_exclude_pathspecs", side_effect=error),
            pytest.raises(RuntimeError, match=str(error)),
        ):
            await stage_all_except(STASH_EXCLUDED_PATHS, repo.dir)

        assert repo.git("diff", "--cached", "--name-only") == ""


class TestStagingWithIgnoredRuntimePaths:
    """`git add -A` with an exclude naming an ignored path that exists stages the rest and then exits 1 (#1427).

    Every agent worktree holds `.claude/agent-control/`, which `sova install` ignores, so the commit step failed on
    every developer run after its work was done, and preserving a failed run's partial work failed the same way.
    """

    async def test_commit_never_stages_runtime_state_without_ignore_rules(self, repo: InvariantRepo) -> None:
        """Without any ignore rule, `git add -A` still leaves the database and secret unstaged (#1402)."""
        for runtime_file in (
            ".claude/sova.db",
            ".claude/sova.db-wal",
            ".claude/mcp_secret",
            ".sova/baseline.json",
            # Migration 044's dump of the removed memory tables: never pushed from a target project.
            ".claude/memories-export-20261113T120000000000Z.json",
            ".claude/memories-export-20261113T120000000000Z-1.json",
        ):
            repo.write(runtime_file, "secret\n")
        repo.write(SPEC, "spec\n")
        repo.write("feature.py", "x = 1\n")

        await commit("feat(core): work", cwd=repo.dir)

        assert _committed(repo) == {"feature.py", SPEC}

    async def test_commit_stages_the_work_and_leaves_ignored_runtime_paths_out(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")
        repo.write(SPEC, "spec\n")

        await commit("feat(core): work", cwd=work)

        assert _committed(repo) == {"feature.py", SPEC}
        _assert_runtime_files_untouched(work)

    async def test_commit_leaves_out_runtime_files_that_are_not_ignored(self, repo: InvariantRepo) -> None:
        """A `.gitignore` naming only some runtime paths drops those excludes, but the rest must stay out too."""
        work = repo.dir
        repo.write(".gitignore", ".claude/agent-control/\n.claude/sova.db\n")
        repo.land_on_main("chore(docs): ignore some runtime paths")
        for rel in (
            ".claude/agent-control/handoff.json",
            ".claude/sova.db",
            ".claude/sova.db-wal",
            ".claude/sova.db.settings-stamp",
            ".claude/mcp_secret",
        ):
            repo.write(rel, "live")
        repo.write("feature.py", "x = 1\n")

        await commit("feat(core): work", cwd=work)

        assert _committed(repo) == {"feature.py"}
        assert repo.git("status", "--porcelain", "--untracked-files=all", "--", ".claude/").splitlines() == [
            "?? .claude/mcp_secret",
            "?? .claude/sova.db-wal",
            "?? .claude/sova.db.settings-stamp",
        ]

    async def test_commit_leaves_out_an_ignored_settings_stamp(self, repo: InvariantRepo) -> None:
        """The install rules ignore the database and the stamp alike; the commit must not fail on either (#1522)."""
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write(STAMP, "live")
        repo.write("feature.py", "x = 1\n")

        await commit("feat(core): work", cwd=work)

        assert _committed(repo) == {"feature.py"}
        assert (work / STAMP).read_text(encoding="utf-8") == "live"
        assert repo.git("ls-files", "--", STAMP) == ""
        _assert_runtime_files_untouched(work)

    async def test_commit_leaves_out_a_tracked_runtime_file_under_an_ignored_dir(self, repo: InvariantRepo) -> None:
        """No exclude can keep a leaked, tracked baseline out of `git add -A` once `.sova/` is ignored."""
        work = repo.dir
        repo.write(BASELINE, "{}\n")
        repo.land_on_main("chore(docs): a leaked baseline")
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")

        await commit("feat(core): work", cwd=work)

        assert _committed(repo) == {"feature.py"}
        assert (work / BASELINE).read_text(encoding="utf-8") == "live"
        assert repo.git("status", "--porcelain", "--", BASELINE) == "M .sova/test-baseline.json"

    async def test_commit_fails_when_the_probe_fails_without_naming_an_ignored_path(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")
        head = repo.git("rev-parse", "HEAD")

        with _failing_probe(), pytest.raises(RuntimeError, match="probe failed"):
            await commit("feat(core): work", cwd=work)

        assert repo.git("rev-parse", "HEAD") == head
        assert repo.git("diff", "--cached", "--name-only") == ""

    async def test_preserve_partial_work_reports_a_failed_probe_without_committing(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")
        head = repo.git("rev-parse", "HEAD")

        with _failing_probe():
            assert await preserve_partial_work(work, "sigterm") is False

        assert repo.git("rev-parse", "HEAD") == head
        assert repo.git("diff", "--cached", "--name-only") == ""

    async def test_preserve_partial_work_with_ignored_runtime_paths(self, repo: InvariantRepo) -> None:
        work = repo.dir
        _install_ignore_rules_and_runtime_files(work)
        repo.write("feature.py", "x = 1\n")

        assert await preserve_partial_work(work, "sigterm") is True

        assert _committed(repo) == {"feature.py"}
        _assert_runtime_files_untouched(work)

    async def test_preserve_partial_work_leaves_out_tracked_artifacts_under_an_ignored_dir(
        self, repo: InvariantRepo
    ) -> None:
        """A project that ignores all of `.claude/` but tracks a command: mirror churn is not partial work."""
        work = repo.dir
        repo.write(".claude/commands/develop.md", "v1\n")
        repo.git("add", "-f", ".claude/commands/develop.md")
        repo.write(".gitignore", ".claude/\n")
        repo.land_on_main("chore(docs): ignore .claude")
        repo.write(".claude/commands/develop.md", "mirrored\n")
        repo.write(".claude/agent-control/handoff.json", "{}")
        repo.write("feature.py", "x = 1\n")

        assert await preserve_partial_work(work, "sigterm") is True

        assert _committed(repo) == {"feature.py"}
        assert repo.git("status", "--porcelain", "--", ".claude/") == "M .claude/commands/develop.md"
