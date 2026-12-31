"""Tests for sova.core.check_cache: pipeline-scoped reuse of a full check run."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from sova.commands.catalog import get_canonical_dir
from sova.core import check_cache
from sova.core.check_cache import (
    PIPELINE_STAGE_ENV_KEY,
    clear_marker,
    has_recorded_pass,
    record_result,
    seed_outputs,
    should_skip,
    snapshot_untracked,
    worktree_path_states,
)
from sova.utils.shell import ShellResult, run
from tests.process_fakes import copy_git_template

CHECK_CMD = "make check"


def _build_repo(root: Path, env: Mapping[str, str]) -> None:
    def git(*args: str) -> None:
        subprocess.run(("git", *args), cwd=root, check=True, capture_output=True, env=dict(env))

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    git("config", "commit.gpgsign", "false")
    (root / "file.txt").write_text("initial")
    git("add", "file.txt")
    git("commit", "-m", "initial")


async def _init_repo(tmp_path: Path) -> None:
    """Give ``tmp_path`` its own copy of a repository with ``file.txt`` committed under a local identity.

    The repository is built once per xdist worker (six git calls) and copied per test (one).
    """
    copy_git_template(_build_repo, tmp_path)


class TestShouldSkip:
    async def test_false_outside_pipeline_even_with_matching_marker(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await record_result(tmp_path, CHECK_CMD, passed=True)
        monkeypatch.delenv(PIPELINE_STAGE_ENV_KEY, raising=False)

        assert await should_skip(tmp_path, CHECK_CMD) is False

    async def test_false_with_no_marker(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        assert await should_skip(tmp_path, CHECK_CMD) is False

    async def test_true_when_only_the_marker_itself_was_written(self, tmp_path: Path, monkeypatch) -> None:
        """Recording the marker creates an untracked file inside the worktree, which
        must not invalidate the hash it was just recorded under (this fixture repo has
        no .gitignore, so nothing else excludes it)."""
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await record_result(tmp_path, CHECK_CMD, passed=True)

        assert await should_skip(tmp_path, CHECK_CMD) is True

    async def test_false_when_git_cannot_report_state(self, tmp_path: Path, monkeypatch) -> None:
        """An unhashable worktree must not read as "the state matches": a hash built
        from a failed git call's empty output can collide with another worktree's."""
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        marker_path = tmp_path / ".claude" / "agent-control" / "check-state.json"
        marker_path.parent.mkdir(parents=True)
        marker_path.write_text(json.dumps({"hash": "deadbeef", "passed": True}), encoding="utf-8")

        assert await should_skip(tmp_path, CHECK_CMD) is False


class TestRecordResult:
    async def test_returns_false_and_writes_nothing_outside_a_git_repo(self, tmp_path: Path) -> None:
        """Recording is advisory: an unhashable worktree costs a later call site its
        reuse and nothing else, so no marker is written and nothing is raised."""
        assert await record_result(tmp_path, CHECK_CMD, passed=True) is False
        assert not (tmp_path / ".claude" / "agent-control" / "check-state.json").exists()

    async def test_overwrites_existing_marker(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)

        await record_result(tmp_path, CHECK_CMD, passed=False)
        await record_result(tmp_path, CHECK_CMD, passed=True)

        marker_path = tmp_path / ".claude" / "agent-control" / "check-state.json"
        payload = json.loads(marker_path.read_text())
        assert payload["passed"] is True

    async def test_a_full_pass_survives_a_burst_of_later_fast_records(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        await record_result(tmp_path, CHECK_CMD, passed=True)

        for i in range(check_cache.EARLIER_RECORDS_KEPT):
            await record_result(tmp_path, f"fast-{i}", passed=True)

        assert await has_recorded_pass(tmp_path, CHECK_CMD) is True


class TestClearMarker:
    def test_noop_when_no_marker(self, tmp_path: Path) -> None:
        with capture_logs() as logs:
            clear_marker(tmp_path)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == []
        assert list(tmp_path.iterdir()) == []


class TestHashFailureModes:
    """Every git call feeding the state hash must fail closed (see _compute_hash)."""

    @staticmethod
    def _failing_run(failing_argv: tuple[str, ...], **overrides):
        """Wrap the real shell runner, failing only the call starting with failing_argv."""
        real_run = check_cache.run

        async def fake_run(*args: str, **kwargs):
            if args[: len(failing_argv)] == failing_argv:
                return ShellResult(returncode=1, stdout=overrides.get("stdout", ""), stderr="boom")
            return await real_run(*args, **kwargs)

        return fake_run

    async def test_false_when_untracked_listing_fails(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await record_result(tmp_path, CHECK_CMD, passed=True)
        monkeypatch.setattr(check_cache, "run", self._failing_run(("git", "ls-files")))

        assert await should_skip(tmp_path, CHECK_CMD) is False

    async def test_false_when_untracked_hashing_fails(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        (tmp_path / "new.txt").write_text("untracked")
        await record_result(tmp_path, CHECK_CMD, passed=True)
        monkeypatch.setattr(check_cache, "run", self._failing_run(("git", "hash-object")))

        assert await should_skip(tmp_path, CHECK_CMD) is False

    async def test_false_when_worktree_diff_fails(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await record_result(tmp_path, CHECK_CMD, passed=True)
        monkeypatch.setattr(check_cache, "run", self._failing_run(("git", "diff")))

        assert await should_skip(tmp_path, CHECK_CMD) is False

    @pytest.mark.parametrize(
        "failing_argv",
        [
            pytest.param(("git", "rev-parse", "HEAD"), id="base"),
            pytest.param(("git", "rev-parse", "--show-toplevel"), id="top-level"),
            pytest.param(("git", "ls-files"), id="untracked"),
        ],
    )
    async def test_path_states_are_unknown_when_git_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_argv: tuple[str, ...]
    ) -> None:
        await _init_repo(tmp_path)
        assert await worktree_path_states(tmp_path) == {}
        monkeypatch.setattr(check_cache, "run", self._failing_run(failing_argv))

        assert await worktree_path_states(tmp_path) is None

    async def test_an_unreadable_path_does_not_hide_the_others(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        nested = tmp_path / "nested"
        nested.mkdir()
        await run("git", "init", "-q", cwd=nested)
        (tmp_path / "new.md").write_text("new\n", encoding="utf-8")
        locked = tmp_path / "locked.md"
        locked.write_text("secret\n", encoding="utf-8")
        locked.chmod(0)

        states = await worktree_path_states(tmp_path)

        assert states is not None
        assert states["nested/"] == check_cache.UNREADABLE
        assert states["new.md"] != check_cache.UNREADABLE
        if os.geteuid() != 0:  # root reads a mode 000 file
            assert states["locked.md"] == check_cache.UNREADABLE


class TestMarkerReadFailureModes:
    async def test_false_when_marker_is_not_valid_json(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        marker_path = tmp_path / ".claude" / "agent-control" / "check-state.json"
        marker_path.parent.mkdir(parents=True)
        marker_path.write_text("{not json", encoding="utf-8")

        assert await should_skip(tmp_path, CHECK_CMD) is False


class TestRecordResultWriteFailure:
    async def test_returns_false_when_marker_path_is_unwritable(self, tmp_path: Path) -> None:
        """Recording is advisory: an unwritable marker path costs a later call site
        its reuse, and must not raise into the check command that chained it."""
        await _init_repo(tmp_path)
        (tmp_path / ".claude").write_text("a file where the directory should be", encoding="utf-8")

        assert await record_result(tmp_path, CHECK_CMD, passed=True) is False


class TestClearMarkerFailure:
    def test_swallows_an_unlink_error(self, tmp_path: Path, monkeypatch) -> None:
        """Both call sites are pipeline steps whose own job must not fail because an
        advisory marker could not be deleted."""

        def boom(self, missing_ok: bool = False) -> None:
            raise OSError("permission denied")

        monkeypatch.setattr(Path, "unlink", boom)

        with capture_logs() as logs:
            clear_marker(tmp_path)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["check_cache.clear_failed"]


class TestPathStates:
    """Every changed or untracked path gets an explicit state: a file, a link, a repository, or absent."""

    async def _hit_after(self, tmp_path: Path, monkeypatch, mutate) -> bool:
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        assert await record_result(tmp_path, CHECK_CMD, passed=True) is True
        mutate()
        return await should_skip(tmp_path, CHECK_CMD)

    async def test_a_symlink_to_a_directory_still_hashes_and_is_reused(self, tmp_path: Path, monkeypatch) -> None:
        """hash-object follows a link and fails on a directory, which would disable reuse for the worktree."""
        await _init_repo(tmp_path)
        (tmp_path / "pkg").mkdir()
        (tmp_path / "venv-link").symlink_to("pkg")

        assert await self._hit_after(tmp_path, monkeypatch, lambda: None) is True


class TestCheckOutputsAreNotContent:
    """A check's own untracked outputs must not make a later hash differ from the recorded one."""

    async def test_the_pending_note_is_single_use(self, tmp_path: Path, monkeypatch) -> None:
        """A record without its own should-skip must not inherit an old note and exclude an agent's new file."""
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await should_skip(tmp_path, CHECK_CMD)
        await record_result(tmp_path, CHECK_CMD, passed=True)
        (tmp_path / "agent_file.py").write_text("v1")
        await record_result(tmp_path, CHECK_CMD, passed=True)

        (tmp_path / "agent_file.py").write_text("v2")

        assert await should_skip(tmp_path, CHECK_CMD) is False

    async def test_a_note_for_another_command_is_ignored(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        await should_skip(tmp_path, "make other")
        (tmp_path / "coverage.xml").write_text("1")
        await record_result(tmp_path, CHECK_CMD, passed=True)

        (tmp_path / "coverage.xml").write_text("2")

        assert await should_skip(tmp_path, CHECK_CMD) is False


class TestPendingNoteBinding:
    """The pending note describes one run: it is dropped once the tracked state moved on."""

    async def test_a_note_from_a_failed_run_is_not_used_after_a_code_fix(self, tmp_path: Path, monkeypatch) -> None:
        """should-skip misses, the check fails (no record), the agent fixes code and re-runs the chain alone."""
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        assert await should_skip(tmp_path, CHECK_CMD) is False
        (tmp_path / "file.txt").write_text("fixed")  # the code fix to a tracked file
        (tmp_path / "agent_new.py").write_text("v1")  # and a new source file
        await record_result(tmp_path, CHECK_CMD, passed=True)

        (tmp_path / "agent_new.py").write_text("v2")

        assert await should_skip(tmp_path, CHECK_CMD) is False, "the stale note must not exclude agent_new.py"

    async def test_should_skip_drops_an_older_note(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        assert await should_skip(tmp_path, CHECK_CMD) is False
        pending = tmp_path / ".claude" / "agent-control" / check_cache.PENDING_FILENAME
        assert pending.exists()
        await record_result(tmp_path, CHECK_CMD, passed=True, use_pending=False)  # leaves the note in place
        assert pending.exists()

        assert await should_skip(tmp_path, CHECK_CMD) is True

        assert not pending.exists()

    async def test_a_note_still_applies_while_the_tracked_state_is_unchanged(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        assert await should_skip(tmp_path, CHECK_CMD) is False
        (tmp_path / "coverage.xml").write_text("1")
        await record_result(tmp_path, CHECK_CMD, passed=True)
        (tmp_path / "coverage.xml").write_text("2")

        assert await should_skip(tmp_path, CHECK_CMD) is True


class TestDirtyNestedRepository:
    async def test_a_new_file_in_a_nested_repository_is_a_miss(self, tmp_path: Path, monkeypatch) -> None:
        await _init_repo(tmp_path)
        nested = tmp_path / "vendor"
        nested.mkdir()
        await _init_repo(nested)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        assert await record_result(tmp_path, CHECK_CMD, passed=True, use_pending=False) is True

        (nested / "new.py").write_text("x")

        assert await should_skip(tmp_path, CHECK_CMD) is False


class TestLatestRecordWins:
    async def test_a_failure_supersedes_an_earlier_pass_recorded_with_other_exclusions(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        before = await snapshot_untracked(tmp_path)
        (tmp_path / "coverage.xml").write_text("1")
        await record_result(tmp_path, CHECK_CMD, passed=True, pre_untracked=before, use_pending=False)

        # Same content and command, but no snapshot: a different exclusion set, hence a different hash.
        await record_result(tmp_path, CHECK_CMD, passed=False, use_pending=False)

        assert await has_recorded_pass(tmp_path, CHECK_CMD) is False


class TestSeededOutputs:
    """An output the baseline run left predates every record, yet it is still a check output."""

    async def test_an_output_left_by_the_baseline_run_stays_out_of_every_key(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        out = tmp_path / "coverage.xml"
        before = await snapshot_untracked(tmp_path)
        out.write_text("<c ts='0'/>")  # the baseline test run
        assert await seed_outputs(tmp_path, before) is True

        before = await snapshot_untracked(tmp_path)
        out.write_text("<c ts='1'/>")
        await record_result(tmp_path, "make ci-fast", passed=True, pre_untracked=before, use_pending=False)
        before = await snapshot_untracked(tmp_path)
        out.write_text("<c ts='2'/>")
        await record_result(tmp_path, CHECK_CMD, passed=True, pre_untracked=before, use_pending=False)
        out.write_text("<c ts='3'/>")  # simplify's fast check rewrites it again

        assert await has_recorded_pass(tmp_path, CHECK_CMD) is True

    async def test_a_seed_is_kept_across_records_and_holds_no_record_itself(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)
        before = await snapshot_untracked(tmp_path)
        (tmp_path / "coverage.xml").write_text("0")
        await seed_outputs(tmp_path, before)

        assert await has_recorded_pass(tmp_path, CHECK_CMD) is False
        await record_result(tmp_path, CHECK_CMD, passed=True, pre_untracked=await snapshot_untracked(tmp_path))

        payload = json.loads((tmp_path / ".claude" / "agent-control" / "check-state.json").read_text())
        assert payload["seeded"] == ["coverage.xml"]
        assert payload["earlier"] == []

    async def test_nothing_is_seeded_without_a_snapshot_or_a_new_path(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)

        assert await seed_outputs(tmp_path, None) is False
        assert await seed_outputs(tmp_path, await snapshot_untracked(tmp_path)) is False
        assert not (tmp_path / ".claude" / "agent-control" / "check-state.json").exists()


class TestCanonicalCommandCallSites:
    """The reuse contract lives in markdown, so the markdown is what has to hold it."""

    # The agent-facing commands run the configured fast check; pr.md keeps the full one.
    CALL_SITES = {
        "develop": "fast_check_cmd",
        "simplify": "fast_check_cmd",
        "review": "fast_check_cmd",
        "address-pr": "fast_check_cmd",
        "pr": "check_cmd",
    }
    GUARDED_BLOCK = (
        "if sova checks should-skip {{ %s_q }}; then",
        "{{ %s }} && { sova checks record {{ %s_q }} --passed || true; }",
    )

    @staticmethod
    def _body(name: str) -> str:
        return (get_canonical_dir() / f"{name}.md").read_text(encoding="utf-8")

    def test_every_full_check_call_site_is_guarded(self) -> None:
        for name, var in self.CALL_SITES.items():
            body = self._body(name)
            for fragment in self.GUARDED_BLOCK:
                fragment = fragment.replace("%s", var)
                assert fragment in body, f"{name}.md must run its check through the reuse guard"
