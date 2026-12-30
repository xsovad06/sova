"""Tests for the spec code-drift check (#1420): base-commit stamp, path extraction, git comparison."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.spec_utils import (
    SpecDrift,
    SpecDriftResult,
    check_spec_code_drift,
    compute_base_commit,
    spec_drift_caveat,
)
from sova.core.steps.develop import _read_approved_spec, _spec_drift_caveat
from sova.core.steps.spec import _stamp_issue_revision
from tests.conftest import page_source

_UNKNOWN_SHA = "a" * 40


@pytest.fixture(autouse=True)
def _no_active_agent_on_the_issue():
    """/revise peeks at the process-wide agent registry, which an earlier test's agent can still occupy."""
    from unittest.mock import AsyncMock, patch

    from sova.runs import lifecycle as agent_lifecycle

    with patch.object(agent_lifecycle, "issue_conflict", new=AsyncMock(return_value=None)):
        yield


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit(repo: Path, files: dict[str, str | None]) -> str:
    """Write (or delete, for None) *files*, commit, point origin/main at the commit, return its SHA."""
    for name, content in files.items():
        path = repo / name
        if content is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "change")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", sha)
    return sha


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-b", "main")
    _commit(tmp_path, {"sova/core/a.py": "a\n", "docs/x.md": "x\n", "README.md": "r\n"})
    return tmp_path


def _spec(sha: str | None, body: str) -> str:
    stamp = f"**Base commit**: {sha}\n" if sha is not None else ""
    return f"# Spec: T\n\n**Status**: draft\n{stamp}\n## Solution\n{body}\n"


class TestCheckSpecDrift:
    def test_current_when_base_has_not_moved(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        result = check_spec_code_drift(_spec(sha, "Edit `sova/core/a.py`."), repo, "main")
        assert result == SpecDriftResult(SpecDrift.CURRENT)

    def test_drifted_lists_only_touched_named_files(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n", "other.py": "o\n"})
        result = check_spec_code_drift(_spec(sha, "Edit `sova/core/a.py:3` and `docs/x.md`."), repo, "main")
        assert result == SpecDriftResult(SpecDrift.DRIFTED, ("sova/core/a.py",))

    @pytest.mark.parametrize(
        ("named", "drifted"),
        [("`sova/core/`", True), ("`sova/core`", False), ("`sova/`", True), ("`sova/utils/`", False)],
    )
    def test_directory_prefix_needs_trailing_slash(self, repo: Path, named: str, drifted: bool) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        status = check_spec_code_drift(_spec(sha, named), repo, "main").status
        assert status is (SpecDrift.DRIFTED if drifted else SpecDrift.CURRENT)

    def test_unverifiable_without_remote_ref(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        assert check_spec_code_drift(_spec(sha, "`sova/core/a.py`"), repo, "develop").status is SpecDrift.UNVERIFIABLE

    def test_unverifiable_when_git_cannot_run(self, tmp_path: Path) -> None:
        text = _spec(_UNKNOWN_SHA, "`sova/core/a.py`")
        assert check_spec_code_drift(text, tmp_path / "missing", "main").status is SpecDrift.UNVERIFIABLE

    def test_never_raises(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        with patch("sova.core.spec_utils.extract_spec_paths", side_effect=RuntimeError("boom")):
            assert check_spec_code_drift(_spec(sha, "`a.py`"), repo, "main").status is SpecDrift.UNVERIFIABLE


class TestSpecDriftCaveat:
    def test_empty_unless_drifted(self) -> None:
        assert spec_drift_caveat(SpecDriftResult(SpecDrift.CURRENT)) == ""
        assert spec_drift_caveat(SpecDriftResult(SpecDrift.UNVERIFIABLE)) == ""

    def test_lists_files_and_caps_the_list(self) -> None:
        files = tuple(f"f{i:02d}.py" for i in range(13))
        caveat = spec_drift_caveat(SpecDriftResult(SpecDrift.DRIFTED, files))
        assert "f09.py" in caveat
        assert "f10.py" not in caveat
        assert "(and 3 more)" in caveat


class TestStamp:
    def test_omitted_without_base_commit(self) -> None:
        assert "Base commit" not in _stamp_issue_revision("# Spec: T\n\n## Solution\nx\n", "T", "B", None)


class TestStampEchoedLines:
    _ECHOED = (
        "# Spec: T\n\n**Status**: draft\n**Complexity**: simple\n"
        f"**Issue revision**: oldoldoldold\n**Base commit**: {_UNKNOWN_SHA}\n\n## Solution\nx\n"
    )

    def test_echoed_stamp_is_replaced_by_the_new_base_commit(self) -> None:
        new_sha = "b" * 40
        stamped = _stamp_issue_revision(self._ECHOED, "T", "B", new_sha)
        assert stamped.count("**Base commit**") == 1
        assert f"**Base commit**: {new_sha}" in stamped
        assert _UNKNOWN_SHA not in stamped


class TestSpecStepStampsFromWorkingDir:
    def test_a_checkout_behind_origin_logs_a_warning(self, repo: Path) -> None:
        old = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        _git(repo, "checkout", "--detach", old)
        with patch("sova.core.spec_utils.log") as log:
            assert compute_base_commit(repo, "main") == old
        assert log.warning.call_args.args[0] == "spec.base_commit_behind_origin"

    def test_a_synced_checkout_logs_nothing(self, repo: Path) -> None:
        with patch("sova.core.spec_utils.log") as log:
            assert compute_base_commit(repo, "main") == _git(repo, "rev-parse", "HEAD")
        log.warning.assert_not_called()


class TestReadApprovedSpecFailure:
    def test_non_oserror_failure_is_swallowed_and_logged_at_warning(self, repo: Path) -> None:
        ctx = ExecutionContext(
            project_dir=repo, config=ProjectConfig(), adapter=MagicMock(), issue_number="42", role="developer"
        )
        with (
            patch("sova.core.spec_utils.read_spec", side_effect=KeyError("boom")),
            patch("sova.core.steps.develop.log") as log,
        ):
            assert _read_approved_spec(ctx) is None
        log.warning.assert_called_once()
        assert log.warning.call_args.args[0] == "step.develop.spec_load_failed"


class TestDevelopDriftCaveat:
    def _ctx(self, repo: Path) -> ExecutionContext:
        return ExecutionContext(
            project_dir=repo,
            config=ProjectConfig(),
            adapter=MagicMock(),
            issue_number="42",
            role="developer",
        )

    def _write_spec(self, repo: Path, sha: str, status: str = "approved") -> None:
        specs = repo / ".claude" / "specs"
        specs.mkdir(parents=True, exist_ok=True)
        text = _spec(sha, "Edit `sova/core/a.py`.").replace("draft", status)
        (specs / "42-t.md").write_text(text, encoding="utf-8")

    async def test_drift_returns_caveat_and_emits_one_warning_event_per_call(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        self._write_spec(repo, sha)
        _commit(repo, {"sova/core/a.py": "a2\n"})
        with patch("sova.work.feed.emit_safe") as emit:
            ctx = self._ctx(repo)
            first = await _spec_drift_caveat(ctx, _read_approved_spec(ctx))
            second = await _spec_drift_caveat(ctx, _read_approved_spec(ctx))
        assert "sova/core/a.py" in first
        assert first == second
        assert emit.call_count == 2
        assert emit.call_args.kwargs["metadata"]["drifted_files"] == ["sova/core/a.py"]

    async def test_no_drift_is_silent(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        self._write_spec(repo, sha)
        with patch("sova.work.feed.emit_safe") as emit:
            ctx = self._ctx(repo)
            assert await _spec_drift_caveat(ctx, _read_approved_spec(ctx)) == ""
        emit.assert_not_called()

    async def test_unapproved_spec_is_not_checked(self, repo: Path) -> None:
        sha = _git(repo, "rev-parse", "HEAD")
        self._write_spec(repo, sha, "draft")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        with patch("sova.work.feed.emit_safe") as emit:
            ctx = self._ctx(repo)
            assert await _spec_drift_caveat(ctx, _read_approved_spec(ctx)) == ""
        emit.assert_not_called()

    async def test_unexpected_failure_is_swallowed_so_develop_still_runs(self, repo: Path) -> None:
        ctx = self._ctx(repo)
        spec = {"status": "approved", "raw_content": _spec(_UNKNOWN_SHA, "`a.py`")}
        with patch("sova.core.spec_utils.check_spec_code_drift", side_effect=RuntimeError("boom")):
            assert await _spec_drift_caveat(ctx, spec) == ""


class TestSpecDriftService:
    async def test_reports_drift_for_the_project_checkout(self, repo: Path) -> None:
        from sova.dashboard.services.spec_service import spec_drift

        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        result = await spec_drift(_spec(sha, "`sova/core/a.py`"), project_dir=repo)
        assert result == {"status": "drifted", "files": ["sova/core/a.py"]}

    async def test_pr_run_older_than_the_spec_does_not_hide_drift(self, repo: Path) -> None:
        """A PR closed unmerged before a re-research consumed an older spec: the new spec still warns."""
        import os
        from datetime import datetime, timedelta, timezone

        from sova.dashboard.services.spec_service import spec_drift
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        text = _spec(sha, "`sova/core/a.py`").replace("draft", "approved")
        spec_dir = repo / ".claude" / "specs"
        spec_dir.mkdir(parents=True)
        spec_file = spec_dir / "42-spec.md"
        spec_file.write_text(text, encoding="utf-8")
        now = datetime.now(timezone.utc)
        async with await get_session(project_dir=repo) as session:
            session.add(
                TaskRun(
                    issue_number="42", role="developer", status="done", pr_number=7, started_at=now - timedelta(hours=2)
                )
            )
            await session.commit()
        os.utime(spec_file, (now.timestamp(), now.timestamp()))
        with patch("sova.dashboard.services.spec_service.find_spec_file", return_value=spec_file):
            assert (await spec_drift(text, "approved", repo, "42"))["status"] == "drifted"
            # A PR run started after the spec was written did consume it.
            os.utime(spec_file, (now.timestamp() - 7200 * 2, now.timestamp() - 7200 * 2))
            assert (await spec_drift(text, "approved", repo, "42"))["status"] == "unverifiable"

    async def test_spec_with_an_active_developer_run_is_not_checked(self, repo: Path) -> None:
        from sova.dashboard.services.spec_service import spec_drift
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        async with await get_session(project_dir=repo) as session:
            session.add(TaskRun(issue_number="42", role="developer", status="running"))
            session.add(TaskRun(issue_number="43", role="developer", status="failed"))
            await session.commit()
        text = _spec(sha, "`sova/core/a.py`")
        assert (await spec_drift(text, "approved", repo, "42"))["status"] == "unverifiable"
        # A failed run with no PR has not consumed the spec: the warning stays.
        assert (await spec_drift(text, "approved", repo, "43"))["status"] == "drifted"

    async def test_run_lookup_failure_is_unverifiable_not_checked(self, repo: Path) -> None:
        from sqlalchemy.exc import OperationalError

        from sova.dashboard.services.spec_service import spec_drift

        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        with patch(
            "sova.dashboard.services.spec_service.get_session", side_effect=OperationalError("s", {}, Exception("db"))
        ):
            result = await spec_drift(_spec(sha, "`sova/core/a.py`"), "approved", repo, "42")
        assert result == {"status": "unverifiable", "files": []}

    async def test_implemented_spec_is_not_checked(self, repo: Path) -> None:
        from sova.dashboard.services.spec_service import spec_drift

        sha = _git(repo, "rev-parse", "HEAD")
        _commit(repo, {"sova/core/a.py": "a2\n"})
        text = _spec(sha, "`sova/core/a.py`") + "\n## Implementation Notes\nDone.\n"
        assert await spec_drift(text, "approved", repo) == {"status": "unverifiable", "files": []}

    async def test_config_failure_is_unverifiable_not_current(self, repo: Path) -> None:
        from sova.dashboard.services.spec_service import spec_drift

        with patch("sova.dashboard.services.spec_service.load_config", side_effect=ValueError("bad config")):
            result = await spec_drift(_spec(_UNKNOWN_SHA, "`a.py`"), project_dir=repo)
        assert result == {"status": "unverifiable", "files": []}


class TestSpecPageDriftWiring:
    """The spec page: the warning and the Re-research button are keyed on a drifted status."""

    @pytest.fixture
    def html(self) -> str:
        return page_source("spec")

    def test_drift_section_hidden_by_default_and_rendered_from_the_api_payload(self, html: str) -> None:
        assert 'id="drift-section"' in html
        assert 'id="drift-section" class="' in html and " hidden" in html.split('id="drift-section"', 1)[1][:200]
        assert "renderDrift(data.drift)" in html

    def test_render_drift_shows_only_when_status_is_drifted(self, html: str) -> None:
        body = html.split("function renderDrift(drift)", 1)[1].split("function renderSpec", 1)[0]
        assert "drift.status === 'drifted'" in body
        assert "classList.add('hidden')" in body
