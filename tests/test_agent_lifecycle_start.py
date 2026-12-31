"""agent_lifecycle start_agent and start_command: duplicate prevention, worktree resolution, gates.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs

from sova.adapters.base import Task
from sova.adapters.github import _ISSUE_FIELDS, GitHubAdapter
from sova.config.loader import load_config
from sova.config.models import ProjectConfig
from sova.dashboard.services.work_service import get_work_detail, get_work_history
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.db.session import get_session as real_get_session
from sova.git import pr
from sova.git.artifact_exclusions import STASH_EXCLUDED_PATHS, exclude_pathspecs, unstage_command
from sova.git.branch import sync_branch
from sova.git.merge import handle_merged_pr_issues
from sova.git.pr import find_pr_for_issue_checked
from sova.ipc.codex_runtime import CodexRuntime
from sova.llm import keyring_store
from sova.roles.dispatcher import BUILTIN_ROLE_NAMES
from sova.runs import db as agent_db
from sova.runs import lifecycle as agent_lifecycle
from sova.runs.context import _locate_issue_worktree, _resolve_issue_worktree, command_args_error
from sova.runs.handoff_store import build_action_command
from sova.runs.lifecycle import _LaunchPlan, _recover_last_pr_number, start_agent, start_command
from sova.runs.pool import ProjectAgents
from sova.runs.resource import cancel_background_tasks
from sova.runs.validation import UNKNOWN_ROLE, _check_issue_conflict
from sova.supervisor import github_quota
from sova.supervisor.gates.human_involvement import check_human_involvement_gate
from sova.utils import agent_leases
from tests.process_fakes import FakeAgentProcess, FakeAgentRuntime, FakeGh, add_issue_worktree, git

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows", "no_launch_gh")


# ---------------------------------------------------------------------------
# Control Service: duplicate agent prevention
# ---------------------------------------------------------------------------


@pytest.fixture
def direct_spawn(fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """``spawn_direct()``, the ``sova run`` child of a pipeline role, answered with ``fake_runtime``'s processes.

    Returns the recorded calls. Each process stays alive until the test or ``fake_runtime``'s teardown finishes it.
    """
    calls: list[dict] = []

    async def spawn(cmd_parts: list[str], cwd: str | Path, **kwargs: object) -> FakeAgentProcess:
        calls.append({"cmd_parts": list(cmd_parts), "cwd": Path(cwd), **kwargs})
        process = FakeAgentProcess(pid=fake_runtime.pid)
        fake_runtime.processes.append(process)
        return process

    monkeypatch.setattr(agent_lifecycle, "spawn_direct", spawn)
    return calls


# The issues the researched_on_github classes start.
_RESEARCHED_ISSUES = ("73", "74", "80", "99", "100")


def _issue_read(number: str, *labels: str) -> dict:
    """A ``gh issue view --json`` answer with every field the GitHub adapter's issue read asks for."""
    return {
        "number": int(number),
        "title": f"Issue {number}",
        "body": "",
        "state": "OPEN",
        "labels": [{"name": label} for label in labels],
        "assignees": [],
        "author": {"login": ""},
        "milestone": None,
        "url": f"https://github.com/owner/repo/issues/{number}",
        "createdAt": "2026-01-01T00:00:00Z",
    }


@pytest.fixture
def researched_on_github(launch_read_through_gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    """The issues these tests start read as researched on GitHub ``owner/repo``, whose ``gh`` is ``fake_gh``.

    Only the launch read (every issue field) is scripted here, so a test still scripts the transition's label read.
    """
    monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
    for number in _RESEARCHED_ISSUES:
        launch_read_through_gh.respond_json(
            f"view {number} --repo", f"--json {_ISSUE_FIELDS}", payload=_issue_read(number, "agent:researched")
        )
    return launch_read_through_gh


async def _task_run(run_id: int) -> TaskRun:
    async with await get_session() as session:
        run = await session.get(TaskRun, run_id)
    assert run is not None, f"no TaskRun row {run_id}"
    return run


async def _transitions_settled() -> None:
    """Await the start's background move of the issue to in progress, leaving the agent's own tasks running."""
    pending = [t for t in agent_lifecycle._background_tasks if "_transition_to_in_progress" in repr(t.get_coro())]
    await asyncio.gather(*pending)


@pytest.mark.usefixtures("researched_on_github")
class TestStartAgentRecordsTheRun:
    """``start_agent()`` against a real project, git repository and database, faking only the agent and ``gh``."""

    async def test_a_start_records_a_running_run_with_its_pid_and_moves_the_issue(
        self, project_agents: ProjectAgents, direct_spawn: list[dict], fake_gh: FakeGh
    ) -> None:
        fake_gh.respond_json("issue", "view", "74", payload={"labels": [{"name": "agent:researched"}]})
        fake_gh.respond("api", "repos/owner/repo/issues/74", "--method PATCH", stdout="{}")

        result = await start_agent("74", role="developer")
        await _transitions_settled()

        assert result["status"] == "started"
        run = await _task_run(result["run_id"])
        assert (run.issue_number, run.role, run.status, run.pid) == ("74", "developer", "running", 9999)
        cmd_parts = direct_spawn[-1]["cmd_parts"]
        assert cmd_parts[cmd_parts.index("--run-id") + 1] == str(result["run_id"])
        assert cmd_parts[cmd_parts.index("--role") + 1] == "developer"
        assert project_agents.agents[result["run_id"]].issue == "74"
        assert fake_gh.called_with("api", "repos/owner/repo/issues/74", "--method", "PATCH")
        [patch_body] = fake_gh.inputs("repos/owner/repo/issues/74", "PATCH")
        assert json.loads(patch_body) == {"labels": ["agent:in-progress"]}

    async def test_a_second_start_for_the_same_issue_is_refused(
        self, project_agents: ProjectAgents, direct_spawn: list[dict]
    ) -> None:
        first = await start_agent("73", role="developer")
        second = await start_agent("73", role="developer")
        other = await start_agent("74", role="developer")

        assert "already has an active agent" in second["error"]
        assert second["existing_run_id"] == first["run_id"]
        assert other["status"] == "started"
        async with await get_session() as session:
            rows = (await session.execute(select(TaskRun.issue_number).order_by(TaskRun.id))).scalars().all()
        assert rows == ["73", "74"]
        assert len(direct_spawn) == 2


def _script_pr(fake_gh: FakeGh, pr: int, *, branch: str, closes: int | None = None) -> None:
    """GitHub answers every ``gh pr view <pr>`` with the PR's head branch and, when given, the one issue it closes."""
    fake_gh.respond_json(
        "pr",
        "view",
        str(pr),
        payload={
            "headRefName": branch,
            "title": "Change",
            "body": f"Closes #{closes}" if closes else "",
            "closingIssuesReferences": [{"number": closes}] if closes else [],
        },
    )


async def _only_task_run() -> TaskRun:
    async with await get_session() as session:
        runs = (await session.execute(select(TaskRun))).scalars().all()
    assert len(runs) == 1, f"expected one TaskRun row, found {len(runs)}"
    return runs[0]


async def _task_run_count() -> int:
    async with await get_session() as session:
        return await session.scalar(select(func.count()).select_from(TaskRun))


@pytest.mark.usefixtures("researched_on_github")
class TestDuplicateAgentPrevention:
    async def test_a_cancellation_after_the_spawn_still_records_the_childs_pid(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancelled start must not leave a running child with no pid, or an approval restores its button (#1663).

        The cancel arrives while the child is being spawned, so it is delivered at the start's next await: the pid
        write.
        """

        async def spawn_then_cancel(cmd_parts: list[str], cwd: str | Path, **kwargs: object) -> FakeAgentProcess:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            process = FakeAgentProcess(pid=12345)
            fake_runtime.processes.append(process)
            return process

        monkeypatch.setattr(agent_lifecycle, "spawn_direct", spawn_then_cancel)

        start = asyncio.ensure_future(start_agent("99", role="developer"))
        with pytest.raises(asyncio.CancelledError):
            await start

        run = await _only_task_run()
        assert (run.issue_number, run.status, run.pid) == ("99", "running", 12345)

    async def test_a_command_run_does_not_start_lean_or_sandboxed(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only a pipeline step does: a dashboard command keeps skills and tools, and follows the project's setting."""
        monkeypatch.setenv("SOVA_AGENT_INHERIT_MCP_SERVERS", "true")
        monkeypatch.setenv("SOVA_AGENT_SANDBOX", "true")

        await start_command("find-task", {})

        assert not fake_runtime.last_spawn.get("pipeline_step", False)
        assert not fake_runtime.last_spawn.get("sandboxable", False)
        assert fake_runtime.last_spawn["config"].agent.inherit_mcp_servers is True

    @pytest.mark.parametrize(
        ("role", "repo_context_agent", "extra_env"),
        [
            # CODEX_API_KEY is scrubbed from every spawned agent's environment by default (SCRUBBED_VARS), so the
            # reviewer's optional Codex repo-context sub-call can only ever see it if it is re-admitted at the
            # reviewer's own spawn boundary, and only when that sub-call is enabled via review.repo_context_agent.
            pytest.param("reviewer", True, {"CODEX_API_KEY": "codex-secret"}, id="reviewer-with-repo-context"),
            # review.repo_context_agent defaults off, so the common configuration must not export CODEX_API_KEY into
            # the reviewer's process (and everything it spawns) at all, even though the server's environment has it.
            pytest.param("reviewer", False, None, id="reviewer-repo-context-off"),
            # Even with the feature enabled, only the reviewer role's spawn gets the key: it is read solely by
            # ReviewerRole._gather_repo_context().
            pytest.param("developer", True, None, id="developer-never"),
        ],
    )
    async def test_codex_api_key_reaches_only_a_repo_context_reviewer(
        self,
        project_agents: ProjectAgents,
        direct_spawn: list[dict],
        monkeypatch: pytest.MonkeyPatch,
        role: str,
        repo_context_agent: bool,
        extra_env: dict | None,
    ) -> None:
        monkeypatch.setenv("CODEX_API_KEY", "codex-secret")
        monkeypatch.setenv("SOVA_REVIEW_REPO_CONTEXT_AGENT", "true" if repo_context_agent else "false")

        result = await start_agent("99", role=role)
        await _transitions_settled()

        assert result["status"] == "started"
        assert direct_spawn[-1]["extra_env"] == extra_env

    async def test_start_agent_cleans_up_on_spawn_failure(
        self, project_agents: ProjectAgents, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If process spawn fails, the pre-created TaskRun should be marked failed."""

        async def failing_spawn(cmd_parts: list[str], cwd: str | Path, **kwargs: object) -> FakeAgentProcess:
            raise OSError("spawn failed")

        monkeypatch.setattr(agent_lifecycle, "spawn_direct", failing_spawn)

        result = await start_agent("100")

        assert result["code"] == "spawn_failed"
        assert "spawn failed" in result["error"]
        run = await _only_task_run()
        assert (run.issue_number, run.status, run.error_message) == ("100", "failed", "Process spawn failed")
        assert run.ended_at is not None
        assert project_agents.agents == {}

    async def test_start_agent_resolves_issue_and_worktree_from_pr(
        self, project_agents: ProjectAgents, direct_spawn: list[dict], fake_gh: FakeGh, git_project: Path
    ) -> None:
        """With no issue but a PR, the issue comes from the PR and the run starts in the PR branch's worktree."""
        worktree = add_issue_worktree(git_project, "55", "fix/issue-55")
        _script_pr(fake_gh, 332, branch="fix/issue-55", closes=55)

        result = await start_agent("", role="developer", pr_number=332)

        assert result["status"] == "started", result
        run = await _task_run(result["run_id"])
        assert (run.issue_number, run.pr_number) == ("55", 332)
        assert direct_spawn[-1]["cwd"] == worktree
        cmd_parts = direct_spawn[-1]["cmd_parts"]
        assert cmd_parts[2] == "55"
        assert cmd_parts[cmd_parts.index("--pr") + 1] == "332"
        assert project_agents.agents[result["run_id"]].worktree_path == worktree

    async def test_recover_pr_number_returns_none_on_db_error(self, tmp_path: Path) -> None:
        """_recover_last_pr_number must return None (not raise) when the DB query fails."""
        with patch("sova.runs.lifecycle.get_session", side_effect=RuntimeError("db boom")):
            result = await _recover_last_pr_number("42", tmp_path / "proj")

        assert result is None

    async def test_recover_pr_number_includes_stopped_runs(self, tmp_path: Path) -> None:
        """A manually-stopped developer run (issue #978) with a pr_number must still

        be recoverable: before the "stopped" status existed, a deliberately-stopped
        run exited nonzero and was classified "interrupted"/"failed", both of which
        this query already covered.
        """
        async with await get_session() as session:
            async with session.begin():
                session.add(
                    TaskRun(
                        issue_number="345",
                        role="developer",
                        status="stopped",
                        termination_reason="manual_stop",
                        pr_number=373,
                    )
                )

        original = get_session

        async def _ignore_project_dir(**_kw):
            return await original()

        with patch("sova.runs.lifecycle.get_session", side_effect=_ignore_project_dir):
            result = await _recover_last_pr_number("345", tmp_path / "proj")

        assert result == 373

    async def test_start_command_rejects_duplicate_issue(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, direct_spawn: list[dict]
    ) -> None:
        """start_command() should reject if the same issue already has an active agent."""
        first = await start_agent("16", role="reviewer")
        result = await start_command("integrate-pr", {"issue": "16"})

        assert "already has an active agent" in result["error"]
        assert fake_runtime.spawn_calls == []
        assert list(project_agents.agents) == [first["run_id"]]
        assert await _task_run_count() == 1

    async def test_check_issue_conflict_degrades_on_db_failure(self) -> None:
        """_check_issue_conflict should return None (no conflict) if DB query fails."""
        pa = ProjectAgents()

        with patch("sova.runs.validation.get_session", side_effect=RuntimeError("DB down")):
            result = await _check_issue_conflict("16", pa)

        assert result is None

    async def test_check_issue_conflict_auto_recovers_dead_pid(self) -> None:
        """_check_issue_conflict should mark dead-PID DB runs as interrupted."""
        pa = ProjectAgents()

        async with await real_get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="84", role="developer", status="running", pid=999999)
                session.add(run)
                await session.flush()
                run_id = run.id

        original = real_get_session

        async def _ignore_project_dir(**_kw):
            return await original()

        with patch("sova.runs.validation.get_session", side_effect=_ignore_project_dir):
            result = await _check_issue_conflict("84", pa)

        assert result is None

        async with await real_get_session() as session:
            async with session.begin():
                updated = await session.get(TaskRun, run_id)
                assert updated.status == "interrupted"
                assert updated.error_message is not None

    async def test_check_issue_conflict_force_skips_live_external(self) -> None:
        """_check_issue_conflict with force=True should skip live external agents."""
        pa = ProjectAgents()

        async with await real_get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="85", role="developer", status="running", pid=os.getpid())
                session.add(run)

        result_no_force = await _check_issue_conflict("85", pa)
        assert result_no_force is not None
        assert "already has an active agent" in result_no_force["error"]

        result_force = await _check_issue_conflict("85", pa, force=True)
        assert result_force is None


# ---------------------------------------------------------------------------
# start_command worktree resolution
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestTriageLaunchCredentials:
    @pytest.mark.parametrize(
        ("role", "saved_issue"),
        [
            pytest.param("triage", None, id="explicit"),
            pytest.param("triage-alias", None, id="explicit-nickname"),
            pytest.param(None, None, id="dispatched"),
            pytest.param(None, "53014", id="resumed-canonical-role"),
            pytest.param(None, "53015", id="resume-role-from-another-issue-ignored"),
        ],
    )
    async def test_codex_triage_spawns_trusted_cli(
        self,
        role: str | None,
        saved_issue: str | None,
        tmp_path: Path,
        seed_config: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seed_config(
            tmp_path,
            agent={"runtime": "codex"},
            task_source={"type": "jira", "jira_api_token": "jira-token"},
            github_user="configured",
            monitoring={"enabled": False},
            roles={"nicknames": {"triage-alias": "triage", "triage": "developer"}}
            if role == "triage-alias" or saved_issue is not None
            else {},
        )
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / '.claude' / 'sova.db'}")
        resume_run_id = None
        if saved_issue is not None:
            from sova.runs.db import _create_task_run

            resume_run_id = await _create_task_run(
                saved_issue,
                "triage" if saved_issue == "53014" else "developer",
                tmp_path,
                start_error="Previous run failed",
            )
            assert resume_run_id is not None
        pa = ProjectAgents(project_dir=tmp_path)
        process = FakeAgentProcess()
        spawn = AsyncMock(return_value=process)
        resolve_gh = AsyncMock(return_value=None)
        with (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(agent_lifecycle, "get_runtime", return_value=CodexRuntime()),
            patch.object(CodexRuntime, "spawn", AsyncMock(return_value=process)) as wrapper,
            patch.object(agent_lifecycle, "spawn_direct", spawn),
            patch.object(
                agent_lifecycle, "fetch_launch_task", AsyncMock(return_value=Task("53014", "Backlog"))
            ) as fetch_task,
            patch("sova.utils.gh.resolve_gh_env", resolve_gh),
        ):
            try:
                result = await agent_lifecycle.start_agent("53014", role=role, force=True, resume_run_id=resume_run_id)
                assert result["status"] == "started"
                run_id = result["run_id"]
                cmd_parts = spawn.call_args.args[0]
                assert cmd_parts[:5] == ["sova", "run", "53014", "--run-id", str(run_id)]
                assert cmd_parts[cmd_parts.index("--role") + 1] == "triage"
                assert "--canonical-role" in cmd_parts
                if resume_run_id is not None:
                    assert cmd_parts[cmd_parts.index("--resume") + 1] == str(resume_run_id)
                if role is not None or saved_issue == "53014":
                    fetch_task.assert_not_awaited()
                else:
                    fetch_task.assert_awaited_once_with("53014", tmp_path)
                wrapper.assert_not_awaited()
                resolve_gh.assert_not_awaited()
                async with await get_session(project_dir=tmp_path) as session:
                    run = await session.get(TaskRun, run_id)
                    assert run.role == pa.agents[run_id].role == "triage"
                    assert pa.agents[run_id].output_writer is not None
            finally:
                # The finalizer is cancelled before the agent exits, so it never finalizes the run.
                await cancel_background_tasks()
                process.finish()
                for agent in pa.agents.values():
                    await asyncio.gather(agent.reader_task, agent.stderr_task)

    async def test_resume_stops_when_saved_role_cannot_be_read(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, direct_spawn: list[dict]
    ) -> None:
        with (
            patch.object(agent_db, "get_session", AsyncMock(side_effect=OperationalError(None, None, OSError()))),
            patch.object(agent_lifecycle, "fetch_launch_task", new_callable=AsyncMock) as fetch_task,
        ):
            result = await agent_lifecycle.start_agent("53014", force=True, resume_run_id=27)

        assert result["code"] == "resume_role_unavailable"
        assert "run #27" in result["error"]
        assert "database" in result["error"]
        fetch_task.assert_not_awaited()
        assert direct_spawn == []
        assert fake_runtime.spawn_calls == []
        assert project_agents.agents == {}
        assert await _task_run_count() == 0

    @pytest.mark.parametrize("role", ["triage", None], ids=["explicit", "dispatched"])
    async def test_unreadable_jira_keychain_blocks_launch(
        self,
        role: str | None,
        tmp_path: Path,
        seed_config: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: FakeAgentRuntime,
    ) -> None:
        seed_config(
            tmp_path,
            agent={"runtime": "codex"},
            task_source={"type": "jira", "jira_api_token": keyring_store.SENTINEL},
        )
        get_password = Mock(side_effect=RuntimeError("macOS Keychain error (-50)"))
        monkeypatch.setattr(keyring_store, "is_keyring_available", lambda: True)
        monkeypatch.setattr(keyring_store, "keyring", SimpleNamespace(get_password=get_password))
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / '.claude' / 'sova.db'}")
        pa = ProjectAgents(project_dir=tmp_path)
        with (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(
                agent_lifecycle, "spawn_direct", AsyncMock(side_effect=AssertionError("unauthorized spawn"))
            ) as spawn,
        ):
            result = await agent_lifecycle.start_agent("53014", role=role, force=True)

        assert "Jira API token" in result["error"]
        assert "Keychain" in result["error"]
        get_password.assert_called_with(
            keyring_store.SERVICE_NAME,
            keyring_store.scoped_secret_name(keyring_store.JIRA_TOKEN_KEY, tmp_path, keyring_store.JIRA_SCOPE),
        )
        spawn.assert_not_awaited()
        assert fake_runtime.spawn_calls == []
        assert not pa.agents
        async with await get_session(project_dir=tmp_path) as session:
            history = await get_work_history(session, status="failed")
            detail = await get_work_detail(session, result["run_id"], tmp_path)
        assert history["tasks"][0]["error_message"] == result["error"]
        assert detail is not None
        assert detail["run"]["status"] == "failed"
        assert detail["run"]["error_message"] == result["error"]

    @pytest.mark.parametrize(("tracker", "role"), [("jira", "reviewer"), ("github", None)])
    async def test_launch_refuses_ambient_github_token(
        self,
        tracker: str,
        role: str | None,
        tmp_path: Path,
        seed_config: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seed_config(
            tmp_path,
            agent={"runtime": "codex"},
            task_source={"type": tracker, "jira_api_token": "jira-token"},
            github_user="configured",
        )
        monkeypatch.setenv("GH_TOKEN", "ambient-token")
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / '.claude' / 'sova.db'}")
        pa = ProjectAgents(project_dir=tmp_path)
        with (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(agent_lifecycle, "fetch_launch_task", new_callable=AsyncMock) as fetch_task,
            patch.object(
                agent_lifecycle, "spawn_direct", AsyncMock(side_effect=AssertionError("unauthorized spawn"))
            ) as spawn,
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None) as resolve_gh,
        ):
            result = await agent_lifecycle.start_agent("53014", role=role, force=True)

        assert "configured" in result["error"]
        assert "gh auth login" in result["error"]
        assert "ambient-token" not in result["error"]
        resolve_gh.assert_awaited_with("configured")
        fetch_task.assert_not_awaited()
        spawn.assert_not_awaited()
        async with await get_session(project_dir=tmp_path) as session:
            run = await session.get(TaskRun, result["run_id"])
            assert (run.role, run.status, run.error_message) == (role or "", "failed", result["error"])


# A person's starts on PR 88 of issue 80; the last names no PR, so the start has to find it.
_PR_STARTS = ("reviewer", "developer", "address-pr", "reviewer-finds-pr")


class TestAPersonsStartMovesABlockedIssueToReview:
    """A person's review or address start on a human-only or needs-spec issue moves it to in review (#1748)."""

    @pytest.fixture(autouse=True)
    def spawn_sees(
        self,
        project_agents: ProjectAgents,
        direct_spawn: list[dict],
        fake_runtime: FakeAgentRuntime,
        launch_read_through_gh: FakeGh,
        git_project: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> list[bool]:
        """Issue 80 with a worktree for PR 88's branch; returns, per spawn, whether the issue had moved by then."""
        pr._find_pr_cache.clear()  # module-level: PR 88 found by one test must not answer the next
        # Trackers are process-wide: a rate limit hit left by an earlier test would skip the branch search.
        monkeypatch.setattr(github_quota, "get_github_quota_tracker", lambda *_: github_quota.GitHubQuotaTracker())
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        add_issue_worktree(git_project, "80", "feat/issue-80")
        moved: list[bool] = []

        def recording(spawn: Callable) -> Callable:
            async def record(*args: object, **kwargs: object) -> FakeAgentProcess:
                moved.append(_moved_80(launch_read_through_gh))
                return await spawn(*args, **kwargs)

            return record

        monkeypatch.setattr(agent_lifecycle, "spawn_direct", recording(agent_lifecycle.spawn_direct))
        monkeypatch.setattr(fake_runtime, "spawn", recording(fake_runtime.spawn))
        return moved

    @staticmethod
    def _script(
        fake_gh: FakeGh,
        *labels: str,
        body: str = "Closes #7\n\nPart of #80",
        state: str = "OPEN",
        pr_code: int = 0,
        patch_code: int = 0,
    ) -> None:
        pull = {"number": 88, "url": "u", "headRefName": "feat/issue-80", "author": {"login": "me"}}
        fake_gh.respond_json("issue", "view", "80", payload=_issue_read("80", *labels))
        fake_gh.respond("api", "repos/owner/repo/issues/80", "--method PATCH", stdout="{}", returncode=patch_code)
        fake_gh.respond(
            "pr view 88",
            "title,body,state",
            stdout=json.dumps({"title": "Change", "body": body, "state": state}),
            returncode=pr_code,
        )
        fake_gh.respond_json("pr", "view", "88", payload={**pull, "state": "OPEN", "body": body})
        fake_gh.respond_json("pr", "list", payload=[{**pull, "body": body}])

    @staticmethod
    async def _start(kind: str, *, autonomous: bool = False) -> dict:
        if kind == "address-pr":
            return await start_command("address-pr", {"issue": "80", "pr": 88}, autonomous=autonomous)
        pr_number = None if kind == "reviewer-finds-pr" else 88
        return await start_agent("80", role=kind.split("-")[0], pr_number=pr_number, autonomous=autonomous)

    @pytest.mark.parametrize(
        ("pull", "started"),
        [pytest.param({}, True, id="moved"), pytest.param({"state": "CLOSED"}, False, id="unmoved")],
    )
    async def test_an_enforced_address_start_is_refused_only_when_nothing_moved(
        self, fake_gh: FakeGh, spawn_sees: list[bool], pull: dict, started: bool
    ) -> None:
        """POST /agents/start enforces suitability, which refuses human-only: the move answers that refusal."""
        self._script(fake_gh, "agent:human-only", **pull)

        result = await start_agent("80", role="developer", pr_number=88, enforce_suitability=True, autonomous=False)

        assert (result.get("status") == "started", result.get("code") == "suitability_blocked") == (
            started,
            not started,
        )
        assert (_moved_80(fake_gh), spawn_sees) == (started, [True] if started else [])
        assert await _task_run_count() == int(started)

    @pytest.mark.parametrize("kind", ["reviewer", "developer", "address-pr"])
    async def test_an_automatic_start_never_moves_it(self, fake_gh: FakeGh, spawn_sees: list[bool], kind: str) -> None:
        self._script(fake_gh, "agent:human-only")

        result = await self._start(kind, autonomous=True)

        assert (result["status"], "notice" in result, spawn_sees) == ("started", False, [False])
        assert not _moved_80(fake_gh)

    @pytest.mark.parametrize(
        ("labels", "pull"),
        [
            pytest.param(["agent:human-only"], {"state": "CLOSED"}, id="closed-pr"),
            pytest.param(["agent:human-only"], {"state": "MERGED"}, id="merged-pr"),
            pytest.param(["agent:needs-spec"], {"body": "Closes #7"}, id="pr-links-another-issue"),
            pytest.param(["agent:needs-spec"], {"body": ""}, id="pr-without-body"),
            pytest.param(["agent:human-only"], {"pr_code": 1}, id="unreadable-pr"),
            pytest.param(["agent:human-only"], {"patch_code": 1}, id="failed-transition"),
            pytest.param(["agent:needs-spec", "type: epic"], {}, id="needs-spec-epic"),
            pytest.param(["agent:in-review"], {}, id="already-in-review"),
        ],
    )
    async def test_the_start_goes_on_to_the_roles_gate_without_a_notice(
        self, fake_gh: FakeGh, labels: list[str], pull: dict
    ) -> None:
        self._script(fake_gh, *labels, **pull)

        result = await self._start("reviewer")

        assert (result["status"], "notice" in result) == ("started", False)
        # A failed PATCH was tried; every other case never writes.
        assert _moved_80(fake_gh) is ("patch_code" in pull)
        if labels == ["agent:in-review"]:
            assert not fake_gh.called_with("pr view 88", "title,body,state"), "a settled state costs no PR read"

    @pytest.mark.parametrize(
        ("kind", "now", "code"),
        [
            pytest.param("reviewer", ["agent:on-qa"], None, id="moved-on"),
            pytest.param("address-pr", ["agent:human-only", "agent:on-hold"], None, id="put-on-hold"),
            pytest.param("reviewer", ["agent:human-only", "type: epic"], "human_only_epic", id="made-an-epic"),
        ],
    )
    async def test_labels_changed_while_the_pr_is_read_are_kept(
        self, fake_gh: FakeGh, kind: str, now: list[str], code: str | None
    ) -> None:
        """The write judges the labels it would replace, not the ones the start read first."""
        fake_gh.respond_json("issue", "view", "80", "--json number,labels,state", payload=_issue_read("80", *now))
        self._script(fake_gh, "agent:human-only")

        result = await self._start(kind)

        assert (result.get("code"), "notice" in result) == (code, False)
        assert fake_gh.called_with("issue", "view", "80", "--json number,labels,state")
        assert not _moved_80(fake_gh)

    async def test_the_notice_names_the_label_the_write_removed(self, fake_gh: FakeGh) -> None:
        now = _issue_read("80", "agent:needs-spec")
        fake_gh.respond_json("issue", "view", "80", "--json number,labels,state", payload=now)
        self._script(fake_gh, "agent:human-only")

        assert (await self._start("reviewer"))["notice"] == "Removed needs-spec from #80"

    async def test_a_pr_opened_after_a_cached_miss_is_found(self, fake_gh: FakeGh, git_project: Path) -> None:
        fake_gh.respond_json("pr", "list", payload=[])
        github_user = load_config(git_project).github_user
        assert await find_pr_for_issue_checked("80", repo="owner/repo", github_user=github_user) is None
        fake_gh.reset()
        self._script(fake_gh, "agent:human-only")

        assert (await self._start("reviewer-finds-pr"))["notice"] == "Removed human-only from #80"

    @pytest.mark.parametrize("kind", _PR_STARTS)
    async def test_a_human_only_epic_is_refused_before_the_spawn(
        self, fake_gh: FakeGh, spawn_sees: list[bool], kind: str
    ) -> None:
        self._script(fake_gh, "agent:human-only", "type: epic", state="MERGED" if kind == "reviewer" else "OPEN")

        result = await self._start(kind)

        assert result["code"] == "human_only_epic"
        assert "#80 is a human-only epic" in result["error"]
        assert spawn_sees == []
        assert await _task_run_count() == 0
        assert not _moved_80(fake_gh)

    @pytest.mark.parametrize("pr_number", [None, 88])
    @pytest.mark.parametrize("options", [{}, {"force": True}, {"override_suitability": True}])
    async def test_an_enforced_developer_start_on_a_human_only_epic_names_the_epic(
        self, fake_gh: FakeGh, spawn_sees: list[bool], options: dict[str, bool], pr_number: int | None
    ) -> None:
        """Neither a force start nor "Launch anyway" runs an agent on it."""
        self._script(fake_gh, "agent:human-only", "type: epic")

        result = await start_agent(
            "80", role="developer", pr_number=pr_number, enforce_suitability=True, autonomous=False, **options
        )

        assert result["code"] == "human_only_epic"
        assert spawn_sees == []
        assert await _task_run_count() == 0

    @pytest.mark.parametrize("kind", ["reviewer", "address-pr"])
    @pytest.mark.parametrize("check", ["slot", "conflict"])
    async def test_a_start_another_check_refuses_leaves_the_labels(
        self,
        project_agents: ProjectAgents,
        fake_gh: FakeGh,
        kind: str,
        check: str,
    ) -> None:
        self._script(fake_gh, "agent:human-only")
        if check == "slot":
            project_agents.max_concurrent = 0
        else:
            async with await get_session() as session, session.begin():
                session.add(TaskRun(issue_number="80", role="developer", status="running", pid=os.getpid()))

        result = await self._start(kind)

        assert result["code"] == {"slot": "no_free_slot", "conflict": "issue_conflict"}[check]
        assert not _moved_80(fake_gh)

    @pytest.mark.parametrize("kind", ["reviewer", "address-pr"])
    async def test_a_failed_spawn_still_reports_the_removed_label(
        self, fake_gh: FakeGh, fake_runtime: FakeAgentRuntime, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        """The label is not put back, so the failure has to say it is gone."""
        self._script(fake_gh, "agent:human-only")
        failing = AsyncMock(side_effect=OSError("no such file"))
        monkeypatch.setattr("sova.runs.lifecycle.spawn_direct", failing)
        monkeypatch.setattr(fake_runtime, "spawn", failing)

        result = await self._start(kind)

        assert (result["code"], result["notice"]) == ("spawn_failed", "Removed human-only from #80")
        assert result["error"].endswith("no such file. Removed human-only from #80")

    @pytest.mark.parametrize("kind", ["reviewer", "address-pr"])
    async def test_an_unrecorded_run_still_reports_the_removed_label(
        self, fake_gh: FakeGh, spawn_sees: list[bool], monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        self._script(fake_gh, "agent:human-only")
        monkeypatch.setattr("sova.runs.db.get_session", AsyncMock(side_effect=OSError("disk full")))

        result = await self._start(kind)

        assert (result["code"], result["notice"]) == ("run_record_failed", "Removed human-only from #80")
        assert result["error"].endswith(". Removed human-only from #80")
        assert spawn_sees == []

    async def test_a_review_of_an_issue_with_no_open_pr_keeps_the_label(self, fake_gh: FakeGh) -> None:
        fake_gh.respond_json("pr", "list", payload=[])
        self._script(fake_gh, "agent:human-only")

        assert "notice" not in await self._start("reviewer-finds-pr")
        assert not _moved_80(fake_gh)

    @pytest.mark.parametrize("kind", _PR_STARTS)
    @pytest.mark.parametrize(
        ("before", "after", "gate_blocks"),
        [
            pytest.param("agent:human-only", "agent:human-only", True, id="human-only"),
            pytest.param("agent:needs-spec", "agent:needs-spec", False, id="needs-spec"),
            pytest.param("agent:in-review", "agent:triaged", False, id="never-a-persons-call"),
        ],
    )
    async def test_the_merge_of_a_part_of_pr_gives_the_label_back(
        self, fake_gh: FakeGh, kind: str, before: str, after: str, gate_blocks: bool
    ) -> None:
        """#1587: the start took human-only, the merge left the issue triaged, and SOVA could start on it (#1863)."""
        self._script(fake_gh, before)
        assert (await self._start(kind))["status"] == "started"
        writes = fake_gh.inputs("repos/owner/repo/issues/80", "--method PATCH")
        in_review = json.loads(writes[-1])["labels"] if writes else [before]
        assert in_review == ["agent:in-review"]

        # The start's one write is two events on GitHub; the PR then merges and no other PR links the issue.
        events = [("LabeledEvent", "20:40:00", before)]
        if writes:
            events += [("UnlabeledEvent", "20:42:58", before), ("LabeledEvent", "20:42:58", "agent:in-review")]
        nodes = [
            {"__typename": change, "createdAt": f"2026-12-30T{at}Z", "label": {"name": label}}
            for change, at, label in events
        ]
        fake_gh.reset()
        fake_gh.respond_json("pr", "view", "88", "--json body", payload={"body": "Part of #80"})
        fake_gh.respond_json("pr", "list", payload=[])
        fake_gh.respond_json("issue", "view", "80", payload=_issue_read("80", *in_review))
        timeline = {"pageInfo": {"hasPreviousPage": False}, "nodes": nodes}
        history = {"data": {"repository": {"issue": {"timelineItems": timeline}}}}
        fake_gh.respond_json("api", "graphql", "timelineItems", payload=history)
        fake_gh.respond("api", "repos/owner/repo/issues/80", "--method PATCH", stdout="{}")
        await handle_merged_pr_issues(
            88, post_merge_state="done", repo="owner/repo", adapter=GitHubAdapter(repo="owner/repo")
        )

        left = json.loads(fake_gh.inputs("repos/owner/repo/issues/80", "--method PATCH")[-1])["labels"]
        assert left == [after]
        blocked = await check_human_involvement_gate("80", left, candidate="spawn_researcher")
        assert (blocked is not None) is gate_blocks


def _moved_80(fake_gh: FakeGh) -> bool:
    return fake_gh.called_with("api", "repos/owner/repo/issues/80", "--method", "PATCH")


class TestStartCommandWorktreeResolution:
    """start_command() should use an existing worktree as cwd when available."""

    @pytest.fixture
    def pr_branch(self, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> None:
        """GitHub reports PR 10's head branch as the one ``add_issue_worktree`` checks out (#1666 checks it)."""
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        fake_gh.respond("pr", "view", "10", "--json headRefName", stdout='{"headRefName": "feat/issue-42"}\n')

    @pytest.mark.usefixtures("pr_branch")
    async def test_uses_worktree_when_exists(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, fake_gh: FakeGh, git_project: Path
    ) -> None:
        """When a worktree exists for the issue, the agent runs in it, not in the primary checkout."""
        worktree = add_issue_worktree(git_project, "42", "feat/issue-42")
        fake_gh.respond("headRefOid", stdout="abc123\n")

        result = await start_command("address-pr", {"issue": "42", "pr": 10})

        assert result["status"] == "started"
        assert fake_runtime.last_spawn["cwd"] == worktree
        assert fake_runtime.last_spawn["network_access"] is True
        assert project_agents.agents[result["run_id"]].worktree_path == worktree
        async with await get_session() as session:
            run = await session.get(TaskRun, result["run_id"])
        assert run is not None
        assert run.issue_number == "42"
        assert run.role == "command:address-pr"
        assert run.status == "running"

    @pytest.mark.parametrize("command", ["address-pr", "integrate-pr"])
    @pytest.mark.usefixtures("pr_branch", "project_agents")
    async def test_only_address_pr_is_sent_to_the_technology_guidance(
        self, command: str, fake_runtime: FakeAgentRuntime, fake_gh: FakeGh, git_project: Path
    ) -> None:
        worktree = add_issue_worktree(git_project, "42", "feat/issue-42")
        guidance = worktree / ".claude" / "guidance" / "django.md"
        guidance.parent.mkdir(parents=True)
        guidance.write_text("rules\n", encoding="utf-8")
        (git_project / "manage.py").write_text("", encoding="utf-8")
        (git_project / "requirements.txt").write_text("django\n", encoding="utf-8")
        fake_gh.respond("headRefOid", stdout="abc123\n")

        result = await start_command(command, {"issue": "42", "pr": 10})

        assert result["status"] == "started"
        *_, last_line = fake_runtime.last_spawn["prompt"].splitlines()
        assert last_line.startswith("Before changing code, read `.claude/guidance/django.md`") == (
            command == "address-pr"
        )

    @pytest.mark.usefixtures("pr_branch")
    async def test_a_command_agent_is_leased_for_its_lifetime(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, fake_gh: FakeGh, git_project: Path
    ) -> None:
        """`claude -p /<command>` is not a `sova run`, so the dashboard leases on its behalf and releases on reap."""
        add_issue_worktree(git_project, "42", "feat/issue-42")
        fake_gh.respond("headRefOid", stdout="abc123\n")
        child = subprocess.Popen(["sleep", "60"])
        try:
            fake_runtime.pid = child.pid

            def leases() -> list[Path]:
                return list(agent_leases._LEASE_DIR.glob(f"{child.pid}-*"))

            result = await start_command("address-pr", {"issue": "42", "pr": 10})
            assert result["status"] == "started"
            assert len(leases()) == 1

            await cancel_background_tasks()
            for _ in range(100):
                if not leases():
                    break
                await asyncio.sleep(0.01)
            assert leases() == []
        finally:
            child.kill()
            child.wait()

    @pytest.mark.usefixtures("pr_branch")
    async def test_spawn_env_carries_the_project_gh_token(
        self,
        project_agents: ProjectAgents,
        fake_runtime: FakeAgentRuntime,
        fake_gh: FakeGh,
        git_project: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The configured github_user's token reaches the spawned agent as GH_TOKEN."""
        add_issue_worktree(git_project, "42", "feat/issue-42")
        fake_gh.respond("headRefOid", stdout="abc123\n")
        fake_gh.respond("auth", "token", stdout="t\n")
        monkeypatch.setenv("SOVA_GITHUB_USER", "octocat")

        result = await start_command("address-pr", {"issue": "42", "pr": 10})

        assert result["status"] == "started"
        assert fake_gh.called_with("auth", "token", "--user", "octocat")
        assert fake_runtime.last_spawn["env"]["GH_TOKEN"] == "t"

    async def test_rejects_pr_command_when_worktree_isolation_fails(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, fake_gh: FakeGh
    ) -> None:
        """PR-based commands are rejected, and nothing is spawned, when no worktree exists for the PR's issue."""
        result = await start_command("address-pr", {"issue": "42", "pr": 10})

        assert "worktree isolation failed" in result["error"]
        assert fake_runtime.spawn_calls == []
        assert project_agents.agents == {}

    @pytest.mark.usefixtures("pr_branch")
    async def test_rejects_pr_command_on_a_base_only_issue_worktree(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, git_project: Path
    ) -> None:
        """#1666: worktrees/42 holds PR 10's branch with no commits of its own; nothing is spawned to edit it."""
        git(git_project, "update-ref", "refs/remotes/origin/main", "main")
        worktree = git_project / ".claude" / "worktrees" / "42"
        git(git_project, "worktree", "add", "-q", "-b", "feat/issue-42", str(worktree))

        result = await start_command("address-pr", {"issue": "42", "pr": 10})

        assert "worktree isolation failed" in result["error"]
        assert "no commits ahead of origin/main" in result["error"]
        assert fake_runtime.spawn_calls == []
        assert project_agents.agents == {}

    async def test_resolve_issue_worktree_recreates_broken_worktree(self, tmp_path: Path) -> None:
        """An issue-based worktree with broken git linkage is recreated when the branch is known."""

        @dataclass
        class FakeWorktreeInfo:
            path: Path
            branch: str
            issue_id: str

        worktree = tmp_path / ".claude" / "worktrees" / "42"
        worktree.mkdir(parents=True)
        fake_info = FakeWorktreeInfo(path=worktree, branch="feat/issue-42", issue_id="42")

        git_dir_fail = AsyncMock()
        git_dir_fail.success = False
        with (
            patch("sova.git.worktree.run", new_callable=AsyncMock, return_value=git_dir_fail),
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info) as mock_create,
        ):
            result = await _resolve_issue_worktree("42", tmp_path, branch_name="feat/issue-42")

        assert result == worktree
        mock_create.assert_awaited_once_with(
            issue_id="42",
            branch="feat/issue-42",
            base_branch="HEAD",
            project_dir=tmp_path,
        )

    async def test_resolve_issue_worktree_branch_fallback_filters_main(self, tmp_path: Path) -> None:
        """_resolve_issue_worktree skips branch worktree if it equals project_dir."""
        with patch(
            "sova.runs.context.find_worktree_by_branch",
            new_callable=AsyncMock,
            return_value=tmp_path,
        ):
            result = await _resolve_issue_worktree("standup", tmp_path, branch_name="main")
        assert result == tmp_path

    async def test_resolve_issue_worktree_branch_fallback_error(self, tmp_path: Path) -> None:
        """_resolve_issue_worktree handles branch lookup errors gracefully."""
        with patch(
            "sova.runs.context.find_worktree_by_branch",
            new_callable=AsyncMock,
            side_effect=RuntimeError("git error"),
        ):
            result = await _resolve_issue_worktree("standup", tmp_path, branch_name="broken")
        assert result == tmp_path

    async def test_resolve_issue_worktree_frees_branch_from_main(self, tmp_path: Path) -> None:
        """When branch is checked out in main repo, stash, switch to default branch, create worktree, pop stash."""

        @dataclass
        class FakeWorktreeInfo:
            path: Path
            branch: str
            issue_id: str

        wt_path = tmp_path / ".claude" / "worktrees" / "pr-99"
        fake_info = FakeWorktreeInfo(path=wt_path, branch="fix/stuff", issue_id="pr-99")
        mock_shell = AsyncMock()

        dirty_result = AsyncMock()
        dirty_result.success = True
        dirty_result.stdout = "M  some_file.py\n"

        success_result = AsyncMock()
        success_result.success = True
        success_result.stdout = "origin/main\n"

        stash_result = AsyncMock()
        stash_result.success = True
        stash_result.stdout = "Saved working directory and index state"

        pop_result = AsyncMock()
        pop_result.success = True
        pop_result.stdout = ""

        mock_shell.side_effect = [
            success_result,  # default branch lookup
            dirty_result,
            success_result,  # unstage runtime paths
            stash_result,
            success_result,  # checkout
            pop_result,
        ]

        with (
            patch(
                "sova.runs.context.runtime_stash_pathspecs",
                new_callable=AsyncMock,
                return_value=exclude_pathspecs(STASH_EXCLUDED_PATHS),
            ) as stash_pathspecs,
            patch(
                "sova.runs.context.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=tmp_path,
            ),
            patch(
                "sova.runs.context.branch_start_point", new_callable=AsyncMock, return_value="fix/stuff"
            ) as start_point,
            patch(
                "sova.runs.context.run_shell",
                mock_shell,
            ),
            patch(
                "sova.git.worktree.create_worktree",
                new_callable=AsyncMock,
                return_value=fake_info,
            ),
        ):
            result = await _locate_issue_worktree("", tmp_path, branch_name="fix/stuff", pr_number=99)

        assert result == wt_path
        assert mock_shell.await_args_list == [
            call(
                "git",
                "symbolic-ref",
                "refs/remotes/origin/HEAD",
                "--short",
                cwd=tmp_path,
                timeout=5,
            ),
            call("git", "status", "--porcelain", cwd=tmp_path, timeout=10),
            call(*unstage_command(STASH_EXCLUDED_PATHS), cwd=tmp_path, timeout=10),
            call(
                "git",
                "stash",
                "--include-untracked",
                "--",
                *exclude_pathspecs(STASH_EXCLUDED_PATHS),
                cwd=tmp_path,
                timeout=10,
            ),
            call("git", "checkout", "main", cwd=tmp_path, timeout=10),
            call("git", "stash", "pop", cwd=tmp_path, timeout=10),
        ]
        start_point.assert_awaited_once_with(tmp_path, "fix/stuff", local_timeout=10)
        # The stash-pathspec probe runs on this request path too, so it gets the same 10 s budget.
        stash_pathspecs.assert_awaited_once_with(STASH_EXCLUDED_PATHS, tmp_path, timeout=10)

    async def test_resolve_issue_worktree_skips_pop_when_only_runtime_files_are_dirty(self, tmp_path: Path) -> None:
        """Runtime files make the checkout dirty but stay out of the stash, so nothing is popped (#1402)."""
        wt_path = tmp_path / ".claude" / "worktrees" / "pr-99"
        mock_shell = AsyncMock(
            side_effect=[
                SimpleNamespace(success=True, stdout="origin/main\n", stderr=""),
                SimpleNamespace(success=True, stdout="?? .claude/sova.db-wal\n", stderr=""),
                SimpleNamespace(success=True, stdout="", stderr=""),
                SimpleNamespace(success=True, stdout="No local changes to save\n", stderr=""),
                SimpleNamespace(success=True, stdout="", stderr=""),
            ]
        )
        with (
            patch(
                "sova.runs.context.runtime_stash_pathspecs",
                new_callable=AsyncMock,
                return_value=exclude_pathspecs(STASH_EXCLUDED_PATHS),
            ),
            patch(
                "sova.runs.context.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=tmp_path,
            ),
            patch("sova.runs.context.branch_start_point", new_callable=AsyncMock, return_value="fix/stuff"),
            patch("sova.runs.context.run_shell", mock_shell),
            patch(
                "sova.git.worktree.create_worktree",
                new_callable=AsyncMock,
                return_value=SimpleNamespace(path=wt_path, branch="fix/stuff", issue_id="pr-99"),
            ),
        ):
            result = await _locate_issue_worktree("", tmp_path, branch_name="fix/stuff", pr_number=99)

        assert result == wt_path
        assert not any("pop" in c.args for c in mock_shell.await_args_list)

    async def test_resolve_issue_worktree_returns_project_dir_on_switch_failure(self, tmp_path: Path) -> None:
        """When git checkout fails, stash is popped and project_dir returned without attempting create_worktree."""
        mock_shell = AsyncMock()
        dirty_result = AsyncMock()
        dirty_result.success = True
        dirty_result.stdout = "M  file.py\n"

        stash_result = AsyncMock()
        stash_result.success = True
        stash_result.stdout = "Saved working directory and index state"

        symbolic_ref_result = AsyncMock()
        symbolic_ref_result.success = True
        symbolic_ref_result.stdout = "origin/main\n"

        checkout_result = AsyncMock()
        checkout_result.success = False
        checkout_result.stderr = "error: Your local changes would be overwritten"

        pop_result = AsyncMock()
        pop_result.success = True
        pop_result.stdout = ""

        unstage_result = AsyncMock()
        unstage_result.success = True
        unstage_result.stdout = ""

        mock_shell.side_effect = [
            symbolic_ref_result,
            dirty_result,
            unstage_result,  # unstage runtime paths
            stash_result,
            checkout_result,
            pop_result,  # stash pop after the failed checkout
        ]

        mock_create = AsyncMock()
        with (
            patch(
                "sova.runs.context.runtime_stash_pathspecs",
                new_callable=AsyncMock,
                return_value=exclude_pathspecs(STASH_EXCLUDED_PATHS),
            ),
            patch(
                "sova.runs.context.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=tmp_path,
            ),
            patch("sova.runs.context.run_shell", mock_shell),
            patch("sova.git.worktree.create_worktree", mock_create),
        ):
            result = await _locate_issue_worktree("", tmp_path, branch_name="fix/stuff", pr_number=99)

        assert result == tmp_path
        mock_create.assert_not_awaited()
        assert mock_shell.await_count == 6

    async def test_resolve_issue_worktree_clean_tree_skips_stash(self, tmp_path: Path) -> None:
        """Clean working tree: git status --porcelain returns empty, so stash is skipped entirely."""

        @dataclass
        class FakeWorktreeInfo:
            path: Path
            branch: str
            issue_id: str

        wt_path = tmp_path / ".claude" / "worktrees" / "pr-50"
        fake_info = FakeWorktreeInfo(path=wt_path, branch="fix/clean", issue_id="pr-50")
        mock_shell = AsyncMock()

        clean_status = AsyncMock()
        clean_status.success = True
        clean_status.stdout = ""

        success_result = AsyncMock()
        success_result.success = True
        success_result.stdout = "origin/main\n"

        mock_shell.side_effect = [success_result, clean_status, success_result]

        with (
            patch(
                "sova.runs.context.find_worktree_by_branch",
                new_callable=AsyncMock,
                return_value=tmp_path,
            ),
            patch("sova.runs.context.branch_start_point", new_callable=AsyncMock, return_value="fix/clean"),
            patch("sova.runs.context.run_shell", mock_shell),
            patch("sova.git.worktree.create_worktree", new_callable=AsyncMock, return_value=fake_info),
        ):
            result = await _locate_issue_worktree("", tmp_path, branch_name="fix/clean", pr_number=50)

        assert result == wt_path
        assert mock_shell.await_count == 3

        # A lookup that could not run is no proof the branch is new: nothing is created from HEAD.
        mock_shell.side_effect = [success_result, clean_status, success_result]
        create = AsyncMock()
        with (
            patch("sova.runs.context.find_worktree_by_branch", new_callable=AsyncMock, return_value=tmp_path),
            patch("sova.runs.context.branch_start_point", new_callable=AsyncMock, side_effect=TimeoutError),
            patch("sova.runs.context.run_shell", mock_shell),
            patch("sova.git.worktree.create_worktree", create),
        ):
            result = await _locate_issue_worktree("", tmp_path, branch_name="fix/clean", pr_number=None)

        assert result == tmp_path
        create.assert_not_awaited()


# ---------------------------------------------------------------------------
# start_command input validation (every caller, not only the HTTP route)
# ---------------------------------------------------------------------------


class TestStartCommandValidatesItsInput:
    @pytest.mark.parametrize(
        ("args", "accepted"),
        [
            (None, True),
            ({}, True),
            ({"issue": "42", "pr": 10}, True),
            ({"issue": "PROJ-123"}, True),
            ({"issue": "", "pr": None}, True),
            ({"pr": "10"}, True),
            ({"role": "developer"}, False),
            ({"issue": ["42"]}, False),
            ({"issue": 4.2}, False),
            ({"pr": True}, False),
            ({"issue": "42 extra"}, False),
            ({"issue": "42\nmore"}, False),
            ({"issue": "-42"}, False),
            ({"issue": "#42"}, True),
            ({"issue": "owner/repo#42"}, True),
            ({"issue": "owner/repo#42 more"}, False),
            ({"issue": "../x"}, False),
        ],
    )
    def test_args_are_allowlisted_scalars(self, args: dict | None, accepted: bool) -> None:
        assert (command_args_error(args) is None) is accepted

    @pytest.mark.parametrize(
        "args",
        [
            # SupervisorEngine._execute_command_decision(): str(issue_number) and the resolved PR.
            {"issue": "42", "pr": 10},
            {"issue": "42", "pr": None},
            # claude-command handoff actions (handoff_to_user, handoff_to_reviewer, reviewer role).
            {"issue": "PROJ-123", "pr": 10},
            # A command that takes no argument (/find-task).
            {},
            None,
        ],
    )
    def test_every_callers_real_args_are_accepted(self, args: dict | None) -> None:
        assert command_args_error(args) is None


# ---------------------------------------------------------------------------
# build_action_command
# ---------------------------------------------------------------------------


class TestBuildActionCommand:
    def test_falls_back_to_pr_as_issue(self) -> None:
        result = build_action_command(
            {
                "mode": "agent",
                "args": {"pr": 99},
            }
        )
        assert result["issue"] == "99"

    @pytest.mark.parametrize(
        ("raw", "name"),
        [("/integrate-pr 99", "integrate-pr"), ("integrate-pr", "integrate-pr"), (None, ""), ("", ""), ("  /  ", "")],
    )
    def test_claude_command_is_reduced_to_its_name(self, raw: str | None, name: str) -> None:
        """A handoff action stores the slash form; start_command() takes only a catalog name."""
        result = build_action_command({"mode": "claude-command", "command": raw, "args": {"pr": 99}})
        assert result == {"type": "claude-command", "command": name, "args": {"pr": 99}}


# ---------------------------------------------------------------------------
# Auto-handoff memory pressure gate
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("stub_collision_cleanup")
class TestSyncBranchWorktreeConflict:
    async def test_already_used_by_worktree_pops_stash_when_dirty(self, tmp_path: Path) -> None:
        """When branch is in active use by another worktree and we stashed, stash must be popped."""
        checkout_fail = MagicMock()
        checkout_fail.success = False
        checkout_fail.stderr = "fatal: 'main' is already used by worktree at '/some/path'"

        fetch_ref_ok = MagicMock()
        fetch_ref_ok.success = True

        stash_dirty = MagicMock()
        stash_dirty.success = True
        stash_dirty.stdout = "Saved working directory and index state WIP on feat: abc1234"

        pop_ok = MagicMock()
        pop_ok.success = True

        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock),
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.side_effect = [
                MagicMock(success=True),
                stash_dirty,
                checkout_fail,
                fetch_ref_ok,
                pop_ok,
            ]

            await sync_branch("main", cwd=tmp_path)

        assert mock_run.await_count == 5
        mock_run.assert_any_await("git", "stash", "pop", cwd=tmp_path)

    async def test_already_used_by_worktree_ref_update_fails(self, tmp_path: Path) -> None:
        """When fetch refspec fails, should log warning but not raise."""
        checkout_fail = MagicMock()
        checkout_fail.success = False
        checkout_fail.stderr = "fatal: 'main' is already used by worktree at '/some/path'"

        fetch_ref_fail = MagicMock()
        fetch_ref_fail.success = False
        fetch_ref_fail.stderr = "non-fast-forward update"

        stash_ok = MagicMock()
        stash_ok.success = True
        stash_ok.stdout = "No local changes to save"

        with (
            patch("sova.git.branch.run_checked", new_callable=AsyncMock),
            patch("sova.git.branch.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.side_effect = [
                MagicMock(success=True),
                stash_ok,
                checkout_fail,
                fetch_ref_fail,
            ]
            with capture_logs() as logs:
                await sync_branch("main", cwd=tmp_path)

        warnings = [e["event"] for e in logs if e["log_level"] == "warning"]
        assert warnings == ["git.sync_branch.active_worktree", "git.sync_branch.ref_update_failed"]
        assert mock_run.await_count == 4


# ---------------------------------------------------------------------------
# get_primary_worktree_root
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Start agent model parameter
# ---------------------------------------------------------------------------


class TestLaunchPlanRepr:
    """Every launch stage holds the plan, so a logged plan must not print the credentials it carries."""

    def test_hides_the_github_token_and_the_config_secrets(self, project_agents: ProjectAgents) -> None:
        plan = _LaunchPlan(
            pa=project_agents,
            cfg=ProjectConfig(task_source={"jira_api_token": "secret-jira-token"}),
            issue="42",
            role="developer",
            pr_number=None,
            resume_run_id=None,
            force=False,
            budget_override=False,
            enforce_suitability=False,
            override_suitability=False,
            autonomous=False,
            model=None,
            llm_model_override=None,
            planner_goal="",
            skip_handoff_clear=False,
        )
        plan.gh_env = {"GH_TOKEN": "secret-gh-token"}

        assert "secret-gh-token" not in repr(plan)
        assert "secret-jira-token" not in repr(plan)
        assert "issue='42'" in repr(plan)


class TestStartAgentRefusesAnUnknownRole:
    """A role that is not built in is refused before any agent spawns (#1637)."""

    async def test_api_refuses_an_unknown_role_and_lists_the_valid_ones(
        self, client: AsyncClient, fake_runtime: FakeAgentRuntime
    ) -> None:
        resp = await client.post("/api/agents/start", json={"issue": "42", "role": "address"})

        assert resp.status_code == 400
        valid = ", ".join(sorted(BUILTIN_ROLE_NAMES))
        assert resp.json()["detail"] == (
            f"Unknown role 'address'. Valid roles: {valid}. "
            "A command such as address-pr is not a role: run it as a command (the dashboard's Address PR action, "
            "or sova_address_review over MCP)."
        )
        assert fake_runtime.spawn_calls == []
        async with await get_session() as session:
            assert await session.scalar(select(func.count()).select_from(TaskRun)) == 0

    @pytest.mark.parametrize("role", ["command:address-pr", "docs-sweep"], ids=["a-command-run", "a-removed-role"])
    async def test_resuming_a_run_whose_role_is_not_built_in_is_refused(
        self, project_agents: ProjectAgents, fake_runtime: FakeAgentRuntime, direct_spawn: list[dict], role: str
    ) -> None:
        """The role comes from the stored run, not the request, so the check on a requested role never sees it."""
        async with await get_session() as session, session.begin():
            stored = TaskRun(issue_number="42", role=role, status="failed")
            session.add(stored)
            await session.flush()
            run_id = stored.id

        result = await start_agent("42", resume_run_id=run_id)

        assert result["code"] == UNKNOWN_ROLE
        assert repr(role) in result["error"]
        assert (direct_spawn, fake_runtime.spawn_calls) == ([], [])
        assert (await _only_task_run()).id == run_id


class TestBeforeLaunch:
    """The caller's write runs after every check of a start and before its run exists (#1718)."""

    @pytest.fixture
    def before(self) -> AsyncMock:
        return AsyncMock(return_value="")

    @pytest.fixture(autouse=True)
    def _pr_branch(self, fake_gh: FakeGh, git_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        fake_gh.respond("pr", "view", "10", "--json headRefName", stdout='{"headRefName": "feat/issue-42"}\n')
        fake_gh.respond("headRefOid", stdout="abc123\n")
        add_issue_worktree(git_project, "42", "feat/issue-42")

    @staticmethod
    async def _runs() -> int:
        async with await get_session() as session:
            return (await session.execute(select(func.count()).select_from(TaskRun))).scalar_one()

    async def _start(self, before: AsyncMock) -> dict:
        return await start_command("address-pr", {"issue": "42", "pr": 10}, autonomous=False, before_launch=before)

    async def test_it_runs_once_and_before_the_run_is_recorded(
        self, project_agents: ProjectAgents, before: AsyncMock
    ) -> None:
        seen: list[int] = []

        async def write() -> str:
            seen.append(await self._runs())
            return ""

        before.side_effect = write
        result = await self._start(before)

        assert result["status"] == "started"
        assert seen == [0]

    async def test_its_refusal_starts_nothing(self, project_agents: ProjectAgents, before: AsyncMock) -> None:
        before.return_value = "GitHub did not take the reply"
        assert await self._start(before) == {"error": "GitHub did not take the reply", "code": "before_launch_failed"}
        assert (project_agents.agents, await self._runs()) == ({}, 0)

    async def test_a_start_a_check_refuses_never_reaches_it(
        self, project_agents: ProjectAgents, before: AsyncMock
    ) -> None:
        project_agents.max_concurrent = 0
        assert (await self._start(before))["code"] == "no_free_slot"
        before.assert_not_awaited()

    async def test_a_codex_project_runs_it_in_the_pipeline_start(
        self, project_agents: ProjectAgents, before: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """There ``/address-pr`` is SOVA's own pipeline, started through ``start_agent()``."""
        monkeypatch.setenv("SOVA_AGENT_RUNTIME", "codex")
        before.return_value = "GitHub did not take the reply"
        assert (await self._start(before))["error"] == "GitHub did not take the reply"
        assert (project_agents.agents, await self._runs()) == ({}, 0)
