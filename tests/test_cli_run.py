"""Behavioural tests for `sova run`, `sova watch` and `sova parallel` (`sova.cli.commands.run`), via `CliRunner`.

Each test runs the real command against a real temporary git project and its own SQLite file (`run_project` points
`SOVA_DATABASE_URL` at it: the command's `init_db()` builds a fresh engine, which for the shared in-memory test
database would be a fresh empty database, so rows seeded before the command ran would be gone). Only the
process boundary is faked: a scripted `gh` on PATH (`fake_gh`), which is how the GitHub adapter reads an issue.
The role that runs is `triage` in `dry_run` mode, which reads the issue and writes nothing, so a run completes
in about a second and still goes through the real dispatcher, role, `TaskRun` persistence and exit-code mapping.
Nothing inside `sova/cli/commands/` is patched. The Rich console writes to stderr, so a command's messages are
asserted on `result.stderr`.
"""

from __future__ import annotations

import asyncio
import signal
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select
from structlog.testing import capture_logs
from typer.testing import CliRunner

from sova.cli.app import app
from sova.cli.commands import run as run_module
from sova.db.models import CostRecord, FeedEventRecord, StepExecution, TaskRun
from sova.db.session import close_db, get_session, init_db
from sova.llm.models import LLMResult
from sova.roles.plan import read_plan
from sova.supervisor.dependency_graph import invalidate_graph_cache
from sova.work.feed import get_feed_service
from tests.process_fakes import FakeGh, send_signal_when

pytestmark = pytest.mark.usefixtures("no_cli_provider_init", "quiet_logs", "migrated_db_from_template")

runner = CliRunner()


def _issue(number: int, *, state: str = "OPEN", labels: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"Issue {number}",
        "body": "Do the thing.\n\n## Acceptance Criteria\n- it works",
        "state": state,
        "labels": [{"name": name} for name in labels],
        "assignees": [],
        "milestone": None,
        "url": f"https://github.com/owner/repo/issues/{number}",
        "createdAt": "2026-01-01T00:00:00Z",
    }


@pytest.fixture
def run_project(
    git_project: Path, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch, _dispose_project_engines: None
) -> Path:
    """A git project for `owner/repo` whose default role is a dry-run triage, with issue 42 readable on GitHub."""
    monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{git_project.parent / 'run-test.db'}")
    monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
    monkeypatch.setenv("SOVA_GITHUB_USER", "")
    monkeypatch.setenv("SOVA_TRIAGE_MODE", "dry_run")
    monkeypatch.setenv("SOVA_ROLES_DEFAULT", "triage")
    fake_gh.respond_json("issue", "view", "42", payload=_issue(42))
    invalidate_graph_cache()  # process-wide, and every run here is for the same repository
    return git_project


def _run(*args: str, project: Path) -> Any:
    return runner.invoke(app, ["run", *args, "--project", str(project)])


async def _task_runs(project: Path) -> list[TaskRun]:
    await init_db(project, run_migrations=False)
    async with await get_session(project) as session:
        return list((await session.execute(select(TaskRun).order_by(TaskRun.id))).scalars())


async def _seed_run(
    project: Path,
    *,
    issue_number: str,
    status: str,
    role: str = "triage",
    steps: tuple[str, ...] = (),
) -> int:
    await init_db(project)
    async with await get_session(project) as session, session.begin():
        run = TaskRun(
            issue_number=issue_number,
            role=role,
            status=status,
            current_step="sync",
        )
        session.add(run)
        await session.flush()
        for name in steps:
            session.add(StepExecution(task_run_id=run.id, step_name=name, status="passed"))
        return run.id


def _feed_titles(project_dir: Path) -> list[str]:
    async def read() -> list[str]:
        await init_db(project_dir, run_migrations=False)
        async with await get_session(project_dir) as session:
            return list((await session.execute(select(FeedEventRecord.title))).scalars())

    return asyncio.run(read())


class TestRunIssue:
    def test_needs_an_issue_or_a_role(self, run_project: Path) -> None:
        result = _run(project=run_project)

        assert result.exit_code == 2
        assert "Either an issue number or --role is required." in result.stderr

    def test_a_completed_run_is_recorded_as_a_task_run(self, run_project: Path) -> None:
        result = _run("42", "--role", "triage", project=run_project)

        assert result.exit_code == 0, result.stderr
        assert "Starting workflow for #42" in result.stderr
        assert "Workflow completed (triage): Issue #42 assessed as ready" in result.stderr
        (task_run,) = asyncio.run(_task_runs(run_project))
        assert (task_run.issue_number, task_run.role) == ("42", "triage")

    def test_a_goal_belongs_to_the_planner_only(self, run_project: Path) -> None:
        result = _run("42", "--role", "triage", "--goal", "ship it", project=run_project)

        assert result.exit_code == 2
        assert "--goal is only for the planner role" in result.stderr
        assert asyncio.run(_task_runs(run_project)) == []

    def test_a_planner_run_stores_its_plan_and_its_cost(self, run_project: Path, fake_gh: FakeGh) -> None:
        fake_gh.respond_json("issue", "list", payload=[])
        fake_gh.respond_json("pr", "list", payload=[])
        answer = '{"sova_track": [{"issue": 9, "reason": "r"}], "operator_track": [], "waiting": [], "summary": "s"}'
        llm = AsyncMock(return_value=LLMResult(text=answer, model="m", cost_usd=Decimal("0.25")))

        with patch("sova.llm.client.invoke", new=llm):
            result = _run("--role", "planner", "--goal", " -ship it ", project=run_project)

        assert result.exit_code == 0, result.stderr
        assert "corrected #9: not an open issue, dropped" in result.stderr
        assert "\n-ship it\n</operator_goal" in llm.await_args.args[0]
        (task_run,) = asyncio.run(_task_runs(run_project))
        plan = read_plan(run_project)
        assert (task_run.status, plan.run_id, plan.goal) == ("done", task_run.id, "-ship it")

        async def recorded() -> list[tuple[int | None, Decimal]]:
            async with await get_session(run_project) as session:
                return [(r.task_run_id, r.cost_usd) for r in (await session.execute(select(CostRecord))).scalars()]

        assert asyncio.run(recorded()) == [(task_run.id, task_run.total_cost_usd)]
        assert task_run.total_cost_usd == Decimal("0.25")

    def test_a_planner_run_that_cannot_read_the_backlog_fails(self, run_project: Path, fake_gh: FakeGh) -> None:
        fake_gh.respond("issue", "list", stderr="HTTP 502", returncode=1)

        result = _run("--role", "planner", project=run_project)

        assert result.exit_code == 1
        assert "Could not read the open issues and their dependencies" in " ".join(result.stderr.split())
        assert read_plan(run_project) is None

    @pytest.mark.parametrize("role_args", [("triage", "--canonical-role"), ("triage-alias",)])
    def test_tracker_selected_role_is_not_reinterpreted_as_a_nickname(
        self, run_project: Path, role_args: tuple[str, ...]
    ) -> None:
        (run_project / "sova.toml").write_text(
            '[roles.nicknames]\ntriage = "developer"\ntriage-alias = "triage"\n', encoding="utf-8"
        )
        run_id = asyncio.run(_seed_run(run_project, issue_number="42", status="running"))

        result = _run("42", "--run-id", str(run_id), "--role", *role_args, project=run_project)

        assert result.exit_code == 0, result.stderr
        assert "Workflow completed (triage)" in result.stderr

    def test_a_role_that_refuses_the_issue_exits_1_with_its_reason(self, run_project: Path, fake_gh: FakeGh) -> None:
        fake_gh.respond_json("issue", "view", "43", payload=_issue(43, state="CLOSED"))

        result = _run("43", "--role", "triage", project=run_project)

        assert result.exit_code == 1
        assert "Workflow failed (triage): Precondition failed" in result.stderr

    def test_a_human_only_issue_is_refused_before_the_workflow_starts(
        self, run_project: Path, fake_gh: FakeGh, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The default role is what the tracker state dispatches to, and triage is never refused.
        monkeypatch.delenv("SOVA_ROLES_DEFAULT")
        fake_gh.respond_json("issue", "view", "45", payload=_issue(45, labels=("agent:human-only", "agent:researched")))

        result = _run("45", project=run_project)

        assert result.exit_code == 1
        assert "Pass --override-suitability to run it anyway." in result.stderr
        assert "Starting workflow" not in result.stderr

    def test_override_suitability_without_a_readable_issue_exits_1_instead_of_guessing_a_role(
        self, run_project: Path, fake_gh: FakeGh
    ) -> None:
        fake_gh.respond("issue", "view", "49", stderr="HTTP 404", returncode=1)

        result = _run("49", "--override-suitability", project=run_project)

        assert result.exit_code == 1
        assert "Starting workflow" not in result.stderr

    def test_a_project_scope_role_runs_without_an_issue(self, run_project: Path) -> None:
        result = _run("--role", "triage", project=run_project)

        assert "Starting workflow for" in result.stderr
        assert "triage-" in result.stderr
        assert "Workflow completed" not in result.stderr

    def test_sigterm_ends_the_run_with_the_signal_exit_code(self, run_project: Path, fake_gh: FakeGh) -> None:
        # The issue read blocks, so the run is mid-dispatch (its SIGTERM handler installed) when the signal comes.
        fake_gh.respond_json("issue", "view", "46", payload=_issue(46))
        fake_gh.respond("issue", "view", "47", delay=30)
        previous = signal.getsignal(signal.SIGTERM)
        cancel = send_signal_when(
            signal.SIGTERM,
            lambda: fake_gh.called_with("issue", "view", "47") and signal.getsignal(signal.SIGTERM) is not previous,
        )

        result = _run("47", "--role", "triage", project=run_project)
        cancel.set()

        assert result.exit_code == 128 + signal.SIGTERM
        assert "Workflow terminated (SIGTERM)" in result.stderr

    @pytest.mark.parametrize("error", [None, RuntimeError("boom")], ids=["finished", "raised"])
    def test_a_feed_event_emitted_last_is_stored_before_the_process_exits(
        self, run_project: Path, monkeypatch: pytest.MonkeyPatch, error: Exception | None
    ) -> None:
        """The store runs in a background task, which the closing event loop would cancel."""

        async def late_emit(*_args: object, **_kwargs: object) -> tuple[object, object]:
            get_feed_service().emit("Outdated spec")
            if error is not None:
                raise error
            return SimpleNamespace(name="triage"), SimpleNamespace(success=True, awaiting_approval=False, summary="")

        monkeypatch.setattr("sova.roles.dispatcher.dispatch", late_emit)
        _run("42", "--role", "triage", project=run_project)

        assert _feed_titles(run_project) == ["Outdated spec"]

    def test_a_feed_write_that_hangs_does_not_hold_up_the_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def hang() -> None:
            await asyncio.sleep(60)

        monkeypatch.setattr(run_module, "_FEED_DRAIN_TIMEOUT_S", 0.01)
        monkeypatch.setattr(get_feed_service(), "drain_persist", hang)
        with capture_logs() as logs:
            asyncio.run(run_module._drain_feed())

        assert [(e["event"], e["log_level"]) for e in logs] == [("run.feed_drain_timeout", "warning")]


class TestRunResume:
    def test_an_unknown_run_cannot_be_resumed(self, run_project: Path) -> None:
        result = _run("42", "--resume", "999", project=run_project)

        assert result.exit_code == 1
        assert "Cannot resume: Run #999 not found" in result.stderr

    def test_a_run_of_another_issue_cannot_be_resumed(self, run_project: Path) -> None:
        run_id = asyncio.run(_seed_run(run_project, issue_number="7", status="failed"))

        result = _run("42", "--resume", str(run_id), project=run_project)

        assert result.exit_code == 1
        assert f"Cannot resume: Run #{run_id} is for issue #7, not #42" in result.stderr

    def test_a_resume_cannot_reuse_the_resumed_run_as_its_own_row(self, run_project: Path) -> None:
        # Issue #1373: the new run stores only its own spend, which would overwrite the resumed row's.
        run_id = asyncio.run(_seed_run(run_project, issue_number="42", status="failed"))

        result = _run("42", "--resume", str(run_id), "--run-id", str(run_id), project=run_project)

        assert result.exit_code == 2
        assert "--run-id must name a new run" in result.stderr

    def test_a_running_run_cannot_be_resumed(self, run_project: Path) -> None:
        run_id = asyncio.run(_seed_run(run_project, issue_number="42", status="running"))

        result = _run("42", "--resume", str(run_id), project=run_project)

        assert result.exit_code == 1
        assert f"Run #{run_id} has status 'running'" in result.stderr

    def test_an_issue_less_run_cannot_be_resumed_with_an_issue(self, run_project: Path) -> None:
        run_id = asyncio.run(_seed_run(run_project, issue_number="", status="failed"))

        result = _run("42", "--resume", str(run_id), project=run_project)

        assert result.exit_code == 1
        assert "is an issue-less run, cannot resume with issue #42" in result.stderr

    def test_a_failed_run_resumes_past_its_completed_steps(self, run_project: Path) -> None:
        run_id = asyncio.run(_seed_run(run_project, issue_number="42", status="failed", steps=("sync", "assess")))

        result = _run("42", "--resume", str(run_id), project=run_project)

        assert result.exit_code == 0, result.stderr
        assert f"Resuming from run #{run_id} (skipping 2 completed steps)" in result.stderr
        assert f"Resuming workflow for #42 from run #{run_id}" in result.stderr

    def test_a_resume_keeps_the_resumed_runs_role_over_the_tracker_state(
        self, run_project: Path, fake_gh: FakeGh
    ) -> None:
        # An in-review issue dispatches to the reviewer by state; the resumed run was a triage run.
        fake_gh.respond_json("issue", "view", "50", payload=_issue(50, labels=("agent:in-review",)))
        run_id = asyncio.run(_seed_run(run_project, issue_number="50", status="failed", role="triage"))

        result = _run("50", "--resume", str(run_id), project=run_project)

        assert "(triage)" in result.stderr, result.stderr
        assert "reviewer" not in result.stderr

    def test_a_resume_whose_recorded_role_no_longer_exists_is_refused(self, run_project: Path, fake_gh: FakeGh) -> None:
        fake_gh.respond_json("issue", "view", "50", payload=_issue(50, labels=("agent:in-review",)))
        run_id = asyncio.run(_seed_run(run_project, issue_number="50", status="failed", role="removed-role"))

        result = _run("50", "--resume", str(run_id), project=run_project)

        assert result.exit_code == 1
        assert "removed-role" in result.stderr
        assert "no longer exists" in result.stderr
        assert "Resuming workflow" not in result.stderr
        assert len(asyncio.run(_task_runs(run_project))) == 1


class TestParallel:
    def test_a_feed_event_emitted_last_is_stored_before_the_process_exits(
        self, run_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def late_emit(*_args: object, **_kwargs: object) -> tuple[object, object]:
            get_feed_service().emit("Outdated spec")
            return None, SimpleNamespace(success=True, summary="")

        monkeypatch.setattr("sova.roles.dispatcher.dispatch", late_emit)
        runner.invoke(app, ["parallel", "41", "--project", str(run_project)])

        assert _feed_titles(run_project) == ["Outdated spec"]

    def test_a_feed_event_is_stored_when_the_batch_is_interrupted(
        self, run_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def emit_then_cancel(*_args: object, **_kwargs: object) -> tuple[object, object]:
            get_feed_service().emit("Outdated spec")
            raise asyncio.CancelledError

        async def interrupted_batch() -> None:
            try:
                with pytest.raises(asyncio.CancelledError):
                    await run_module._parallel(issues=["41"], project_dir=run_project, force=False)
                assert not get_feed_service()._pending_persist
            finally:
                await close_db()

        monkeypatch.setattr("sova.roles.dispatcher.dispatch", emit_then_cancel)
        asyncio.run(interrupted_batch())

        assert _feed_titles(run_project) == ["Outdated spec"]

    def test_reports_one_result_row_per_issue(self, run_project: Path, fake_gh: FakeGh) -> None:
        fake_gh.respond_json("issue", "view", "41", payload=_issue(41, state="CLOSED"))

        result = runner.invoke(app, ["parallel", "41", "42", "--project", str(run_project)])

        assert result.exit_code == 0, result.stderr
        assert "Processing 2 issues" in result.stderr
        assert "#42: OK: Issue #42 assessed as ready" in result.stderr
        assert "#41: FAIL:" in result.stderr
