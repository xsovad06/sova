"""The watch loop's automatic pickup: which issues it takes, and the one checked start path it takes them through.

The loop is automatic work no person asked for, so it starts every run through ``start_agent()`` (ownership,
duplicate run, suitability, budget) and adds three holds of its own: an issue from an untrusted origin, a spec
awaiting approval, and an issue another path already moved to in progress (issue #1673).
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs
from typer.testing import CliRunner

from sova.adapters.base import OriginCheck, Task, TaskFilters, TaskState
from sova.config.models import ProjectConfig, TaskSourceConfig, WatchConfig
from sova.runs.pool import AgentState, ProjectAgents
from sova.scheduler.watch import WatchLoop

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_TRUSTED = OriginCheck(trusted=True, reason="author_association=OWNER")
_UNTRUSTED = OriginCheck(trusted=False, reason="author_association=NONE")


def _config(**overrides: object) -> ProjectConfig:
    values: dict[str, object] = {"github_repo": "owner/repo", "watch": WatchConfig(veto_seconds=1)}
    values.update(overrides)
    return ProjectConfig(**values)


def _task(task_id: str, state: TaskState = TaskState.BACKLOG) -> Task:
    return Task(id=task_id, title=f"Issue {task_id}", state=state)


def _adapter(tasks: list[Task], origins: dict[str, OriginCheck] | None = None) -> AsyncMock:
    adapter = AsyncMock()
    adapter.list_tasks.return_value = tasks
    known = origins or {}
    adapter.check_origin.side_effect = lambda task, **_: known.get(task.id, _TRUSTED)
    return adapter


def _pool(project_dir: Path) -> ProjectAgents:
    return ProjectAgents(project_dir=project_dir.resolve())


def _write_spec(project_dir: Path, issue: str, status: str) -> None:
    specs = project_dir / ".claude" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    (specs / f"{issue}-spec.md").write_text(f"# Spec: Issue {issue}\n\n**Status**: {status}\n\n## Summary\nx\n")


class TestScan:
    async def test_in_progress_is_not_picked_up(self, tmp_path: Path) -> None:
        """Another path moved the issue to in progress; the loop never takes it over."""
        tasks = [_task("1", TaskState.IN_PROGRESS), _task("2", TaskState.BACKLOG)]
        loop = WatchLoop(config=_config(), adapter=_adapter(tasks), project_dir=tmp_path)

        assert [t.id for t in await loop.scan()] == ["2"]

    async def test_most_ready_first(self, tmp_path: Path) -> None:
        tasks = [_task("1", TaskState.BACKLOG), _task("2", TaskState.RESEARCHED), _task("3", TaskState.TRIAGED)]
        loop = WatchLoop(config=_config(), adapter=_adapter(tasks), project_dir=tmp_path)

        assert [t.id for t in await loop.scan()] == ["2", "3", "1"]

    async def test_applies_the_configured_milestone_and_labels_and_asks_for_origin(self, tmp_path: Path) -> None:
        adapter = _adapter([])
        config = _config(task_source=TaskSourceConfig(milestone="v2", labels=" bug, ready ,,"))
        loop = WatchLoop(config=config, adapter=adapter, project_dir=tmp_path)

        await loop.scan()

        adapter.list_tasks.assert_awaited_once_with(
            TaskFilters(state="open", milestone="v2", labels=["bug", "ready"], with_origin=True, paginate=True)
        )

    async def test_no_filters_when_none_are_configured(self, tmp_path: Path) -> None:
        adapter = _adapter([])
        loop = WatchLoop(config=_config(), adapter=adapter, project_dir=tmp_path)

        await loop.scan()

        adapter.list_tasks.assert_awaited_once_with(TaskFilters(state="open", with_origin=True, paginate=True))


class TestHolds:
    async def test_an_unreadable_spec_holds_the_issue(self, tmp_path: Path) -> None:
        specs = tmp_path / ".claude" / "specs"
        specs.mkdir(parents=True)
        (specs / "9-spec.md").write_bytes(b"\xff\xfe not utf-8")
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        assert await loop.hold_reason(_task("9", TaskState.RESEARCHED)) == "spec unreadable"

    async def test_untrusted_origin_is_held_and_logged_once(self, tmp_path: Path) -> None:
        adapter = _adapter([_task("7")], origins={"7": _UNTRUSTED})
        loop = WatchLoop(config=_config(), adapter=adapter, project_dir=tmp_path)

        with capture_logs() as logs:
            first = await loop.hold_reason(_task("7"))
            second = await loop.hold_reason(_task("7"))

        assert first is not None
        assert "untrusted origin" in first
        assert second == first
        held = [e for e in logs if e["event"] == "watch.pickup_held" and e["log_level"] == "info"]
        assert len(held) == 1
        assert held[0]["task_id"] == "7"
        assert "author_association=NONE" in held[0]["reason"]

    async def test_trusted_origin_passes(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        assert await loop.hold_reason(_task("7")) is None

    async def test_the_configured_accept_label_reaches_the_origin_check(self, tmp_path: Path) -> None:
        adapter = _adapter([])
        loop = WatchLoop(
            config=_config(watch=WatchConfig(accept_label="ok-to-run")), adapter=adapter, project_dir=tmp_path
        )

        await loop.hold_reason(_task("7"))

        assert adapter.check_origin.await_args.kwargs == {"accept_label": "ok-to-run"}

    @pytest.mark.parametrize("status", ["draft", "in review"])
    async def test_researched_issue_with_an_unapproved_spec_is_held(self, tmp_path: Path, status: str) -> None:
        _write_spec(tmp_path, "9", status)
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        reason = await loop.hold_reason(_task("9", TaskState.RESEARCHED))

        assert reason is not None
        assert "spec" in reason

    async def test_researched_issue_with_an_approved_spec_passes(self, tmp_path: Path) -> None:
        _write_spec(tmp_path, "9", "approved")
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        assert await loop.hold_reason(_task("9", TaskState.RESEARCHED)) is None

    async def test_researched_issue_without_a_spec_passes(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        assert await loop.hold_reason(_task("9", TaskState.RESEARCHED)) is None


class TestCheckedStart:
    async def test_starts_through_start_agent_as_automatic_work_with_suitability(self, tmp_path: Path) -> None:
        start = AsyncMock(return_value={"status": "started", "run_id": 5})
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        with (
            patch("sova.scheduler.watch.start_agent", start),
            patch("sova.scheduler.watch.get_project_agents", return_value=_pool(tmp_path)),
        ):
            assert await loop.process_task(_task("42")) is True

        start.assert_awaited_once_with("42", autonomous=True, enforce_suitability=True)

    async def test_a_refused_start_is_logged_and_reported_as_not_started(self, tmp_path: Path) -> None:
        refusal = {"error": "Issue #42 is assigned to someone", "code": "ownership_refused"}
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        with (
            patch("sova.scheduler.watch.start_agent", AsyncMock(return_value=refusal)),
            patch("sova.scheduler.watch.get_project_agents", return_value=_pool(tmp_path)),
            capture_logs() as logs,
        ):
            assert await loop.process_task(_task("42")) is False

        refused = [e for e in logs if e["event"] == "watch.start_refused"]
        assert refused
        assert refused[0]["code"] == "ownership_refused"
        assert loop.health()["errors_total"] == 0

    async def test_waits_until_its_run_leaves_the_pool(self, tmp_path: Path) -> None:
        pa = _pool(tmp_path)

        async def start(issue: str, **_: object) -> dict:
            pa.agents[5] = AgentState(run_id=5, issue=issue, role="triage", process=MagicMock())
            return {"status": "started", "run_id": 5}

        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)
        with (
            patch("sova.scheduler.watch.start_agent", side_effect=start),
            patch("sova.scheduler.watch.get_project_agents", return_value=pa),
            patch("sova.scheduler.watch._RUN_POLL_SECONDS", 0.01),
        ):
            waiting = asyncio.create_task(loop.process_task(_task("42")))
            await asyncio.sleep(0.05)
            assert not waiting.done()
            assert loop.health()["processing"] is False  # process_task alone; run() sets it
            pa.agents.pop(5)
            assert await asyncio.wait_for(waiting, timeout=1) is True

    async def test_nothing_starts_when_the_agent_pool_belongs_to_another_project(self, tmp_path: Path) -> None:
        start = AsyncMock()
        other = tmp_path / "other"
        other.mkdir()
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        with (
            patch("sova.scheduler.watch.start_agent", start),
            patch("sova.scheduler.watch.get_project_agents", return_value=_pool(other)),
            capture_logs() as logs,
        ):
            assert await loop.process_task(_task("42")) is False

        start.assert_not_awaited()
        assert any(e["event"] == "watch.pool_project_mismatch" for e in logs)


class TestNoSecondPipeline:
    async def test_an_issue_with_a_live_run_gets_no_second_pipeline(
        self, project_agents: ProjectAgents, fake_runtime: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The real start_agent() refuses the duplicate, so the loop spawns nothing for the issue."""
        project_agents.agents[1] = AgentState(run_id=1, issue="73", role="developer", process=MagicMock())
        researched = Task("73", "Issue", state=TaskState.RESEARCHED)
        monkeypatch.setattr("sova.runs.validation._fetch_launch_task", AsyncMock(return_value=researched))
        loop = WatchLoop(config=_config(), adapter=_adapter([researched]), project_dir=project_agents.project_dir)

        with capture_logs() as logs:
            assert await loop.process_task(researched) is False

        assert list(project_agents.agents) == [1]
        refused = [e for e in logs if e["event"] == "watch.start_refused"]
        assert refused
        assert refused[0]["code"] == "issue_conflict"


class TestRunCycle:
    async def test_held_and_refused_candidates_fall_through_to_the_next(self, tmp_path: Path) -> None:
        tasks = [_task("1", TaskState.RESEARCHED), _task("2", TaskState.TRIAGED), _task("3", TaskState.BACKLOG)]
        adapter = _adapter(tasks, origins={"1": _UNTRUSTED})
        loop = WatchLoop(config=_config(), adapter=adapter, project_dir=tmp_path)
        started: list[str] = []

        async def process(task: Task) -> bool:
            started.append(task.id)
            if task.id == "3":
                loop.stop()
                return True
            return False

        with (
            patch.object(loop, "check_veto", AsyncMock(return_value=True)),
            patch.object(loop, "process_task", side_effect=process),
        ):
            await loop.run()

        assert started == ["2", "3"]

    async def test_a_vetoed_candidate_starts_nothing(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([_task("1")]), project_dir=tmp_path)
        process = AsyncMock()

        async def veto(task: Task) -> bool:
            loop.stop()
            return False

        with patch.object(loop, "check_veto", side_effect=veto), patch.object(loop, "process_task", process):
            await loop.run()

        process.assert_not_awaited()

    async def test_a_cycle_whose_every_start_is_refused_is_idle(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([_task("1"), _task("2")]), project_dir=tmp_path)
        loop._running = True
        process = AsyncMock(return_value=False)

        with (
            patch.object(loop, "check_veto", AsyncMock(return_value=True)),
            patch.object(loop, "process_task", process),
        ):
            assert await loop._run_cycle() is False

        assert process.await_count == 2

    async def test_a_cycle_that_holds_every_candidate_is_idle(self, tmp_path: Path) -> None:
        adapter = _adapter([_task("1")], origins={"1": _UNTRUSTED})
        loop = WatchLoop(config=_config(), adapter=adapter, project_dir=tmp_path)
        loop._running = True

        assert await loop._run_cycle() is False

    async def test_a_candidate_whose_acceptance_is_withdrawn_during_the_veto_is_not_started(
        self, tmp_path: Path
    ) -> None:
        task = _task("1")
        adapter = _adapter([task])
        loop = WatchLoop(config=_config(), adapter=adapter, project_dir=tmp_path)
        loop._running = True
        process = AsyncMock()

        async def veto(_task: Task) -> bool:
            adapter.check_origin.side_effect = lambda *_a, **_k: _UNTRUSTED
            return True

        with patch.object(loop, "check_veto", side_effect=veto), patch.object(loop, "process_task", process):
            assert await loop._run_cycle() is True

        process.assert_not_awaited()

    async def test_reports_processing_while_a_run_is_in_flight(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([_task("1")]), project_dir=tmp_path)
        seen: list[bool] = []

        async def process(task: Task) -> bool:
            seen.append(loop.health()["processing"])
            loop.stop()
            return True

        with (
            patch.object(loop, "check_veto", AsyncMock(return_value=True)),
            patch.object(loop, "process_task", side_effect=process),
        ):
            await loop.run()

        assert seen == [True]
        assert loop.health()["processing"] is False


@pytest.mark.usefixtures("no_cli_provider_init")
class TestOneStartPath:
    def test_no_scheduler_or_cli_loop_dispatches_a_role_in_process(self) -> None:
        """``dispatch()`` runs a role with no start checks; nothing automatic may call it (issue #1673)."""
        root = Path(__file__).resolve().parent.parent / "sova"
        scheduler_sources = sorted((root / "scheduler").glob("*.py"))
        offenders = [str(p.relative_to(root)) for p in scheduler_sources if "dispatch(" in p.read_text("utf-8")]
        run_tree = ast.parse((root / "cli" / "commands" / "run.py").read_text("utf-8"))
        watch_fn = next(n for n in run_tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_watch")
        if "dispatch" in ast.unparse(watch_fn):
            offenders.append("cli/commands/run.py:_watch")
        assert offenders == []

    def test_sova_watch_runs_the_shared_loop_for_its_project(self, tmp_path: Path) -> None:
        from sova.cli.app import app

        (tmp_path / ".claude").mkdir()
        built: dict[str, object] = {}

        async def run(self: WatchLoop) -> None:
            built["project_dir"] = self._project_dir

        with (
            patch.object(WatchLoop, "run", run),
            patch("sova.adapters.create_adapter", return_value=_adapter([])),
            patch("sova.runs.pool.set_project_dir") as set_dir,
        ):
            result = CliRunner().invoke(app, ["watch", "--project", str(tmp_path)])

        assert result.exit_code == 0, result.output
        assert built["project_dir"] == tmp_path.resolve()
        set_dir.assert_called_once_with(tmp_path.resolve())

    def test_sova_watch_has_no_force_flag(self, tmp_path: Path) -> None:
        from sova.cli.app import app

        result = CliRunner().invoke(app, ["watch", "--force", "--project", str(tmp_path)])

        assert result.exit_code == 2


class TestSettings:
    def test_the_scheduler_is_off_unless_turned_on(self) -> None:
        from sova.config.models import ServerConfig

        assert ServerConfig().scheduler_enabled is False

    def test_the_accept_label_defaults_to_a_non_state_label(self) -> None:
        assert WatchConfig().accept_label == "sova:accepted"

    def test_the_unread_source_config_key_is_gone(self) -> None:
        from sova.config.settings_meta import REGISTRY

        assert "config" not in TaskSourceConfig.model_fields
        assert "task_source.config" not in {s.key for s in REGISTRY}

    def test_the_pickup_settings_are_registered_and_say_what_they_scope(self) -> None:
        from sova.config.settings_meta import REGISTRY, key_requires_restart

        by_key = {s.key: s for s in REGISTRY}
        assert "watch.accept_label" in by_key
        for key in ("task_source.milestone", "task_source.labels"):
            assert key_requires_restart(key)


class TestFailures:
    async def test_a_start_that_raises_counts_as_an_error_and_starts_nothing(self, tmp_path: Path) -> None:
        loop = WatchLoop(config=_config(), adapter=_adapter([]), project_dir=tmp_path)

        with (
            patch("sova.scheduler.watch.start_agent", AsyncMock(side_effect=RuntimeError("boom"))),
            patch("sova.scheduler.watch.get_project_agents", return_value=_pool(tmp_path)),
        ):
            assert await loop.process_task(_task("42")) is False

        assert loop.health()["errors_total"] == 1
