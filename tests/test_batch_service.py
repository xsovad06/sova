"""Tests for sova.dashboard.services.batch_service."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig
from sova.dashboard.services.batch_service import (
    DEFAULT_CONCURRENCY,
    BatchJob,
    _active_batches,
    cancel_batch,
    get_active_batch,
    get_batch_status,
    start_batch,
    start_batch_run,
)

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def clear_batches():
    _active_batches.clear()
    yield
    _active_batches.clear()


def _mock_adapter(tasks: list[Task] | None = None) -> AsyncMock:
    adapter = AsyncMock()
    task_list = tasks or [
        Task(id="1", title="First", body="Body", state=TaskState.BACKLOG),
        Task(id="2", title="Second", body="Body", state=TaskState.BACKLOG),
    ]
    adapter.list_tasks.return_value = task_list
    adapter.get_task.side_effect = lambda tid: next((t for t in task_list if t.id == tid), None)
    return adapter


def _mock_config() -> ProjectConfig:
    return ProjectConfig(github_repo="test/repo", task_source={"type": "github"})


class TestBatchJobModel:
    def test_completed_count(self) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult

        job = BatchJob(
            batch_id="x",
            action="harden",
            results=[
                BatchItemResult(issue_id="1", status="done"),
                BatchItemResult(issue_id="2", status="failed"),
                BatchItemResult(issue_id="3", status="skipped"),
                BatchItemResult(issue_id="4", status="running"),
                BatchItemResult(issue_id="5", status="pending"),
            ],
        )
        assert job.completed_count == 3
        assert job.total == 5


class TestGetBatchStatus:
    def test_returns_none_for_unknown(self) -> None:
        assert get_batch_status("nonexistent") is None

    def test_returns_dict_for_known(self) -> None:
        job = BatchJob(batch_id="test1", action="triage", results=[])
        _active_batches["test1"] = job
        result = get_batch_status("test1")
        assert result is not None
        assert result["batch_id"] == "test1"


class TestCancelBatch:
    def test_cancel_unknown_returns_false(self) -> None:
        assert cancel_batch("nonexistent") is False

    def test_cancel_running_returns_true(self) -> None:
        job = BatchJob(batch_id="test2", action="triage", status="running", results=[])
        _active_batches["test2"] = job
        assert cancel_batch("test2") is True
        assert job.cancelled is True


class TestGetActiveBatch:
    def test_returns_none_when_all_done(self) -> None:
        _active_batches["done1"] = BatchJob(batch_id="done1", action="triage", status="done", results=[])
        assert get_active_batch() is None

    def test_returns_running_batch(self) -> None:
        _active_batches["run1"] = BatchJob(batch_id="run1", action="harden", status="running", results=[])
        result = get_active_batch()
        assert result is not None
        assert result["batch_id"] == "run1"
        assert result["action"] == "harden"


class TestStartBatch:
    @patch("sova.dashboard.services.batch_service._run_batch_triage")
    async def test_start_triage_returns_batch_id(self, mock_worker, tmp_path: Path) -> None:
        mock_worker.return_value = None
        batch_id = start_batch("triage", ["1", "2"], tmp_path)
        assert batch_id is not None
        assert len(batch_id) == 12
        assert batch_id in _active_batches
        job = _active_batches[batch_id]
        assert job.action == "triage"
        assert job.total == 2
        assert job.project_dir == tmp_path

    @patch("sova.dashboard.services.batch_service._run_batch_harden")
    async def test_harden_uses_default_concurrency(self, mock_worker, tmp_path: Path) -> None:
        mock_worker.return_value = None
        batch_id = start_batch("harden", ["1"], tmp_path)
        job = _active_batches[batch_id]
        assert job.max_concurrency == DEFAULT_CONCURRENCY["harden"]

    async def test_unknown_action_marks_failed(self, tmp_path: Path) -> None:
        batch_id = start_batch("unknown_action", ["1"], tmp_path)
        job = _active_batches[batch_id]
        assert job.status == "done"
        assert all(r.status == "failed" for r in job.results)


class TestBatchTriage:
    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.roles.triage.TriageRole")
    async def test_triage_processes_all_issues(
        self, mock_role_cls, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_triage

        adapter = _mock_adapter()
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()

        mock_role = mock_role_cls.return_value
        mock_assessment = AsyncMock()
        mock_assessment.suitability = "ready"
        mock_role.heuristic_assess = MagicMock(return_value=mock_assessment)
        mock_role.SUITABILITY_LABELS = {"ready": "agent:ready"}
        mock_role.apply_suitability_label = AsyncMock()
        mock_role.allowed_input_states = frozenset({TaskState.BACKLOG})
        mock_role._build_assessment_comment.return_value = "Assessment comment"

        job = BatchJob(
            batch_id="t1",
            action="triage",
            results=[
                BatchItemResult(issue_id="1"),
                BatchItemResult(issue_id="2"),
            ],
        )

        await _run_batch_triage(job, tmp_path)

        assert job.status == "done"
        assert all(r.status == "done" for r in job.results)
        assert mock_role.heuristic_assess.call_count == 2
        assert mock_role.apply_suitability_label.await_count == 2
        assert adapter.transition_state.call_count == 2

    @pytest.mark.parametrize("runner", ["_run_batch_triage", "_run_batch_harden"])
    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    async def test_an_ended_batch_drops_the_cached_tracker_list_before_it_reads_as_done(
        self, mock_init_db, runner: str, tmp_path: Path, monkeypatch
    ) -> None:
        """The Work page re-reads GET /queue/untriaged when it sees the batch end: a list cached from before the
        batch would offer the issues it just triaged for a second triage. The setup fails here (no model call, no
        tracker write), which still ends the batch: the drop must not depend on the items succeeding."""
        from sova.dashboard.services import batch_service, queue_service
        from sova.dashboard.services.batch_service import BatchItemResult

        mock_init_db.side_effect = RuntimeError("setup failed")
        monkeypatch.setattr(queue_service, "_queue_cache", {str(tmp_path): (queue_service.time.monotonic(), [])})
        monkeypatch.setattr(queue_service, "_queue_cache_generation", {})
        job = BatchJob(batch_id="c1", action="triage", results=[BatchItemResult(issue_id="1")])
        status_at_invalidation = []
        real = batch_service.invalidate_queue_cache

        def record(project_dir: Path) -> None:
            status_at_invalidation.append(job.status)
            real(project_dir)

        kwargs = {"skip_triage": True} if runner == "_run_batch_harden" else {}
        with patch.object(batch_service, "invalidate_queue_cache", side_effect=record):
            await getattr(batch_service, runner)(job, tmp_path, **kwargs)

        assert job.status == "done"
        assert job.results[0].status == "failed"
        assert status_at_invalidation == ["running"], "the cache is dropped before the batch reads as ended"
        assert str(tmp_path) not in queue_service._queue_cache

    @pytest.mark.parametrize(
        ("suitability", "expected"),
        [("ready", TaskState.TRIAGED), ("needs_spec", TaskState.NEEDS_SPEC), ("human_only", TaskState.HUMAN_ONLY)],
    )
    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    async def test_triage_transitions_to_the_verdict_state(
        self,
        mock_create_adapter,
        mock_config,
        mock_init_db,
        suitability: str,
        expected: TaskState,
        tmp_path: Path,
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_triage
        from sova.roles.base import TaskAssessment
        from sova.roles.triage import TriageRole

        adapter = _mock_adapter()
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()
        assessment = TaskAssessment(suitability=suitability, confidence=0.9, reasoning="r")
        job = BatchJob(batch_id="t3", action="triage", results=[BatchItemResult(issue_id="1")])

        with patch.object(TriageRole, "heuristic_assess", return_value=assessment):
            await _run_batch_triage(job, tmp_path)

        assert job.results[0].status == "done"
        adapter.transition_state.assert_awaited_once_with("1", expected)

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.roles.triage.TriageRole")
    async def test_triage_skips_non_backlog(
        self, mock_role_cls, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_triage

        tasks = [
            Task(id="1", title="Triaged", body="Body", state=TaskState.TRIAGED),
        ]
        adapter = _mock_adapter(tasks)
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()

        job = BatchJob(
            batch_id="t2",
            action="triage",
            results=[BatchItemResult(issue_id="1")],
        )

        await _run_batch_triage(job, tmp_path)

        assert job.results[0].status == "skipped"
        mock_role_cls.return_value.heuristic_assess.assert_not_called()

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.roles.triage.TriageRole")
    async def test_triage_cancel_skips_remaining(
        self, mock_role_cls, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_triage

        adapter = _mock_adapter()
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()

        mock_role = mock_role_cls.return_value
        mock_assessment = AsyncMock()
        mock_assessment.suitability = "ready"
        mock_role.heuristic_assess = MagicMock(return_value=mock_assessment)
        mock_role.SUITABILITY_LABELS = {"ready": "agent:ready"}
        mock_role.apply_suitability_label = AsyncMock()
        mock_role.allowed_input_states = frozenset({TaskState.BACKLOG})
        mock_role._build_assessment_comment.return_value = "Assessment"

        job = BatchJob(
            batch_id="t3",
            action="triage",
            results=[
                BatchItemResult(issue_id="1"),
                BatchItemResult(issue_id="2"),
            ],
            cancelled=True,
        )

        await _run_batch_triage(job, tmp_path)

        assert job.status == "cancelled"
        assert all(r.status == "skipped" for r in job.results)


class TestBatchHarden:
    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_skips_ineligible_state(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden

        tasks = [
            Task(id="1", title="Done", body="Body", state=TaskState.DONE),
        ]
        adapter = _mock_adapter(tasks)
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()

        job = BatchJob(
            batch_id="h2",
            action="harden",
            results=[BatchItemResult(issue_id="1")],
        )

        await _run_batch_harden(job, tmp_path, skip_triage=False)

        assert job.results[0].status == "skipped"
        mock_invoke.assert_not_called()

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_retriage_applies_suitability_label(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        """Re-triage after hardening labels the issue and strips the stale exclusive label."""
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden
        from sova.llm.models import LLMResult

        tasks = [
            Task(
                id="1",
                title="[Spike] Explore caching",
                body="Body",
                state=TaskState.BACKLOG,
                labels=["type:task", "agent:ready"],
            ),
        ]
        adapter = _mock_adapter(tasks)
        mock_create_adapter.return_value = adapter
        config = _mock_config()
        config.triage.interactive_title_prefixes = ["[Spike]"]
        mock_config.return_value = config
        mock_invoke.return_value = LLMResult(text="## Objective\nEnriched content", model="claude")

        job = BatchJob(
            batch_id="h3",
            action="harden",
            results=[BatchItemResult(issue_id="1")],
        )

        await _run_batch_harden(job, tmp_path, skip_triage=False)

        assert job.results[0].status == "done"
        assert job.results[0].detail == "Hardened, re-triaged: interactive"
        adapter.remove_label.assert_awaited_once_with("1", "agent:ready")
        adapter.add_label.assert_awaited_once_with("1", "agent:interactive-recommended")

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_retriage_moves_a_needs_spec_issue_to_triaged_on_a_ready_verdict(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        """The stale needs_spec state is cleared through the same transition the CLI harden path writes."""
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden
        from sova.llm.models import LLMResult

        tasks = [
            Task(
                id="1",
                title="Fix bug",
                body="Body",
                state=TaskState.NEEDS_SPEC,
                labels=["agent:ready", "agent:needs-spec"],
            ),
        ]
        adapter = _mock_adapter(tasks)
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()
        mock_invoke.return_value = LLMResult(text="## Objective\nEnriched content", model="claude")
        job = BatchJob(batch_id="h6", action="harden", results=[BatchItemResult(issue_id="1")])

        with patch("sova.roles.triage.TriageRole.heuristic_assess") as assess:
            assess.return_value.suitability = "ready"
            await _run_batch_harden(job, tmp_path, skip_triage=False)

        assert job.results[0].status == "done"
        adapter.transition_state.assert_awaited_once_with("1", TaskState.TRIAGED)

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_retriage_failure_keeps_item_done(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        """A label write failure is best-effort: hardening already succeeded."""
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden
        from sova.llm.models import LLMResult

        tasks = [Task(id="1", title="Fix bug", body="Body", state=TaskState.BACKLOG)]
        adapter = _mock_adapter(tasks)
        adapter.add_label.side_effect = RuntimeError("label API down")
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()
        mock_invoke.return_value = LLMResult(text="Enriched content", model="claude")

        job = BatchJob(
            batch_id="h5",
            action="harden",
            results=[BatchItemResult(issue_id="1")],
        )

        await _run_batch_harden(job, tmp_path, skip_triage=False)

        assert job.results[0].status == "done"
        assert job.results[0].detail == "Hardened, re-triage failed"
        adapter.edit_body.assert_awaited_once()

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_empty_llm_result_marks_failed(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden
        from sova.llm.models import LLMResult

        tasks = [Task(id="1", title="First", body="Body", state=TaskState.BACKLOG)]
        adapter = _mock_adapter(tasks)
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()
        mock_invoke.return_value = LLMResult(text="   \n  ", model="claude")

        job = BatchJob(
            batch_id="h6",
            action="harden",
            results=[BatchItemResult(issue_id="1")],
        )

        await _run_batch_harden(job, tmp_path, skip_triage=False)

        assert job.results[0].status == "failed"
        assert job.results[0].detail == "LLM returned empty result"
        adapter.edit_body.assert_not_awaited()

    @patch("sova.db.session.init_db", new_callable=AsyncMock)
    @patch("sova.dashboard.services.batch_service.load_config")
    @patch("sova.adapters.create_adapter")
    @patch("sova.llm.client.invoke", new_callable=AsyncMock)
    async def test_harden_cancel_skips_remaining(
        self, mock_invoke, mock_create_adapter, mock_config, mock_init_db, tmp_path: Path
    ) -> None:
        from sova.dashboard.services.batch_service import BatchItemResult, _run_batch_harden

        adapter = _mock_adapter([Task(id="1", title="First", body="Body", state=TaskState.BACKLOG)])
        mock_create_adapter.return_value = adapter
        mock_config.return_value = _mock_config()

        job = BatchJob(
            batch_id="h8",
            action="harden",
            results=[BatchItemResult(issue_id="1")],
        )
        job.cancelled = True

        await _run_batch_harden(job, tmp_path, skip_triage=True)

        assert job.status == "cancelled"
        assert job.results[0].status == "skipped"
        assert job.results[0].detail == "Cancelled"
        mock_invoke.assert_not_called()


class TestStartBatchRun:
    async def test_empty_issues_returns_error(self, tmp_path: Path) -> None:
        result = await start_batch_run([], tmp_path)
        assert "error" in result
