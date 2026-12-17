"""agent outcome validation: command and pipeline outcomes, PR pushed and diff guards.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from sova.dashboard.services import work_refresh_service
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.ipc.control import EXIT_OUTCOME_UNKNOWN

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows", "migrated_db_from_template")


# ---------------------------------------------------------------------------
# Verdict parsing from output lines
# ---------------------------------------------------------------------------


class TestCommandOutcomeValidation:
    """_validate_command_outcome checks whether command runs produced expected outcomes."""

    @pytest.mark.parametrize(
        "role",
        [
            pytest.param("developer", id="non-command-role"),
            pytest.param("command:some-other-command", id="unknown-command"),
        ],
    )
    async def test_role_skipped(self, role: str) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = role
        result = await _validate_command_outcome(1, agent)
        assert result.failure_reason is None

    @pytest.mark.parametrize("command", ["rearrange-commits", "pr"])
    async def test_squash_command_dispatches_to_diff_guard(self, command: str) -> None:
        """rearrange-commits and pr both rewrite history by soft-resetting and recommitting.

        Neither has an address-pr-style push tier to confirm first (rearrange-commits
        never pushes, and pr may be creating the PR), so _COMMAND_VALIDATORS must route
        each straight to _check_pr_diff_guard rather than leaving it unguarded like an
        unknown command (issue #1251).
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import OutcomeValidation, _validate_command_outcome
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = f"command:{command}"

        with patch(
            "sova.runs.outcome._check_pr_diff_guard",
            new_callable=AsyncMock,
            return_value=OutcomeValidation(f"{command} possible silent revert: shared.py"),
        ) as mock_guard:
            result = await _validate_command_outcome(1, agent)

        mock_guard.assert_awaited_once_with(agent)
        assert result.failure_reason is not None
        assert "silent revert" in result.failure_reason

    async def test_address_pr_without_baseline_or_summary_fails(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="310", role="command:address-pr", status="done", pr_number=100)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="All findings already addressed."))
            session.add(OutputLine(task_run_id=run_id, line_number=2, text="Tests pass. Summary complete."))

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 100
        agent.pre_run_sha = None
        agent.project_dir = None
        agent.started_at_utc = datetime(2026, 12, 9, tzinfo=timezone.utc)
        payload = json.dumps({"headRefOid": "abc123", "reviews": []})
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(payload, False)):
            result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason == (
            "address-pr exited before posting the address summary for PR #100 (no PR head baseline was captured)"
        )
        assert not result.network_blocked, "a PR read showing no summary is a fact, recorded failed as with a baseline"

    async def test_address_pr_output_claim_is_not_push_evidence(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="311", role="command:address-pr", status="done", pr_number=101)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="Fixed all findings."))
            session.add(OutputLine(task_run_id=run_id, line_number=2, text="Committed: fix(core): address review"))
            session.add(OutputLine(task_run_id=run_id, line_number=3, text="git push --force-with-lease"))

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 101
        agent.pre_run_sha = None
        agent.project_dir = None
        agent.started_at_utc = datetime(2026, 12, 9, tzinfo=timezone.utc)
        payload = json.dumps({"headRefOid": "abc123", "reviews": []})
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(payload, False)):
            result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is not None
        assert "exited before posting the address summary" in result.failure_reason

    async def test_address_pr_passes_when_pr_head_changed(self) -> None:
        """A changed remote PR head confirms that this run pushed."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _VALID, _validate_command_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="312", role="command:address-pr", status="done", pr_number=102)
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 102
        agent.pre_run_sha = "aaa111"
        agent.project_dir = None
        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["some output"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(True, False),
            ),
            patch(
                "sova.runs.outcome._check_address_summary",
                new_callable=AsyncMock,
                return_value=(True, False),
            ),
            patch("sova.runs.outcome._check_pr_diff_guard", new_callable=AsyncMock, return_value=_VALID),
        ):
            result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is None

    async def test_address_pr_fails_when_pr_head_unchanged(self) -> None:
        """An unchanged remote PR head proves this run made no push."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="313", role="command:address-pr", status="done", pr_number=103)
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 103
        agent.pre_run_sha = "aaa111"
        agent.project_dir = None
        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["some output"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(False, False),
            ),
        ):
            result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is not None
        assert "without pushing" in result.failure_reason

    async def test_review_pr_fails_without_post_evidence(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="312", role="command:review-pr", status="done", pr_number=102)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="Reviewed the code."))
            session.add(OutputLine(task_run_id=run_id, line_number=2, text="Verdict: Approve: looks good"))

        agent = MagicMock(spec=AgentState)
        agent.role = "command:review-pr"
        agent.pr_number = 102
        agent.project_dir = None
        result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is not None
        assert "without posting a review" in result.failure_reason

    async def test_review_pr_passes_with_post_evidence(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="313", role="command:review-pr", status="done", pr_number=103)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="Analysis complete."))
            session.add(
                OutputLine(
                    task_run_id=run_id,
                    line_number=2,
                    text="Review posted at: https://github.com/org/repo/pull/103#pullrequestreview-123",
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:review-pr"
        agent.pr_number = 103
        agent.project_dir = None
        result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is None

    async def test_no_output_lines_fails_validation(self) -> None:
        """When no output lines exist, fail-closed: agent never ran meaningfully."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_command_outcome
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="314", role="command:address-pr", status="done", pr_number=104)
            session.add(run)
            await session.flush()
            run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 104
        agent.pre_run_sha = None
        agent.project_dir = None
        result = await _validate_command_outcome(run_id, agent)
        assert result.failure_reason is not None
        assert "no output" in result.failure_reason


class TestReviewPrVerdictPersistence:
    """_validate_review_pr extracts verdict marker and persists handoff_json."""

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            pytest.param(
                ["some output", "<!-- sova-review: approve -->", "more output"], ("approve", None), id="approve"
            ),
            pytest.param(["<!-- sova-review: revise -->"], ("revise", None), id="revise"),
            pytest.param(["<!-- sova-review: block -->"], ("block", None), id="block"),
            pytest.param(["<!-- sova-review: APPROVE -->"], ("approve", None), id="case-insensitive"),
            pytest.param(
                ["<!-- sova-review: approve -->", "<!-- sova-review: revise -->"], ("revise", None), id="last-wins"
            ),
            pytest.param(
                ["<!-- sova-review: approve --> <!-- sova-review: revise -->"],
                ("revise", None),
                id="same-line-last-wins",
            ),
            pytest.param(["<!--  sova-review:  approve  -->"], ("approve", None), id="extra-whitespace"),
            pytest.param(["<!-- sova-review: revise sha=abc1234 -->"], ("revise", "abc1234"), id="captures-sha"),
        ],
    )
    async def test_extract_marker(self, lines: list[str], expected: tuple[str, str | None]) -> None:
        from sova.runs.outcome import _extract_review_verdict_marker

        assert _extract_review_verdict_marker(lines) == expected

    async def test_extract_marker_none_when_absent(self) -> None:
        from sova.runs.outcome import _extract_review_verdict_marker

        lines = ["no marker here", "just regular output"]
        assert _extract_review_verdict_marker(lines) is None

    async def test_persist_writes_handoff_json_approve(self) -> None:
        from sova.runs.outcome import _persist_review_verdict

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=200)
            session.add(run)
            await session.flush()
            run_id = run.id

        await _persist_review_verdict(run_id, "approve", None)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json is not None
            assert run.handoff_json["next_action"] == "approve"
            assert run.handoff_json["pending_findings"] == []

    async def test_persist_writes_handoff_json_revise(self) -> None:
        from sova.runs.outcome import _persist_review_verdict

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=201)
            session.add(run)
            await session.flush()
            run_id = run.id

        await _persist_review_verdict(run_id, "revise", None)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json is not None
            assert run.handoff_json["next_action"] == "address_review"

    async def test_persist_writes_handoff_json_block(self) -> None:
        from sova.runs.outcome import _persist_review_verdict

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=202)
            session.add(run)
            await session.flush()
            run_id = run.id

        await _persist_review_verdict(run_id, "block", None)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json["next_action"] == "address_review"

    async def test_persist_writes_review_head_sha_metadata(self) -> None:
        from sova.runs.outcome import _persist_review_verdict

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=209)
            session.add(run)
            await session.flush()
            run_id = run.id

        await _persist_review_verdict(run_id, "revise", None, sha="abc1234")

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json["metadata"]["review_head_sha"] == "abc1234"

    async def test_persist_skips_when_handoff_already_set(self) -> None:
        from sova.runs.outcome import _persist_review_verdict

        existing = {"next_action": "approve", "pending_findings": []}
        session = await get_session()
        async with session.begin():
            run = TaskRun(
                issue_number="359",
                role="command:review-pr",
                status="done",
                pr_number=203,
                handoff_json=existing,
            )
            session.add(run)
            await session.flush()
            run_id = run.id

        await _persist_review_verdict(run_id, "revise", None)

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json["next_action"] == "approve"

    async def test_validate_review_pr_persists_verdict_from_marker(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=204)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="<!-- sova-review: revise sha=deadbeef -->"))
            session.add(
                OutputLine(
                    task_run_id=run_id,
                    line_number=2,
                    text="Review posted at: https://github.com/org/repo/pull/204#pullrequestreview-456",
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:review-pr"
        agent.pr_number = 204
        agent.project_dir = None

        result = await _validate_review_pr(run_id, agent)
        assert result.failure_reason is None

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json is not None
            assert run.handoff_json["next_action"] == "address_review"
            assert run.handoff_json["metadata"]["review_head_sha"] == "deadbeef"

    async def test_validate_review_pr_no_marker_defaults_to_revise(self) -> None:
        """Without a sova-review marker, there's nothing left to parse: default to revise."""
        from unittest.mock import MagicMock

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=205)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(OutputLine(task_run_id=run_id, line_number=1, text="Verdict: Approve"))
            session.add(
                OutputLine(
                    task_run_id=run_id,
                    line_number=2,
                    text="Review posted successfully via pullRequestReview API",
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:review-pr"
        agent.pr_number = 205
        agent.project_dir = None

        result = await _validate_review_pr(run_id, agent)
        assert result.failure_reason is None

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json is not None
            assert run.handoff_json["next_action"] == "address_review"

    async def test_validate_review_pr_no_verdict_defaults_to_revise(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import OutputLine
        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            run = TaskRun(issue_number="359", role="command:review-pr", status="done", pr_number=206)
            session.add(run)
            await session.flush()
            run_id = run.id

            session.add(
                OutputLine(
                    task_run_id=run_id,
                    line_number=1,
                    text="Review posted at: https://github.com/org/repo/pull/206#pullrequestreview-789",
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:review-pr"
        agent.pr_number = 206
        agent.project_dir = None

        result = await _validate_review_pr(run_id, agent)
        assert result.failure_reason is None

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.handoff_json is not None
            assert run.handoff_json["next_action"] == "address_review"

    async def test_validate_review_pr_fails_when_no_pr_number(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = None
        agent.project_dir = None

        result = await _validate_review_pr(1, agent)
        assert result.failure_reason == "review-pr run has no associated PR number"

    async def test_validate_review_pr_fails_when_no_output(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 300
        agent.project_dir = None

        with patch("sova.runs.outcome._fetch_output_lines", return_value=None):
            result = await _validate_review_pr(1, agent)  # run_id is arbitrary; mock bypasses DB
        assert result.failure_reason == "review-pr has no recorded output"

    async def test_validate_review_pr_fails_when_no_post_evidence(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _validate_review_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.project_dir = None

        with patch(
            "sova.runs.outcome._fetch_output_lines",
            return_value=["some unrelated output", "no evidence here"],
        ):
            result = await _validate_review_pr(1, agent)
        assert result.failure_reason == "review-pr completed without posting a review on GitHub"


class TestValidateMergeCommand:
    """_validate_merge_command catches integrate-pr runs that exit

    cleanly without actually merging the PR. For example, a headless agent
    that backgrounds the CI-poll loop and then ends its turn believing
    something will resume it later.
    """

    async def test_skips_when_no_pr_number(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = None

        assert (await _validate_merge_command(1, agent)).failure_reason is None

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param("MERGED", id="pr-merged"),
            # A CLOSED (not merged) PR is the command's own documented early-stop, not a failure.
            pytest.param("CLOSED", id="pr-closed"),
        ],
    )
    async def test_passes_when_pr_finished(self, state: str) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 955
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        mock_status = MagicMock(state=state)
        with (
            patch("sova.runs.outcome.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status),
        ):
            assert (await _validate_merge_command(1, agent)).failure_reason is None

    async def test_fails_when_pr_still_open(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 955
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        mock_status = MagicMock(state="OPEN")
        with (
            patch("sova.runs.outcome.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status),
        ):
            result = await _validate_merge_command(1, agent)
        assert result.failure_reason == "integrate-pr exited without merging PR #955 (state=OPEN)"

    async def test_passes_when_open_but_actively_queued(self, tmp_path: Path) -> None:
        """An enqueued PR is tracked by MergeQueueMonitor independently; not a failure."""
        from datetime import datetime, timezone
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.db.models import MergeQueueEntry
        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            session.add(
                MergeQueueEntry(
                    pr_number=956,
                    repo="owner/repo",
                    issue_number="915",
                    project_dir=str(tmp_path),
                    enqueued_at=datetime.now(timezone.utc),
                    github_user="user",
                    branch_name="feat/issue-915",
                    status="queued",
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 956
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        mock_status = MagicMock(state="OPEN")
        with (
            patch("sova.runs.outcome.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status),
        ):
            assert (await _validate_merge_command(1, agent)).failure_reason is None

    async def test_open_with_resolved_queue_entry_still_fails(self, tmp_path: Path) -> None:
        """A resolved (merged/ejected) queue entry no longer excuses an open PR."""
        from datetime import datetime, timezone
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.db.models import MergeQueueEntry
        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        session = await get_session()
        async with session.begin():
            session.add(
                MergeQueueEntry(
                    pr_number=957,
                    repo="owner/repo",
                    issue_number="916",
                    project_dir=str(tmp_path),
                    enqueued_at=datetime.now(timezone.utc),
                    github_user="user",
                    branch_name="feat/issue-916",
                    status="ejected",
                    resolved_at=datetime.now(timezone.utc),
                )
            )

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 957
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        mock_status = MagicMock(state="OPEN")
        with (
            patch("sova.runs.outcome.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status),
        ):
            result = await _validate_merge_command(1, agent)
        assert result.failure_reason == "integrate-pr exited without merging PR #957 (state=OPEN)"

    async def test_fails_open_on_gh_api_error(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 955
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="owner/repo", github_user="user")
        with (
            patch("sova.runs.outcome.load_config", return_value=mock_cfg),
            patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, side_effect=RuntimeError("not found")),
        ):
            assert (await _validate_merge_command(1, agent)).failure_reason is None

    async def test_skips_when_no_github_repo_configured(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _validate_merge_command
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:integrate-pr"
        agent.pr_number = 955
        agent.project_dir = None

        mock_cfg = MagicMock(github_repo="")
        with patch("sova.runs.outcome.load_config", return_value=mock_cfg):
            assert (await _validate_merge_command(1, agent)).failure_reason is None


class TestTriageOutcome:
    @pytest.mark.usefixtures("no_tracker_rollback")
    @pytest.mark.parametrize(
        ("exit_code", "wrapped", "tracker_state", "labels", "expected_error"),
        [
            pytest.param(0, False, "triaged", ["agent:triaged"], None, id="researchable"),
            pytest.param(0, False, "needs_spec", ["agent:needs-spec"], None, id="needs-spec-verdict"),
            pytest.param(0, False, "human_only", ["agent:human-only"], None, id="human-only-verdict"),
            pytest.param(0, False, "needs_spec", [], "tracker", id="jira-status-without-triage-label"),
            pytest.param(0, False, "backlog", [], "tracker", id="tracker-write-not-visible"),
            pytest.param(0, False, None, [], "verify", id="tracker-timeout"),
            pytest.param(1, False, "triaged", ["agent:triaged"], "code 1", id="direct-exit-failed"),
            pytest.param(EXIT_OUTCOME_UNKNOWN, False, "triaged", ["agent:triaged"], "Outcome unknown", id="lost-exit"),
            pytest.param(0, True, "triaged", ["agent:triaged"], "wrapper", id="nested-exit-1-wrapper-exit-0"),
        ],
    )
    async def test_finish_requires_cli_success_and_tracker_evidence(
        self,
        exit_code: int,
        wrapped: bool,
        tracker_state: str | None,
        labels: list[str],
        expected_error: str | None,
        tmp_path: Path,
    ) -> None:
        import asyncio
        from unittest.mock import AsyncMock, Mock, patch

        from sova.adapters.base import Task, TaskState
        from sova.ipc.codex import CodexStreamParser
        from sova.roles.dispatcher import role_for_state
        from sova.runs import finalize as agent_finalize
        from sova.runs import output as agent_output
        from sova.runs import recovery as agent_recovery
        from sova.runs.pool import AgentState, ProjectAgents

        async with await get_session(project_dir=tmp_path) as session, session.begin():
            run = TaskRun(issue_number="53014", role="triage", status="running", current_step="agent")
            session.add(run)
            await session.flush()
            run_id = run.id

        async def stdout_lines() -> AsyncIterator[str]:
            yield json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "command": f"sova run 53014 --run-id {run_id} --role triage",
                        "exit_code": 1,
                        "aggregated_output": "macOS Keychain returned -50 for the Jira API token",
                    },
                }
            )
            yield json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}})

        process = Mock(wait=AsyncMock(return_value=exit_code), termination_record=None)
        agent = AgentState(run_id=run_id, issue="53014", role="triage", process=process, project_dir=tmp_path)
        if wrapped:
            process.stdout_lines = stdout_lines
            agent.runtime_name = "codex"
            agent.stream_parser = CodexStreamParser()
            agent.reader_task = asyncio.create_task(agent_output._read_output(agent))
        pa = ProjectAgents(project_dir=tmp_path, agents={run_id: agent})
        adapter = Mock(close=AsyncMock())
        if tracker_state is None:
            adapter.get_task = AsyncMock(side_effect=TimeoutError("tracker timed out"))
        else:
            task = Task("RHCLOUD-53014", "Triage", state=TaskState(tracker_state), labels=labels)
            adapter.get_task = AsyncMock(return_value=task)

        with (
            patch("sova.adapters.create_adapter", return_value=adapter),
            patch.object(work_refresh_service, "invalidate_work_item_caches"),
            patch("sova.runs.handoff._process_auto_handoff", new_callable=AsyncMock) as auto_handoff,
            patch("sova.ipc.notifications.notify") as notify,
        ):
            await agent_finalize._wait_and_finalize(pa, agent)

        async with await get_session(project_dir=tmp_path) as session:
            run = await session.get(TaskRun, run_id)
        assert run is not None
        if exit_code == EXIT_OUTCOME_UNKNOWN or tracker_state is None:
            assert run.status == pa.recently_completed[-1].status == "interrupted"
            assert expected_error in run.error_message
            agent_recovery.rollback_issue_state.assert_not_awaited()
            auto_handoff.assert_not_awaited()
            notify.assert_not_called()
        elif expected_error:
            assert run.status == pa.recently_completed[-1].status == "failed"
            assert expected_error in run.error_message
            assert "failed" in notify.call_args.kwargs["subtitle"]
            auto_handoff.assert_not_awaited()
        else:
            assert run.status == pa.recently_completed[-1].status == "done"
            assert run.error_message is None
            assert "finished" in notify.call_args.kwargs["subtitle"]
            adapter.get_task.assert_awaited_once_with("53014")
            if tracker_state == "triaged":
                assert role_for_state(task.state) == "researcher"
        if wrapped:
            assert agent.stream_failure is None
            assert any("exit 1" in line for line in agent.output_lines)

    @pytest.mark.parametrize(
        ("triage", "needs_tracker"),
        [
            pytest.param({"mode": "dry_run"}, False, id="dry-run"),
            pytest.param({"write_transition": False}, False, id="transition-disabled"),
            pytest.param({}, True, id="transition-enabled"),
        ],
    )
    async def test_missing_jira_token_only_blocks_verification_when_a_transition_is_expected(
        self, triage: dict[str, object], needs_tracker: bool, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from sova.config.models import ProjectConfig, TaskSourceConfig, TriageConfig
        from sova.runs import outcome
        from sova.runs.pool import AgentState

        cfg = ProjectConfig(task_source=TaskSourceConfig(type="jira"), triage=TriageConfig(**triage))
        agent = AgentState(run_id=1, issue="53014", role="triage", process=None, project_dir=tmp_path)
        with patch.object(outcome, "load_config", return_value=cfg):
            result = await outcome._validate_triage_outcome(1, agent)

        if needs_tracker:
            assert result.failure_reason is not None
            assert "Jira API token" in result.failure_reason
            assert result.network_blocked
        else:
            assert result.failure_reason is None
            assert not result.network_blocked

    async def test_github_tracker_verification_refuses_ambient_auth(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.adapters import github
        from sova.config.models import ProjectConfig
        from sova.runs import outcome
        from sova.runs.pool import AgentState

        cfg = ProjectConfig(github_user="configured", github_repo="owner/repo")
        agent = AgentState(run_id=1, issue="53014", role="triage", process=None, project_dir=tmp_path)
        with (
            patch.object(outcome, "load_config", return_value=cfg),
            patch.object(github, "resolve_gh_env", AsyncMock(return_value=None)),
            patch.object(github, "run", AsyncMock()) as gh,
        ):
            result = await outcome._validate_triage_outcome(1, agent)

        assert result.network_blocked
        assert result.failure_reason is not None
        gh.assert_not_awaited()


class TestPipelineOutcomeValidation:
    """_validate_pipeline_outcome checks whether pipeline roles executed their workflows."""

    @pytest.mark.parametrize(
        "role",
        [
            pytest.param("command:address-pr", id="command-role"),
            pytest.param("reviewer", id="non-pipeline-role"),
            pytest.param(None, id="none-role"),
        ],
    )
    async def test_role_skipped(self, role: str | None) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = role
        result = await _validate_pipeline_outcome(1, agent)
        assert result is None

    async def test_developer_pipeline_bypassed(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="400",
                    role="developer",
                    status="done",
                    current_step="agent",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result
        assert "no PR was created" in result

    async def test_researcher_pipeline_bypassed(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="401",
                    role="researcher",
                    status="done",
                    current_step="agent",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "researcher"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result
        assert "no PR was created" not in result

    async def test_planner_pipeline_bypassed(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="402",
                    role="planner",
                    status="done",
                    current_step="agent",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "planner"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result

    @pytest.mark.parametrize(
        ("current_step", "pr_number", "steps"),
        [
            pytest.param(
                "create_pr", 42, [("develop", "done"), ("create_pr", "done")], id="developer-pipeline-ran-successfully"
            ),
            # Only early steps (before commit) ran: legitimate early stop, not a failure.
            pytest.param("assess", None, [("sync", "done"), ("assess", "done")], id="no-commit-step-no-pr-ok"),
            # Commit step with non-done status should not trigger the check.
            pytest.param("commit", None, [("develop", "done"), ("commit", "failed")], id="commit-failed-no-downgrade"),
        ],
    )
    async def test_developer_outcome_valid(
        self, current_step: str, pr_number: int | None, steps: list[tuple[str, str]]
    ) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="403",
                    role="developer",
                    status="done",
                    current_step=current_step,
                    pr_number=pr_number,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                for step_name, step_status in steps:
                    session.add(StepExecution(task_run_id=run_id, step_name=step_name, status=step_status))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_developer_pipeline_ran_no_pr_after_create_pr(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="404",
                    role="developer",
                    status="done",
                    current_step="push",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="create_pr", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline incomplete" in result

    async def test_developer_early_step_no_pr_ok(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="405",
                    role="developer",
                    status="done",
                    current_step="develop",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_sentinel_cleared_zero_steps(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="406",
                    role="developer",
                    status="done",
                    current_step=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_sentinel_active_with_steps(self) -> None:
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="407",
                    role="developer",
                    status="done",
                    current_step="agent",
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_logs_prompt_on_bypass(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="412",
                    role="developer",
                    status="done",
                    current_step="agent",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        agent.prompt = "Run sova run 99 --run-id 500"

        with patch("sova.runs.outcome.log") as mock_log:
            result = await _validate_pipeline_outcome(run_id, agent)

        assert result is not None
        assert "Pipeline bypassed" in result
        mock_log.warning.assert_called_once()
        call_args = mock_log.warning.call_args
        assert call_args[0][0] == "validate_pipeline.bypass_diagnostic"
        assert "Run sova run 99" in call_args[1]["prompt_sent"]

    async def test_developer_commit_done_no_push_no_pr(self) -> None:
        """Commit step ran but push/create_pr did not: pipeline stopped mid-flight."""
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="450",
                    role="developer",
                    status="done",
                    current_step="commit",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="commit", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "committed code but never pushed" in result

    async def test_developer_commit_done_with_pr_ok(self) -> None:
        """Commit step ran and pr_number is set: not a mid-flight stop."""
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="451",
                    role="developer",
                    status="done",
                    current_step="create_pr",
                    pr_number=99,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="develop", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="commit", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="push", status="done"))
                session.add(StepExecution(task_run_id=run_id, step_name="create_pr", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_researcher_commit_check_not_applied(self) -> None:
        """Researcher role should not trigger the commit-without-push check."""
        from unittest.mock import MagicMock

        from sova.db.models import StepExecution
        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="453",
                    role="researcher",
                    status="done",
                    current_step="research",
                    pr_number=None,
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(StepExecution(task_run_id=run_id, step_name="research", status="done"))

        agent = MagicMock(spec=AgentState)
        agent.role = "researcher"
        agent.project_dir = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is None

    async def test_bypass_message_includes_diagnostics(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="832",
                    role="researcher",
                    status="done",
                    current_step="agent",
                    worktree_path=str(tmp_path / "worktree" / "42"),
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "researcher"
        agent.project_dir = tmp_path / "project"
        agent.prompt = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result
        assert f"worktree={tmp_path / 'worktree' / '42'}" in result
        assert f"project_dir={tmp_path / 'project'}" in result
        assert "started_at=" in result

    async def test_bypass_message_omits_empty_diagnostics(self) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="833",
                    role="researcher",
                    status="done",
                    current_step="agent",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "researcher"
        agent.project_dir = None
        agent.prompt = None
        result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result
        assert "started_at=" in result
        assert "worktree=" not in result


class TestReadFileHandoff:
    def test_returns_none_when_no_file(self, tmp_path: Path) -> None:
        from sova.runs.db import _read_file_handoff

        assert _read_file_handoff(tmp_path) is None

    def test_reads_valid_handoff(self, tmp_path: Path) -> None:
        import json

        from sova.runs.db import _read_file_handoff

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        handoff = {
            "id": "test",
            "source": "reviewer",
            "status": "awaiting_action",
            "issue": "42",
            "pr_number": 99,
            "summary": "test",
            "details": {"next_action": "address_review", "findings": [{"severity": 5}]},
            "next_actions": [],
        }
        (control_dir / "handoff.json").write_text(json.dumps(handoff))

        result = _read_file_handoff(tmp_path)
        assert result is not None
        assert result["issue"] == "42"
        assert result["pr_number"] == 99
        assert result["details"]["next_action"] == "address_review"
        assert result["source"] == "reviewer"

    def test_returns_none_on_corrupt_json(self, tmp_path: Path) -> None:
        from sova.runs.db import _read_file_handoff

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text("not json")

        assert _read_file_handoff(tmp_path) is None


# ---------------------------------------------------------------------------
# Pipeline variant detection: get_step_progress
# ---------------------------------------------------------------------------


class TestAgentContextHelpers:
    """Tests for agent_context helper functions."""

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            pytest.param("---\nname: test\n---\nBody content", "Body content", id="removes-yaml"),
            pytest.param("Just regular content", "Just regular content", id="no-frontmatter-unchanged"),
        ],
    )
    def test_strip_frontmatter(self, content: str, expected: str) -> None:
        from sova.runs.context import _strip_frontmatter

        assert _strip_frontmatter(content) == expected

    def test_resolve_command_prompt_local_command(self, tmp_path: Path) -> None:
        """_resolve_command_prompt returns slash command for local project commands."""
        from sova.runs.context import _resolve_command_prompt

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "test-cmd.md").write_text("# Test")

        result = _resolve_command_prompt("test-cmd", {"issue": "42"}, tmp_path)
        assert result.text == "/test-cmd issue=42"

    def test_resolve_command_prompt_local_command_no_args(self, tmp_path: Path) -> None:
        """_resolve_command_prompt returns slash command without args."""
        from sova.runs.context import _resolve_command_prompt

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "test-cmd.md").write_text("# Test")

        result = _resolve_command_prompt("test-cmd", None, tmp_path)
        assert result.text == "/test-cmd"

    def test_resolve_command_prompt_fallback(self, tmp_path: Path) -> None:
        """_resolve_command_prompt returns slash command when no file found."""
        from sova.runs.context import _resolve_command_prompt

        result = _resolve_command_prompt("nonexistent", {"x": "1"}, tmp_path)
        assert result.text == "/nonexistent x=1"

    def test_known_command_names_includes_project_local_command(self, tmp_path: Path) -> None:
        """A command in the project's own .claude/commands/ is in the known set."""
        from sova.runs.context import known_command_names

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "test-cmd.md").write_text("---\nname: test-cmd\n---\n# Test")

        assert "test-cmd" in known_command_names(tmp_path)

    def test_known_command_names_includes_sova_fallback_command(self, tmp_path: Path) -> None:
        """A project with no local override still resolves SOVA's own catalog,
        matching _resolve_command_prompt's own fallback lookup order."""
        from sova.runs.context import known_command_names

        # A real SOVA-distributed command, never vendored into this empty project dir.
        assert "integrate-pr" in known_command_names(tmp_path)

    def test_known_command_names_excludes_unknown_name(self, tmp_path: Path) -> None:
        """A name with no backing file anywhere is not in the known set."""
        from sova.runs.context import known_command_names

        assert "nonexistent" not in known_command_names(tmp_path)
        assert "../../etc/passwd" not in known_command_names(tmp_path)

    def test_known_command_names_includes_file_with_no_frontmatter_name(self, tmp_path: Path) -> None:
        """A resolvable command file with no frontmatter `name:` field is still known.

        `_resolve_command_prompt` matches by filename alone (`target_cmd.is_file()`),
        not by parsing frontmatter, so a validator built from `sova.commands.catalog.discover()`
        (which skips files with no `name:` field) would reject a command it would
        actually resolve. `.claude/commands/agent-resume.md` and `request-review.md`
        are real examples of this in SOVA's own command set.
        """
        from sova.runs.context import known_command_names

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "no-name-field.md").write_text("---\ndescription: no name field\n---\n# Body")

        assert "no-name-field" in known_command_names(tmp_path)

    def test_known_command_names_excludes_directory_matching_glob(self, tmp_path: Path) -> None:
        """A directory named like a command file (`rogue.md/`) is not a known command.

        `glob("*.md")` matches directories as well as files; `_resolve_command_prompt`
        only ever resolves a real file (`target_cmd.is_file()`), so a directory match
        here would let `known_command_names` falsely validate a name that endpoint can
        never actually serve, and that resolver's own fallback would then stringify
        it as a bare `/rogue` sent to the agent with no backing file.
        """
        from sova.runs.context import known_command_names

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "rogue.md").mkdir()

        assert "rogue" not in known_command_names(tmp_path)

    async def test_resolve_command_context_with_issue(self, tmp_path: Path) -> None:
        """_resolve_command_context extracts issue from args."""
        from sova.runs.context import _resolve_command_context

        pr_number, issue = await _resolve_command_context({"issue": "42"}, "develop", tmp_path)
        assert pr_number is None
        assert issue == "42"

    async def test_resolve_command_context_with_pr(self, tmp_path: Path) -> None:
        """_resolve_command_context extracts pr_number from args."""
        from sova.runs.context import _resolve_command_context

        pr_number, issue = await _resolve_command_context({"issue": "42", "pr": "100"}, "develop", tmp_path)
        assert pr_number == 100
        assert issue == "42"

    async def test_resolve_command_context_invalid_pr(self, tmp_path: Path) -> None:
        """_resolve_command_context handles non-numeric PR gracefully."""
        from sova.runs.context import _resolve_command_context

        pr_number, issue = await _resolve_command_context({"pr": "abc"}, "develop", tmp_path)
        assert pr_number is None
        assert issue == ""

    async def test_resolve_command_context_no_issue_no_pr(self, tmp_path: Path) -> None:
        """Without issue or PR, issue is empty: never the command name."""
        from sova.runs.context import _resolve_command_context

        pr_number, issue = await _resolve_command_context({}, "address-pr", tmp_path)
        assert pr_number is None
        assert issue == ""

    async def test_resolve_command_context_pr_resolves_issue(self, tmp_path: Path) -> None:
        """_resolve_command_context resolves issue from PR when issue is missing."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.context import _resolve_command_context

        with patch(
            "sova.runs.context._resolve_issue_from_pr",
            new_callable=AsyncMock,
            return_value="55",
        ):
            pr_number, issue = await _resolve_command_context({"pr": "100"}, "develop", tmp_path)
        assert pr_number == 100
        assert issue == "55"

    async def test_resolve_project_gh_env_success(self, tmp_path: Path) -> None:
        """_resolve_project_gh_env returns env dict on success."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.context import _resolve_project_gh_env

        mock_cfg = MagicMock()
        mock_cfg.github_user = "testuser"
        with (
            patch("sova.runs.context.load_config", return_value=mock_cfg),
            patch(
                "sova.utils.gh.resolve_gh_env",
                new_callable=AsyncMock,
                return_value={"GH_TOKEN": "tok"},
            ),
        ):
            result = await _resolve_project_gh_env(tmp_path)
        assert result == {"GH_TOKEN": "tok"}

    async def test_resolve_project_gh_env_failure(self, tmp_path: Path) -> None:
        """_resolve_project_gh_env returns None on failure."""
        from unittest.mock import patch

        from sova.runs.context import _resolve_project_gh_env

        with patch(
            "sova.runs.context.load_config",
            side_effect=Exception("no config"),
        ):
            result = await _resolve_project_gh_env(tmp_path)
        assert result is None

    @pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
    async def test_resolve_project_gh_env_handles_subprocess_error(self, required: bool, tmp_path: Path) -> None:
        from subprocess import SubprocessError
        from unittest.mock import AsyncMock, patch

        from sova.config.models import ProjectConfig
        from sova.runs.context import LaunchCredentialError, _resolve_project_gh_env

        cfg = ProjectConfig(github_user="testuser")
        with patch("sova.utils.gh.resolve_gh_env", AsyncMock(side_effect=SubprocessError("auth failed"))):
            if required:
                with pytest.raises(LaunchCredentialError, match="testuser"):
                    await _resolve_project_gh_env(tmp_path, required=True, config=cfg)
            else:
                assert await _resolve_project_gh_env(tmp_path, config=cfg) is None

    async def test_resolve_issue_from_pr_non_numeric(self, tmp_path: Path) -> None:
        """_resolve_issue_from_pr handles non-numeric pr_number gracefully."""
        from sova.runs.context import _resolve_issue_from_pr

        result = await _resolve_issue_from_pr("abc", tmp_path)
        assert result == ""

    def test_merge_mcp_env_no_mcp_returns_gh_env(self, tmp_path: Path) -> None:
        """merge_mcp_env returns gh_env unchanged when MCP is disabled."""
        from unittest.mock import patch

        from sova.runs.context import merge_mcp_env

        gh_env = {"GH_TOKEN": "tok", "PATH": "/usr/bin"}
        with patch(
            "sova.runs.context._resolve_mcp_env",
            return_value={},
        ):
            result = merge_mcp_env(gh_env, 1, tmp_path)
        assert result == {"GH_TOKEN": "tok", "PATH": "/usr/bin"}

    def test_merge_mcp_env_no_mcp_none_gh_env_stays_none(self, tmp_path: Path) -> None:
        """merge_mcp_env passes through None when MCP is disabled (subprocess inherits parent env)."""
        from unittest.mock import patch

        from sova.runs.context import merge_mcp_env

        with patch(
            "sova.runs.context._resolve_mcp_env",
            return_value={},
        ):
            result = merge_mcp_env(None, 1, tmp_path)
        assert result is None

    def test_merge_mcp_env_merges_into_gh_env(self, tmp_path: Path) -> None:
        """merge_mcp_env adds MCP vars on top of the resolved gh_env."""
        from unittest.mock import patch

        from sova.runs.context import merge_mcp_env

        gh_env = {"GH_TOKEN": "tok", "PATH": "/usr/bin"}
        with patch(
            "sova.runs.context._resolve_mcp_env",
            return_value={"SOVA_MCP_TOKEN": "mtok", "SOVA_MCP_URL": "http://x/mcp"},
        ):
            result = merge_mcp_env(gh_env, 1, tmp_path)
        assert result["GH_TOKEN"] == "tok"
        assert result["PATH"] == "/usr/bin"
        assert result["SOVA_MCP_TOKEN"] == "mtok"
        assert result["SOVA_MCP_URL"] == "http://x/mcp"

    def test_merge_mcp_env_none_gh_env_falls_back_to_os_environ(self, tmp_path: Path) -> None:
        """Regression: when gh_env is None but MCP is enabled, the result must inherit os.environ.

        Previously the function returned only the two MCP keys, dropping PATH, which
        made the agent subprocess spawn fail with FileNotFoundError ('sova' not on PATH).
        """
        from unittest.mock import patch

        from sova.runs.context import merge_mcp_env

        with (
            patch(
                "sova.runs.context._resolve_mcp_env",
                return_value={"SOVA_MCP_TOKEN": "mtok", "SOVA_MCP_URL": "http://x/mcp"},
            ),
            patch.dict(
                "sova.runs.context.os.environ",
                {"PATH": "/custom/bin", "HOME": "/home/x"},
                clear=True,
            ),
        ):
            result = merge_mcp_env(None, 1, tmp_path)
        assert result is not None
        assert result["PATH"] == "/custom/bin"
        assert result["HOME"] == "/home/x"
        assert result["SOVA_MCP_TOKEN"] == "mtok"
        assert result["SOVA_MCP_URL"] == "http://x/mcp"

    async def test_resolve_issue_from_pr_success(self, tmp_path: Path) -> None:
        """_resolve_issue_from_pr extracts issue from PR body."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.context import _resolve_issue_from_pr

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.stdout = json.dumps({"body": "Some text\nCloses #42\nMore text", "headRefName": ""})
        with (
            patch(
                "sova.runs.context.run_shell",
                new_callable=AsyncMock,
                return_value=mock_result,
            ),
            patch(
                "sova.runs.context._is_issue",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            result = await _resolve_issue_from_pr(100, tmp_path)
        assert result == "42"

    async def test_resolve_issue_from_pr_no_match(self, tmp_path: Path) -> None:
        """_resolve_issue_from_pr returns empty when no issue link found."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.context import _resolve_issue_from_pr

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.stdout = json.dumps({"body": "No issue link here", "headRefName": ""})
        with patch(
            "sova.runs.context.run_shell",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            result = await _resolve_issue_from_pr(100, tmp_path)
        assert result == ""


class TestIsIssue:
    """Unit tests for the _is_issue helper."""

    @pytest.mark.parametrize(
        ("issue_number", "success", "stdout", "expected"),
        [
            # The Issues API returns no pull_request field (empty output): a real issue.
            pytest.param("42", True, "", True, id="true-for-real-issue"),
            # The Issues API returns a pull_request field: it is a PR.
            pytest.param("339", True, '{"url": "https://..."}', False, id="false-for-pr"),
            # The gh command fails (success=False).
            pytest.param("99", False, "", False, id="false-on-failed-command"),
        ],
    )
    async def test_classifies_number(
        self, tmp_path: Path, monkeypatch, issue_number: str, success: bool, stdout: str, expected: bool
    ) -> None:
        from unittest.mock import AsyncMock

        from sova.runs.context import _is_issue

        mock_result = AsyncMock()
        mock_result.return_value.success = success
        mock_result.return_value.stdout = stdout
        monkeypatch.setattr("sova.runs.context.run_shell", mock_result)

        assert await _is_issue(issue_number, tmp_path, env=None) is expected

    async def test_returns_true_on_exception(self, tmp_path: Path, monkeypatch) -> None:
        """Returns True (safe default) when run_shell raises."""
        from unittest.mock import AsyncMock

        from sova.runs.context import _is_issue

        monkeypatch.setattr(
            "sova.runs.context.run_shell",
            AsyncMock(side_effect=OSError("gh not found")),
        )

        assert await _is_issue("99", tmp_path, env=None) is True


class TestCheckPrBranchPushed:
    """Unit tests for the _check_pr_branch_pushed helper."""

    async def test_returns_none_when_no_pr_number(self, tmp_path: Path) -> None:
        """Returns None immediately when agent has no pr_number."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_branch_pushed
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 0
        assert await _check_pr_branch_pushed(agent) == (None, False)

    async def test_returns_none_when_branch_lookup_fails(self, tmp_path: Path, monkeypatch) -> None:
        """Returns None when the gh CLI fails to return a branch name."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_branch_pushed
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 100
        agent.project_dir = tmp_path

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.is_network_unreachable = False
            result.success = False
            result.stdout = ""
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_branch_pushed(agent) == (None, False)

    async def test_returns_none_when_fetch_fails(self, tmp_path: Path, monkeypatch) -> None:
        """Returns None when git fetch fails, to prevent stale-ref false result."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_branch_pushed
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 100
        agent.project_dir = tmp_path
        call_count = 0

        async def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            result.is_network_unreachable = False
            if call_count == 1:
                result.success = True
                result.stdout = "feature/my-branch\n"
            else:
                result.success = False
                result.stdout = ""
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_branch_pushed(agent) == (None, False)

    async def test_returns_true_when_no_unpushed_commits(self, tmp_path: Path, monkeypatch) -> None:
        """Returns True when rev-list count is 0 (branch is pushed)."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_branch_pushed
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 100
        agent.project_dir = tmp_path
        call_count = 0

        async def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            result.is_network_unreachable = False
            result.success = True
            if call_count == 1:
                result.stdout = "feature/my-branch\n"
            elif call_count == 2:
                result.stdout = ""
            else:
                result.stdout = "0\n"
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_branch_pushed(agent) == (True, False)

    async def test_returns_false_when_unpushed_commits(self, tmp_path: Path, monkeypatch) -> None:
        """Returns False when rev-list count > 0 (commits not pushed)."""
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_branch_pushed
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 100
        agent.project_dir = tmp_path
        call_count = 0

        async def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            result.is_network_unreachable = False
            result.success = True
            if call_count == 1:
                result.stdout = "feature/my-branch\n"
            elif call_count == 2:
                result.stdout = ""
            else:
                result.stdout = "3\n"
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_branch_pushed(agent) == (False, False)


class TestCapturePrHeadSha:
    """Unit tests for _capture_pr_head_sha."""

    async def test_returns_sha_on_success(self, tmp_path: Path, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from sova.runs.gh_reads import _capture_pr_head_sha

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.success = True
            result.stdout = "abc123def456\n"
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_pr_head_sha(42, tmp_path)
        assert sha == "abc123def456"

    @pytest.mark.parametrize(
        ("success", "stdout"),
        [
            pytest.param(False, "", id="failure"),
            pytest.param(True, "   \n", id="empty-stdout"),
        ],
    )
    async def test_returns_none_on_unusable_output(
        self, tmp_path: Path, monkeypatch, success: bool, stdout: str
    ) -> None:
        from unittest.mock import MagicMock

        from sova.runs.gh_reads import _capture_pr_head_sha

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.success = success
            result.stdout = stdout
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_pr_head_sha(42, tmp_path)
        assert sha is None

    async def test_returns_none_on_exception(self, tmp_path: Path, monkeypatch) -> None:
        from sova.runs.gh_reads import _capture_pr_head_sha

        async def mock_run(*args, **kwargs):
            raise TimeoutError("timed out")

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_pr_head_sha(42, tmp_path)
        assert sha is None


class TestCaptureWorktreeHeadSha:
    """Unit tests for _capture_worktree_head_sha."""

    async def test_returns_sha_on_success(self, tmp_path: Path, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from sova.runs.gh_reads import _capture_worktree_head_sha

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.success = True
            result.stdout = "abc123def456\n"
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_worktree_head_sha(tmp_path)
        assert sha == "abc123def456"

    @pytest.mark.parametrize(
        ("success", "stdout"),
        [
            pytest.param(False, "", id="failure"),
            pytest.param(True, "   \n", id="empty-stdout"),
        ],
    )
    async def test_returns_none_on_unusable_output(
        self, tmp_path: Path, monkeypatch, success: bool, stdout: str
    ) -> None:
        from unittest.mock import MagicMock

        from sova.runs.gh_reads import _capture_worktree_head_sha

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.success = success
            result.stdout = stdout
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_worktree_head_sha(tmp_path)
        assert sha is None

    async def test_returns_none_on_exception(self, tmp_path: Path, monkeypatch) -> None:
        from sova.runs.gh_reads import _capture_worktree_head_sha

        async def mock_run(*args, **kwargs):
            raise TimeoutError("timed out")

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        sha = await _capture_worktree_head_sha(tmp_path)
        assert sha is None


class TestCheckPrPushedViaSha:
    """Unit tests for _check_pr_pushed_via_sha."""

    @pytest.mark.parametrize(
        ("pre_run_sha", "pr_number"),
        [
            pytest.param(None, 42, id="no-pre-run-sha"),
            pytest.param("abc123", None, id="no-pr-number"),
        ],
    )
    async def test_returns_none_without_inputs(self, pre_run_sha: str | None, pr_number: int | None) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_pushed_via_sha
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pre_run_sha = pre_run_sha
        agent.pr_number = pr_number
        assert await _check_pr_pushed_via_sha(agent) == (None, False)

    @pytest.mark.parametrize(
        ("pre_run_sha", "success", "stdout", "expected"),
        [
            pytest.param("aaa111", True, "bbb222\tOPEN\n", (True, False), id="true-when-sha-changed"),
            pytest.param("aaa111", True, "aaa111\tMERGED\n", (True, False), id="true-when-pr-merged"),
            pytest.param("aaa111", True, "aaa111\tOPEN\n", (False, False), id="false-when-sha-unchanged"),
            pytest.param("aaa111", False, "", (None, False), id="none-on-api-failure"),
            pytest.param("abc123", True, "\tOPEN\n", (None, False), id="none-when-sha-empty"),
            pytest.param("abc123", True, "deadbeef\t\n", (None, False), id="none-when-state-empty"),
        ],
    )
    async def test_head_sha_check(
        self,
        tmp_path: Path,
        monkeypatch,
        pre_run_sha: str,
        success: bool,
        stdout: str,
        expected: tuple[bool | None, bool],
    ) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_pushed_via_sha
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pre_run_sha = pre_run_sha
        agent.pr_number = 42
        agent.project_dir = tmp_path

        async def mock_run(*args, **kwargs):
            result = MagicMock()
            result.is_network_unreachable = False
            result.success = success
            result.stdout = stdout
            return result

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_pushed_via_sha(agent) == expected

    async def test_returns_none_on_exception(self, tmp_path: Path, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_pushed_via_sha
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pre_run_sha = "aaa111"
        agent.pr_number = 42
        agent.project_dir = tmp_path

        async def mock_run(*args, **kwargs):
            raise TimeoutError("timed out")

        monkeypatch.setattr("sova.utils.shell.run", mock_run)
        assert await _check_pr_pushed_via_sha(agent) == (None, False)


class TestValidateAddressPrWithSha:
    """Tests that _validate_address_pr requires a changed remote PR head."""

    async def test_pr_number_none_returns_error(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = None
        agent.project_dir = tmp_path

        result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "no associated PR number" in result.failure_reason

    async def test_no_output_returns_error(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.project_dir = tmp_path

        with patch(
            "sova.runs.outcome._fetch_output_lines",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "no output" in result.failure_reason

    async def test_sha_check_short_circuits_on_push_detected(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _VALID, _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["some output"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(True, False),
            ) as sha_mock,
            patch(
                "sova.runs.outcome._check_address_summary",
                new_callable=AsyncMock,
                return_value=(True, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
            ) as branch_mock,
            patch(
                "sova.runs.outcome._check_pr_diff_guard",
                new_callable=AsyncMock,
                return_value=_VALID,
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is None
        sha_mock.assert_awaited_once_with(agent)
        branch_mock.assert_not_awaited()

    async def test_inconclusive_sha_cannot_pass_from_synchronized_branch(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _VALID, _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["some output"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(True, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_diff_guard",
                new_callable=AsyncMock,
                return_value=_VALID,
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "unverified" in result.failure_reason

    async def test_all_tiers_inconclusive_returns_error(self, tmp_path: Path) -> None:
        """An unknown PR head cannot prove that the command pushed fixes."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["addressed review comments", "fixed the bug"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "unverified" in result.failure_reason

    async def test_text_scan_single_keyword_not_enough(self, tmp_path: Path) -> None:
        """One keyword match is not sufficient (reduces false positives)."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["ran git push origin branch"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "unverified" in result.failure_reason

    async def test_text_scan_two_keywords_does_not_prove_push(self, tmp_path: Path) -> None:
        """A model's text cannot prove that a remote ref moved."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _VALID, _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["git push --force-with-lease origin branch", "pushed to remote"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_diff_guard",
                new_callable=AsyncMock,
                return_value=_VALID,
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None

    async def test_branch_check_false_returns_error(self, tmp_path: Path) -> None:
        """Branch check returning False (unpushed commits exist) fails immediately."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["some output"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(False, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(False, False),
            ),
        ):
            result = await _validate_address_pr(1, agent)
        assert result.failure_reason is not None
        assert "without pushing" in result.failure_reason

    async def test_network_blocked_verification_is_not_reported_as_no_push(self, tmp_path: Path) -> None:
        """An outage during verification must not be reported as the agent doing nothing.

        This is the Gwym failure: every tier of this validator needs GitHub, so
        during an outage all of them go inconclusive and the old fallback said
        "address-pr completed without pushing changes" about a run whose actual
        outcome was simply unknown.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 687
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["addressed review comments"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, True),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(None, True),
            ),
        ):
            result = await _validate_address_pr(1, agent)

        assert result.network_blocked is True
        assert "unverified" in result.failure_reason
        assert "could not check" in result.failure_reason
        assert "without pushing" not in result.failure_reason

    async def test_inconclusive_without_network_failure_still_fails_closed(self, tmp_path: Path) -> None:
        """Fail-closed is preserved: only a network-blocked check gets the benefit of the doubt."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _validate_address_pr
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path

        with (
            patch(
                "sova.runs.outcome._fetch_output_lines",
                new_callable=AsyncMock,
                return_value=["did some thinking"],
            ),
            patch(
                "sova.runs.outcome._check_pr_pushed_via_sha",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
            patch(
                "sova.runs.outcome._check_pr_branch_pushed",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            result = await _validate_address_pr(1, agent)

        assert result.network_blocked is False
        assert "unverified" in result.failure_reason


class TestCheckPrDiffGuard:
    """Tests that _check_pr_diff_guard wires sova.core.pr_diff_guard into address-pr validation."""

    async def test_no_baseline_returns_valid(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pre_run_sha = None
        agent.pre_run_head_sha = None
        agent.project_dir = tmp_path

        result = await _check_pr_diff_guard(agent)
        assert result.failure_reason is None

    async def test_uses_worktree_path_and_pr_branch_ref_not_project_dir_or_head(self, tmp_path: Path) -> None:
        """A PR-based command run never executes in project_dir (agent_lifecycle.py aborts first

        if worktree isolation fails), so the guard must inspect agent.worktree_path on the PR's
        own branch ref, never project_dir's HEAD (which, for this repo, stays parked on main).
        """
        from unittest.mock import AsyncMock, MagicMock, call, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = tmp_path / "worktree-42"
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ) as mock_fetch,
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True, pre_merge_base="pre_base_sha", post_merge_base="base_sha"),
            ) as mock_revert,
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                return_value=([], False),
            ) as mock_pins,
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None
        # gh resolves the repo in the worktree but authenticates as the project's account.
        mock_fetch.assert_awaited_once_with(
            42, tmp_path, "headRefName,baseRefName", "[.headRefName, .baseRefName] | @tsv", cwd=agent.worktree_path
        )
        mock_revert.assert_awaited_once_with(agent.worktree_path, "main", "aaa111", head_ref="feat/issue-42")
        assert mock_pins.await_args_list == [
            call(agent.worktree_path, "pre_base_sha", "aaa111"),
            call(agent.worktree_path, "base_sha", "feat/issue-42"),
        ]

    async def test_uses_pr_base_ref_name_not_config_default(self, tmp_path: Path) -> None:
        """The guard must diff against the PR's own base branch, not the project-wide

        default: for a stacked PR (based on another branch) or a release branch, using
        cfg.base_branch instead would attribute everything the real base contributed to
        "the base changed it since the fork", manufacturing or masking candidates.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.pre_run_head_sha = None
        agent.project_dir = tmp_path
        agent.worktree_path = tmp_path / "worktree-42"
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42\trelease/1.0", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True, pre_merge_base="pre_base_sha", post_merge_base="base_sha"),
            ) as mock_revert,
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                return_value=([], False),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None
        mock_revert.assert_awaited_once_with(agent.worktree_path, "release/1.0", "aaa111", head_ref="feat/issue-42")

    async def test_skips_pin_check_when_revert_merge_bases_unresolvable(self, tmp_path: Path) -> None:
        """When check_silent_revert() itself skipped (ok=True, no fork points resolved, e.g.

        the baseline SHA is not present locally), running the pin check against that same
        unresolvable baseline would just rediscover "cannot verify" as a false
        network_blocked outcome, cancelling the skip. The pin check must not run at all.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.pre_run_head_sha = None
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True),
            ),
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
            ) as mock_pins,
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None
        mock_pins.assert_not_awaited()

    async def test_falls_back_to_pre_run_head_sha_when_no_pr_baseline(self, tmp_path: Path) -> None:
        """A non-PR command run (e.g. rearrange-commits invoked without a PR number) never

        gets pre_run_sha, since that is only ever captured from a PR's headRefOid; the
        guard must still reach a baseline via pre_run_head_sha, the worktree's local HEAD
        captured at spawn time, or the rearrange-commits validator can never fire.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = None
        agent.pre_run_sha = None
        agent.pre_run_head_sha = "local111"
        agent.project_dir = tmp_path
        agent.worktree_path = tmp_path / "worktree"
        agent.issue = None
        agent.role = "command:rearrange-commits"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True),
            ) as mock_revert,
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                return_value=([], False),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None
        mock_revert.assert_awaited_once_with(agent.worktree_path, "main", "local111", head_ref="HEAD")

    async def test_falls_back_to_project_dir_when_no_worktree_path(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = None
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True),
            ) as mock_revert,
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                return_value=([], False),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None
        mock_revert.assert_awaited_once_with(tmp_path, "main", "aaa111", head_ref="HEAD")

    async def test_silent_revert_detected_fails(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(
                    ok=False,
                    reason="possible silent revert: shared.py",
                    files=frozenset({"shared.py"}),
                ),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is not None
        assert "possible silent revert" in result.failure_reason
        assert result.network_blocked is False

    async def test_inconclusive_revert_check_is_network_blocked_not_failed(self, tmp_path: Path) -> None:
        """An unresolvable merge-base/diff is 'could not verify', never 'verified bad' (see

        architecture.md "A network outage is a first-class condition"): it must not consume
        the address-review budget or report a false revert, so it is surfaced via
        network_blocked rather than a bare failure_reason.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(
                    ok=False,
                    reason="could not fetch origin/main to verify the diff",
                    inconclusive=True,
                ),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is not None
        assert result.network_blocked is True

    async def test_branch_name_fetch_network_blocked_is_network_blocked_not_failed(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=(None, True),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is not None
        assert result.network_blocked is True

    async def test_clean_diff_returns_valid(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True),
            ),
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                return_value=([], False),
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None

    async def test_guard_exception_does_not_fail_run(self, tmp_path: Path) -> None:
        """A guard crash must not block an otherwise-valid push (additive, not a new failure mode)."""
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"

        with patch("sova.runs.outcome.load_config", side_effect=RuntimeError("boom")):
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None

    async def test_pin_downgrade_fails_when_not_exempted(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult, PinDowngrade
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"
        agent.prompt = "Fix the flaky test"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True, pre_merge_base="pre_base_sha", post_merge_base="base_sha"),
            ),
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                side_effect=[
                    ([], False),
                    (
                        [
                            PinDowngrade(
                                file="requirements.txt",
                                package="requests",
                                from_version="2.31.0",
                                to_version="2.20.0",
                            )
                        ],
                        False,
                    ),
                ],
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is not None
        assert "downgrade" in result.failure_reason
        assert "requests" in result.failure_reason

    async def test_pin_downgrade_exempted_when_file_named_in_prompt(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult, PinDowngrade
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = None
        agent.role = "command:address-pr"
        agent.prompt = "Pin requests back down in requirements.txt to fix the regression"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True, pre_merge_base="pre_base_sha", post_merge_base="base_sha"),
            ),
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                side_effect=[
                    ([], False),
                    (
                        [
                            PinDowngrade(
                                file="requirements.txt",
                                package="requests",
                                from_version="2.31.0",
                                to_version="2.20.0",
                            )
                        ],
                        False,
                    ),
                ],
            ),
        ):
            mock_cfg.return_value.base_branch = "main"
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None

    async def test_pin_downgrade_exempted_when_file_named_in_issue_body(self, tmp_path: Path) -> None:
        """The realistic prompt is just "/address-pr pr=42" once the command is installed under

        .claude/commands/ (agent_context.py::_resolve_command_prompt), which can never name a
        file; the exemption must still work when the issue body (not the prompt) names it.
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.core.pr_diff_guard import GuardResult, PinDowngrade
        from sova.runs.outcome import _check_pr_diff_guard
        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.pr_number = 42
        agent.pre_run_sha = "aaa111"
        agent.project_dir = tmp_path
        agent.worktree_path = None
        agent.issue = "99"
        agent.role = "command:address-pr"
        agent.prompt = "/address-pr pr=42"

        mock_task = MagicMock()
        mock_task.body = "Please pin requests back down in requirements.txt to fix the regression"

        with (
            patch("sova.runs.outcome.load_config") as mock_cfg,
            patch(
                "sova.runs.gh_reads._fetch_pr_fields",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", False),
            ),
            patch(
                "sova.core.pr_diff_guard.check_silent_revert",
                new_callable=AsyncMock,
                return_value=GuardResult(ok=True, pre_merge_base="pre_base_sha", post_merge_base="base_sha"),
            ),
            patch(
                "sova.core.pr_diff_guard.check_pin_downgrades",
                new_callable=AsyncMock,
                side_effect=[
                    ([], False),
                    (
                        [
                            PinDowngrade(
                                file="requirements.txt",
                                package="requests",
                                from_version="2.31.0",
                                to_version="2.20.0",
                            )
                        ],
                        False,
                    ),
                ],
            ),
            patch("sova.core.spec_utils.read_spec", return_value=None),
            patch("sova.adapters.create_adapter") as mock_create_adapter,
        ):
            mock_cfg.return_value.base_branch = "main"
            mock_create_adapter.return_value.get_task = AsyncMock(return_value=mock_task)
            result = await _check_pr_diff_guard(agent)

        assert result.failure_reason is None


class TestPipelineBypassDiagnosticLogging:
    """Tests that _validate_pipeline_outcome logs prompt on bypass."""

    async def test_logs_prompt_on_bypass(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.runs.outcome import _validate_pipeline_outcome
        from sova.runs.pool import AgentState

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="99",
                    role="developer",
                    status="done",
                    current_step="agent",
                )
                session.add(run)
                await session.flush()
                run_id = run.id

        agent = MagicMock(spec=AgentState)
        agent.role = "developer"
        agent.project_dir = None
        agent.prompt = "Run sova run 99"
        with patch("sova.runs.outcome.log") as mock_log:
            result = await _validate_pipeline_outcome(run_id, agent)
        assert result is not None
        assert "Pipeline bypassed" in result
        mock_log.warning.assert_any_call(
            "validate_pipeline.bypass_diagnostic",
            run_id=run_id,
            role="developer",
            prompt_sent="Run sova run 99",
        )


class TestBuildBypassMessage:
    """Tests for _build_bypass_message helper."""

    def test_developer_no_pr(self) -> None:
        from unittest.mock import patch

        from sova.runs.outcome import _build_bypass_message

        with patch("sova.runs.outcome.log"):
            msg = _build_bypass_message("developer", None, "some prompt", 1)
        assert "Pipeline bypassed" in msg
        assert "no PR was created" in msg

    def test_developer_with_pr(self) -> None:
        from unittest.mock import patch

        from sova.runs.outcome import _build_bypass_message

        with patch("sova.runs.outcome.log"):
            msg = _build_bypass_message("developer", 42, "some prompt", 1)
        assert "Pipeline bypassed" in msg
        assert "no PR was created" not in msg

    def test_researcher_role(self) -> None:
        from unittest.mock import patch

        from sova.runs.outcome import _build_bypass_message

        with patch("sova.runs.outcome.log"):
            msg = _build_bypass_message("researcher", None, None, 1)
        assert "researcher" in msg
        assert "no PR was created" not in msg

    def test_no_prompt_skips_log(self) -> None:
        from unittest.mock import patch

        from sova.runs.outcome import _build_bypass_message

        with patch("sova.runs.outcome.log") as mock_log:
            _build_bypass_message("developer", None, None, 1)
        mock_log.warning.assert_not_called()

    def test_prompt_truncated_to_500(self) -> None:
        from unittest.mock import patch

        from sova.runs.outcome import _build_bypass_message

        long_prompt = "x" * 1000
        with patch("sova.runs.outcome.log") as mock_log:
            _build_bypass_message("developer", None, long_prompt, 5)
        mock_log.warning.assert_called_once()
        call_kwargs = mock_log.warning.call_args
        assert len(call_kwargs[1]["prompt_sent"]) == 500

    def test_includes_diagnostic_fields(self, tmp_path: Path) -> None:
        from sova.runs.outcome import _build_bypass_message, _collect_bypass_diagnostics

        diag = _collect_bypass_diagnostics(
            "2026-08-13T10:00:00", str(tmp_path / "worktrees" / "99"), str(tmp_path / "project")
        )
        msg = _build_bypass_message("researcher", None, None, 42, diagnostics=diag)
        assert "started_at=2026-08-13T10:00:00" in msg
        assert f"worktree={tmp_path / 'worktrees' / '99'}" in msg
        assert f"project_dir={tmp_path / 'project'}" in msg

    def test_omits_diagnostics_when_none(self) -> None:
        from sova.runs.outcome import _build_bypass_message

        msg = _build_bypass_message("researcher", None, None, 42)
        assert "Pipeline bypassed" in msg
        assert "[" not in msg


@pytest.mark.asyncio
class TestCheckIncompletePr:
    """Tests for _check_incomplete_pr helper."""

    async def test_returns_none_when_no_pr_steps(self) -> None:
        from sova.runs.outcome import _check_incomplete_pr

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="1", role="developer", status="done")
                session.add(run)
                await session.flush()
                run_id = run.id

        async with await get_session() as session:
            async with session.begin():
                result = await _check_incomplete_pr(run_id, session)
        assert result is None

    async def test_returns_message_when_create_pr_done(self) -> None:
        from sova.core.state import STEP_DONE_STATUSES
        from sova.db.models import StepExecution
        from sova.runs.outcome import _check_incomplete_pr

        done_status = next(iter(STEP_DONE_STATUSES))

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="2", role="developer", status="done")
                session.add(run)
                await session.flush()
                run_id = run.id
                step = StepExecution(task_run_id=run_id, step_name="create_pr", status=done_status)
                session.add(step)

        async with await get_session() as session:
            async with session.begin():
                result = await _check_incomplete_pr(run_id, session)
        assert result is not None
        assert "pr_number is still None" in result


def _shell(stdout: str = "", *, returncode: int = 0, stderr: str = "") -> object:
    from sova.utils.shell import ShellResult

    return ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def project_gh_login(monkeypatch: pytest.MonkeyPatch):
    """Configure the project's ``github_user`` (None for none) with an ambient GH_TOKEN of another account.

    ``gh auth token --user alice`` answers ``alice-token``; the returned list collects every ``gh`` call the
    code under test made, with the environment it ran in (None when it inherits the server's).
    """
    from sova.config.models import ProjectConfig

    calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

    async def token_for(*args: str, **_kwargs: object) -> object:
        assert args == ("gh", "auth", "token", "--user", "alice")
        return _shell("alice-token\n")

    def configure(github_user: str | None) -> list[tuple[tuple[str, ...], dict[str, str] | None]]:
        monkeypatch.setenv("GH_TOKEN", "hub-account-token")
        monkeypatch.setattr("sova.runs.context.load_config", lambda _dir: ProjectConfig(github_user=github_user or ""))
        monkeypatch.setattr("sova.utils.gh.run", token_for)
        return calls

    return configure


class TestProjectGhEnv:
    """Run-lifecycle and outcome-validation ``gh`` calls authenticate as the project's ``github_user`` (#1637)."""

    @pytest.mark.parametrize(
        ("github_user", "token"),
        [pytest.param("alice", "alice-token", id="configured"), pytest.param(None, None, id="inherits")],
    )
    async def test_fetch_pr_fields_runs_gh_as_the_project_account(
        self, tmp_path: Path, monkeypatch, project_gh_login, github_user: str | None, token: str | None
    ) -> None:
        from sova.runs.gh_reads import _fetch_pr_fields

        calls = project_gh_login(github_user)

        async def gh(*args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            calls.append((args, env))
            return _shell("main\n")

        monkeypatch.setattr("sova.utils.shell.run", gh)
        assert await _fetch_pr_fields(7, tmp_path, "headRefName", ".headRefName") == ("main", False)
        ((args, env),) = calls
        assert args[:3] == ("gh", "pr", "view")
        assert (env or {}).get("GH_TOKEN") == token

    @pytest.mark.parametrize(
        ("github_user", "token"),
        [pytest.param("alice", "alice-token", id="configured"), pytest.param(None, None, id="inherits")],
    )
    async def test_resolve_issue_from_pr_and_is_issue_run_gh_as_the_project_account(
        self, tmp_path: Path, monkeypatch, project_gh_login, github_user: str | None, token: str | None
    ) -> None:
        from sova.runs.context import _resolve_issue_from_pr

        calls = project_gh_login(github_user)

        async def gh(*args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            calls.append((args, env))
            if args[1] == "pr":
                return _shell(json.dumps({"body": "", "title": "Fix (#42)", "headRefName": "fix/thing"}))
            return _shell("")

        monkeypatch.setattr("sova.runs.context.run_shell", gh)
        assert await _resolve_issue_from_pr(7, tmp_path) == "42"
        assert [args[:2] for args, _ in calls] == [("gh", "pr"), ("gh", "api")]
        assert [(env or {}).get("GH_TOKEN") for _, env in calls] == [token, token]

    async def test_one_validation_resolves_the_project_account_once(self, tmp_path: Path, monkeypatch) -> None:
        """Several PR reads in one outcome validation share one resolve (each may run `gh auth token`)."""
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs import gh_reads, outcome
        from sova.runs.pool import AgentState

        resolve = AsyncMock(return_value={"GH_TOKEN": "alice-token"})
        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        envs: list[dict[str, str] | None] = []

        async def gh(*_args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            envs.append(env)
            return _shell("x\n")

        async def validator(_run_id: int, _agent: object) -> outcome.OutcomeValidation:
            for _ in range(3):
                await gh_reads._fetch_pr_fields(7, tmp_path, "headRefOid", ".headRefOid")
            return outcome.OutcomeValidation(None)

        monkeypatch.setattr("sova.utils.shell.run", gh)
        monkeypatch.setitem(outcome._COMMAND_VALIDATORS, "address-pr", validator)
        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"

        assert await outcome._validate_command_outcome(1, agent) == outcome.OutcomeValidation(None)
        assert resolve.await_count == 1
        assert envs == [{"GH_TOKEN": "alice-token"}] * 3

        # Outside a validation nothing is remembered: a later read resolves the account again.
        await gh_reads._fetch_pr_fields(7, tmp_path, "headRefOid", ".headRefOid")
        assert resolve.await_count == 2

    @pytest.mark.parametrize(
        ("failure", "event"),
        [
            pytest.param("config", "gh_env.config_load_failed", id="config-load-raises"),
            pytest.param("token-exit", "gh.token_resolve_failed", id="gh-auth-token-non-zero"),
            pytest.param("token-raises", "gh_env.resolve_failed", id="gh-auth-token-raises"),
        ],
    )
    async def test_an_unresolvable_project_account_warns_and_inherits_the_environment(
        self, tmp_path: Path, monkeypatch, failure: str, event: str
    ) -> None:
        """Validation never raises on an account it cannot resolve: gh inherits the environment, with a warning."""
        from unittest.mock import MagicMock

        from structlog.testing import capture_logs

        from sova.config.models import ProjectConfig
        from sova.runs import gh_reads, outcome
        from sova.runs.pool import AgentState

        def load(_dir: Path) -> ProjectConfig:
            if failure == "config":
                raise ValueError("unreadable sova.db")
            return ProjectConfig(github_user="alice")

        async def token(*_args: str, **_kwargs: object) -> object:
            if failure == "token-raises":
                raise OSError("gh not installed")
            return _shell(returncode=1, stderr="no account alice")

        envs: list[dict[str, str] | None] = []

        async def gh(*_args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            envs.append(env)
            return _shell("x\n")

        async def validator(_run_id: int, agent: object) -> outcome.OutcomeValidation:
            await gh_reads._fetch_pr_fields(7, agent.project_dir, "headRefOid", ".headRefOid")
            return outcome.OutcomeValidation(None)

        monkeypatch.setattr("sova.runs.context.load_config", load)
        monkeypatch.setattr("sova.utils.gh.run", token)
        monkeypatch.setattr("sova.utils.shell.run", gh)
        monkeypatch.setitem(outcome._COMMAND_VALIDATORS, "address-pr", validator)
        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.project_dir = tmp_path

        with capture_logs() as logs:
            assert await outcome._validate_command_outcome(1, agent) == outcome.OutcomeValidation(None)
        assert envs == [None]
        assert [e["log_level"] for e in logs if e["event"] == event] == ["warning"]

    async def test_a_run_without_a_project_dir_inherits_the_environment(self, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import gh_reads

        resolve = AsyncMock()
        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        envs: list[dict[str, str] | None] = []

        async def gh(*_args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            envs.append(env)
            return _shell("x\n")

        monkeypatch.setattr("sova.utils.shell.run", gh)
        assert await gh_reads._fetch_pr_fields(7, None, "headRefOid", ".headRefOid") == ("x", False)
        assert envs == [None]
        resolve.assert_not_awaited()

    async def test_concurrent_validations_each_use_their_own_project_account(self, tmp_path: Path, monkeypatch) -> None:
        """A --multi hub validating two projects' runs at once never lends one project's token to the other."""
        from unittest.mock import MagicMock

        from sova.runs import gh_reads, outcome
        from sova.runs.pool import AgentState

        alpha, beta = tmp_path / "alpha", tmp_path / "beta"
        tokens = {alpha: "alpha-token", beta: "beta-token"}

        async def resolve(project_dir: Path) -> dict[str, str]:
            await asyncio.sleep(0)
            return {"GH_TOKEN": tokens[project_dir]}

        seen: list[tuple[Path, str]] = []

        async def gh(*_args: str, cwd: Path, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            seen.append((cwd, (env or {}).get("GH_TOKEN", "")))
            await asyncio.sleep(0)
            return _shell("x\n")

        async def validator(_run_id: int, agent: object) -> outcome.OutcomeValidation:
            for _ in range(3):
                await gh_reads._fetch_pr_fields(7, agent.project_dir, "headRefOid", ".headRefOid")
            return outcome.OutcomeValidation(None)

        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        monkeypatch.setattr("sova.utils.shell.run", gh)
        monkeypatch.setitem(outcome._COMMAND_VALIDATORS, "address-pr", validator)

        def agent_for(project_dir: Path) -> object:
            agent = MagicMock(spec=AgentState)
            agent.role = "command:address-pr"
            agent.project_dir = project_dir
            return agent

        await asyncio.gather(
            outcome._validate_command_outcome(1, agent_for(alpha)),
            outcome._validate_command_outcome(2, agent_for(beta)),
        )
        assert len(seen) == 6
        assert all(token == tokens[cwd] for cwd, token in seen)

    async def test_multi_hub_captures_the_baseline_with_the_project_account(
        self, tmp_path: Path, monkeypatch, project_gh_login
    ) -> None:
        """A --multi hub logged in as another account (its ambient GH_TOKEN) cannot see the project's repo."""
        from sova.runs.gh_reads import _capture_pr_head_sha

        project_gh_login("alice")

        async def gh(*args: str, env: dict[str, str] | None = None, **_kwargs: object) -> object:
            if (env or {}).get("GH_TOKEN") != "alice-token":
                return _shell(returncode=1, stderr="GraphQL: Could not resolve to a Repository")
            return _shell("abc123\n")

        monkeypatch.setattr("sova.utils.shell.run", gh)
        assert await _capture_pr_head_sha(7, tmp_path) == "abc123"

    @pytest.mark.parametrize(
        ("answer", "cause"),
        [
            pytest.param(
                _shell(returncode=1, stderr="HTTP 401: Bad credentials"), "HTTP 401: Bad credentials", id="gh-error"
            ),
            pytest.param(OSError("gh not found"), "gh not found", id="exception"),
        ],
    )
    async def test_a_failed_baseline_capture_warns_with_the_cause(
        self, tmp_path: Path, monkeypatch, project_gh_login, answer: object, cause: str
    ) -> None:
        from structlog.testing import capture_logs

        from sova.runs.gh_reads import _capture_pr_head_sha

        project_gh_login(None)

        async def gh(*_args: str, **_kwargs: object) -> object:
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr("sova.utils.shell.run", gh)
        with capture_logs() as logs:
            assert await _capture_pr_head_sha(7, tmp_path) is None
        (warning,) = [e for e in logs if e["event"] == "capture_pr_head_sha.failed"]
        assert warning["log_level"] == "warning"
        assert warning["cause"] == cause


_HEAD = "0123456789abcdef0123456789abcdef01234567"


def _address_review(sha: str | None, submitted: str = "2026-12-09T10:05:00Z") -> dict:
    """An address summary review whose marker names *sha* (none when None), submitted at *submitted*."""
    marker = f"<!-- sova-addressed: sha={sha} -->" if sha else "<!-- sova-addressed -->"
    return {"body": f"{marker}\nAddressed 3 findings.", "submittedAt": submitted}


class TestValidateAddressPrWithoutBaseline:
    """With no pre-run PR head, the run's own address summary naming the current head verifies it (#1637)."""

    @staticmethod
    def _agent(tmp_path: Path) -> object:
        from datetime import datetime, timezone
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState

        agent = MagicMock(spec=AgentState)
        agent.role = "command:address-pr"
        agent.pr_number = 7
        agent.pre_run_sha = None
        agent.pre_run_head_sha = None
        agent.worktree_path = None
        agent.project_dir = tmp_path
        agent.started_at_utc = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
        return agent

    @staticmethod
    async def _validate(
        agent: object, reviews: list[dict], committed: str | None = "2026-12-09T10:03:00Z", head: str = _HEAD
    ) -> tuple[object, object, object]:
        """Validate *agent* against a PR at *head* with *reviews*, whose head commit is dated *committed*."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.outcome import _validate_address_pr

        payload = json.dumps({"headRefOid": head, "reviews": reviews})
        with (
            patch("sova.runs.outcome._fetch_output_lines", new_callable=AsyncMock, return_value=["output"]),
            patch(
                "sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(payload, False)
            ) as fetch,
            patch(
                "sova.runs.outcome._fetch_head_committed_date", new_callable=AsyncMock, return_value=committed
            ) as dated,
        ):
            result = await _validate_address_pr(1, agent)
        return result, fetch, dated

    @pytest.mark.parametrize(
        ("reviews", "reason", "unverified"),
        [
            pytest.param([_address_review(_HEAD)], None, False, id="summary-names-the-head"),
            pytest.param([_address_review(_HEAD[:12])], None, False, id="short-sha-names-the-head"),
            pytest.param([_address_review(_HEAD[:7])], None, False, id="seven-char-sha-names-the-head"),
            pytest.param(
                [_address_review(_HEAD, "2026-12-09T09:55:00Z")],
                "address-pr exited before posting the address summary for PR #7",
                False,
                id="summary-predates-the-run",
            ),
            pytest.param(
                [_address_review("fedcba9876543210")],
                "PR head baseline was unavailable and the address summary names fedcba987654, "
                "not the current head 0123456789ab",
                True,
                id="head-moved-after-the-summary",
            ),
            pytest.param(
                [_address_review(None)],
                "PR head baseline was unavailable and the address summary names no commit",
                True,
                id="marker-without-sha",
            ),
            # A marker whose sha is under 7 hex characters is not a summary marker at all (SOVA_ADDRESSED_MARKER_RE),
            # so a prefix that short never matches the head by startswith.
            pytest.param(
                [{"body": f"<!-- sova-addressed: sha={_HEAD[:3]} -->", "submittedAt": "2026-12-09T10:05:00Z"}],
                "address-pr exited before posting the address summary for PR #7",
                False,
                id="three-char-sha-is-no-marker",
            ),
            pytest.param(
                [{"body": "<!-- sova-addressed: sha= -->", "submittedAt": "2026-12-09T10:05:00Z"}],
                "address-pr exited before posting the address summary for PR #7",
                False,
                id="empty-sha-is-no-marker",
            ),
            pytest.param(
                [],
                "address-pr exited before posting the address summary for PR #7 (no PR head baseline was captured)",
                False,
                id="no-summary",
            ),
        ],
    )
    async def test_outcome_from_the_address_summary(
        self, tmp_path: Path, reviews: list[dict], reason: str | None, unverified: bool
    ) -> None:
        result, fetch, _ = await self._validate(self._agent(tmp_path), reviews)
        assert fetch.await_args.args[2] == "headRefOid,reviews,url"
        if reason is None:
            assert result.failure_reason is None
        else:
            assert result.failure_reason is not None
            assert reason in result.failure_reason
            # A summary the PR shows was never posted fails, as on the baseline path; one that cannot be tied to
            # the head is recorded interrupted, never failed or done.
            assert result.network_blocked is unverified

    @pytest.mark.parametrize(
        ("committed", "reason"),
        [
            pytest.param(
                "2026-12-09T09:40:00Z",
                "the head 0123456789ab the address summary names was not committed during this run",
                id="head-committed-before-the-run",
            ),
            pytest.param(
                "yesterday",
                "the head 0123456789ab the address summary names was not committed during this run",
                id="unparseable-date",
            ),
            pytest.param(None, "the commit date of the head 0123456789ab could not be read", id="date-unreadable"),
        ],
    )
    async def test_a_summary_naming_a_head_older_than_the_run_is_unverified(
        self, tmp_path: Path, committed: str | None, reason: str
    ) -> None:
        """No push happened (or none can be shown) when the head the summary names predates the run."""
        agent = self._agent(tmp_path)
        result, _, dated = await self._validate(agent, [_address_review(_HEAD)], committed)
        dated.assert_awaited_once_with(agent, _HEAD, None)
        assert result.failure_reason == f"address-pr outcome unverified: PR head baseline was unavailable and {reason}"
        assert result.network_blocked

    async def test_a_verified_summary_still_runs_the_diff_guard(self, tmp_path: Path) -> None:
        """The summary path, with no baseline at all, hands the run to the diff guard and returns its verdict."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.outcome import OutcomeValidation

        agent = self._agent(tmp_path)
        assert agent.pre_run_sha is None
        assert agent.pre_run_head_sha is None
        guarded = OutcomeValidation("address-pr introduced a dependency pin downgrade: x 2->1 in pyproject.toml")
        with patch("sova.runs.outcome._check_pr_diff_guard", new_callable=AsyncMock, return_value=guarded) as guard:
            result, _, _ = await self._validate(agent, [_address_review(_HEAD)])
        guard.assert_awaited_once_with(agent)
        assert result == guarded

    async def test_the_real_diff_guard_skips_a_verified_run_without_a_baseline(self, tmp_path: Path) -> None:
        """With no pre-run commit the guard cannot diff, so a summary-verified run is done, and the skip is logged.

        Neither the summary's commit nor the PR base is the head before the run (the run may rewrite every
        commit), so no substitute baseline is used; the guard reads nothing and runs no git command.
        """
        from unittest.mock import AsyncMock, patch

        from structlog.testing import capture_logs

        with (
            patch("sova.core.pr_diff_guard.check_silent_revert", new_callable=AsyncMock) as revert,
            capture_logs() as logs,
        ):
            result, fetch, _ = await self._validate(self._agent(tmp_path), [_address_review(_HEAD)])
        assert result.failure_reason is None
        assert not result.network_blocked
        revert.assert_not_awaited()
        fetch.assert_awaited_once()
        (skipped,) = [e for e in logs if e["event"] == "validate_address_pr.diff_guard_skipped"]
        assert skipped["log_level"] == "warning"

    @pytest.mark.parametrize(
        ("reviews", "reason"),
        [
            pytest.param(
                [_address_review("fedcba9876543210", "2026-12-09T10:02:00Z"), _address_review(_HEAD)],
                None,
                id="older-sha-then-the-current-head",
            ),
            pytest.param(
                [_address_review(_HEAD, "2026-12-09T10:02:00Z"), _address_review("fedcba9876543210")],
                "the address summary names fedcba987654, not the current head 0123456789ab",
                id="current-head-then-a-newer-other-sha",
            ),
        ],
    )
    async def test_the_newest_of_several_summaries_decides(
        self, tmp_path: Path, reviews: list[dict], reason: str | None
    ) -> None:
        result, _, _ = await self._validate(self._agent(tmp_path), reviews)
        if reason is None:
            assert result.failure_reason is None
        else:
            assert reason in result.failure_reason
            assert result.network_blocked

    async def test_a_reviews_list_at_the_page_cap_with_no_summary_is_unverified_not_failed(
        self, tmp_path: Path
    ) -> None:
        """gh reads one fixed first page of reviews, so a summary missing from a full page is not proven missing."""
        from sova.runs import outcome

        other = {"body": "looks fine", "submittedAt": "2026-12-09T10:05:00Z"}
        result, _, _ = await self._validate(self._agent(tmp_path), [other] * outcome._GH_REVIEWS_PAGE_CAP)
        assert "has 100 reviews, so its newest address summary may be past the page gh reads" in result.failure_reason
        assert result.network_blocked

        short, _, _ = await self._validate(self._agent(tmp_path), [other] * (outcome._GH_REVIEWS_PAGE_CAP - 1))
        assert not short.network_blocked
        assert short.failure_reason.startswith("address-pr exited before posting the address summary")

    async def test_a_summary_found_in_a_capped_reviews_list_still_verifies(self, tmp_path: Path) -> None:
        from sova.runs import outcome

        other = {"body": "looks fine", "submittedAt": "2026-12-09T10:05:00Z"}
        reviews = [other] * (outcome._GH_REVIEWS_PAGE_CAP - 1) + [_address_review(_HEAD)]
        result, _, _ = await self._validate(self._agent(tmp_path), reviews)
        assert result.failure_reason is None

    async def test_the_diff_guard_runs_against_the_local_head_when_the_pr_head_baseline_is_missing(
        self, tmp_path: Path
    ) -> None:
        """pre_run_sha is None here, but the worktree's own HEAD at spawn is the guard's baseline (never skipped)."""
        from unittest.mock import AsyncMock, MagicMock, patch

        agent = self._agent(tmp_path)
        agent.pre_run_head_sha = "a" * 40
        clean = MagicMock(ok=True, inconclusive=False, pre_merge_base=None, post_merge_base=None)
        with (
            patch("sova.core.pr_diff_guard.check_silent_revert", new_callable=AsyncMock, return_value=clean) as revert,
            patch("sova.runs.outcome.load_config"),
            patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(None, False)),
        ):
            from sova.runs.outcome import _check_pr_diff_guard

            result = await _check_pr_diff_guard(agent)
        assert result.failure_reason is None
        revert.assert_awaited_once()
        assert revert.await_args.args[2] == "a" * 40

    @pytest.mark.parametrize(
        ("pr_url", "endpoint", "host_args"),
        [
            pytest.param(
                "https://github.com/acme/widgets/pull/7", f"repos/acme/widgets/commits/{_HEAD}", (), id="github"
            ),
            pytest.param(
                "https://ghe.example.com/acme/widgets/pull/7",
                f"repos/acme/widgets/commits/{_HEAD}",
                ("--hostname", "ghe.example.com"),
                id="enterprise-host",
            ),
            pytest.param(None, f"repos/{{owner}}/{{repo}}/commits/{_HEAD}", (), id="no-url"),
            pytest.param("not a url", f"repos/{{owner}}/{{repo}}/commits/{_HEAD}", (), id="unparseable-url"),
        ],
    )
    async def test_the_head_date_is_read_from_the_prs_own_repo(
        self, tmp_path: Path, monkeypatch, pr_url: str | None, endpoint: str, host_args: tuple[str, ...]
    ) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import gh_reads, outcome

        seen: list[tuple[tuple[str, ...], object]] = []

        async def gh(*args: str, cwd: object = None, **_kwargs: object) -> object:
            seen.append((args, cwd))
            return _shell("2026-12-09T10:03:00Z\n")

        agent = self._agent(tmp_path)
        agent.worktree_path = tmp_path / "wt"
        resolve = AsyncMock(return_value=None)
        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        monkeypatch.setattr("sova.utils.shell.run", gh)
        assert await outcome._fetch_head_committed_date(agent, _HEAD, pr_url) == "2026-12-09T10:03:00Z"
        resolve.assert_awaited_once_with(tmp_path)
        ((args, cwd),) = seen
        assert args[:2] == ("gh", "api")
        assert args[2 : 2 + len(host_args)] == host_args
        assert endpoint in args
        assert cwd == tmp_path / "wt", "placeholders resolve from the run's checkout, as the diff guard does"

    async def test_gh_documents_verify_a_run_end_to_end(self, tmp_path: Path, monkeypatch) -> None:
        """Through the real gh reads, with what gh prints for each command after its --jq filter."""
        from unittest.mock import AsyncMock, patch

        from sova.runs import gh_reads, outcome

        calls: list[tuple[str, ...]] = []

        async def gh(*args: str, **_kwargs: object) -> object:
            calls.append(args)
            if args[:3] == ("gh", "pr", "view"):
                assert args[-2:] == ("--jq", outcome._ADDRESS_PR_FIELDS_JQ)
                return _shell(
                    json.dumps(
                        {
                            "headRefOid": _HEAD,
                            "reviews": [_address_review(_HEAD)],
                            "url": "https://github.com/acme/widgets/pull/7",
                        }
                    )
                    + "\n"
                )
            assert args[-2:] == ("--jq", outcome._HEAD_COMMIT_DATE_JQ)
            return _shell("2026-12-09T10:03:00Z\n")

        resolve = AsyncMock(return_value=None)
        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        monkeypatch.setattr("sova.utils.shell.run", gh)
        with patch("sova.runs.outcome._fetch_output_lines", new_callable=AsyncMock, return_value=["output"]):
            result = await outcome._validate_address_pr(1, self._agent(tmp_path))
        assert result == outcome.OutcomeValidation(None)
        resolve.assert_awaited_with(tmp_path)
        assert [args[:3] for args in calls] == [
            ("gh", "pr", "view"),
            ("gh", "api", f"repos/acme/widgets/commits/{_HEAD}"),
        ]

    @pytest.mark.skipif(shutil.which("jq") is None, reason="needs the jq binary to run gh's --jq filters")
    def test_the_jq_filters_read_real_gh_documents(self) -> None:
        """The filters applied to the JSON gh and the REST API return, as gh's --jq applies them."""
        from sova.runs import outcome

        def jq(expr: str, document: dict) -> str:
            return subprocess.run(
                ["jq", "-c", expr], input=json.dumps(document), capture_output=True, text=True, check=True
            ).stdout.strip()

        review = {"author": {"login": "sova"}, "state": "COMMENTED", **_address_review(_HEAD)}
        url = "https://github.com/acme/widgets/pull/7"
        pr_view = {"headRefOid": _HEAD, "reviews": [review], "number": 7, "url": url}
        assert json.loads(jq(outcome._ADDRESS_PR_FIELDS_JQ, pr_view)) == {
            "headRefOid": _HEAD,
            "reviews": [review],
            "url": url,
        }

        commit = {
            "sha": _HEAD,
            "commit": {
                "author": {"name": "a", "date": "2026-12-09T09:00:00Z"},
                "committer": {"name": "c", "date": "2026-12-09T10:03:00Z"},
                "message": "fix: x",
            },
        }
        assert jq(outcome._HEAD_COMMIT_DATE_JQ, commit) == '"2026-12-09T10:03:00Z"'

    @pytest.mark.parametrize(
        ("answer", "head"),
        [
            pytest.param(_shell(returncode=1, stderr="HTTP 404: No commit found"), _HEAD, id="gh-error"),
            pytest.param(OSError("gh not found"), _HEAD, id="exception"),
            pytest.param(_shell(""), _HEAD, id="empty-answer"),
            pytest.param(None, "../../etc", id="not-a-sha"),
        ],
    )
    async def test_an_unreadable_head_date_is_none_and_warned(
        self, tmp_path: Path, monkeypatch, answer: object, head: str
    ) -> None:
        from unittest.mock import AsyncMock

        from structlog.testing import capture_logs

        from sova.runs import gh_reads, outcome

        async def gh(*_args: str, **_kwargs: object) -> object:
            if answer is None:
                raise AssertionError("gh must not run for a head that is not a sha")
            if isinstance(answer, Exception):
                raise answer
            return answer

        resolve = AsyncMock(return_value=None)
        monkeypatch.setattr(gh_reads, "_resolve_project_gh_env", resolve)
        monkeypatch.setattr("sova.utils.shell.run", gh)
        with capture_logs() as logs:
            assert await outcome._fetch_head_committed_date(self._agent(tmp_path), head) is None
        assert resolve.await_count == (0 if answer is None else 1), "the patched resolver is the one gh reads use"
        assert [e["log_level"] for e in logs if e["event"] == "validate_address_pr.head_date_failed"] == ["warning"]

    @pytest.mark.parametrize(
        "fetched",
        [
            pytest.param((None, True), id="network-blocked"),
            pytest.param(("not json", False), id="invalid-json"),
            pytest.param(('["a list"]', False), id="not-an-object"),
        ],
    )
    async def test_an_unreadable_pr_is_unverified(self, tmp_path: Path, fetched: tuple[str | None, bool]) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.runs.outcome import _validate_address_pr

        with (
            patch("sova.runs.outcome._fetch_output_lines", new_callable=AsyncMock, return_value=["output"]),
            patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=fetched),
        ):
            result = await _validate_address_pr(1, self._agent(tmp_path))
        assert result.failure_reason == (
            "address-pr outcome unverified: PR head baseline was unavailable and PR #7 could not be read"
        )
        assert result.network_blocked
