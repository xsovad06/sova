"""Tests for reliability_service (issue #979)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from sova.dashboard.services import reliability_service
from sova.db.models import CostRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.llm.errors import (
    LLMTimeoutError,
    format_base_update_failure,
    format_check_queue_timeout,
    format_check_timeout,
    format_fix_llm_failure,
)

NOW = datetime.now(timezone.utc)


# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


async def _add(*objs) -> None:
    async with await get_session() as session:
        for obj in objs:
            session.add(obj)
        await session.commit()


def _run(
    role: str,
    status: str,
    *,
    days_ago: int = 1,
    cost: str = "0",
    error: str | None = None,
    termination_reason: str | None = None,
) -> TaskRun:
    return TaskRun(
        role=role,
        status=status,
        started_at=NOW - timedelta(days=days_ago),
        total_cost_usd=Decimal(cost),
        error_message=error,
        termination_reason=termination_reason,
    )


class TestClassifyFailureCause:
    @pytest.mark.parametrize(
        ("msg", "expected"),
        [
            pytest.param(None, "unclassified", id="none-message-is-unclassified"),
            pytest.param("", "unclassified", id="empty-message-is-unclassified"),
            pytest.param("step_hard_timeout", "step_timeout", id="step-hard-timeout"),
            pytest.param(
                "fix_llm_timeout on cycle 2: LLM call exceeded budget", "fix_llm_timeout", id="fix-llm-timeout"
            ),
            pytest.param("fix_llm_failed on cycle 1: bad response", "fix_llm_failed", id="fix-llm-failed"),
            pytest.param(
                "develop_llm_timeout (budget 1135s): Command timed out after 1135s",
                "develop_llm_timeout",
                id="develop-llm-timeout",
            ),
            pytest.param(format_check_timeout(600, 600, 0), "check_timeout", id="check-timeout-initial-run"),
            pytest.param(format_check_timeout(600, 600, 1), "check_timeout", id="check-timeout-after-fix-cycle"),
            pytest.param(
                format_base_update_failure("main", "conflicting files: llm/rate_limit.py"),
                "base_update_failed",
                id="base-update-failed",
            ),
            pytest.param(
                format_base_update_failure("main", "conflicting files: network/econnreset.py"),
                "base_update_failed",
                id="base-update-failed-naming-a-network-file",
            ),
            pytest.param(
                format_check_timeout(120, 900, 0), "check_timeout", id="check-timeout-capped-by-step-deadline"
            ),
            pytest.param(
                format_check_queue_timeout(7200.4, 7200, "run #3 (issue 9, sova, pid 1, since 10:00:00)"),
                "check_queue_timeout",
                id="check-queue-timeout",
            ),
            pytest.param(
                format_fix_llm_failure(LLMTimeoutError("exceeded develop.check_timeout"), 2),
                "fix_llm_timeout",
                id="fix-llm-timeout-naming-check-timeout-is-not-check-timeout",
            ),
            pytest.param(
                "Process exited with code 1 (step=develop); last output: boom", "process_exit", id="process-exit-shape"
            ),
            # asyncio reports a signal-terminated process as a negative exit code (e.g. -9 for SIGKILL/OOM, -15
            # for SIGTERM), per the termination provenance work documented in .claude/rules/architecture.md.
            pytest.param(
                "Process exited with code -9 (step=develop); last output: oom-killed",
                "process_exit",
                id="process-exit-negative-code-from-signal-termination",
            ),
            pytest.param("No commits ahead of base branch after commit step", "gate_check", id="gate-check-reason"),
            # Verbatim from a real outage (Gwym run 1612). _build_exit_failure_message() wraps the real cause in
            # the "Process exited with code N" shape, so without the leading network rule _PROCESS_EXIT_RE claims
            # this first and an outage is reported as a generic nonzero exit.
            pytest.param(
                "Process exited with code 1; last output: "
                "[stderr] RuntimeError: Failed to fetch issue #659: error connecting to api.github.com | "
                "[stderr] check your internet connection or https://githubstatus.com",
                "network_unreachable",
                id="network-outage-wins-over-process-exit-shape",
            ),
            # The fix_llm_* buckets exist to measure how well SOVA's own fix loop converges (issue #977); an
            # outage-caused timeout left in that bucket is a false data point for exactly that measurement.
            pytest.param(
                "fix_llm_timeout on cycle 1: Can't reach the API server (ENOTFOUND)",
                "network_unreachable",
                id="network-outage-wins-over-fix-llm-prefix",
            ),
            pytest.param(
                "Claude CLI failed (exit 1): terminal_reason=api_error; is_error=true; "
                "API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)",
                "network_unreachable",
                id="claude-cli-dns-failure",
            ),
            pytest.param(
                "Command failed: git push -u origin feat/issue-659\nExit code: 128\n"
                "stderr: ssh: connect to host github.com port 22: Operation timed out\n"
                "fatal: Could not read from remote repository.",
                "network_unreachable",
                id="git-push-ssh-transport-failure",
            ),
            # The leading network rule must not swallow unrelated buckets: a bare local timeout has no remote
            # endpoint to corroborate it.
            pytest.param("step_hard_timeout", "step_timeout", id="local-timeout-is-not-reclassified-as-network"),
            # billing/rate-limit/model-unavailable are ambiguous labels too (see _AMBIGUOUS_LLM_LABELS): an LLM
            # context marker is required, same as llm_provider_unavailable/llm_timeout.
            pytest.param(
                "anthropic: budget_exhausted, cannot enforce a budget cap natively",
                "llm_billing",
                id="llm-billing-delegates-to-classify-error",
            ),
            pytest.param("anthropic API error: provider returned 429", "llm_rate_limit", id="llm-rate-limit"),
            # Unlike billing/rate-limit/model-unavailable, "llm_configuration" is not ambiguous: the token is
            # SOVA-generated and namespaced (CodexRuntime.spawn()), so it classifies without an LLM context
            # marker, distinct from a billing incident in the reliability view.
            pytest.param(
                "sova_configuration_error: Codex CLI cannot enforce a budget cap (requested $5.00)",
                "llm_configuration",
                id="llm-configuration-needs-no-context-marker",
            ),
            pytest.param("something totally unexpected happened", "other", id="unmatched-message-is-other"),
            # Mirrors classify_error()'s own terminal-first scan: billing wins over rate limit.
            pytest.param(
                "claude cli: budget_exhausted while provider returned 429",
                "llm_billing",
                id="multi-match-prefers-terminal-first-like-classify-error",
            ),
            # LLM-scoped messages still classify.
            pytest.param(
                "[Errno 2] No such file or directory: 'claude'", "llm_provider_unavailable", id="llm-missing-binary"
            ),
            pytest.param("claude cli connection refused", "llm_provider_unavailable", id="llm-connection-refused"),
            pytest.param("LLM invocation timed out after 600s", "llm_timeout", id="llm-invocation-timed-out"),
            pytest.param("anthropic request timed out", "llm_timeout", id="anthropic-request-timed-out"),
            pytest.param(
                "anthropic model is not available on your vertex deployment",
                "llm_model_unavailable",
                id="llm-model-unavailable",
            ),
            pytest.param("claude code rate_limit exceeded, backing off", "llm_rate_limit", id="llm-rate-limit-backoff"),
            pytest.param(
                "Claude CLI failed (exit 1): API Error: Opus 5.5's safeguards flagged this message",
                "llm_content_filtered",
                id="llm-content-filtered",
            ),
            # "is not available" alone (classify_error()'s ModelUnavailableError pattern) could just as easily
            # describe an unrelated feature-gating message.
            pytest.param(
                "This action is not available while the repository is archived",
                "other",
                id="bare-model-unavailable-without-llm-marker-is-other",
            ),
            # Every SOVA path contains ".claude/", so it must not act as an LLM signal.
            pytest.param(
                "cannot read /home/u/.claude/agent-control/handoff.json: No such file or directory",
                "other",
                id="bare-claude-path-segment-does-not-corroborate",
            ),
            # A generic adapter/network error naming its own "provider" (e.g. a Jira TaskAdapter) must not be
            # misclassified as an LLM outage just because the word "provider" appears in the message.
            pytest.param(
                "TaskAdapter for provider 'jira' failed: no such file or directory",
                "other",
                id="bare-provider-word-does-not-corroborate-llm-outage",
            ),
        ],
    )
    def test_classify_failure_cause(self, msg: str | None, expected: str) -> None:
        assert reliability_service.classify_failure_cause(msg) == expected

    @pytest.mark.parametrize(
        "msg",
        [
            # GitHub API rate limiting (sova/supervisor/github_quota.py) carries
            # no LLM-specific vocabulary at all, but would satisfy classify_error()'s
            # rate-limit pattern ("429") on its own.
            "GitHub API rate limit exceeded, retry after 60s (status 429)",
            # CI minutes budget (sova/supervisor/ci_budget.py).
            "CI budget exceeded, skipping checks (budget_exhausted)",
            # CodeRabbit review quota (sova/supervisor/coderabbit_quota.py).
            "CodeRabbit review quota exhausted, rate_limit hit for this repo",
        ],
    )
    def test_non_llm_quota_and_billing_messages_are_not_reported_as_llm_outages(self, msg: str) -> None:
        assert reliability_service.classify_failure_cause(msg) == "other"


class TestStatusPartition:
    def test_every_terminal_status_lands_in_exactly_one_bucket(self) -> None:
        """get_success_by_role() promises done + failures + paused_by_sova + stopped_by_user == total_runs.

        That only holds while classify_run_outcome() buckets every terminal
        status. A new TaskRun status added to TASK_RUN_TERMINAL without a bucket
        raises here instead of landing in total_runs and in no column.
        """
        from sova.core.state import FAILURE_STATUSES, TASK_RUN_TERMINAL, RunOutcome, classify_run_outcome

        # The expected partition is spelled out, so a new terminal status forces a deliberate update here, and a
        # status moved to the wrong bucket (interrupted as paused, paused as a failure) fails by name.
        expected = {
            "done": RunOutcome.SUCCESS,
            "failed": RunOutcome.FAILURE,
            "rejected": RunOutcome.FAILURE,
            "interrupted": RunOutcome.FAILURE,
            "paused": RunOutcome.PAUSED_BY_SOVA,
            "awaiting_approval": RunOutcome.PAUSED_BY_SOVA,
            "stopped": RunOutcome.PAUSED_BY_SOVA,
        }
        assert set(expected) == TASK_RUN_TERMINAL
        for status, outcome in expected.items():
            assert classify_run_outcome(status) is outcome, status
        assert {s for s, o in expected.items() if o is RunOutcome.FAILURE} == FAILURE_STATUSES
        # A user's stop is the one case the status alone does not decide.
        assert classify_run_outcome("stopped", "manual_stop") is RunOutcome.STOPPED_BY_USER


class TestGetSuccessByRole:
    async def test_insufficient_data_below_min_runs(self) -> None:
        await _add(_run("researcher", "done"), _run("researcher", "failed"))
        async with await get_session() as session:
            rows = await reliability_service.get_success_by_role(session)
        assert rows[0]["insufficient_data"] is True
        assert rows[0]["total_runs"] == 2
        assert rows[0]["success_rate"] == 0.5

    async def test_window_excludes_runs_outside_days(self) -> None:
        await _add(_run("developer", "done", days_ago=1), _run("developer", "done", days_ago=45))
        async with await get_session() as session:
            rows = await reliability_service.get_success_by_role(session, days=30)
        assert rows[0]["total_runs"] == 1


class TestGetFailureTaxonomy:
    async def test_empty_when_no_failures(self) -> None:
        await _add(*[_run("developer", "done") for _ in range(5)])
        async with await get_session() as session:
            rows = await reliability_service.get_failure_taxonomy(session)
        assert rows == []

    async def test_sorted_highest_count_first(self) -> None:
        await _add(
            *[_run("developer", "failed", error="step_hard_timeout") for _ in range(3)],
            _run("developer", "failed", error="odd one-off failure"),
        )
        async with await get_session() as session:
            rows = await reliability_service.get_failure_taxonomy(session)
        assert rows[0]["cause"] == "step_timeout"
        assert rows[0]["count"] == 3

    async def test_top_failing_step_from_step_executions(self) -> None:
        run = _run("developer", "failed", error="No commits ahead of base branch after commit step")
        await _add(run)
        async with await get_session() as session:
            step = StepExecution(task_run_id=run.id, step_name="commit", status="failed")
            session.add(step)
            await session.commit()

        async with await get_session() as session:
            rows = await reliability_service.get_failure_taxonomy(session)
        assert rows[0]["top_failing_step"] == "commit"

    async def test_top_failing_step_none_when_no_step_execution(self) -> None:
        await _add(_run("developer", "interrupted", error=None))
        async with await get_session() as session:
            rows = await reliability_service.get_failure_taxonomy(session)
        assert rows[0]["top_failing_step"] is None


class TestGetSpendByOutcome:
    async def test_empty_when_no_terminal_runs(self) -> None:
        async with await get_session() as session:
            data = await reliability_service.get_spend_by_outcome(session)
        assert data["completing"]["run_count"] == 0
        assert data["completing"]["cost_usd"] == Decimal("0")
        assert data["non_completing"]["run_count"] == 0

    async def test_tokens_joined_from_cost_record(self) -> None:
        run = _run("developer", "done", cost="1.00")
        await _add(run)
        async with await get_session() as session:
            session.add(
                CostRecord(
                    task_run_id=run.id,
                    phase="develop",
                    model="claude-sonnet-5",
                    input_tokens=100,
                    output_tokens=50,
                )
            )
            await session.commit()

        async with await get_session() as session:
            data = await reliability_service.get_spend_by_outcome(session)
        assert data["completing"]["tokens_in"] == 100
        assert data["completing"]["tokens_out"] == 50

    async def test_orphan_cost_records_are_ignored(self) -> None:
        run = _run("developer", "done", cost="1.00")
        await _add(run)
        async with await get_session() as session:
            session.add(CostRecord(task_run_id=None, phase="develop", model="claude-sonnet-5", input_tokens=999))
            await session.commit()

        async with await get_session() as session:
            data = await reliability_service.get_spend_by_outcome(session)
        assert data["completing"]["tokens_in"] == 0


def _month_start(months_back: int = 0) -> datetime:
    index = NOW.year * 12 + NOW.month - 1 - months_back
    return datetime(index // 12, index % 12 + 1, 10, 12, tzinfo=timezone.utc)


def _done(
    role: str | None, *, started_at: datetime | None = None, minutes: int | None = 10, cost: str = "1"
) -> TaskRun:
    started = started_at or NOW - timedelta(days=1)
    return TaskRun(
        role=role,
        status="done",
        started_at=started,
        ended_at=started + timedelta(minutes=minutes) if minutes is not None else None,
        total_cost_usd=Decimal(cost),
    )


def _cost(run: TaskRun, phase: str = "develop", **kwargs) -> CostRecord:
    values = {"input_tokens": 0, "output_tokens": 0, "model": "claude-sonnet-5-5"} | kwargs
    # Every writer stores cache_tokens as the granular sum (sova/llm/cost.py, agent_db.py).
    values.setdefault("cache_tokens", (values.get("cache_read_tokens") or 0) + (values.get("cache_write_tokens") or 0))
    return CostRecord(task_run_id=run.id, phase=phase, **values)


def _step(run: TaskRun, name: str) -> StepExecution:
    return StepExecution(task_run_id=run.id, step_name=name, status="done")


class TestStepNamesExist:
    def test_split_step_names_are_registered(self) -> None:
        from sova.core.steps import STEP_REGISTRY

        assert reliability_service._DEVELOP_STEP in STEP_REGISTRY
        assert reliability_service._ADDRESS_REVIEW_STEP in STEP_REGISTRY


class TestMonthWindowStart:
    def test_one_month_is_the_current_month(self) -> None:
        start = reliability_service._month_window_start(1)
        assert (start.year, start.month, start.day) == (NOW.year, NOW.month, 1)
        assert start.tzinfo is not None


class TestGetUsageByRole:
    async def test_empty(self) -> None:
        async with await get_session() as session:
            assert await reliability_service.get_usage_by_role(session) == []

    async def test_runs_before_the_window_are_excluded(self) -> None:
        await _add(_done("reviewer", started_at=_month_start(5)), _done("triage", started_at=_month_start(1)))
        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_role(session, months=2)
        assert [r["role"] for r in rows] == ["triage"]

    async def test_legacy_command_roles_fold_and_empty_role_is_unknown(self) -> None:
        await _add(
            _done("command:/integrate-pr 123"),
            _done("command:/integrate-pr"),
            _done("command:"),
            _done(""),
        )
        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_role(session)
        counts = {r["role"]: r["done_runs"] for r in rows}
        assert counts == {"command:integrate-pr": 2, "unknown": 2}

    async def test_developer_split_by_step_with_develop_taking_precedence(self) -> None:
        initial = _done("developer")
        addressing = _done("developer")
        both = _done("developer")
        bare = _done("developer")
        await _add(initial, addressing, both, bare)
        await _add(
            _step(initial, "develop"),
            _step(addressing, "address_review"),
            _step(both, "address_review"),
            _step(both, "develop"),
            _step(both, "develop"),
        )
        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_role(session)
        counts = {r["role"]: r["done_runs"] for r in rows}
        assert counts == {"developer": 1, "developer:address-review": 1, "developer:develop": 2}

    async def test_runs_without_cost_records_are_not_averaged_as_zero(self) -> None:
        with_usage = _done("reviewer", cost="2")
        without = _done("reviewer", cost="0")
        await _add(with_usage, without)
        await _add(_cost(with_usage, num_turns=8, input_tokens=100, output_tokens=10))
        async with await get_session() as session:
            (row,) = await reliability_service.get_usage_by_role(session)
        assert row["done_runs"] == 2
        assert row["avg_cost_usd"] == Decimal("1")
        assert row["avg_turns"] == 8.0
        assert row["avg_context_tokens"] == 100.0
        assert row["avg_output_tokens"] == 10.0

    async def test_null_ended_at_falls_back_to_cost_record_duration(self) -> None:
        run = _done("reviewer", minutes=None)
        await _add(run)
        await _add(_cost(run, duration_ms=30_000), _cost(run, phase="commit", duration_ms=15_000))
        async with await get_session() as session:
            (row,) = await reliability_service.get_usage_by_role(session)
        assert row["avg_duration_seconds"] == 45.0

    async def test_duration_none_when_no_run_has_one(self) -> None:
        await _add(_done("reviewer", minutes=None))
        async with await get_session() as session:
            (row,) = await reliability_service.get_usage_by_role(session)
        assert row["avg_duration_seconds"] is None

    async def test_negative_duration_is_clamped(self) -> None:
        run = _done("reviewer", minutes=-5)
        await _add(run)
        async with await get_session() as session:
            (row,) = await reliability_service.get_usage_by_role(session)
        assert row["avg_duration_seconds"] == 0.0


class TestGetUsageByStep:
    async def test_empty(self) -> None:
        async with await get_session() as session:
            assert await reliability_service.get_usage_by_step(session) == []

    async def test_a_steps_records_are_summed_per_run_before_averaging(self) -> None:
        run = _done("developer")
        await _add(run)
        await _add(_cost(run, "develop", num_turns=4), _cost(run, "develop", num_turns=6))
        async with await get_session() as session:
            (row,) = await reliability_service.get_usage_by_step(session)
        assert row["runs"] == 1
        assert row["avg_turns"] == 10.0

    async def test_command_phase_rows(self) -> None:
        one = _done("command:/integrate-pr 7")
        two = _done("command:/integrate-pr")
        other = _done("command:/address-pr 9")
        await _add(one, two, other)
        one.phase_usage = [
            {"phase": "ci-wait", "model_calls": 4, "context_tokens": 4000, "duration_ms": 10_000},
            {"phase": "merge", "model_calls": 2, "context_tokens": 2000, "duration_ms": 2_000},
        ]
        two.phase_usage = [{"phase": "ci-wait", "model_calls": 8, "context_tokens": 8000, "duration_ms": 30_000}]
        other.phase_usage = [{"phase": "fix", "model_calls": 5, "context_tokens": 500, "duration_ms": 1_000}]
        async with await get_session() as session:
            session.add_all([one, two, other])
            await session.commit()
        await _add(_cost(one, "agent", num_turns=50, output_tokens=999, cost_usd=Decimal("5")))

        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_step(session)

        assert [(r["kind"], r["command"], r["name"]) for r in rows] == [
            ("command_phase", "command:address-pr", "fix"),
            ("command_phase", "command:integrate-pr", "ci-wait"),
            ("command_phase", "command:integrate-pr", "merge"),
        ]
        ci_wait = rows[1]
        assert ci_wait["runs"] == 2
        assert ci_wait["avg_model_calls"] == 6.0
        assert ci_wait["avg_context_tokens"] == 6000.0
        assert ci_wait["avg_duration_seconds"] == 20.0
        assert ci_wait["avg_turns"] is None
        assert ci_wait["avg_output_tokens"] is None
        assert ci_wait["avg_cost_usd"] is None

    async def test_malformed_phase_usage_is_skipped(self) -> None:
        bad_shape = _done("command:/integrate-pr")
        mixed = _done("command:/integrate-pr")
        await _add(bad_shape, mixed)
        bad_shape.phase_usage = {"phase": "merge"}
        mixed.phase_usage = [
            "merge",
            {"phase": "merge"},
            {"phase": "", "model_calls": 1, "context_tokens": 1, "duration_ms": 1},
            {"phase": "merge", "model_calls": True, "context_tokens": 1, "duration_ms": 1},
            {"phase": "merge", "model_calls": -1, "context_tokens": 1, "duration_ms": 1},
            {"phase": "report", "model_calls": 3, "context_tokens": 30, "duration_ms": 3000},
        ]
        async with await get_session() as session:
            session.add_all([bad_shape, mixed])
            await session.commit()
        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_step(session)
        assert [(r["name"], r["runs"]) for r in rows] == [("report", 1)]

    async def test_phase_usage_of_a_non_command_run_is_ignored(self) -> None:
        command = _done("command:/integrate-pr")
        developer = _done("developer")
        outside = _done("command:/integrate-pr", started_at=NOW - timedelta(days=60))
        await _add(command, developer, outside)
        command.phase_usage = [{"phase": "merge", "model_calls": 2, "context_tokens": 20, "duration_ms": 2000}]
        developer.phase_usage = [{"phase": "develop", "model_calls": 9, "context_tokens": 90, "duration_ms": 9000}]
        outside.phase_usage = [{"phase": "stale", "model_calls": 1, "context_tokens": 1, "duration_ms": 1}]
        async with await get_session() as session:
            session.add_all([command, developer, outside])
            await session.commit()
        async with await get_session() as session:
            rows = await reliability_service.get_usage_by_step(session)
        assert [(r["kind"], r["command"], r["name"], r["avg_model_calls"]) for r in rows] == [
            ("command_phase", "command:integrate-pr", "merge", 2.0)
        ]
