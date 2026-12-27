"""Tests for unified work item state service."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.config.models import ProjectConfig, TaskSourceConfig
from sova.dashboard.services.work_item_service import (
    GraphConfigError,
    _append_standalone_pr_items,
    _attach_merge_blockers,
    _build_pr_item,
    _build_task_item,
    _classify_queue_item,
    _extract_handoff_summary,
    _format_pr_details,
    _format_running_agent,
    _format_sova_context,
    _graph_key,
    _index_handoffs,
    _index_prs_by_issue,
    _index_running_agents,
    _issues_linked_by_prs,
    _ItemSettings,
    _jira_project_prs,
    _load_graph_or_none,
    _parse_issue_number,
    board_exclusions,
    cancel_graph_builds,
    get_next_tasks,
    get_work_items,
    load_dependency_graph,
    load_ranking_graph,
    next_task_exclusions,
    rank_graph_entries,
    ranked_task_payload,
)
from sova.supervisor.dependency_graph import DependencyGraph
from sova.supervisor.suitability import rank_next_tasks
from sova.work.state import (
    PRFacts,
    Resolution,
    WorkItemState,
    WorkStage,
    build_pr_facts,
    compute_work_item_resolution,
    compute_work_item_state,
    describe_reason_chain,
    get_actions,
    resolve_next_action,
    sort_items,
    work_stage,
)


@pytest.fixture(autouse=True)
def _no_real_dependency_graph():
    """get_work_items() loads the dependency graph; keep every test off the real tracker.

    An empty graph is what a project with no tracked issues yields, so each queue
    task classifies as blocked ("graph unavailable") unless a test supplies its own graph.
    """
    with patch(
        "sova.dashboard.services.work_item_service.load_dependency_graph",
        new_callable=AsyncMock,
        return_value=DependencyGraph([]),
    ) as mock_load:
        yield mock_load


def _state(**kwargs: object) -> WorkItemState:
    defaults: dict[str, object] = {
        "task_state": None,
        "pr_data": None,
        "running_agent": None,
    }
    defaults.update(kwargs)
    return compute_work_item_state(**defaults)  # type: ignore[arg-type]


class TestComputeWorkItemState:
    """Priority cascade: running > PR (via resolve_next_action(), #991) > label.

    compute_work_item_state() is now a thin adapter over resolve_next_action():
    it no longer trusts pr_data["computed_state"] for CI/draft/mergeable, only for
    deriving external_changes_requested. See TestResolveNextAction for the full
    golden table over the ladder itself.
    """

    # Priority 1: Running agent

    def test_running_agent_overrides_everything(self) -> None:
        assert (
            _state(
                task_state="in_review",
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                running_agent={"run_id": 1, "role": "developer"},
            )
            == WorkItemState.AGENT_RUNNING
        )

    def test_running_agent_alone(self) -> None:
        assert _state(running_agent={"run_id": 1, "role": "triage"}) == WorkItemState.AGENT_RUNNING

    # Priority 2: PR state (SOVA-adjusted)

    def test_sova_block_verdict_with_pr(self) -> None:
        """A blocking SOVA verdict overrides PR state to PR_SOVA_CHANGES."""
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                sova_verdict={"verdict": "block", "has_sova_review": True, "reviewed_at": "2026-07-24T10:00:00Z"},
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    def test_sova_revise_verdict_with_pr(self) -> None:
        """A revise SOVA verdict overrides PR state to PR_SOVA_CHANGES."""
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                sova_verdict={"verdict": "revise", "has_sova_review": True, "reviewed_at": "2026-07-24T10:00:00Z"},
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    def test_stale_sova_verdict_falls_to_sova_pending(self) -> None:
        """A verdict anchored to an older commit than the current head is treated as no current
        review (resolve_next_action() rule 8/10), not as a pass-through of the raw PR state."""
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "head_sha": "def456",
                },
                sova_verdict={"verdict": "block", "has_sova_review": True, "review_head_sha": "abc123"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_bot_approval_does_not_erase_anchored_revise_verdict(self) -> None:
        """Reproduces the original bug: a revise verdict anchored to SHA X, followed by a
        bot approval, with the PR head SHA still X, must remain revise (not discarded)."""
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "head_sha": "abc123",
                    "latest_approval_at": None,  # bot approvals are excluded upstream
                },
                sova_verdict={"verdict": "revise", "has_sova_review": True, "review_head_sha": "abc123"},
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    def test_anchored_verdict_stale_once_pr_head_advances(self) -> None:
        """A verdict anchored to an old SHA is reported stale once new commits are pushed."""
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "head_sha": "new_sha_after_push",
                },
                sova_verdict={"verdict": "revise", "has_sova_review": True, "review_head_sha": "old_sha"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_anchored_approve_verdict_stale_once_pr_head_advances(self) -> None:
        """An approve anchored to an old SHA must not unlock integration of a newer head.

        Issue #1251: an address-pr squash that pushes new commits after an approve
        would otherwise ship content the reviewer never saw. Every other input here
        satisfies rule 12, so only the stale anchor keeps it from PR_READY_TO_MERGE.
        """
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "is_draft": False,
                    "mergeable": "MERGEABLE",
                    "ci_status": "passed",
                    "head_sha": "new_sha_after_push",
                },
                sova_verdict={"verdict": "approve", "has_sova_review": True, "review_head_sha": "old_sha"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    # Priority 3: PR state

    def test_pr_ready_to_merge(self) -> None:
        """Reaching PR_READY_TO_MERGE now requires the full rule-12 fact set: an approve verdict
        plus green CI plus a mergeable PR, not just an "approved_ci_green" computed_state."""
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "is_draft": False,
                    "mergeable": "MERGEABLE",
                    "ci_status": "passed",
                    "head_sha": "abc123",
                },
                sova_verdict={"has_sova_review": True, "verdict": "approve", "review_head_sha": None},
            )
            == WorkItemState.PR_READY_TO_MERGE
        )

    def test_pr_ci_running(self) -> None:
        assert (
            _state(
                pr_data={"computed_state": "ci_running", "state": "OPEN", "ci_status": "pending"},
            )
            == WorkItemState.PR_CI_RUNNING
        )

    def test_pr_ci_failed(self) -> None:
        assert (
            _state(
                pr_data={"computed_state": "ci_failed", "state": "OPEN", "ci_status": "failed"},
            )
            == WorkItemState.PR_CI_FAILED
        )

    def test_pr_conflicted(self) -> None:
        """mergeable == CONFLICTING routes to PR_CONFLICTED regardless of computed_state (rule 3).

        build_pr_facts() reads mergeable directly and ignores computed_state="conflicted"
        for this purpose (see TestResolveNextAction for the full golden table); real PR
        data always sets both consistently since compute_pr_state() derives computed_state
        from mergeable in the first place (sova/work/pr_state.py).
        """
        assert (
            _state(
                pr_data={"computed_state": "conflicted", "state": "OPEN", "mergeable": "CONFLICTING"},
            )
            == WorkItemState.PR_CONFLICTED
        )

    def test_pr_conflicted_survives_sova_approved_verdict(self) -> None:
        """Conflicted PRs must not be promoted to approved states even with a clean SOVA verdict."""
        verdict = {"has_sova_review": True, "verdict": "approve", "finding_count": 0, "reviewed_at": None}
        assert (
            _state(
                pr_data={
                    "computed_state": "conflicted",
                    "state": "OPEN",
                    "mergeable": "CONFLICTING",
                    "thread_total": 2,
                    "thread_resolved": 2,
                },
                sova_verdict=verdict,
            )
            == WorkItemState.PR_CONFLICTED
        )

    def test_pr_conflicting_never_integrates(self) -> None:
        """mergeable == CONFLICTING routes to PR_CONFLICTED regardless of verdict/CI (rule 3)."""
        assert (
            _state(
                pr_data={
                    "computed_state": "approved_ci_green",
                    "state": "OPEN",
                    "mergeable": "CONFLICTING",
                    "ci_status": "passed",
                },
                sova_verdict={"has_sova_review": True, "verdict": "approve", "review_head_sha": None},
            )
            == WorkItemState.PR_CONFLICTED
        )

    def test_pr_changes_requested(self) -> None:
        """Standing external CHANGES_REQUESTED (with a SOVA approval already on record)
        maps to PR_EXTERNAL_CHANGES (rule 11); without any SOVA verdict, rule 10 fires first."""
        assert (
            _state(
                pr_data={"computed_state": "changes_requested", "state": "OPEN"},
                sova_verdict={"has_sova_review": True, "verdict": "approve", "review_head_sha": None},
            )
            == WorkItemState.PR_EXTERNAL_CHANGES
        )

    def test_pr_sova_changes_from_revise_verdict(self) -> None:
        """SOVA revise verdict on an approved PR → PR_SOVA_CHANGES (agent path)."""
        verdict = {"has_sova_review": True, "verdict": "revise", "finding_count": 2, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "approved", "state": "OPEN"},
                sova_verdict=verdict,
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    def test_pr_sova_changes_overrides_external_changes(self) -> None:
        """SOVA revise verdict wins over a standing external changes_requested (rule 7 precedes rule 11)."""
        verdict = {"has_sova_review": True, "verdict": "revise", "finding_count": 1, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "changes_requested", "state": "OPEN"},
                sova_verdict=verdict,
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    def test_external_reviews_disabled_no_sova_pending(self) -> None:
        """With external_reviews_enabled=False, no SOVA review → PR_AWAITING_REVIEW, not PR_SOVA_PENDING."""
        verdict = {"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                sova_verdict=verdict,
                external_reviews_enabled=False,
            )
            == WorkItemState.PR_AWAITING_REVIEW
        )

    def test_external_reviews_enabled_yields_sova_pending(self) -> None:
        """With external_reviews_enabled=True (default), no SOVA review → PR_SOVA_PENDING."""
        verdict = {"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                sova_verdict=verdict,
                external_reviews_enabled=True,
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_pr_awaiting_review_without_verdict_yields_sova_pending(self) -> None:
        """No SOVA verdict supplied at all defaults to PR_SOVA_PENDING (rule 10)."""
        assert (
            _state(
                pr_data={"computed_state": "awaiting_review", "state": "OPEN"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_pr_review_addressed_needs_completed_address_cycle(self) -> None:
        """PR_REVIEW_ADDRESSED is now driven solely by sova_verdict_addressed (#988, rule 9), not
        GitHub's computed_state: a plain 'review_addressed' with no SOVA verdict at all falls to
        PR_SOVA_PENDING like any other unreviewed PR."""
        assert (
            _state(
                pr_data={"computed_state": "review_addressed", "state": "OPEN"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_pr_review_addressed_from_completed_address_cycle(self) -> None:
        """A completed address cycle (verdict == "addressed") routes to PR_REVIEW_ADDRESSED
        regardless of the superseded prior verdict (rule 9)."""
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
                sova_verdict={"has_sova_review": True, "verdict": "addressed", "review_head_sha": None},
            )
            == WorkItemState.PR_REVIEW_ADDRESSED
        )

    def test_pr_approved_without_ci_confirmation_yields_sova_pending(self) -> None:
        """PR_APPROVED is superseded by PR_READY_TO_MERGE as the sole integrate-bound state
        (rule 12): a PR with no verdict data falls to PR_SOVA_PENDING."""
        assert (
            _state(
                pr_data={"computed_state": "approved", "state": "OPEN"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_pr_draft(self) -> None:
        assert (
            _state(
                pr_data={"computed_state": "draft", "state": "OPEN", "is_draft": True},
            )
            == WorkItemState.PR_DRAFT
        )

    def test_pr_merged(self) -> None:
        assert (
            _state(
                pr_data={"computed_state": "approved_ci_green", "state": "MERGED"},
            )
            == WorkItemState.MERGED
        )

    def test_pr_overrides_label(self) -> None:
        assert (
            _state(
                task_state="in_review",
                pr_data={"computed_state": "approved_ci_green", "state": "OPEN"},
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    # Priority 4: GitHub label state

    def test_label_backlog(self) -> None:
        assert _state(task_state="backlog") == WorkItemState.BACKLOG

    def test_label_triaged(self) -> None:
        assert _state(task_state="triaged") == WorkItemState.TRIAGED

    def test_label_researched(self) -> None:
        assert _state(task_state="researched") == WorkItemState.RESEARCHED

    def test_label_in_progress(self) -> None:
        assert _state(task_state="in_progress") == WorkItemState.IN_PROGRESS

    def test_label_in_review_no_pr(self) -> None:
        assert _state(task_state="in_review") == WorkItemState.PR_AWAITING_REVIEW

    def test_on_qa_is_done_not_backlog(self) -> None:
        assert _state(task_state="on_qa") == WorkItemState.DONE

    @pytest.mark.parametrize(
        ("task_state", "expected"),
        [
            ("in_review", WorkItemState.PR_MERGED_ISSUE_OPEN),
            ("in_progress", WorkItemState.IN_PROGRESS),
            ("triaged", WorkItemState.TRIAGED),
        ],
    )
    def test_label_with_known_closed_pr(self, task_state: str, expected: WorkItemState) -> None:
        assert _state(task_state=task_state, closed_pr_number=100) == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, WorkItemState.IN_REVIEW_NO_PR),
            ({"closed_pr_number": 100}, WorkItemState.PR_MERGED_ISSUE_OPEN),
        ],
        ids=["no-pr", "closed-pr-wins"],
    )
    def test_label_in_review_without_a_run(self, kwargs: dict, expected: WorkItemState) -> None:
        assert _state(task_state="in_review", label_unbacked=True, **kwargs) == expected

    def test_open_pr_ignores_label_unbacked(self) -> None:
        pr_data = {"number": 5, "state": "OPEN"}
        assert _state(task_state="in_review", pr_data=pr_data, label_unbacked=True) == _state(
            task_state="in_review", pr_data=pr_data
        )

    def test_label_in_review_with_closed_pr_zero_is_still_closed(self) -> None:
        assert _state(task_state="in_review", closed_pr_number=0) == WorkItemState.PR_MERGED_ISSUE_OPEN

    def test_open_pr_ignores_closed_pr_number(self) -> None:
        pr_data = {"number": 5, "state": "OPEN"}
        assert _state(task_state="in_review", pr_data=pr_data, closed_pr_number=4) == _state(
            task_state="in_review", pr_data=pr_data
        )

    def test_label_needs_spec(self) -> None:
        assert _state(task_state="needs_spec") == WorkItemState.NEEDS_SPEC

    def test_label_human_only(self) -> None:
        assert _state(task_state="human_only") == WorkItemState.HUMAN_ONLY

    def test_label_done(self) -> None:
        assert _state(task_state="done") == WorkItemState.DONE

    def test_unknown_label_defaults_backlog(self) -> None:
        assert _state(task_state="unknown_state") == WorkItemState.BACKLOG

    # SOVA verdict integration

    def test_pr_approved_no_sova_review_yields_sova_pending(self) -> None:
        verdict = {"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "approved", "state": "OPEN"},
                sova_verdict=verdict,
            )
            == WorkItemState.PR_SOVA_PENDING
        )

    def test_pr_approved_with_sova_approve_reaches_ready_to_merge(self) -> None:
        """A SOVA approve verdict plus green CI and mergeable state reaches PR_READY_TO_MERGE
        (rule 12); PR_APPROVED is superseded as the integrate-bound state (#991)."""
        verdict = {"has_sova_review": True, "verdict": "approve", "finding_count": 0, "reviewed_at": None}
        assert (
            _state(
                pr_data={
                    "computed_state": "approved",
                    "state": "OPEN",
                    "ci_status": "passed",
                    "mergeable": "MERGEABLE",
                },
                sova_verdict=verdict,
            )
            == WorkItemState.PR_READY_TO_MERGE
        )

    def test_pr_approved_with_sova_revise_yields_sova_changes(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "revise", "finding_count": 2, "reviewed_at": None}
        assert (
            _state(
                pr_data={"computed_state": "approved", "state": "OPEN"},
                sova_verdict=verdict,
            )
            == WorkItemState.PR_SOVA_CHANGES
        )

    # Edge cases

    def test_no_inputs_defaults_backlog(self) -> None:
        assert _state() == WorkItemState.BACKLOG


class TestGetActions:
    def test_backlog_has_triage(self) -> None:
        primary, _ = get_actions(WorkItemState.BACKLOG, issue_number="42", pr_number=None)
        assert primary is not None
        assert primary["id"] == "triage"
        assert primary["handler"] == "start_agent"

    def test_researched_has_develop(self) -> None:
        primary, _ = get_actions(WorkItemState.RESEARCHED, issue_number="42", pr_number=None)
        assert primary["id"] == "develop"

    def test_pr_ready_to_merge_with_issue_has_integrate(self) -> None:
        primary, secondary = get_actions(WorkItemState.PR_READY_TO_MERGE, issue_number="42", pr_number=123)
        assert primary["id"] == "integrate"
        assert primary["handler_args"]["command"] == "integrate-pr"
        assert len(secondary) == 2
        assert secondary[0]["id"] == "review_pr"
        assert secondary[1]["id"] == "address_pr"

    def test_pr_ready_to_merge_standalone_has_integrate(self) -> None:
        primary, secondary = get_actions(WorkItemState.PR_READY_TO_MERGE, issue_number=None, pr_number=123)
        assert primary["id"] == "integrate"
        assert primary["handler_args"]["command"] == "integrate-pr"
        assert primary["handler_args"]["pr"] == 123
        assert len(secondary) == 2
        assert secondary[0]["id"] == "review_pr"
        assert secondary[1]["id"] == "address_pr"

    def test_pr_ci_running_has_review(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_CI_RUNNING, issue_number=None, pr_number=99)
        assert primary["id"] == "review_pr"
        assert primary["style"] == "neutral"

    def test_pr_draft_has_review(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_DRAFT, issue_number=None, pr_number=99)
        assert primary["id"] == "review_pr"

    def test_pr_conflicted_has_rebase_primary_no_integrate(self) -> None:
        primary, secondary = get_actions(WorkItemState.PR_CONFLICTED, issue_number="42", pr_number=123)
        assert primary is not None
        assert primary["id"] == "rebase"
        assert primary["handler"] == "trigger_rebase"
        secondary_ids = [a["id"] for a in secondary]
        assert "review_pr" in secondary_ids
        assert "address_pr" in secondary_ids
        all_ids = ([primary["id"]] if primary else []) + secondary_ids
        assert "integrate" not in all_ids
        assert all(a["handler_args"].get("command") != "integrate-pr" for a in secondary)

    def test_pr_conflicted_without_issue_has_no_primary(self) -> None:
        """attempt_auto_rebase() resolves via issue number; no issue means no rebase action."""
        primary, _ = get_actions(WorkItemState.PR_CONFLICTED, issue_number=None, pr_number=99)
        assert primary is None

    def test_pr_awaiting_review_has_review(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_AWAITING_REVIEW, issue_number="42", pr_number=123)
        assert primary["id"] == "review_pr"

    def test_pr_sova_pending_has_review_pr_command(self) -> None:
        """PR_SOVA_PENDING primary is review-pr (prompt user to trigger SOVA review)."""
        primary, secondary = get_actions(WorkItemState.PR_SOVA_PENDING, issue_number="42", pr_number=123)
        assert primary is not None
        assert primary["id"] == "review_pr"
        assert primary["handler"] == "run_command"
        assert primary["handler_args"]["command"] == "review-pr"
        assert primary["style"] == "warning"
        secondary_ids = [a["id"] for a in secondary]
        assert "address_pr" in secondary_ids
        assert "integrate" in secondary_ids

    def test_sova_changes_has_integrate_in_secondary(self) -> None:
        """PR_SOVA_CHANGES should always expose integrate-pr in the secondary menu
        so users can manually override SOVA verdict when the PR is actually ready."""
        _, secondary = get_actions(WorkItemState.PR_SOVA_CHANGES, issue_number="42", pr_number=123)
        secondary_ids = [a["id"] for a in secondary]
        assert "integrate" in secondary_ids, f"integrate missing from secondary actions: {secondary_ids}"
        assert "review_pr" in secondary_ids

    def test_agent_running_has_no_action(self) -> None:
        primary, secondary = get_actions(WorkItemState.AGENT_RUNNING, issue_number="42", pr_number=None)
        assert primary is None
        assert secondary == []

    def test_needs_spec_offers_no_researcher_action(self) -> None:
        """NEEDS_SPEC is parked: the researcher only accepts TRIAGED, so a Research button would always fail."""
        primary, secondary = get_actions(WorkItemState.NEEDS_SPEC, issue_number="42", pr_number=None)
        assert primary is None
        assert not any(a["handler_args"].get("role") == "researcher" for a in secondary)

    def test_done_has_no_action(self) -> None:
        primary, _ = get_actions(WorkItemState.DONE, issue_number="42", pr_number=None)
        assert primary is None

    def test_standalone_pr_actions(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_CI_FAILED, issue_number=None, pr_number=99)
        assert primary["id"] == "address_pr"
        assert primary["handler_args"]["pr"] == 99

    def test_standalone_pr_omits_empty_issue(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_CI_FAILED, issue_number=None, pr_number=99)
        assert "issue" not in primary["handler_args"]

    def test_standalone_agent_omits_empty_issue(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_SOVA_CHANGES, issue_number=None, pr_number=99)
        assert "issue" not in primary["handler_args"]
        assert primary["handler_args"]["pr"] == 99

    def test_pr_sova_changes_has_address_agent(self) -> None:
        """PR_SOVA_CHANGES primary is the developer agent (address_review pipeline)."""
        primary, secondary = get_actions(WorkItemState.PR_SOVA_CHANGES, issue_number="42", pr_number=123)
        assert primary is not None
        assert primary["id"] == "address_review"
        assert primary["handler"] == "start_agent"
        assert primary["handler_args"]["role"] == "developer"
        secondary_ids = [a["id"] for a in secondary]
        assert "integrate" in secondary_ids
        assert "review_pr" in secondary_ids

    def test_pr_external_changes_has_address_pr_command(self) -> None:
        """PR_EXTERNAL_CHANGES primary is the /address-pr command (not developer agent)."""
        primary, secondary = get_actions(WorkItemState.PR_EXTERNAL_CHANGES, issue_number="42", pr_number=123)
        assert primary is not None
        assert primary["id"] == "address_pr"
        assert primary["handler"] == "run_command"
        assert primary["handler_args"]["command"] == "address-pr"
        secondary_ids = [a["id"] for a in secondary]
        assert "integrate" in secondary_ids
        assert "review_pr" in secondary_ids

    def test_issue_linked_cmd_includes_issue(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_CI_FAILED, issue_number="42", pr_number=99)
        assert primary["handler_args"]["issue"] == "42"
        assert primary["handler_args"]["pr"] == 99


class TestIndexHelpers:
    def test_index_running_agents(self) -> None:
        data = {
            "agents": [
                {"issue": "42", "run_id": 1, "role": "developer"},
                {"issue": "99", "run_id": 2, "role": "reviewer"},
                {"issue": "", "run_id": 3, "role": "triage"},
            ]
        }
        idx = _index_running_agents(data)
        assert "42" in idx
        assert "99" in idx
        assert "" not in idx

    def test_index_running_agents_pr_fallback(self) -> None:
        """Agents with pr_number but no issue are indexed under pr:<number>."""
        data = {"agents": [{"issue": "", "pr_number": 55, "run_id": 4, "role": "developer"}]}
        idx = _index_running_agents(data)
        assert "pr:55" in idx
        assert idx["pr:55"]["run_id"] == 4

    def test_index_running_agents_non_numeric_issue_uses_pr_key(self) -> None:
        """Non-numeric issue (command name fallback) should index under pr:<number>."""
        data = {"agents": [{"issue": "address-pr", "pr_number": 243, "run_id": 5, "role": "command:address-pr"}]}
        idx = _index_running_agents(data)
        assert "address-pr" not in idx
        assert "pr:243" in idx
        assert idx["pr:243"]["run_id"] == 5

    def test_index_running_agents_numeric_issue_with_pr(self) -> None:
        """Numeric issue with pr_number should index under both keys."""
        data = {"agents": [{"issue": "198", "pr_number": 248, "run_id": 6, "role": "command:address-pr"}]}
        idx = _index_running_agents(data)
        assert "198" in idx
        assert "pr:248" in idx

    def test_index_handoffs_filters_completed(self) -> None:
        handoffs = [
            {"issue": "42", "status": "awaiting_action", "next_actions": []},
            {"issue": "99", "status": "completed", "next_actions": []},
        ]
        idx = _index_handoffs(handoffs)
        assert "42" in idx
        assert "99" not in idx

    def test_index_handoffs_pr_key_for_standalone(self) -> None:
        handoffs = [
            {"issue": "", "pr_number": 200, "status": "awaiting_action", "next_actions": []},
        ]
        idx = _index_handoffs(handoffs)
        assert "pr:200" in idx
        assert idx["pr:200"]["pr_number"] == 200

    def test_index_handoffs_non_numeric_issue_uses_pr_key(self) -> None:
        """Non-numeric issue (command name fallback) should index under pr:<number>."""
        handoffs = [
            {"issue": "address-pr", "pr_number": 243, "status": "awaiting_action", "next_actions": []},
        ]
        idx = _index_handoffs(handoffs)
        assert "address-pr" not in idx
        assert "pr:243" in idx

    def test_issues_linked_by_prs_covers_every_linked_issue_and_the_primary_key(self) -> None:
        prs = [
            {"number": 100, "linked_issue": 42, "linked_issues": [42, 43]},
            {"number": 101, "linked_issue": 7},  # no linked_issues list: its primary issue still counts
            {"number": 102, "linked_issue": None, "linked_issues": []},
        ]
        assert _issues_linked_by_prs(prs) == {"42", "43", "7"}

    def test_index_prs_by_issue(self) -> None:
        prs = [
            {"number": 100, "linked_issue": 42},
            {"number": 101, "linked_issue": None},
        ]
        idx = _index_prs_by_issue(prs)
        assert "42" in idx
        assert idx["42"]["number"] == 100
        assert len(idx) == 1


class TestSortItems:
    def test_running_first(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "agent_running", "priority": 99},
        ]
        sort_items(items)
        assert items[0]["state"] == "agent_running"

    def test_spec_review_before_normal(self) -> None:
        items = [
            {"state": "researched", "priority": 0},
            {"state": "spec_review", "priority": 99},
        ]
        sort_items(items)
        assert items[0]["state"] == "spec_review"

    def test_ready_to_merge_before_triaged(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "pr_ready_to_merge", "priority": -1},
        ]
        sort_items(items)
        assert items[0]["state"] == "pr_ready_to_merge"

    def test_sova_pending_sorts_before_normal(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "pr_sova_pending", "priority": 99},
        ]
        sort_items(items)
        assert items[0]["state"] == "pr_sova_pending"

    def test_sova_changes_sorts_before_normal(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "pr_sova_changes", "priority": 99},
        ]
        sort_items(items)
        assert items[0]["state"] == "pr_sova_changes"

    def test_external_changes_sorts_before_normal(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "pr_external_changes", "priority": 99},
        ]
        sort_items(items)
        assert items[0]["state"] == "pr_external_changes"


def _facts(**overrides: object) -> PRFacts:
    """A fully mergeable, green, approved, thread-clear PRFacts snapshot (rule 13 default).

    Each golden-table row overrides only the fields relevant to the rule it exercises,
    isolating that rule from every other one.
    """
    defaults: dict = {
        "running_agent": False,
        "pr_state": "OPEN",
        "is_draft": False,
        "mergeable": "MERGEABLE",
        "merge_state": "CLEAN",
        "ci_status": "passed",
        "head_sha": "sha-head",
        "sova_verdict": "approve",
        "sova_verdict_sha": "sha-head",
        "sova_verdict_addressed": False,
        "external_changes_requested": False,
        "thread_signal": "clear",
        "external_reviews_enabled": True,
        "address_cycles": 0,
        "max_address_cycles": 0,
        "review_history_unresolved": False,
        "review_history_truncated": False,
    }
    defaults.update(overrides)
    return PRFacts(**defaults)


class TestResolveNextAction:
    """Golden table for resolve_next_action()'s 15-rule, first-match-wins ladder (#991, #1109, #1110)."""

    @pytest.mark.parametrize(
        ("scenario", "facts", "expected_state", "expected_action_id"),
        [
            ("agent_running", _facts(running_agent=True), WorkItemState.AGENT_RUNNING, None),
            ("merged", _facts(pr_state="MERGED"), WorkItemState.MERGED, None),
            ("conflicting", _facts(mergeable="CONFLICTING"), WorkItemState.PR_CONFLICTED, "rebase"),
            (
                "conflicting_beats_approve_verdict",
                _facts(mergeable="CONFLICTING", sova_verdict="approve", thread_signal="clear", ci_status="passed"),
                WorkItemState.PR_CONFLICTED,
                "rebase",
            ),
            ("draft", _facts(is_draft=True), WorkItemState.PR_DRAFT, None),
            ("ci_failed", _facts(ci_status="failed"), WorkItemState.PR_CI_FAILED, "address_pr"),
            ("ci_pending", _facts(ci_status="pending"), WorkItemState.PR_CI_RUNNING, None),
            ("ci_running", _facts(ci_status="running"), WorkItemState.PR_CI_RUNNING, None),
            (
                "review_budget_exhausted_with_standing_revise",
                _facts(sova_verdict="revise", address_cycles=3, max_address_cycles=3),
                WorkItemState.PR_REVIEW_EXHAUSTED,
                "integrate",
            ),
            (
                "review_budget_exhausted_beats_external_changes",
                _facts(external_changes_requested=True, address_cycles=3, max_address_cycles=3),
                WorkItemState.PR_REVIEW_EXHAUSTED,
                "integrate",
            ),
            (
                "review_budget_exhausted_beats_unresolved_threads",
                _facts(thread_signal="pending", address_cycles=5, max_address_cycles=3),
                WorkItemState.PR_REVIEW_EXHAUSTED,
                "integrate",
            ),
            (
                "review_budget_not_yet_exhausted_stays_on_standing_revise",
                _facts(sova_verdict="revise", address_cycles=2, max_address_cycles=3),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "review_budget_unlimited_never_exhausts",
                _facts(sova_verdict="revise", address_cycles=1000, max_address_cycles=0),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "review_history_unresolved_holds_for_user_not_integrate",
                _facts(
                    sova_verdict="revise",
                    address_cycles=0,
                    max_address_cycles=3,
                    review_history_unresolved=True,
                ),
                WorkItemState.PR_AWAITING_REVIEW,
                None,
            ),
            (
                "review_history_truncated_is_exhausted_not_held",
                _facts(
                    sova_verdict="revise",
                    address_cycles=0,
                    max_address_cycles=3,
                    review_history_unresolved=True,
                    review_history_truncated=True,
                ),
                WorkItemState.PR_REVIEW_EXHAUSTED,
                "integrate",
            ),
            (
                "review_history_unresolved_ignored_when_budget_unlimited",
                _facts(
                    sova_verdict="revise",
                    address_cycles=0,
                    max_address_cycles=0,
                    review_history_unresolved=True,
                ),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "review_budget_exhausted_does_not_beat_conflicting",
                _facts(mergeable="CONFLICTING", address_cycles=3, max_address_cycles=3),
                WorkItemState.PR_CONFLICTED,
                "rebase",
            ),
            (
                "review_budget_exhausted_does_not_beat_ci_failed",
                _facts(ci_status="failed", address_cycles=3, max_address_cycles=3),
                WorkItemState.PR_CI_FAILED,
                "address_pr",
            ),
            (
                "review_budget_exhausted_does_not_beat_merged",
                _facts(pr_state="MERGED", address_cycles=3, max_address_cycles=3),
                WorkItemState.MERGED,
                None,
            ),
            (
                "standing_revise_on_current_head",
                _facts(sova_verdict="revise", sova_verdict_sha="sha-head"),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "standing_block_on_current_head",
                _facts(sova_verdict="block", sova_verdict_sha="sha-head"),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "verdict_anchored_to_stale_sha",
                _facts(sova_verdict="revise", sova_verdict_sha="old-sha", head_sha="sha-head"),
                WorkItemState.PR_SOVA_PENDING,
                "review_pr",
            ),
            (
                "address_cycle_completed_after_review",
                _facts(sova_verdict="revise", sova_verdict_addressed=True),
                WorkItemState.PR_REVIEW_ADDRESSED,
                "review_pr",
            ),
            (
                "addressed_but_external_changes_requested_routes_to_address_pr",
                _facts(sova_verdict="revise", sova_verdict_addressed=True, external_changes_requested=True),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "addressed_but_unresolved_threads_routes_to_address_pr",
                _facts(sova_verdict="revise", sova_verdict_addressed=True, thread_signal="pending"),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "no_sova_review_but_external_changes_requested_routes_to_address_pr",
                _facts(sova_verdict=None, sova_verdict_sha=None, external_changes_requested=True),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "stale_verdict_with_unresolved_threads_routes_to_address_pr",
                _facts(sova_verdict="revise", sova_verdict_sha="old-sha", head_sha="sha-head", thread_signal="pending"),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "standing_revise_on_current_head_still_beats_external_changes",
                _facts(sova_verdict="revise", sova_verdict_sha="sha-head", external_changes_requested=True),
                WorkItemState.PR_SOVA_CHANGES,
                "address_review",
            ),
            (
                "no_sova_review_at_all",
                _facts(sova_verdict=None, sova_verdict_sha=None),
                WorkItemState.PR_SOVA_PENDING,
                "review_pr",
            ),
            (
                "no_sova_review_external_reviews_disabled",
                _facts(sova_verdict=None, sova_verdict_sha=None, external_reviews_enabled=False),
                WorkItemState.PR_AWAITING_REVIEW,
                "review_pr",
            ),
            (
                "standing_external_changes_requested",
                _facts(external_changes_requested=True),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "unresolved_threads_pending",
                _facts(thread_signal="pending"),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "unresolved_threads_unknown",
                _facts(thread_signal="unknown"),
                WorkItemState.PR_EXTERNAL_CHANGES,
                "address_pr",
            ),
            (
                "approve_clear_green_mergeable_is_the_only_integrate_path",
                _facts(),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "approve_but_mergeability_not_yet_computed_is_not_integrate",
                _facts(mergeable="UNKNOWN", merge_state="UNKNOWN"),
                WorkItemState.PR_AWAITING_REVIEW,
                "review_pr",
            ),
            (
                "approve_with_no_ci_checks_configured_reaches_ready_to_merge",
                _facts(ci_status="none"),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "approve_with_no_ci_and_behind_base_reaches_ready_to_merge",
                _facts(ci_status="none", merge_state="BEHIND"),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "merge_state_unknown_falls_back_to_mergeable_mergeable",
                _facts(merge_state="UNKNOWN"),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "merge_state_unknown_falls_back_to_mergeable_conflicting",
                _facts(merge_state="UNKNOWN", mergeable="CONFLICTING"),
                WorkItemState.PR_CONFLICTED,
                "rebase",
            ),
            (
                "merge_state_dirty_is_conflicted",
                _facts(merge_state="DIRTY"),
                WorkItemState.PR_CONFLICTED,
                "rebase",
            ),
            (
                "stale_bot_changes_request_awaits_bot_rereview_not_integrate",
                _facts(bot_rereview_pending=True),
                WorkItemState.PR_AWAITING_BOT_REREVIEW,
                None,
            ),
            (
                "stale_bot_changes_request_beats_merge_blocked_by_github",
                _facts(bot_rereview_pending=True, merge_state="BLOCKED"),
                WorkItemState.PR_AWAITING_BOT_REREVIEW,
                None,
            ),
            (
                "stale_bot_changes_request_beats_review_budget_exhausted",
                _facts(bot_rereview_pending=True, address_cycles=3, max_address_cycles=3),
                WorkItemState.PR_AWAITING_BOT_REREVIEW,
                None,
            ),
            (
                "stale_bot_changes_request_beats_truncated_review_history",
                _facts(bot_rereview_pending=True, review_history_truncated=True, max_address_cycles=3),
                WorkItemState.PR_AWAITING_BOT_REREVIEW,
                None,
            ),
            (
                "merge_state_blocked_routes_to_awaiting_review_with_no_action",
                _facts(merge_state="BLOCKED"),
                WorkItemState.PR_AWAITING_REVIEW,
                None,
            ),
            (
                "merge_state_unstable_with_all_else_green_still_reaches_ready_to_merge",
                _facts(merge_state="UNSTABLE"),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "merge_state_unfetched_falls_back_to_mergeable_mergeable",
                _facts(merge_state=""),
                WorkItemState.PR_READY_TO_MERGE,
                "integrate",
            ),
            (
                "merge_state_unfetched_falls_back_to_mergeable_conflicting",
                _facts(merge_state="", mergeable="CONFLICTING"),
                WorkItemState.PR_CONFLICTED,
                "rebase",
            ),
            (
                "post_failed_verdict_falls_to_awaiting_review",
                _facts(sova_verdict="post_failed", sova_verdict_sha=None),
                WorkItemState.PR_AWAITING_REVIEW,
                "review_pr",
            ),
        ],
    )
    def test_golden_table(
        self,
        scenario: str,
        facts: PRFacts,
        expected_state: WorkItemState,
        expected_action_id: str | None,
    ) -> None:
        resolution = resolve_next_action(facts)
        assert resolution.state == expected_state, scenario
        assert resolution.action_id == expected_action_id, scenario

    def test_unknown_thread_signal_never_resolves_like_clear(self) -> None:
        """thread_signal == 'unknown' must never resolve the same way as 'clear' (fail closed)."""
        clear = resolve_next_action(_facts(thread_signal="clear"))
        unknown = resolve_next_action(_facts(thread_signal="unknown"))
        assert clear.state == WorkItemState.PR_READY_TO_MERGE
        assert unknown.state == WorkItemState.PR_EXTERNAL_CHANGES
        assert clear.state != unknown.state

    def test_reason_chain_truncates_at_match(self) -> None:
        """reason_chain lists every rule evaluated up to and including the match, no further."""
        resolution = resolve_next_action(_facts(mergeable="CONFLICTING"))
        assert resolution.reason_chain == ("agent_running", "merged", "owned_by_other", "conflicting")
        assert resolution.reason_chain[-1] == "conflicting"

    def test_reason_chain_covers_full_ladder_on_default_match(self) -> None:
        """The all-green default only matches the final rule, so every earlier rule is listed."""
        resolution = resolve_next_action(_facts())
        assert resolution.state == WorkItemState.PR_READY_TO_MERGE
        assert resolution.reason_chain == (
            "agent_running",
            "merged",
            "owned_by_other",
            "conflicting",
            "draft",
            "ci_failed",
            "ci_running",
            "review_history_unresolved",
            "operator_decision_pending",
            "review_budget_exhausted",
            "sova_standing_changes",
            "sova_verdict_stale",
            "external_changes_or_unresolved_threads",
            "sova_verdict_addressed",
            "no_sova_review",
            "bot_rereview_pending",
            "final_fix_pass",
            "merge_blocked_by_github",
            "ready_to_merge",
        )

    def test_resolution_is_frozen(self) -> None:
        resolution = resolve_next_action(_facts())
        with pytest.raises(AttributeError):
            resolution.state = WorkItemState.MERGED  # type: ignore[misc]

    def test_merge_blockers_populated_on_a_non_ready_resolution(self) -> None:
        """merge_blockers must carry the unmet conditions even when the ladder matched an
        earlier rule, since that is exactly when the secondary Integrate needs to confirm.
        Without this the dashboard's confirm dialog would silently never open (#1111)."""
        resolution = resolve_next_action(_facts(sova_verdict="revise", thread_signal="pending"))
        assert resolution.state == WorkItemState.PR_SOVA_CHANGES
        assert resolution.merge_blockers == (
            "SOVA's review asked for changes.",
            "Some review threads are still unresolved.",
        )

    @pytest.mark.parametrize(
        "overrides",
        [{"sova_verdict": verdict} for verdict in (None, "revise", "block", "post_failed", "something_new")]
        + [{"thread_signal": signal} for signal in ("pending", "unknown", "something_new")]
        + [{"ci_status": status} for status in ("", "pending", "running", "failed", "something_new")]
        + [{"merge_state": state} for state in ("BLOCKED", "DIRTY", "DRAFT")]
        + [{"merge_state": "UNKNOWN", "mergeable": m} for m in ("CONFLICTING", "UNKNOWN", "", "something_new")]
        + [{"external_changes_requested": True}],
    )
    def test_every_merge_blocker_is_a_standalone_sentence(self, overrides: dict) -> None:
        """The dashboard lists these verbatim in the Integrate confirm (#1224), so each one,
        including the fallback for a value no table knows, is a capitalized sentence."""
        blockers = resolve_next_action(_facts(**overrides)).merge_blockers
        assert len(blockers) == 1, blockers
        sentence = blockers[0]
        assert sentence[0].isupper(), sentence
        assert sentence.endswith("."), sentence
        if "something_new" in overrides.values():
            assert "something_new" in sentence, "a value no table knows must still be named"

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"sova_verdict": None}, "SOVA has not reviewed this PR yet."),
            ({"sova_verdict": ""}, "SOVA has not reviewed this PR yet."),
            ({"thread_signal": None}, "The review threads could not be checked."),
            ({"thread_signal": ""}, "The review threads could not be checked."),
            ({"ci_status": None}, "The CI status could not be checked."),
            ({"ci_status": ""}, "The CI status could not be checked."),
            ({"merge_state": "UNKNOWN", "mergeable": None}, "GitHub has not reported whether this PR can be merged."),
            ({"merge_state": "UNKNOWN", "mergeable": ""}, "GitHub has not reported whether this PR can be merged."),
        ],
    )
    def test_missing_fact_reads_the_same_whether_none_or_empty(self, overrides: dict, expected: str) -> None:
        """A missing fact can arrive as None or as "": both must hit the table's sentence, never
        the fallback, which would print an empty slot or the word None in the Integrate dialog."""
        blockers = resolve_next_action(_facts(**overrides)).merge_blockers
        assert blockers == (expected,)

    def test_merge_blockers_empty_on_ready_to_merge(self) -> None:
        resolution = resolve_next_action(_facts())
        assert resolution.state == WorkItemState.PR_READY_TO_MERGE
        assert resolution.merge_blockers == ()

    def test_merge_blockers_reports_standing_external_changes_request(self) -> None:
        """A standing external CHANGES_REQUESTED reached via the
        external_changes_or_unresolved_threads rule (threads otherwise clear, SOVA
        approved, CI green, GitHub reports CLEAN) must not yield empty merge_blockers:
        PR_EXTERNAL_CHANGES has "integrate" in its secondary actions, so an empty list
        here would let the dashboard's confirm dialog skip entirely on a PR an external
        reviewer explicitly asked to change (#1111)."""
        resolution = resolve_next_action(
            _facts(
                external_changes_requested=True,
                sova_verdict="approve",
                thread_signal="clear",
                ci_status="passed",
                merge_state="CLEAN",
            )
        )
        assert resolution.state == WorkItemState.PR_EXTERNAL_CHANGES
        assert resolution.merge_blockers != ()
        assert "An external reviewer has requested changes." in resolution.merge_blockers


class TestDescribeReasonChain:
    """Renders resolve_next_action()'s reason_chain identifiers to sentences (#992)."""

    def test_every_ladder_rule_has_a_renderer(self) -> None:
        """Every identifier resolve_next_action() can emit produces a non-identifier sentence."""
        all_rule_ids = (
            "agent_running",
            "merged",
            "conflicting",
            "draft",
            "ci_failed",
            "ci_running",
            "review_history_unresolved",
            "review_budget_exhausted",
            "sova_standing_changes",
            "sova_verdict_stale",
            "sova_verdict_addressed",
            "no_sova_review",
            "external_changes_or_unresolved_threads",
            "bot_rereview_pending",
            "merge_blocked_by_github",
            "ready_to_merge",
            "awaiting_review",
        )
        sentences = describe_reason_chain(all_rule_ids, _facts())
        assert len(sentences) == len(all_rule_ids)
        for rule_id, sentence in zip(all_rule_ids, sentences, strict=True):
            assert sentence != rule_id
            assert sentence

    def test_conflicting_renderer_prefers_dirty_over_unknown_mergeable(self) -> None:
        """DIRTY must be checked before UNKNOWN: a PR GitHub reports as DIRTY while
        `mergeable` hasn't been recomputed yet must still name DIRTY, not report
        the mergeable status as merely unknown (spec Edge Cases)."""
        sentence = describe_reason_chain(("conflicting",), _facts(merge_state="DIRTY", mergeable="UNKNOWN"))[0]
        assert "DIRTY" in sentence
        assert "mergeable status is unknown" not in sentence

    def test_merge_blocked_renderer_names_the_github_state(self) -> None:
        """The reason sentence must name the mergeStateStatus that blocked the merge."""
        sentence = describe_reason_chain(("merge_blocked_by_github",), _facts(merge_state="BLOCKED"))[0]
        assert "BLOCKED" in sentence
        clean = describe_reason_chain(("merge_blocked_by_github",), _facts(merge_state="CLEAN"))[0]
        assert "BLOCKED" not in clean

    @pytest.mark.parametrize(
        ("overrides", "state", "action"),
        [
            ({}, WorkItemState.PR_READY_TO_MERGE, "integrate"),
            ({"full_suite_owed": False}, WorkItemState.PR_AWAITING_REVIEW, None),
            ({"merge_state": "DIRTY"}, WorkItemState.PR_CONFLICTED, "rebase"),
            ({"mergeable": "UNKNOWN"}, WorkItemState.PR_AWAITING_REVIEW, "review_pr"),
        ],
        ids=["owes-only-the-full-suite", "label-on", "real-conflict", "mergeable-unknown"],
    )
    def test_a_pr_that_only_owes_its_full_suite_routes_to_integrate(self, overrides, state, action) -> None:
        """#1703: GitHub reports BLOCKED until /integrate-pr adds the label that starts the full run."""
        resolution = resolve_next_action(_facts(**{"merge_state": "BLOCKED", "full_suite_owed": True, **overrides}))
        assert (resolution.state, resolution.action_id) == (state, action)
        assert bool(resolution.merge_blockers) is (state is not WorkItemState.PR_READY_TO_MERGE)

    def test_the_owed_full_suite_is_named_in_the_reason_chain(self) -> None:
        facts = _facts(merge_state="BLOCKED", full_suite_owed=True)
        assert "full test suite" in describe_reason_chain(("merge_blocked_by_github",), facts)[0]

    @pytest.mark.parametrize(("pr_data", "owed"), [({"full_suite_owed": True}, True), ({}, False)])
    def test_build_pr_facts_reads_the_owed_full_suite(self, pr_data: dict, owed: bool) -> None:
        assert build_pr_facts(pr_data, None, external_reviews_enabled=False).full_suite_owed is owed

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ci_status": "failed"},
            {"external_changes_requested": True},
            {"thread_signal": "pending"},
            {"sova_verdict": "revise"},
        ],
        ids=["failed-ci", "changes-requested", "unresolved-threads", "sova-revise"],
    )
    def test_an_owed_full_suite_never_hides_a_second_blocker(self, overrides: dict) -> None:
        resolution = resolve_next_action(_facts(merge_state="BLOCKED", full_suite_owed=True, **overrides))
        assert resolution.action_id != "integrate"
        assert resolution.merge_blockers

    def test_merge_blocked_renderer_does_not_flag_unstable(self) -> None:
        """UNSTABLE means only non-required checks are failing: GitHub's merge
        button still works, so it must not be reported as blocking."""
        sentence = describe_reason_chain(("merge_blocked_by_github",), _facts(merge_state="UNSTABLE"))[0]
        assert "GitHub does not block merging" == sentence

    def test_blocked_by_github_emits_no_supervisor_action(self) -> None:
        """A SOVA review is COMMENT-only, so it can never clear a branch-protection
        block: the resolution must carry no action_id, or the supervisor would
        re-spawn a reviewer on every poll cycle for a PR no review can unblock."""
        resolution = resolve_next_action(_facts(merge_state="BLOCKED"))
        assert resolution.reason_chain[-1] == "merge_blocked_by_github"
        assert resolution.action_id is None

    def test_unrecognised_rule_id_renders_as_itself(self) -> None:
        """A future ladder rule with no renderer must not crash; it falls back to the identifier."""
        sentences = describe_reason_chain(("some_future_rule",), _facts())
        assert sentences == ["some_future_rule"]

    def test_external_changes_are_evaluated_before_addressed_and_no_review(self) -> None:
        """A bot CHANGES_REQUESTED posted after an address cycle must not hide behind
        PR_REVIEW_ADDRESSED: the external rule now precedes the addressed/no-review
        routes to review_pr, so the chain ends at the external rule and never
        records either of them."""
        resolution = resolve_next_action(
            _facts(sova_verdict="revise", sova_verdict_addressed=True, external_changes_requested=True)
        )
        assert resolution.reason_chain[-1] == "external_changes_or_unresolved_threads"
        assert "sova_verdict_addressed" not in resolution.reason_chain
        assert "no_sova_review" not in resolution.reason_chain
        # And the standing-changes rule still comes first: a live SOVA revise on the
        # current head wins over an external request, per the PR_SOVA_CHANGES split.
        standing = resolve_next_action(
            _facts(sova_verdict="revise", sova_verdict_sha="sha-head", external_changes_requested=True)
        )
        assert standing.reason_chain[-1] == "sova_standing_changes"

    def test_thread_signal_unknown_never_reads_like_clear(self) -> None:
        clear_sentence = describe_reason_chain(
            ("external_changes_or_unresolved_threads",), _facts(thread_signal="clear")
        )[0]
        unknown_sentence = describe_reason_chain(
            ("external_changes_or_unresolved_threads",), _facts(thread_signal="unknown")
        )[0]
        pending_sentence = describe_reason_chain(
            ("external_changes_or_unresolved_threads",), _facts(thread_signal="pending")
        )[0]
        assert clear_sentence != unknown_sentence
        assert clear_sentence != pending_sentence
        assert unknown_sentence != pending_sentence
        assert "unknown" in unknown_sentence

    def test_stale_comparison_with_missing_sha_reports_unknown_anchor(self) -> None:
        no_verdict_sha = describe_reason_chain(
            ("sova_verdict_stale",), _facts(sova_verdict="revise", sova_verdict_sha=None, head_sha="sha-head")
        )[0]
        no_head_sha = describe_reason_chain(
            ("sova_verdict_stale",), _facts(sova_verdict="revise", sova_verdict_sha="sha-x", head_sha="")
        )[0]
        assert "unknown" in no_verdict_sha
        assert "unknown" in no_head_sha

    def test_stale_comparison_reports_current_vs_stale(self) -> None:
        current = describe_reason_chain(
            ("sova_verdict_stale",), _facts(sova_verdict="revise", sova_verdict_sha="sha-head", head_sha="sha-head")
        )[0]
        stale = describe_reason_chain(
            ("sova_verdict_stale",),
            _facts(sova_verdict="revise", sova_verdict_sha="abc1234full", head_sha="def5678full"),
        )[0]
        no_review = describe_reason_chain(("sova_verdict_stale",), _facts(sova_verdict=None, sova_verdict_sha=None))[0]
        assert "stale" in stale
        assert "abc1234" in stale
        assert "def5678" in stale
        assert "stale" not in current
        assert no_review != current
        assert no_review != stale

    def test_mergeable_unknown_and_ci_status_empty_render_as_unknown(self) -> None:
        conflicting_sentence = describe_reason_chain(("conflicting",), _facts(mergeable="UNKNOWN"))[0]
        ci_failed_sentence = describe_reason_chain(("ci_failed",), _facts(ci_status=""))[0]
        ci_running_sentence = describe_reason_chain(("ci_running",), _facts(ci_status=""))[0]
        assert "unknown" in conflicting_sentence
        assert "unknown" in ci_failed_sentence
        assert "unknown" in ci_running_sentence

    def test_ready_to_merge_non_match_describes_unmet_conditions(self) -> None:
        sentence = describe_reason_chain(("ready_to_merge",), _facts(sova_verdict="revise", ci_status="failed"))[0]
        assert sentence == "not ready to merge: SOVA's review asked for changes; CI checks are failing"

    def test_ready_to_merge_match_describes_ready_state(self) -> None:
        sentence = describe_reason_chain(("ready_to_merge",), _facts())[0]
        assert "ready to merge" in sentence
        assert "not ready" not in sentence

    def test_review_history_unresolved_renderer_unlimited_budget(self) -> None:
        """With the budget disabled (0), the unresolved-history rule never fires, so it reads as unlimited."""
        sentence = describe_reason_chain(
            ("review_history_unresolved",), _facts(max_address_cycles=0, review_history_unresolved=True)
        )[0]
        assert sentence == "address-review budget is unlimited"

    def test_review_history_unresolved_renderer_holds_for_user(self) -> None:
        sentence = describe_reason_chain(
            ("review_history_unresolved",), _facts(max_address_cycles=3, review_history_unresolved=True)
        )[0]
        assert "unresolved" in sentence
        assert "holding for the user" in sentence

    def test_truncated_history_renderers_do_not_blame_github(self) -> None:
        facts = _facts(
            max_address_cycles=3, address_cycles=0, review_history_unresolved=True, review_history_truncated=True
        )
        unresolved = describe_reason_chain(("review_history_unresolved",), facts)[0]
        exhausted = describe_reason_chain(("review_budget_exhausted",), facts)[0]
        assert "unreachable" not in unresolved
        assert "100-review window" in unresolved
        assert "exhausted" in exhausted

    def test_review_history_unresolved_renderer_resolved_history(self) -> None:
        sentence = describe_reason_chain(
            ("review_history_unresolved",), _facts(max_address_cycles=3, review_history_unresolved=False)
        )[0]
        assert sentence == "address-review history is resolved"

    def test_review_budget_exhausted_renderer_no_longer_reports_unresolved_history(self) -> None:
        """Unresolved history moved to its own rule: the budget sentence only reports the cycle count."""
        sentence = describe_reason_chain(
            ("review_budget_exhausted",),
            _facts(max_address_cycles=3, address_cycles=1, review_history_unresolved=True),
        )[0]
        assert sentence == "address-review budget not exhausted (1/3 cycles)"


class TestComputeWorkItemResolution:
    """compute_work_item_resolution() returns the full Resolution plus PRFacts (#992)."""

    def test_label_only_item_has_empty_chain_and_no_facts(self) -> None:
        resolution, facts = compute_work_item_resolution(task_state="triaged", pr_data=None, running_agent=None)
        assert resolution.state == WorkItemState.TRIAGED
        assert resolution.reason_chain == ()
        assert facts is None

    def test_no_state_at_all_falls_back_to_backlog_with_empty_chain(self) -> None:
        resolution, facts = compute_work_item_resolution(task_state=None, pr_data=None, running_agent=None)
        assert resolution.state == WorkItemState.BACKLOG
        assert resolution.reason_chain == ()
        assert facts is None

    def test_running_agent_without_pr_data_still_builds_facts_and_matches_state(self) -> None:
        resolution, facts = compute_work_item_resolution(
            task_state="in_progress", pr_data=None, running_agent={"role": "developer"}
        )
        assert resolution.state == WorkItemState.AGENT_RUNNING
        assert resolution.reason_chain == ("agent_running",)
        assert facts is not None
        assert facts.running_agent is True

    def test_running_agent_with_pr_data_flips_running_agent_flag(self) -> None:
        pr_data = {"state": "OPEN", "mergeable": "MERGEABLE", "ci_status": "passed", "head_sha": "x"}
        resolution, facts = compute_work_item_resolution(
            task_state=None, pr_data=pr_data, running_agent={"role": "developer"}
        )
        assert resolution.state == WorkItemState.AGENT_RUNNING
        assert facts is not None
        assert facts.running_agent is True
        assert facts.mergeable == "MERGEABLE"

    def test_pr_data_without_running_agent_matches_resolve_next_action_directly(self) -> None:
        pr_data = {"state": "MERGED"}
        resolution, facts = compute_work_item_resolution(task_state=None, pr_data=pr_data, running_agent=None)
        assert resolution.state == WorkItemState.MERGED
        assert facts is not None
        assert facts.running_agent is False

    def test_matches_compute_work_item_state_for_same_inputs(self) -> None:
        pr_data = {"state": "OPEN", "mergeable": "CONFLICTING"}
        resolution, _facts_result = compute_work_item_resolution(task_state=None, pr_data=pr_data, running_agent=None)
        state_only = compute_work_item_state(task_state=None, pr_data=pr_data, running_agent=None)
        assert resolution.state == state_only


class TestBuildTaskItem:
    def test_basic_task(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "triaged", "labels": [], "priority": 2}
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["issue_number"] == "42"
        assert item["state"] == "triaged"
        assert item["primary_action"]["id"] == "research"

    def test_task_with_pr(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "in_review", "labels": [], "priority": -1}
        pr = {
            "number": 100,
            "computed_state": "approved_ci_green",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "ci_status": "passed",
        }
        verdict = {"has_sova_review": True, "verdict": "approve", "review_head_sha": None}
        item = _build_task_item(task, pr_data=pr, running=None, handoff=None, sova_verdict=verdict)
        assert item["state"] == "pr_ready_to_merge"
        assert item["pr_details"]["number"] == 100
        assert item["pr_number"] == 100

    def test_awaiting_approval_run_does_not_override_pr_state(self) -> None:
        # Regression: a stale awaiting_approval run must not set state=spec_review
        # when an open PR exists. PR state takes priority.
        task = {
            "issue": "42",
            "title": "Fix bug",
            "state": "in_review",
            "labels": [],
            "priority": -1,
            "last_run": {"status": "awaiting_approval", "id": 7},
        }
        pr = {"number": 99, "computed_state": "awaiting_review", "state": "OPEN"}
        item = _build_task_item(task, pr_data=pr, running=None, handoff=None)
        assert item["state"] != "spec_review", "PR state must win over stale awaiting_approval run"
        # No SOVA verdict supplied at all: falls to PR_SOVA_PENDING (resolve_next_action() rule 10).
        assert item["state"] == "pr_sova_pending"
        assert item["pr_details"]["number"] == 99

    def test_task_with_running_agent(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "in_progress", "labels": [], "priority": 1}
        running = {"run_id": 5, "role": "developer", "elapsed_seconds": 60}
        item = _build_task_item(task, pr_data=None, running=running, handoff=None)
        assert item["state"] == "agent_running"
        assert item["running_agent"]["role_label"] == "Developing"

    def test_task_with_handoff_uses_label_state(self) -> None:
        """Handoff presence no longer affects computed state; label state applies."""
        task = {"issue": "42", "title": "Fix bug", "state": "in_review", "labels": [], "priority": -1}
        handoff = {
            "status": "awaiting_action",
            "summary": "Review done",
            "next_actions": [{"id": "integrate", "label": "Integrate PR"}],
        }
        item = _build_task_item(task, pr_data=None, running=None, handoff=handoff)
        # State derived from task_state (in_review -> pr_awaiting_review), not from handoff
        assert item["state"] == "pr_awaiting_review"

    def test_pr_number_from_last_run(self) -> None:
        task = {
            "issue": "42",
            "title": "Fix bug",
            "state": "in_review",
            "labels": [],
            "priority": -1,
            "last_run": {"pr_number": 55, "status": "done"},
        }
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["pr_number"] == 55

    def test_last_failed_flag(self) -> None:
        task = {
            "issue": "42",
            "title": "Fix bug",
            "state": "triaged",
            "labels": [],
            "priority": 2,
            "last_run": {"status": "failed"},
        }
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["last_failed"] is True

    def test_jira_metadata_fields(self) -> None:
        task = {
            "issue": "42",
            "title": "Fix bug",
            "state": "triaged",
            "labels": [],
            "priority": 2,
            "story_points": 3.0,
            "sprint": "Sprint 5",
            "components": ["Backend"],
            "jira_status": "In Progress",
            "jira_priority": "High",
            "updated_at": "2026-06-10T08:00:00Z",
        }
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["story_points"] == 3.0
        assert item["sprint"] == "Sprint 5"
        assert item["components"] == ["Backend"]
        assert item["jira_status"] == "In Progress"
        assert item["jira_priority"] == "High"
        assert item["updated_at"] == "2026-06-10T08:00:00Z"

    def test_jira_metadata_defaults(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "triaged", "labels": [], "priority": 2}
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["story_points"] is None
        assert item["sprint"] == ""
        assert item["components"] == []
        assert item["jira_status"] == ""
        assert item["jira_priority"] == ""
        assert item["updated_at"] == ""

    def test_secondary_integrate_carries_merge_blockers_end_to_end(self) -> None:
        """_attach_merge_blockers() is wired into _build_task_item() before the item is
        returned: deleting that call site would leave this green on every other test
        (#1111 review) since they don't inspect secondary_actions' merge_blockers key."""
        task = {"issue": "42", "title": "Fix bug", "state": "in_review", "labels": [], "priority": -1}
        pr = {"number": 100, "computed_state": "awaiting_review", "state": "OPEN"}
        item = _build_task_item(task, pr_data=pr, running=None, handoff=None)
        assert item["state"] == "pr_sova_pending"
        integrate = next(a for a in item["secondary_actions"] if a["id"] == "integrate")
        assert integrate["merge_blockers"]


class TestBuildPrItem:
    def test_standalone_pr(self) -> None:
        pr = {"number": 200, "title": "Quick fix", "computed_state": "awaiting_review", "state": "OPEN"}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["issue_number"] is None
        assert item["pr_number"] == 200
        # No SOVA verdict supplied at all: falls to PR_SOVA_PENDING (resolve_next_action() rule 10).
        assert item["state"] == "pr_sova_pending"
        assert item["pr_details"]["number"] == 200

    def test_pr_with_linked_issue(self) -> None:
        pr = {
            "number": 200,
            "title": "Quick fix",
            "computed_state": "ci_failed",
            "state": "OPEN",
            "ci_status": "failed",
        }
        item = _build_pr_item(pr, running=None, handoff=None, issue_num="10")
        assert item["issue_number"] == "10"
        assert item["state"] == "pr_ci_failed"
        assert item["primary_action"]["id"] == "address_pr"

    def test_pr_with_handoff_uses_pr_state(self) -> None:
        """Handoff presence no longer affects computed state; PR state applies."""
        pr = {"number": 200, "title": "Quick fix", "computed_state": "awaiting_review", "state": "OPEN"}
        handoff = {
            "status": "awaiting_action",
            "summary": "Review complete",
            "next_actions": [{"id": "integrate", "label": "Integrate PR"}],
        }
        item = _build_pr_item(pr, running=None, handoff=handoff, issue_num=None)
        # State derived from PR facts, not from handoff; no verdict supplied → PR_SOVA_PENDING.
        assert item["state"] == "pr_sova_pending"

    def test_merged_pr(self) -> None:
        pr = {"number": 200, "title": "Done", "computed_state": "approved_ci_green", "state": "MERGED"}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["state"] == "merged"

    def test_issue_priority_derived_from_pr_labels(self) -> None:
        pr = {
            "number": 200,
            "title": "Quick fix",
            "computed_state": "awaiting_review",
            "state": "OPEN",
            "labels": ["priority: high"],
        }
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["issue_priority"] == "high"

    def test_issue_priority_defaults_to_undefined_without_priority_label(self) -> None:
        pr = {"number": 200, "title": "Quick fix", "computed_state": "awaiting_review", "state": "OPEN"}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["issue_priority"] == "undefined"

    def test_secondary_integrate_carries_merge_blockers_end_to_end(self) -> None:
        """_attach_merge_blockers() is wired into _build_pr_item() before the item is
        returned: deleting that call site would leave this green on every other test
        (#1111 review) since they don't inspect secondary_actions' merge_blockers key."""
        pr = {"number": 200, "title": "Quick fix", "computed_state": "awaiting_review", "state": "OPEN"}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["state"] == "pr_sova_pending"
        integrate = next(a for a in item["secondary_actions"] if a["id"] == "integrate")
        assert integrate["merge_blockers"]


class TestFormatHelpers:
    def test_format_running_agent(self) -> None:
        result = _format_running_agent({"run_id": 1, "role": "developer", "elapsed_seconds": 120})
        assert result["role_label"] == "Developing"
        assert result["run_id"] == 1

    def test_format_running_agent_unknown_role(self) -> None:
        result = _format_running_agent({"run_id": 1, "role": "custom", "elapsed_seconds": 0})
        assert result["role_label"] == "Running"

    def test_format_pr_details(self) -> None:
        result = _format_pr_details({"number": 42, "computed_state": "approved", "ci_status": "passed"})
        assert result["number"] == 42
        assert result["computed_state"] == "approved"

    def test_format_pr_details_enriched_fields(self) -> None:
        pr = {
            "number": 42,
            "computed_state": "approved",
            "ci_status": "passed",
            "author": "dev",
            "age_seconds": 3600,
            "is_draft": False,
            "additions": 100,
            "deletions": 20,
            "changed_files": 5,
            "thread_total": 3,
            "thread_resolved": 2,
            "review_logins": ["reviewer1"],
            "assignees": ["dev"],
            "updated_at": "2026-06-02T12:00:00Z",
            "commit_count": 4,
        }
        result = _format_pr_details(pr)
        assert result["author"] == "dev"
        assert result["age_seconds"] == 3600
        assert result["is_draft"] is False
        assert result["additions"] == 100
        assert result["deletions"] == 20
        assert result["changed_files"] == 5
        assert result["thread_total"] == 3
        assert result["thread_resolved"] == 2
        assert result["review_logins"] == ["reviewer1"]
        assert result["assignees"] == ["dev"]
        assert result["updated_at"] == "2026-06-02T12:00:00Z"
        assert result["commit_count"] == 4

    def test_format_pr_details_carries_merge_state(self) -> None:
        """merge_state must reach pr_details: the "Behind base" pill and the
        resolver's merge-state rules both read it from there (#1109)."""
        result = _format_pr_details({"number": 42, "merge_state": "BEHIND"})
        assert result["merge_state"] == "BEHIND"
        assert _format_pr_details({"number": 42})["merge_state"] == ""

    def test_format_pr_details_defaults(self) -> None:
        result = _format_pr_details({"number": 42})
        assert result["author"] == ""
        assert result["age_seconds"] == 0
        assert result["is_draft"] is False
        assert result["additions"] == 0
        assert result["deletions"] == 0
        assert result["changed_files"] == 0
        assert result["thread_total"] == 0
        assert result["thread_resolved"] == 0
        assert result["review_logins"] == []
        assert result["assignees"] == []
        assert result["updated_at"] == ""
        assert result["commit_count"] == 0

    def test_extract_handoff_summary(self) -> None:
        h = {"status": "awaiting_action", "summary": "All good"}
        assert _extract_handoff_summary(h, WorkItemState.SPEC_REVIEW) == "All good"

    def test_extract_handoff_summary_wrong_state(self) -> None:
        h = {"status": "awaiting_action", "summary": "All good"}
        assert _extract_handoff_summary(h, WorkItemState.TRIAGED) == ""

    def test_format_sova_context_none(self) -> None:
        result = _format_sova_context(None)
        assert result == {"has_sova_review": False, "verdict": None}

    def test_format_sova_context_with_verdict(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "revise", "reviewed_at": "2026-07-20T10:00:00Z"}
        result = _format_sova_context(verdict)
        assert result["has_sova_review"] is True
        assert result["verdict"] == "revise"

    def test_format_sova_context_no_review(self) -> None:
        verdict = {"has_sova_review": False, "verdict": None}
        result = _format_sova_context(verdict)
        assert result["has_sova_review"] is False
        assert result["verdict"] is None


class TestSovaContextInItems:
    def test_task_item_includes_sova_context_without_pr(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "triaged", "labels": [], "priority": 2}
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert "sova_context" in item
        assert item["sova_context"]["has_sova_review"] is False
        assert item["sova_context"]["verdict"] is None

    def test_task_item_includes_sova_context_with_verdict(self) -> None:
        task = {"issue": "42", "title": "Fix bug", "state": "in_review", "labels": [], "priority": -1}
        pr = {"number": 100, "computed_state": "awaiting_review", "state": "OPEN"}
        verdict = {"has_sova_review": True, "verdict": "revise", "reviewed_at": "2026-07-20T10:00:00Z"}
        item = _build_task_item(task, pr_data=pr, running=None, handoff=None, sova_verdict=verdict)
        assert item["sova_context"]["has_sova_review"] is True
        assert item["sova_context"]["verdict"] == "revise"

    def test_pr_item_includes_sova_context(self) -> None:
        pr = {"number": 200, "title": "Quick fix", "computed_state": "approved_ci_green", "state": "OPEN"}
        verdict = {"has_sova_review": False, "verdict": None}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None, sova_verdict=verdict)
        assert "sova_context" in item
        assert item["sova_context"]["has_sova_review"] is False

    def test_extract_handoff_summary_none(self) -> None:
        assert _extract_handoff_summary(None, WorkItemState.SPEC_REVIEW) == ""


class TestGetWorkItems:
    """Integration tests for get_work_items() assembly logic."""

    @pytest.fixture()
    def _mock_sources(self):
        """Patch _fetch_all_sources, fetch_sova_verdicts, and get_project_agents."""
        with (
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new_callable=AsyncMock,
            ) as mock_fetch,
            patch(
                "sova.dashboard.services.work_item_service.fetch_sova_verdicts",
                new_callable=AsyncMock,
            ) as mock_verdicts,
            patch(
                "sova.runs.pool.get_project_agents",
            ) as mock_pa,
        ):
            mock_pa.return_value = MagicMock(max_concurrent=3)
            # Default: match production behaviour; return explicit no-review for every issue.
            # Tests that want specific verdicts can set mock_verdicts.return_value directly.
            mock_verdicts.side_effect = lambda prs_by_issue, **_: {
                issue: {
                    "has_sova_review": False,
                    "verdict": None,
                    "finding_count": 0,
                    "reviewed_at": None,
                }
                for issue in prs_by_issue
            }
            yield mock_fetch, mock_pa, mock_verdicts

    @pytest.mark.asyncio()
    async def test_basic_assembly(self, _mock_sources) -> None:
        mock_fetch, *_ = _mock_sources
        queue = [{"issue": "42", "title": "Bug", "state": "triaged", "labels": [], "priority": 2}]
        mock_fetch.return_value = (queue, [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert len(result["items"]) == 1
        assert result["items"][0]["issue_number"] == "42"
        assert result["items"][0]["state"] == "triaged"
        assert result["running_count"] == 0
        assert result["slots_available"] == 3

    @pytest.mark.asyncio()
    async def test_task_with_linked_pr_deduplication(self, _mock_sources) -> None:
        mock_fetch, _, mock_verdicts = _mock_sources
        queue = [{"issue": "42", "title": "Bug", "state": "in_review", "labels": [], "priority": -1}]
        prs = [
            {
                "number": 100,
                "linked_issue": 42,
                "computed_state": "approved",
                "state": "OPEN",
                "title": "Fix",
                "mergeable": "MERGEABLE",
                "ci_status": "passed",
            }
        ]
        mock_fetch.return_value = (queue, prs, [], {"agents": [], "completed": []})
        mock_verdicts.side_effect = None
        mock_verdicts.return_value = {
            "42": {"has_sova_review": True, "verdict": "approve", "finding_count": 0, "reviewed_at": None}
        }

        result = await get_work_items()

        # PR should be merged into the task item, not duplicated
        assert len(result["items"]) == 1
        assert result["items"][0]["pr_number"] == 100
        # PR_APPROVED is superseded by PR_READY_TO_MERGE as the sole integrate-bound state (#991).
        assert result["items"][0]["state"] == "pr_ready_to_merge"

    async def test_an_issue_an_open_pr_links_second_is_not_in_review_no_pr(
        self, _mock_sources: tuple[AsyncMock, MagicMock, AsyncMock]
    ) -> None:
        """#1425: an open PR linking two in-review issues proves a PR exists for both, though it keys only one."""
        mock_fetch, *_ = _mock_sources
        queue = [
            {"issue": str(n), "title": "t", "state": "in_review", "labels": [], "priority": 2, "last_run": None}
            for n in (42, 43, 44)
        ]
        prs = [
            {
                "number": 100,
                "linked_issue": 42,
                "linked_issues": [42, 43],
                "computed_state": "awaiting_review",
                "state": "OPEN",
                "title": "Fix both",
                "mergeable": "MERGEABLE",
                "ci_status": "passed",
            }
        ]
        mock_fetch.return_value = (queue, prs, [], {"agents": [], "completed": []})
        cfg = ProjectConfig(github_repo="o/r")  # a repo makes the open-PR list proof, not "unknown"
        with patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg):
            result = await get_work_items()

        states = {item["issue_number"]: item["state"] for item in result["items"] if item.get("issue_number")}
        assert states["42"] != WorkItemState.IN_REVIEW_NO_PR
        assert states["43"] != WorkItemState.IN_REVIEW_NO_PR
        assert states["44"] == WorkItemState.IN_REVIEW_NO_PR  # no PR links it: the proof is complete

    async def test_jira_prs_use_full_project_key_and_link_to_the_correct_issue(
        self, _mock_sources: tuple[AsyncMock, MagicMock, AsyncMock]
    ) -> None:
        mock_fetch, *_ = _mock_sources
        queue = [
            {
                "issue": "42",
                "title": "ARVAC issue",
                "state": "in_review",
                "labels": [],
                "priority": 1,
                "jira_key": "ARVAC-42",
            }
        ]
        prs = [
            {
                "number": 300,
                "linked_issue": 42,
                "linked_jira_key": "PROJ-42",
                "computed_state": "ci_failed",
                "state": "OPEN",
            },
            {
                "number": 301,
                "linked_issue": 99,
                "linked_jira_key": "ARVAC-42",
                "computed_state": "ci_failed",
                "state": "OPEN",
            },
        ]
        mock_fetch.return_value = (queue, prs, [], {"agents": [], "completed": []})
        cfg = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira", jira_project_key="ARVAC", jira_base_url="https://jira.example.test"
            )
        )
        with patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg):
            result = await get_work_items()

        assert [(item["issue_number"], item["pr_number"]) for item in result["items"]] == [("42", 301)]
        assert result["items"][0]["title"] == "ARVAC issue"

    async def test_jira_project_never_compares_the_assignee_with_the_github_login(
        self, _mock_sources: tuple[AsyncMock, MagicMock, AsyncMock]
    ) -> None:
        """A Jira assignee is a display name: with ownership on, the item stays writable and the board owner empty."""
        mock_fetch, *_ = _mock_sources
        queue = [
            {
                "issue": "42",
                "title": "Bug",
                "state": "triaged",
                "labels": [],
                "priority": 2,
                "assignees": ["Sam Rivera"],
                "jira_key": "ARVAC-42",
            }
        ]
        mock_fetch.return_value = (queue, [], [], {"agents": [], "completed": []})
        cfg = ProjectConfig(
            github_user="alex",
            task_source=TaskSourceConfig(
                type="jira", jira_project_key="ARVAC", jira_base_url="https://jira.example.test"
            ),
        )
        with patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg):
            result = await get_work_items()

        assert result["owner_check_user"] == ""
        assert result["items"][0]["owner"] == ""

    @pytest.mark.parametrize(
        ("found", "expected"),
        [
            pytest.param(True, ("critical", "P1 - Critical", "In Progress", "Ticket title"), id="ticket-resolves"),
            pytest.param(False, ("low", "", "", "PR title"), id="falls-back-to-labels"),
        ],
    )
    async def test_jira_pr_outside_the_queue_takes_the_tickets_priority_and_status(
        self, _mock_sources: tuple[AsyncMock, MagicMock, AsyncMock], found: bool, expected: tuple[str, ...]
    ) -> None:
        mock_fetch, *_ = _mock_sources
        queue = [{"issue": "42", "title": "Queued", "state": "in_review", "labels": [], "priority": 1}]
        prs = [
            {"number": 300, "linked_issue": 42, "linked_jira_key": "ARVAC-42", "state": "OPEN"},
            {
                "number": 301,
                "linked_issue": 7,
                "linked_jira_key": "arvac-7",
                "title": "PR title",
                "labels": ["priority: low"],
                "computed_state": "ci_failed",
                "state": "OPEN",
            },
        ]
        mock_fetch.return_value = (queue, prs, [], {"agents": [], "completed": []})
        ticket = Task(
            id="7",
            title="Ticket title",
            url="https://jira.example.test/browse/ARVAC-7",
            state=TaskState.IN_PROGRESS,
            priority=Priority.CRITICAL,
            metadata={"key": "ARVAC-7", "status": "In Progress", "jira_priority": "P1 - Critical"},
        )
        lookup = AsyncMock(return_value={"ARVAC-7": ticket} if found else {})
        cfg = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira", jira_project_key="ARVAC", jira_base_url="https://jira.example.test"
            )
        )
        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg),
            patch("sova.dashboard.services.jira_ticket_service.lookup_jira_tickets", lookup),
        ):
            result = await get_work_items()

        assert lookup.await_args.args[1] == {"arvac-7"}
        item = next(i for i in result["items"] if i["pr_number"] == 301)
        actual = (item["issue_priority"], item["jira_priority"], item["jira_status"], item["title"])
        assert actual == expected
        assert item["jira_key"].upper() == "ARVAC-7"

    async def test_github_project_never_looks_up_jira_tickets(self) -> None:
        from sova.dashboard.services.work_item_service import _lookup_outside_queue_tickets

        lookup = AsyncMock(return_value={})
        prs = [{"number": 1, "linked_issue": 7, "linked_jira_key": "ARVAC-7"}]
        with patch("sova.dashboard.services.jira_ticket_service.lookup_jira_tickets", lookup):
            assert await _lookup_outside_queue_tickets(ProjectConfig(github_repo="o/r"), prs, [], None) == {}
        lookup.assert_not_awaited()

    async def test_lookup_skips_prs_the_queue_or_graph_covers(self) -> None:
        """Only a PR whose issue neither the queue nor the graph carries is looked up; a non-numeric linked issue
        is never a graph task and never raises."""
        from sova.dashboard.services.work_item_service import _lookup_outside_queue_tickets

        graph = MagicMock()
        graph.get_task.side_effect = lambda n: object() if n == 5 else None
        cfg = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira", jira_project_key="ARVAC", jira_base_url="https://jira.example.test"
            )
        )
        prs = [
            {"number": 1, "linked_issue": 5, "linked_jira_key": "ARVAC-5"},
            {"number": 2, "linked_issue": "6", "linked_jira_key": "ARVAC-6"},
            {"number": 3, "linked_issue": 7, "linked_jira_key": "ARVAC-7"},
            {"number": 4, "linked_issue": "ARVAC-8", "linked_jira_key": "ARVAC-8"},
            {"number": 5, "linked_issue": 9, "linked_jira_key": None},
        ]
        lookup = AsyncMock(return_value={})
        with patch("sova.dashboard.services.jira_ticket_service.lookup_jira_tickets", lookup):
            await _lookup_outside_queue_tickets(cfg, prs, [{"issue": 6}], graph)

        assert lookup.await_args.args[1] == {"ARVAC-7", "ARVAC-8"}
        assert all(isinstance(call.args[0], int) for call in graph.get_task.call_args_list)

    async def test_unrelated_jira_pr_does_not_exclude_an_up_next_issue(self) -> None:
        cfg = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira", jira_project_key="ARVAC", jira_base_url="https://jira.example.test"
            )
        )
        prs = [
            {"number": 300, "linked_issue": 42, "linked_jira_key": "PROJ-42"},
            {"number": 301, "linked_issue": 99, "linked_jira_key": "ARVAC-7"},
        ]
        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg),
            patch("sova.work.pr_state.list_open_prs_with_state", AsyncMock(return_value=prs)),
            patch("sova.dashboard.services.work_item_service._safe_agents", AsyncMock(return_value={"agents": []})),
        ):
            running, open_prs = await next_task_exclusions(Path("/tmp/jira-project"))

        assert running == set()
        assert open_prs == {7}

    async def test_jira_scope_does_not_shrink_lifecycle_pr_snapshot(self) -> None:
        from sova.dashboard.services.work_item_service import _safe_prs

        prs = [
            {"number": 300, "linked_jira_key": "PROJ-42"},
            {"number": 301, "linked_jira_key": "ARVAC-7"},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", AsyncMock(return_value=prs)):
            assert await _safe_prs(Path("/tmp/jira-project")) == prs

    async def test_default_project_is_resolved_before_pr_fetch_and_config(self) -> None:
        project = Path("/tmp/configured-checkout")
        fetched = AsyncMock(return_value=[])
        loaded = MagicMock(return_value=ProjectConfig())
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=project),
            patch("sova.work.pr_state.list_open_prs_with_state", fetched),
            patch("sova.dashboard.services.work_item_service.load_config", loaded),
            patch("sova.dashboard.services.work_item_service._safe_agents", AsyncMock(return_value={"agents": []})),
        ):
            await next_task_exclusions(None)

        fetched.assert_awaited_once_with(project, raise_on_error=True, default_project_dir=project)
        loaded.assert_called_once_with(project)

    def test_jira_scope_uses_the_key_even_if_github_mentions_another_number(self) -> None:
        prs = [
            {"number": 301, "linked_issue": 99, "linked_jira_key": "ARVAC-42"},
            {"number": 300, "linked_issue": 42, "linked_jira_key": "PROJ-42"},
            {"number": 302, "linked_issue": 42},
        ]

        assert _jira_project_prs(prs, "ARVAC") == [
            {"number": 301, "linked_issue": 42, "linked_jira_key": "ARVAC-42", "linked_issues": [42]}
        ]

    def test_one_oversized_jira_key_does_not_drop_other_prs(self) -> None:
        prs = [
            {"number": 300, "linked_jira_key": f"ARVAC-{'9' * 4301}"},
            {"number": 301, "linked_jira_key": "ARVAC-42"},
        ]

        assert [pr["number"] for pr in _jira_project_prs(prs, "ARVAC")] == [301]

    @pytest.mark.asyncio()
    async def test_standalone_pr_appears(self, _mock_sources) -> None:
        mock_fetch, *_ = _mock_sources
        prs = [
            {
                "number": 200,
                "linked_issue": None,
                "computed_state": "ci_running",
                "state": "OPEN",
                "title": "Quick",
                "ci_status": "pending",
            }
        ]
        mock_fetch.return_value = ([], prs, [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert len(result["items"]) == 1
        assert result["items"][0]["pr_number"] == 200
        assert result["items"][0]["issue_number"] is None
        assert result["items"][0]["state"] == "pr_ci_running"

    @pytest.mark.asyncio()
    async def test_running_agent_counted(self, _mock_sources) -> None:
        mock_fetch, mock_pa, _ = _mock_sources
        mock_pa.return_value = MagicMock(max_concurrent=3, agents={5: object()})
        queue = [{"issue": "42", "title": "Bug", "state": "in_progress", "labels": [], "priority": 1}]
        agents = {"agents": [{"issue": "42", "run_id": 5, "role": "developer", "elapsed_seconds": 60}], "completed": []}
        mock_fetch.return_value = (queue, [], [], agents)

        result = await get_work_items()

        assert result["running_count"] == 1
        assert result["slots_available"] == 2
        assert result["items"][0]["state"] == "agent_running"

    @pytest.mark.asyncio()
    async def test_handoff_attached_to_task(self, _mock_sources) -> None:
        """Handoff no longer affects state but still provides action buttons."""
        mock_fetch, *_ = _mock_sources
        queue = [{"issue": "42", "title": "Bug", "state": "in_review", "labels": [], "priority": -1}]
        handoffs = [
            {"issue": "42", "status": "awaiting_action", "summary": "Done", "next_actions": [{"id": "integrate"}]},
        ]
        mock_fetch.return_value = (queue, [], handoffs, {"agents": [], "completed": []})

        result = await get_work_items()

        # State derived from task_state (in_review), not from handoff
        assert result["items"][0]["state"] == "pr_awaiting_review"

    @pytest.mark.asyncio()
    async def test_project_dir_sets_slug(self, _mock_sources, tmp_path: Path) -> None:
        mock_fetch, mock_pa, _ = _mock_sources
        mock_fetch.return_value = ([], [], [], {"agents": [], "completed": []})

        await get_work_items(project_dir=tmp_path / "my-project")

        mock_fetch.assert_called_once()
        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["slug"] == "my-project"
        mock_pa.assert_called_once_with("my-project")

    @pytest.mark.asyncio
    async def test_agents_running_counts_the_pool_like_the_limit_check(self, _mock_sources) -> None:
        """agents_running is len(pool.agents): the number start_agent() checks against the limit and the
        resource widget shows, so the Agents page's "N of M agents running" matches both (#1461)."""
        mock_fetch, mock_pa, _ = _mock_sources
        mock_pa.return_value = MagicMock(max_concurrent=4, agents={"run-1": object(), "run-2": object()})
        mock_fetch.return_value = ([], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert result["agents_running"] == 2
        assert result["max_concurrent"] == 4

    @pytest.mark.asyncio()
    async def test_no_pool_reports_the_stored_limit_not_the_default(self, _mock_sources, monkeypatch) -> None:
        """Before any agent starts there is no pool; the stepper seeds from max_concurrent, so it must be the stored
        max_parallel_agents or one click on + would silently lower a limit of 6 to 4 (#1461)."""
        mock_fetch, mock_pa, _ = _mock_sources
        mock_pa.return_value = None
        mock_fetch.return_value = ([], [], [], {"agents": [], "completed": []})
        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service.load_config", lambda _path: MagicMock(max_parallel_agents=6)
        )

        result = await get_work_items()

        assert result["max_concurrent"] == 6
        assert result["slots_available"] == 6

    @pytest.mark.asyncio()
    async def test_slots_available_follows_the_pool_count_shown_as_agents_running(self, _mock_sources) -> None:
        """slots_available and agents_running agree: both use the pool's count, not the items in AGENT_RUNNING
        (a CLI-spawned agent has no running item), so every view shows the same numbers (#1461)."""
        mock_fetch, mock_pa, _ = _mock_sources
        mock_pa.return_value = MagicMock(max_concurrent=4, agents={"run-1": object(), "run-2": object()})
        mock_fetch.return_value = ([], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert result["running_count"] == 0
        assert result["agents_running"] == 2
        assert result["slots_available"] == 2

    @pytest.mark.asyncio()
    async def test_no_project_agents_defaults_max_3(self, _mock_sources, monkeypatch) -> None:
        """With no pool and no loadable config, the limit is 3."""
        mock_fetch, mock_pa, _ = _mock_sources
        mock_pa.return_value = None
        mock_fetch.return_value = ([], [], [], {"agents": [], "completed": []})

        def _no_config(_path):
            raise RuntimeError("no config")

        monkeypatch.setattr("sova.dashboard.services.work_item_service.load_config", _no_config)

        result = await get_work_items()

        assert result["max_concurrent"] == 3

    @pytest.mark.asyncio()
    async def test_pr_with_issue_not_in_queue(self, _mock_sources) -> None:
        """PR linked to issue that's NOT in queue: appears as PR item with issue context."""
        mock_fetch, _, mock_verdicts = _mock_sources
        prs = [
            {
                "number": 300,
                "linked_issue": 99,
                "computed_state": "approved_ci_green",
                "state": "OPEN",
                "title": "Fix",
                "mergeable": "MERGEABLE",
                "ci_status": "passed",
            },
        ]
        mock_fetch.return_value = ([], prs, [], {"agents": [], "completed": []})
        mock_verdicts.side_effect = None
        mock_verdicts.return_value = {
            "99": {"has_sova_review": True, "verdict": "approve", "finding_count": 0, "reviewed_at": None}
        }

        result = await get_work_items()

        assert len(result["items"]) == 1
        assert result["items"][0]["issue_number"] == "99"
        assert result["items"][0]["state"] == "pr_ready_to_merge"

    @pytest.mark.asyncio()
    async def test_sorting_applied(self, _mock_sources) -> None:
        mock_fetch, *_ = _mock_sources
        queue = [
            {"issue": "1", "title": "Low", "state": "triaged", "labels": [], "priority": 99},
            {"issue": "2", "title": "High", "state": "in_progress", "labels": [], "priority": 1},
        ]
        agents = {"agents": [{"issue": "2", "run_id": 1, "role": "developer", "elapsed_seconds": 0}], "completed": []}
        mock_fetch.return_value = (queue, [], [], agents)

        result = await get_work_items()

        # Running agent should sort first
        assert result["items"][0]["issue_number"] == "2"
        assert result["items"][0]["state"] == "agent_running"


class TestAppendStandalonePrItems:
    def test_jira_linked_pr_without_a_graph_task_links_to_the_jira_issue(self) -> None:
        items: list[dict] = []
        prs = [
            {
                "number": 100,
                "linked_issue": 42,
                "linked_jira_key": "ARVAC-42",
                "title": "PR title",
                "computed_state": "ci_failed",
                "state": "OPEN",
            }
        ]

        _append_standalone_pr_items(items, prs, set(), {}, {}, jira_base_url="https://jira.example.test")

        assert items[0]["jira_key"] == "ARVAC-42"
        assert items[0]["url"] == "https://jira.example.test/browse/ARVAC-42"

    def test_linked_pr_outside_queue_uses_the_trackers_issue_title(self) -> None:
        task = Task(
            id="42",
            title="Actual Jira issue",
            url="https://jira.example.test/browse/ARVAC-42",
            state=TaskState.IN_REVIEW,
            metadata={"key": "ARVAC-42"},
            assignees=["Damian Sova"],
            labels=["agent:ready"],
        )
        items: list[dict] = []
        prs = [
            {
                "number": 100,
                "linked_issue": 42,
                "linked_jira_key": "ARVAC-42",
                "title": "PR title",
                "computed_state": "ci_failed",
                "state": "OPEN",
            }
        ]

        _append_standalone_pr_items(items, prs, set(), {}, {}, graph=DependencyGraph([task]), is_jira=True)

        assert (items[0]["title"], items[0]["url"], items[0]["jira_key"]) == (task.title, task.url, "ARVAC-42")
        assert items[0]["assignees"] == ["Damian Sova"]
        assert (items[0]["lane"], items[0]["lane_label"]) == ("autonomous", "SOVA work"), "as on its graph node"

    @pytest.mark.parametrize(
        ("linked", "known", "expected"),
        [
            pytest.param({"linked_issue": 42}, True, ["issue-owner"], id="the issue's own"),
            pytest.param({"linked_issue": 42}, False, None, id="issue not known"),
            pytest.param({"linked_issue": None, "linked_jira_key": "ARVAC-42"}, False, None, id="ticket not known"),
            pytest.param({"linked_issue": None}, False, ["pr-owner"], id="no issue"),
        ],
    )
    def test_a_row_for_an_issue_never_shows_the_prs_assignees_as_the_issues(
        self, linked: dict, known: bool, expected: list[str] | None
    ) -> None:
        items: list[dict] = []
        pr = {"number": 100, "computed_state": "ci_failed", "state": "OPEN", "assignees": ["pr-owner"], **linked}
        task = Task(id="42", title="Issue", state=TaskState.ON_QA, assignees=["issue-owner"])

        _append_standalone_pr_items(items, [pr], set(), {}, {}, graph=DependencyGraph([task] if known else []))

        assert items[0]["assignees"] == expected
        assert items[0]["pr_details"]["assignees"] == ["pr-owner"]

    def test_adds_unlinked_pr(self) -> None:
        items: list[dict] = []
        prs = [{"number": 100, "linked_issue": None, "computed_state": "awaiting_review", "state": "OPEN"}]
        _append_standalone_pr_items(items, prs, set(), {}, {})
        assert len(items) == 1
        assert items[0]["pr_number"] == 100
        assert items[0]["issue_number"] is None
        assert items[0]["lane"] is None

    def test_skips_already_linked(self) -> None:
        items: list[dict] = []
        prs = [{"number": 100, "linked_issue": 42, "computed_state": "approved", "state": "OPEN"}]
        _append_standalone_pr_items(items, prs, {"42"}, {}, {})
        assert len(items) == 0

    def test_adds_linked_pr_not_in_queue(self) -> None:
        items: list[dict] = []
        prs = [{"number": 100, "linked_issue": 42, "computed_state": "ci_failed", "state": "OPEN"}]
        _append_standalone_pr_items(items, prs, set(), {}, {})
        assert len(items) == 1
        assert items[0]["issue_number"] == "42"

    def test_unlinked_pr_uses_pr_number_key_for_verdict(self) -> None:
        """Unlinked PRs look up verdict by 'pr:{number}' key, not by issue."""
        items: list[dict] = []
        prs = [
            {
                "number": 200,
                "linked_issue": None,
                "computed_state": "approved",
                "state": "OPEN",
                "mergeable": "MERGEABLE",
                "ci_status": "passed",
            }
        ]
        verdicts = {"pr:200": {"has_sova_review": True, "verdict": "approve", "finding_count": 0, "reviewed_at": None}}
        _append_standalone_pr_items(items, prs, set(), {}, {}, verdicts_by_issue=verdicts)
        assert len(items) == 1
        # PR_APPROVED is superseded by PR_READY_TO_MERGE as the sole integrate-bound state (#991).
        assert items[0]["state"] == "pr_ready_to_merge"

    def test_unlinked_pr_with_no_review_verdict_shows_sova_pending(self) -> None:
        """Unlinked approved PR with has_sova_review=False shows pr_sova_pending when external reviews enabled."""
        items: list[dict] = []
        prs = [{"number": 300, "linked_issue": None, "computed_state": "approved", "state": "OPEN"}]
        verdicts = {"pr:300": {"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None}}
        _append_standalone_pr_items(
            items, prs, set(), {}, {}, verdicts_by_issue=verdicts, settings=_ItemSettings(external_reviews_enabled=True)
        )
        assert len(items) == 1
        assert items[0]["state"] == "pr_sova_pending"

    def test_unlinked_pr_no_review_no_external_reviewers_shows_awaiting_review(self) -> None:
        """No external reviewers: approved PR + no SOVA review → pr_awaiting_review (show Review button)."""
        items: list[dict] = []
        prs = [{"number": 400, "linked_issue": None, "computed_state": "approved", "state": "OPEN"}]
        verdicts = {"pr:400": {"has_sova_review": False, "verdict": None, "finding_count": 0, "reviewed_at": None}}
        _append_standalone_pr_items(
            items,
            prs,
            set(),
            {},
            {},
            verdicts_by_issue=verdicts,
            settings=_ItemSettings(external_reviews_enabled=False),
        )
        assert len(items) == 1
        assert items[0]["state"] == "pr_awaiting_review"


# ---------------------------------------------------------------------------
# _attach_merge_blockers
# ---------------------------------------------------------------------------


class TestAttachMergeBlockers:
    def test_attaches_blockers_to_secondary_integrate(self) -> None:
        """A secondary Integrate carries the resolver's unmet merge conditions so the
        dashboard can list them in a confirm before overriding."""
        primary = {"id": "review_pr"}
        secondary = [{"id": "review_pr"}, {"id": "integrate"}]
        resolution = Resolution(
            WorkItemState.PR_AWAITING_REVIEW,
            "review_pr",
            ("awaiting_review",),
            ("CI checks are failing.", "Some review threads are still unresolved."),
        )
        _attach_merge_blockers(primary, secondary, resolution, _facts())
        integrate = next(a for a in secondary if a["id"] == "integrate")
        assert integrate["merge_blockers"] == ["CI checks are failing.", "Some review threads are still unresolved."]
        assert "merge_blockers" not in secondary[0]
        assert "merge_blockers" not in primary

    def test_no_integrate_action_is_a_noop(self) -> None:
        primary = {"id": "address_review"}
        secondary = [{"id": "review_pr"}, {"id": "address_pr"}]
        _attach_merge_blockers(
            primary,
            secondary,
            Resolution(WorkItemState.PR_SOVA_CHANGES, "address_review", (), ("SOVA's review asked for changes.",)),
            _facts(),
        )
        assert all("merge_blockers" not in a for a in secondary)
        assert "merge_blockers" not in primary

    def test_primary_integrate_path_never_attaches_even_if_integrate_also_in_secondary(self) -> None:
        """Structural guarantee (#1111 review): the skip is keyed off
        resolution.action_id == "integrate" (exactly the condition under which
        resolve_next_action() assigns PR_READY_TO_MERGE/PR_REVIEW_EXHAUSTED), not off
        the current get_actions() table never listing "integrate" in both slots. A
        hypothetical future get_actions() edit that also lists "integrate" in the
        secondary menu for one of those states must still not get a confirm."""
        primary = {"id": "integrate"}
        secondary = [{"id": "integrate"}, {"id": "review_pr"}]
        resolution = Resolution(
            WorkItemState.PR_REVIEW_EXHAUSTED,
            "integrate",
            ("review_budget_exhausted",),
            ("SOVA's review asked for changes.",),
        )
        _attach_merge_blockers(primary, secondary, resolution, _facts())
        assert "merge_blockers" not in primary
        assert all("merge_blockers" not in a for a in secondary)

    def test_future_primary_integrate_state_gets_confirm_by_default(self) -> None:
        """A state that maps "integrate" to the primary slot without the resolver's
        action_id agreeing must still get merge_blockers attached: the exemption is
        opt-in (action_id == "integrate"), not "any action literally named integrate",
        so a new state is confirmed by default rather than silently exempted."""
        primary = {"id": "integrate"}
        secondary: list[dict] = []
        resolution = Resolution(
            WorkItemState.PR_AWAITING_REVIEW,
            "review_pr",
            ("awaiting_review",),
            ("Some review threads are still unresolved.",),
        )
        _attach_merge_blockers(primary, secondary, resolution, _facts())
        assert primary["merge_blockers"] == ["Some review threads are still unresolved."]

    def test_facts_none_attaches_explicit_unknown_blocker(self) -> None:
        """A label-only item whose PR data could not be resolved (e.g. a stale PR
        reference) must not silently imply the PR is clear to merge: attach an explicit
        blocker instead of the empty tuple Resolution defaults to."""
        primary = {"id": "resume"}
        secondary = [{"id": "integrate"}]
        resolution = Resolution(WorkItemState.IN_PROGRESS, None, ())
        _attach_merge_blockers(primary, secondary, resolution, None)
        assert secondary[0]["merge_blockers"] == [
            "The PR's state could not be loaded, so whether it can merge is unknown."
        ]


class TestParseReviewHistory:
    """parse_review_history() computes verdict, anchor, addressed state, and rounds."""

    def test_empty_history_has_no_review(self) -> None:
        from sova.work.verdict import parse_review_history

        result = parse_review_history([])
        assert result["has_sova_review"] is False
        assert result["verdict"] is None
        assert result["address_cycles"] == 0

    def test_verdict_marker_is_recognized(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->\nbody",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["has_sova_review"] is True
        assert result["verdict"] == "revise"
        assert result["review_head_sha"] == "abc1234"
        assert result["address_cycles"] == 0

    def test_review_without_marker_is_skipped(self) -> None:
        """A human review (no SOVA marker) must not satisfy the verdict scan."""
        from sova.work.verdict import parse_review_history

        reviews = [{"state": "APPROVED", "body": "Looks good to me!", "submitted_at": "2026-01-01T00:00:00Z"}]
        result = parse_review_history(reviews)
        assert result["has_sova_review"] is False

    def test_dismissed_review_is_skipped_for_verdict(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "DISMISSED",
                "body": "<!-- sova-review: block sha=deadbee -->",
                "submitted_at": "2026-01-02T00:00:00Z",
            },
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["verdict"] == "revise"
        assert result["review_head_sha"] == "abc1234"

    def test_dismissed_addressed_marker_not_counted_in_rounds(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "DISMISSED",
                "body": "<!-- sova-addressed: sha=aaa1111 -->",
                "submitted_at": "2026-01-03T00:00:00Z",
            },
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["address_cycles"] == 0
        assert result["verdict"] == "revise"

    def test_addressed_marker_newer_than_verdict_supersedes_it(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=def5678 -->",
                "submitted_at": "2026-01-02T00:00:00Z",
            },
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["verdict"] == "addressed"
        assert result["review_head_sha"] is None
        assert result["address_cycles"] == 1

    def test_verdict_newer_than_addressed_marker_is_not_superseded(self) -> None:
        """A re-review after an address cycle must report the fresh verdict, not 'addressed'."""
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "APPROVED",
                "body": "<!-- sova-review: approve sha=fff0000 -->",
                "submitted_at": "2026-01-03T00:00:00Z",
            },
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=def5678 -->",
                "submitted_at": "2026-01-02T00:00:00Z",
            },
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["verdict"] == "approve"
        assert result["review_head_sha"] == "fff0000"
        assert result["address_cycles"] == 1

    def test_submitted_at_is_the_ordering_key_not_array_position(self) -> None:
        """Entries out of chronological order in the list must still scan newest-first."""
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "CHANGES_REQUESTED",
                "body": "<!-- sova-review: revise sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
            {
                "state": "APPROVED",
                "body": "<!-- sova-review: approve sha=fff0000 -->",
                "submitted_at": "2026-01-03T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["verdict"] == "approve"

    def test_multiple_addressed_markers_count_as_multiple_rounds(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=1111111 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
            },
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=2222222 -->",
                "submitted_at": "2026-01-02T00:00:00Z",
            },
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=3333333 -->",
                "submitted_at": "2026-01-03T00:00:00Z",
            },
        ]
        result = parse_review_history(reviews)
        assert result["address_cycles"] == 3

    def test_trusted_login_rejects_forged_verdict_marker(self) -> None:
        """A marker authored by someone other than the trusted login must not be trusted."""
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "APPROVED",
                "body": "<!-- sova-review: approve sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
                "author": "some-random-user",
            },
        ]
        result = parse_review_history(reviews, trusted_login="sova-bot")
        assert result["has_sova_review"] is False

    def test_trusted_login_rejects_forged_addressed_marker(self) -> None:
        """A forged sova-addressed marker must not inflate the address-cycle count."""
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "COMMENT",
                "body": "<!-- sova-addressed: sha=1111111 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
                "author": "some-random-user",
            },
        ]
        result = parse_review_history(reviews, trusted_login="sova-bot")
        assert result["address_cycles"] == 0

    def test_trusted_login_is_case_insensitive(self) -> None:
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "APPROVED",
                "body": "<!-- sova-review: approve sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
                "author": "SOVA-Bot",
            },
        ]
        result = parse_review_history(reviews, trusted_login="sova-bot")
        assert result["has_sova_review"] is True

    def test_empty_trusted_login_disables_the_filter(self) -> None:
        """Back-compat: callers that have no configured identity still get markers through."""
        from sova.work.verdict import parse_review_history

        reviews = [
            {
                "state": "APPROVED",
                "body": "<!-- sova-review: approve sha=abc1234 -->",
                "submitted_at": "2026-01-01T00:00:00Z",
                "author": "anyone",
            },
        ]
        result = parse_review_history(reviews)
        assert result["has_sova_review"] is True


class TestResolveSovaVerdict:
    """resolve_sova_verdict() is a thin adapter over parse_review_history()."""

    @pytest.mark.asyncio
    async def test_no_pr_number_returns_no_review(self) -> None:
        from sova.work.verdict import resolve_sova_verdict

        result = await resolve_sova_verdict("42", pr_number=None)
        assert result["has_sova_review"] is False

    @pytest.mark.asyncio
    async def test_no_adapter_returns_no_review(self) -> None:
        """Without an adapter (no repo), there's nothing to fetch; fail open."""
        from sova.work.verdict import resolve_sova_verdict

        result = await resolve_sova_verdict("42", pr_number=1, use_cache=False)
        assert result["has_sova_review"] is False

    @pytest.mark.asyncio
    async def test_marker_found_via_adapter_is_reported(self, monkeypatch) -> None:
        from sova.git.pr import PRReviewData
        from sova.work.verdict import resolve_sova_verdict

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            return {
                pr_numbers[0]: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": "CHANGES_REQUESTED",
                            "body": "<!-- sova-review: revise sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "bot",
                        }
                    ],
                )
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter, use_cache=False)
        assert result["has_sova_review"] is True
        assert result["verdict"] == "revise"
        assert result["review_head_sha"] == "abc1234"

    @pytest.mark.asyncio
    async def test_no_login_to_trust_fails_closed(self, monkeypatch) -> None:
        """No configured github_user and no active gh account: fail closed, not unfiltered."""
        from sova.work.verdict import UNRESOLVED_KEY, resolve_sova_verdict

        async def _no_active_user() -> str | None:
            return None

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            raise AssertionError("must not fetch review history without a trusted login")

        monkeypatch.setattr("sova.work.verdict.get_active_gh_user", _no_active_user)
        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter, use_cache=False)
        assert result["has_sova_review"] is False
        assert result[UNRESOLVED_KEY] is True

    @pytest.mark.asyncio
    async def test_unconfigured_github_user_falls_back_to_active_gh_account(self, monkeypatch) -> None:
        """No configured github_user: trust the ambient gh account instead of disabling the filter."""
        from sova.git.pr import PRReviewData
        from sova.work.verdict import resolve_sova_verdict

        async def _active_user() -> str | None:
            return "dsova06"

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            return {
                pr_numbers[0]: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": "CHANGES_REQUESTED",
                            "body": "<!-- sova-review: revise sha=abc1234 -->",
                            "submitted_at": "2026-01-02T00:00:00Z",
                            "author": "forger",
                        },
                        {
                            "state": "APPROVED",
                            "body": "<!-- sova-review: approve sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "dsova06",
                        },
                    ],
                )
            }

        monkeypatch.setattr("sova.work.verdict.get_active_gh_user", _active_user)
        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter, use_cache=False)
        assert result["has_sova_review"] is True
        assert result["verdict"] == "approve"

    @pytest.mark.asyncio
    async def test_fetch_failure_fails_open(self, monkeypatch) -> None:
        from sova.work.verdict import UNRESOLVED_KEY, resolve_sova_verdict

        async def _boom(pr_numbers, *, repo, github_user=""):
            raise RuntimeError("API down")

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", _boom)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter, use_cache=False)
        assert result["has_sova_review"] is False
        assert result[UNRESOLVED_KEY] is True

    @pytest.mark.asyncio
    async def test_unreachable_github_is_not_zero_cycles(self, monkeypatch) -> None:
        """get_pr_review_data() maps an unreachable GitHub to None, not an empty history."""
        from sova.work.verdict import UNRESOLVED_KEY, clear_verdict_cache, resolve_sova_verdict

        clear_verdict_cache()

        async def _unavailable(pr_numbers, *, repo, github_user=""):
            return dict.fromkeys(pr_numbers)

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", _unavailable)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter)
        assert result[UNRESOLVED_KEY] is True
        assert result["address_cycles"] == 0

    @pytest.mark.asyncio
    async def test_truncated_history_fails_closed(self, monkeypatch) -> None:
        """A last-30 window that missed older reviews must not report an undercount."""
        from sova.git.pr import PRReviewData
        from sova.work.verdict import (
            TRUNCATED_KEY,
            UNRESOLVED_KEY,
            clear_verdict_cache,
            resolve_sova_verdict,
        )

        clear_verdict_cache()

        async def _truncated(pr_numbers, *, repo, github_user=""):
            return {
                pr_numbers[0]: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": "COMMENT",
                            "body": "<!-- sova-addressed: sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "bot",
                        }
                    ],
                    review_history_truncated=True,
                )
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", _truncated)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        result = await resolve_sova_verdict("42", pr_number=1, adapter=adapter, use_cache=False)
        assert result[UNRESOLVED_KEY] is True
        assert result[TRUNCATED_KEY] is True

    @pytest.mark.asyncio
    async def test_unresolved_verdict_is_not_cached(self, monkeypatch) -> None:
        """A non-answer must not occupy the cache for the negative TTL."""
        from sova.git.pr import PRReviewData
        from sova.work.verdict import clear_verdict_cache, resolve_sova_verdict

        clear_verdict_cache()
        calls = 0

        async def _flaky(pr_numbers, *, repo, github_user=""):
            nonlocal calls
            calls += 1
            if calls == 1:
                return dict.fromkeys(pr_numbers)
            return {
                pr_numbers[0]: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": "COMMENTED",
                            "body": "<!-- sova-addressed: sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "bot",
                        }
                    ],
                )
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", _flaky)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        await resolve_sova_verdict("42", pr_number=77, adapter=adapter)
        second = await resolve_sova_verdict("42", pr_number=77, adapter=adapter)

        assert calls == 2
        assert second["address_cycles"] == 1

    @pytest.mark.asyncio
    async def test_prewarm_resolves_many_prs_in_one_call(self, monkeypatch) -> None:
        from sova.git.pr import PRReviewData
        from sova.work.verdict import clear_verdict_cache, fetch_sova_verdicts

        clear_verdict_cache()
        seen: list[list[int]] = []

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            seen.append(list(pr_numbers))
            return {
                n: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": "CHANGES_REQUESTED",
                            "body": "<!-- sova-review: revise sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "bot",
                        }
                    ],
                )
                for n in pr_numbers
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        monkeypatch.setattr(
            "sova.work.verdict.build_verdict_adapter",
            lambda project_dir, *, config=None: MagicMock(repo="owner/repo", github_user="bot"),
        )

        verdicts = await fetch_sova_verdicts(
            {"1": {"number": 11}, "2": {"number": 12}},
            unlinked_prs=[{"number": 13}],
        )

        assert seen == [[11, 12, 13]]
        assert verdicts["1"]["verdict"] == "revise"
        assert verdicts["pr:13"]["verdict"] == "revise"

    @pytest.mark.asyncio
    async def test_cache_hit_skips_refetch(self, monkeypatch) -> None:
        from sova.git.pr import PRReviewData
        from sova.work.verdict import clear_verdict_cache, resolve_sova_verdict

        clear_verdict_cache()
        calls = 0

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            nonlocal calls
            calls += 1
            return {
                pr_numbers[0]: PRReviewData(thread_total=0, thread_resolved=0, head_sha="abc1234", review_history=[])
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        first = await resolve_sova_verdict("42", pr_number=50, adapter=adapter)
        second = await resolve_sova_verdict("42", pr_number=50, adapter=adapter)
        assert first == second
        assert calls == 1

    @pytest.mark.asyncio
    async def test_same_pr_number_in_two_projects_does_not_share_verdict(self, monkeypatch, tmp_path: Path) -> None:
        """The verdict cache must not let one project answer for another's PR number."""
        from sova.git.pr import PRReviewData
        from sova.work.verdict import clear_verdict_cache, resolve_sova_verdict

        clear_verdict_cache()
        repo_verdicts = {"org/project-a": "approve", "org/project-b": "revise"}

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            verdict = repo_verdicts[repo]
            state = "APPROVED" if verdict == "approve" else "CHANGES_REQUESTED"
            return {
                pr_numbers[0]: PRReviewData(
                    thread_total=0,
                    thread_resolved=0,
                    head_sha="abc1234",
                    review_history=[
                        {
                            "state": state,
                            "body": f"<!-- sova-review: {verdict} sha=abc1234 -->",
                            "submitted_at": "2026-01-01T00:00:00Z",
                            "author": "bot",
                        }
                    ],
                )
            }

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter_a = MagicMock(repo="org/project-a", github_user="bot")
        adapter_b = MagicMock(repo="org/project-b", github_user="bot")

        a = await resolve_sova_verdict("10", pr_number=42, project_dir=tmp_path / "project-a", adapter=adapter_a)
        b = await resolve_sova_verdict("10", pr_number=42, project_dir=tmp_path / "project-b", adapter=adapter_b)

        assert a["verdict"] == "approve"
        assert b["verdict"] == "revise"

    @pytest.mark.asyncio
    async def test_invalidate_verdict_forces_a_fresh_fetch(self, monkeypatch) -> None:
        from sova.work.verdict import clear_verdict_cache, invalidate_verdict, resolve_sova_verdict

        clear_verdict_cache()
        calls = 0

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            nonlocal calls
            calls += 1
            return {pr_numbers[0]: None}

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="bot")

        await resolve_sova_verdict("42", pr_number=60, adapter=adapter)
        invalidate_verdict(None, 60)
        await resolve_sova_verdict("42", pr_number=60, adapter=adapter)
        assert calls == 2

    def test_invalidate_verdict_is_a_noop_without_a_cache_entry(self) -> None:
        from sova.work.verdict import (
            _cache_get,
            _cache_put,
            clear_verdict_cache,
            invalidate_verdict,
        )

        clear_verdict_cache()
        _cache_put(None, 60, {"has_sova_review": True, "verdict": "approve"})

        invalidate_verdict(None, 9999)

        assert _cache_get(None, 60) == {"has_sova_review": True, "verdict": "approve"}
        clear_verdict_cache()

    def test_invalidate_verdict_is_a_noop_when_pr_number_is_none(self) -> None:
        from sova.work.verdict import (
            _cache_get,
            _cache_put,
            clear_verdict_cache,
            invalidate_verdict,
        )

        clear_verdict_cache()
        _cache_put(None, 60, {"has_sova_review": True, "verdict": "approve"})

        invalidate_verdict(None, None)

        assert _cache_get(None, 60) == {"has_sova_review": True, "verdict": "approve"}
        clear_verdict_cache()


class TestPrewarmVerdictCache:
    """_prewarm_verdict_cache() must not seed the cache from an unfiltered parse."""

    @pytest.mark.asyncio
    async def test_no_login_to_trust_skips_prewarm_entirely(self, monkeypatch) -> None:
        from sova.work.verdict import _cache_get, _prewarm_verdict_cache, clear_verdict_cache

        clear_verdict_cache()

        async def _no_active_user() -> str | None:
            return None

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            raise AssertionError("must not fetch review history without a trusted login")

        monkeypatch.setattr("sova.work.verdict.get_active_gh_user", _no_active_user)
        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)
        adapter = MagicMock(repo="owner/repo", github_user="")

        await _prewarm_verdict_cache([1, 2], project_dir=None, adapter=adapter)

        assert _cache_get(None, 1) is None
        assert _cache_get(None, 2) is None


class TestFetchSovaVerdictsBatch:
    """fetch_sova_verdicts() batches resolve_sova_verdict() across issues and unlinked PRs."""

    @pytest.mark.asyncio
    async def test_linked_and_unlinked_prs_both_resolve(self, monkeypatch) -> None:
        from sova.work.verdict import fetch_sova_verdicts

        monkeypatch.setattr("sova.work.verdict.load_config", MagicMock(return_value=MagicMock()))
        monkeypatch.setattr(
            "sova.adapters.create_adapter",
            MagicMock(return_value=MagicMock(repo="owner/repo", github_user="bot")),
        )

        async def fake_get_pr_review_data(pr_numbers, *, repo, github_user=""):
            return {pr_numbers[0]: None}

        monkeypatch.setattr("sova.git.pr.get_pr_review_data", fake_get_pr_review_data)

        result = await fetch_sova_verdicts({"42": {"number": 100}}, unlinked_prs=[{"number": 200}])

        assert result["42"]["has_sova_review"] is False
        assert result["pr:200"]["has_sova_review"] is False

    @pytest.mark.asyncio
    async def test_unlinked_pr_without_number_is_skipped(self) -> None:
        from sova.work.verdict import fetch_sova_verdicts

        result = await fetch_sova_verdicts({}, unlinked_prs=[{"number": None}])
        assert result == {}

    @pytest.mark.asyncio
    async def test_adapter_build_failure_still_resolves_to_no_review(self, monkeypatch) -> None:
        """When adapter construction fails, every verdict fails open rather than raising."""
        from sova.work.verdict import fetch_sova_verdicts

        def _boom(_cfg):
            raise RuntimeError("adapter broken")

        monkeypatch.setattr("sova.adapters.create_adapter", _boom)

        result = await fetch_sova_verdicts({"42": {"number": 100}})
        assert result["42"]["has_sova_review"] is False

    @pytest.mark.asyncio
    async def test_resolve_sova_verdict_exception_does_not_abort_the_batch(self, monkeypatch) -> None:
        from sova.work import verdict as work_verdict
        from sova.work.verdict import fetch_sova_verdicts

        calls: list[tuple] = []

        async def _boom(*args, **kwargs):
            calls.append(args)
            raise RuntimeError("boom")

        monkeypatch.setattr(work_verdict, "resolve_sova_verdict", _boom)

        result = await fetch_sova_verdicts({"42": {"number": 100}})
        assert calls, "the patched resolve_sova_verdict was never called"
        assert result["42"]["has_sova_review"] is False


class TestGetWorkItemsConfigLoadFailure:
    @pytest.mark.asyncio
    async def test_config_load_failure_logs_warning(self, monkeypatch, tmp_path) -> None:
        """Config load failure should log a warning, not silently swallow."""
        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=None),
        )

        def _boom(_path):
            raise RuntimeError("config broken")

        monkeypatch.setattr("sova.dashboard.services.work_item_service.load_config", _boom)
        monkeypatch.setattr("sova.work.verdict.load_config", _boom)

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            result = await get_work_items(project_dir=tmp_path)
            mock_log.warning.assert_called_once()
            assert "config_load_failed" in str(mock_log.warning.call_args)

        assert result["items"] == []


class TestFetchAllSourcesProjectDir:
    """_fetch_all_sources() must thread project_dir into every per-project data source."""

    @pytest.mark.asyncio()
    async def test_safe_prs_passes_project_dir(self, tmp_path) -> None:
        """Regression: safe_prs() used to call list_open_prs_with_state() with no
        project_dir, so it fell back to the request context or Path.cwd() instead of
        the explicit project_dir already in scope, letting a multi-project poll mix
        another project's PRs into this one's verdicts and integration gates."""
        from sova.dashboard.services.work_item_service import _fetch_all_sources

        with (
            patch(
                "sova.dashboard.services.queue_service.get_priority_queue",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=[],
            ) as mock_prs,
            patch(
                "sova.runs.lifecycle.get_unified_agents",
                new_callable=AsyncMock,
                return_value={"agents": [], "completed": []},
            ),
            patch(
                "sova.runs.handoff_store.get_all_handoffs",
                return_value=[],
            ),
            patch("sova.runs.pool.get_default_project_dir", return_value=None),
        ):
            await _fetch_all_sources(project_dir=tmp_path, slug=None)

        mock_prs.assert_awaited_once_with(tmp_path, raise_on_error=True, default_project_dir=None)


class TestBuildPrFactsMergeState:
    """build_pr_facts() reads merge_state from pr_data (#1109)."""

    def test_merge_state_is_read_from_pr_data(self) -> None:
        from sova.work.state import build_pr_facts

        facts = build_pr_facts(
            {"state": "OPEN", "ci_status": "none", "mergeable": "MERGEABLE", "merge_state": "BEHIND"},
            None,
            external_reviews_enabled=False,
        )
        assert facts.merge_state == "BEHIND"

    def test_missing_merge_state_degrades_to_empty(self) -> None:
        """A pr_data dict cached before this field existed must not raise; it
        falls back to the older mergeable field via _github_will_merge()."""
        from sova.work.state import build_pr_facts

        facts = build_pr_facts(
            {"state": "OPEN", "ci_status": "passed", "mergeable": "MERGEABLE"},
            None,
            external_reviews_enabled=False,
        )
        assert facts.merge_state == ""

    def test_unresolved_verdict_sets_review_history_unresolved(self) -> None:
        """A verdict dict carrying UNRESOLVED_KEY (GitHub unreachable) must flow
        through to PRFacts so resolve_next_action() can fail closed on it."""
        from sova.work.state import build_pr_facts
        from sova.work.verdict import UNRESOLVED_KEY

        facts = build_pr_facts(
            {"state": "OPEN", "ci_status": "passed", "mergeable": "MERGEABLE"},
            {"has_sova_review": False, "address_cycles": 0, UNRESOLVED_KEY: True},
            external_reviews_enabled=False,
        )
        assert facts.review_history_unresolved is True
        assert facts.review_history_truncated is False

    def test_truncated_verdict_sets_review_history_truncated(self) -> None:
        from sova.work.state import build_pr_facts
        from sova.work.verdict import TRUNCATED_KEY, UNRESOLVED_KEY

        facts = build_pr_facts(
            {"state": "OPEN", "ci_status": "passed", "mergeable": "MERGEABLE"},
            {"has_sova_review": False, "address_cycles": 0, UNRESOLVED_KEY: True, TRUNCATED_KEY: True},
            external_reviews_enabled=False,
        )
        assert facts.review_history_truncated is True

    def test_resolved_verdict_leaves_review_history_unresolved_false(self) -> None:
        from sova.work.state import build_pr_facts

        facts = build_pr_facts(
            {"state": "OPEN", "ci_status": "passed", "mergeable": "MERGEABLE"},
            {"has_sova_review": True, "verdict": "approve", "address_cycles": 1},
            external_reviews_enabled=False,
        )
        assert facts.review_history_unresolved is False


class TestAwaitingBotRereview:
    """A superseded bot CHANGES_REQUESTED with resolved threads waits for the bot, never offering Integrate (#1358)."""

    _PR = {
        "number": 100,
        "title": "Some PR",
        "url": "https://github.com/example/repo/pull/100",
        "state": "OPEN",
        "is_draft": False,
        "mergeable": "MERGEABLE",
        "merge_state": "CLEAN",
        "ci_status": "passed",
        "head_sha": "sha-head",
        "thread_total": 2,
        "thread_resolved": 2,
    }
    _VERDICT = {"has_sova_review": True, "verdict": "approve", "review_head_sha": "sha-head", "address_cycles": 1}

    def _item(self, computed_state: str) -> dict:
        pr = {**self._PR, "computed_state": computed_state}
        return _build_pr_item(
            pr, running=None, handoff=None, issue_num="42", sova_verdict=self._VERDICT, max_address_cycles=3
        )

    def test_card_offers_no_integrate_and_explains_the_wait(self) -> None:
        item = self._item("awaiting_bot_rereview")
        assert item["state"] == "pr_awaiting_bot_rereview"
        assert item["primary_action"] is None
        assert [a["id"] for a in item["secondary_actions"]] == ["review_pr", "address_pr"]
        assert work_stage(item["state"]) == WorkStage.REVIEW

    def test_reason_chain_names_the_stale_bot_review(self) -> None:
        from sova.work.state import build_pr_facts

        pr = {**self._PR, "computed_state": "awaiting_bot_rereview"}
        facts = build_pr_facts(pr, self._VERDICT, external_reviews_enabled=True, max_address_cycles=3)
        resolution = resolve_next_action(facts)
        assert resolution.reason_chain[-1] == "bot_rereview_pending"
        assert "re-review" in describe_reason_chain(resolution.reason_chain, facts)[-1]
        assert resolution.merge_blockers

    def test_state_label_and_color_for_awaiting_bot_rereview(self) -> None:
        from sova.work.state import state_color, state_label

        assert state_label("pr_awaiting_bot_rereview") == "Awaiting Bot Re-review"
        assert state_color("pr_awaiting_bot_rereview") == "blue"
        assert state_label("awaiting_bot_rereview") == "Awaiting Bot Re-review"

    def test_get_actions_awaiting_bot_rereview_has_no_integrate(self) -> None:
        primary, secondary = get_actions(WorkItemState.PR_AWAITING_BOT_REREVIEW, issue_number="42", pr_number=100)
        assert primary is None
        assert "integrate" not in [a["id"] for a in secondary]

    def test_unmet_merge_conditions_names_the_stale_bot_review(self) -> None:
        blockers = resolve_next_action(_facts(bot_rereview_pending=True)).merge_blockers
        assert blockers == ("A bot's change request on an older commit still stands until the bot re-reviews.",)

    @pytest.mark.parametrize(
        ("pending", "fragment"),
        [
            pytest.param(True, "waiting for the bot to re-review", id="pending"),
            pytest.param(False, "no stale bot change request", id="not-pending"),
        ],
    )
    def test_fact_bot_rereview_pending_sentence(self, pending: bool, fragment: str) -> None:
        sentences = describe_reason_chain(("bot_rereview_pending",), _facts(bot_rereview_pending=pending))
        assert len(sentences) == 1
        assert fragment in sentences[0]

    def test_dependency_graph_maps_awaiting_bot_rereview_to_awaiting_review(self) -> None:
        from sova.dashboard.routers.dependencies import _PR_STATE_ACTIONS, _PR_STATE_MAP
        from sova.work.pr_state import ComputedPRState

        pr_state = _PR_STATE_MAP[ComputedPRState.AWAITING_BOT_REREVIEW]
        assert pr_state == "awaiting_review"
        assert all(a.get("id") != "integrate-pr" for a in _PR_STATE_ACTIONS.get(pr_state, []))

    def test_pass_through_consumers_label_awaiting_bot_rereview(self) -> None:
        """The fan-out consumers carry the raw token and label it via state_label(), never an approved fallback."""
        from sova.dashboard.services.work_board_service import _pr_summary
        from sova.dashboard.services.work_item_service import _format_pr_details
        from sova.supervisor.pr_monitor import _NEEDS_USER_STATES, _NOTIFY_STATES

        details = _format_pr_details({"number": 100, "computed_state": "awaiting_bot_rereview"})
        assert (details["state_label"], details["state_color"]) == ("Awaiting Bot Re-review", "blue")
        summary = _pr_summary({"pr_number": 100, "pr_details": details})
        assert summary is not None
        assert (summary["state"], summary["state_label"]) == ("awaiting_bot_rereview", "Awaiting Bot Re-review")
        assert "awaiting_bot_rereview" not in _NOTIFY_STATES
        assert "awaiting_bot_rereview" not in _NEEDS_USER_STATES

    def test_exhausted_budget_card_offers_no_integrate(self) -> None:
        """An over-budget PR would route to Integrate, which /integrate-pr refuses while the bot review stands."""
        verdict = {**self._VERDICT, "address_cycles": 3}
        pr = {**self._PR, "computed_state": "awaiting_bot_rereview"}
        item = _build_pr_item(
            pr, running=None, handoff=None, issue_num="42", sova_verdict=verdict, max_address_cycles=3
        )
        assert item["state"] == "pr_awaiting_bot_rereview"
        assert item["primary_action"] is None
        assert "integrate" not in [a["id"] for a in item["secondary_actions"]]

    def test_review_addressed_card_drops_secondary_integrate(self) -> None:
        """Right after an address cycle the PR resolves to PR_REVIEW_ADDRESSED, whose secondaries include
        Integrate: it is dropped while the stale bot review stands, and kept once the bot re-reviews."""
        verdict = {"has_sova_review": True, "verdict": "addressed", "review_head_sha": "sha-old", "address_cycles": 1}
        pending = {**self._PR, "computed_state": "awaiting_bot_rereview"}
        item = _build_pr_item(
            pending, running=None, handoff=None, issue_num="42", sova_verdict=verdict, max_address_cycles=3
        )
        assert item["state"] == "pr_review_addressed"
        assert item["primary_action"]["id"] == "review_pr"
        assert "integrate" not in [a["id"] for a in item["secondary_actions"]]

        cleared = {**self._PR, "computed_state": "awaiting_review"}
        item = _build_pr_item(
            cleared, running=None, handoff=None, issue_num="42", sova_verdict=verdict, max_address_cycles=3
        )
        assert "integrate" in [a["id"] for a in item["secondary_actions"]]

    def test_awaiting_bot_rereview_sorts_with_awaiting_review(self) -> None:
        """A waiting state: it stays in sort_items()' default bucket alongside PR_AWAITING_REVIEW."""
        from sova.work.state import _STATE_SORT_ORDER

        assert WorkItemState.PR_AWAITING_BOT_REREVIEW not in _STATE_SORT_ORDER
        items = [
            {"state": WorkItemState.PR_AWAITING_BOT_REREVIEW.value, "priority": 1},
            {"state": WorkItemState.PR_READY_TO_MERGE.value, "priority": 1},
            {"state": WorkItemState.PR_AWAITING_REVIEW.value, "priority": 0},
        ]
        sort_items(items)
        assert [i["state"] for i in items] == ["pr_ready_to_merge", "pr_awaiting_review", "pr_awaiting_bot_rereview"]

    def test_planner_passes_awaiting_bot_rereview_through_as_text(self) -> None:
        """The planner only prints computed_state into its prompt table; it keys no bucket on it."""
        import inspect

        from sova.supervisor import planner

        source = inspect.getsource(planner)
        assert "ComputedPRState" not in source
        assert "approved_ci_green" not in source

    def test_bot_rereview_to_approved_reaches_ready_to_merge(self) -> None:
        item = self._item("approved_ci_green")
        assert item["state"] == "pr_ready_to_merge"
        assert item["primary_action"]["id"] == "integrate"


class TestReviewBudgetExhaustedIntegrate:
    """An over-budget PR must offer Integrate unconditionally, with no confirmation."""

    def test_exhausted_state_primary_integrate_carries_no_blockers(self) -> None:
        """PR_REVIEW_EXHAUSTED hands the decision to the human via the primary Integrate:
        a standing revise verdict is exactly why the budget ran out, so listing it as a
        merge blocker would re-prompt on the one action left. Driven end-to-end through
        resolve_next_action() and _build_pr_item() rather than a hand-built Resolution, so
        this actually fails if a ladder change stops reaching PR_REVIEW_EXHAUSTED here."""
        facts = _facts(
            sova_verdict="revise",
            sova_verdict_addressed=False,
            address_cycles=3,
            max_address_cycles=3,
        )
        resolution = resolve_next_action(facts)
        assert resolution.state == WorkItemState.PR_REVIEW_EXHAUSTED
        assert resolution.action_id == "integrate"

        pr = {
            "number": 100,
            "title": "Some PR",
            "url": "https://github.com/example/repo/pull/100",
            "state": "OPEN",
            "is_draft": False,
            "mergeable": "MERGEABLE",
            "merge_state": "CLEAN",
            "ci_status": "passed",
            "head_sha": "sha-head",
        }
        sova_verdict = {
            "has_sova_review": True,
            "verdict": "revise",
            "review_head_sha": "sha-head",
            "address_cycles": 3,
        }
        item = _build_pr_item(
            pr, running=None, handoff=None, issue_num="42", sova_verdict=sova_verdict, max_address_cycles=3
        )

        assert item["state"] == "pr_review_exhausted"
        assert item["primary_action"]["id"] == "integrate"
        assert "merge_blockers" not in item["primary_action"]
        assert all(a["id"] != "integrate" for a in item["secondary_actions"])


class TestApiHealth:
    """Tests for the api_health field in get_work_items response."""

    @pytest.mark.asyncio
    async def test_api_health_rate_limited(self, monkeypatch, tmp_path) -> None:
        """When GitHub quota tracker reports limited, api_health reflects it."""
        from sova.supervisor.github_quota import GitHubQuotaStatus

        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        monkeypatch.setattr(
            "sova.supervisor.github_quota.get_github_quota_status",
            lambda _user: GitHubQuotaStatus(
                is_limited=True, last_hit_at=100.0, hits_in_window=5, cooldown_remaining_seconds=120.0
            ),
        )

        result = await get_work_items(project_dir=tmp_path)
        assert result["api_health"]["status"] == "rate_limited"
        assert result["api_health"]["cooldown_seconds"] == 120
        assert result["api_health"]["hits"] == 5

    @pytest.mark.asyncio
    async def test_api_health_ok_when_not_limited(self, monkeypatch, tmp_path) -> None:
        """When GitHub quota tracker reports OK, api_health is ok."""
        from sova.supervisor.github_quota import GitHubQuotaStatus

        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        monkeypatch.setattr(
            "sova.supervisor.github_quota.get_github_quota_status",
            lambda _user: GitHubQuotaStatus(
                is_limited=False, last_hit_at=None, hits_in_window=0, cooldown_remaining_seconds=0.0
            ),
        )

        result = await get_work_items(project_dir=tmp_path)
        assert result["api_health"]["status"] == "ok"

    @pytest.mark.asyncio
    async def test_api_health_unreachable(self, monkeypatch, tmp_path) -> None:
        """When the network is down, api_health reports unreachable."""
        from sova.supervisor.network_health import ConnectivityStatus

        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        monkeypatch.setattr(
            "sova.supervisor.network_health.get_connectivity_status",
            lambda: ConnectivityStatus(
                is_down=True,
                down_for_seconds=90.0,
                healthy_for_seconds=0.0,
                consecutive_failures=2,
                last_source="probe",
            ),
        )

        result = await get_work_items(project_dir=tmp_path)
        assert result["api_health"]["status"] == "unreachable"
        assert result["api_health"]["down_seconds"] == 90

    @pytest.mark.asyncio
    async def test_api_health_unreachable_supersedes_rate_limited(self, monkeypatch, tmp_path) -> None:
        """An outage outranks a throttle: the cooldown is not the operator's problem."""
        from sova.supervisor.github_quota import GitHubQuotaStatus
        from sova.supervisor.network_health import ConnectivityStatus

        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        monkeypatch.setattr(
            "sova.supervisor.github_quota.get_github_quota_status",
            lambda _user: GitHubQuotaStatus(
                is_limited=True, last_hit_at=100.0, hits_in_window=5, cooldown_remaining_seconds=120.0
            ),
        )
        monkeypatch.setattr(
            "sova.supervisor.network_health.get_connectivity_status",
            lambda: ConnectivityStatus(
                is_down=True,
                down_for_seconds=30.0,
                healthy_for_seconds=0.0,
                consecutive_failures=3,
                last_source="github",
            ),
        )

        result = await get_work_items(project_dir=tmp_path)
        assert result["api_health"]["status"] == "unreachable"

    @pytest.mark.asyncio
    async def test_api_health_exception_contained(self, monkeypatch, tmp_path) -> None:
        """If quota status throws, api_health falls back to ok."""
        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )

        def _raise_on_import(*args, **kwargs):
            raise ImportError("no module")

        monkeypatch.setattr(
            "sova.supervisor.github_quota.get_github_quota_status",
            _raise_on_import,
        )

        result = await get_work_items(project_dir=tmp_path)
        assert result["api_health"]["status"] == "ok"


class TestJiraDisplayName:
    """Tests for jira_display_name config field and API exposure."""

    def test_task_source_config_accepts_jira_display_name(self) -> None:
        from sova.config.models import TaskSourceConfig

        cfg = TaskSourceConfig(jira_display_name="Damian Sova")
        assert cfg.jira_display_name == "Damian Sova"

    def test_task_source_config_defaults_empty(self) -> None:
        from sova.config.models import TaskSourceConfig

        cfg = TaskSourceConfig()
        assert cfg.jira_display_name == ""

    def test_settings_meta_registered(self) -> None:
        from sova.config.settings_meta import get_meta

        meta = get_meta("task_source.jira_display_name")
        assert meta is not None
        assert meta.group == "task_source"
        assert "JIRA display name" in meta.label

    @pytest.mark.asyncio
    async def test_get_work_items_returns_jira_display_name(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        mock_cfg = MagicMock()
        mock_cfg.external_reviews.enabled = False
        mock_cfg.github_user = "dsova06"
        mock_cfg.task_source.jira_display_name = "Damian Sova"
        monkeypatch.setattr("sova.dashboard.services.work_item_service.load_config", lambda _path: mock_cfg)
        monkeypatch.setattr("sova.work.verdict.load_config", lambda _path: mock_cfg)

        result = await get_work_items(project_dir=tmp_path)
        assert result["jira_display_name"] == "Damian Sova"
        assert result["github_user"] == "dsova06"

    @pytest.mark.asyncio
    async def test_get_work_items_empty_when_config_fails(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(
            "sova.dashboard.services.work_item_service._fetch_all_sources",
            AsyncMock(return_value=([], [], [], {"agents": [], "completed": []})),
        )
        monkeypatch.setattr(
            "sova.runs.pool.get_project_agents",
            MagicMock(return_value=MagicMock(max_concurrent=3)),
        )
        failing_load = MagicMock(side_effect=RuntimeError("config broken"))
        monkeypatch.setattr("sova.dashboard.services.work_item_service.load_config", failing_load)
        monkeypatch.setattr("sova.work.verdict.load_config", failing_load)

        result = await get_work_items(project_dir=tmp_path)
        assert result["jira_display_name"] == ""


# ---------------------------------------------------------------------------
# Suitability on work items and the ranked next-task list
# ---------------------------------------------------------------------------


def _known(graph: DependencyGraph):
    """A graph as ``work_item_service`` remembers a finished build."""
    from sova.dashboard.services.work_item_service import _KnownGraph

    return _KnownGraph(graph=graph, built_at=time.monotonic(), digest="")


def _graph_task(
    issue: int,
    *,
    labels: list[str] | None = None,
    state: TaskState = TaskState.RESEARCHED,
    body: str = "",
    milestone: str = "",
    ready: bool = True,
) -> Task:
    from sova.adapters.priority import Priority

    all_labels = list(labels or [])
    if ready:
        all_labels.append("agent:ready")
    return Task(
        id=str(issue),
        title=f"Issue #{issue}",
        body=body,
        state=state,
        labels=all_labels,
        milestone=milestone,
        url=f"https://github.com/o/r/issues/{issue}",
        priority=Priority.from_labels(all_labels),
    )


def _queue_entry(issue: str, labels: list[str] | None = None, state: str = "researched") -> dict:
    return {"issue": issue, "title": f"Issue {issue}", "state": state, "labels": labels or [], "priority": 0}


class TestWorkItemSuitability:
    """Every task work item carries a suitability object classified from the cached graph."""

    @pytest.fixture
    def _sources(self):
        with (
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new_callable=AsyncMock,
            ) as mock_fetch,
            patch(
                "sova.dashboard.services.work_item_service.fetch_sova_verdicts",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch("sova.runs.pool.get_project_agents", return_value=MagicMock(max_concurrent=3)),
        ):
            yield mock_fetch

    @staticmethod
    def _suitability(result: dict, issue: str) -> dict | None:
        return next(i for i in result["items"] if i["issue_number"] == issue)["suitability"]

    @pytest.mark.asyncio
    async def test_mode_matches_the_graph_node(self, _sources, _no_real_dependency_graph) -> None:
        tasks = [
            _graph_task(1, state=TaskState.BACKLOG, ready=False),
            _graph_task(2, body="## Dependencies\n- #1\n"),
            _graph_task(3),
            _graph_task(4, labels=["agent:human-only"]),
            _graph_task(5, ready=False),
        ]
        graph = DependencyGraph(tasks)
        _no_real_dependency_graph.return_value = graph
        _sources.return_value = (
            [_queue_entry(str(t.id), list(t.labels)) for t in tasks],
            [],
            [],
            {"agents": [], "completed": []},
        )

        result = await get_work_items()

        nodes = {n["id"]: n["suitability"] for n in graph.to_dict()["nodes"]}
        for issue_id, node in nodes.items():
            item = self._suitability(result, str(issue_id))
            assert item == {"mode": node["mode"], "reasons": node["reasons"], "blocked_by": node["blocked_by"]}
        assert self._suitability(result, "3")["mode"] == "autonomous"
        assert self._suitability(result, "2")["blocked_by"] == [1]

    @pytest.mark.asyncio
    async def test_suitability_has_exactly_three_fields(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(3)])
        _sources.return_value = ([_queue_entry("3", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert set(self._suitability(result, "3")) == {"mode", "reasons", "blocked_by"}

    @pytest.mark.asyncio
    async def test_a_blocked_issue_also_carries_what_its_labels_alone_say(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        labels = ["agent:interactive-recommended"]
        waiting = Task(id="2", title="t", labels=labels, body="## Dependencies\n- #1\n")
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1), waiting])
        _sources.return_value = ([_queue_entry("2", labels)], [], [], {"agents": [], "completed": []})

        [item] = (await get_work_items())["items"]

        assert item["suitability"]["mode"] == "blocked"
        assert item["label_suitability"] == {
            "mode": "interactive",
            "reasons": [{"source": "label", "value": "agent:interactive-recommended"}],
            "blocked_by": [],
        }
        assert item["lane"] == "interactive"

    @pytest.mark.asyncio
    async def test_the_queues_human_only_state_gives_an_issue_the_graph_lacks_its_lane(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        entry = {**_queue_entry("9", []), "state": "human_only"}
        _sources.return_value = ([entry], [], [], {"agents": [], "completed": []})

        [item] = (await get_work_items())["items"]

        assert (item["state"], item["lane"]) == ("human_only", "human")

    @pytest.mark.asyncio
    async def test_graph_task_wins_over_stale_queue_labels(self, _sources, _no_real_dependency_graph) -> None:
        """The queue cache (120s) and graph cache (180s) can disagree; the graph's own Task decides."""
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(3, labels=["agent:human-only"])])
        _sources.return_value = ([_queue_entry("3", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "3")["mode"] == "human"

    @pytest.mark.asyncio
    async def test_issue_absent_from_the_graph_is_blocked_never_autonomous(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        _sources.return_value = ([_queue_entry("9", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "9") == {
            "mode": "blocked",
            "reasons": [{"source": "graph", "value": "missing"}],
            "blocked_by": [],
        }

    @pytest.mark.asyncio
    async def test_issue_written_with_a_hash_and_absent_from_the_graph_is_missing(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        """ "#9" names an issue, so a graph that lacks it has a gap; it is not a non-numeric id."""
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        _sources.return_value = ([_queue_entry("#9", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "#9")["reasons"] == [{"source": "graph", "value": "missing"}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("label", "mode", "reason"),
        [
            ("type: epic", "epic", {"source": "label", "value": "type: epic"}),
            ("agent:human-only", "human", {"source": "label", "value": "agent:human-only"}),
            ("agent:on-hold", "blocked", {"source": "label", "value": "agent:on-hold"}),
        ],
    )
    async def test_a_label_driven_mode_keeps_its_own_reason_for_an_issue_absent_from_the_graph(
        self, _sources, _no_real_dependency_graph, label, mode, reason
    ) -> None:
        """Only the classifier's own graph-gap reason is refined to `missing`; a label reason is never touched."""
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        _sources.return_value = ([_queue_entry("9", [label])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "9")["mode"] == mode
        assert self._suitability(result, "9")["reasons"] == [reason]

    @pytest.mark.asyncio
    async def test_no_graph_at_all_is_unavailable_not_missing(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")
        _sources.return_value = ([_queue_entry("9", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "9")["reasons"] == [{"source": "graph", "value": "unavailable"}]

    @pytest.mark.asyncio
    async def test_non_numeric_issue_id_is_blocked_with_the_graph_unavailable_reason(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        _sources.return_value = ([_queue_entry("PROJ-7", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "PROJ-7")["mode"] == "blocked"
        assert self._suitability(result, "PROJ-7")["reasons"] == [{"source": "graph", "value": "unavailable"}]

    @pytest.mark.parametrize(
        ("issue", "mode"),
        [("3", "autonomous"), ("#3", "autonomous"), ("\u00b3", "blocked")],
    )
    def test_a_digit_int_rejects_classifies_instead_of_raising(self, issue: str, mode: str) -> None:
        """`str.isdigit()` is True for a superscript three, which `int()` raises on; it must classify, not fail."""
        graph = DependencyGraph([_graph_task(3)])

        assert _classify_queue_item(_queue_entry(issue, ["agent:ready"]), graph)["mode"] == mode

    @pytest.mark.asyncio
    async def test_graph_failure_degrades_to_blocked_and_logs(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")
        _sources.return_value = (
            [_queue_entry("3", ["agent:ready"]), _queue_entry("4", ["agent:human-only"])],
            [],
            [],
            {"agents": [], "completed": []},
        )

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            result = await get_work_items()

        assert self._suitability(result, "3")["mode"] == "blocked"
        # Label-driven modes still take precedence over the missing graph.
        assert self._suitability(result, "4")["mode"] == "human"
        assert any("graph_failed" in str(call) for call in mock_log.warning.call_args_list)

    @pytest.mark.asyncio
    async def test_standalone_pr_item_has_a_null_suitability(self, _sources) -> None:
        pr = {"number": 7, "title": "Fix", "state": "OPEN", "computed_state": "awaiting_review", "labels": []}
        _sources.return_value = ([], [pr], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert result["items"][0]["suitability"] is None
        assert "suitability" in result["items"][0]

    def test_pr_builder_emits_the_suitability_key(self) -> None:
        pr = {"number": 7, "title": "Fix", "state": "OPEN", "computed_state": "awaiting_review", "labels": []}
        assert _build_pr_item(pr, None, None, None)["suitability"] is None

    def test_task_builder_defaults_to_no_suitability(self) -> None:
        item = _build_task_item(_queue_entry("42"), None, None, None)
        assert item["suitability"] is None

    def test_task_builder_passes_suitability_through(self) -> None:
        payload = {"mode": "autonomous", "reasons": [], "blocked_by": []}
        item = _build_task_item(_queue_entry("42"), None, None, None, suitability=payload)
        assert item["suitability"] == payload


def _traceback_length(exc: BaseException) -> int:
    length = 0
    tb = exc.__traceback__
    while tb is not None:
        length += 1
        tb = tb.tb_next
    return length


class TestBoundedGraphLoad:
    """The work-items poll waits only briefly for the graph and never repeats a failed full fetch."""

    @pytest.fixture(autouse=True)
    async def _cancel_builds_left_running(self):
        """A test whose fake build never finishes would leave the task to event-loop teardown."""
        yield
        await cancel_graph_builds()

    @pytest.fixture(autouse=True)
    def _short_waits(self):
        with patch("sova.dashboard.services.work_item_service._GRAPH_WAIT_SECONDS", 0.05):
            yield

    @pytest.mark.asyncio
    async def test_the_next_poll_after_a_slow_build_reuses_the_in_flight_build(self, _no_real_dependency_graph) -> None:
        release = asyncio.Event()
        graph = DependencyGraph([_graph_task(1)])

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return graph

        _no_real_dependency_graph.side_effect = slow_load

        assert await _load_graph_or_none(None) is None
        release.set()
        assert await _load_graph_or_none(None) is graph
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_concurrent_polls_share_one_build(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])

        async def load(project_dir, milestone=""):
            await asyncio.sleep(0.01)
            return graph

        _no_real_dependency_graph.side_effect = load

        results = await asyncio.gather(*(_load_graph_or_none(None) for _ in range(5)))

        assert results == [graph] * 5
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_builds_are_per_project(self, _no_real_dependency_graph, tmp_path: Path) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([])

        await _load_graph_or_none(tmp_path / "a")
        await _load_graph_or_none(tmp_path / "b")

        assert _no_real_dependency_graph.await_count == 2

    @pytest.mark.asyncio
    async def test_a_failed_build_is_not_repeated_within_the_backoff(self, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            assert await _load_graph_or_none(None) is None
            assert await _load_graph_or_none(None) is None
            assert await _load_graph_or_none(None) is None

        assert _no_real_dependency_graph.await_count == 1
        assert [c for c in mock_log.warning.call_args_list if "graph_failed" in str(c)]

    @pytest.mark.asyncio
    async def test_the_build_is_retried_once_the_backoff_has_passed(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.side_effect = [RuntimeError("tracker down"), graph]

        with patch("sova.dashboard.services.work_item_service._GRAPH_FAILURE_BACKOFF_SECONDS", 0.0):
            assert await _load_graph_or_none(None) is None
            assert await _load_graph_or_none(None) is graph

        assert _no_real_dependency_graph.await_count == 2

    @pytest.mark.asyncio
    async def test_a_successful_build_clears_the_recorded_failure(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        work_item_service._graph_failures[_graph_key(None)] = (0.0, RuntimeError("old"))  # long past any backoff
        _no_real_dependency_graph.return_value = DependencyGraph([])

        await _load_graph_or_none(None)

        assert _graph_key(None) not in work_item_service._graph_failures

    @pytest.mark.asyncio
    async def test_a_hung_build_is_capped_and_recorded_as_a_failure(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        async def hang(project_dir, milestone=""):
            await asyncio.Event().wait()

        _no_real_dependency_graph.side_effect = hang

        with patch("sova.dashboard.services.work_item_service._GRAPH_BUILD_TIMEOUT_SECONDS", 0.05):
            assert await _load_graph_or_none(None) is None
            await asyncio.sleep(0.1)

        assert _graph_key(None) in work_item_service._graph_failures
        assert _graph_key(None) not in work_item_service._graph_builds

    @pytest.mark.asyncio
    async def test_a_timeout_warns_once_per_window(self, _no_real_dependency_graph) -> None:
        release = asyncio.Event()

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return DependencyGraph([])

        _no_real_dependency_graph.side_effect = slow_load

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            await _load_graph_or_none(None)
            await _load_graph_or_none(None)
        release.set()
        await asyncio.sleep(0)

        assert len([c for c in mock_log.warning.call_args_list if "graph_timeout" in str(c)]) == 1

    @pytest.mark.asyncio
    async def test_work_items_render_blocked_while_the_graph_is_slow(self, _no_real_dependency_graph) -> None:
        release = asyncio.Event()

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return DependencyGraph([_graph_task(3)])

        _no_real_dependency_graph.side_effect = slow_load
        with (
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new_callable=AsyncMock,
                return_value=([_queue_entry("3", ["agent:ready"])], [], [], {"agents": [], "completed": []}),
            ),
            patch(
                "sova.dashboard.services.work_item_service.fetch_sova_verdicts",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch("sova.runs.pool.get_project_agents", return_value=MagicMock(max_concurrent=3)),
        ):
            result = await get_work_items()
            release.set()

        item = next(i for i in result["items"] if i["issue_number"] == "3")
        assert item["suitability"]["mode"] == "blocked"
        assert item["suitability"]["reasons"] == [{"source": "graph", "value": "unavailable"}]

    @pytest.mark.asyncio
    async def test_a_slow_rebuild_is_classified_from_the_previous_graph(self, _no_real_dependency_graph) -> None:
        """The cache expiring (or an agent spawn invalidating it) must not read as an outage for one poll."""
        from sova.dashboard.services import work_item_service

        first = DependencyGraph([_graph_task(1)])
        second = DependencyGraph([_graph_task(1), _graph_task(2)])
        release = asyncio.Event()
        builds = 0

        async def load(project_dir, milestone=""):
            nonlocal builds
            builds += 1
            if builds == 1:
                return first
            await release.wait()
            return second

        _no_real_dependency_graph.side_effect = load

        assert await _load_graph_or_none(None) is first
        with patch("sova.dashboard.services.work_item_service._GRAPH_WAIT_SECONDS", 30.0):
            # Not awaited at all: the previous graph answers well inside a wait that would otherwise run 30 s.
            assert await asyncio.wait_for(_load_graph_or_none(None), timeout=1.0) is first
        rebuild = work_item_service._graph_builds[_graph_key(None)]
        release.set()
        await rebuild
        assert await _load_graph_or_none(None) is second

    @pytest.mark.asyncio
    async def test_work_items_keep_their_mode_while_the_graph_rebuilds_slowly(self, _no_real_dependency_graph) -> None:
        release = asyncio.Event()
        builds = 0

        async def load(project_dir, milestone=""):
            nonlocal builds
            builds += 1
            if builds > 1:
                await release.wait()
            return DependencyGraph([_graph_task(3)])

        _no_real_dependency_graph.side_effect = load
        with (
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new_callable=AsyncMock,
                return_value=([_queue_entry("3", ["agent:ready"])], [], [], {"agents": [], "completed": []}),
            ),
            patch(
                "sova.dashboard.services.work_item_service.fetch_sova_verdicts",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch("sova.runs.pool.get_project_agents", return_value=MagicMock(max_concurrent=3)),
        ):
            warm = await get_work_items()
            slow = await get_work_items()
            release.set()

        modes = [next(i for i in r["items"] if i["issue_number"] == "3")["suitability"]["mode"] for r in (warm, slow)]
        assert modes == ["autonomous", "autonomous"]
        assert builds == 2

    @pytest.mark.asyncio
    async def test_a_failed_rebuild_keeps_the_previous_graph_and_says_it_is_old(
        self, _no_real_dependency_graph
    ) -> None:
        """One transient tracker error must not turn every card to blocked (the spec's stale-graph edge case)."""
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.side_effect = [graph, RuntimeError("tracker down")]

        assert await _load_graph_or_none(None) is graph
        assert work_item_service.graph_age_meta(None)["graph_refresh_failed"] is False
        assert await _load_graph_or_none(None) is graph  # answers while the rebuild runs
        await asyncio.gather(work_item_service._graph_builds[_graph_key(None)], return_exceptions=True)

        assert await _load_graph_or_none(None) is graph  # inside the backoff, still the previous graph
        meta = work_item_service.graph_age_meta(None)
        assert meta["graph_refresh_failed"] is True
        assert meta["graph_age_seconds"] >= 0
        assert _no_real_dependency_graph.await_count == 2  # the backoff started no third fetch

    @pytest.mark.asyncio
    async def test_a_previous_graph_answers_however_old_it_is_while_the_rebuild_hangs(
        self, _no_real_dependency_graph
    ) -> None:
        """The spec keeps serving the last graph and surfaces its age: no age ever sends a caller back to waiting."""
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        release = asyncio.Event()

        async def load(project_dir, milestone=""):
            if _no_real_dependency_graph.await_count == 1:
                return graph
            await release.wait()
            return graph

        _no_real_dependency_graph.side_effect = load

        assert await _load_graph_or_none(None) is graph
        key = _graph_key(None)
        work_item_service._last_graphs[key] = replace(
            work_item_service._last_graphs[key], built_at=time.monotonic() - 10_000.0
        )
        with patch("sova.dashboard.services.work_item_service._GRAPH_WAIT_SECONDS", 30.0):
            assert await asyncio.wait_for(_load_graph_or_none(None), timeout=1.0) is graph
        assert work_item_service.graph_age_meta(None)["graph_age_seconds"] > 1000
        release.set()

    @pytest.mark.asyncio
    async def test_a_warm_cache_rebuild_does_not_reset_the_graphs_age(self, _no_real_dependency_graph) -> None:
        """The graph cache hands back the graph already held: it was not fetched again, so it is no younger."""
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.return_value = graph
        key = _graph_key(None)

        assert await _load_graph_or_none(None) is graph
        fetched = time.monotonic() - 10_000.0
        work_item_service._last_graphs[key] = replace(work_item_service._last_graphs[key], built_at=fetched)
        assert await _load_graph_or_none(None) is graph  # starts a rebuild that returns the same object
        await asyncio.gather(work_item_service._graph_builds[key], return_exceptions=True)

        assert work_item_service._last_graphs[key].built_at == fetched
        assert work_item_service.graph_age_meta(None)["graph_age_seconds"] > 1000

    @pytest.mark.asyncio
    async def test_the_age_is_when_the_graph_was_fetched(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        graph.fetched_at = time.monotonic() - 150.0  # served from the graph cache 150 s after its fetch
        _no_real_dependency_graph.return_value = graph

        assert await _load_graph_or_none(None) is graph

        assert 149.0 <= work_item_service.graph_age_meta(None)["graph_age_seconds"] <= 160.0

    @pytest.mark.asyncio
    async def test_a_rebuild_that_changed_the_graph_tells_the_status_socket(self, _no_real_dependency_graph) -> None:
        """The board answered from the previous graph, so nothing else would tell it the new one has landed."""
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        old = DependencyGraph([_graph_task(1)])
        unblocked = DependencyGraph([_graph_task(1, state=TaskState.DONE)])
        same = DependencyGraph([_graph_task(1, state=TaskState.DONE)])
        _no_real_dependency_graph.side_effect = [old, unblocked, same]
        work_item_service.set_graph_change_listener(listener)
        try:
            assert await _load_graph_or_none(None) is old  # a cold build is awaited: nobody to tell
            await asyncio.sleep(0)
            assert notified == []

            assert await _load_graph_or_none(None) is old  # the rebuild runs behind it
            await asyncio.gather(work_item_service._graph_builds[_graph_key(None)], return_exceptions=True)
            await asyncio.gather(*work_item_service._graph_notify_tasks)
            assert notified == [Path(_graph_key(None))]

            assert await _load_graph_or_none(None) is unblocked
            await asyncio.gather(work_item_service._graph_builds[_graph_key(None)], return_exceptions=True)
            await asyncio.sleep(0)
            assert len(notified) == 1, "a rebuild that changed nothing a board reads sends nothing"
        finally:
            work_item_service.set_graph_change_listener(None)

    @staticmethod
    async def _settle(work_item_service) -> None:
        """Let the build in flight finish and its change notice (if any) be sent."""
        await asyncio.gather(*work_item_service._graph_builds.values(), return_exceptions=True)
        await asyncio.gather(*work_item_service._graph_notify_tasks)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "before", "after"),
        [
            ("milestone", "Phase 1", "Phase 2"),
            ("assignees", ["a"], ["b"]),
            ("title", "old title", "new title"),
        ],
    )
    async def test_a_rebuild_that_changed_only_what_the_ranking_reads_tells_the_status_socket(
        self, _no_real_dependency_graph, field, before, after
    ) -> None:
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        old_task, new_task = _graph_task(1), _graph_task(1)
        setattr(old_task, field, before)
        setattr(new_task, field, after)
        _no_real_dependency_graph.side_effect = [DependencyGraph([old_task]), DependencyGraph([new_task])]
        work_item_service.set_graph_change_listener(listener)
        try:
            await _load_graph_or_none(None)
            await _load_graph_or_none(None)
            await self._settle(work_item_service)
        finally:
            work_item_service.set_graph_change_listener(None)

        assert notified == [Path(_graph_key(None))]

    @pytest.mark.asyncio
    async def test_a_rebuild_that_only_reorders_the_listing_sends_nothing(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        _no_real_dependency_graph.side_effect = [
            DependencyGraph([_graph_task(1), _graph_task(2)]),
            DependencyGraph([_graph_task(2), _graph_task(1)]),
        ]
        work_item_service.set_graph_change_listener(listener)
        try:
            await _load_graph_or_none(None)
            await _load_graph_or_none(None)
            await self._settle(work_item_service)
        finally:
            work_item_service.set_graph_change_listener(None)

        assert notified == []

    @pytest.mark.asyncio
    async def test_the_build_that_follows_a_forgotten_graph_tells_the_status_socket(
        self, _no_real_dependency_graph
    ) -> None:
        """Other open boards showed the graph forget_graph() dropped (a priority change), so the next one is news."""
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        _no_real_dependency_graph.side_effect = [DependencyGraph([_graph_task(1)]), DependencyGraph([_graph_task(1)])]
        work_item_service.set_graph_change_listener(listener)
        try:
            await _load_graph_or_none(None)
            work_item_service.forget_graph(None)
            await _load_graph_or_none(None)
            await self._settle(work_item_service)
        finally:
            work_item_service.set_graph_change_listener(None)

        assert notified == [Path(_graph_key(None))]

    @pytest.mark.asyncio
    async def test_a_failed_rebuild_tells_the_status_socket_once_and_its_recovery_again(
        self, _no_real_dependency_graph
    ) -> None:
        """The board must hear that its ranking is old, and that it is current again, not every failed attempt."""
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.side_effect = [graph, RuntimeError("down"), RuntimeError("down"), graph]
        key = _graph_key(None)
        work_item_service.set_graph_change_listener(listener)
        try:
            await _load_graph_or_none(None)
            await _load_graph_or_none(None)  # rebuild 1 fails
            await self._settle(work_item_service)
            assert len(notified) == 1

            work_item_service._graph_failures.pop(key)  # the backoff over, the next rebuild runs
            await _load_graph_or_none(None)  # rebuild 2 fails again
            await self._settle(work_item_service)
            assert len(notified) == 1, "a second consecutive failure changes nothing a board shows"

            work_item_service._graph_failures.pop(key)
            await _load_graph_or_none(None)  # rebuild 3 succeeds
            await self._settle(work_item_service)
            assert len(notified) == 2
            assert work_item_service.graph_age_meta(None)["graph_refresh_failed"] is False
        finally:
            work_item_service.set_graph_change_listener(None)

    @pytest.mark.asyncio
    async def test_a_forgotten_graph_is_not_announced_when_its_stale_build_lands(
        self, _no_real_dependency_graph
    ) -> None:
        from sova.dashboard.services import work_item_service

        notified: list[Path] = []

        async def listener(project_dir: Path) -> None:
            notified.append(project_dir)

        release = asyncio.Event()

        async def load(project_dir, milestone=""):
            await release.wait()
            return DependencyGraph([_graph_task(1)])

        _no_real_dependency_graph.side_effect = load
        work_item_service.set_graph_change_listener(listener)
        try:
            build = work_item_service._shared_graph_build(_graph_key(None))
            work_item_service.forget_graph(None)
            release.set()
            await build
            await asyncio.sleep(0)
        finally:
            work_item_service.set_graph_change_listener(None)

        assert notified == []

    @pytest.mark.asyncio
    async def test_callers_naming_the_same_project_differently_share_one_build(
        self, _no_real_dependency_graph, tmp_path: Path
    ) -> None:
        """The board passes the resolved path and other callers the request's value (None): one fetch, one graph."""
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        release = asyncio.Event()

        async def load(project_dir, milestone=""):
            await release.wait()
            return graph

        _no_real_dependency_graph.side_effect = load
        with patch("sova.runs.pool.get_default_project_dir", return_value=tmp_path):
            by_path = asyncio.create_task(load_ranking_graph(tmp_path))
            by_default = asyncio.create_task(_load_graph_or_none(None))
            await asyncio.sleep(0.01)
            release.set()
            assert await by_path is graph
            assert await by_default is graph
            assert _no_real_dependency_graph.await_count == 1
            assert list(work_item_service._last_graphs) == [str(tmp_path)]

            work_item_service.forget_graph(None)  # one forget drops the entry the other caller's key shares
            assert not work_item_service._last_graphs

    @pytest.mark.asyncio
    async def test_the_previous_graph_is_remembered_per_project(
        self, _no_real_dependency_graph, tmp_path: Path
    ) -> None:
        graph_a = DependencyGraph([_graph_task(1)])
        project_a, project_b = tmp_path / "a", tmp_path / "b"
        builds_of_a = 0

        async def load(project_dir, milestone=""):
            nonlocal builds_of_a
            if project_dir == project_a:
                builds_of_a += 1
                if builds_of_a == 1:
                    return graph_a
            await asyncio.Event().wait()  # every other build, project b's included, never finishes

        _no_real_dependency_graph.side_effect = load

        assert await _load_graph_or_none(project_a) is graph_a
        assert await _load_graph_or_none(project_a) is graph_a  # a's rebuild hangs; its previous graph answers
        assert await _load_graph_or_none(project_b) is None  # b has no previous graph, whatever a has

    @pytest.mark.asyncio
    async def test_a_build_that_hits_its_own_cap_is_logged_as_a_failure_not_as_a_slow_wait(
        self, _no_real_dependency_graph
    ) -> None:
        async def hang(project_dir, milestone=""):
            await asyncio.Event().wait()

        _no_real_dependency_graph.side_effect = hang

        with (
            patch("sova.dashboard.services.work_item_service._GRAPH_WAIT_SECONDS", 1.0),
            patch("sova.dashboard.services.work_item_service._GRAPH_BUILD_TIMEOUT_SECONDS", 0.05),
            patch("sova.dashboard.services.work_item_service.log") as mock_log,
        ):
            assert await _load_graph_or_none(None) is None

        events = [str(c) for c in mock_log.warning.call_args_list]
        assert any("graph_failed" in e for e in events)
        assert not any("graph_timeout" in e for e in events)

    @pytest.mark.asyncio
    async def test_a_caller_wait_running_out_is_logged_as_a_timeout_not_a_failure(
        self, _no_real_dependency_graph
    ) -> None:
        release = asyncio.Event()

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return DependencyGraph([])

        _no_real_dependency_graph.side_effect = slow_load

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            assert await _load_graph_or_none(None) is None
        release.set()
        await asyncio.sleep(0)

        events = [str(c) for c in mock_log.warning.call_args_list]
        assert any("graph_timeout" in e for e in events)
        assert not any("graph_failed" in e for e in events)

    @pytest.mark.asyncio
    async def test_cancel_graph_builds_cancels_a_build_in_flight(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        async def hang(project_dir, milestone=""):
            await asyncio.Event().wait()

        _no_real_dependency_graph.side_effect = hang
        assert await _load_graph_or_none(None) is None
        build = work_item_service._graph_builds[_graph_key(None)]

        await cancel_graph_builds()

        assert build.cancelled()
        assert not work_item_service._graph_builds
        assert _graph_key(None) not in work_item_service._graph_failures  # a cancelled build is not a tracker failure

    @pytest.mark.asyncio
    async def test_cancel_graph_builds_is_a_no_op_without_a_build(self) -> None:
        from sova.dashboard.services import work_item_service

        await cancel_graph_builds()

        assert not work_item_service._graph_builds
        assert not work_item_service._retired_graph_builds


class TestForgetGraph:
    """forget_graph() makes the next ranking fetch afresh, and keeps a build that predates it out of the state."""

    @pytest.fixture(autouse=True)
    async def _cancel_builds_left_running(self):
        yield
        await cancel_graph_builds()

    @pytest.mark.asyncio
    async def test_the_last_graph_and_a_recorded_failure_are_dropped(self) -> None:
        from sova.dashboard.services import work_item_service

        work_item_service._last_graphs[_graph_key(None)] = _known(DependencyGraph([_graph_task(1)]))
        work_item_service._graph_failures[_graph_key(None)] = (0.0, RuntimeError("old"))

        work_item_service.forget_graph(None)

        assert _graph_key(None) not in work_item_service._last_graphs
        assert _graph_key(None) not in work_item_service._graph_failures

    @pytest.mark.asyncio
    async def test_a_build_in_flight_when_it_is_called_is_not_remembered(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        release = asyncio.Event()
        stale = DependencyGraph([_graph_task(1)])

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return stale

        _no_real_dependency_graph.side_effect = slow_load
        build = work_item_service._shared_graph_build(_graph_key(None))

        work_item_service.forget_graph(None)
        release.set()
        assert await build is stale  # callers already waiting on it still get an answer

        assert _graph_key(None) not in work_item_service._last_graphs
        assert work_item_service._shared_graph_build(_graph_key(None)) is not build  # the next caller starts afresh

    @pytest.mark.asyncio
    async def test_a_retired_build_is_still_cancelled_at_shutdown(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        async def hang(project_dir, milestone=""):
            await asyncio.Event().wait()

        _no_real_dependency_graph.side_effect = hang
        build = work_item_service._shared_graph_build(_graph_key(None))
        await asyncio.sleep(0)

        work_item_service.forget_graph(None)
        assert build in work_item_service._retired_graph_builds

        await cancel_graph_builds()

        assert build.cancelled()
        assert not work_item_service._retired_graph_builds

    @pytest.mark.asyncio
    async def test_a_retired_build_is_untracked_once_it_finishes(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        release = asyncio.Event()

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return DependencyGraph([])

        _no_real_dependency_graph.side_effect = slow_load
        build = work_item_service._shared_graph_build(_graph_key(None))
        work_item_service.forget_graph(None)
        release.set()
        await build
        await asyncio.sleep(0)  # let the done callback run

        assert build not in work_item_service._retired_graph_builds


class TestRankingGraphLoad:
    """`load_ranking_graph()` shares the work-items poll's build and keeps its raise-on-failure contract."""

    @pytest.fixture(autouse=True)
    async def _cancel_builds_left_running(self):
        """A test whose fake build never finishes would leave the task to event-loop teardown."""
        yield
        await cancel_graph_builds()

    @pytest.mark.asyncio
    async def test_a_cold_ranking_call_and_a_work_items_poll_share_one_build(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])

        async def load(project_dir, milestone=""):
            await asyncio.sleep(0.01)
            return graph

        _no_real_dependency_graph.side_effect = load

        polled, ranked = await asyncio.gather(_load_graph_or_none(None), load_ranking_graph(None))

        assert polled is graph
        assert ranked is graph
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_concurrent_ranking_calls_share_one_build(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])

        async def load(project_dir, milestone=""):
            await asyncio.sleep(0.01)
            return graph

        _no_real_dependency_graph.side_effect = load

        results = await asyncio.gather(*(load_ranking_graph(None) for _ in range(5)))

        assert results == [graph] * 5
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_waits_for_a_slow_build_without_a_limit_of_its_own(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])

        async def slow_load(project_dir, milestone=""):
            await asyncio.sleep(0.1)
            return graph

        _no_real_dependency_graph.side_effect = slow_load

        with patch("sova.dashboard.services.work_item_service._GRAPH_WAIT_SECONDS", 0.01):
            assert await load_ranking_graph(None) is graph

    @pytest.mark.asyncio
    async def test_a_previous_graph_answers_at_once_while_the_rebuild_hangs(self, _no_real_dependency_graph) -> None:
        """The board and Up next must not stall on the tracker each time the 180 s graph cache expires (#1459)."""
        from sova.dashboard.services import work_item_service

        first = DependencyGraph([_graph_task(1)])
        second = DependencyGraph([_graph_task(1), _graph_task(2)])
        release = asyncio.Event()
        builds = 0

        async def load(project_dir, milestone=""):
            nonlocal builds
            builds += 1
            if builds == 1:
                return first
            await release.wait()
            return second

        _no_real_dependency_graph.side_effect = load

        assert await load_ranking_graph(None) is first
        assert await asyncio.wait_for(load_ranking_graph(None), timeout=1.0) is first
        rebuild = work_item_service._graph_builds[_graph_key(None)]
        assert not rebuild.done()  # still hanging after the call returned, so the call did not await it
        assert await load_ranking_graph(None) is first
        assert (
            work_item_service._graph_builds[_graph_key(None)] is rebuild
        )  # joins the rebuild in flight, starts no other

        release.set()
        await rebuild
        assert builds == 2
        assert await load_ranking_graph(None) is second

    @pytest.mark.asyncio
    async def test_a_failed_rebuild_behind_a_previous_graph_keeps_answering_whatever_its_age(
        self, _no_real_dependency_graph
    ) -> None:
        """A transient failure keeps the previous graph, and so does a long outage: the age says how stale it is."""
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.side_effect = [graph, RuntimeError("tracker down")]

        assert await load_ranking_graph(None) is graph
        assert await load_ranking_graph(None) is graph
        await asyncio.gather(work_item_service._graph_builds[_graph_key(None)], return_exceptions=True)
        key = _graph_key(None)
        work_item_service._last_graphs[key] = replace(
            work_item_service._last_graphs[key], built_at=time.monotonic() - 10_000.0
        )

        assert await load_ranking_graph(None) is graph
        assert work_item_service.graph_age_meta(None)["graph_refresh_failed"] is True

    @pytest.mark.asyncio
    async def test_a_forgotten_graph_is_awaited_afresh(self, _no_real_dependency_graph) -> None:
        """After a priority change the ranking must come from a new build, not the graph it replaced."""
        from sova.dashboard.services import work_item_service

        old = DependencyGraph([_graph_task(1)])
        new = DependencyGraph([_graph_task(1), _graph_task(2)])
        _no_real_dependency_graph.side_effect = [old, new]

        assert await load_ranking_graph(None) is old
        work_item_service.forget_graph(None)
        assert await load_ranking_graph(None) is new

    @pytest.mark.asyncio
    async def test_a_failure_raises_to_every_sharing_caller(self, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        results = await asyncio.gather(
            load_ranking_graph(None), load_ranking_graph(None), _load_graph_or_none(None), return_exceptions=True
        )

        assert isinstance(results[0], RuntimeError)
        assert isinstance(results[1], RuntimeError)
        assert results[2] is None
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_within_the_backoff_the_recorded_failure_is_re_raised_without_a_fetch(
        self, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.side_effect = GraphConfigError("bad config")

        with pytest.raises(GraphConfigError, match="bad config"):
            await load_ranking_graph(None)
        with pytest.raises(GraphConfigError, match="bad config"):
            await load_ranking_graph(None)
        with pytest.raises(GraphConfigError, match="bad config"):
            await get_next_tasks()

        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_each_backoff_caller_gets_a_fresh_exception_chained_to_the_recorded_one(
        self, _no_real_dependency_graph
    ) -> None:
        """Re-raising the one stored object would pile every caller's frames onto its shared traceback."""
        from sova.dashboard.services import work_item_service

        _no_real_dependency_graph.side_effect = GraphConfigError("bad config")
        with pytest.raises(GraphConfigError):
            await load_ranking_graph(None)
        recorded = work_item_service._graph_failures[_graph_key(None)][1]
        frames_before = _traceback_length(recorded)

        raised = []
        for _ in range(3):
            with pytest.raises(GraphConfigError) as excinfo:
                await load_ranking_graph(None)
            raised.append(excinfo.value)

        assert all(e is not recorded for e in raised)
        assert len({id(e) for e in raised}) == 3
        assert all(e.__cause__ is recorded for e in raised)
        assert _traceback_length(recorded) == frames_before

    @pytest.mark.asyncio
    async def test_a_non_config_failure_in_the_backoff_is_a_chained_runtime_error(
        self, _no_real_dependency_graph
    ) -> None:
        from sova.dashboard.services import work_item_service

        _no_real_dependency_graph.side_effect = ValueError("tracker down")
        with pytest.raises(ValueError, match="tracker down"):
            await load_ranking_graph(None)
        recorded = work_item_service._graph_failures[_graph_key(None)][1]

        with pytest.raises(RuntimeError, match="tracker down") as excinfo:
            await load_ranking_graph(None)

        assert not isinstance(excinfo.value, GraphConfigError)
        assert excinfo.value.__cause__ is recorded

    @pytest.mark.asyncio
    async def test_a_failure_the_work_items_poll_hit_is_not_fetched_again_by_ranking(
        self, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        assert await _load_graph_or_none(None) is None
        with pytest.raises(RuntimeError, match="tracker down"):
            await load_ranking_graph(None)

        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_the_build_is_retried_once_the_backoff_has_passed(self, _no_real_dependency_graph) -> None:
        graph = DependencyGraph([_graph_task(1)])
        _no_real_dependency_graph.side_effect = [RuntimeError("tracker down"), graph]

        with patch("sova.dashboard.services.work_item_service._GRAPH_FAILURE_BACKOFF_SECONDS", 0.0):
            with pytest.raises(RuntimeError, match="tracker down"):
                await load_ranking_graph(None)
            assert await load_ranking_graph(None) is graph

        assert _no_real_dependency_graph.await_count == 2

    @pytest.mark.asyncio
    async def test_a_caller_that_is_cancelled_does_not_cancel_the_shared_build(self, _no_real_dependency_graph) -> None:
        release = asyncio.Event()
        graph = DependencyGraph([_graph_task(1)])

        async def slow_load(project_dir, milestone=""):
            await release.wait()
            return graph

        _no_real_dependency_graph.side_effect = slow_load

        waiting = asyncio.create_task(load_ranking_graph(None))
        await asyncio.sleep(0.01)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        release.set()

        assert await load_ranking_graph(None) is graph
        assert _no_real_dependency_graph.await_count == 1

    @pytest.mark.asyncio
    async def test_a_milestone_is_built_on_its_own_and_never_shared(self, _no_real_dependency_graph, tmp_path) -> None:
        from sova.dashboard.services import work_item_service

        graph = DependencyGraph([_graph_task(1, milestone="Phase 1")], requested=[1])
        _no_real_dependency_graph.return_value = graph

        assert await load_ranking_graph(tmp_path, "Phase 1") is graph

        _no_real_dependency_graph.assert_awaited_once_with(tmp_path, "Phase 1")
        assert not work_item_service._graph_builds
        assert not work_item_service._graph_failures

    @pytest.mark.asyncio
    async def test_a_milestone_build_ignores_a_recorded_failure_of_the_unfiltered_one(
        self, _no_real_dependency_graph
    ) -> None:
        graph = DependencyGraph([_graph_task(1, milestone="Phase 1")], requested=[1])
        _no_real_dependency_graph.side_effect = [RuntimeError("tracker down"), graph]

        assert await _load_graph_or_none(None) is None

        assert await load_ranking_graph(None, "Phase 1") is graph


class TestLoadDependencyGraph:
    @pytest.fixture
    def _real_loader(self):
        """Undo the autouse stub so the real loader runs against patched collaborators."""
        with patch("sova.dashboard.services.work_item_service.load_dependency_graph", load_dependency_graph):
            yield

    @pytest.mark.asyncio
    async def test_config_failure_is_a_graph_config_error(self, _real_loader, tmp_path: Path) -> None:
        with patch("sova.dashboard.services.work_item_service.load_config", side_effect=RuntimeError("no config")):
            with pytest.raises(GraphConfigError, match="no config"):
                await load_dependency_graph(tmp_path)

    @pytest.mark.asyncio
    async def test_adapter_failure_is_a_graph_config_error(self, _real_loader, tmp_path: Path) -> None:
        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=MagicMock()),
            patch("sova.adapters.create_adapter", side_effect=ValueError("missing repo")),
        ):
            with pytest.raises(GraphConfigError, match="missing repo"):
                await load_dependency_graph(tmp_path)

    @pytest.mark.asyncio
    async def test_fetch_failure_propagates_unwrapped(self, _real_loader, tmp_path: Path) -> None:
        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=MagicMock()),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch(
                "sova.supervisor.dependency_graph.build_dependency_graph",
                new_callable=AsyncMock,
                side_effect=RuntimeError("tracker down"),
            ),
        ):
            with pytest.raises(RuntimeError, match="tracker down"):
                await load_dependency_graph(tmp_path)

    @pytest.mark.asyncio
    async def test_passes_project_dir_and_milestone_through(self, _real_loader, tmp_path: Path) -> None:
        graph = DependencyGraph([])
        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=MagicMock()) as mock_load,
            patch("sova.adapters.create_adapter", return_value="adapter"),
            patch(
                "sova.supervisor.dependency_graph.build_dependency_graph",
                new_callable=AsyncMock,
                return_value=graph,
            ) as mock_build,
        ):
            result = await load_dependency_graph(tmp_path, "Phase 1")

        assert result is graph
        mock_load.assert_called_once_with(tmp_path)
        mock_build.assert_awaited_once_with("adapter", milestone="Phase 1")


class TestGraphCacheAcrossPolls:
    """Every poll starts a build task, so a broken cache key would refetch the whole tracker on each one."""

    @pytest.fixture(autouse=True)
    def _real_graph_and_clean_cache(self):
        from sova.supervisor import dependency_graph

        dependency_graph._graph_cache.clear()
        with patch("sova.dashboard.services.work_item_service.load_dependency_graph", load_dependency_graph):
            yield
        dependency_graph._graph_cache.clear()

    @pytest.mark.asyncio
    async def test_two_polls_fetch_the_tracker_once(self, tmp_path: Path) -> None:
        adapter = AsyncMock()
        adapter.repo = "owner/repo"
        adapter.list_tasks.return_value = [_graph_task(1)]
        adapter.get_task = AsyncMock()
        sources = ([_queue_entry("1", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=MagicMock()),
            patch("sova.adapters.create_adapter", return_value=adapter),
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new_callable=AsyncMock,
                return_value=sources,
            ),
            patch(
                "sova.dashboard.services.work_item_service.fetch_sova_verdicts",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch("sova.runs.pool.get_project_agents", return_value=MagicMock(max_concurrent=3)),
        ):
            first = await get_work_items(tmp_path)
            second = await get_work_items(tmp_path)

        windows = [c for c in adapter.list_tasks.await_args_list if c.args[0].state == "all"]
        assert len(windows) == 1
        for result in (first, second):
            [item] = result["items"]
            assert item["suitability"]["mode"] == "autonomous"


class TestRankedTaskPayload:
    def test_entry_shape(self) -> None:
        task = _graph_task(7, labels=["priority: high"], milestone="Phase 2: Scale")
        graph = DependencyGraph([task])
        [ranked] = rank_next_tasks([task], graph, running=set(), open_prs=set())

        assert ranked_task_payload(ranked) == {
            "id": 7,
            "title": "Issue #7",
            "state": "researched",
            "state_label": "Researched",
            "state_color": "purple",
            "milestone": "Phase 2: Scale",
            "url": "https://github.com/o/r/issues/7",
            "priority": "high",
            "mode": "autonomous",
            "rank": 1,
            "why": ["priority:high", "phase:2", "state:researched"],
        }


class TestRankGraphEntries:
    def test_ranks_every_task_in_the_graph(self) -> None:
        graph = DependencyGraph([_graph_task(2), _graph_task(1), _graph_task(3, ready=False)])
        entries = rank_graph_entries(graph, running=set(), open_prs=set())
        assert [e["id"] for e in entries] == [1, 2]

    def test_exclusions_and_limit_apply(self) -> None:
        graph = DependencyGraph([_graph_task(n) for n in (1, 2, 3, 4)])
        entries = rank_graph_entries(graph, running={1}, open_prs={2}, limit=1)
        assert [e["id"] for e in entries] == [3]
        assert entries[0]["rank"] == 1

    def test_accepts_dict_key_views(self) -> None:
        """Callers may pass dict key views straight through."""
        graph = DependencyGraph([_graph_task(1), _graph_task(2)])
        entries = rank_graph_entries(graph, running={1: {}}.keys(), open_prs={}.keys())
        assert [e["id"] for e in entries] == [2]

    def test_a_milestone_graph_ranks_only_the_issues_its_fetch_returned(self) -> None:
        """The out-of-milestone dependency (#1) is a node so blockers classify, but it is never offered."""
        graph = DependencyGraph(
            [
                _graph_task(1, milestone="Phase 2"),
                _graph_task(2, milestone="Phase 1: Ship It", body="## Dependencies\n- #1\n"),
                _graph_task(3, milestone="Phase 1: Ship It"),
            ],
            requested=[2, 3],
        )
        entries = rank_graph_entries(graph, running=set(), open_prs=set())
        assert [e["id"] for e in entries] == [3]
        assert entries[0]["rank"] == 1

    def test_the_pool_does_not_depend_on_how_the_milestone_was_written(self) -> None:
        """`gh issue list --milestone` takes a number or a title in any case; nodes carry the canonical title."""
        tasks = [_graph_task(1, milestone="Phase 1: Ship It"), _graph_task(2, milestone="Phase 1: Ship It")]
        entries = rank_graph_entries(DependencyGraph(tasks, requested=[1, 2]), running=set(), open_prs=set())
        assert [e["id"] for e in entries] == [1, 2]

    def test_a_milestone_graph_with_no_returned_issues_ranks_nothing(self) -> None:
        graph = DependencyGraph([_graph_task(1, milestone="Phase 2")], requested=[])
        assert rank_graph_entries(graph, running=set(), open_prs=set()) == []

    def test_milestone_unblocks_counts_over_the_graph_given(self) -> None:
        """A milestone-filtered graph holds only its subgraph, so a dependent outside it is not counted."""
        in_milestone = DependencyGraph(
            [
                _graph_task(1, milestone="P1"),
                _graph_task(2, milestone="P1", ready=False, body="## Dependencies\n- #1\n"),
            ],
            requested=[1, 2],
        )
        full = DependencyGraph(
            [
                _graph_task(1, milestone="P1"),
                _graph_task(2, milestone="P1", ready=False, body="## Dependencies\n- #1\n"),
                _graph_task(3, milestone="P2", ready=False, body="## Dependencies\n- #1\n"),
            ]
        )
        [filtered] = rank_graph_entries(in_milestone, running=set(), open_prs=set())
        [unfiltered] = rank_graph_entries(full, running=set(), open_prs=set())
        assert "unblocks:1" in filtered["why"]
        assert "unblocks:2" in unfiltered["why"]


class TestParseIssueNumber:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("507", 507), ("#507", 507), (" #507 ", 507), (507, 507), ("0", 0), (0, 0)],
    )
    def test_accepts_every_way_an_issue_is_written(self, raw: object, expected: int) -> None:
        assert _parse_issue_number(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "#", "PROJ-7", "12a", "-5", "1.5", "\u0663"])
    def test_rejects_anything_that_is_not_an_issue_number(self, raw: object) -> None:
        assert _parse_issue_number(raw) is None


class TestNextTaskExclusions:
    @pytest.fixture
    def _sources(self):
        with (
            patch(
                "sova.dashboard.services.work_item_service._safe_prs",
                new_callable=AsyncMock,
                return_value=[],
            ) as mock_prs,
            patch(
                "sova.dashboard.services.work_item_service._safe_agents",
                new_callable=AsyncMock,
                return_value={"agents": [], "completed": []},
            ) as mock_agents,
        ):
            yield mock_prs, mock_agents

    @pytest.mark.asyncio
    async def test_running_agents_are_parsed_with_or_without_a_hash(self, _sources) -> None:
        _, mock_agents = _sources
        mock_agents.return_value = {
            "agents": [{"issue": "#1"}, {"issue": "2"}, {"issue": 3}, {"issue": ""}, {"pr_number": 9}, {"issue": "X"}]
        }

        running, open_prs = await next_task_exclusions(None)

        assert running == {1, 2, 3}
        assert open_prs == set()

    @pytest.mark.asyncio
    async def test_open_prs_cover_every_linked_issue(self, _sources) -> None:
        mock_prs, _ = _sources
        mock_prs.return_value = [{"linked_issue": 1, "linked_issues": [1, 2]}, {"linked_issue": 5}, {"number": 8}]

        _, open_prs = await next_task_exclusions(None)

        assert open_prs == {1, 2, 5}

    @pytest.mark.asyncio
    async def test_the_explicit_project_is_used_for_both_lookups(self, _sources, tmp_path: Path) -> None:
        mock_prs, mock_agents = _sources

        await next_task_exclusions(tmp_path)

        mock_prs.assert_awaited_once_with(tmp_path)
        mock_agents.assert_awaited_once_with(tmp_path.name)

    @pytest.mark.asyncio
    async def test_any_source_error_fails_open_to_no_exclusions(self) -> None:
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                side_effect=KeyError("linked_issues"),
            ),
            patch(
                "sova.runs.lifecycle.get_unified_agents",
                new_callable=AsyncMock,
                side_effect=ValueError("bad row"),
            ),
        ):
            assert await next_task_exclusions(None) == (set(), set())


async def board_exclusions_map(project_dir: Path | None) -> dict[int, set[int]] | None:
    """The per-issue open PR map of ``board_exclusions()`` with no running agents."""
    with patch("sova.dashboard.services.work_item_service._safe_agents", AsyncMock(return_value={})):
        return (await board_exclusions(project_dir))[2]


class TestBoardExclusions:
    @pytest.mark.asyncio
    async def test_the_open_prs_are_fetched_once_for_the_exclusions_and_the_map(self) -> None:
        fetched = AsyncMock(return_value=[{"number": 51, "linked_issue": 6, "linked_issues": [6, 5]}])
        with (
            patch("sova.dashboard.services.work_item_service._safe_prs", fetched),
            patch("sova.dashboard.services.work_item_service._safe_agents", AsyncMock(return_value={})),
            patch("sova.dashboard.services.work_item_service.load_config", return_value=ProjectConfig()),
        ):
            running, open_prs, by_issue = await board_exclusions(Path("/tmp/project"))

        assert (running, open_prs, by_issue) == (set(), {5, 6}, {5: {51}, 6: {51}})
        fetched.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_every_linked_issue_maps_to_its_open_prs(self) -> None:
        prs = [
            {"number": 51, "linked_issue": 6, "linked_issues": [6, 5]},
            {"number": 52, "linked_issue": 5, "linked_issues": [5]},
            {"number": 53},
            {"linked_issue": 9},
        ]
        with (
            patch("sova.dashboard.services.work_item_service._safe_prs", AsyncMock(return_value=prs)),
            patch("sova.dashboard.services.work_item_service.load_config", return_value=ProjectConfig()),
        ):
            result = await board_exclusions_map(Path("/tmp/project"))

        assert result == {5: {51, 52}, 6: {51}}

    @pytest.mark.asyncio
    async def test_a_failed_pr_fetch_is_none_not_an_empty_map(self) -> None:
        with patch("sova.dashboard.services.work_item_service._safe_prs", AsyncMock(return_value=None)):
            assert await board_exclusions_map(Path("/tmp/project")) is None

    @pytest.mark.asyncio
    async def test_a_config_failure_is_none_not_an_empty_map(self) -> None:
        with (
            patch("sova.dashboard.services.work_item_service._safe_prs", AsyncMock(return_value=[])),
            patch("sova.dashboard.services.work_item_service.load_config", side_effect=ValueError("bad")),
        ):
            assert await board_exclusions_map(Path("/tmp/project")) is None

    @pytest.mark.asyncio
    async def test_jira_prs_map_to_this_project_key_only(self) -> None:
        cfg = ProjectConfig(task_source=TaskSourceConfig(type="jira", jira_project_key="ARVAC"))
        prs = [
            {"number": 300, "linked_issue": 42, "linked_jira_key": "PROJ-42"},
            {"number": 301, "linked_issue": 99, "linked_jira_key": "ARVAC-7"},
        ]
        with (
            patch("sova.dashboard.services.work_item_service._safe_prs", AsyncMock(return_value=prs)),
            patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg),
        ):
            assert await board_exclusions_map(Path("/tmp/jira-project")) == {7: {301}}

    @pytest.mark.asyncio
    async def test_the_default_project_is_resolved(self) -> None:
        project = Path("/tmp/configured-checkout")
        fetched = AsyncMock(return_value=[])
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=project),
            patch("sova.dashboard.services.work_item_service._safe_prs", fetched),
            patch("sova.dashboard.services.work_item_service.load_config", return_value=ProjectConfig()),
        ):
            assert await board_exclusions_map(None) == {}

        fetched.assert_awaited_once_with(project)


class TestGetNextTasks:
    @pytest.fixture
    def _sources(self):
        with (
            patch(
                "sova.dashboard.services.work_item_service._safe_prs",
                new_callable=AsyncMock,
                return_value=[],
            ) as mock_prs,
            patch(
                "sova.dashboard.services.work_item_service._safe_agents",
                new_callable=AsyncMock,
                return_value={"agents": [], "completed": []},
            ) as mock_agents,
        ):
            yield mock_prs, mock_agents

    @pytest.mark.asyncio
    async def test_returns_ranked_tasks_and_unclassified_count(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph(
            [
                _graph_task(1, labels=["priority: low"]),
                _graph_task(2, labels=["priority: high"]),
                _graph_task(3, ready=False),
            ]
        )

        result = await get_next_tasks()

        assert [t["id"] for t in result["tasks"]] == [2, 1]
        assert result["unclassified_count"] == 1

    @pytest.mark.asyncio
    async def test_running_agents_and_open_prs_are_excluded(self, _sources, _no_real_dependency_graph) -> None:
        mock_prs, mock_agents = _sources
        mock_agents.return_value = {"agents": [{"issue": "1", "run_id": 5}, {"issue": "", "pr_number": 12}]}
        mock_prs.return_value = [{"number": 20, "linked_issue": 2}, {"number": 21}]
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(n) for n in (1, 2, 3)])

        result = await get_next_tasks()

        assert [t["id"] for t in result["tasks"]] == [3]

    @pytest.mark.asyncio
    async def test_an_agent_issue_written_with_a_hash_is_excluded(self, _sources, _no_real_dependency_graph) -> None:
        _, mock_agents = _sources
        mock_agents.return_value = {"agents": [{"issue": "#1", "run_id": 5}]}
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(n) for n in (1, 2)])

        result = await get_next_tasks()

        assert [t["id"] for t in result["tasks"]] == [2]

    @pytest.mark.asyncio
    async def test_every_issue_a_pr_links_to_is_excluded(self, _sources, _no_real_dependency_graph) -> None:
        """A PR closing #1 and #2 covers both, as `/dependencies/ready` already treats it."""
        mock_prs, _ = _sources
        mock_prs.return_value = [{"number": 20, "linked_issue": 1, "linked_issues": [1, 2]}]
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(n) for n in (1, 2, 3)])

        result = await get_next_tasks()

        assert [t["id"] for t in result["tasks"]] == [3]

    @pytest.mark.asyncio
    async def test_excluded_issues_are_not_counted_as_unclassified(self, _sources, _no_real_dependency_graph) -> None:
        mock_prs, _ = _sources
        mock_prs.return_value = [{"number": 20, "linked_issue": 1}]
        _no_real_dependency_graph.return_value = DependencyGraph(
            [_graph_task(1, ready=False), _graph_task(2, ready=False)]
        )

        result = await get_next_tasks()

        assert result["unclassified_count"] == 1

    @pytest.mark.asyncio
    async def test_limit_truncates_the_tasks_but_not_the_count(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph(
            [_graph_task(1), _graph_task(2), _graph_task(3), _graph_task(4, ready=False)]
        )

        result = await get_next_tasks(limit=2)

        assert [t["id"] for t in result["tasks"]] == [1, 2]
        assert result["unclassified_count"] == 1

    @pytest.mark.asyncio
    async def test_empty_pool_is_an_empty_list_and_a_zero_count(self, _sources, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([])

        assert await get_next_tasks() == {"tasks": [], "unclassified_count": 0}

    @pytest.mark.asyncio
    async def test_graph_config_failure_raises_instead_of_returning_empty(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        mock_prs, mock_agents = _sources
        _no_real_dependency_graph.side_effect = GraphConfigError("bad config")

        with pytest.raises(GraphConfigError):
            await get_next_tasks()

        mock_prs.assert_not_awaited()
        mock_agents.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_graph_fetch_failure_raises_instead_of_returning_empty(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        with pytest.raises(RuntimeError, match="tracker down"):
            await get_next_tasks()

    @pytest.mark.asyncio
    async def test_pr_and_agent_sources_fail_open_to_state_only_filtering(self, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                side_effect=RuntimeError("gh down"),
            ),
            patch(
                "sova.runs.lifecycle.get_unified_agents",
                new_callable=AsyncMock,
                side_effect=RuntimeError("pool down"),
            ),
        ):
            result = await get_next_tasks()

        assert [t["id"] for t in result["tasks"]] == [1]

    @pytest.mark.asyncio
    async def test_project_dir_is_threaded_into_every_source(
        self, _sources, _no_real_dependency_graph, tmp_path: Path
    ) -> None:
        mock_prs, mock_agents = _sources
        _no_real_dependency_graph.return_value = DependencyGraph([])

        await get_next_tasks(tmp_path)

        _no_real_dependency_graph.assert_awaited_once_with(tmp_path)
        mock_prs.assert_awaited_once_with(tmp_path)
        mock_agents.assert_awaited_once_with(tmp_path.name)
