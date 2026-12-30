"""Tests for unified work item state service."""

from __future__ import annotations

import asyncio
import time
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
    _index_running_agents,
    _issues_linked_by_prs,
    _jira_project_prs,
    _load_graph_or_none,
    board_exclusions,
    cancel_graph_builds,
    get_work_items,
    load_dependency_graph,
    load_ranking_graph,
    next_task_exclusions,
    rank_graph_entries,
)
from sova.supervisor.dependency_graph import DependencyGraph
from sova.work.state import (
    PRFacts,
    Resolution,
    WorkItemState,
    WorkStage,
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

    def test_running_agent_alone(self) -> None:
        assert _state(running_agent={"run_id": 1, "role": "triage"}) == WorkItemState.AGENT_RUNNING

    # Priority 2: PR state (SOVA-adjusted)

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

    @pytest.mark.parametrize(
        "computed_state",
        [
            "awaiting_review",
            # PR_REVIEW_ADDRESSED is driven solely by sova_verdict_addressed (#988, rule 9), not by GitHub's state.
            "review_addressed",
            # PR_READY_TO_MERGE supersedes PR_APPROVED as the sole integrate-bound state (rule 12).
            "approved",
        ],
    )
    def test_pr_without_verdict_yields_sova_pending(self, computed_state: str) -> None:
        """No SOVA verdict supplied at all defaults to PR_SOVA_PENDING (rule 10)."""
        assert (
            _state(
                pr_data={"computed_state": computed_state, "state": "OPEN"},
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

    # Priority 4: GitHub label state

    # SOVA verdict integration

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

    # Edge cases

    def test_no_inputs_defaults_backlog(self) -> None:
        assert _state() == WorkItemState.BACKLOG


class TestGetActions:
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

    def test_standalone_agent_omits_empty_issue(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_SOVA_CHANGES, issue_number=None, pr_number=99)
        assert "issue" not in primary["handler_args"]
        assert primary["handler_args"]["pr"] == 99

    def test_issue_linked_cmd_includes_issue(self) -> None:
        primary, _ = get_actions(WorkItemState.PR_CI_FAILED, issue_number="42", pr_number=99)
        assert primary["handler_args"]["issue"] == "42"
        assert primary["handler_args"]["pr"] == 99


class TestIndexHelpers:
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


class TestSortItems:
    def test_ready_to_merge_before_triaged(self) -> None:
        items = [
            {"state": "triaged", "priority": 2},
            {"state": "pr_ready_to_merge", "priority": -1},
        ]
        sort_items(items)
        assert items[0]["state"] == "pr_ready_to_merge"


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

    def test_review_budget_exhausted_renderer_no_longer_reports_unresolved_history(self) -> None:
        """Unresolved history moved to its own rule: the budget sentence only reports the cycle count."""
        sentence = describe_reason_chain(
            ("review_budget_exhausted",),
            _facts(max_address_cycles=3, address_cycles=1, review_history_unresolved=True),
        )[0]
        assert sentence == "address-review budget not exhausted (1/3 cycles)"


class TestBuildTaskItem:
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
    def test_merged_pr(self) -> None:
        pr = {"number": 200, "title": "Done", "computed_state": "approved_ci_green", "state": "MERGED"}
        item = _build_pr_item(pr, running=None, handoff=None, issue_num=None)
        assert item["state"] == "merged"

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
    def test_format_running_agent_unknown_role(self) -> None:
        result = _format_running_agent({"run_id": 1, "role": "custom", "elapsed_seconds": 0})
        assert result["role_label"] == "Running"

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

    def test_format_sova_context_none(self) -> None:
        result = _format_sova_context(None)
        assert result == {"has_sova_review": False, "verdict": None}

    def test_format_sova_context_with_verdict(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "revise", "reviewed_at": "2026-07-20T10:00:00Z"}
        result = _format_sova_context(verdict)
        assert result["has_sova_review"] is True
        assert result["verdict"] == "revise"


class TestSovaContextInItems:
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


# ---------------------------------------------------------------------------
# _attach_merge_blockers
# ---------------------------------------------------------------------------


class TestAttachMergeBlockers:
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


class TestParseReviewHistory:
    """parse_review_history() computes verdict, anchor, addressed state, and rounds."""

    def test_review_without_marker_is_skipped(self) -> None:
        """A human review (no SOVA marker) must not satisfy the verdict scan."""
        from sova.work.verdict import parse_review_history

        reviews = [{"state": "APPROVED", "body": "Looks good to me!", "submitted_at": "2026-01-01T00:00:00Z"}]
        result = parse_review_history(reviews)
        assert result["has_sova_review"] is False


class TestResolveSovaVerdict:
    """resolve_sova_verdict() is a thin adapter over parse_review_history()."""

    @pytest.mark.asyncio
    async def test_no_pr_number_returns_no_review(self) -> None:
        from sova.work.verdict import resolve_sova_verdict

        result = await resolve_sova_verdict("42", pr_number=None)
        assert result["has_sova_review"] is False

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

    def test_planner_passes_awaiting_bot_rereview_through_as_text(self) -> None:
        """The planner only prints computed_state into its prompt table; it keys no bucket on it."""
        import inspect

        from sova.supervisor import planner

        source = inspect.getsource(planner)
        assert "ComputedPRState" not in source
        assert "approved_ci_green" not in source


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
    async def test_issue_written_with_a_hash_and_absent_from_the_graph_is_missing(
        self, _sources, _no_real_dependency_graph
    ) -> None:
        """ "#9" names an issue, so a graph that lacks it has a gap; it is not a non-numeric id."""
        _no_real_dependency_graph.return_value = DependencyGraph([_graph_task(1)])
        _sources.return_value = ([_queue_entry("#9", ["agent:ready"])], [], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert self._suitability(result, "#9")["reasons"] == [{"source": "graph", "value": "missing"}]

    @pytest.mark.parametrize(
        ("issue", "mode"),
        [("3", "autonomous"), ("#3", "autonomous"), ("\u00b3", "blocked")],
    )
    def test_a_digit_int_rejects_classifies_instead_of_raising(self, issue: str, mode: str) -> None:
        """`str.isdigit()` is True for a superscript three, which `int()` raises on; it must classify, not fail."""
        graph = DependencyGraph([_graph_task(3)])

        assert _classify_queue_item(_queue_entry(issue, ["agent:ready"]), graph)["mode"] == mode

    @pytest.mark.asyncio
    async def test_standalone_pr_item_has_a_null_suitability(self, _sources) -> None:
        pr = {"number": 7, "title": "Fix", "state": "OPEN", "computed_state": "awaiting_review", "labels": []}
        _sources.return_value = ([], [pr], [], {"agents": [], "completed": []})

        result = await get_work_items()

        assert result["items"][0]["suitability"] is None
        assert "suitability" in result["items"][0]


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
    async def test_a_failed_build_is_not_repeated_within_the_backoff(self, _no_real_dependency_graph) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        with patch("sova.dashboard.services.work_item_service.log") as mock_log:
            assert await _load_graph_or_none(None) is None
            assert await _load_graph_or_none(None) is None
            assert await _load_graph_or_none(None) is None

        assert _no_real_dependency_graph.await_count == 1
        assert [c for c in mock_log.warning.call_args_list if "graph_failed" in str(c)]

    @pytest.mark.asyncio
    async def test_a_successful_build_clears_the_recorded_failure(self, _no_real_dependency_graph) -> None:
        from sova.dashboard.services import work_item_service

        work_item_service._graph_failures[_graph_key(None)] = (0.0, RuntimeError("old"))  # long past any backoff
        _no_real_dependency_graph.return_value = DependencyGraph([])

        await _load_graph_or_none(None)

        assert _graph_key(None) not in work_item_service._graph_failures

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

    @staticmethod
    async def _settle(work_item_service) -> None:
        """Let the build in flight finish and its change notice (if any) be sent."""
        await asyncio.gather(*work_item_service._graph_builds.values(), return_exceptions=True)
        await asyncio.gather(*work_item_service._graph_notify_tasks)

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
    async def test_a_failure_the_work_items_poll_hit_is_not_fetched_again_by_ranking(
        self, _no_real_dependency_graph
    ) -> None:
        _no_real_dependency_graph.side_effect = RuntimeError("tracker down")

        assert await _load_graph_or_none(None) is None
        with pytest.raises(RuntimeError, match="tracker down"):
            await load_ranking_graph(None)

        assert _no_real_dependency_graph.await_count == 1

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


class TestRankGraphEntries:
    def test_ranks_every_task_in_the_graph(self) -> None:
        graph = DependencyGraph([_graph_task(2), _graph_task(1), _graph_task(3, ready=False)])
        entries = rank_graph_entries(graph, running=set(), open_prs=set())
        assert [e["id"] for e in entries] == [1, 2]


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
    async def test_open_prs_cover_every_linked_issue(self, _sources) -> None:
        mock_prs, _ = _sources
        mock_prs.return_value = [{"linked_issue": 1, "linked_issues": [1, 2]}, {"linked_issue": 5}, {"number": 8}]

        _, open_prs = await next_task_exclusions(None)

        assert open_prs == {1, 2, 5}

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
