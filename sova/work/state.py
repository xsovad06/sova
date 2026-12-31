"""Work item state machine: state enum, labels, colors, actions, compute.

Contains the pure-logic state machine for computing a work item's unified
dashboard state from GitHub labels, PR status, running agents, and SOVA verdicts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from sova.adapters.base import TaskState
from sova.core.ownership import pr_owned_by_other
from sova.core.state import TaskStatus
from sova.utils.logging import get_logger
from sova.work.display import (
    FALLBACK_COLOR,
    HISTORY_STATES,
    PR_ONLY_STATES,
    ROLE_ACTIONS,
    RUN_ACTIONS,
    TASK_ONLY_STATES,
    VARIANT_ACTIONS,
    WORK_ITEM_STATES,
    WORK_STAGES,
    Display,
    RunAction,
)

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.work_state")


class WorkItemState(StrEnum):
    """Unified dashboard state for a work item (issue or standalone PR)."""

    # Pre-development
    BACKLOG = "backlog"
    NEEDS_SPEC = "needs_spec"
    TRIAGED = "triaged"
    RESEARCHED = "researched"

    # Active development
    IN_PROGRESS = "in_progress"
    AGENT_RUNNING = "agent_running"

    # PR lifecycle
    PR_DRAFT = "pr_draft"
    PR_CONFLICTED = "pr_conflicted"
    PR_CI_RUNNING = "pr_ci_running"
    PR_CI_FAILED = "pr_ci_failed"
    PR_AWAITING_REVIEW = "pr_awaiting_review"
    # SOVA reviewer said revise/block; developer agent addresses via handoff
    PR_SOVA_CHANGES = "pr_sova_changes"
    # external reviewer (CodeRabbit/human) requested changes; /address-pr command handles thread management
    PR_EXTERNAL_CHANGES = "pr_external_changes"
    PR_REVIEW_ADDRESSED = "pr_review_addressed"
    # only a bot's change request on an older commit stands (threads resolved); waits for the bot to re-review
    PR_AWAITING_BOT_REREVIEW = "pr_awaiting_bot_rereview"
    PR_READY_TO_MERGE = "pr_ready_to_merge"
    PR_SOVA_PENDING = "pr_sova_pending"
    # address-review cycle budget exhausted; routed to Integrate for a human decision
    PR_REVIEW_EXHAUSTED = "pr_review_exhausted"
    # the last address cycle left findings only the operator can decide, and no other work is open on this head (#1717)
    PR_NEEDS_DECISION = "pr_needs_decision"
    # label says in-review but the last run's PR is no longer open (merged, or closed unmerged); no PR action applies
    PR_MERGED_ISSUE_OPEN = "pr_merged_issue_open"
    # the PR's author is another login than github_user: shown read-only, no write action (#1594)
    PR_OWNED_BY_OTHER = "pr_owned_by_other"
    # label says in-review but no PR is linked and SOVA never ran on the issue: nothing to review
    IN_REVIEW_NO_PR = "in_review_no_pr"

    # Handoff states
    SPEC_REVIEW = "spec_review"

    # Terminal
    MERGED = "merged"
    DONE = "done"
    HUMAN_ONLY = "human_only"


# Labels and colour tokens come from the display registry (sova.work.display); this module only decides which entry
# a state string reads. ComputedPRState values (pr_state.compute_pr_state) and the dependency graph's collapsed
# pr_state strings, which are a subset of them, each read the WorkItemState that names the same condition, so a PR
# row and the task card showing that PR cannot disagree on either. A PR state naming no WorkItemState is in
# PR_ONLY_STATES.
_PR_STATE_WORK_ITEM: dict[str, WorkItemState] = {
    "draft": WorkItemState.PR_DRAFT,
    "conflicted": WorkItemState.PR_CONFLICTED,
    "ci_running": WorkItemState.PR_CI_RUNNING,
    "ci_failed": WorkItemState.PR_CI_FAILED,
    "changes_requested": WorkItemState.PR_EXTERNAL_CHANGES,
    "sova_changes": WorkItemState.PR_SOVA_CHANGES,
    "approved_ci_green": WorkItemState.PR_READY_TO_MERGE,
    "review_addressed": WorkItemState.PR_REVIEW_ADDRESSED,
    "awaiting_review": WorkItemState.PR_AWAITING_REVIEW,
    "awaiting_bot_rereview": WorkItemState.PR_AWAITING_BOT_REREVIEW,
}
_PR_STATE_DISPLAY: dict[str, Display] = {
    **{pr_state: WORK_ITEM_STATES[item.value] for pr_state, item in _PR_STATE_WORK_ITEM.items()},
    **PR_ONLY_STATES,
}

# Unregistered states already reported, so a state that nobody registered is logged once rather than
# on every poll. Capped: the domain is a handful of internal enums, never user-supplied text.
_reported_unknown_states: set[str] = set()
_MAX_REPORTED_UNKNOWN_STATES = 64


def _state_meta(state: str) -> Display | None:
    meta = WORK_ITEM_STATES.get(state)
    if meta is None:
        meta = _PR_STATE_DISPLAY.get(state) or TASK_ONLY_STATES.get(state)
        if (
            meta is None
            and state
            and state not in _reported_unknown_states
            and len(_reported_unknown_states) < _MAX_REPORTED_UNKNOWN_STATES
        ):
            _reported_unknown_states.add(state)
            log.warning("work_state.unregistered_state", state=state)
    return meta


def state_label(state: str) -> str:
    """Display label for any state string an API emits (work item, PR, or tracker state).

    A state this module does not know is shown humanized rather than blank, so a new
    value that nobody registered is visible on the page instead of rendering as nothing.
    """
    meta = _state_meta(state)
    if meta is not None:
        return meta.label
    return state.replace("_", " ").title() if state else "Unknown"


def state_color(state: str) -> str:
    """Color token for any state string an API emits; an unregistered state is neutral gray."""
    meta = _state_meta(state)
    return meta.color if meta is not None else FALLBACK_COLOR


class WorkStage(StrEnum):
    """The one board column an issue belongs in, declared in the order the Work board shows them."""

    NEXT = "next"
    QUEUED = "queued"
    RUNNING = "running"
    REVIEW = "review"
    NEEDS = "needs"
    INTERACTIVE = "interactive"
    HUMAN = "human"
    UNSORTED = "unsorted"
    BLOCKED = "blocked"
    DONE = "done"


_DONE_STAGE_STATES = frozenset({WorkItemState.MERGED, WorkItemState.DONE, TaskState.ON_QA})
_REVIEW_STAGE_STATES = frozenset(
    {
        WorkItemState.PR_DRAFT,
        WorkItemState.PR_CONFLICTED,
        WorkItemState.PR_CI_RUNNING,
        WorkItemState.PR_CI_FAILED,
        WorkItemState.PR_AWAITING_REVIEW,
        WorkItemState.PR_SOVA_CHANGES,
        WorkItemState.PR_EXTERNAL_CHANGES,
        WorkItemState.PR_REVIEW_ADDRESSED,
        WorkItemState.PR_AWAITING_BOT_REREVIEW,
        WorkItemState.PR_SOVA_PENDING,
        WorkItemState.PR_OWNED_BY_OTHER,
        TaskState.IN_REVIEW,
    }
)
# A person has to act: merge a ready PR, decide on an exhausted review budget or on the findings an address cycle left
# for them, approve a spec, or clear a stale in-review label whose PR is no longer open or that no PR or run ever
# backed.
_NEEDS_STAGE_STATES = frozenset(
    {
        WorkItemState.PR_READY_TO_MERGE,
        WorkItemState.PR_REVIEW_EXHAUSTED,
        WorkItemState.PR_NEEDS_DECISION,
        WorkItemState.SPEC_REVIEW,
        WorkItemState.PR_MERGED_ISSUE_OPEN,
        WorkItemState.IN_REVIEW_NO_PR,
    }
)
_FAILED_RUN_STATUS = TaskStatus.FAILED.value


def work_stage(
    state: str,
    suitability_mode: str | None = None,
    run_status: str | None = None,
    *,
    queued: bool = False,
    active_run: bool = False,
    label_mode: str | None = None,
) -> WorkStage:
    """The one board stage for an issue, from its state, suitability modes and latest run status.

    The single source of the board's columns, so the client keeps no stage table. An issue fitting more than
    one stage takes the first that applies:

    1. ``done``: the state is merged, done or on_qa.
    2. ``running``: an agent or tracked run is running, or the issue is in progress. An in-progress issue
       whose latest run failed has no agent, so it falls through to ``needs`` and its card offers the resume.
    3. ``review``: a PR is open and not yet merge-ready (draft, conflicts, CI, awaiting or changes requested),
       or the tracker issue is labeled in review.
    4. ``needs``: a merge-ready PR, an exhausted review budget, findings left for the operator to decide, a spec
       awaiting approval, an in-review label whose PR is no longer open or that has no PR and no run, or a latest
       run that failed (a later successful run replaces the latest run, so it clears this).
    5. not cleared for an agent: ``unsorted`` for an epic, ``human`` for the human_only state or the human mode,
       ``interactive`` for the interactive mode, ``unsorted`` for the unclassified mode. ``label_mode``, the mode
       with dependencies left out, counts here too: an open dependency hides neither an interactive nor an
       unlabeled issue.
    6. ``blocked``: the mode is blocked (a hold, or an autonomous issue with an open dependency).
    7. ``queued``: the issue is in the supervisor queue.
    8. ``next``: everything else.

    An unknown state or mode falls through to the later rules rather than raising. ``suitability_mode`` is
    ``None`` for an item with no issue to classify (a standalone PR).
    """
    if state in _DONE_STAGE_STATES:
        return WorkStage.DONE
    if active_run:
        return WorkStage.RUNNING
    if state == WorkItemState.AGENT_RUNNING:
        return WorkStage.RUNNING
    if state == WorkItemState.IN_PROGRESS and run_status != _FAILED_RUN_STATUS:
        return WorkStage.RUNNING
    if state in _REVIEW_STAGE_STATES:
        return WorkStage.REVIEW
    if state in _NEEDS_STAGE_STATES or run_status == _FAILED_RUN_STATUS:
        return WorkStage.NEEDS
    if suitability_mode == "epic":
        return WorkStage.UNSORTED
    if state == WorkItemState.HUMAN_ONLY or suitability_mode == "human":
        return WorkStage.HUMAN
    if "interactive" in (suitability_mode, label_mode):
        return WorkStage.INTERACTIVE
    if "unclassified" in (suitability_mode, label_mode):
        return WorkStage.UNSORTED
    if suitability_mode == "blocked":
        return WorkStage.BLOCKED
    if queued:
        return WorkStage.QUEUED
    return WorkStage.NEXT


def stage_label(stage: WorkStage) -> str:
    """The name a Work board stage shows under."""
    return WORK_STAGES[stage].label


def stage_color(stage: WorkStage) -> str:
    """The color token of a Work board stage."""
    return WORK_STAGES[stage].color


class HistoryState(StrEnum):
    """Where an issue (or PR) stands, judged from all of its finished runs: one row of the grouped run history."""

    MERGED = "merged"
    FAILED = "failed"
    NEEDS_APPROVAL = "needs_approval"
    WAITING_FIXES = "waiting_fixes"
    WAITING_REVIEW = "waiting_review"
    STOPPED = "stopped"
    FINISHED = "finished"


def history_state_label(state: HistoryState) -> str:
    """The name a grouped run history row shows its state under."""
    return HISTORY_STATES[state].label


def history_state_color(state: HistoryState) -> str:
    """The colour token of a grouped run history state."""
    return HISTORY_STATES[state].color


_SPEC_ACTION_IDS = frozenset({"approve-spec", "revise-spec", "skip-spec", "reject-spec"})


COMMAND_PREFIX = "command:"


def command_role(role: str) -> str:
    """`command:<name>` for any stored command role, without a leading slash or arguments; other roles unchanged."""
    if not role.startswith(COMMAND_PREFIX):
        return role
    words = role[len(COMMAND_PREFIX) :].split()
    return COMMAND_PREFIX + (words[0].lstrip("/") if words else "")


# A run stored with no role at all.
AUTO_ACTION_KEY = "auto"


def _unlisted_action(name: str, label: str) -> RunAction:
    """A registered action when ``name`` is one ("command:develop" reads like the developer run); else a gray one."""
    return RUN_ACTIONS.get(name) or RunAction(name, label, "Running", "gray")


def run_action(role: str | None, variant: str | None = None) -> RunAction:
    """The action a run with this stored role and pipeline variant performed.

    A command with no entry is named after itself ("command:health-audit" is "Health audit"), and takes the
    registered action of that name when there is one. Any other unknown role keeps its stored name. Neither has a
    running form of its own, so both read "Running" while active.
    """
    if not role:
        return RunAction(AUTO_ACTION_KEY, "Auto", "Running", "gray")
    key = VARIANT_ACTIONS.get(role, {}).get(variant or "")
    normalized = command_role(role)
    key = key or ROLE_ACTIONS.get(normalized)
    if key is not None:
        return RUN_ACTIONS[key]
    if normalized.startswith(COMMAND_PREFIX) and normalized != COMMAND_PREFIX:
        name = normalized[len(COMMAND_PREFIX) :]
        return _unlisted_action(name, name.replace("-", " ").capitalize())
    return _unlisted_action(role, role)


_LABEL_STATE_MAP: dict[str, WorkItemState] = {
    "backlog": WorkItemState.BACKLOG,
    "triaged": WorkItemState.TRIAGED,
    "researched": WorkItemState.RESEARCHED,
    "in_progress": WorkItemState.IN_PROGRESS,
    "in_review": WorkItemState.PR_AWAITING_REVIEW,
    "needs_spec": WorkItemState.NEEDS_SPEC,
    "human_only": WorkItemState.HUMAN_ONLY,
    # work_stage() puts on_qa in done, so an item must not read as untouched backlog.
    "on_qa": WorkItemState.DONE,
    "done": WorkItemState.DONE,
}


def build_action(
    action_id: str,
    label: str,
    style: str,
    handler: str,
    handler_args: dict,
) -> dict:
    return {
        "id": action_id,
        "label": label,
        "style": style,
        "handler": handler,
        "handler_args": handler_args,
    }


def _rebase_args(issue_number: int | str | None, pr_number: int | None) -> dict:
    """What a rebase is started by: the issue, or the PR itself when it links none."""
    return {"issue": str(issue_number)} if issue_number else {"pr": pr_number}


def retry_rebase_action(issue_number: int | str | None, pr_number: int | None = None) -> dict:
    """The action that restarts the rebase of the issue's PR, or of *pr_number*: the fix for a transient failure."""
    args = _rebase_args(issue_number, pr_number)
    return build_action("rebase", "Retry rebase", "warning", "trigger_rebase", args)


def address_pr_action(issue_number: int | str | None, pr_number: int) -> dict:
    """The action that runs /address-pr on *pr_number*: an agent that rebases, resolves and fixes what fails."""
    args: dict = {"command": "address-pr", "pr": pr_number}
    if issue_number:
        args["issue"] = str(issue_number)
    return build_action("address_pr", "Address PR", "warning", "run_command", args)


def get_actions(
    state: WorkItemState,
    *,
    issue_number: str | None,
    pr_number: int | None,
) -> tuple[dict | None, list[dict]]:
    """Return (primary_action, secondary_actions) for the given state."""
    i = issue_number or ""
    p = pr_number or 0

    def agent(aid: str, label: str, style: str, role: str) -> dict:
        args: dict = {"role": role}
        if i:
            args["issue"] = i
        if p:
            args["pr"] = p
        return build_action(aid, label, style, "start_agent", args)

    def cmd(aid: str, label: str, style: str, command: str, *, pr_only: bool = False) -> dict:
        args: dict = {"command": command}
        if not pr_only and i:
            args["issue"] = i
        if p:
            args["pr"] = p
        return build_action(aid, label, style, "run_command", args)

    S = WorkItemState
    review = cmd("review_pr", "Review PR", "neutral", "review-pr")
    address = cmd("address_pr", "Address PR", "neutral", "address-pr")
    integrate = cmd("integrate", "Integrate PR", "neutral", "integrate-pr")

    def rebase() -> dict | None:
        if not i and not p:
            return None
        return build_action("rebase", "Rebase", "danger", "trigger_rebase", _rebase_args(i, p))

    actions: dict[WorkItemState, tuple[dict | None, list[dict]]] = {
        S.BACKLOG: (agent("triage", "Triage", "warning", "triage"), []),
        # Parked hand-off state: the researcher only accepts TRIAGED, so no card action; harden is the exit.
        S.NEEDS_SPEC: (None, []),
        S.TRIAGED: (agent("research", "Research", "purple", "researcher"), []),
        S.RESEARCHED: (agent("develop", "Develop", "primary", "developer"), []),
        S.IN_PROGRESS: (agent("resume", "Resume", "primary", "developer"), []),
        S.PR_DRAFT: (cmd("review_pr", "Review", "neutral", "review-pr"), [address]),
        S.PR_CONFLICTED: (rebase(), [review, address]),
        S.PR_CI_RUNNING: (cmd("review_pr", "Review", "neutral", "review-pr"), [address]),
        S.PR_CI_FAILED: (cmd("address_pr", "Address PR", "danger", "address-pr"), [review]),
        S.PR_AWAITING_REVIEW: (cmd("review_pr", "Review", "success", "review-pr"), [address, integrate]),
        S.PR_SOVA_PENDING: (cmd("review_pr", "Review PR", "warning", "review-pr"), [address, integrate]),
        S.PR_SOVA_CHANGES: (agent("address_review", "Address", "warning", "developer"), [review, integrate]),
        S.PR_EXTERNAL_CHANGES: (cmd("address_pr", "Address PR", "warning", "address-pr"), [review, integrate]),
        S.PR_REVIEW_ADDRESSED: (cmd("review_pr", "Review", "purple", "review-pr"), [address, integrate]),
        # No Integrate: /integrate-pr refuses while the bot's change request stands, and only its re-review
        # (or a human dismissal) clears it. Review and Address stay available as manual actions.
        S.PR_AWAITING_BOT_REREVIEW: (None, [review, address]),
        S.PR_READY_TO_MERGE: (
            cmd("integrate", "Integrate", "success", "integrate-pr"),
            [review, address],
        ),
        S.PR_REVIEW_EXHAUSTED: (
            cmd("integrate", "Integrate", "success", "integrate-pr"),
            [review, address],
        ),
        # No primary: an agent already stopped on these findings, so another cycle is the operator's call, and so is
        # merging as it stands (a finding with no review thread has nothing on GitHub to resolve).
        S.PR_NEEDS_DECISION: (None, [address, review, integrate]),
        S.MERGED: (cmd("after_merge", "Post-Merge", "purple", "after-merge"), []),
        # Another login's PR: read-only, every action here would write to it.
        S.PR_OWNED_BY_OTHER: (None, []),
    }
    return actions.get(state, (None, []))


# The states an issue is in before it has a PR: its next step is an agent run (triage, research, develop, resume).
_START_STATES = frozenset(
    {WorkItemState.BACKLOG, WorkItemState.TRIAGED, WorkItemState.RESEARCHED, WorkItemState.IN_PROGRESS}
)


def start_action(state: str, issue_number: int | str | None) -> dict | None:
    """The agent run that moves an issue in *state* on, as a ``start_agent`` action, or None when no run does.

    The same action ``get_actions()`` gives the state, so a card's Start button runs the agent the issue's stage
    calls for (Research on a triaged issue) instead of always a developer. None for a state with a PR, a parked
    one (needs_spec), a human-only or a done issue, and an unknown state.
    """
    try:
        item_state = WorkItemState(state)
    except ValueError:
        return None
    if item_state not in _START_STATES:
        return None
    primary, _ = get_actions(item_state, issue_number=str(issue_number) if issue_number else None, pr_number=None)
    return primary if primary and primary.get("handler") == "start_agent" else None


@dataclass(frozen=True, kw_only=True)
class PRFacts:
    """Pure snapshot of everything resolve_next_action() needs to decide a PR's next action.

    Built by the caller (dashboard or supervisor) from already-fetched data;
    resolve_next_action() itself performs no I/O. kw_only=True so inserting a new field
    anywhere in this list (as merge_state was, #1109) can never silently shift a value
    into the wrong same-typed field at a positional call site.
    """

    running_agent: bool
    pr_state: str  # "OPEN" | "MERGED" | "CLOSED"
    is_draft: bool
    mergeable: str  # "MERGEABLE" | "CONFLICTING" | "UNKNOWN"
    # GitHub mergeStateStatus: CLEAN|BEHIND|BLOCKED|DIRTY|UNSTABLE|HAS_HOOKS|DRAFT|UNKNOWN, "" when not fetched
    merge_state: str
    ci_status: str  # "" | "pending" | "running" | "passed" | "failed" | "none"
    head_sha: str
    sova_verdict: str | None  # "approve" | "revise" | "block" | "post_failed" | None
    sova_verdict_sha: str | None  # commit SHA the verdict was anchored to (#987)
    sova_verdict_addressed: bool  # True once an address cycle superseded this verdict (#988)
    external_changes_requested: bool  # standing CHANGES_REQUESTED from a bot/human, not dismissed
    thread_signal: str  # "clear" | "pending" | "unknown" (#989, three-valued)
    external_reviews_enabled: bool
    address_cycles: int  # completed address-review runs for this PR (0 when no PR exists yet)
    max_address_cycles: int  # pipeline.max_address_review_cycles; 0 means unlimited
    # Those of address_cycles that are the pre-push review's own while no review is on the PR yet (else 0).
    pre_push_cycles: int = 0
    # True when resolve_sova_verdict() could not fetch the review history at all (GitHub
    # unreachable), distinct from "no review yet": address_cycles is meaningless (defaults
    # to 0) in this case, so review_budget_exhausted must fail closed on this flag the same
    # way agent_handoff.py's circuit breaker already does, rather than reading "0 cycles".
    review_history_unresolved: bool = False
    # True when the history was fetched but is longer than the last-100 window (implies review_history_unresolved).
    # Permanent, unlike an outage: a retry cannot clear it, so the resolver treats the budget as exhausted.
    review_history_truncated: bool = False
    # True when the verdict's only blocking finding is the incomplete-review cap (part of the diff was never
    # reviewed): an address cycle cannot fix that, so a standing verdict routes to a manual re-review instead.
    sova_review_incomplete: bool = False
    # True when the only standing change request is a bot's on an older commit, its threads resolved
    # (computed_state awaiting_bot_rereview): GitHub still counts it, so the PR must not route to Integrate.
    bot_rereview_pending: bool = False
    # The PR author's login and the login this project acts as (#1594). The resolver offers no write action on a
    # PR whose known author is another login; either left empty (a caller with no author, or
    # supervisor.respect_ownership off) keeps the routing exactly as before.
    pr_author: str = ""
    github_user: str = ""
    # review.final_fix_pass_max_lines while review.final_fix_pass is on, None while it is off (#1736): None keeps
    # every route exactly as before, and 0 is a legitimate limit (a pass that changed a line is re-reviewed).
    final_fix_pass_max_lines: int | None = None
    # parse_review_history()'s final-pass facts: the advisory findings of the approval, whether the PR's one final
    # pass already ran, and whether the current head is such a pass within the limit (final_pass_accepted()).
    sova_advisory_count: int = 0
    final_pass_used: bool = False
    final_pass_accepted: bool = False
    # True when the project runs its full suite on ci.full_suite_label and the PR does not carry it yet: GitHub
    # reports BLOCKED (a required check is missing) until /integrate-pr adds the label and that run passes.
    full_suite_owed: bool = False
    # How many findings the last address cycle left for the operator that still wait on this head, 0 while any other
    # thread is open (waiting_on_operator()).
    waiting_findings: int | None = 0  # None: unread threads or history, so unknown
    answered_findings: int = 0  # how many of them the operator answered, so they wait for a run, not for a person


@dataclass(frozen=True)
class Resolution:
    state: WorkItemState
    action_id: str | None  # e.g. "integrate", "address_review", "review_pr", "rebase"
    reason_chain: tuple[str, ...]  # every rule name evaluated, last entry is the match
    # unmet merge preconditions at resolution time (empty when none, or when there's no PR);
    # attached to the secondary Integrate action so the dashboard's confirm dialog can list them
    merge_blockers: tuple[str, ...] = ()


def _budget_exhausted(facts: PRFacts) -> bool:
    """True when the PR's address cycles used the budget up. The pre-push review's own cycle counts only once a
    review is on the PR: Integrate would otherwise merge code no review on the PR approved."""
    if facts.max_address_cycles <= 0:
        return False
    if facts.review_history_truncated:
        return True
    return facts.address_cycles - facts.pre_push_cycles >= facts.max_address_cycles


def _verdict_is_stale(facts: PRFacts) -> bool:
    """True when the verdict is anchored to an older commit than the current head.

    A verdict anchored to an older commit has been superseded by new pushes and
    not yet re-reviewed: resolve_next_action() treats it as "no current review"
    rather than acting on stale findings. An unanchored verdict (either sha
    unknown) is reported as fresh, not stale, since there is nothing to compare.
    """
    return (
        facts.sova_verdict is not None
        and bool(facts.sova_verdict_sha)
        and bool(facts.head_sha)
        and facts.sova_verdict_sha != facts.head_sha
    )


def final_pass_accepted(verdict: dict, *, head_sha: str | None, max_lines: int | None) -> bool:
    """True when the PR head is a final fix pass small enough to merge without a re-review (#1736).

    *verdict* is ``parse_review_history()``'s answer and *max_lines* :func:`final_fix_pass_limit`. The pass must be
    the PR's first address cycle after an approval with advisory findings (one after an approval with none, an
    external review's fix, is no final pass), anchored to the current head (a later push is re-reviewed), with a
    size within the limit. An unknown size (a marker without one, a comparison that failed) is never small.
    """
    if max_lines is None or verdict.get("verdict") != "addressed" or verdict.get("final_pass_repeat"):
        return False
    lines = verdict.get("addressed_lines")
    return (
        verdict.get("addressed_after") == "approve"
        and int(verdict.get("advisory_count") or 0) > 0
        and names_commit(verdict.get("addressed_sha"), head_sha)
        and lines is not None
        and lines <= max_lines
    )


def names_commit(anchor: str | None, head_sha: str | None) -> bool:
    """True when a marker's ``anchor``, which may be abbreviated, names the commit ``head_sha``; False when unknown."""
    named, head = (anchor or "").lower(), (head_sha or "").lower()
    return bool(named and head) and (head.startswith(named) or named.startswith(head))


def waiting_on_operator(verdict: dict, pr_data: dict) -> list[dict] | None:
    """The findings the PR's last address cycle left for the operator that still wait, or [] when other work is open.

    *verdict* is ``parse_review_history()``'s answer and *pr_data* the enriched PR row. They wait only on the head
    their summary names, and only while every open thread is one of theirs: a thread raised since is work for an
    agent. The thread ids decide, never the counts, which one resolved and one new thread leave unchanged. None
    means findings were left on this head but the threads could not be read, so what waits is unknown. A finding
    with review threads is settled once all are resolved; one with none waits for a new head or a later decision.
    """
    waiting = verdict.get("waiting_findings") or []
    listed = pr_data.get("unresolved_thread_ids")
    if not waiting or not names_commit(verdict.get("waiting_sha"), pr_data.get("head_sha")):
        return []
    if listed is None:
        return None
    unresolved = set(listed)
    if unresolved - {thread for row in waiting for thread in row["thread_ids"]}:
        return []
    return [row for row in waiting if not row["thread_ids"] or unresolved & set(row["thread_ids"])]


def _operator_decision_pending(facts: PRFacts) -> bool:
    """True when the findings left for the operator are, or may be (unread threads), what the PR waits for.

    A change request that stands (SOVA's on this head, or an external reviewer's, a bot's on an older commit
    included) comes first: it is work, or a wait, of its own that no decision on these findings clears.
    """
    return (
        facts.waiting_findings != 0
        and not _has_standing_sova_changes(facts)
        and not facts.external_changes_requested
        and not facts.bot_rereview_pending
    )


def _final_pass_due(facts: PRFacts) -> bool:
    """True when a current approval has advisory findings, no final pass ran and the budget has a cycle to spare."""
    return (
        facts.final_fix_pass_max_lines is not None
        and facts.sova_verdict == "approve"
        and not facts.sova_verdict_addressed
        and not _verdict_is_stale(facts)
        and facts.sova_advisory_count > 0
        and not facts.final_pass_used
        # A pass on the last cycle would leave the approved PR exhausted instead of ready to merge.
        and (facts.max_address_cycles <= 0 or facts.address_cycles + 1 < facts.max_address_cycles)
    )


def _has_standing_sova_changes(facts: PRFacts) -> bool:
    """True when a SOVA revise/block verdict still stands against the current head.

    Shared by the ladder's "sova_standing_changes" rule and its renderer so the
    two cannot describe different conditions.
    """
    return (
        facts.sova_verdict in ("revise", "block") and not facts.sova_verdict_addressed and not _verdict_is_stale(facts)
    )


# GitHub mergeStateStatus values grouped by whether the merge button works.
# BEHIND merges successfully (the base branch just moved on; /integrate-pr
# Phase 2 already rebases before merging). UNSTABLE also merges successfully:
# per GitHub's documented mergeStateStatus semantics it means only
# *non-required* status checks haven't passed, so the merge button still
# works and it belongs with the mergeable states, not the blocked ones. BLOCKED
# is the one state the ladder surfaces as "GitHub blocks merging" (a required
# check or review is missing); DIRTY/DRAFT are handled by their own earlier
# rules but never merge either. DRAFT is included here defensively: a draft PR
# is normally caught by the earlier `draft` rule (via `facts.is_draft`), but if
# some future caller reaches `_github_will_merge()` through a path that
# bypasses that rule, `merge_state == "DRAFT"` still forces this to return
# False rather than falling through to a possibly-stale `mergeable` value
# (spec edge case 3).
_MERGE_STATES_MERGEABLE = frozenset({"CLEAN", "BEHIND", "HAS_HOOKS", "UNSTABLE"})
_MERGE_STATES_BLOCKED_BY_GITHUB = frozenset({"BLOCKED"})
_MERGE_STATES_UNMERGEABLE = _MERGE_STATES_BLOCKED_BY_GITHUB | {"DIRTY", "DRAFT"}


def _deciding_merge_state(facts: PRFacts) -> str:
    """The PR's merge state, or "" (`mergeable` decides) for a BLOCKED while the PR still owes its full suite.

    /integrate-pr supplies that itself, by adding the label that starts the run. Another reason hidden behind the
    same BLOCKED shows once the label is on, so a wrong guess costs one Integrate, never a loop.
    """
    if facts.full_suite_owed and facts.merge_state in _MERGE_STATES_BLOCKED_BY_GITHUB:
        return ""
    return facts.merge_state


def _github_will_merge(facts: PRFacts) -> bool:
    """True when GitHub's own merge button would work for this PR, or will once Integrate ran its full suite.

    An unknown or unfetched merge_state ("UNKNOWN" or "") falls back to the
    older `mergeable` field: GitHub returns UNKNOWN while it is still
    recomputing mergeStateStatus (observed as three consecutive UNKNOWN reads on
    a genuinely CLEAN PR right after a push), so falling back rather than
    blocking avoids flapping between ready/not-ready across polls during that
    recompute window.
    """
    merge_state = _deciding_merge_state(facts)
    if merge_state in _MERGE_STATES_MERGEABLE:
        return True
    if merge_state in _MERGE_STATES_UNMERGEABLE:
        return False
    return facts.mergeable == "MERGEABLE"


# One sentence per unmet merge condition, keyed by the fact's value; a value missing from a table falls back to a
# sentence that names it, so a new verdict, CI status or merge state still reads as a sentence, never as a gap.
_VERDICT_BLOCKERS: dict[str | None, str] = {
    None: "SOVA has not reviewed this PR yet.",
    "revise": "SOVA's review asked for changes.",
    "block": "SOVA's review blocked this PR.",
    "post_failed": "SOVA's review could not be posted to the PR.",
}
_THREAD_BLOCKERS = {
    "pending": "Some review threads are still unresolved.",
    "unknown": "The review threads could not be checked.",
}
_CI_BLOCKERS = {
    "": "The CI status could not be checked.",
    "pending": "CI checks have not finished.",
    "running": "CI checks have not finished.",
    "failed": "CI checks are failing.",
}
_MERGE_STATE_BLOCKERS = {
    "BLOCKED": "GitHub blocks merging this PR (a required check or review is missing).",
    "DIRTY": "This PR has merge conflicts with its base branch.",
    "DRAFT": "This PR is still a draft.",
}
_MERGEABLE_BLOCKERS = {
    "CONFLICTING": "This PR has merge conflicts with its base branch.",
    "UNKNOWN": "GitHub has not finished checking whether this PR can be merged.",
    "": "GitHub has not reported whether this PR can be merged.",
}


def answered_count(rows: Iterable[dict]) -> int:
    """How many of :func:`waiting_on_operator`'s rows the operator answered, for a run that has not acted on them."""
    return sum(1 for row in rows if row.get("answer"))


def waiting_clause(count: int, answered: int = 0) -> str:
    """What ``count`` waiting findings wait for, the one wording every card, reason, feed line and notice uses.

    The operator's decision while one of them is not ``answered``, and only a rerun once all are.
    """
    undecided = count - answered
    if answered and undecided <= 0:
        return "Your answer waits for a rerun" if answered == 1 else "Your answers wait for a rerun"
    return "1 finding waits for your decision" if undecided == 1 else f"{undecided} findings wait for your decision"


def _waiting_blockers(facts: PRFacts) -> list[str]:
    """The merge blocker for findings left for the operator, or for not knowing whether there are any."""
    if facts.waiting_findings is None:
        return ["Could not check whether findings wait for your decision."]
    return [f"{waiting_clause(facts.waiting_findings, facts.answered_findings)}."] if facts.waiting_findings else []


def _unmet_merge_conditions(facts: PRFacts) -> list[str]:
    """Every merge precondition the PR currently fails, one sentence each.

    Empty means the PR satisfies all of them. Shared by three consumers that must
    never diverge: the ladder's "ready_to_merge" rule, its renderer
    (_fact_ready_to_merge), and Resolution.merge_blockers -> _attach_merge_blockers()
    -> the dashboard's confirm dialog, which lists them under "This PR is not fully
    ready to merge." Because of that third consumer, every string here is a
    standalone, user-facing sentence ending in a period, not resolver jargon. The
    GitHub-merge-state message mirrors _github_will_merge()'s own branching
    exactly (merge_state when it is one of the recognised unmergeable states,
    mergeable otherwise) rather than an `or` chain over both fields, so the
    reported field is always the one that actually decided the outcome.
    """
    unmet: list[str] = []
    # A missing fact can arrive as None or as "", so each lookup normalizes both to the one key its table holds.
    # A small final fix pass stands in for the approval it followed (#1736).
    verdict = "approve" if facts.final_pass_accepted else (facts.sova_verdict or None)
    if verdict != "approve":
        unmet.append(_VERDICT_BLOCKERS.get(verdict, f"SOVA's review verdict is {verdict}, not approve."))
    if facts.external_changes_requested:
        unmet.append("An external reviewer has requested changes.")
    if facts.bot_rereview_pending:
        unmet.append("A bot's change request on an older commit still stands until the bot re-reviews.")
    threads = facts.thread_signal or "unknown"
    if threads != "clear":
        unmet.append(_THREAD_BLOCKERS.get(threads, f"The review threads are {threads}."))
    unmet.extend(_waiting_blockers(facts))
    ci_status = facts.ci_status or ""
    if ci_status not in ("passed", "none"):
        unmet.append(_CI_BLOCKERS.get(ci_status, f"CI checks have not passed (status: {ci_status})."))
    if not _github_will_merge(facts):
        if _deciding_merge_state(facts) in _MERGE_STATES_UNMERGEABLE:
            unmet.append(
                _MERGE_STATE_BLOCKERS.get(facts.merge_state, f"GitHub cannot merge this PR ({facts.merge_state}).")
            )
        else:
            mergeable = facts.mergeable or ""
            unmet.append(_MERGEABLE_BLOCKERS.get(mergeable, f"GitHub cannot merge this PR ({mergeable})."))
    return unmet


def resolve_next_action(facts: PRFacts) -> Resolution:
    """Pure, ordered, first-match-wins resolver for a PR's next action.

    Both the dashboard (compute_work_item_state()) and the supervisor
    (_refine_in_review_action()) delegate to this single function so they
    cannot disagree about what a work item should do next. No I/O.
    """
    chain: list[str] = []
    merge_blockers = tuple(_unmet_merge_conditions(facts))

    def resolved(state: WorkItemState, action_id: str | None) -> Resolution:
        return Resolution(state, action_id, tuple(chain), merge_blockers)

    chain.append("agent_running")
    if facts.running_agent:
        return resolved(WorkItemState.AGENT_RUNNING, None)

    chain.append("merged")
    if facts.pr_state == "MERGED":
        return resolved(WorkItemState.MERGED, None)

    # Ahead of every rule that routes to a write (rebase, address, review, integrate): another login's PR is shown
    # read-only, and action_id None parks the supervisor rather than spawning on it.
    chain.append("owned_by_other")
    if pr_owned_by_other(facts.pr_author, facts.github_user):
        return resolved(WorkItemState.PR_OWNED_BY_OTHER, None)

    chain.append("conflicting")
    if facts.mergeable == "CONFLICTING" or facts.merge_state == "DIRTY":
        return resolved(WorkItemState.PR_CONFLICTED, "rebase")

    chain.append("draft")
    if facts.is_draft:
        return resolved(WorkItemState.PR_DRAFT, None)

    chain.append("ci_failed")
    if facts.ci_status == "failed":
        return resolved(WorkItemState.PR_CI_FAILED, "address_pr")

    chain.append("ci_running")
    if facts.ci_status in ("pending", "running"):
        return resolved(WorkItemState.PR_CI_RUNNING, None)

    # The address-review budget is a hard cap: once exhausted, nothing short
    # of a conflict, a draft, or red/pending CI (all evaluated above) keeps
    # the PR cycling through address_review/address_pr. This outranks every
    # verdict- and thread-based rule below, including a standing revise/block
    # verdict, so the loop actually stops rather than spawning one more cycle.
    # A pending bot re-review is the one exception: it holds the PR in
    # PR_AWAITING_BOT_REREVIEW instead of routing it to Integrate.
    # An unreadable review history makes the cycle count unknown, not exhausted: hold the PR for the user
    # (action_id None parks the supervisor at CHECKPOINT_NEEDED, and the dashboard offers a manual re-review)
    # rather than route to Integrate, which would auto-merge on a verdict nobody could read.
    chain.append("review_history_unresolved")
    # A truncated history (more than 100 reviews) is the exception: it never clears on a retry and is far past any
    # budget, so it falls through to the exhausted route below instead of holding the PR forever.
    if facts.max_address_cycles > 0 and facts.review_history_unresolved and not facts.review_history_truncated:
        return resolved(WorkItemState.PR_AWAITING_REVIEW, None)

    # Ahead of the budget: the operator is asked about these findings by name, and "budget exhausted" would hide what
    # they have to decide. Ahead of the unresolved threads too, which are exactly these. action_id None parks the
    # supervisor, since the last cycle stopped on them on purpose and another would stop there again.
    chain.append("operator_decision_pending")
    if _operator_decision_pending(facts):
        # Unknown holds without a run, and without claiming a decision is owed.
        unknown = facts.waiting_findings is None
        return resolved(WorkItemState.PR_AWAITING_REVIEW if unknown else WorkItemState.PR_NEEDS_DECISION, None)

    chain.append("review_budget_exhausted")
    if _budget_exhausted(facts):
        # #1358 outranks the budget's Integrate: /integrate-pr refuses while a bot's change request stands, so
        # an exhausted PR waits for the bot's re-review first and offers Integrate once it lands.
        if facts.bot_rereview_pending:
            chain.append("bot_rereview_pending")
            return resolved(WorkItemState.PR_AWAITING_BOT_REREVIEW, None)
        return resolved(WorkItemState.PR_REVIEW_EXHAUSTED, "integrate")

    # A stale verdict falls through to "no current review" (rule 10).
    verdict_stale = _verdict_is_stale(facts)

    chain.append("sova_standing_changes")
    if _has_standing_sova_changes(facts):
        if facts.sova_review_incomplete:
            # Only a review gap stands: an address cycle cannot fix an unreviewed chunk and would spend
            # one of max_address_cycles. action_id None parks the supervisor at CHECKPOINT_NEEDED, and the
            # dashboard's PR_AWAITING_REVIEW buttons offer the manual re-review.
            return resolved(WorkItemState.PR_AWAITING_REVIEW, None)
        return resolved(WorkItemState.PR_SOVA_CHANGES, "address_review")

    chain.append("sova_verdict_stale")
    # No direct match: a stale verdict falls through to "no current review" (below).

    # External change requests and unresolved threads are concrete work that a
    # re-review or first review would only re-discover, so they are evaluated
    # before the "addressed" and "no review" routes to review_pr. A fresh bot
    # CHANGES_REQUESTED posted after an address cycle used to be hidden behind
    # PR_REVIEW_ADDRESSED and the PR sat with a Review button while two
    # unresolved threads gated integration.
    chain.append("external_changes_or_unresolved_threads")
    if facts.external_changes_requested or facts.thread_signal in ("pending", "unknown"):
        return resolved(WorkItemState.PR_EXTERNAL_CHANGES, "address_pr")

    # A small final fix pass falls through to the merge rules below, as the approval it followed would.
    chain.append("sova_verdict_addressed")
    if facts.sova_verdict_addressed and not facts.final_pass_accepted:
        return resolved(WorkItemState.PR_REVIEW_ADDRESSED, "review_pr")

    chain.append("no_sova_review")
    if (facts.sova_verdict is None and not facts.final_pass_accepted) or verdict_stale:
        state = WorkItemState.PR_SOVA_PENDING if facts.external_reviews_enabled else WorkItemState.PR_AWAITING_REVIEW
        return resolved(state, "review_pr")

    # GitHub keeps a bot's CHANGES_REQUESTED standing after a new commit, and /integrate-pr refuses to merge over
    # it, so routing to Integrate would spawn a merge that always fails. action_id is None: a SOVA review posts
    # COMMENT and cannot clear it, so only the bot's re-review (AddressExternalFindingsStep posts the trigger) or
    # a human dismissal moves the PR on. Ahead of merge_blocked_by_github so the reason chain names the bot review.
    chain.append("bot_rereview_pending")
    if facts.bot_rereview_pending:
        return resolved(WorkItemState.PR_AWAITING_BOT_REREVIEW, None)

    # Behind the budget rule (an exhausted budget never reaches here) and every rule that holds the PR for other
    # work: one address cycle fixes the approval's advisory findings before Integrate.
    chain.append("final_fix_pass")
    if _final_pass_due(facts):
        return resolved(WorkItemState.PR_SOVA_CHANGES, "address_review")

    chain.append("merge_blocked_by_github")
    if _deciding_merge_state(facts) in _MERGE_STATES_BLOCKED_BY_GITHUB:
        # action_id is None on purpose: a SOVA review is always posted with
        # event="COMMENT" (see ReviewerRole._post_review), so re-reviewing can
        # never satisfy a branch-protection approval requirement nor turn a
        # failing non-required check green. Emitting "review_pr" here would let
        # the supervisor spawn a reviewer on every poll cycle for a PR no
        # review can unblock; None routes it to CHECKPOINT_NEEDED for a human
        # instead. The dashboard is unaffected: its buttons come from
        # get_actions(state), not from action_id.
        return resolved(WorkItemState.PR_AWAITING_REVIEW, None)

    chain.append("ready_to_merge")
    if not merge_blockers:
        return resolved(WorkItemState.PR_READY_TO_MERGE, "integrate")

    chain.append("awaiting_review")
    return resolved(WorkItemState.PR_AWAITING_REVIEW, "review_pr")


def _short_sha(sha: str | None) -> str:
    """First 7 characters of a commit SHA, or 'unknown' when empty/None."""
    return sha[:7] if sha else "unknown"


def _fact_agent_running(facts: PRFacts) -> str:
    return "an agent is currently running" if facts.running_agent else "no agent is currently running"


def _fact_merged(facts: PRFacts) -> str:
    return f"PR state is {facts.pr_state}"


def _fact_owned_by_other(facts: PRFacts) -> str:
    if pr_owned_by_other(facts.pr_author, facts.github_user):
        return f"PR is owned by {facts.pr_author} (not {facts.github_user}): read-only"
    if not facts.pr_author or not facts.github_user:
        return "PR ownership is not checked"
    return f"PR is owned by {facts.pr_author}"


def _fact_conflicting(facts: PRFacts) -> str:
    if facts.mergeable == "CONFLICTING":
        return "PR has merge conflicts"
    if facts.merge_state == "DIRTY":
        return "GitHub reports the PR as DIRTY (needs a manual merge)"
    if facts.mergeable == "UNKNOWN":
        return "mergeable status is unknown"
    return f"PR mergeable status is {facts.mergeable}"


def _fact_draft(facts: PRFacts) -> str:
    return "PR is a draft" if facts.is_draft else "PR is not a draft"


def _fact_ci_failed(facts: PRFacts) -> str:
    if not facts.ci_status:
        return "CI status is unknown"
    if facts.ci_status == "failed":
        return "CI failed"
    return f"CI status is {facts.ci_status}"


def _fact_ci_running(facts: PRFacts) -> str:
    if not facts.ci_status:
        return "CI status is unknown"
    if facts.ci_status in ("pending", "running"):
        return f"CI is {facts.ci_status}"
    return f"CI is not pending or running (status: {facts.ci_status})"


def _fact_review_history_unresolved(facts: PRFacts) -> str:
    if facts.max_address_cycles <= 0:
        return "address-review budget is unlimited"
    if facts.review_history_truncated:
        return "address-review history is longer than the 100-review window: treated as exhausted, not held"
    if facts.review_history_unresolved:
        return "address-review history is unresolved (GitHub unreachable): holding for the user, retry the review"
    return "address-review history is resolved"


def _fact_operator_decision_pending(facts: PRFacts) -> str:
    if facts.waiting_findings is None:
        unknown = "could not check whether findings wait for your decision (review threads or history unread)"
        return unknown if _operator_decision_pending(facts) else f"{unknown}, but a change request comes first"
    if not facts.waiting_findings:
        return "no finding waits on your decision alone"
    clause = waiting_clause(facts.waiting_findings, facts.answered_findings)
    if undecided := facts.waiting_findings - facts.answered_findings:
        clause += f": the address cycle left {'it' if undecided == 1 else 'them'} on purpose"
    if _operator_decision_pending(facts):
        return f"{clause} (head {_short_sha(facts.head_sha)})"
    return f"{clause}, but a change request comes first"


def _fact_review_budget_exhausted(facts: PRFacts) -> str:
    if facts.max_address_cycles <= 0:
        return "address-review budget is unlimited"
    if facts.review_history_truncated:
        return "address-review history is longer than the 100-review window: budget treated as exhausted"
    if _budget_exhausted(facts):
        return f"address-review budget exhausted ({facts.address_cycles}/{facts.max_address_cycles} cycles)"
    if facts.pre_push_cycles and facts.address_cycles >= facts.max_address_cycles:
        return "the pre-push review's cycle does not count before the first PR review, which still runs"
    return f"address-review budget not exhausted ({facts.address_cycles}/{facts.max_address_cycles} cycles)"


def _fact_sova_standing_changes(facts: PRFacts) -> str:
    if _has_standing_sova_changes(facts):
        if facts.sova_review_incomplete:
            return (
                f"SOVA has a standing '{facts.sova_verdict}' verdict on the current head, "
                "but only because part of the diff went unreviewed: re-run the review"
            )
        return f"SOVA has a standing '{facts.sova_verdict}' verdict on the current head"
    return "no standing SOVA revise/block verdict on the current head"


def _fact_sova_verdict_stale(facts: PRFacts) -> str:
    if facts.sova_verdict is None:
        return "no SOVA verdict to compare against head"
    if not facts.sova_verdict_sha or not facts.head_sha:
        return "verdict anchor is unknown"
    if facts.sova_verdict_sha != facts.head_sha:
        return f"SOVA reviewed {_short_sha(facts.sova_verdict_sha)}, head is now {_short_sha(facts.head_sha)} (stale)"
    return f"verdict is anchored to the current head ({_short_sha(facts.head_sha)})"


def _fact_sova_verdict_addressed(facts: PRFacts) -> str:
    if facts.sova_verdict_addressed:
        return "an address cycle has superseded the review"
    return "no address cycle has run since the review"


def _fact_no_sova_review(facts: PRFacts) -> str:
    if facts.final_pass_accepted:
        return "the approval before the final fix pass stands"
    if facts.sova_verdict is None:
        return "no SOVA review exists yet"
    if _verdict_is_stale(facts):
        return "the standing SOVA verdict is stale and treated as no current review"
    return f"a current SOVA verdict exists ({facts.sova_verdict})"


def _fact_external_changes_or_unresolved_threads(facts: PRFacts) -> str:
    if facts.external_changes_requested:
        return "an external reviewer has requested changes"
    if facts.thread_signal == "unknown":
        return "review thread status is unknown"
    if facts.thread_signal == "pending":
        return "review threads are still unresolved"
    return "no external changes requested and review threads are clear"


def _fact_bot_rereview_pending(facts: PRFacts) -> str:
    if facts.bot_rereview_pending:
        return (
            "a bot's CHANGES_REQUESTED review on an older commit still stands (threads resolved): "
            "waiting for the bot to re-review, or for a human to dismiss it"
        )
    return "no stale bot change request is waiting for a re-review"


def _fact_final_fix_pass(facts: PRFacts) -> str:
    if facts.final_fix_pass_max_lines is None:
        return "the final fix pass is off"
    if facts.final_pass_accepted:
        return f"the final fix pass changed at most {facts.final_fix_pass_max_lines} line(s): no re-review"
    if facts.final_pass_used:
        return "the PR's final fix pass already ran"
    if _final_pass_due(facts):
        return f"the approval recorded {facts.sova_advisory_count} advisory finding(s): one final fix pass"
    return "no advisory findings for a final fix pass"


def _fact_merge_blocked_by_github(facts: PRFacts) -> str:
    if _deciding_merge_state(facts) in _MERGE_STATES_BLOCKED_BY_GITHUB:
        return f"GitHub blocks merging (mergeStateStatus: {facts.merge_state})"
    if facts.merge_state in _MERGE_STATES_BLOCKED_BY_GITHUB:
        return "GitHub waits for the full test suite, which Integrate starts"
    return "GitHub does not block merging"


def _fact_ready_to_merge(facts: PRFacts) -> str:
    unmet = _unmet_merge_conditions(facts)
    if not unmet:
        return "approved, threads clear, CI not blocking, and mergeable: ready to merge"
    # The ladder's other lines are lowercase fragments without a closing period, so the blocker sentences are
    # listed as clauses here rather than run together after a lowercase prefix.
    return "not ready to merge: " + "; ".join(sentence.rstrip(".") for sentence in unmet)


def _fact_awaiting_review(facts: PRFacts) -> str:
    return "no earlier rule matched; defaulting to awaiting review"


_RULE_RENDERERS: dict[str, Callable[[PRFacts], str]] = {
    "agent_running": _fact_agent_running,
    "merged": _fact_merged,
    "owned_by_other": _fact_owned_by_other,
    "conflicting": _fact_conflicting,
    "draft": _fact_draft,
    "ci_failed": _fact_ci_failed,
    "ci_running": _fact_ci_running,
    "review_history_unresolved": _fact_review_history_unresolved,
    "operator_decision_pending": _fact_operator_decision_pending,
    "review_budget_exhausted": _fact_review_budget_exhausted,
    "sova_standing_changes": _fact_sova_standing_changes,
    "sova_verdict_stale": _fact_sova_verdict_stale,
    "sova_verdict_addressed": _fact_sova_verdict_addressed,
    "no_sova_review": _fact_no_sova_review,
    "external_changes_or_unresolved_threads": _fact_external_changes_or_unresolved_threads,
    "bot_rereview_pending": _fact_bot_rereview_pending,
    "final_fix_pass": _fact_final_fix_pass,
    "merge_blocked_by_github": _fact_merge_blocked_by_github,
    "ready_to_merge": _fact_ready_to_merge,
    "awaiting_review": _fact_awaiting_review,
}


def describe_reason_chain(reason_chain: tuple[str, ...], facts: PRFacts) -> list[str]:
    """Render each rule identifier in reason_chain to one fact-phrased sentence.

    Every renderer states the PRFacts value the rule inspects, not the rule's
    pass/fail outcome, so the same renderer serves both a matching (final) entry
    and a non-matching (earlier) entry: the chain reads as an audit trail, not a
    list of negations. A rule identifier with no renderer (a future ladder rule
    added without updating this map) renders as the identifier itself, so the
    payload and template never crash on an unrecognised entry.
    """
    sentences: list[str] = []
    for rule_id in reason_chain:
        renderer = _RULE_RENDERERS.get(rule_id)
        sentences.append(renderer(facts) if renderer else rule_id)
    return sentences


def _thread_signal(pr_data: dict) -> str:
    """Classify review thread resolution as clear/pending/unknown (#989).

    Lazy import avoids pulling pr_state's git/asyncio dependencies into this
    pure-logic module at import time.
    """
    from sova.work.pr_state import get_unresolved_thread_count

    unresolved = get_unresolved_thread_count(pr_data)
    if unresolved is None:
        return "unknown"
    return "pending" if unresolved > 0 else "clear"


def build_pr_facts(
    pr_data: dict,
    sova_verdict: dict | None,
    *,
    external_reviews_enabled: bool,
    max_address_cycles: int = 0,
    github_user: str = "",
    final_fix_pass_max_lines: int | None = None,
) -> PRFacts:
    """Translate raw pr_data/sova_verdict dicts into a PRFacts snapshot.

    *github_user* is the login the project acts as, passed only while ``supervisor.respect_ownership`` is on;
    with the PR's ``author`` it lets the resolver keep another login's PR read-only. *final_fix_pass_max_lines*
    is :func:`final_fix_pass_limit` of the project's config (None while ``review.final_fix_pass`` is off).
    """
    from sova.work.verdict import TRUNCATED_KEY, UNRESOLVED_KEY

    verdict = sova_verdict or {}
    has_review = verdict.get("has_sova_review", False)
    raw_verdict = verdict.get("verdict") if has_review else None
    sova_verdict_addressed = raw_verdict == "addressed"
    # The PR service flattens author to a login; raw `gh --json author` is a {"login": ...} object.
    raw_author = pr_data.get("author")
    pr_author = (raw_author.get("login") or "") if isinstance(raw_author, dict) else (raw_author or "")

    waiting = waiting_on_operator(verdict, pr_data)
    history_unresolved = bool(verdict.get(UNRESOLVED_KEY, False))
    history_truncated = bool(verdict.get(TRUNCATED_KEY, False))
    # An unread history may hold waiting findings. A truncated one never clears on a retry, so it is not held.
    waiting_unknown = waiting is None or (history_unresolved and not history_truncated)

    return PRFacts(
        running_agent=False,
        pr_state=pr_data.get("state", "OPEN"),
        is_draft=bool(pr_data.get("is_draft", False)),
        mergeable=pr_data.get("mergeable") or "UNKNOWN",
        merge_state=pr_data.get("merge_state") or "",
        ci_status=pr_data.get("ci_status", ""),
        head_sha=pr_data.get("head_sha", ""),
        sova_verdict=None if sova_verdict_addressed else raw_verdict,
        sova_verdict_sha=verdict.get("review_head_sha") if has_review else None,
        sova_verdict_addressed=sova_verdict_addressed,
        external_changes_requested=pr_data.get("computed_state") == "changes_requested",
        bot_rereview_pending=pr_data.get("computed_state") == "awaiting_bot_rereview",
        thread_signal=_thread_signal(pr_data),
        external_reviews_enabled=external_reviews_enabled,
        # verdict.get() rather than indexing: a pre-existing cache entry written
        # before address_cycles existed has no such key, and a caller that built
        # its own verdict dict by hand (tests, the synthetic no-review default)
        # is not obliged to carry one.
        address_cycles=verdict.get("address_cycles", 0),
        max_address_cycles=max_address_cycles,
        pre_push_cycles=verdict.get("pre_push_cycles", 0),
        review_history_unresolved=history_unresolved,
        review_history_truncated=history_truncated,
        sova_review_incomplete=bool(verdict.get("review_incomplete", False)) if has_review else False,
        pr_author=pr_author if isinstance(pr_author, str) else "",
        github_user=github_user,
        final_fix_pass_max_lines=final_fix_pass_max_lines,
        sova_advisory_count=int(verdict.get("advisory_count") or 0) if has_review else 0,
        final_pass_used=bool(verdict.get("final_pass_used", False)),
        final_pass_accepted=final_pass_accepted(
            verdict, head_sha=pr_data.get("head_sha"), max_lines=final_fix_pass_max_lines
        ),
        full_suite_owed=bool(pr_data.get("full_suite_owed", False)),
        waiting_findings=None if waiting_unknown else len(waiting),
        answered_findings=0 if waiting_unknown else answered_count(waiting),
    )


def final_fix_pass_limit(config: ProjectConfig | None) -> int | None:
    """``review.final_fix_pass_max_lines`` while ``review.final_fix_pass`` is on, else None (the resolver's input)."""
    if config is None or not config.review.final_fix_pass:
        return None
    return config.review.final_fix_pass_max_lines


def compute_work_item_resolution(
    *,
    task_state: str | None,
    pr_data: dict | None,
    running_agent: dict | None,
    sova_verdict: dict | None = None,
    external_reviews_enabled: bool = True,
    max_address_cycles: int = 0,
    closed_pr_number: int | None = None,
    github_user: str = "",
    label_unbacked: bool = False,
    final_fix_pass_max_lines: int | None = None,
) -> tuple[Resolution, PRFacts | None]:
    """Compute the full Resolution plus the PRFacts it was built from (#992).

    Same priority cascade and inputs as compute_work_item_state(), but returns
    the intermediate Resolution (state, action_id, reason_chain) and PRFacts
    instead of discarding everything but the state, so callers can render the
    reason chain. Returns (Resolution(state, None, ()), None) when the ladder
    never ran (label-only item, no PR): there is no PR-routing decision to explain.

    The running-agent path builds PRFacts from pr_data (or {} when no PR is
    linked yet) and flips running_agent=True via dataclasses.replace, then calls
    resolve_next_action() normally, so the "agent_running" entry comes from the
    ladder itself rather than a second, potentially-divergent code path.

    ``max_address_cycles`` defaults to 0 (unlimited, disabling the
    review_budget_exhausted rule): a caller that failed to load config passes
    0 explicitly to fail open to the pre-budget-cap routing rather than
    inventing an exhausted state from a missing value.

    ``closed_pr_number`` is the last run's PR when it is known to be no longer open. It reclassifies
    only the label fallback that would have said PR_AWAITING_REVIEW, so a stale in-review label
    does not offer review actions on a PR that is gone. ``label_unbacked=True`` (the open-PR list and the run
    history were both read, and neither shows a PR or a run for the issue) reclassifies the same fallback to
    IN_REVIEW_NO_PR when no closed PR is known either. That proves only that no open PR links the issue and
    this project's run history holds no run or handoff for it: a PR a person opened and later closed or merged
    without a SOVA run still reads as unbacked, so the state never claims that no PR ever existed.

    ``github_user`` is the login the project acts as, or ``""`` while ``supervisor.respect_ownership`` is off:
    with it, a PR whose author is another login resolves to PR_OWNED_BY_OTHER (read-only).
    """
    if running_agent is not None or pr_data is not None:
        facts = build_pr_facts(
            pr_data or {},
            sova_verdict,
            external_reviews_enabled=external_reviews_enabled,
            max_address_cycles=max_address_cycles,
            github_user=github_user,
            final_fix_pass_max_lines=final_fix_pass_max_lines,
        )
        if running_agent is not None:
            facts = replace(facts, running_agent=True)
        return resolve_next_action(facts), facts

    if task_state is not None:
        state = _LABEL_STATE_MAP.get(task_state, WorkItemState.BACKLOG)
        if state is WorkItemState.PR_AWAITING_REVIEW and closed_pr_number is not None:
            state = WorkItemState.PR_MERGED_ISSUE_OPEN
        elif state is WorkItemState.PR_AWAITING_REVIEW and label_unbacked:
            state = WorkItemState.IN_REVIEW_NO_PR
        return Resolution(state, None, ()), None

    return Resolution(WorkItemState.BACKLOG, None, ()), None


def compute_work_item_state(
    *,
    task_state: str | None,
    pr_data: dict | None,
    running_agent: dict | None,
    sova_verdict: dict | None = None,
    external_reviews_enabled: bool = True,
    max_address_cycles: int = 0,
    closed_pr_number: int | None = None,
    label_unbacked: bool = False,
) -> WorkItemState:
    """Compute the unified dashboard state for a work item.

    Priority: running agent > PR state (via resolve_next_action()) > GitHub label.
    """
    resolution, _facts = compute_work_item_resolution(
        task_state=task_state,
        pr_data=pr_data,
        running_agent=running_agent,
        sova_verdict=sova_verdict,
        external_reviews_enabled=external_reviews_enabled,
        max_address_cycles=max_address_cycles,
        closed_pr_number=closed_pr_number,
        label_unbacked=label_unbacked,
    )
    return resolution.state


_STATE_SORT_ORDER: dict[str, int] = {
    WorkItemState.AGENT_RUNNING: 0,
    WorkItemState.SPEC_REVIEW: 1,
    WorkItemState.PR_READY_TO_MERGE: 2,
    WorkItemState.PR_REVIEW_EXHAUSTED: 2,
    WorkItemState.PR_NEEDS_DECISION: 2,
    WorkItemState.PR_CONFLICTED: 3,
    WorkItemState.PR_CI_FAILED: 3,
    WorkItemState.PR_SOVA_CHANGES: 3,
    WorkItemState.PR_EXTERNAL_CHANGES: 3,
    WorkItemState.PR_SOVA_PENDING: 3,
}


def sort_items(items: list[dict]) -> None:
    """Sort: running first, then handoff pending, then by priority."""
    items.sort(
        key=lambda i: (
            _STATE_SORT_ORDER.get(i["state"], 10),
            i["priority"],
        )
    )
