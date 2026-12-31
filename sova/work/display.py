"""The dashboard's display registry: the one label and colour token for every value a page shows.

Each table maps a value as the API or the database carries it to a `Display` (a label and a colour token). Colour
tokens are names, not CSS: the client turns a token into classes or a hex (`js/core/colors.js`), so the palette stays
in the theme and the value-to-token decision is made once, here.

Two ways out of this module:
- the work, PR, tracker, stage and history state tables are read by `sova.work.state` (`state_label()`,
  `state_color()`, `stage_label()`, ...), which attaches the label and token to each API row;
- `display_payload()` is what `base.html` emits once per page as `window.SOVA_DISPLAY`, for the values a page
  script labels or colours itself (run and step status, steps, lifecycle phases, complexity, spec status, queue actions,
  issue types, suitability modes, Settings sync statuses, supervisor decision log entries, a plan's waiting kinds,
  priorities, kinds of run).

Every value table, priorities included, has the one entry shape `{label, color}`, read on the client by
`displayEntry(table, value)`; an entry may add a `tag` (`Display`), and a priority adds its `rank` and `icon`. Steps
(a short and a running name, no colour) and the run action table have shapes of their own.

Keys are plain strings, the value an API row carries, so this module imports no enum it describes and
`sova.work.state` can read it without a cycle; tests/test_display_registry.py checks each table covers its enum.
"""

from __future__ import annotations

from dataclasses import dataclass

from sova.adapters.priority import Priority

# Every colour token a table may use. js/core/colors.js (STATE_BADGE_CLASSES, TOKEN_CLASSES, the hex lookup) and the
# badge macro in _components.html cover exactly this set (tests/test_display_registry.py).
COLOR_TOKENS = frozenset(
    {
        "gray",
        "gray-dim",
        "yellow",
        "peach",
        "green",
        "green-strong",
        "purple",
        "blue",
        "red",
        "lavender",
        "teal",
        "pink",
    }
)

# What an unregistered value is coloured.
FALLBACK_COLOR = "gray"


@dataclass(frozen=True)
class Display:
    """How one value is shown: its label and its colour token.

    `tag` is the value's form on a card that shows it away from its own heading or column, where the label alone
    would not say what it is or would not fit: a supervisor graph node's mode tag ("HUMAN"), a queue card's spec
    badge ("Spec: Approved"). A page with no `tag` to show uses the label.
    """

    label: str
    color: str
    tag: str | None = None


@dataclass(frozen=True)
class StepDisplay:
    """A pipeline step's short name (its segment of the step bar, its row on the run page) and its running form."""

    label: str
    running: str | None = None


# --- States the API attaches per row (read by sova.work.state) ------------------------------------------------------

# WorkItemState values (sova.work.state.WorkItemState).
WORK_ITEM_STATES: dict[str, Display] = {
    "backlog": Display("Backlog", "gray"),
    "needs_spec": Display("Needs Spec", "yellow"),
    "triaged": Display("Triaged", "yellow"),
    "researched": Display("Researched", "purple"),
    "in_progress": Display("In Progress", "blue"),
    "agent_running": Display("Agent Running", "yellow"),
    "pr_draft": Display("Draft PR", "gray"),
    "pr_conflicted": Display("Conflicts", "red"),
    "pr_ci_running": Display("CI Running", "yellow"),
    "pr_ci_failed": Display("CI Failed", "red"),
    "pr_awaiting_review": Display("Awaiting Review", "blue"),
    "pr_sova_changes": Display("SOVA Changes Requested", "peach"),
    "pr_external_changes": Display("Changes Requested", "peach"),
    "pr_review_addressed": Display("Review Addressed", "lavender"),
    "pr_awaiting_bot_rereview": Display("Awaiting Bot Re-review", "blue"),
    "pr_ready_to_merge": Display("Ready to Merge", "green-strong"),
    "pr_sova_pending": Display("Sova Review Pending", "peach"),
    "pr_review_exhausted": Display("Review Budget Exhausted", "peach"),
    "pr_needs_decision": Display("Needs your decision", "peach"),
    "pr_merged_issue_open": Display("PR Merged, Issue Open", "gray"),
    "pr_owned_by_other": Display("Owned by Another Login", "gray-dim"),
    "in_review_no_pr": Display("In Review, No PR", "gray"),
    "spec_review": Display("Spec Review", "peach"),
    "merged": Display("Merged", "green-strong"),
    "done": Display("Done", "green-strong"),
    "human_only": Display("Human Only", "gray-dim"),
}

# PR states that name no WorkItemState (every other PR state shows as the WorkItemState naming the same condition,
# sova.work.state._PR_STATE_WORK_ITEM). "approved" is approved with CI not green yet: a shade of its own, since Ready
# to Merge is the stronger green and the PR tracker must still tell the two apart.
PR_ONLY_STATES: dict[str, Display] = {
    "approved": Display("Approved", "green"),
}

# The TaskState values (sova/adapters/base.py) the queue, the task list and the dependency graph emit that
# WorkItemState has no member for: it folds in_review into the PR states. Neither shares a token with "in_progress"
# (blue), the state next to it in the lifecycle.
TASK_ONLY_STATES: dict[str, Display] = {
    "in_review": Display("In Review", "green"),
    "on_qa": Display("On QA", "peach"),
}

# The lane an open issue belongs in, by its SuitabilityMode value (sova.supervisor.suitability.issue_lane): who finishes
# it. A mode with no entry is no lane.
LANE_LABELS: dict[str, str] = {
    "autonomous": "SOVA work",
    "interactive": "Interactive",
    "human": "Human only",
}

# WorkStage values: the Work board's columns.
WORK_STAGES: dict[str, Display] = {
    "next": Display("Up next", "blue"),
    "queued": Display("Queued", "lavender"),
    "running": Display("Running", "yellow"),
    "review": Display("In review", "purple"),
    "needs": Display("Needs you", "peach"),
    "interactive": Display(LANE_LABELS["interactive"], "teal"),
    "human": Display(LANE_LABELS["human"], "gray-dim"),
    "unsorted": Display("Not sorted", "gray"),
    "blocked": Display("Blocked", "gray-dim"),
    "done": Display("Done today", "green"),
}

# HistoryState values: one row of the grouped run history.
HISTORY_STATES: dict[str, Display] = {
    "merged": Display("Merged", "green-strong"),
    "failed": Display("Failed", "red"),
    "needs_approval": Display("Needs your approval", "peach"),
    "waiting_fixes": Display("Waiting for fixes", "yellow"),
    "waiting_review": Display("Waiting for review", "blue"),
    "stopped": Display("Stopped", "gray-dim"),
    "finished": Display("Finished", "gray"),
}

# --- Kinds of run ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunAction:
    """What a kind of run is called: its action name, its running form, and its colour token."""

    key: str
    label: str
    running: str
    color: str


# One name per kind of run, shown by the run history, agent cards, kanban, log viewer and run detail page
# (sova.work.state.run_action() resolves a stored role to one). The colours are the role colours the agent cards
# always used, split so that every kind that can run at the same time reads differently: developer blue, address
# review pink, reviewer green, integrate teal, researcher purple, planner lavender, triage yellow.
# Planner lavender and developer blue are the closest pair of hues, so the badge text, not the hue alone, tells them
# apart; issue #1648 fixes the choice.
RUN_ACTIONS: dict[str, RunAction] = {
    a.key: a
    for a in (
        RunAction("develop", "Develop", "Developing", "blue"),
        RunAction("address-review", "Address review", "Addressing", "pink"),
        RunAction("review", "Review", "Reviewing", "green"),
        RunAction("integrate", "Integrate", "Integrating", "teal"),
        RunAction("research", "Research", "Researching", "purple"),
        RunAction("plan", "Plan", "Planning", "lavender"),
        RunAction("rebase", "Rebase", "Rebasing", "gray"),
        RunAction("triage", "Triage", "Triaging", "yellow"),
        RunAction("spec", "Spec", "Writing Spec", "gray"),
        RunAction("after-merge", "After merge", "Cleaning up", "gray"),
    )
}

# Stored role -> action. A command role is keyed by its bare name ("command:integrate-pr"); command_role() strips the
# leading slash and arguments an older run stored ("command:/integrate-pr 524").
ROLE_ACTIONS: dict[str, str] = {
    "developer": "develop",
    "reviewer": "review",
    "researcher": "research",
    "planner": "plan",
    "triage": "triage",
    "supervisor:rebase": "rebase",
    "command:address-pr": "address-review",
    "command:review-pr": "review",
    "command:integrate-pr": "integrate",
    "command:spec": "spec",
    "command:after-merge": "after-merge",
}

# A role whose action also depends on the run's pipeline variant: a developer run on the address-review pipeline.
VARIANT_ACTIONS: dict[str, dict[str, str]] = {"developer": {"address_review": "address-review"}}


# --- Values page scripts label or colour themselves (emitted as window.SOVA_DISPLAY) --------------------------------

_IN_PROGRESS = "In progress"

# A run's status: TaskStatus values (sova.core.state), interrupted and stopped included, and an oversight cycle's
# error (OversightRunStatus). Active statuses are green, the three that wait on something outside
# the run peach. Every run status pill and badge reads this table, the Work board's last run and the Oversight runs
# included.
RUN_STATUSES: dict[str, Display] = {
    "pending": Display("Pending", "gray"),
    "running": Display("Running", "green"),
    "assessing": Display("Assessing", "green"),
    "researched": Display("Researched", "green"),
    "in_progress": Display(_IN_PROGRESS, "green"),
    "developing": Display("Developing", "green"),
    "reviewing": Display("Reviewing", "green"),
    "committing": Display("Committing", "green"),
    "addressing_review": Display("Addressing review", "green"),
    "pushing": Display("Pushing", "green"),
    "pr_created": Display("PR created", "green"),
    "ci_monitoring": Display("CI monitoring", "peach"),
    # Not a stored status: a running run whose current step waits on something outside it (CI, external reviews, a
    # handoff), which its status badge colours apart from the run's own status.
    "waiting": Display("Waiting", "peach"),
    "automated_review": Display("Automated review", "peach"),
    "awaiting_approval": Display("Awaiting approval", "peach"),
    "done": Display("Done", "blue"),
    "failed": Display("Failed", "red"),
    "rejected": Display("Rejected", "red"),
    "interrupted": Display("Interrupted", "red"),
    "error": Display("Error", "red"),
    "paused": Display("Paused", "purple"),
    "stopped": Display("Stopped", "purple"),
}

# Every pipeline step (sova/core/steps): `label` names its segment of the step bar and its row on the run page,
# `running` the step in a run's status badge ("Running: Developing").
STEPS: dict[str, StepDisplay] = {
    "sync": StepDisplay("Sync", "Syncing"),
    "assess": StepDisplay("Assess", "Assessing"),
    "create_worktree": StepDisplay("Worktree", "Creating worktree"),
    "capture_baseline": StepDisplay("Baseline", "Capturing baseline"),
    "develop": StepDisplay("Develop", "Developing"),
    "check_new_code": StepDisplay("New code", "Checking new code"),
    "check_new_code_rules": StepDisplay("New code rules", "Re-checking new code rules"),
    "commit": StepDisplay("Commit", "Committing"),
    "validate": StepDisplay("Validate", "Validating"),
    "review": StepDisplay("Review", "Reviewing its own diff"),
    "revalidate": StepDisplay("Revalidate", "Validating the review fixes"),
    "push": StepDisplay("Push", "Pushing"),
    "create_pr": StepDisplay("PR", "Creating PR"),
    "post_review_summary": StepDisplay("Review summary", "Posting the review summary"),
    "wait_for_external_reviews": StepDisplay("Ext Reviews", "Reviews"),
    "address_external_findings": StepDisplay("Address Ext", "Addressing findings"),
    "monitor_ci": StepDisplay("CI", "CI checks"),
    "address_sonarcloud_findings": StepDisplay("Sonar", "SonarCloud findings"),
    "confidence_score": StepDisplay("Confidence", "Scoring confidence"),
    "handoff_to_reviewer": StepDisplay("Handoff", "Handoff"),
    "rebase": StepDisplay("Rebase", "Rebasing"),
    "address_review": StepDisplay("Address", "Addressing review"),
    "resolve_external_reviews": StepDisplay("Resolve", "Resolving reviews"),
    "resolve_review_threads": StepDisplay("Threads", "Resolving threads"),
    "refresh_pr_body": StepDisplay("PR Body", "Refreshing PR body"),
    "handoff_to_user": StepDisplay("Handoff", "Handoff"),
    "fetch_task": StepDisplay("Fetch", "Fetching task"),
    "research": StepDisplay("Research", "Researching"),
    "spec": StepDisplay("Spec", "Writing spec"),
    "ensure_worktree": StepDisplay("Worktree", "Ensuring worktree"),
    "rearrange_commits": StepDisplay("Rearrange"),
}

# A step execution's status (StepExecution.status) on the step bar and the run page.
STEP_STATUSES: dict[str, Display] = {
    "done": Display("Done", "green"),
    "passed": Display("Passed", "green"),
    "failed": Display("Failed", "red"),
    "error": Display("Error", "red"),
    "gate_failed": Display("Gate failed", "yellow"),
    "running": Display("Running", "blue"),
    "in_progress": Display(_IN_PROGRESS, "blue"),
    "skipped": Display("Skipped", "gray-dim"),
}

# LifecyclePhase values (sova.core.state) plus the terminal current_phase values done and abandoned
# (sova/runs/issue_lifecycle.py), and failed, which the lifecycle page shows as a phase. Only the label is read: the
# lifecycle page colours a phase by its status (PHASE_STATUSES), so the gray here is just the entry's required token
# and recolouring a phase here changes nothing on screen.
LIFECYCLE_PHASES: dict[str, Display] = {
    "development": Display("Development", "gray"),
    "post_pr": Display("Post-PR", "gray"),
    "review": Display("Review", "gray"),
    "address_review": Display("Address Review", "gray"),
    "integrate": Display("Integrate", "gray"),
    "post_merge": Display("Post-Merge", "gray"),
    "done": Display("Done", "gray"),
    "abandoned": Display("Abandoned", "gray"),
    "failed": Display("Failed", "gray"),
}

# PhaseStatus values (sova.core.state): a lifecycle phase's status.
PHASE_STATUSES: dict[str, Display] = {
    "pending": Display("Pending", "gray-dim"),
    "active": Display("Active", "blue"),
    "completed": Display("Completed", "green"),
    "failed": Display("Failed", "red"),
    "stopped": Display("Stopped", "purple"),
    "skipped": Display("Skipped", "gray-dim"),
}

# ComplexityTier values (sova.llm.complexity), the tiers triage, specs and the launch modal show: a ramp from green to
# red, so gray is left for a value nobody classified.
COMPLEXITIES: dict[str, Display] = {
    "trivial": Display("Trivial", "green"),
    "simple": Display("Simple", "teal"),
    "moderate": Display("Moderate", "yellow"),
    "complex": Display("Complex", "peach"),
    "epic": Display("Epic", "red"),
    "unknown": Display("Unknown", "gray"),
}

# A spec's review status (its frontmatter `status`), and "missing" for an issue the queue expects a spec for that has
# none.
SPEC_STATUSES: dict[str, Display] = {
    "draft": Display("Draft", "yellow", tag="Spec: Draft"),
    "approved": Display("Approved", "green", tag="Spec: Approved"),
    "rejected": Display("Rejected", "red", tag="Spec: Rejected"),
    "missing": Display("No spec", "gray-dim", tag="No spec"),
}

# The queue's next action per issue. An action that is also a kind of run (develop, review, research, triage) has
# that run's colour (tests/test_display_registry.py).
QUEUE_ACTIONS: dict[str, Display] = {
    "triage": Display("Triage", "yellow"),
    "research": Display("Research", "purple"),
    "review_spec": Display("Review spec", "purple"),
    "develop": Display("Develop", "blue"),
    "review": Display("Review", "green"),
    "resume": Display("Resume", "blue"),
    "harden": Display("Harden", "purple"),
}

# A tracker issue type, as Jira names it.
ISSUE_TYPES: dict[str, Display] = {
    "Bug": Display("Bug", "red"),
    "Story": Display("Story", "blue"),
    "Task": Display("Task", "yellow"),
    "Spike": Display("Spike", "purple"),
    "Epic": Display("Epic", "purple"),
}

# SuitabilityMode values (sova.supervisor.suitability): whether an agent may pick an issue up. The tag is the mode's
# badge inside a supervisor graph node, sized to fit there.
SUITABILITY_MODES: dict[str, Display] = {
    "autonomous": Display("Autonomous", "green", tag="AUTONOMOUS"),
    "unclassified": Display("Unclassified", "gray", tag="UNCLASSIFIED"),
    "interactive": Display("Interactive Recommended", "peach", tag="INTERACTIVE"),
    "blocked": Display("Blocked", "yellow", tag="BLOCKED"),
    "human": Display("Human Only", "red", tag="HUMAN"),
    "epic": Display("Epic", "purple", tag="EPIC"),
}

# A managed command or guideline file's sync status in the Settings page's "Review changes" list
# (sova/dashboard/services/settings_service.py).
SYNC_STATUSES: dict[str, Display] = {
    "conflict": Display("Conflict", "red"),
    "local_modified": Display("Locally modified", "yellow"),
    "upstream_only": Display("Update available", "blue"),
    "new": Display("New", "green"),
    "removed": Display("Removed upstream", "gray"),
    "local_only": Display("Local only", "gray"),
}

# The supervisor decision log: an entry's action is coloured by DECISION_ACTIONS, else by its event type
# (DECISION_EVENTS), else gray. The log shows the action as it was stored, so the label is the value itself.
DECISION_ACTIONS: dict[str, Display] = {
    "error": Display("error", "red"),
    "throttled": Display("throttled", "yellow"),
}
DECISION_EVENTS: dict[str, Display] = {
    "decision": Display("decision", "blue"),
}

# Why an issue is in a plan's waiting list (sova.core.planning.WaitingKind), in the order the plan card counts them.
# In progress has the Work board's Running colour, and Blocked the colour of "what it waits for" on a card.
PLAN_WAITING: dict[str, Display] = {
    "progress": Display(_IN_PROGRESS, "yellow"),
    "hold": Display("On hold", "gray"),
    "blocked": Display("Blocked", "peach"),
    "unplaced": Display("Not placed", "gray-dim"),
    "other": Display("Other", "gray-dim"),
}

# Priority levels (sova.adapters.priority.Priority), most to least urgent; the payload adds each level's rank and icon
# stem. The colour is the supervisor graph's priority stripe, and follows the tracker icons beside it: blocker and
# critical share red, as their icons share one colour.
_PRIORITY_COLORS: dict[Priority, str] = {
    Priority.BLOCKER: "red",
    Priority.CRITICAL: "red",
    Priority.HIGH: "peach",
    Priority.MEDIUM: "yellow",
    Priority.LOW: "gray",
    Priority.UNDEFINED: "gray-dim",
}
PRIORITIES: dict[str, Display] = {p.value: Display(p.display_name, _PRIORITY_COLORS[p]) for p in Priority}

# The tables display_payload() emits, by the key a page script reads them under.
_PAGE_TABLES: dict[str, dict[str, Display]] = {
    "run_statuses": RUN_STATUSES,
    "step_statuses": STEP_STATUSES,
    "lifecycle_phases": LIFECYCLE_PHASES,
    "phase_statuses": PHASE_STATUSES,
    "complexities": COMPLEXITIES,
    "spec_statuses": SPEC_STATUSES,
    "queue_actions": QUEUE_ACTIONS,
    "issue_types": ISSUE_TYPES,
    "suitability_modes": SUITABILITY_MODES,
    "sync_statuses": SYNC_STATUSES,
    "decision_actions": DECISION_ACTIONS,
    "decision_events": DECISION_EVENTS,
    "plan_waiting": PLAN_WAITING,
}


def _display_json(entry: Display) -> dict[str, str]:
    return {"label": entry.label, "color": entry.color} | ({"tag": entry.tag} if entry.tag else {})


def _step_json(entry: StepDisplay) -> dict[str, str]:
    return {"label": entry.label} | ({"running": entry.running} if entry.running else {})


def run_actions_payload() -> dict:
    """The run action table: actions by key, role -> action, and role -> variant -> action."""
    return {
        "actions": {k: {"label": a.label, "running": a.running, "color": a.color} for k, a in RUN_ACTIONS.items()},
        "roles": dict(ROLE_ACTIONS),
        "variants": {role: dict(by_variant) for role, by_variant in VARIANT_ACTIONS.items()},
    }


def priorities_payload() -> dict[str, dict]:
    """Every priority level in rank order, as {value: {label, color, rank, icon}}: its registry entry plus the rank
    and icon stem `Priority` defines."""
    return {p.value: _display_json(PRIORITIES[p.value]) | {"rank": p.rank, "icon": p.icon} for p in Priority}


def display_payload() -> dict:
    """The registry as `window.SOVA_DISPLAY`: each page table and the priorities as {value: {label, color, ...}},
    the steps and the run action table."""
    payload: dict = {name: {k: _display_json(v) for k, v in table.items()} for name, table in _PAGE_TABLES.items()}
    payload["steps"] = {k: _step_json(v) for k, v in STEPS.items()}
    payload["priorities"] = priorities_payload()
    payload["run_actions"] = run_actions_payload()
    return payload
