"""The plan of a planner run: the model's answer, the checks that correct it, and the file that stores it."""

from __future__ import annotations

import fcntl
import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, StringConstraints, ValidationError

from sova.config.commit_lists import CONVENTIONAL_TYPES
from sova.core.planning import (
    PLANNER_PRIORITY_CHOICES,
    PLANNER_TYPE_CHOICES,
    IssueFacts,
    PlannerFacts,
    WaitingKind,
)
from sova.core.steps.commit_convention import match_type_prefix
from sova.ipc.handoff import (
    DashboardHandoff,
    HandoffAction,
    UnreadableHandoffError,
    handoff_filename,
    write_handoff_file,
)
from sova.utils.files import write_text_atomic
from sova.utils.json import extract_json
from sova.utils.logging import get_logger

log = get_logger(component="role.plan")

PLAN_VERSION = 1
# A planner run has no issue, so its handoff is filed under this name (handoff-planner.json).
PLANNER_HANDOFF_ISSUE = "planner"
# Not a handoff file: dismissing the planner's handoff must not remove the plan.
PLAN_FILE = "planner-plan.json"

NOT_PLACED = "not placed by the planner"
_NO_REASON = "the planner gave no reason"
# Lanes an agent never takes, by their label.
_OPERATOR_LANES = {"human": "human-only", "interactive": "interactive-recommended"}
_TITLE_TYPES = tuple(
    form for name in (*CONVENTIONAL_TYPES, *PLANNER_TYPE_CHOICES) for form in (name, name.capitalize(), name.upper())
)


# The model's answer ---------------------------------------------------------


class PlanAnswerError(ValueError):
    """The model's answer does not match the plan schema, so nothing of it can be used."""


def _bare_number(value: object) -> object:
    return value.strip().removeprefix("PR").strip().lstrip("#") if isinstance(value, str) else value


_Number = Annotated[int, BeforeValidator(_bare_number)]
_TextOrBlank = Annotated[str, BeforeValidator(lambda value: value if isinstance(value, str) else "")]
_RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _choice_or(default: str, choices: tuple[str, ...]) -> BeforeValidator:
    def pick(value: object) -> str:
        text = value.strip().lower() if isinstance(value, str) else ""
        return text if text in choices else default

    return BeforeValidator(pick)


def issue_title(title: str) -> str:
    """*title* without a leading ``feat(scope):`` or ``Bug:``, since an issue carries its type as a label."""
    title = title.strip()
    # Every stacked prefix goes, so validating a stored title again changes nothing.
    # Without a space after the colon it is part of a word ("test:e2e"), not a prefix.
    while (prefix := match_type_prefix(title, _TITLE_TYPES)) and prefix.group()[-1].isspace():
        rest = title[prefix.end() :]
        title = rest[0].upper() + rest[1:]
    return title


class Proposal(BaseModel):
    """An issue the planner suggests creating, and the number of the issue once one was."""

    title: Annotated[_RequiredText, AfterValidator(issue_title)]
    description: _RequiredText
    type: Annotated[str, _choice_or("task", PLANNER_TYPE_CHOICES)] = "task"
    priority: Annotated[str, _choice_or("medium", PLANNER_PRIORITY_CHOICES)] = "medium"
    component: _TextOrBlank = ""
    rationale: _TextOrBlank = ""
    created_issue: str = ""


class _AnswerLine(BaseModel):
    issue: _Number
    reason: _TextOrBlank = ""
    after_issues: list[_Number] = Field(default_factory=list)
    after_prs: list[_Number] = Field(default_factory=list)


class _AnswerWaiting(BaseModel):
    issue: _Number
    reason: _TextOrBlank = ""


class PlanAnswer(BaseModel):
    """The JSON object the planner prompt asks for."""

    sova_track: list[_AnswerLine]
    operator_track: list[_AnswerLine]
    waiting: list[_AnswerWaiting]
    summary: str
    proposals: list[Proposal] = Field(default_factory=list)
    # Set by parse_answer(), never by the model: what a goal run's proposals are missing.
    proposals_note: str = ""


def parse_answer(text: str, *, with_proposals: bool) -> PlanAnswer:
    """The model's answer; ``PlanAnswerError`` for one that is not the whole object the prompt asks for.

    Without a goal no proposal was asked for, so any that came back are dropped unread.
    """
    try:
        data = json.loads(extract_json(text, prefer_key="sova_track"))
    except ValueError as exc:
        raise PlanAnswerError("the answer holds no complete JSON object") from exc
    if isinstance(data, dict):
        data.pop("proposals_note", None)
        proposals = data.pop("proposals", None)
        if with_proposals and proposals is None:
            log.warning("plan.proposals_missing")
            data["proposals_note"] = "The planner did not answer for the goal."
        elif with_proposals:
            # Anything but a list is left in for the schema to reject.
            data["proposals"] = proposals
            if isinstance(proposals, list):
                data["proposals"] = _usable(proposals)
                if dropped := len(proposals) - len(data["proposals"]):
                    log.warning("plan.proposals_dropped", dropped=dropped)
                    data["proposals_note"] = f"Incomplete proposed issues dropped: {dropped}."
    try:
        return PlanAnswer.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "answer"
        raise PlanAnswerError(f"{where}: {first['msg']}") from exc


def _usable(proposals: list[Any]) -> list[Proposal]:
    """The complete ones of *proposals*, without any ``created_issue``: only SOVA records what a proposal became."""
    usable = []
    for proposal in proposals:
        if isinstance(proposal, dict):
            proposal = {k: v for k, v in proposal.items() if k != "created_issue"}
        try:
            usable.append(Proposal.model_validate(proposal))
        except ValidationError:
            continue
    return usable


# The stored plan --------------------------------------------------------------


class PlanRef(BaseModel):
    """An issue or pull request a line starts after."""

    kind: Literal["issue", "pr"]
    number: int


class PlanLine(BaseModel):
    """One ordered line. An empty ``after`` means it can start now."""

    issue: int
    title: str
    after: list[PlanRef]
    reason: str


class WaitingLine(BaseModel):
    """An open issue nobody should start yet, and why."""

    issue: int
    title: str
    reason: str
    # None in a plan stored before the kinds existed.
    kind: WaitingKind | None = None


class Correction(BaseModel):
    """One change the checks made to the model's answer."""

    issue: int
    rule: str

    def __str__(self) -> str:
        return f"#{self.issue}: {self.rule}"


class Plan(BaseModel):
    """What the plan file holds."""

    version: Literal[1] = PLAN_VERSION
    run_id: int | None
    started_at: str
    goal: str = ""
    # The supervisor queue the plan was made from.
    queue: list[int] = Field(default_factory=list)
    sova_track: list[PlanLine] = Field(default_factory=list)
    operator_track: list[PlanLine] = Field(default_factory=list)
    waiting: list[WaitingLine] = Field(default_factory=list)
    summary: str = ""
    proposals: list[Proposal] = Field(default_factory=list)
    proposals_note: str = ""
    corrections: list[Correction] = Field(default_factory=list)


# Checks ------------------------------------------------------------------------


@dataclass(slots=True)
class _Line:
    issue: int
    reason: str
    after_issues: list[int]
    after_prs: list[int]


class _PlanCheck:
    """Turns one answer into tracks that hold every open issue once and never put one ahead of its dependency."""

    def __init__(self, facts: PlannerFacts) -> None:
        self._issues: dict[int, IssueFacts] = {issue.number: issue for issue in facts.issues}
        self._open_prs = {pr.number for pr in facts.pull_requests}
        self.sova: list[_Line] = []
        self.operator: list[_Line] = []
        self.waiting: dict[int, tuple[str, WaitingKind | None]] = {}
        self.corrections: list[Correction] = []

    def run(self, answer: PlanAnswer) -> None:
        self._place(answer)
        self._move_operator_lanes()
        self._hold_unstartable()
        self._clean_conditions()
        self._hold_cycles()
        self._hold_dependents()
        self._break_loops()
        self._order()
        self._name_dependencies()

    def _correct(self, issue: int, rule: str) -> None:
        self.corrections.append(Correction(issue=issue, rule=rule))

    def _tracks(self) -> tuple[list[_Line], list[_Line]]:
        return self.sova, self.operator

    def _accept(self, number: int, seen: set[int]) -> bool:
        """Whether the answer's line for *number* is kept; a kept one is added to *seen*."""
        if number not in self._issues:
            self._correct(number, "not an open issue, dropped")
            return False
        if number in seen:
            self._correct(number, "listed more than once, the first place is kept")
            return False
        seen.add(number)
        return True

    def _reason_of(self, line: _AnswerLine | _AnswerWaiting) -> str:
        if line.reason.strip():
            return line.reason.strip()
        self._correct(line.issue, _NO_REASON)
        return _NO_REASON

    def _place(self, answer: PlanAnswer) -> None:
        seen: set[int] = set()
        for lines, track in ((answer.sova_track, self.sova), (answer.operator_track, self.operator)):
            for line in lines:
                if self._accept(line.issue, seen):
                    track.append(
                        _Line(line.issue, self._reason_of(line), list(line.after_issues), list(line.after_prs))
                    )
        for line in answer.waiting:
            if self._accept(line.issue, seen):
                self.waiting[line.issue] = (self._reason_of(line), _fact_kind(self._issues[line.issue]))
        for number in self._issues:
            if number not in seen:
                self.waiting[number] = (NOT_PLACED, "unplaced")
                self._correct(number, f"{NOT_PLACED}, added to the waiting list")

    def _move_operator_lanes(self) -> None:
        for line in list(self.sova):
            label = _OPERATOR_LANES.get(self._issues[line.issue].lane or "")
            if label:
                self.sova.remove(line)
                self.operator.append(line)
                self._correct(line.issue, f"{label}, moved from the SOVA track to the operator track")

    def _hold(self, line: _Line, reason: str, kind: WaitingKind | None) -> None:
        """Move an ordered line to the waiting list."""
        (self.sova if line in self.sova else self.operator).remove(line)
        self.waiting[line.issue] = (reason, kind)
        self._correct(line.issue, f"{reason}, moved to the waiting list")

    def _hold_unstartable(self) -> None:
        for line in [*self.sova, *self.operator]:
            issue = self._issues[line.issue]
            if issue.agent:
                self._hold(line, f"{_article(issue.agent)} {issue.agent} agent is already running on it", "progress")
            elif role := issue.awaiting_approval:
                self._hold(line, f"{_article(role)} {role} run on it is waiting for your approval", "progress")
            elif issue.open_prs:
                self._hold(line, f"PR #{issue.open_prs[0]} is open for it", "progress")
            elif issue.held:
                self._hold(line, issue.held, issue.held_kind)

    def _clean_conditions(self) -> None:
        """Keep only start conditions that name something open: another open issue or an open pull request."""
        for line in [*self.sova, *self.operator]:
            self._clean_line(line)

    def _clean_line(self, line: _Line) -> None:
        issues, prs = [], []
        for number in dict.fromkeys(line.after_issues):
            if number in self._issues and number != line.issue:
                issues.append(number)
            elif number in self._open_prs:
                prs.append(number)
            else:
                self._correct(line.issue, f"start condition #{number} removed, it is not another open issue")
        for number in dict.fromkeys(line.after_prs):
            if number in self._open_prs:
                prs.append(number)
            elif number in self._issues and number != line.issue:
                issues.append(number)
            else:
                self._correct(line.issue, f"start condition PR #{number} removed, it is not open")
        line.after_issues, line.after_prs = list(dict.fromkeys(issues)), list(dict.fromkeys(prs))

    def _dependencies(self, number: int) -> tuple[int, ...]:
        return self._issues[number].open_dependencies

    def _hold_cycles(self) -> None:
        lines = [*self.sova, *self.operator]
        edges = {line.issue: self._dependencies(line.issue) for line in lines}
        for line in [line for line in lines if line.issue in _upstream(line.issue, edges)]:
            self._hold(line, "its dependencies form a cycle that leads back to it", "blocked")

    def _is_unplanned(self, number: int) -> bool:
        return number in self.waiting and not self._issues[number].in_flight

    def _hold_dependents(self) -> None:
        """Hold every line that depends on an issue nobody is going to start, and what depends on that line."""
        moved = True
        while moved:
            moved = False
            for line in [*self.sova, *self.operator]:
                blocker = next((d for d in self._dependencies(line.issue) if self._is_unplanned(d)), None)
                if blocker is not None:
                    self._hold(line, f"depends on #{blocker}, which is in the waiting list", "blocked")
                    moved = True
        for line in [*self.sova, *self.operator]:
            unplanned = [number for number in line.after_issues if self._is_unplanned(number)]
            self._drop_conditions(line, unplanned, "it is in the waiting list")

    def _drop_conditions(self, line: _Line, numbers: list[int], why: str) -> None:
        for number in numbers:
            line.after_issues.remove(number)
            self._correct(line.issue, f"start condition #{number} removed, {why}")

    def _prerequisites(self, line: _Line) -> set[int]:
        return {*self._dependencies(line.issue), *line.after_issues}

    def _break_loops(self) -> None:
        """Drop each start condition of the model's own that closes a loop. A loop of dependencies only is gone."""
        lines = [*self.sova, *self.operator]
        edges = {line.issue: self._prerequisites(line) for line in lines}
        for line in lines:
            for number in [n for n in line.after_issues if n not in self._dependencies(line.issue)]:
                if line.issue in _upstream(number, edges):
                    self._drop_conditions(line, [number], "the two would wait for each other")
                    edges[line.issue].discard(number)

    def _order(self) -> None:
        """Order both tracks so that each line follows all it waits for, keeping the given order otherwise.

        They are ordered as one, because each is worked through in its order: two lines at the front of the tracks
        can each wait for one further down the other track.
        """
        given = {line.issue: place for track in self._tracks() for place, line in enumerate(track)}
        left = [list(track) for track in self._tracks()]
        ordered: tuple[list[_Line], list[_Line]] = ([], [])
        # For a line that a later one of its track overtook: that one, and what it waited for in the other track.
        overtaken: dict[int, tuple[int, int]] = {}
        while any(left):
            side, place = self._next_line(left)
            line = left[side].pop(place)
            other = {candidate.issue for candidate in left[1 - side]}
            for passed in left[side][:place]:
                if blockers := self._prerequisites(passed) & other:
                    overtaken[passed.issue] = (line.issue, min(blockers))
            ordered[side].append(line)
        for track, lines in zip(self._tracks(), ordered, strict=True):
            here = {line.issue for line in track}
            for line in lines:
                later = [n for n in self._prerequisites(line) & here if given[n] > given[line.issue]]
                if later:
                    self._correct(line.issue, f"moved after #{max(later, key=given.__getitem__)}, which it waits for")
                elif line.issue in overtaken:
                    first, blocker = overtaken[line.issue]
                    self._correct(line.issue, f"moved after #{first}, it waits for #{blocker} in the other track")
            track[:] = lines

    def _next_line(self, left: list[list[_Line]]) -> tuple[int, int]:
        """The track to take the next line from and the line's place in what is left there.

        A track loses its given order only when no front line is free, and then the one whose own front line waits
        for a line behind it, since no other order works for that track.
        """
        edges = {line.issue: self._prerequisites(line) for lines in left for line in lines}
        free = [
            (side, place)
            for side, lines in enumerate(left)
            if (place := next((i for i, line in enumerate(lines) if not edges[line.issue] & edges.keys()), None))
            is not None
        ]
        front = next((choice for choice in free if choice[1] == 0), None)
        if front is not None:
            return front

        def waits_for_its_own_track(choice: tuple[int, int]) -> bool:
            lines = left[choice[0]]
            return not _upstream(lines[0].issue, edges).isdisjoint(line.issue for line in lines)

        return next((choice for choice in free if waits_for_its_own_track(choice)), free[0])

    def _name_dependencies(self) -> None:
        """Make each line's start condition name every dependency that is still open, by issue or by its PR."""
        for line in [*self.sova, *self.operator]:
            facts = self._issues[line.issue]
            for number in facts.open_dependencies:
                if number in line.after_issues or set(self._issues[number].open_prs) & set(line.after_prs):
                    continue
                line.after_issues.append(number)
                self._correct(line.issue, f"starts after #{number}, which it depends on")
            for number in facts.pr_dependencies:
                if number not in line.after_prs:
                    line.after_prs.append(number)
                    self._correct(line.issue, f"starts after PR #{number}, which it depends on")


def _upstream(number: int, edges: Mapping[int, Iterable[int]]) -> set[int]:
    """Every issue *number* waits for along *edges*, directly or through another one."""
    found: set[int] = set()
    stack = list(edges.get(number, ()))
    while stack:
        current = stack.pop()
        if current not in found:
            found.add(current)
            stack.extend(edges.get(current, ()))
    return found


def _article(word: str) -> str:
    return "an" if word[:1] in "aeiou" else "a"


def _fact_kind(issue: IssueFacts) -> WaitingKind | None:
    """The kind of wait the facts give for an issue the model itself put in the waiting list."""
    if issue.in_flight:
        return "progress"
    if issue.held:
        return issue.held_kind
    return "blocked" if issue.open_dependencies or issue.pr_dependencies else "other"


def build_plan(answer: PlanAnswer, facts: PlannerFacts, *, run_id: int | None, goal: str = "") -> Plan:
    """The plan to store: *answer* corrected until it holds for *facts*, with every correction listed."""
    check = _PlanCheck(facts)
    check.run(answer)
    titles = {issue.number: issue.title for issue in facts.issues}

    def lines(track: list[_Line]) -> list[PlanLine]:
        return [
            PlanLine(
                issue=line.issue,
                title=titles[line.issue],
                after=[
                    *(PlanRef(kind="issue", number=number) for number in line.after_issues),
                    *(PlanRef(kind="pr", number=number) for number in line.after_prs),
                ],
                reason=line.reason,
            )
            for line in track
        ]

    return Plan(
        run_id=run_id,
        started_at=facts.started_at,
        goal=goal,
        queue=list(facts.queue),
        sova_track=lines(check.sova),
        operator_track=lines(check.operator),
        waiting=[
            WaitingLine(issue=n, title=titles[n], reason=reason, kind=kind)
            for n, (reason, kind) in check.waiting.items()
        ],
        summary=answer.summary.strip(),
        proposals=answer.proposals if goal else [],
        proposals_note=answer.proposals_note if goal else "",
        corrections=check.corrections,
    )


# Storage -----------------------------------------------------------------------


def _control_dir(project_dir: Path) -> Path:
    return project_dir / ".claude" / "agent-control"


def read_plan(project_dir: Path) -> Plan | None:
    """The project's stored plan, or None when there is none.

    Raises ``UnreadableHandoffError`` when the file is there but cannot be used.
    """
    try:
        data: Any = json.loads((_control_dir(project_dir) / PLAN_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise UnreadableHandoffError("The stored plan file cannot be read") from exc
    if not isinstance(data, dict):
        raise UnreadableHandoffError("The stored plan is not an object")
    if data.get("version") != PLAN_VERSION:
        raise UnreadableHandoffError(f"The stored plan has version {data.get('version')!r}, not {PLAN_VERSION}")
    try:
        return Plan.model_validate(data)
    except ValidationError as exc:
        raise UnreadableHandoffError("The stored plan does not match its schema") from exc


@contextmanager
def _plan_lock(project_dir: Path) -> Iterator[None]:
    """Hold off other processes between reading the stored plan and replacing it."""
    path = _control_dir(project_dir) / ".plan.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def store_plan(project_dir: Path, plan: Plan) -> Plan | None:
    """Store *plan* as the project's plan, or return the newer one that is there and leave it alone."""
    with _plan_lock(project_dir):
        try:
            stored = read_plan(project_dir)
        except UnreadableHandoffError:
            log.warning("plan.unreadable_replaced", project_dir=str(project_dir), exc_info=True)
            stored = None
        if stored is not None and stored.started_at > plan.started_at:
            return stored
        _write_plan(project_dir, plan)
        _write_notice(project_dir, plan)
    return None


def record_created_issues(project_dir: Path, run_id: int, created: dict[int, str]) -> bool:
    """Note on run *run_id*'s stored plan which issue each proposal (by position) became.

    False when that plan is no longer the stored one, so a newer plan is never overwritten.
    """
    with _plan_lock(project_dir):
        plan = read_plan(project_dir)
        if plan is None or plan.run_id != run_id:
            return False
        for index, number in created.items():
            if 0 <= index < len(plan.proposals):
                plan.proposals[index].created_issue = number
        _write_plan(project_dir, plan)
        # A dismissed notice stays dismissed.
        if (_control_dir(project_dir) / handoff_filename(PLANNER_HANDOFF_ISSUE)).exists():
            _write_notice(project_dir, plan)
    return True


def _write_plan(project_dir: Path, plan: Plan) -> None:
    write_text_atomic(_control_dir(project_dir) / PLAN_FILE, json.dumps(plan.model_dump(), indent=2))


def _write_notice(project_dir: Path, plan: Plan) -> None:
    pending = sum(1 for proposal in plan.proposals if not proposal.created_issue)
    actions = []
    if pending:
        actions.append(
            HandoffAction(
                id="create-issues",
                label="Create Issues",
                description=f"Create {pending} proposed issues on the tracker",
                style="approve",
                mode="dashboard-only",
            )
        )
    notice = DashboardHandoff(
        source="planner",
        status="awaiting_action" if pending else "completed",
        issue=PLANNER_HANDOFF_ISSUE,
        summary=plan_headline(plan),
        next_actions=actions,
    )
    try:
        write_handoff_file(project_dir, notice)
    except OSError:
        # The plan is stored by now, so a lost notice does not fail the run.
        log.warning("plan.notice_write_failed", project_dir=str(project_dir), exc_info=True)


def plan_headline(plan: Plan) -> str:
    """The plan in one line of counts, for the run's result and the handoff."""
    text = f"{len(plan.sova_track)} for SOVA, {len(plan.operator_track)} for you, {len(plan.waiting)} waiting"
    if plan.proposals:
        text += f", {len(plan.proposals)} proposed"
    if plan.corrections:
        text += f", {len(plan.corrections)} corrected"
    return f"Plan: {text}"
