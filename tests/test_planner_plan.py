"""The planner's plan: what the checks correct in the model's answer, what they reject, and how the plan is stored."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from sova.core.planning import MAX_GOAL_CHARS, IssueFacts, PlannerFacts, PullRequestFacts, normalize_goal
from sova.ipc.handoff import UnreadableHandoffError, read_handoff_file
from sova.roles.plan import (
    NOT_PLACED,
    Plan,
    PlanAnswer,
    PlanAnswerError,
    Proposal,
    build_plan,
    parse_answer,
    read_plan,
    record_created_issues,
    store_plan,
)
from sova.runs.handoff_store import clear_handoff

_STARTED = "2026-12-30T10:00:00+00:00"


def _issue(number: int, **facts: object) -> IssueFacts:
    return IssueFacts(number=number, title=f"Issue {number}", **facts)


def _facts(*issues: IssueFacts, prs: tuple[int, ...] = (), queue: tuple[int, ...] = ()) -> PlannerFacts:
    pull_requests = tuple(PullRequestFacts(number=number, title=f"PR {number}") for number in prs)
    return PlannerFacts(started_at=_STARTED, issues=issues, pull_requests=pull_requests, queue=queue)


def _line(issue: int, *after: int, prs: tuple[int, ...] = (), reason: str = "r") -> dict:
    return {"issue": issue, "after_issues": list(after), "after_prs": list(prs), "reason": reason}


def _answer(sova: list[dict] = (), operator: list[dict] = (), waiting: list[int] = ()) -> PlanAnswer:
    return PlanAnswer.model_validate(
        {
            "sova_track": list(sova),
            "operator_track": list(operator),
            "waiting": [{"issue": number, "reason": "w"} for number in waiting],
            "summary": "s",
        }
    )


def _shape(plan: Plan) -> tuple[list[tuple[int, list[str]]], list[tuple[int, list[str]]], list[int]]:
    """The plan as ``([(issue, start refs)], [(issue, start refs)], [waiting issue])``."""

    def track(lines: list) -> list[tuple[int, list[str]]]:
        return [(line.issue, [f"{ref.kind}:{ref.number}" for ref in line.after]) for line in lines]

    return track(plan.sova_track), track(plan.operator_track), [line.issue for line in plan.waiting]


class TestCorrections:
    @pytest.mark.parametrize(
        ("facts", "answer", "expected", "corrections"),
        [
            pytest.param(
                _facts(_issue(1), _issue(2), _issue(3)),
                _answer([_line(1)], [_line(2, 1)], [3]),
                ([(1, [])], [(2, ["issue:1"])], [3]),
                [],
                id="a-valid-plan-is-left-alone",
            ),
            pytest.param(
                _facts(_issue(1)),
                _answer([_line(1), _line(99)]),
                ([(1, [])], [], []),
                ["#99: not an open issue, dropped"],
                id="a-closed-issue",
            ),
            pytest.param(
                _facts(_issue(1)),
                _answer([_line(1)], [_line(1)], [1]),
                ([(1, [])], [], []),
                ["#1: listed more than once, the first place is kept"] * 2,
                id="an-issue-listed-three-times",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2)),
                _answer([_line(1)]),
                ([(1, [])], [], [2]),
                [f"#2: {NOT_PLACED}, added to the waiting list"],
                id="an-issue-left-out",
            ),
            pytest.param(
                _facts(_issue(1, lane="human"), _issue(2, lane="interactive"), _issue(3, lane="autonomous")),
                _answer([_line(1), _line(2), _line(3)]),
                ([(3, [])], [(1, []), (2, [])], []),
                [
                    "#1: human-only, moved from the SOVA track to the operator track",
                    "#2: interactive-recommended, moved from the SOVA track to the operator track",
                ],
                id="issues-no-agent-takes",
            ),
            pytest.param(
                _facts(_issue(1, agent="developer"), _issue(2, open_prs=(40,)), _issue(3, held="on hold"), prs=(40,)),
                _answer([_line(1), _line(3)], [_line(2)]),
                ([], [], [1, 3, 2]),
                [
                    "#1: a developer agent is already running on it, moved to the waiting list",
                    "#3: on hold, moved to the waiting list",
                    "#2: PR #40 is open for it, moved to the waiting list",
                ],
                id="issues-in-flight-or-held",
            ),
            pytest.param(
                _facts(_issue(1, open_dependencies=(2,)), _issue(2), _issue(3)),
                _answer([_line(1, 2), _line(3), _line(2)]),
                ([(3, []), (2, []), (1, ["issue:2"])], [], []),
                ["#1: moved after #2, which it waits for"],
                id="an-issue-before-its-dependency",
            ),
            pytest.param(
                _facts(_issue(1, open_dependencies=(2,)), _issue(2)),
                _answer([_line(1)], [_line(2)]),
                ([(1, ["issue:2"])], [(2, [])], []),
                ["#1: starts after #2, which it depends on"],
                id="now-with-a-dependency-in-the-other-track",
            ),
            pytest.param(
                _facts(_issue(1, open_dependencies=(2,)), _issue(3, open_dependencies=(1,)), _issue(2)),
                _answer([_line(1, 2), _line(3, 1)], waiting=[2]),
                ([], [], [2, 1, 3]),
                [
                    "#1: depends on #2, which is in the waiting list, moved to the waiting list",
                    "#3: depends on #1, which is in the waiting list, moved to the waiting list",
                ],
                id="a-chain-behind-a-waiting-issue",
            ),
            pytest.param(
                _facts(
                    _issue(1, open_dependencies=(2, 3)),
                    _issue(2, open_prs=(40,)),
                    _issue(3, agent="developer"),
                    prs=(40,),
                ),
                _answer([_line(1, prs=(40,))], waiting=[2, 3]),
                ([(1, ["issue:3", "pr:40"])], [], [2, 3]),
                ["#1: starts after #3, which it depends on"],
                id="dependencies-in-flight-hold-nothing",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2)),
                _answer([_line(2), _line(1, prs=(2,))]),
                ([(2, []), (1, ["issue:2"])], [], []),
                [],
                id="an-issue-named-as-a-pull-request",
            ),
            pytest.param(
                _facts(_issue(1, awaiting_approval="researcher")),
                _answer([_line(1)]),
                ([], [], [1]),
                ["#1: a researcher run on it is waiting for your approval, moved to the waiting list"],
                id="a-run-awaiting-approval",
            ),
            pytest.param(
                _facts(_issue(1, pr_dependencies=(40,)), prs=(40,)),
                _answer([_line(1)]),
                ([(1, ["pr:40"])], [], []),
                ["#1: starts after PR #40, which it depends on"],
                id="a-dependency-that-is-a-pull-request",
            ),
            pytest.param(
                _facts(
                    _issue(1, open_dependencies=(2,)),
                    _issue(2, open_dependencies=(1,)),
                    _issue(3, open_dependencies=(1,)),
                ),
                _answer([_line(1), _line(3)], [_line(2)]),
                ([], [], [1, 2, 3]),
                [
                    "#1: its dependencies form a cycle that leads back to it, moved to the waiting list",
                    "#2: its dependencies form a cycle that leads back to it, moved to the waiting list",
                    "#3: depends on #1, which is in the waiting list, moved to the waiting list",
                ],
                id="a-dependency-cycle-and-what-follows-it",
            ),
            pytest.param(
                # 1 waits for 4, behind 3 in the other track; 3 waits for 2, behind 1 in this one.
                _facts(_issue(1, open_dependencies=(4,)), _issue(2), _issue(3, open_dependencies=(2,)), _issue(4)),
                _answer([_line(1, 4), _line(2)], [_line(3, 2), _line(4)]),
                ([(2, []), (1, ["issue:4"])], [(3, ["issue:2"]), (4, [])], []),
                ["#1: moved after #2, it waits for #4 in the other track"],
                id="tracks-that-wait-for-each-other",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2), _issue(3), _issue(4)),
                _answer([_line(1, 4), _line(2)], [_line(3, 2), _line(4)]),
                ([(2, []), (1, ["issue:4"])], [(3, ["issue:2"]), (4, [])], []),
                ["#1: moved after #2, it waits for #4 in the other track"],
                id="tracks-that-wait-for-each-other-by-choice-only",
            ),
            pytest.param(
                _facts(_issue(1, open_dependencies=(3,)), _issue(2), _issue(3, open_dependencies=(2,))),
                _answer([_line(1, 3), _line(2)], [_line(3, 2)]),
                ([(2, []), (1, ["issue:3"])], [(3, ["issue:2"])], []),
                ["#1: moved after #2, it waits for #3 in the other track"],
                id="a-dependency-that-runs-through-the-other-track",
            ),
            pytest.param(
                # Only the operator track is out of order, though a line further down the SOVA track is free too.
                _facts(_issue(1, open_dependencies=(4,)), _issue(2), _issue(3, open_dependencies=(4,)), _issue(4)),
                _answer([_line(1, 4), _line(2)], [_line(3, 4), _line(4)]),
                ([(1, ["issue:4"]), (2, [])], [(4, []), (3, ["issue:4"])], []),
                ["#3: moved after #4, which it waits for"],
                id="only-the-track-that-is-out-of-order-changes",
            ),
            pytest.param(
                # Moving 6 to the end of the operator track puts it behind 5, which waits for 2.
                _facts(
                    _issue(1, open_dependencies=(6,)),
                    _issue(2),
                    _issue(5, open_dependencies=(2,)),
                    _issue(6, lane="human"),
                ),
                _answer([_line(6), _line(1, 6), _line(2)], [_line(5, 2)]),
                ([(2, []), (1, ["issue:6"])], [(5, ["issue:2"]), (6, [])], []),
                [
                    "#6: human-only, moved from the SOVA track to the operator track",
                    "#1: moved after #2, it waits for #6 in the other track",
                ],
                id="a-moved-human-only-issue-holds-nothing-back",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2)),
                _answer([_line(1, 2), _line(2, 1)]),
                ([(1, []), (2, ["issue:1"])], [], []),
                ["#1: start condition #2 removed, the two would wait for each other"],
                id="two-start-conditions-in-a-loop",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2), _issue(3)),
                _answer([_line(1, 2), _line(2, 3), _line(3, 2)]),
                ([(2, []), (1, ["issue:2"]), (3, ["issue:2"])], [], []),
                [
                    "#2: start condition #3 removed, the two would wait for each other",
                    "#1: moved after #2, which it waits for",
                ],
                id="a-line-behind-a-loop-keeps-its-condition",
            ),
            pytest.param(
                _facts(_issue(1, open_dependencies=(2,)), _issue(2)),
                _answer([_line(1, 2), _line(2, 1)]),
                ([(2, []), (1, ["issue:2"])], [], []),
                [
                    "#2: start condition #1 removed, the two would wait for each other",
                    "#1: moved after #2, which it waits for",
                ],
                id="a-loop-is-never-broken-at-a-dependency",
            ),
            pytest.param(
                _facts(_issue(1), _issue(2), prs=(40,)),
                _answer([_line(1, 1, 99, 40, 2, prs=(41,))], waiting=[2]),
                ([(1, ["pr:40"])], [], [2]),
                [
                    "#1: start condition #1 removed, it is not another open issue",
                    "#1: start condition #99 removed, it is not another open issue",
                    "#1: start condition PR #41 removed, it is not open",
                    "#1: start condition #2 removed, it is in the waiting list",
                ],
                id="start-conditions-that-name-nothing-to-wait-for",
            ),
            pytest.param(
                _facts(_issue(1)),
                _answer([_line(1, reason="  ")]),
                ([(1, [])], [], []),
                ["#1: the planner gave no reason"],
                id="a-line-with-no-reason",
            ),
        ],
    )
    def test_rule(self, facts: PlannerFacts, answer: PlanAnswer, expected: tuple, corrections: list[str]) -> None:
        plan = build_plan(answer, facts, run_id=7)

        assert _shape(plan) == expected
        assert [str(correction) for correction in plan.corrections] == corrections
        assert all(line.reason.strip() for line in [*plan.sova_track, *plan.operator_track, *plan.waiting])

    @pytest.mark.parametrize("seed", range(4))
    def test_any_answer_becomes_a_plan_that_holds(self, seed: int) -> None:
        """Random backlogs and answers: every issue once, no forbidden lane, nothing ahead of what it waits for."""
        rng = random.Random(seed)
        for _ in range(150):
            numbers = range(1, rng.randint(2, 10))
            facts = _facts(
                *(
                    _issue(
                        n,
                        lane=rng.choice(["autonomous", "human", "interactive", None]),
                        open_dependencies=tuple(
                            rng.sample(list(numbers), k=rng.choice([0, 0, 1, min(2, len(numbers))]))
                        ),
                        agent=rng.choice(["", "", "", "developer"]),
                        held=rng.choice(["", "", "", "on hold"]),
                    )
                    for n in numbers
                )
            )
            pick = [rng.randint(0, 11) for _ in range(rng.randint(0, 14))]
            lines = [_line(n, *(rng.randint(0, 11) for _ in range(rng.choice([0, 0, 1, 2])))) for n in pick]
            cut = sorted(rng.randint(0, len(lines)) for _ in range(2))
            plan = build_plan(_answer(lines[: cut[0]], lines[cut[0] : cut[1]], pick[cut[1] :]), facts, run_id=1)

            by_number = {issue.number: issue for issue in facts.issues}
            waiting = {line.issue for line in plan.waiting}
            tracks = [[line.issue for line in plan.sova_track], [line.issue for line in plan.operator_track]]
            assert sorted([*tracks[0], *tracks[1], *waiting]) == list(numbers)
            assert not [n for n in tracks[0] if by_number[n].lane in ("human", "interactive")]
            for line in [*plan.sova_track, *plan.operator_track]:
                named = {ref.number for ref in line.after}
                assert named >= set(by_number[line.issue].open_dependencies)
                assert not [n for n in named & waiting if not by_number[n].in_flight]
            # An issue the answer placed waits only for a reason of its own or of a dependency, never for its place.
            order = [c for c in plan.corrections if "moved to the waiting list" in c.rule]
            allowed = ("already running", "on hold", "form a cycle", "which is in the waiting list")
            assert all(any(reason in c.rule for reason in allowed) for c in order)
            # Both tracks can be worked through in order: some front line is always free to start.
            after = {line.issue: {r.number for r in line.after} for line in [*plan.sova_track, *plan.operator_track]}
            left = {*tracks[0], *tracks[1]}
            while left:
                front = next(t[0] for t in tracks if t and not after[t[0]] & left)
                left.discard(front)
                next(t for t in tracks if t and t[0] == front).pop(0)

    def test_each_waiting_line_says_what_kind_of_wait_it_is(self) -> None:
        """The card counts the waiting list by kind. The checks move 1 to 6; the model omits 7 and places the rest."""
        facts = _facts(
            _issue(1, agent="developer"),
            _issue(2, awaiting_approval="researcher"),
            _issue(3, open_prs=(40,)),
            _issue(4, held="on hold", held_kind="hold"),
            _issue(5, held="blocked by X-1", held_kind="blocked"),
            _issue(6, open_dependencies=(4,)),
            _issue(7),
            _issue(8),
            _issue(9, agent="reviewer"),
            _issue(10, open_dependencies=(7,)),
            _issue(11, held="an epic only groups other issues", held_kind="other"),
            _issue(12, pr_dependencies=(40,)),
            _issue(13, open_dependencies=(14,)),
            _issue(14, open_dependencies=(13,)),
            prs=(40,),
        )

        plan = build_plan(
            _answer([*(_line(n) for n in range(1, 7)), _line(13, 14), _line(14, 13)], waiting=[8, 9, 10, 11, 12]),
            facts,
            run_id=7,
        )

        assert {line.issue: line.kind for line in plan.waiting} == {
            1: "progress",
            2: "progress",
            3: "progress",
            4: "hold",
            5: "blocked",
            6: "blocked",
            7: "unplaced",
            8: "other",
            9: "progress",
            10: "blocked",
            11: "other",
            12: "blocked",
            13: "blocked",
            14: "blocked",
        }

    def test_plan_keeps_what_the_card_and_the_queue_button_need(self) -> None:
        plan = build_plan(_answer([_line(1)]), _facts(_issue(1), queue=(5, 1)), run_id=7, goal="ship it")

        assert (plan.run_id, plan.started_at, plan.goal, plan.queue) == (7, _STARTED, "ship it", [5, 1])
        assert plan.sova_track[0].title == "Issue 1"

    def test_an_empty_summary_is_an_answer(self) -> None:
        answer = parse_answer(json.dumps({**_VALID, "summary": ""}), with_proposals=False)

        assert build_plan(answer, _facts(_issue(1)), run_id=7).summary == ""


_VALID = {"sova_track": [_line(1)], "operator_track": [], "waiting": [], "summary": "s"}
_PROPOSAL = {"title": "Add export", "description": "## Objective\nx", "type": "feature", "priority": "high"}


class TestParseAnswer:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(json.dumps(_VALID), id="bare"),
            pytest.param(f"Here is the plan:\n\n```json\n{json.dumps(_VALID)}\n```\n\nDone.", id="fenced-in-prose"),
            pytest.param(json.dumps(_VALID).replace('"issue": 1', '"issue": "#1"'), id="hash-in-the-number"),
            pytest.param(f'The facts {{"issues": 1}} give: {json.dumps(_VALID)}', id="after-another-object"),
        ],
    )
    def test_reads_the_plan_object(self, text: str) -> None:
        assert [line.issue for line in parse_answer(text, with_proposals=False).sova_track] == [1]

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("I could not make a plan.", id="prose"),
            pytest.param(json.dumps(_VALID)[:-20], id="cut-off"),
            pytest.param("[]", id="a-list"),
            pytest.param(json.dumps({**_VALID, "waiting": None}), id="a-list-is-null"),
            *(
                pytest.param(json.dumps({k: v for k, v in _VALID.items() if k != key}), id=f"no-{key}")
                for key in ("sova_track", "operator_track", "waiting")
            ),
            pytest.param(json.dumps({**_VALID, "sova_track": [{"issue": "soon", "reason": "r"}]}), id="no-number"),
        ],
    )
    def test_rejects_what_is_not_the_whole_plan(self, text: str) -> None:
        with pytest.raises(PlanAnswerError):
            parse_answer(text, with_proposals=False)

    def test_proposals_are_read_only_for_a_goal(self) -> None:
        """Without a goal they are dropped unread; with one, only the incomplete ones are."""
        usable = {"title": " t ", "description": "d"}
        text = json.dumps({**_VALID, "proposals": [{"title": " ", "description": "d"}, usable, "x"]})
        assert parse_answer(text, with_proposals=False).proposals == []
        answer = parse_answer(text, with_proposals=True)
        assert [p.title for p in answer.proposals] == ["t"]
        assert answer.proposals_note == "Incomplete proposed issues dropped: 2."
        with pytest.raises(PlanAnswerError):
            parse_answer(json.dumps({**_VALID, "proposals": "none"}), with_proposals=True)

    @pytest.mark.parametrize(("nothing", "note"), [(None, "The planner did not answer for the goal."), ([], "")])
    def test_a_goal_run_may_propose_nothing(self, nothing: list | None, note: str) -> None:
        answer = parse_answer(json.dumps({**_VALID, "proposals": nothing}), with_proposals=True)
        assert (answer.proposals, answer.proposals_note) == ([], note)

    def test_proposals_a_goal_run_cannot_use_are_never_dropped_in_silence(self) -> None:
        """One object instead of a list rejects the answer; a left out key keeps the plan and is logged."""
        with pytest.raises(PlanAnswerError, match="^proposals: "):
            parse_answer(json.dumps({**_VALID, "proposals": _PROPOSAL}), with_proposals=True)

        with capture_logs() as logs:
            assert parse_answer(json.dumps(_VALID), with_proposals=True).proposals == []
            parse_answer(json.dumps(_VALID), with_proposals=False)
        assert [entry["event"] for entry in logs] == ["plan.proposals_missing"]

    def test_proposal_labels_fall_back_and_a_claimed_issue_is_ignored(self) -> None:
        raw = [{**_PROPOSAL, "created_issue": "5"}, {**_PROPOSAL, "type": "epic", "priority": None, "component": None}]
        first, second = parse_answer(json.dumps({**_VALID, "proposals": raw}), with_proposals=True).proposals

        assert (first.type, first.priority, first.created_issue) == ("feature", "high", "")
        assert (second.type, second.priority, second.component) == ("task", "medium", "")


@pytest.mark.parametrize(
    ("title", "cleaned"),
    [
        ("feat(cli): Add export", "Add export"),
        ("Bug: Export fails", "Export fails"),
        ("BUG: Export fails", "Export fails"),
        ("FEAT(cli): Add export", "Add export"),
        ("Test the export", "Test the export"),
        ("Export: write CSV", "Export: write CSV"),
        ("fix: ", "fix:"),
        ("Docs: the guide", "The guide"),
        ("feat: fix: Export fails", "Export fails"),
        ("test:e2e target fails", "test:e2e target fails"),
    ],
)
def test_a_proposal_title_loses_its_type_prefix(title: str, cleaned: str) -> None:
    assert Proposal(title=title, description="d").title == cleaned


def _plan(run_id: int = 7, started_at: str = _STARTED, proposals: int = 0) -> Plan:
    return Plan(run_id=run_id, started_at=started_at, proposals=[Proposal(**_PROPOSAL) for _ in range(proposals)])


class TestStorage:
    def test_a_stored_plan_is_read_back(self, tmp_path: Path) -> None:
        assert read_plan(tmp_path) is None
        assert store_plan(tmp_path, _plan()) is None
        assert read_plan(tmp_path) == _plan()

    def test_a_plan_stored_before_the_waiting_kinds_reads_without_them(self, tmp_path: Path) -> None:
        stored = {**_plan().model_dump(), "waiting": [{"issue": 3, "title": "Issue 3", "reason": "on hold"}]}
        self._plan_file(tmp_path, json.dumps(stored))

        assert [line.kind for line in read_plan(tmp_path).waiting] == [None]

    def test_an_older_run_never_replaces_a_newer_plan(self, tmp_path: Path) -> None:
        newer = _plan(run_id=8, started_at="2026-12-30T11:00:00+00:00")
        store_plan(tmp_path, newer)

        assert store_plan(tmp_path, _plan(run_id=7)) == newer
        assert read_plan(tmp_path) == newer

    @staticmethod
    def _plan_file(project_dir: Path, content: str) -> None:
        path = project_dir / ".claude" / "agent-control" / "planner-plan.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_dismissing_the_planner_handoff_keeps_the_plan(self, tmp_path: Path) -> None:
        store_plan(tmp_path, _plan(proposals=2))
        assert clear_handoff(project_dir=tmp_path, issue="planner")

        assert record_created_issues(tmp_path, 7, {0: "50"})
        assert read_plan(tmp_path).proposals[0].created_issue == "50"
        assert read_handoff_file(tmp_path, issue="planner") is None

    @pytest.mark.parametrize(
        ("plan", "error"), [({"version": 2}, "version 2"), ({}, "version None"), (None, "not an object")]
    )
    def test_a_plan_this_sova_cannot_read_is_not_no_plan(self, tmp_path: Path, plan: dict | None, error: str) -> None:
        self._plan_file(tmp_path, json.dumps(plan))
        with pytest.raises(UnreadableHandoffError, match=error):
            read_plan(tmp_path)

        with capture_logs() as logs:
            store_plan(tmp_path, _plan())
        assert "plan.unreadable_replaced" in [entry["event"] for entry in logs]
        assert read_plan(tmp_path) == _plan()

    @pytest.mark.parametrize("content", ["{not json", '{"version": 1}'], ids=["corrupt", "plan-of-another-shape"])
    def test_an_unusable_file_is_an_error_until_a_new_plan_replaces_it(self, tmp_path: Path, content: str) -> None:
        self._plan_file(tmp_path, content)

        with pytest.raises(UnreadableHandoffError):
            read_plan(tmp_path)
        store_plan(tmp_path, _plan())
        assert read_plan(tmp_path) == _plan()

    def test_created_issues_are_recorded_until_no_proposal_is_left(self, tmp_path: Path) -> None:
        store_plan(tmp_path, _plan(proposals=2))

        assert record_created_issues(tmp_path, 7, {1: "51"})
        assert [p.created_issue for p in read_plan(tmp_path).proposals] == ["", "51"]
        assert read_handoff_file(tmp_path, issue="planner").status == "awaiting_action"

        assert record_created_issues(tmp_path, 7, {0: "50"})
        handoff = read_handoff_file(tmp_path, issue="planner")
        assert (handoff.status, handoff.next_actions) == ("completed", [])

    def test_a_created_issue_is_not_recorded_on_a_newer_plan(self, tmp_path: Path) -> None:
        store_plan(tmp_path, _plan(run_id=8, proposals=1))
        assert not record_created_issues(tmp_path, 7, {0: "50"})
        assert read_plan(tmp_path).proposals[0].created_issue == ""


@pytest.mark.parametrize(("raw", "goal"), [(None, ""), ("  \n", ""), ("  ship\x00 it ", "ship it")])
def test_goal_is_trimmed(raw: str | None, goal: str) -> None:
    assert normalize_goal(raw) == goal


def test_goal_length_is_limited_after_trimming() -> None:
    assert len(normalize_goal(" " + "x" * MAX_GOAL_CHARS + " ")) == MAX_GOAL_CHARS
    with pytest.raises(ValueError, match="2000"):
        normalize_goal("x" * (MAX_GOAL_CHARS + 1))
