"""What `sova run --role planner` gathers before the role runs (sova.cli.commands.planner_facts)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import NativeRelationships, Task, TaskState
from sova.adapters.priority import Priority
from sova.cli.commands import planner_facts
from sova.cli.commands.planner_facts import PlannerFactsError, gather_planner_facts
from sova.config.models import ProjectConfig
from sova.core.planning import IssueFacts, PlannerFacts
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.git.pr import PRLookupError
from sova.supervisor.dependency_graph import invalidate_graph_cache

pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def _clear_graph_cache() -> Iterator[None]:
    invalidate_graph_cache()
    yield
    invalidate_graph_cache()


def _task(number: int, body: str = "", *labels: str, state: TaskState = TaskState.BACKLOG) -> Task:
    return Task(
        id=str(number),
        title=f"Issue {number}",
        body=body,
        state=state,
        labels=list(labels),
        priority=Priority.from_labels(list(labels)),
    )


def _adapter(*tasks: Task, fetched: tuple[Task, ...] = (), native: NativeRelationships | None = None) -> MagicMock:
    """A tracker that lists *tasks* and serves *fetched* only when asked for one by number."""
    adapter = MagicMock(repo="", project_key="", github_user="")
    adapter.list_tasks = AsyncMock(return_value=list(tasks))
    by_number = {task.id: task for task in fetched}

    async def get_task(number: str) -> Task:
        if str(number) not in by_number:
            raise ValueError(f"no issue {number}")
        return by_number[str(number)]

    adapter.get_task = AsyncMock(side_effect=get_task)
    answered = NativeRelationships(blockers={int(task.id): frozenset() for task in tasks})
    adapter.get_native_relationships = AsyncMock(return_value=native or answered)
    return adapter


async def _gather(
    tmp_path: Path,
    adapter: MagicMock,
    *,
    prs: list[dict] | Exception = (),
    pr_files: dict[int, list[str] | Exception] | None = None,
    queue: list[int] | Exception = (),
    run_id: int | None = None,
    config: ProjectConfig | None = None,
) -> PlannerFacts:
    async def files(number: int, **_: object) -> list[str]:
        answer = (pr_files or {}).get(number, [])
        if isinstance(answer, Exception):
            raise answer
        return answer

    def source(answer: object) -> AsyncMock:
        if isinstance(answer, Exception):
            return AsyncMock(side_effect=answer)
        return AsyncMock(return_value=None if answer is None else list(answer))

    with (
        patch.object(planner_facts, "list_open_prs", source(prs)) as list_prs,
        patch.object(planner_facts, "get_pr_files", files),
        patch.object(planner_facts, "load_task_queue", source(queue)),
    ):
        facts = await gather_planner_facts(
            adapter,
            config or ProjectConfig(github_repo="owner/repo"),
            project_dir=tmp_path,
            github_user="octo",
            run_id=run_id,
        )
    assert list_prs.await_args.kwargs["github_user"] == "octo"
    return facts


def _by_number(facts: PlannerFacts) -> dict[int, IssueFacts]:
    return {issue.number: issue for issue in facts.issues}


def _pr(number: int, *closes: int) -> dict:
    refs = [{"number": n} for n in closes]
    return {"number": number, "title": f"PR {number}", "body": "", "headRefName": "x", "closingIssuesReferences": refs}


async def test_every_open_issue_with_its_lane_priority_and_queue(tmp_path: Path) -> None:
    facts = await _gather(
        tmp_path,
        _adapter(
            _task(1, "", "agent:ready", "priority: high"),
            _task(2, "", "agent:human-only"),
            _task(3, "", "agent:interactive-recommended"),
            _task(4),
            _task(5, "", state=TaskState.DONE),
        ),
        queue=[4, 1],
        config=ProjectConfig(github_repo="owner/repo", supervisor={"task_queue": [9]}),
    )

    lanes = {number: (issue.lane, issue.priority) for number, issue in _by_number(facts).items()}
    assert lanes == {
        1: ("autonomous", "high"),
        2: ("human", "undefined"),
        3: ("interactive", "undefined"),
        4: (None, "undefined"),
    }
    assert facts.queue == (4, 1)
    # A queue only the environment sets is not the one the queue write compares the plan's with.
    env_only = ProjectConfig(github_repo="owner/repo", supervisor={"task_queue": [2, 3]})
    assert (await _gather(tmp_path, _adapter(_task(1)), config=env_only, queue=[])).queue == ()


async def test_the_open_issue_listing_is_paged_through(tmp_path: Path) -> None:
    adapter = _adapter(_task(1))
    await _gather(tmp_path, adapter)

    filters = [call.args[0] for call in adapter.list_tasks.await_args_list]
    assert any(f.state == "open" and f.paginate for f in filters)


async def test_dependencies_are_split_into_open_issues_open_prs_and_what_holds_the_issue(tmp_path: Path) -> None:
    body = "## Dependencies\n- #2\n- #5\n- #40\n"
    facts = await _gather(
        tmp_path,
        _adapter(
            _task(1, body),
            _task(2),
            _task(3, "## Dependencies\n- #99\n"),
            _task(4, "", "type: epic"),
            _task(6, "", "agent:on-hold"),
            _task(7),
            _task(8),
            _task(9, "", "agent:ready", state=TaskState.ON_QA),
            # A pull request named as a dependency comes back from the tracker as if it were an issue.
            fetched=(_task(40), _task(5, state=TaskState.DONE)),
            native=NativeRelationships(
                blockers={n: frozenset() for n in (1, 2, 3, 4, 6, 7)}, external={7: frozenset({"other/repo#3"})}
            ),
        ),
        prs=[_pr(40)],
    )

    issues = _by_number(facts)
    assert 40 not in issues
    assert (issues[1].open_dependencies, issues[1].pr_dependencies, issues[1].held) == ((2,), (40,), "")
    assert {number: (issue.held, issue.held_kind) for number, issue in issues.items() if issue.held} == {
        3: ("depends on #99, which could not be found", "blocked"),
        4: ("an epic only groups other issues", "other"),
        6: ("on hold (agent:on-hold)", "hold"),
        7: ("blocked by other/repo#3", "blocked"),
        8: ("its dependencies could not be read", "blocked"),
        9: ("awaiting QA", "progress"),
    }


async def test_overlaps_compare_expected_files_and_what_open_prs_really_change(tmp_path: Path) -> None:
    facts = await _gather(
        tmp_path,
        _adapter(
            _task(1, "Change `sova/core/a.py`."),
            _task(2, "Change `sova/core/a.py` and `docs/x.md`."),
            _task(3, "Change `docs/y.md`."),
            _task(4, "Change `sova/core/a.py`."),
            _task(5, "No file named."),
            _task(6, "", "area:core"),
        ),
        prs=[_pr(40, 4), _pr(41)],
        pr_files={40: ["docs/y.md"], 41: RuntimeError("gh failed")},
    )

    issues = _by_number(facts)
    assert issues[1].expected_files == ("sova/core/a.py",)
    # Issue 4 is judged by its PR, which left a.py alone.
    assert {n: (i.overlaps, i.pr_overlaps) for n, i in issues.items()} == {
        1: ((2, 6), ()),
        2: ((1, 6), ()),
        3: ((), (40,)),
        4: ((1, 2, 6), ()),
        5: ((), ()),
        6: ((1, 2), ()),
    }
    assert issues[5].expected_files is None
    assert issues[4].open_prs == (40,)
    assert {pr.number: pr.files_known for pr in facts.pull_requests} == {40: True, 41: False}


async def test_running_agents_leave_out_this_run_and_dead_ones(tmp_path: Path) -> None:
    async with await get_session() as session, session.begin():
        own = TaskRun(issue_number="1", role="planner", status="running", pid=os.getpid())
        session.add_all(
            [
                own,
                TaskRun(issue_number="2", role="developer", status="running", pid=os.getpid()),
                TaskRun(issue_number="3", role="researcher", status="running", pid=None),
                TaskRun(issue_number="4", role="developer", status="running", pid=2**22 + 1),
                TaskRun(issue_number="5", role="developer", status="done", pid=os.getpid()),
                TaskRun(issue_number="6", role="researcher", status="awaiting_approval", pid=2**22 + 1),
                TaskRun(issue_number="7", role="researcher", status="awaiting_approval", pid=2**22 + 1),
                TaskRun(issue_number="7", role="developer", status="done", pid=2**22 + 1),
            ]
        )
        await session.flush()
        run_id = own.id

    facts = await _gather(tmp_path, _adapter(*(_task(n) for n in range(1, 8))), run_id=run_id)

    assert {n: i.agent for n, i in _by_number(facts).items() if i.agent} == {2: "developer", 3: "researcher"}
    assert {n: i.awaiting_approval for n, i in _by_number(facts).items() if i.awaiting_approval} == {6: "researcher"}
    assert _by_number(facts)[6].in_flight


@pytest.mark.parametrize(
    ("adapter_error", "sources", "message"),
    [
        pytest.param(RuntimeError("down"), {}, "open issues and their dependencies: down", id="issues"),
        pytest.param(None, {"prs": PRLookupError("no gh")}, "open pull requests: no gh", id="pull-requests"),
        pytest.param(None, {"queue": OSError("locked")}, "supervisor queue: locked", id="queue"),
        pytest.param(None, {"prs": [{"number": n} for n in range(100)]}, "stops at 100", id="truncated-prs"),
    ],
)
async def test_an_unreadable_source_is_an_error_never_an_empty_one(
    tmp_path: Path, adapter_error: Exception | None, sources: dict, message: str
) -> None:
    adapter = _adapter(_task(1))
    if adapter_error:
        adapter.list_tasks.side_effect = adapter_error
    with pytest.raises(PlannerFactsError, match=message):
        await _gather(tmp_path, adapter, **sources)


async def test_dependencies_unread_for_every_issue_fail_the_run(tmp_path: Path) -> None:
    adapter = _adapter(_task(1), _task(2), native=NativeRelationships(unverified=frozenset({1, 2})))
    with pytest.raises(PlannerFactsError, match="dependencies of any open issue"):
        await _gather(tmp_path, adapter)


async def test_a_jira_project_keeps_an_issue_whose_number_a_pr_shares(tmp_path: Path) -> None:
    config = ProjectConfig(github_repo="owner/repo")
    config.task_source.type = "jira"
    facts = await _gather(tmp_path, _adapter(_task(40)), prs=[_pr(40)], config=config)
    assert list(_by_number(facts)) == [40]
