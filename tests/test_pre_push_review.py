"""Issue #1737: the reviewer's own review runs on the local diff before the first push."""

from __future__ import annotations

import asyncio
import importlib
import json
import re
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select
from structlog.testing import capture_logs

from sova.adapters.base import Task, TaskState
from sova.cli.commands.run import _load_checkpoint
from sova.config.models import (
    AgentConfig,
    LLMConfig,
    PipelineDefinitions,
    ProjectConfig,
    ReviewConfig,
    ReviewPanelConfig,
    _warn_retired_routes,
)
from sova.core.context import ExecutionContext
from sova.core.pre_push_review import PRE_PUSH_REVIEW_KEY, PrePushReview, ReviewOutcome
from sova.core.review.comments import ReviewFinding, ReviewResult
from sova.core.review.run import prompt_diff
from sova.core.state import TaskStatus
from sova.core.steps import (
    RETIRED_STEPS,
    STEP_REGISTRY,
    build_configured_pipeline,
    get_address_review_step_names,
    get_developer_step_names,
    get_planner_step_names,
    get_researcher_step_names,
    resumed_steps,
    validate_pipeline,
)
from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
from sova.core.steps._pre_push import settle_branch, unwind_to
from sova.core.steps.address_review import AddressReviewStep, _checked_content
from sova.core.steps.post_review_summary import PostReviewSummaryStep, post_pre_push_summary
from sova.core.steps.revalidate import RevalidateStep
from sova.core.steps.review import ReviewStep
from sova.core.steps.validate import ValidateStep
from sova.core.workflow import WorkflowEngine
from sova.db.models import CostRecord, TaskRun
from sova.db.session import get_session, init_db
from sova.llm.models import LLMResult
from sova.roles.developer import DeveloperRole
from sova.roles.reviewer import ReviewerRole
from sova.utils.review_markers import is_pre_push_summary, parse_pre_push_sha, parse_summary_rows
from sova.work.state import (
    PRFacts,
    WorkItemState,
    build_pr_facts,
    describe_reason_chain,
    resolve_next_action,
)
from sova.work.verdict import parse_review_history
from tests.process_fakes import EditingAgentRuntime, git, init_git_project

_LOGIN = "sova-bot"
# The posted review bodies of the running test, as GitHub would list them (see ``pr_reviews``).
_PR_BODIES: list[list[str]] = []
_BODY = "".join(f"line {i}\n" for i in range(1, 41))


def _commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return _head(repo)


def _head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def _subjects(repo: Path) -> list[str]:
    return git(repo, "log", "--reverse", "--format=%s", "main..HEAD").splitlines()


def _edit(repo: Path, name: str, line: int, text: str) -> None:
    lines = (repo / name).read_text(encoding="utf-8").splitlines(keepends=True)
    lines[line - 1] = text + "\n"
    (repo / name).write_text("".join(lines), encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A branch with two commits on ``main``: one that adds a.py and one that adds b.py."""
    root = init_git_project(tmp_path / "project")
    git(root, "checkout", "-q", "-b", "feat/issue-42")
    (root / "a.py").write_text(_BODY, encoding="utf-8")
    _commit(root, "feat(core): add a")
    (root / "b.py").write_text(_BODY, encoding="utf-8")
    _commit(root, "feat(core): add b")
    return root


@pytest.fixture(autouse=True)
def pr_ref(tmp_path: Path):
    """The head branch and commit GitHub reports for the run's PR: the pushed worktree's."""

    async def lookup(*_args: object, **_kwargs: object) -> tuple[str, str]:
        return "feat/issue-42", _head(tmp_path / "project")

    mock = AsyncMock(side_effect=lookup)
    with patch("sova.core.steps.post_review_summary.get_pr_branch_and_head_sha", mock):
        yield mock


@pytest.fixture(autouse=True)
def pr_reviews():
    """The strict read of the PR's reviews: it sees what was posted through ``_adapter()``."""
    posted: list[str] = []

    async def read(*_args: object, **_kwargs: object) -> list[dict]:
        return [{"user": {"login": _LOGIN}, "body": b} for b in posted]

    mock = AsyncMock(side_effect=read)
    mock.posted = posted
    _PR_BODIES.append(posted)
    with patch("sova.core.steps.post_review_summary.fetch_pr_reviews", mock):
        yield mock
    _PR_BODIES.pop()


def _adapter(bodies: list[str] | None = None) -> AsyncMock:
    """A tracker whose PR keeps every review posted on it."""
    posted = bodies if bodies is not None else []
    adapter = AsyncMock()
    adapter.get_pr_reviews.side_effect = lambda _pr: [SimpleNamespace(reviewer=_LOGIN, body=b) for b in posted]

    def post(_pr: int, *, body: str, **_kwargs: object) -> bool:
        posted.append(body)
        _PR_BODIES[-1].append(body)
        return True

    adapter.post_pr_review.side_effect = post
    return adapter


def _ctx(repo: Path, *, config: ProjectConfig | None = None, **fields: object) -> ExecutionContext:
    values: dict = {
        "project_dir": repo,
        "config": config or ProjectConfig(github_user=_LOGIN),
        "adapter": _adapter(),
        "issue_number": "42",
        "branch_name": "feat/issue-42",
        "task": Task(id="42", title="Add a and b", body="Add both files.", state=TaskState.IN_PROGRESS),
        "task_run_id": 7,
    }
    ctx = ExecutionContext(**{**values, **fields})
    ctx.pipeline_step_names = tuple(get_developer_step_names())
    return ctx


def _finding(name: str = "a.py", line: int = 5, severity: int = 7, description: str = "Off by one here") -> dict:
    return {
        "file": name,
        "line": line,
        "severity": severity,
        "category": "bug",
        "description": description,
        "suggestion": "Fix it",
    }


def _model(*findings: dict, cost: str = "0.10") -> AsyncMock:
    reply = json.dumps({"findings": list(findings), "summary": "Reviewed."})
    return AsyncMock(return_value=LLMResult(text=reply, model="claude-sonnet-5-6", cost_usd=Decimal(cost)))


def _retried(*findings: dict) -> AsyncMock:
    """A review whose first reply is unreadable, so it takes two calls."""
    reply = json.dumps({"findings": list(findings), "summary": "Reviewed."})
    return AsyncMock(
        side_effect=[
            LLMResult(text="no json here", model="claude-sonnet-5-6", cost_usd=Decimal("0.01")),
            LLMResult(text=reply, model="claude-sonnet-5-6", cost_usd=Decimal("0.02")),
        ]
    )


async def _review(ctx: ExecutionContext, model: AsyncMock) -> PrePushReview:
    with patch("sova.core.review.run.invoke", model):
        result = await ReviewStep().execute(ctx)
    assert result.success
    assert ctx.pre_push_review is not None
    return ctx.pre_push_review


def _agent(edit, statuses: list[str], *, evidence: str = "a.py:5") -> AsyncMock:
    """A fix agent that runs *edit* and decides the prompt's findings, in order, as *statuses* say."""

    async def dispatch(_step: object, prompt: str, **_kwargs: object) -> LLMResult:
        edit()
        text = _reply(prompt, statuses, evidence=evidence)
        return LLMResult(text=text, model="claude-opus-5-6", cost_usd=Decimal("0.20"))

    return AsyncMock(side_effect=dispatch)


def _reply(prompt: str, statuses: list[str], *, evidence: str = "a.py:5") -> str:
    refs = re.findall(r"\(ref: (handoff:[0-9a-f]+)\)", prompt)
    nonce = re.search(r'<sova-decisions id="([0-9a-f]+)">', prompt)
    assert nonce is not None
    assert len(refs) == len(statuses)
    decisions = [
        {"ref": ref, "status": status, "evidence": evidence, "reply": "Not a defect"}
        for ref, status in zip(refs, statuses, strict=True)
    ]
    return f'Done.\n<sova-decisions id="{nonce.group(1)}">\n{json.dumps(decisions)}\n</sova-decisions>'


async def _address(ctx: ExecutionContext, agent: AsyncMock) -> AddressReviewStep:
    step = AddressReviewStep()
    with patch("sova.core.steps.address_review.dispatch_prompt", agent):
        result = await step.execute(ctx)
    assert result.success, result.error
    return step


class TestPipelineShape:
    def test_the_review_and_its_fixes_run_before_the_first_push(self) -> None:
        names = get_developer_step_names()
        start = names.index("commit")
        assert names[start : start + 8] == [
            "commit",
            "validate",
            "review",
            "address_review",
            "revalidate",
            "push",
            "create_pr",
            "post_review_summary",
        ]

    @pytest.mark.parametrize("retired", sorted(RETIRED_STEPS))
    def test_a_removed_step_is_in_no_pipeline_and_no_registry(self, retired: str) -> None:
        defaults = PipelineDefinitions()
        for names in (
            get_developer_step_names(),
            get_address_review_step_names(),
            get_researcher_step_names(),
            get_planner_step_names(),
            defaults.developer,
            defaults.address_review,
            defaults.researcher,
            STEP_REGISTRY,
        ):
            assert retired not in names

    def test_a_configured_list_naming_removed_steps_builds_without_them_and_warns(self) -> None:
        with capture_logs() as logs:
            steps = build_configured_pipeline([], ["develop", "simplify", "self_review", "commit", "extract_memory"])
        assert [s.name for s in steps] == ["develop", "commit"]
        warning = next(entry for entry in logs if entry["event"] == "pipeline.retired_steps_ignored")
        assert warning["steps"] == ["simplify", "self_review", "extract_memory"]

    def test_a_list_naming_only_removed_steps_builds_the_defaults(self) -> None:
        steps = build_configured_pipeline(["develop", "commit"], ["extract_memory"])
        assert [s.name for s in steps] == ["develop", "commit"]

    def test_a_step_that_never_existed_still_raises(self) -> None:
        with pytest.raises(ValueError, match="tidy_up"):
            build_configured_pipeline([], ["develop", "tidy_up"])

    def test_a_review_whose_findings_nobody_fixes_is_warned_about(self) -> None:
        assert validate_pipeline(["commit", "review", "push"]) == [
            "step 'review' without 'address_review', 'revalidate', 'post_review_summary'"
        ]

    def test_a_route_for_a_removed_step_is_dropped_and_warned_about_once(self) -> None:
        _warn_retired_routes.cache_clear()
        with capture_logs() as logs:
            routing = LLMConfig(routing={"simplify": "x", "self_review": "y", "develop": "z"}).routing
            LLMConfig(routing={"simplify": "x", "self_review": "y"})
        assert routing == {"develop": "z"}
        assert [e["routes"] for e in logs if e["event"] == "config.retired_routes_ignored"] == [
            ["self_review", "simplify"]
        ]

    def test_a_status_stored_by_a_removed_step_still_reads(self) -> None:
        assert TaskStatus("simplifying") is TaskStatus.DEVELOPING
        with pytest.raises(ValueError, match="tidying"):
            TaskStatus("tidying")

    def test_the_progress_bar_lists_the_same_steps(self) -> None:
        script = Path("sova/dashboard/static/js/core/pipeline.js")
        text = (Path(__file__).parents[1] / script).read_text(encoding="utf-8")
        lists = [re.findall(r"'(\w+)'", body) for body in re.findall(r"= \[([^\]]*)\];", text)]
        for names in (
            get_developer_step_names(),
            get_address_review_step_names(),
            get_researcher_step_names(),
            get_planner_step_names(),
        ):
            assert names in lists

    def test_the_test_baseline_is_ignored_and_not_tracked(self) -> None:
        root = Path(__file__).parents[1]
        assert git(root, "ls-files", ".sova") == ""
        assert git(root, "check-ignore", ".sova/test-baseline.json").strip() == ".sova/test-baseline.json"


def test_the_import_paths_the_commands_name_still_resolve() -> None:
    """``/review-pr`` runs these imports in installed projects, whose copy of the command can be older than SOVA."""
    commands = Path(__file__).parents[1] / "sova" / "commands" / "data" / "commands"
    named = {
        match.groups()
        for path in commands.glob("*.md")
        for match in re.finditer(r"from (sova\.[\w.]+) import (\w+)", path.read_text(encoding="utf-8"))
    }
    assert ("sova.roles._review_format", "format_from_json") in named
    assert [(module, name) for module, name in named if not hasattr(importlib.import_module(module), name)] == []


class TestResumeOfAnOlderRun:
    """Where a run stored by a version that still had the removed steps continues."""

    NAMES = tuple(get_developer_step_names())

    @pytest.mark.parametrize("stopped_at", ["simplify", "self_review"])
    def test_a_run_stopped_at_a_removed_editing_step_continues_after_develop(self, stopped_at: str) -> None:
        completed = frozenset({"sync", "assess", "develop", "check_new_code", "simplify"})
        left = resumed_steps(completed, stopped_at, self.NAMES)
        assert left & set(self.NAMES) == {"sync", "assess", "develop"}

    def test_a_run_stopped_at_extract_memory_continues_at_the_step_after_it(self) -> None:
        completed = frozenset(self.NAMES[: self.NAMES.index("handoff_to_reviewer")])
        left = resumed_steps(completed, "extract_memory", self.NAMES)
        assert [n for n in self.NAMES if n not in left] == ["handoff_to_reviewer"]

    @pytest.mark.parametrize(
        ("completed", "stopped_at", "skipped"),
        [({"develop", "commit"}, "push", False), ({"develop", "push"}, "create_pr", True)],
    )
    def test_only_a_completed_push_skips_the_review(self, completed: set[str], stopped_at: str, skipped: bool) -> None:
        left = resumed_steps(frozenset(completed), stopped_at, self.NAMES)
        assert left & {"review", "address_review", "revalidate"} == (
            {"review", "address_review", "revalidate"} if skipped else set()
        )

    def test_a_fix_step_whose_decisions_were_lost_runs_again(self) -> None:
        completed = frozenset({"develop", "review", "address_review"})
        left = resumed_steps(completed, "address_review", self.NAMES, fixes_recorded=False)
        assert left == {"develop", "review"}

    async def test_a_resume_passes_its_completed_steps_on_to_the_next(self, repo: Path) -> None:
        await init_db(repo)
        async with await get_session(repo) as session, session.begin():
            run = TaskRun(issue_number="42", status=TaskStatus.FAILED.value, role="developer")
            session.add(run)
        ctx = _ctx(repo, task_run_id=run.id, completed_steps=frozenset({"push"}))
        engine = WorkflowEngine(steps=build_configured_pipeline(["push", "review"], []), ctx=ctx)

        engine._task_run_id = run.id
        await engine._sync_task_run_context()

        checkpoint = await _load_checkpoint(run.id, "42")
        assert checkpoint["completed_steps"] >= {"push", "review", "address_review", "revalidate"}

    def test_the_address_review_pipeline_keeps_its_own_fix_step(self) -> None:
        left = resumed_steps(frozenset({"push"}), "create_pr", tuple(get_address_review_step_names()))
        assert "address_review" not in left

    async def test_a_finished_researcher_run_completes(self, tmp_path: Path) -> None:
        names = get_researcher_step_names()
        ctx = _ctx(tmp_path, task_run_id=None, completed_steps=frozenset(names), resume_step="extract_memory")
        with patch.object(ExecutionContext, "is_budget_exceeded", False):
            result = await WorkflowEngine(steps=build_configured_pipeline(names, []), ctx=ctx).run()
        assert result.success
        assert result.steps_completed == 0


class TestReviewStep:
    async def test_findings_are_recorded_with_the_reviewed_commit_and_nothing_is_posted(self, repo: Path) -> None:
        ctx = _ctx(repo)

        review = await _review(ctx, _model(_finding(), _finding("b.py", 9, 2, "Name is unclear")))

        assert review.outcome is ReviewOutcome.FINDINGS
        assert [(f["file"], f["severity"]) for f in review.findings] == [("a.py", 7), ("b.py", 2)]
        assert (review.reviewed_sha, review.run_id, review.partial) == (_head(repo), 7, False)
        ctx.adapter.post_pr_review.assert_not_awaited()
        assert ctx.cost_usd == Decimal("0.10")

    async def test_the_reviewer_role_finds_the_same_in_the_same_diff(self, repo: Path) -> None:
        findings = [_finding(), _finding("b.py", 9, 2, "Name is unclear")]
        step_model, role_model = _model(*findings), _model(*findings)
        ctx = _ctx(repo)
        review = await _review(ctx, step_model)

        diff = await prompt_diff(ctx, git(repo, "diff", "main...HEAD"), _head(repo), base_ref="main")
        with patch("sova.core.review.run.invoke", role_model):
            result = await ReviewerRole()._run_review(_ctx(repo), ctx.task, diff, ["a.py", "b.py"])

        kept = ("file", "line", "severity", "category", "description", "suggestion")
        assert [{k: f[k] for k in kept} for f in review.findings] == result.actionable_dicts()
        assert step_model.await_args.kwargs["model"] == role_model.await_args.kwargs["model"]
        # Each quoted block carries a random id.
        prompts = [re.sub(r'id="[0-9a-f]+"', "", m.await_args.args[0]) for m in (step_model, role_model)]
        assert prompts[0] == prompts[1]

    async def test_function_context_is_read_at_the_reviewed_commit(self, repo: Path) -> None:
        ctx = _ctx(repo)
        with patch("sova.core.review.run.function_context_diff", AsyncMock(return_value=None)) as read:
            review = await _review(ctx, _model())

        read.assert_awaited_once_with(repo, "main", review.reviewed_sha)

    async def test_no_findings_leave_nothing_to_address_or_post(self, repo: Path) -> None:
        ctx = _ctx(repo)
        review = await _review(ctx, _model())

        assert review.outcome is ReviewOutcome.CLEAN
        ctx.pr_number = 99
        assert await AddressReviewStep().can_skip(ctx)
        assert await PostReviewSummaryStep().can_skip(ctx)

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(AsyncMock(side_effect=RuntimeError("provider down")), id="failed"),
            pytest.param(
                AsyncMock(return_value=LLMResult(text="no json here", model="m", cost_usd=Decimal("0.1"))),
                id="unparseable",
            ),
        ],
    )
    async def test_a_failed_review_is_never_recorded_as_clean(self, repo: Path, model: AsyncMock) -> None:
        ctx = _ctx(repo)
        review = await _review(ctx, model)

        assert review.outcome is ReviewOutcome.UNAVAILABLE
        assert review.reason
        ctx.pr_number = 99
        assert await AddressReviewStep().can_skip(ctx)
        assert await PostReviewSummaryStep().can_skip(ctx)

    async def test_a_slow_review_ends_before_the_engine_fails_the_step(self, repo: Path) -> None:
        async def hang(*_args: object, **_kwargs: object) -> LLMResult:
            await asyncio.sleep(30)
            raise AssertionError("the review was not stopped")

        ctx = _ctx(repo)
        with patch.object(ExecutionContext, "step_time_remaining", 90.05):
            review = await _review(ctx, AsyncMock(side_effect=hang))

        assert (review.outcome, review.reason) == (ReviewOutcome.UNAVAILABLE, "the review ran out of time")

    async def test_a_cancelled_run_is_not_swallowed(self, repo: Path) -> None:
        step, ctx = ReviewStep(), _ctx(repo)
        with patch("sova.core.review.run.invoke", AsyncMock(side_effect=asyncio.CancelledError)):
            with pytest.raises(asyncio.CancelledError):
                await step.execute(ctx)

    @pytest.mark.parametrize(
        ("case", "outcome"),
        [
            ("empty diff", ReviewOutcome.NOT_RUN),
            ("disabled", ReviewOutcome.NOT_RUN),
            ("budget", ReviewOutcome.UNAVAILABLE),
        ],
    )
    async def test_a_skipped_review_calls_no_model(self, repo: Path, case: str, outcome: ReviewOutcome) -> None:
        ctx = _ctx(repo)
        if case == "empty diff":
            git(repo, "reset", "-q", "--hard", "main")
        elif case == "disabled":
            ctx.config.review.enabled = False
        else:
            ctx.cost_usd = ctx.config.agent.max_budget * Decimal("0.7")
        model = _model(_finding())

        review = await _review(ctx, model)

        assert review.outcome is outcome
        model.assert_not_awaited()

    async def test_a_run_whose_pr_exists_is_not_reviewed_here(self, repo: Path) -> None:
        assert await ReviewStep().can_skip(_ctx(repo, pr_number=99))

    async def test_an_edit_validate_left_behind_is_folded_in_and_reviewed(self, repo: Path) -> None:
        _edit(repo, "a.py", 5, "left behind")
        ctx = _ctx(repo)

        review = await _review(ctx, _model())

        assert "left behind" in git(repo, "show", f"{review.reviewed_sha}:a.py")
        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert git(repo, "status", "--porcelain") == ""

    async def test_the_step_writes_one_cost_record(self, repo: Path) -> None:
        ctx = _ctx(repo, task_run_id=None)
        with patch("sova.core.review.run.invoke", _model(_finding())):
            result = await WorkflowEngine(steps=[ReviewStep()], ctx=ctx).run()

        async with await get_session(repo) as session:
            records = (await session.scalars(select(CostRecord))).all()
            run = await session.get(TaskRun, result.task_run_id)
            assert [(r.phase, r.cost_usd) for r in records] == [("review", Decimal("0.10"))]
            assert run.assessment_json[PRE_PUSH_REVIEW_KEY]["review"]["outcome"] == "findings"

    async def test_two_calls_still_make_one_cost_record(self, repo: Path) -> None:
        ctx = _ctx(repo, task_run_id=None)
        model = _retried(_finding())
        with patch("sova.core.review.run.invoke", model):
            await WorkflowEngine(steps=[ReviewStep()], ctx=ctx).run()

        async with await get_session(repo) as session:
            records = (await session.scalars(select(CostRecord))).all()
        assert model.await_count == 2
        assert [(r.phase, r.cost_usd) for r in records] == [("review", Decimal("0.03"))]

    async def test_the_reviewer_role_charges_each_call_once(self, repo: Path) -> None:
        ctx = _ctx(repo)
        with patch("sova.core.review.run.invoke", _retried(_finding())):
            result = await ReviewerRole()._run_review(ctx, ctx.task, git(repo, "diff", "main...HEAD"), ["a.py"])

        assert (ctx.cost_usd, result.total_cost) == (Decimal("0.03"), Decimal("0.03"))

    @pytest.mark.parametrize(
        ("findings", "outcome"),
        [([], ReviewOutcome.UNAVAILABLE), ([_finding()], ReviewOutcome.FINDINGS)],
        ids=["nothing found", "one finding"],
    )
    async def test_a_partly_reviewed_diff_is_never_clean(
        self, repo: Path, findings: list[dict], outcome: ReviewOutcome
    ) -> None:
        chunks = ["diff --git a/a.py b/a.py\n+first", "diff --git a/b.py b/b.py\n+second"]
        reply = json.dumps({"findings": findings, "summary": "Reviewed."})

        async def model(prompt: str, **_kwargs: object) -> LLMResult:
            if "+second" in prompt:
                raise RuntimeError("provider down")
            return LLMResult(text=reply, model="m", cost_usd=Decimal("0.01"))

        ctx = _ctx(repo)
        with patch("sova.core.review.run._chunk_diff", return_value=chunks):
            review = await _review(ctx, AsyncMock(side_effect=model))

        assert review.outcome is outcome
        assert review.partial is bool(findings)

    async def test_a_settle_that_raises_leaves_the_edits_pending_on_the_old_head(self, repo: Path) -> None:
        _edit(repo, "a.py", 5, "left behind")
        start = _head(repo)

        async def half_folded(_ctx: ExecutionContext) -> str:
            _commit(repo, "fixup! feat(core): add a")
            raise OSError("disk full")

        with patch("sova.core.steps.review.settle_branch", half_folded):
            review = await _review(_ctx(repo), _model())

        assert (review.outcome, review.reason) == (ReviewOutcome.UNAVAILABLE, "OSError: disk full")
        assert _head(repo) == start
        assert git(repo, "status", "--porcelain").split() == ["M", "a.py"]

    async def test_a_null_description_and_a_string_line_are_read(self, repo: Path) -> None:
        item = {**_finding(), "description": None, "line": "5"}

        review = await _review(_ctx(repo), _model(item))

        assert [(f["description"], f["line"]) for f in review.findings] == [("", 5)]


class TestAddressBeforeTheFirstPush:
    async def test_every_finding_reaches_the_agent_and_each_fix_lands_in_its_own_commit(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding(), _finding("b.py", 9, 2, "Name is unclear")))
        agent = _agent(lambda: _edit(repo, "a.py", 5, "fixed"), ["fixed", "declined"])

        step = await _address(ctx, agent)

        prompt = agent.await_args.args[1]
        assert "Off by one here" in prompt
        assert "Name is unclear" in prompt
        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert "fixed" in git(repo, "show", "HEAD~1:a.py")
        assert [d["status"] for d in ctx.pre_push_review.decisions] == ["fixed", "declined"]
        assert (await step.validate_output(ctx)).passed
        # The decisions of an address cycle on a PR are another record.
        assert ctx.address_decisions == []
        assert not ctx.address_cycle_recorded

    @pytest.mark.parametrize("when", ["before", "during"])
    async def test_a_commit_made_on_top_of_the_review_is_folded_too(self, repo: Path, when: str) -> None:
        """A timed-out attempt's partial-work commit, or one the agent made against its instructions."""
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def edit_and_commit() -> None:
            _edit(repo, "a.py", 5, "fixed")
            _commit(repo, "chore(core): preserve partial work from address_review (timeout)")

        if when == "before":
            edit_and_commit()
        await _address(ctx, _agent(edit_and_commit if when == "during" else lambda: None, ["fixed"]))

        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert "fixed" in git(repo, "show", "HEAD~1:a.py")

    async def test_a_second_attempt_folds_the_agents_commit_on_a_rewritten_branch(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))
        await _address(ctx, _agent(lambda: _edit(repo, "a.py", 5, "fixed"), ["fixed"]))
        rewritten = _head(repo)
        assert ctx.pre_push_review.settled_sha == rewritten

        def edit_and_commit() -> None:
            _edit(repo, "a.py", 7, "again")
            _commit(repo, "fix(core): address the review")

        await _address(ctx, _agent(edit_and_commit, ["fixed"]))

        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert "again" in git(repo, "show", "HEAD~1:a.py")

    async def test_a_commit_on_a_tip_the_agent_amended_is_folded_too(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def amend_then_commit() -> None:
            _edit(repo, "b.py", 5, "amended")
            git(repo, "commit", "-q", "--amend", "--no-edit", "-a")
            _edit(repo, "a.py", 5, "fixed")
            _commit(repo, "fix(core): address the review")

        await _address(ctx, _agent(amend_then_commit, ["fixed"]))

        # Edits spanning both commits fit none of them, so they land in the tip.
        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert "fixed" in git(repo, "show", "HEAD:a.py")
        assert "amended" in git(repo, "show", "HEAD:b.py")
        assert git(repo, "status", "--porcelain") == ""

    async def test_a_finished_fix_step_is_recorded_as_decided(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))
        assert not ctx.pre_push_review.decided

        await _address(ctx, _agent(lambda: _edit(repo, "a.py", 5, "fixed"), ["fixed"]))

        assert PrePushReview.from_dict(ctx.pre_push_review.to_dict()).decided

    async def test_an_unreadable_history_fails_the_unwind(self, repo: Path) -> None:
        assert "could not be read" in await unwind_to(_ctx(repo), "0" * 40)

    async def test_a_commit_that_cannot_be_unwound_fails_the_step(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def commit_and_lock() -> None:
            _edit(repo, "a.py", 5, "fixed")
            _commit(repo, "fix(core): address the review")
            (repo / ".git" / "refs" / "heads" / "feat" / "issue-42.lock").write_text("", encoding="utf-8")

        with patch("sova.core.steps.address_review.dispatch_prompt", _agent(commit_and_lock, ["fixed"])):
            result = await AddressReviewStep().execute(ctx)

        assert not result.success
        assert "could not be unwound" in result.error

    async def test_tracked_runtime_state_does_not_fail_the_gate(self, repo: Path) -> None:
        baseline = ".sova/test-baseline.json"
        (repo / baseline).parent.mkdir(parents=True, exist_ok=True)
        (repo / baseline).write_text("{}\n", encoding="utf-8")
        git(repo, "add", "-f", baseline)
        git(repo, "commit", "-q", "-m", "chore(core): track the baseline")
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def edit() -> None:
            _edit(repo, "a.py", 5, "fixed")
            (repo / baseline).write_text('{"failed": []}\n', encoding="utf-8")

        step = await _address(ctx, _agent(edit, ["fixed"]))

        assert (await step.validate_output(ctx)).passed
        assert "fixed" in git(repo, "show", "HEAD:a.py")
        assert git(repo, "show", f"HEAD:{baseline}").strip() == "{}"

    async def test_a_base_that_cannot_be_resolved_is_named_by_the_gate(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))
        step = await _address(ctx, _agent(lambda: _edit(repo, "a.py", 5, "fixed"), ["fixed"]))

        with patch("sova.core.steps.address_review._resolve_base_ref", AsyncMock(return_value=None)):
            gate = await step.validate_output(ctx)

        assert not gate.passed
        assert "could not be resolved" in gate.reason

    async def test_a_fix_across_commits_goes_into_the_tip(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def edit_both() -> None:
            _edit(repo, "a.py", 5, "fixed")
            _edit(repo, "b.py", 5, "fixed")

        await _address(ctx, _agent(edit_both, ["fixed"]))

        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert git(repo, "status", "--porcelain") == ""
        assert "fixed" in git(repo, "show", "HEAD:a.py")

    @pytest.mark.parametrize("edited", [("a.py",), ("a.py", "b.py"), ()])
    async def test_a_fix_in_a_tracked_rules_file_is_pushed_too(self, repo: Path, edited: tuple[str, ...]) -> None:
        """A tracked file under .claude/ is the branch's own; an untracked one there stays out of the commit."""
        rules = ".claude/rules/x.md"
        (repo / rules).parent.mkdir(parents=True)
        (repo / rules).write_text(_BODY, encoding="utf-8")
        git(repo, "add", "-f", rules)
        git(repo, "commit", "-q", "-m", "docs(core): add x")
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding(rules)))

        def edit() -> None:
            for name in (rules, *edited):
                _edit(repo, name, 5, "fixed")
            (repo / ".claude" / "scratch.md").write_text("notes", encoding="utf-8")

        step = await _address(ctx, _agent(edit, ["fixed"], evidence=f"{rules}:5"))

        assert (await step.validate_output(ctx)).passed
        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b", "docs(core): add x"]
        assert all("fixed" in git(repo, "show", f"HEAD:{name}") for name in (rules, *edited))
        assert git(repo, "ls-files", ".claude").split() == [rules]

    async def test_what_the_render_changed_is_folded_and_stamped(self, repo: Path) -> None:
        """A changed, a new and a removed rendered command under .claude/ all reach the branch (#1800)."""
        commands = repo / ".claude" / "commands"
        commands.mkdir(parents=True)
        for name in ("a.md", "gone.md"):
            (commands / name).write_text("old\n", encoding="utf-8")
        _commit(repo, "docs(core): render commands")
        render = "cd .claude/commands && cp ../../a.py a.md && cp ../../a.py new.md && rm -f gone.md"
        config = ProjectConfig(github_user=_LOGIN, render_cmd=render, agent=AgentConfig(sandbox=True))
        ctx = _ctx(repo, config=config, worktree_dir=repo, task_run_id=None)
        review = await _review(ctx, _model(_finding()))

        def edit(prompt: str) -> str:
            _edit(repo, "a.py", 5, "fixed")
            (repo / ".claude" / "scratch.md").write_text("notes", encoding="utf-8")
            return _reply(prompt, ["fixed"])

        step = AddressReviewStep()
        with patch("sova.core.agent_dispatch.get_runtime", return_value=EditingAgentRuntime(edit)):
            result = await step.execute(ctx)

        assert result.success, result.error
        assert (await step.validate_output(ctx)).passed
        assert git(repo, "ls-files", ".claude").split() == [".claude/commands/a.md", ".claude/commands/new.md"]
        assert "fixed" in git(repo, "show", "HEAD:.claude/commands/a.md")
        assert [d["checked_tree"] for d in review.decisions] == [git(repo, "rev-parse", "HEAD^{tree}").strip()]
        assert git(repo, "status", "--porcelain").split() == ["??", ".claude/scratch.md"]

    @pytest.mark.parametrize("folds", [True, False])
    async def test_what_earlier_renders_left_behind_does_not_disturb_the_next_round(
        self, repo: Path, folds: bool
    ) -> None:
        """A name already committed, removed or discarded since only filters the changes git reports (#1800)."""
        commands = repo / ".claude" / "commands"
        commands.mkdir(parents=True)
        for name in ("committed.md", "removed.md"):
            (commands / name).write_text("rendered\n", encoding="utf-8")
        ctx = _ctx(repo, worktree_dir=repo)
        ctx.rendered_paths = {f".claude/commands/{name}.md" for name in ("committed", "removed", "discarded", "new")}
        assert await settle_branch(ctx) == ""
        (commands / "removed.md").unlink()
        assert await settle_branch(ctx) == ""
        assert git(repo, "ls-files", ".claude").split() == [".claude/commands/committed.md"]

        _edit(repo, "a.py", 5, "fixed")
        (commands / "new.md").write_text("rendered\n", encoding="utf-8")
        stamped = await _checked_content(ctx)
        fold = patch("sova.core.steps._pre_push.fold_fix_into_branch", AsyncMock(return_value=False))
        with nullcontext() if folds else fold:
            assert await settle_branch(ctx) == ""

        assert stamped == git(repo, "rev-parse", "HEAD^{tree}").strip()
        assert git(repo, "ls-files", ".claude").split() == [
            ".claude/commands/committed.md",
            ".claude/commands/new.md",
        ]
        assert git(repo, "status", "--porcelain") == ""

    async def test_a_failed_fold_falls_back_to_the_branch_tip(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))
        with patch("sova.core.steps._pre_push.fold_fix_into_branch", AsyncMock(return_value=False)):
            await _address(ctx, _agent(lambda: _edit(repo, "a.py", 5, "fixed"), ["fixed"]))

        assert _subjects(repo) == ["feat(core): add a", "feat(core): add b"]
        assert "fixed" in git(repo, "show", "--format=", "HEAD", "--", "a.py")

    async def test_a_crashed_agent_fails_the_step_and_keeps_its_edits(self, repo: Path) -> None:
        ctx = _ctx(repo)
        await _review(ctx, _model(_finding()))

        def crash(*_args: object, **_kwargs: object) -> None:
            _edit(repo, "a.py", 5, "half a fix")
            raise RuntimeError("agent died")

        with patch("sova.core.steps.address_review.dispatch_prompt", AsyncMock(side_effect=crash)):
            result = await AddressReviewStep().execute(ctx)
        assert (result.success, result.error) == (False, "agent died")

        await _address(ctx, _agent(lambda: None, ["fixed"]))
        assert "half a fix" in git(repo, "show", "HEAD~1:a.py")

    async def test_the_step_on_a_pr_ignores_the_pre_push_record(self, repo: Path) -> None:
        ctx = _ctx(repo, pr_number=99, pipeline_variant="address_review")
        ctx.pre_push_review = PrePushReview(ReviewOutcome.CLEAN)
        ctx.pipeline_step_names = tuple(get_address_review_step_names())
        assert not await AddressReviewStep().can_skip(ctx)


class TestRevalidate:
    @staticmethod
    def _hook(repo: Path, body: str = "exit 0") -> None:
        hook = repo / ".git" / "hooks" / "pre-push"
        hook.write_text(f"#!/bin/sh\necho run >> .git/hook-runs\n{body}\n", encoding="utf-8")
        hook.chmod(0o755)

    async def test_it_runs_only_when_a_fix_moved_the_branch(self, repo: Path) -> None:
        self._hook(repo)
        ctx = _ctx(repo)
        first = ValidateStep()
        assert (await first.execute(ctx)).success
        assert (await first.verify_output(ctx)).passed
        assert await RevalidateStep().can_skip(ctx)

        _edit(repo, "b.py", 5, "fixed")
        git(repo, "commit", "-q", "--amend", "--no-edit", "-a")

        again = RevalidateStep()
        assert not await again.can_skip(ctx)
        assert (await again.execute(ctx)).success
        assert (await again.verify_output(ctx)).passed
        assert ctx.validated_head == _head(repo)
        assert (repo / ".git" / "hook-runs").read_text(encoding="utf-8").count("run") == 2

    @pytest.mark.parametrize(("done", "skipped"), [({"revalidate"}, False), ({"revalidate", "push"}, True)])
    async def test_an_unpushed_resume_checks_the_head_again(self, repo: Path, done: set[str], skipped: bool) -> None:
        ctx = _ctx(repo, completed_steps=frozenset(done))
        ctx.validated_head = "0" * 40

        assert await RevalidateStep().can_skip(ctx) is skipped

    async def test_a_hook_that_never_passed_validates_nothing(self, repo: Path) -> None:
        self._hook(repo, "exit 1")
        ctx = _ctx(repo)
        ctx.cost_usd = ctx.config.agent.max_budget * Decimal("0.9")
        step = ValidateStep()

        assert (await step.execute(ctx)).success
        gate = await step.verify_output(ctx)

        # A failing hook with too little budget for a fix does not stop the run: the push runs the hook itself.
        assert gate.passed
        assert ctx.validated_head == ""
        assert not await RevalidateStep().can_skip(ctx)


class TestReviewSummary:
    async def _addressed(self, repo: Path, statuses: list[str], **kwargs: object) -> ExecutionContext:
        ctx = _ctx(repo)
        findings = [_finding(description=f"Defect {n}") for n in range(len(statuses))]
        await _review(ctx, _model(*findings))
        await _address(ctx, _agent(lambda: _edit(repo, "a.py", 5, "fixed"), statuses, **kwargs))
        ctx.pr_number = 99
        return ctx

    async def test_one_summary_states_what_became_of_each_finding(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed", "already_fixed", "declined", "needs_input"])
        short = _head(repo)[:7]

        assert (await PostReviewSummaryStep().execute(ctx)).success

        (body,) = [c.kwargs["body"] for c in ctx.adapter.post_pr_review.await_args_list]
        assert [action for _, action in parse_summary_rows(body)] == [
            f"Fixed in {short}.",
            f"Already fixed at {short}.",
            "Declined: Not a defect",
            "Open: needs operator input: Not a defect",
        ]
        # A blocking finding is still open, so no later round may compare against the reviewed commit.
        assert parse_pre_push_sha(body) is None
        history = parse_review_history([{"body": body, "author": _LOGIN, "submitted_at": "1"}], trusted_login=_LOGIN)
        assert (history["address_cycles"], history["last_review_sha"]) == (1, None)
        assert (history["has_sova_review"], history["pre_push_cycles"]) == (False, 1)

    async def test_a_summary_with_nothing_blocking_left_open_names_the_reviewed_commit(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed", "declined"])
        await PostReviewSummaryStep().execute(ctx)
        body = ctx.adapter.post_pr_review.await_args.kwargs["body"]
        assert parse_pre_push_sha(body) == ctx.pre_push_review.reviewed_sha

    @pytest.mark.parametrize(
        ("head_branch", "pushed"),
        [("feat/other", True), ("", True), ("feat/issue-42", False)],
    )
    async def test_the_summary_goes_only_to_the_pr_holding_the_fixes(
        self, repo: Path, pr_ref: AsyncMock, head_branch: str, pushed: bool
    ) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        pr_ref.side_effect = None
        pr_ref.return_value = (head_branch, _head(repo) if pushed else "0" * 40)

        await PostReviewSummaryStep().execute(ctx)

        ctx.adapter.post_pr_review.assert_not_awaited()
        assert not ctx.pre_push_review.summary_posted

    async def test_a_resumed_run_does_not_post_twice(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        await PostReviewSummaryStep().execute(ctx)
        assert await PostReviewSummaryStep().can_skip(ctx)

        # A run killed after GitHub took the post and before the flag was stored.
        addressed = ctx.pre_push_review.addressed_refs
        ctx.pre_push_review.summary_posted = False
        ctx.pre_push_review.addressed_refs = []
        ctx.task_run_id = 8
        # The worktree moved since: the posted rows still say what the reviewer is handed.
        _edit(repo, "a.py", 5, "rewritten")
        _commit(repo, "chore(core): move on")
        await PostReviewSummaryStep().execute(ctx)

        assert ctx.adapter.post_pr_review.await_count == 1
        assert ctx.pre_push_review.summary_posted
        assert ctx.pre_push_review.addressed_refs == addressed != []

    @pytest.mark.parametrize("failure", ["lookup", "post", "refused", "login"])
    async def test_a_summary_that_cannot_be_posted_safely_only_warns(
        self, repo: Path, pr_reviews: AsyncMock, failure: str
    ) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        login = AsyncMock(return_value="" if failure == "login" else _LOGIN)
        if failure == "lookup":
            pr_reviews.side_effect = None
            pr_reviews.return_value = None
        elif failure == "post":
            ctx.adapter.post_pr_review.side_effect = RuntimeError("GitHub is down")
        elif failure == "refused":
            ctx.adapter.post_pr_review.side_effect = None
            ctx.adapter.post_pr_review.return_value = False

        with patch("sova.core.steps.post_review_summary.resolve_sova_login", login):
            result = await PostReviewSummaryStep().execute(ctx)

        assert result.success
        assert not ctx.pre_push_review.summary_posted
        assert ctx.pre_push_review.addressed == []
        assert ctx.adapter.post_pr_review.await_count == (1 if failure in ("post", "refused") else 0)

    async def test_a_claimed_fix_that_changed_another_file_stays_open(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"], evidence="b.py:5")
        await PostReviewSummaryStep().execute(ctx)
        body = ctx.adapter.post_pr_review.await_args.kwargs["body"]
        assert parse_summary_rows(body)[0][1].startswith("Open: the cited file did not change")

    async def test_a_decline_the_code_moved_past_stays_open(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["declined"])
        _edit(repo, "a.py", 5, "changed after the decision")
        git(repo, "commit", "-q", "--amend", "--no-edit", "-a")

        await PostReviewSummaryStep().execute(ctx)

        body = ctx.adapter.post_pr_review.await_args.kwargs["body"]
        assert parse_summary_rows(body)[0][1].startswith("Open: the code changed after")

    async def test_an_undecided_finding_stays_open(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        ctx.pre_push_review.decisions = []
        await PostReviewSummaryStep().execute(ctx)
        body = ctx.adapter.post_pr_review.await_args.kwargs["body"]
        assert parse_summary_rows(body)[0][1] == "Open: the fix agent gave no valid decision on it."

    async def test_a_partial_review_names_no_commit_to_compare_against(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        ctx.pre_push_review.partial = True
        await PostReviewSummaryStep().execute(ctx)
        body = ctx.adapter.post_pr_review.await_args.kwargs["body"]
        assert is_pre_push_summary(body)
        assert parse_pre_push_sha(body) is None

    async def test_only_fixed_findings_reach_the_reviewer_as_addressed(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed", "declined"])
        await PostReviewSummaryStep().execute(ctx)
        spec = HandoffSpec(
            role="developer",
            phase="done",
            summary="s",
            next_action="review",
            actions=(),
            notification_message="m",
            notification_subtitle="t",
            result_summary="r",
        )
        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", AsyncMock()) as write,
            patch("sova.core.steps._handoff_helpers.write_handoff_file"),
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            await write_step_handoff(ctx, spec)
        assert [f["description"] for f in write.await_args.args[1].addressed_findings] == ["Defect 0"]

    async def test_a_developer_run_resumed_on_its_pr_posts_the_pending_summary_first(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        ctx.completed_steps = frozenset({"develop", "review", "address_review", "push", "create_pr"})
        role = DeveloperRole()
        engine = AsyncMock()

        async def run_after_the_summary() -> SimpleNamespace:
            assert ctx.adapter.post_pr_review.await_count == 1
            return SimpleNamespace(success=True)

        engine.run.side_effect = run_after_the_summary
        with (
            patch.object(role, "_discover_address_review_context", AsyncMock()),
            patch("sova.roles.developer.WorkflowEngine", return_value=engine),
        ):
            await role._execute_address_review(ctx)

        engine.run.assert_awaited_once()
        assert "address_review" not in ctx.completed_steps

    @pytest.mark.parametrize("fixed_on_the_pr", [False, True])
    async def test_a_resume_keeps_only_the_address_cycles_own_finished_fix(
        self, repo: Path, fixed_on_the_pr: bool
    ) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        ctx.completed_steps = frozenset({"develop", "address_review", "ensure_worktree"})
        ctx.address_cycle_recorded = True
        ctx.address_fix_done = fixed_on_the_pr
        resumed = _ctx(repo)
        resumed.restore_address_cycle(json.loads(json.dumps(ctx.address_cycle_state())))
        assert resumed.address_fix_done is fixed_on_the_pr

        role = DeveloperRole()
        with (
            patch.object(role, "_discover_address_review_context", AsyncMock()),
            patch("sova.roles.developer.WorkflowEngine", return_value=AsyncMock()),
        ):
            await role._execute_address_review(ctx)

        assert ("address_review" in ctx.completed_steps) is fixed_on_the_pr

    async def test_a_posted_summary_reads_as_posted(self, repo: Path) -> None:
        ctx = await self._addressed(repo, ["fixed"])
        assert await post_pre_push_summary(ctx)
        assert await post_pre_push_summary(ctx)
        assert ctx.adapter.post_pr_review.await_count == 1

    def test_the_record_survives_a_resume(self, repo: Path) -> None:
        ctx = _ctx(repo)
        ctx.validated_head = "a" * 40
        ctx.pre_push_review = PrePushReview(
            ReviewOutcome.FINDINGS, run_id=7, reviewed_sha="b" * 40, findings=[_finding()], decisions=[{"ref": "x"}]
        )
        resumed = _ctx(repo)
        resumed.restore_pre_push(json.loads(json.dumps(ctx.pre_push_state())))
        assert (resumed.pre_push_review, resumed.validated_head) == (ctx.pre_push_review, ctx.validated_head)

    @pytest.mark.parametrize(
        "state",
        [
            None,
            "x",
            {"review": {"outcome": "great"}},
            {"review": []},
            {"review": {"outcome": "findings"}},
            {"review": {"outcome": "findings", "findings": []}},
            {"review": {"outcome": "findings", "findings": [_finding(), "x"]}},
        ],
    )
    def test_a_malformed_record_counts_as_no_review(self, repo: Path, state: object) -> None:
        ctx = _ctx(repo)
        ctx.restore_pre_push(state)
        assert ctx.pre_push_review is None

    @pytest.mark.parametrize("partial", [None, "no", 0])
    def test_an_unreadable_partial_flag_reads_as_partial(self, partial: object) -> None:
        assert PrePushReview.from_dict({"outcome": "clean", "partial": partial}).partial


class TestReviewAfterTheSummary:
    """What the reviewer after CI and the resolver make of the summary."""

    SHA = "c" * 40
    SUMMARY = f"<!-- sova-addressed: sha={'d' * 40} -->\n<!-- sova-pre-push-review: run=7 sha={SHA} -->\n"

    def _history(self, *bodies: str) -> dict:
        reviews = [{"body": b, "author": _LOGIN, "submitted_at": str(i)} for i, b in enumerate(bodies)]
        return parse_review_history(reviews, trusted_login=_LOGIN)

    def _facts(self, history: dict, **pr: object) -> PRFacts:
        data = {"state": "OPEN", "mergeable": "MERGEABLE", "merge_state": "CLEAN", "ci_status": "passed", **pr}
        return build_pr_facts(data, history, external_reviews_enabled=False, max_address_cycles=1)

    def test_the_first_review_on_the_pr_compares_against_the_reviewed_commit(self) -> None:
        assert self._history(self.SUMMARY)["last_review_sha"] == self.SHA

    def test_an_unaddressed_verdict_does_not_replace_that_commit(self) -> None:
        revise = f"<!-- sova-review: revise sha={'d' * 40} -->"
        history = self._history(self.SUMMARY, revise)
        assert (history["last_review_sha"], history["verdict"], history["pre_push_cycles"]) == (self.SHA, "revise", 0)

    def test_a_summary_posted_late_addresses_no_verdict(self) -> None:
        revise = f"<!-- sova-review: revise sha={'d' * 40} -->"
        history = self._history(revise, self.SUMMARY)
        assert (history["verdict"], history["address_cycles"], history["last_review_sha"]) == ("revise", 1, None)

    def test_a_late_summary_does_not_spend_the_final_fix_pass(self) -> None:
        approve = f"<!-- sova-review: approve sha={'d' * 40} -->\n<!-- sova-review-advisory: 2 -->"
        history = self._history(approve, self.SUMMARY)
        assert (history["verdict"], history["final_pass_used"]) == ("approve", False)

    def test_a_cycle_on_outside_comments_leaves_the_budget_for_the_first_review(self) -> None:
        history = self._history(self.SUMMARY, f"<!-- sova-addressed: sha={'e' * 40} -->")
        assert (history["address_cycles"], history["pre_push_cycles"]) == (2, 1)
        facts = build_pr_facts(
            {"state": "OPEN", "mergeable": "MERGEABLE", "merge_state": "CLEAN", "ci_status": "passed"},
            history,
            external_reviews_enabled=False,
            max_address_cycles=2,
        )
        assert resolve_next_action(facts).state is not WorkItemState.PR_REVIEW_EXHAUSTED

    def test_the_budget_reason_names_the_pre_push_exemption(self) -> None:
        facts = self._facts(self._history(self.SUMMARY))
        reasons = describe_reason_chain(resolve_next_action(facts).reason_chain, facts)
        assert any("does not count before the first PR review" in reason for reason in reasons)

    def test_a_marker_quoted_in_a_row_names_no_commit(self) -> None:
        quoted = f"<!-- sova-addressed -->\n\n| 1 | <!-- sova-pre-push-review: run=1 sha={self.SHA} --> | x |"
        assert not is_pre_push_summary(quoted)

    def test_the_summary_alone_never_makes_the_pr_look_reviewed(self) -> None:
        """Even at a budget of one cycle, which the pre-push review's own cycle uses up."""
        resolution = resolve_next_action(self._facts(self._history(self.SUMMARY)))
        assert (resolution.state, resolution.action_id) == (WorkItemState.PR_AWAITING_REVIEW, "review_pr")

    def test_the_cycle_counts_once_a_review_is_on_the_pr(self) -> None:
        history = self._history(self.SUMMARY, f"<!-- sova-review: revise sha={'d' * 40} -->")
        resolution = resolve_next_action(self._facts(history))
        assert resolution.state is WorkItemState.PR_REVIEW_EXHAUSTED


class TestPanelReviewStep:
    """The panel is the shared review's other branch: several calls, one record, never clean when one fails."""

    @staticmethod
    def _config() -> ProjectConfig:
        panel = ReviewPanelConfig(enabled=True, combined=False, dimensions=["correctness", "security"])
        return ProjectConfig(github_user=_LOGIN, review=ReviewConfig(panel=panel))

    async def test_the_step_finds_what_the_role_finds_and_writes_one_record(self, repo: Path) -> None:
        step_model, role_model = _model(_finding()), _model(_finding())
        ctx = _ctx(repo, config=self._config(), task_run_id=None)
        with patch("sova.core.review.panel.invoke", step_model):
            await WorkflowEngine(steps=[ReviewStep()], ctx=ctx).run()
        with patch("sova.core.review.panel.invoke", role_model):
            result = await ReviewerRole()._run_review(
                _ctx(repo, config=self._config()), ctx.task, git(repo, "diff", "main...HEAD"), ["a.py", "b.py"]
            )

        kept = ("file", "line", "severity", "category", "description", "suggestion")
        assert [{k: f[k] for k in kept} for f in ctx.pre_push_review.findings] == result.actionable_dicts()
        async with await get_session(repo) as session:
            records = (await session.scalars(select(CostRecord))).all()
        assert step_model.await_count == 2
        assert [(r.phase, r.cost_usd) for r in records] == [("review", Decimal("0.20"))]

    async def test_one_failed_dimension_with_nothing_found_is_unavailable(self, repo: Path) -> None:
        clean = LLMResult(text='{"findings": [], "summary": "ok"}', model="m", cost_usd=Decimal("0.01"))

        async def one_dimension_fails(prompt: str, **_kwargs: object) -> LLMResult:
            if model.await_count == 1:
                return clean
            raise RuntimeError("provider down")

        model = AsyncMock(side_effect=one_dimension_fails)
        with patch("sova.core.review.panel.invoke", model):
            review = await _review(_ctx(repo, config=self._config()), AsyncMock())

        assert review.outcome is ReviewOutcome.UNAVAILABLE


class TestBranchThatCannotBeRestored:
    """A branch left in an unknown git state must stop the run before the push."""

    @pytest.mark.parametrize("stuck_at", ["abort", "unwind"])
    async def test_the_step_fails(self, repo: Path, stuck_at: str) -> None:
        reason = "the branch is stuck"
        abort = AsyncMock(return_value=reason if stuck_at == "abort" else "")
        with (
            patch("sova.core.steps.review.abort_interrupted_operation", abort),
            patch("sova.core.steps.review.settle_branch", AsyncMock(side_effect=OSError("disk full"))),
            patch("sova.core.steps.review.has_tracked_changes", AsyncMock(return_value=True)),
            patch("sova.core.steps.review.unwind_to", AsyncMock(return_value=reason)),
        ):
            result = await ReviewStep().execute(_ctx(repo))

        assert not result.success
        assert reason in (result.error or "")

    async def test_what_was_found_before_an_error_is_kept(self, repo: Path) -> None:
        async def fails_after_a_finding(*_args: object, result: ReviewResult, **_kwargs: object) -> None:
            result.findings.append(ReviewFinding(file="a.py", severity=7, category="bug", description="Off by one"))
            raise RuntimeError("provider down")

        with patch("sova.core.steps.review.run_review", fails_after_a_finding):
            review = await _review(_ctx(repo), AsyncMock())

        assert (review.outcome, review.partial) == (ReviewOutcome.FINDINGS, True)
        assert [f["description"] for f in review.findings] == ["Off by one"]
