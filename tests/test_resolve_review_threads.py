"""ResolveReviewThreadsStep applies the cycle's per-finding decisions and posts the address summary.

The step runs straight after ``push``, before CI. It re-reads the PR's findings and head, keeps each decision the
agent recorded only while the head it was made for is still the PR's head and its claim is unchanged, and hands
the rest to the shared ``apply_dispositions()`` writer ``sova finish-address`` uses: a verified thread gets one
reply and its resolution (pushed or not), every other finding stays open with its reason in the summary. The
``sova-addressed`` marker is posted for every cycle because it is what the address-review budget counts (#1265).
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.review_threads import (
    NEEDS_INPUT_MARKER,
    REPLY_MARKER,
    DismissOutcome,
    build_findings,
    claim_fingerprint,
    followup_fingerprint,
    format_thread_reply,
    thread_already_replied,
)
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.steps.resolve_review_threads import (
    ResolveReviewThreadsStep,
    _head_moved,
    _local_head,
    _remote_tip,
)
from sova.core.workflow import WorkflowEngine
from sova.git.head_ci import PENDING, HeadCiState

_BASE = "1111111111111111111111111111111111111111"
_HEAD = "892372e3512475e42638ffe7cab9a14d0734a2b5"
_OTHER = "2222222222222222222222222222222222222222"
_TREE = "3333333333333333333333333333333333333333"
_MOD = "sova.core.steps.resolve_review_threads"
_EXT = "sova.adapters.external_reviews"
_RT = "sova.adapters.review_threads"
_ME = "xsovad06"  # the configured github_user every reply in these tests is posted as


@pytest.fixture(autouse=True)
def _no_gh_env_lookup():
    """``_remote_tip`` resolves the gh identity (``gh auth token --user X``); answer None instead of spawning gh.

    The summary's CI line reads the head's checks through gh too; it answers "pending" here. The PR's reviewer
    handoff is read from the database, which these tests do not have: it holds no entries.
    """
    with (
        patch(f"{_MOD}._HEAD_POLL_DELAYS", new=(0, 0)),
        patch(f"{_MOD}.resolve_gh_env", new=AsyncMock(return_value=None)),
        patch(f"{_MOD}.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PENDING))),
        patch("sova.core.review_findings.read_pr_handoff_entries", new=AsyncMock(return_value=[])),
        patch(f"{_MOD}.notify"),
    ):
        yield


def _thread(
    thread_id: str,
    *,
    resolved: bool = False,
    outdated: bool = False,
    last_body: str | None = None,
    last_author: str = _ME,
    body: str = "bug here",
    path: str = "a.py",
) -> dict:
    last = [{"body": last_body, "author": {"login": last_author}}] if last_body is not None else []
    return {
        "id": thread_id,
        "isResolved": resolved,
        "isOutdated": outdated,
        "path": path,
        "line": 1,
        "comments": {"nodes": [{"body": body, "author": {"login": "reviewer"}, "authorAssociation": "OWNER"}]},
        "lastComment": {"nodes": last},
    }


def _decision(thread: dict, status: str = "fixed", **overrides: object) -> dict:
    finding = build_findings([{**thread, "isResolved": False}], [], sova_login=_ME)[0]
    return {
        "ref": finding.ref,
        "status": status,
        "evidence": "a.py:1 checks it; tests/test_a.py::test_bug",
        "reply": "",
        "fingerprint": claim_fingerprint(finding),
        "followup": followup_fingerprint(finding),
        # AddressReviewStep stamps the pre-fold HEAD (the cycle base: the agent leaves its fixes unstaged) and the
        # tree the fold then commits; the pushed head is a new commit over that same tree.
        "checked_head": _BASE,
        "checked_tree": _TREE,
        **overrides,
    }


def _summary_review(head: str, login: str = _ME, review_id: int = 9, cycle: str = "") -> dict:
    marker = f"\n<!-- sova-cycle: {cycle} -->" if cycle else ""
    return {
        "id": review_id,
        "state": "COMMENTED",
        "user": {"login": login},
        "body": f"<!-- sova-addressed: sha={head} -->{marker}",
    }


def _ctx(
    tmp_path: Path, decisions: list[dict] | None = None, *, findings: list[dict] | None = None
) -> ExecutionContext:
    adapter = AsyncMock()
    adapter.get_pr_reviews = AsyncMock(return_value=[])
    adapter.post_pr_review = AsyncMock()
    ctx = ExecutionContext(
        project_dir=tmp_path,
        config=ProjectConfig(github_user=_ME, github_repo="user/repo"),
        adapter=adapter,
        issue_number="",
        role="developer",
        pr_number=1063,
        branch_name="fix/x",
    )
    ctx.address_decisions = decisions or []
    ctx.addressed_review_findings = (
        findings if findings is not None else [{"ref": d["ref"]} for d in ctx.address_decisions]
    )
    ctx.address_cycle_base_head = _BASE
    ctx.address_cycle_recorded = True
    ctx.address_cycle_id = "c1"
    ctx.pipeline_variant = "address_review"
    return ctx


def _git(head: str | None = _HEAD, remote: str | None = _HEAD, diff_rc: int = 1) -> AsyncMock:
    """A ``run`` stub answering ``git rev-parse HEAD``, ``git diff --quiet`` and ``git ls-remote``.

    ``diff_rc`` is the ``git diff --quiet`` exit code: 1 = the tree differs from the base, 0 = identical.
    """

    async def fake(*args: str, **kwargs: object) -> MagicMock:
        if "diff" in args:
            return MagicMock(success=diff_rc == 0, returncode=diff_rc, stdout="", stderr="")
        if "rev-parse" in args:
            value = _TREE if "HEAD^{tree}" in args else head
            return MagicMock(success=head is not None, stdout=f"{value}\n" if head else "", stderr="")
        if "ls-remote" in args:
            ok = remote is not None
            return MagicMock(success=ok, stdout=f"{remote}\trefs/heads/fix/x\n" if remote else "", stderr="")
        raise AssertionError(f"unexpected command {args}")

    return AsyncMock(side_effect=fake)


class _GitHub:
    """GitHub stubbed at the review reads and thread writes the step makes; records what was written."""

    def __init__(
        self,
        threads: list[dict] | None,
        *,
        reviews: list[dict] | None = None,
        reviews_unreadable: bool = False,
        pr_head: str | list[str | None] | None = _HEAD,
        local: str | None = _HEAD,
        diff_rc: int = 1,
        resolve_ok: bool = True,
        real_git: bool = False,
    ) -> None:
        self.threads = threads
        self.reviews = None if reviews_unreadable else (reviews if reviews is not None else [])
        self.pr_head = pr_head
        self.git = None if real_git else _git(local, local, diff_rc)
        self.fetch_threads = AsyncMock(return_value=self.threads)
        self.reply = AsyncMock(return_value=True)
        self.resolve = AsyncMock(return_value=resolve_ok)
        self.update = AsyncMock(return_value=MagicMock(success=True, stdout="", stderr=""))
        self._stack = ExitStack()

    def __enter__(self) -> _GitHub:
        if self.git is not None:
            self._stack.enter_context(patch(f"{_MOD}.run", new=self.git))
        for target, mock in (
            (f"{_MOD}.get_pr_head_sha", self._pr_head_mock()),
            (f"{_RT}.fetch_pr_reviews", AsyncMock(return_value=self.reviews)),
            (f"{_RT}.fetch_pr_comments", AsyncMock(return_value=[])),
            (f"{_RT}.run", self.update),
            ("sova.utils.gh.resolve_gh_env", AsyncMock(return_value=None)),
            (f"{_EXT}.fetch_review_threads", self.fetch_threads),
            (f"{_EXT}.reply_to_review_thread", self.reply),
            (f"{_EXT}.resolve_review_thread", self.resolve),
        ):
            self._stack.enter_context(patch(target, new=mock))
        return self

    def _pr_head_mock(self) -> AsyncMock:
        """The API's PR head: one answer, or a list of answers in turn (the last repeating), as a lagging API."""
        if not isinstance(self.pr_head, list):
            return AsyncMock(return_value=self.pr_head)
        answers = list(self.pr_head)
        return AsyncMock(side_effect=lambda *_a, **_k: answers.pop(0) if len(answers) > 1 else answers[0])

    def __exit__(self, *exc: object) -> None:
        self._stack.close()


def _body(ctx: ExecutionContext) -> str:
    return ctx.adapter.post_pr_review.call_args.kwargs["body"]


class TestHeadMoved:
    @pytest.mark.asyncio
    async def test_moved_and_on_remote(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=_git()):
            assert await _head_moved(ctx, _HEAD) is True

    @pytest.mark.asyncio
    async def test_head_equal_to_base_is_not_a_move(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        ctx.address_cycle_base_head = _HEAD
        with patch(f"{_MOD}.run", new=_git()):
            assert await _head_moved(ctx, _HEAD) is False

    @pytest.mark.asyncio
    async def test_rewritten_history_with_identical_tree_is_not_a_move(self, tmp_path: Path) -> None:
        """rearrange_commits can change HEAD's SHA with no code change; that must not resolve any thread."""
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=_git(diff_rc=0)):
            assert await _head_moved(ctx, _HEAD) is False

    @pytest.mark.asyncio
    async def test_failed_tree_comparison_is_not_a_move(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=_git(diff_rc=128)):
            assert await _head_moved(ctx, _HEAD) is False

    @pytest.mark.asyncio
    async def test_head_not_on_remote_is_not_a_move(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=_git(remote=_BASE)):
            assert await _head_moved(ctx, _HEAD) is False

    @pytest.mark.asyncio
    async def test_remote_lookup_failure_is_not_a_move(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=_git(remote=None)):
            assert await _head_moved(ctx, _HEAD) is False

    @pytest.mark.asyncio
    async def test_unknown_base_is_not_a_move(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        ctx.address_cycle_base_head = ""
        with patch(f"{_MOD}.run", new=_git()):
            assert await _head_moved(ctx, _HEAD) is False


class TestLocalHeadAndRemoteTip:
    @pytest.mark.asyncio
    async def test_remote_tip_without_branch_name_is_unknown(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        ctx.branch_name = ""
        run_mock = _git()
        with patch(f"{_MOD}.run", new=run_mock):
            assert await _remote_tip(ctx) is None
        run_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_remote_tip_authenticates_as_the_configured_user(self, tmp_path: Path) -> None:
        """ls-remote must use the same gh identity as push(), or a private HTTPS remote reads as unmoved."""
        ctx = _ctx(tmp_path)
        env = {"GH_TOKEN": "tok"}
        run_mock = _git()
        with (
            patch(f"{_MOD}.run", new=run_mock),
            patch(f"{_MOD}.resolve_gh_env", new=AsyncMock(return_value=env)) as resolve_env,
        ):
            assert await _remote_tip(ctx) == _HEAD
        resolve_env.assert_awaited_once_with("xsovad06")
        assert run_mock.call_args.kwargs["env"] == env

    @pytest.mark.asyncio
    async def test_remote_tip_falls_back_to_ambient_env_when_gh_is_missing(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with (
            patch(f"{_MOD}.run", new=_git()),
            patch(f"{_MOD}.resolve_gh_env", new=AsyncMock(side_effect=FileNotFoundError("gh"))),
        ):
            assert await _remote_tip(ctx) is None

    @pytest.mark.asyncio
    async def test_remote_tip_spawn_error_is_unknown(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=AsyncMock(side_effect=FileNotFoundError("cwd gone"))):
            assert await _remote_tip(ctx) is None

    @pytest.mark.asyncio
    async def test_remote_tip_with_empty_output_is_unknown(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=AsyncMock(return_value=MagicMock(success=True, stdout="", stderr=""))):
            assert await _remote_tip(ctx) is None

    @pytest.mark.asyncio
    async def test_local_head_spawn_error_is_unknown(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        with patch(f"{_MOD}.run", new=AsyncMock(side_effect=FileNotFoundError("cwd gone"))):
            assert await _local_head(ctx) is None


class TestAlreadyReplied:
    def test_matches_a_last_comment_carrying_the_reply_marker(self) -> None:
        assert thread_already_replied(_thread("t1", last_body=format_thread_reply(_HEAD)), sova_login=_ME)

    def test_other_last_comment_does_not_match(self) -> None:
        assert not thread_already_replied(_thread("t1", last_body="Addressed in `abc1234`. please fix"), sova_login=_ME)

    def test_a_marker_another_login_pasted_does_not_match(self) -> None:
        pasted = _thread("t1", last_body=format_thread_reply(_HEAD), last_author="someone-else")
        assert not thread_already_replied(pasted, sova_login=_ME)

    def test_thread_without_comments_does_not_match(self) -> None:
        assert not thread_already_replied(_thread("t1"), sova_login=_ME)
        assert not thread_already_replied({"id": "t1", "lastComment": None}, sova_login=_ME)
        assert not thread_already_replied({"id": "t1", "lastComment": {"nodes": [{"body": None}]}}, sova_login=_ME)


class TestStepAppliesDecisions:
    @pytest.mark.asyncio
    async def test_a_pushed_fix_closes_only_the_thread_its_decision_names(self, tmp_path: Path) -> None:
        """A and B touch the same file; only A has a verified decision, so B stays open."""
        t1, t2 = _thread("T1"), _thread("T2", body="another bug")
        ctx = _ctx(tmp_path, [_decision(t1, reply="Guarded the None case.")])
        with _GitHub([t1, t2]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        assert result.summary == (
            "Code: fixes pushed. GitHub: 1 thread resolved, 1 finding left open (1 unprocessed), address summary posted"
        )
        assert [c.args[0] for c in gh.resolve.await_args_list] == ["T1"]
        assert gh.reply.await_args.args[1] == f"Addressed in `{_HEAD[:7]}`. Guarded the None case.\n\n{REPLY_MARKER}"
        body = _body(ctx)
        assert body.startswith(f"<!-- sova-addressed: sha={_HEAD} -->")
        assert f"Fixed in {_HEAD[:7]}." in body
        assert "Open: not processed yet." in body
        assert ctx.address_summary_posted is True
        assert ctx.address_outcome["code"] == "pushed"
        assert ctx.address_outcome["github"] == "ok"
        assert ctx.address_outcome["unprocessed"] == [{"ref": "thread:T2", "reason": "unprocessed"}]
        assert ctx.address_outcome["declined"] == ctx.address_outcome["pending"] == []

    @pytest.mark.asyncio
    async def test_an_already_fixed_thread_closes_with_no_push(self, tmp_path: Path) -> None:
        """Nothing was pushed: the already-fixed thread is still answered; a claimed fix with no change is not."""
        t1, t2 = _thread("T1"), _thread("T2", body="another bug")
        ctx = _ctx(tmp_path, [_decision(t1, "already_fixed"), _decision(t2, "fixed")])
        ctx.address_cycle_base_head = _HEAD
        # An earlier round's summary already names this head: this cycle is still a round of its own.
        with _GitHub([t1, t2], reviews=[_summary_review(_HEAD)]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        assert result.summary.startswith("Code: no change pushed. GitHub: 1 thread resolved, 1 finding left open")
        assert [c.args[0] for c in gh.resolve.await_args_list] == ["T1"]
        assert gh.reply.await_args.args[1].startswith(f"Already fixed at `{_HEAD[:7]}`.")
        gh.update.assert_not_awaited()
        body = _body(ctx)
        assert "## Address Review: Round 2" in body
        assert "No changes were pushed in this cycle." in body
        assert "Open: reported fixed, but no change was pushed." in body
        assert "CI on" not in body

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "reply_ok", "sent"),
        [("needs_input", True, True), ("declined", True, False), ("needs_input", False, False)],
        ids=["left-for-the-operator", "settled", "a-failed-write-is-retried-first"],
    )
    async def test_a_cycle_that_leaves_a_finding_asks_for_a_person(
        self, tmp_path: Path, status: str, reply_ok: bool, sent: bool
    ) -> None:
        thread = _thread("T1", body="The exporter drops rows.", path="exporter.py")
        ctx = _ctx(tmp_path, [_decision(thread, status, evidence="staging data", reply="Which port is right?")])
        with _GitHub([thread]) as gh, patch(f"{_MOD}.notify") as notify:
            gh.reply.return_value = reply_ok
            await ResolveReviewThreadsStep().execute(ctx)

        assert notify.called is sent
        if sent:
            assert notify.call_args.kwargs["kind"] == "needs_human"
            assert "PR #1063: 1 finding waits for your decision" in notify.call_args.args[2]

    @pytest.mark.asyncio
    async def test_a_declined_thread_is_answered_and_resolved_and_needs_input_stays_open(self, tmp_path: Path) -> None:
        """The false-positive date finding is declined with its reason; the exporter finding awaits staging evidence.

        Nothing was pushed: a declined thread needs no commit to be answered and resolved.
        """
        date = _thread("T1", body="This date is parsed in the wrong timezone.")
        exporter = _thread("T2", body="The exporter drops rows.", path="exporter.py")
        ctx = _ctx(
            tmp_path,
            [
                _decision(date, "declined", evidence="UTC by contract (a.py:1)", reply="The date is UTC by contract."),
                _decision(exporter, "needs_input", evidence="needs staging data", reply="Awaiting staging evidence."),
            ],
        )
        with _GitHub([date, exporter]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        bodies = {c.args[0]: c.args[1] for c in gh.reply.await_args_list}
        assert set(bodies) == {"T1", "T2"}
        assert bodies["T1"].startswith("Declined at `")
        assert "The date is UTC by contract." in bodies["T1"]
        # The question is asked on its thread, which stays open for the person who answers it.
        assert "Awaiting staging evidence." in bodies["T2"]
        assert bodies["T2"].endswith(NEEDS_INPUT_MARKER)
        assert [c.args[0] for c in gh.resolve.await_args_list] == ["T1"]
        body = _body(ctx)
        assert "| Declined: The date is UTC by contract. |" in body
        assert "Needs input (open): Awaiting staging evidence." in body
        assert ctx.address_outcome["declined"] == []
        assert ctx.address_outcome["needs_input"] == [{"ref": "thread:T2", "reason": "needs_input"}]
        assert ctx.address_outcome["unprocessed"] == []
        # A declined thread is never counted with the resolved (fixed) ones.
        assert (
            "GitHub: 1 declined thread answered and resolved, 1 finding left open (1 needing input)" in result.summary
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("github", "reason"),
        [
            ({"pr_head": _OTHER, "diff_rc": 0}, f"the PR head moved to {_OTHER[:7]} after the decision: re-assess"),
            ({"edited": True}, "the claim changed after the decision: re-assess"),
            ({"pushback": True}, "the reviewer replied after the decision: re-assess"),
        ],
    )
    async def test_a_stale_decision_writes_nothing_to_its_thread(
        self, tmp_path: Path, github: dict, reason: str
    ) -> None:
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        if github.pop("edited", False):
            thread = _thread("T1", body="bug here, and also the retry leaks")
        if github.pop("pushback", False):
            # The reviewer pushed back after the agent decided, before this step wrote anything.
            thread = _thread("T1", last_body="Still broken, see a.py:9.", last_author="reviewer")
        with _GitHub([thread], **github) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        assert f"Open: {reason}." in _body(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("github", "anchor"),
        [
            ({"threads": None}, f"sova-addressed: sha={_HEAD}"),
            ({"threads": [], "reviews_unreadable": True}, f"sova-addressed: sha={_HEAD}"),
            ({"threads": [], "pr_head": None}, f"sova-addressed: sha={_HEAD}"),
            ({"threads": FileNotFoundError(2, "gh")}, f"sova-addressed: sha={_HEAD}"),
        ],
    )
    async def test_an_incomplete_read_writes_nothing_but_still_counts_the_cycle(
        self, tmp_path: Path, github: dict, anchor: str
    ) -> None:
        """No reply, resolution or dismissal rests on a partial read, yet the cycle's marker still counts (#1265)."""
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        threads = github.pop("threads")
        with _GitHub(None if isinstance(threads, Exception) else threads, **github) as gh:
            if isinstance(threads, Exception):
                gh.fetch_threads.side_effect = threads
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert "the cycle was counted" in result.summary
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        body = _body(ctx)
        assert anchor in body
        assert "could not be applied yet" in body
        assert "<!-- sova-cycle: c1 -->" in body
        assert "|" not in body
        assert "sova-handled" not in body
        # The summary with the cycle's rows is still to come: a rerun applies the decisions.
        assert ctx.address_summary_posted is False
        assert ctx.address_outcome["github"] == "failed"
        assert ctx.address_outcome["counted"] is True

    @pytest.mark.asyncio
    async def test_a_retried_failed_read_posts_its_marker_once(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.adapter.get_pr_reviews = AsyncMock(
            return_value=[
                MagicMock(reviewer=_ME, body=f"<!-- sova-addressed: sha={_HEAD} -->\n<!-- sova-cycle: c1 -->")
            ]
        )
        with _GitHub(None):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        ctx.adapter.post_pr_review.assert_not_awaited()
        assert ctx.address_outcome["counted"] is True

    @pytest.mark.asyncio
    async def test_an_unreadable_review_list_posts_no_blind_marker(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.adapter.get_pr_reviews = AsyncMock(side_effect=RuntimeError("GitHub unavailable"))
        with _GitHub([], reviews_unreadable=True):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert "the cycle was not counted" in result.summary
        ctx.adapter.post_pr_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_lagging_api_head_is_read_again_until_it_shows_the_push(self, tmp_path: Path) -> None:
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        with _GitHub([thread], pr_head=[_BASE, _BASE, _HEAD]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        gh.resolve.assert_awaited_once()
        assert "Open:" not in _body(ctx)

    @pytest.mark.asyncio
    async def test_an_api_head_that_never_shows_the_push_is_a_retryable_failure(self, tmp_path: Path) -> None:
        """Never a successful run that records every verified decision as stale."""
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        with _GitHub([thread], pr_head=_BASE) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert f"GitHub still reports the PR head at {_BASE[:7]}, not the pushed {_HEAD[:7]}" in result.summary
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        assert f"sova-addressed: sha={_HEAD}" in _body(ctx)

    @pytest.mark.asyncio
    async def test_a_failed_resolve_fails_the_write_and_a_rerun_retries_only_it(self, tmp_path: Path) -> None:
        """The code fix landed; the GitHub write did not. A rerun resolves without a second reply or summary."""
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        with _GitHub([thread], resolve_ok=False) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert result.summary == (
            "Code: fixes pushed. GitHub: 1 finding left open (1 open after a failed write), failed: resolve of "
            "thread:T1 (a rerun retries only these), address summary posted"
        )
        assert ctx.address_outcome["code"] == "pushed"
        assert ctx.address_outcome["github"] == "failed"
        gh.reply.assert_awaited_once()

        resumed = _ctx(tmp_path)
        resumed.restore_address_cycle(ctx.address_cycle_state())
        replied = _thread("T1", last_body=gh.reply.await_args.args[1])
        with _GitHub([replied], reviews=[_summary_review(_HEAD)]) as rerun:
            result = await ResolveReviewThreadsStep().execute(resumed)

        assert result.success is True
        rerun.reply.assert_not_awaited()
        rerun.resolve.assert_awaited_once()
        resumed.adapter.post_pr_review.assert_not_awaited()
        assert "reviews/9" in " ".join(rerun.update.await_args.args)

    @pytest.mark.asyncio
    async def test_a_repeated_completed_run_writes_nothing_new(self, tmp_path: Path) -> None:
        thread = _thread("T1", resolved=True, last_body=format_thread_reply(_HEAD))
        ctx = _ctx(tmp_path, [_decision(thread)])
        ctx.address_summary_posted = True
        with _GitHub([thread], reviews=[_summary_review(_HEAD)]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        ctx.adapter.post_pr_review.assert_not_awaited()
        gh.update.assert_awaited_once()
        # The rewritten summary keeps the pushed head's CI line.
        assert "CI on" in " ".join(gh.update.await_args.args)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("posted_flag", [True, False])
    async def test_a_repeated_no_push_cycle_posts_no_second_summary_or_reply(
        self, tmp_path: Path, posted_flag: bool
    ) -> None:
        """A retry, or a resume after a crash before the posted flag was persisted: GitHub's summary decides."""
        thread = _thread("T1", resolved=True, last_body=format_thread_reply(_HEAD))
        ctx = _ctx(tmp_path, [_decision(thread, "already_fixed")])
        ctx.address_cycle_base_head = _HEAD
        ctx.address_summary_posted = posted_flag
        reviews = [_summary_review(_HEAD, review_id=8), _summary_review(_HEAD, cycle="c1")]
        with _GitHub([thread], reviews=reviews) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        assert result.summary.startswith("Code: no change pushed.")
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        ctx.adapter.post_pr_review.assert_not_awaited()
        update = " ".join(gh.update.await_args.args)
        assert "reviews/9" in update
        assert "## Address Review: Round 2" in update

    @pytest.mark.asyncio
    async def test_a_set_aside_finding_is_open_for_assessment(self, tmp_path: Path) -> None:
        thread = _thread("T1")
        row = {
            "ref": "thread:T1",
            "needs_assessment": True,
            "assessment_reason": "needs operator assessment (x)",
            "action": "Open: needs operator assessment (x).",
        }
        ctx = _ctx(tmp_path, [], findings=[row])
        with _GitHub([thread]):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert "Open: needs operator assessment (x)." in _body(ctx)
        # Work waiting for an operator is its own kind, never a stale decision pending re-assessment.
        assert ctx.address_outcome["needs_assessment"] == [
            {"ref": "thread:T1", "reason": "needs operator assessment (x)"}
        ]
        assert ctx.address_outcome["pending"] == []
        assert "(1 awaiting operator assessment)" in result.summary

    @pytest.mark.asyncio
    async def test_rejected_decisions_are_reported(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, [])
        ctx.address_decision_errors = ["finding thread:T1 has more than one decision"]
        with _GitHub([_thread("T1")]):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert "1 invalid decision" in result.summary

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("findings", "drained", "expected"),
        [
            ([], True, "deferred documentation only"),
            ([], False, "No review findings were pending."),
            ([{"ref": "thread:GONE"}], True, "No review findings were pending."),
        ],
    )
    async def test_a_cycle_with_nothing_open_posts_its_marker(
        self, tmp_path: Path, findings: list[dict], drained: bool, expected: str
    ) -> None:
        """Only a cycle that drained the pending-docs queue says its push carried documentation."""
        ctx = _ctx(tmp_path, [], findings=findings)
        ctx.address_docs_drained = drained
        with _GitHub([]):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        assert expected in _body(ctx)

    @pytest.mark.asyncio
    async def test_round_counts_only_sovas_own_earlier_summaries(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, [])
        reviews = [_summary_review(_BASE), _summary_review(_HEAD, login="someone", review_id=10)]
        with _GitHub([], reviews=reviews):
            await ResolveReviewThreadsStep().execute(ctx)

        ctx.adapter.post_pr_review.assert_awaited_once()
        assert "## Address Review: Round 2" in _body(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "post", [AsyncMock(side_effect=RuntimeError("gh exploded")), AsyncMock(return_value=False)]
    )
    async def test_a_failed_summary_post_is_not_claimed(self, tmp_path: Path, post: AsyncMock) -> None:
        ctx = _ctx(tmp_path, [])
        ctx.adapter.post_pr_review = post
        with _GitHub([]):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert result.summary.endswith("address summary not posted")
        assert ctx.address_summary_posted is False

    @pytest.mark.asyncio
    async def test_missing_working_dir_resolves_nothing(self, tmp_path: Path) -> None:
        """A pruned worktree makes the spawn raise: no head is verified, so no decision holds."""
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        ctx.worktree_dir = tmp_path / "pruned"
        with _GitHub([thread]) as gh, patch(f"{_MOD}.run", new=AsyncMock(side_effect=FileNotFoundError(2, "x"))):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        gh.reply.assert_not_awaited()
        assert "Open: the local head could not be read: re-assess." in _body(ctx)

    @pytest.mark.asyncio
    async def test_no_cycle_recorded_does_nothing(self, tmp_path: Path) -> None:
        """A resume past address_review with nothing persisted must not post an empty summary."""
        ctx = _ctx(tmp_path)
        ctx.address_cycle_recorded = False
        with _GitHub([]):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        ctx.adapter.post_pr_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_nothing_posted_outside_address_review_pipeline(self, tmp_path: Path) -> None:
        """A custom configured pipeline including this step outside address-review must not post."""
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.pipeline_variant = "developer"
        with _GitHub([_thread("T1")]) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        gh.reply.assert_not_awaited()
        ctx.adapter.post_pr_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_nothing_posted_without_a_pr(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        ctx.pr_number = None
        result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True
        ctx.adapter.post_pr_review.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_can_skip_and_gate(self, tmp_path: Path) -> None:
        step = ResolveReviewThreadsStep()
        ctx = _ctx(tmp_path)
        assert await step.can_skip(ctx) is False
        ctx.pr_number = None
        assert await step.can_skip(ctx) is True
        ctx = _ctx(tmp_path)
        ctx.completed_steps = frozenset({step.name})
        assert await step.can_skip(ctx) is True

    @pytest.mark.parametrize(
        ("recorded", "github", "posted", "passed"),
        [
            (True, "ok", True, True),
            (True, "failed", True, False),
            (True, "ok", False, False),
            (True, None, False, False),
            # No cycle to finish: the step wrote nothing, so there is nothing to check.
            (False, None, False, True),
        ],
        ids=["written", "write_failed", "summary_missing", "nothing_recorded", "no_cycle"],
    )
    async def test_gate_reads_the_recorded_cycle(
        self, tmp_path: Path, recorded: bool, github: str | None, posted: bool, passed: bool
    ) -> None:
        ctx = _ctx(tmp_path)
        ctx.address_cycle_recorded = recorded
        ctx.address_outcome = {"github": github} if github else {}
        ctx.address_summary_posted = posted
        assert (await ResolveReviewThreadsStep().validate_output(ctx)).passed is passed


class _FakeAddress(BaseStep):
    """Records one cycle with a verified decision on thread T1, as AddressReviewStep would."""

    name = "address_review"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        ctx.address_cycle_recorded = True
        ctx.address_cycle_base_head = _BASE
        ctx.address_decisions = [_decision(_thread("T1"))]
        ctx.addressed_review_findings = [{"ref": "thread:T1"}]
        return StepResult(success=True, summary="addressed")

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)


def _unrecorded(tmp_path: Path) -> ExecutionContext:
    ctx = _ctx(tmp_path)
    ctx.address_cycle_recorded = False
    ctx.address_cycle_base_head = ""
    return ctx


class TestEngineRun:
    """The step runs inside WorkflowEngine, ahead of a CI step that fails (the issue's main criterion)."""

    @pytest.mark.asyncio
    async def test_threads_and_marker_survive_a_failing_monitor_ci(self, tmp_path: Path) -> None:
        class FailingCI(BaseStep):
            name = "monitor_ci"
            max_retries = 0

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=False, summary="CI timed out", error="CI timed out")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = _unrecorded(tmp_path)
        engine = WorkflowEngine(steps=[_FakeAddress(), ResolveReviewThreadsStep(), FailingCI()], ctx=ctx)
        with _GitHub([_thread("T1")]) as gh:
            result = await engine.run()

        assert result.success is False
        gh.reply.assert_awaited_once()
        gh.resolve.assert_awaited_once()
        ctx.adapter.post_pr_review.assert_awaited_once()


class TestOverrideWithoutTheStep:
    """A persisted ``[pipelines] address_review`` list that predates the step still posts the marker once."""

    @pytest.mark.asyncio
    async def test_resolve_external_reviews_posts_the_marker_exactly_once(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _unrecorded(tmp_path)
        engine = WorkflowEngine(steps=[_FakeAddress(), ResolveExternalReviewsStep()], ctx=ctx)
        dismiss = AsyncMock(return_value=DismissOutcome())
        with (
            _GitHub([_thread("T1")]) as gh,
            patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=dismiss),
        ):
            result = await engine.run()

        assert result.success is True
        ctx.adapter.post_pr_review.assert_awaited_once()
        assert _body(ctx).startswith("<!-- sova-addressed")
        gh.resolve.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fallback_fails_when_summary_post_fails(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _ctx(tmp_path)
        ctx.adapter.post_pr_review = AsyncMock(side_effect=RuntimeError("GitHub unavailable"))
        dismiss = AsyncMock(return_value=DismissOutcome())
        with _GitHub([]), patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=dismiss):
            result = await ResolveExternalReviewsStep().execute(ctx)

        assert result.success is False
        assert result.summary.endswith("address summary not posted")

    @pytest.mark.asyncio
    async def test_fallback_resolves_threads_before_bot_review_dismissal(self, tmp_path: Path) -> None:
        """Dismissal requires every finding closed, so it must see the threads the fallback just resolved."""
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        order: list[str] = []

        async def resolve(*_args: object, **_kwargs: object) -> bool:
            order.append("resolve")
            return True

        async def dismiss(*_args: object, **_kwargs: object) -> DismissOutcome:
            order.append("dismiss")
            return DismissOutcome()

        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        with (
            _GitHub([thread]),
            patch(f"{_EXT}.resolve_review_thread", new=resolve),
            patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=dismiss),
        ):
            result = await ResolveExternalReviewsStep().execute(ctx)

        assert result.success is True
        assert order == ["resolve", "dismiss"]

    @pytest.mark.asyncio
    async def test_default_pipeline_does_not_post_a_second_marker(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        dismiss = AsyncMock(return_value=DismissOutcome())
        with _GitHub([thread]), patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=dismiss):
            await ResolveReviewThreadsStep().execute(ctx)
            await ResolveExternalReviewsStep().execute(ctx)

        ctx.adapter.post_pr_review.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_outside_address_review_nothing_is_posted(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _ctx(tmp_path)
        ctx.pipeline_variant = "developer"
        dismiss = AsyncMock(return_value=DismissOutcome())
        with patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=dismiss):
            await ResolveExternalReviewsStep().execute(ctx)

        ctx.adapter.post_pr_review.assert_not_awaited()


class TestCodeResultAndLegacyRecords:
    @pytest.mark.asyncio
    async def test_a_rerun_after_the_branch_moved_on_still_reports_the_push(self, tmp_path: Path) -> None:
        """An earlier attempt pushed, then failed; a person pushed on top before the rerun. SOVA's fix did reach the
        branch, so the code result stays pushed, while every decision is re-assessed at the new head."""
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        ctx.address_outcome = {"code": "pushed", "cycle_id": "c1", "pushed_head": _HEAD, "github": "failed"}
        github = _GitHub([thread], pr_head=_OTHER)
        github.git = _git(_HEAD, _OTHER)
        with github as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.summary.startswith("Code: fixes pushed.")
        assert (ctx.address_outcome["code"], ctx.address_outcome["pushed_head"]) == ("pushed", _HEAD)
        gh.reply.assert_not_awaited()
        gh.resolve.assert_not_awaited()
        assert f"Open: the PR head moved to {_OTHER[:7]} after the decision: re-assess." in _body(ctx)

    @pytest.mark.asyncio
    async def test_another_cycles_push_record_is_not_this_cycles_push(self, tmp_path: Path) -> None:
        thread = _thread("T1")
        ctx = _ctx(tmp_path, [_decision(thread)])
        ctx.address_outcome = {"code": "pushed", "cycle_id": "older", "pushed_head": _HEAD}
        github = _GitHub([thread], pr_head=_OTHER)
        github.git = _git(_HEAD, _OTHER)
        with github:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.summary.startswith("Code: no change pushed.")

    @pytest.mark.asyncio
    async def test_a_record_from_before_the_cycle_id_is_still_counted_once(self, tmp_path: Path) -> None:
        """A resume of a record with no cycle id whose read fails: the marker is still posted, under a new id."""
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.address_cycle_id = ""
        with _GitHub(None):
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is False
        assert ctx.address_cycle_id
        assert f"<!-- sova-cycle: {ctx.address_cycle_id} -->" in _body(ctx)
        assert ctx.address_outcome["counted"] is True


def _approval(sha: str) -> dict:
    """SOVA's own approving review of ``sha``, as the REST API lists it."""
    body = f"<!-- sova-review: approve sha={sha} -->"
    return {"id": 1, "state": "COMMENTED", "user": {"login": _ME}, "body": body, "submitted_at": "2026-01-01"}


class TestStampFoldResolveOnARealRepository:
    """AddressReviewStep stamps the pre-fold HEAD and the tree the fold commits; the pushed head is a new commit
    over that tree, and the verified decision still closes its thread."""

    @pytest.mark.asyncio
    # Issue #1721: a force-added spec under an ignored folder once left the checked tree empty and the thread open.
    @pytest.mark.parametrize("fixed", ["README.md", ".claude/specs/1-spec.md"])
    async def test_a_verified_fix_closes_its_thread_after_the_fold(self, tmp_path: Path, fixed: str) -> None:
        from sova.core.steps.address_review import _stamp_checked_state
        from tests.process_fakes import add_origin, git, init_git_project

        root = init_git_project(tmp_path / "project")
        add_origin(root, tmp_path / "origin.git")
        git(root, "checkout", "-q", "-b", "fix/x")
        (root / ".gitignore").write_text(".claude/specs/\n", encoding="utf-8")
        (root / ".claude" / "specs").mkdir(parents=True)
        (root / ".claude" / "specs" / "1-spec.md").write_text("spec\n", encoding="utf-8")
        git(root, "add", ".gitignore")
        git(root, "add", "-f", ".claude/specs/1-spec.md")
        git(root, "commit", "-q", "-m", "docs(core): add spec")
        git(root, "push", "-q", "-u", "origin", "fix/x")
        base = git(root, "rev-parse", "HEAD").strip()
        thread = _thread("T1", path=fixed)
        # A fixed decision names a file the cycle changed (#1736): the second one cites a file it did not.
        uncited = _thread("T2", path=fixed, body="another claim")
        decisions = [
            _decision(thread, checked_head="", checked_tree="", evidence=f"{fixed}:1 states it"),
            _decision(uncited, checked_head="", checked_tree="", evidence="docs/other.md:1 states it"),
        ]
        ctx = _ctx(root, decisions)
        ctx.address_cycle_base_head = base
        # The agent leaves its fix unstaged; the step stamps what it checked.
        (root / fixed).write_text("fixed\n", encoding="utf-8")
        await _stamp_checked_state(ctx)
        assert ctx.address_decisions[0]["checked_tree"]
        # The fold commits it, and the push publishes the new head.
        git(root, "commit", "-q", "-am", "fix(core): the fix")
        git(root, "push", "-q", "origin", "fix/x")
        pushed = git(root, "rev-parse", "HEAD").strip()
        assert ctx.address_decisions[0]["checked_head"] == base != pushed

        with _GitHub([thread, uncited], reviews=[_approval(base)], pr_head=pushed, real_git=True) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True, result.summary
        assert result.summary.startswith("Code: fixes pushed. GitHub: 1 thread resolved")
        assert [c.args[0] for c in gh.resolve.await_args_list] == ["T1"]
        assert "Open: the cited file did not change in this cycle: re-assess." in _body(ctx)
        assert _body(ctx).startswith(f"<!-- sova-addressed: sha={pushed} -->")
        # A thread left open: the round states no size, so it is never taken for a small final pass.
        assert "sova-addressed-lines" not in _body(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("rebase_edit", "lines"), [(False, 0), (True, 2)])
    async def test_the_summary_states_the_change_since_the_reviewed_commit(
        self, tmp_path: Path, rebase_edit: bool, lines: int
    ) -> None:
        """A cycle that declined everything changed no line, unless its rebase step's conflict resolution did."""
        from tests.process_fakes import add_origin, git, init_git_project

        root = init_git_project(tmp_path / "project")
        add_origin(root, tmp_path / "origin.git")
        git(root, "checkout", "-q", "-b", "fix/x")
        (root / "a.py").write_text("one\n", encoding="utf-8")
        git(root, "add", "a.py")
        git(root, "commit", "-q", "-m", "feat(core): add a")
        reviewed = git(root, "rev-parse", "HEAD").strip()
        if rebase_edit:
            (root / "a.py").write_text("resolved\n", encoding="utf-8")
            git(root, "commit", "-q", "-a", "--amend", "-m", "feat(core): add a")
        git(root, "push", "-q", "-u", "origin", "fix/x")
        head = git(root, "rev-parse", "HEAD").strip()
        tree = git(root, "rev-parse", "HEAD^{tree}").strip()
        thread = _thread("T1", path="README.md")
        ctx = _ctx(
            root, [_decision(thread, "declined", checked_head=head, checked_tree=tree, evidence="", reply="By design.")]
        )
        ctx.address_cycle_base_head = head

        with _GitHub([thread], reviews=[_approval(reviewed)], pr_head=head, real_git=True):
            await ResolveReviewThreadsStep().execute(ctx)

        marker = f"<!-- sova-addressed: sha={head} -->\n<!-- sova-addressed-lines: {lines} -->"
        assert _body(ctx).startswith(marker)


class TestALaterStepChangingOtherFilesOnARealRepository:
    """PR #1685 round 2: the validate step's pre-push fix changed the tree after the decisions were checked, and
    every finding was left open to re-assess. Only a decision whose file the step changed is set aside now."""

    @pytest.mark.asyncio
    async def test_a_decline_on_a_file_the_step_left_alone_is_still_answered(self, tmp_path: Path) -> None:
        from sova.core.steps._commit_fold import note_address_tree_change
        from sova.core.steps.address_review import _stamp_checked_state
        from tests.process_fakes import add_origin, git, init_git_project

        root = init_git_project(tmp_path / "project")
        add_origin(root, tmp_path / "origin.git")
        git(root, "checkout", "-q", "-b", "fix/x")
        (root / "lint.py").write_text("x=1\n", encoding="utf-8")
        git(root, "add", "lint.py")
        git(root, "commit", "-q", "-m", "chore(core): add lint.py")
        git(root, "push", "-q", "-u", "origin", "fix/x")
        untouched = _thread("T1", path="README.md", body="Also split start_agent.")
        touched = _thread("T2", path="lint.py", body="Rename x.")
        reason = "Out of scope: part 2 of the issue."
        ctx = _ctx(
            root,
            [
                _decision(thread, "declined", checked_head="", checked_tree="", evidence="", reply=reason)
                for thread in (untouched, touched)
            ],
        )
        ctx.address_cycle_base_head = git(root, "rev-parse", "HEAD").strip()
        await _stamp_checked_state(ctx)
        # The pre-push fix reformats lint.py, which only the second finding is about.
        (root / "lint.py").write_text("x = 1\n", encoding="utf-8")
        git(root, "commit", "-q", "-am", "chore(core): format lint.py")
        await note_address_tree_change(ctx, "validate")
        git(root, "push", "-q", "origin", "fix/x")
        pushed = git(root, "rev-parse", "HEAD").strip()
        assert ctx.address_tree_changes

        with _GitHub([untouched, touched], pr_head=pushed, real_git=True) as gh:
            result = await ResolveReviewThreadsStep().execute(ctx)

        assert result.success is True, result.summary
        assert [c.args[0] for c in gh.reply.await_args_list] == ["T1"]
        assert [c.args[0] for c in gh.resolve.await_args_list] == ["T1"]
        assert "the validate step changed the code after the decision was checked" in _body(ctx)


class TestTreeChangeNote:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("variant", "tree", "expected"),
        [
            ("address_review", _OTHER, {_OTHER: "validate"}),
            ("address_review", _TREE, {}),
            ("developer", _OTHER, {}),
        ],
    )
    async def test_a_later_step_that_changed_the_tree_is_recorded(
        self, tmp_path: Path, variant: str, tree: str, expected: dict
    ) -> None:
        from sova.core.steps._commit_fold import note_address_tree_change

        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.pipeline_variant = variant
        rev = AsyncMock(return_value=MagicMock(success=True, stdout=f"{tree}\n"))
        with patch("sova.core.steps._commit_fold.run", new=rev):
            await note_address_tree_change(ctx, "validate")

        assert ctx.address_tree_changes == expected

    def test_the_record_survives_a_resume(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, [_decision(_thread("T1"))])
        ctx.address_tree_changes = {_OTHER: "rearrange_commits"}
        resumed = _ctx(tmp_path)
        resumed.restore_address_cycle(ctx.address_cycle_state())

        assert resumed.address_tree_changes == {_OTHER: "rearrange_commits"}
