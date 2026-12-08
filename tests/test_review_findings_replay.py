"""Captured GitHub review data replayed through every runtime entry point of the shared findings collector.

``tests/fixtures/review_findings/`` holds sanitized captures of project-kessel/insights-rbac#3659 and #3688 (people's
logins replaced, CodeRabbit walkthroughs cut; #3659 adds one synthetic unfamiliar reviewer). GitHub is stubbed at
the ``gh`` boundary only, so ``sova finish-address --list`` (what the ``/address-pr`` command and skill read) and the
native ``AddressReviewStep`` (the Codex and dashboard path) run their real collection code at the fixture's PR head and
must agree. Both captures keep GitHub's author associations, and #3659 adds one synthetic member's open inline thread,
so which findings the step acts on is replayed too. The dashboard's Address PR action reaches one of these two
collectors per runtime (``TestDashboardRuntimeRoutes``).
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps.address_review import AddressReviewStep
from sova.core.steps.address_review import _load_all_findings as load_all_findings
from sova.core.steps.base import StepResult
from sova.core.steps.resolve_review_threads import ResolveReviewThreadsStep
from sova.git.head_ci import PENDING, HeadCiState
from sova.ipc.handoff import DashboardHandoff, write_handoff_file
from sova.llm.models import LLMResult
from tests.core_helpers import _make_ctx

_FIXTURES = Path(__file__).parent / "fixtures" / "review_findings"
_FULLSEND = "fullsend-ai-review"
_ISSUE = "42"
runner = CliRunner()


def _fixture(pr: int) -> dict:
    return json.loads((_FIXTURES / f"insights_rbac_{pr}.json").read_text(encoding="utf-8"))


def _gh(data: dict, *, fail: str = ""):
    """A ``run()`` stand-in answering each paginated ``gh api`` read from the fixture (``fail`` names one to fail)."""
    pr = data["pr"]
    page = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": data["threads"]}

    async def run(*args: str, **_kwargs: object) -> MagicMock:
        joined = " ".join(args)
        if f"pulls/{pr}/reviews" in joined:
            source, stdout = "reviews", "".join(json.dumps(r) + "\n" for r in data["reviews"])
        elif f"issues/{pr}/comments" in joined:
            source, stdout = "comments", "".join(json.dumps(c) + "\n" for c in data["comments"])
        elif "reviewThreads" in joined:
            source, stdout = "threads", json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": page}}}})
        else:
            return MagicMock(success=False, stdout="", stderr=f"unscripted: {joined}")
        if source == fail:
            return MagicMock(success=False, stdout="", stderr="HTTP 403: API rate limit exceeded")
        return MagicMock(success=True, stdout=stdout, stderr="")

    return run


def _github(data: dict, *, fail: str = ""):
    fake = _gh(data, fail=fail)
    return (
        patch("sova.adapters.review_threads.run", new=fake),
        patch("sova.adapters.external_reviews.run", new=fake),
        patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
    )


def _config(data: dict) -> ProjectConfig:
    return ProjectConfig(github_repo=data["repo"], github_user=data["sova_login"])


def _write_handoff(project: Path, data: dict, entries: list[dict]) -> None:
    handoff = DashboardHandoff(
        source="reviewer",
        status="awaiting_action",
        issue=_ISSUE,
        pr_number=data["pr"],
        summary="review",
        created_at="2026-12-06T00:00:00Z",
        details={"pending_findings": entries},
    )
    write_handoff_file(project, handoff)


async def _list(project: Path, data: dict, *, fail: str = "") -> tuple[int, dict]:
    """``sova finish-address <pr> --list`` against the fixture (in a thread: the CLI runs its own event loop)."""
    config = _config(data)
    p_reviews, p_threads, p_env = _github(data, fail=fail)
    with (
        p_reviews,
        p_threads,
        p_env,
        patch("sova.cli.commands.finish_address.load_config", return_value=config),
        patch("sova.cli.app.load_config", return_value=config),
        patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=data["head"])),
    ):
        args = ["finish-address", str(data["pr"]), "--list", "-p", str(project)]
        result = await asyncio.to_thread(runner.invoke, app, args)
    return result.exit_code, json.loads(result.stdout)


async def _step(project: Path, data: dict, *, fail: str = "") -> tuple[object, list[dict], str, list[str]]:
    """The native address-review step against the fixture: its result, recorded findings, fix prompt, and the
    refs of every finding it collected (before it set aside those it does not act on)."""
    ctx = _make_ctx(project, pr_number=data["pr"], issue_number=_ISSUE, worktree_dir=project)
    ctx.config.github_repo = data["repo"]
    ctx.config.github_user = data["sova_login"]
    dispatch = AsyncMock(return_value=LLMResult(text="Fixed", model="m", cost_usd=Decimal("0.01")))
    p_reviews, p_threads, p_env = _github(data, fail=fail)
    head = data["head"]
    collected: list[str] = []

    async def load_all(step_ctx: object) -> tuple[list[dict], list[str]]:
        findings, thread_ids = await load_all_findings(step_ctx)
        collected.extend(f["ref"] for f in findings)
        return findings, thread_ids

    with (
        p_reviews,
        p_threads,
        p_env,
        patch("sova.core.steps.address_review._load_all_findings", new=load_all),
        # The same commit the CLI reads: both entry points see the fixture's PR head.
        patch("sova.core.steps.address_review.run", new=AsyncMock(return_value=MagicMock(success=True, stdout=head))),
        patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=head)),
        patch("sova.core.steps.address_review.dispatch_prompt", new=dispatch),
        patch("sova.utils.gh.get_active_gh_user", new=AsyncMock(return_value=data["sova_login"])),
        patch("sova.core.steps.address_review._load_review_findings_from_db", new=AsyncMock(return_value=[])),
        patch("sova.core.steps.address_review._load_review_findings_by_issue", new=AsyncMock(return_value=[])),
    ):
        result = await AddressReviewStep().execute(ctx)
    prompt = dispatch.call_args[0][1] if dispatch.await_args else ""
    return result, ctx.addressed_review_findings, prompt, collected


def _claims(findings: list[dict]) -> list[str]:
    """The refs that count as claims: one per finding, a copy marked as restating another left out."""
    return [f["ref"] for f in findings if not f.get("duplicate_of")]


# A handoff entry GitHub shows (SOVA's own advisory entry on #3688), and one only the handoff has.
_SHOWN = {
    "file": "docs/integration-guidelines.md",
    "line": 253,
    "severity": 2,
    "category": "acceptance_criteria",
    "description": "The stage checks are instructions, not results.",
}
_HANDOFF_ONLY = {"file": "deploy/x.yml", "line": 9, "severity": 6, "category": "bug", "description": "Pin the image."}


@pytest.mark.usefixtures("reset_db_rows", "no_cli_provider_init", "quiet_logs")
class TestReplayCapturedReviews:
    @pytest.mark.parametrize(("pr", "fullsend_claims", "inline"), [(3659, 4, 3), (3688, 5, 3)])
    async def test_fullsend_findings_are_counted_once(
        self, tmp_path: Path, pr: int, fullsend_claims: int, inline: int
    ) -> None:
        data = _fixture(pr)
        code, listed = await _list(tmp_path, data)

        assert code == 0
        fullsend = [f for f in listed["findings"] if f["author"].removesuffix("[bot]") == _FULLSEND]
        assert len(_claims(fullsend)) == fullsend_claims
        assert sum(1 for f in fullsend if f["kind"] == "thread") == inline
        # Every report entry restating an inline finding names that thread, through the shared finding id.
        for f in fullsend:
            if f["duplicate_of"]:
                thread = next(t for t in fullsend if t["ref"] == f["duplicate_of"])
                assert (thread["kind"], thread["provider_id"]) == ("thread", f["provider_id"])
        assert all(f["github_id"] and f["url"] for f in fullsend)

    @pytest.mark.parametrize("pr", [3659, 3688])
    async def test_every_entry_point_returns_the_same_finding_refs(self, tmp_path: Path, pr: int) -> None:
        data = _fixture(pr)
        _write_handoff(tmp_path, data, [_SHOWN, _HANDOFF_ONLY])

        code, listed = await _list(tmp_path, data)
        result, addressed, prompt, collected = await _step(tmp_path, data)

        assert code == 0
        assert result.success
        assert collected == _claims(listed["findings"])
        # Acting is narrower than listing: the step fixes only trusted authors' findings (Fullsend's bot is not one,
        # as /address-pr leaves it for NEEDS_HUMAN_INPUT). Each of its claims stays visible as an open row asking
        # for the operator's assessment, and none of its text reaches the fix prompt.
        fullsend = [f for f in listed["findings"] if f["author"].startswith(_FULLSEND)]
        assert fullsend
        acted = {f["ref"] for f in addressed if not f.get("needs_assessment")}
        assessed = {f["ref"]: f for f in addressed if f.get("needs_assessment")}
        assert not {f["ref"] for f in fullsend} & acted
        assert set(_claims(fullsend)) <= set(assessed)
        for ref, row in assessed.items():
            assert row["action"] == "Open: needs operator assessment (author not trusted)."
            assert str(row["description"])[:60] not in prompt, ref
        # The handoff supplements GitHub: its entry GitHub already shows is not added twice.
        handoff = [ref for ref in _claims(listed["findings"]) if ref.startswith("handoff:")]
        expected = 1 if pr == 3688 else 2
        assert len(handoff) == expected
        assert "Pin the image." in prompt

    async def test_the_captured_reviewers_and_the_linked_report_layout(self, tmp_path: Path) -> None:
        data = _fixture(3659)
        code, listed = await _list(tmp_path, data)
        findings = listed["findings"]

        assert code == 0
        authors = Counter(f["author"] for f in findings)
        # Platex's question, and the unfamiliar reviewer's comment, stay visible for assessment.
        assert authors["platex-rehor-bot"] >= 1
        assert authors["acme-review[bot]"] == 1
        # The human's commands, SOVA's own approval and summaries, and CodeRabbit's walkthroughs are no findings;
        # CodeRabbit's threads and Platex's inline finding are resolved, and its table row follows that thread.
        assert not {"human-reviewer", "sova-operator", "coderabbitai[bot]", "coderabbitai"} & set(authors)
        # The Fullsend review only links to its report comment on the same PR: the report's entries belong to it.
        review = next(r for r in data["reviews"] if r["user"]["login"].startswith(_FULLSEND))
        report = [f for f in findings if f["ref"].startswith("comment:") and f["author"].startswith(_FULLSEND)]
        assert {f["review_id"] for f in report} == {review["id"]}
        assert not any(f["ref"].startswith(f"review:{review['id']}") for f in findings)

    @pytest.mark.parametrize("source", ["reviews", "threads", "comments"])
    async def test_an_incomplete_read_fails_every_entry_point(self, tmp_path: Path, source: str) -> None:
        data = _fixture(3688)
        code, listed = await _list(tmp_path, data, fail=source)
        result, addressed, prompt, collected = await _step(tmp_path, data, fail=source)

        assert (code, listed["error"], listed["unreadable"]) == (1, "reviews_unreadable", source)
        assert not result.success
        assert source in result.summary
        assert (addressed, prompt, collected) == ([], "", [])

    @pytest.mark.parametrize("pr", [3659, 3688])
    async def test_the_step_acts_only_on_trusted_authors_findings(self, tmp_path: Path, pr: int) -> None:
        # The fixtures keep GitHub's author associations: a repository member's inline thread is acted on, and
        # every app or contributor that is no named review bot is left for the operator's assessment.
        data = _fixture(pr)
        _, addressed, prompt, _ = await _step(tmp_path, data)

        acted = {f["ref"] for f in addressed if not f.get("needs_assessment")}
        authors = {f["ref"]: f.get("author", "") for f in addressed}
        assert all(not authors[ref].startswith((_FULLSEND, "platex", "acme")) for ref in acted)
        if pr == 3659:
            assert "thread:PRRT_synthetic_maintainer" in acted
            assert "prefetch the permissions" in prompt


class TestDashboardRuntimeRoutes:
    """The dashboard's Address PR action reaches one of the two collectors the replay compares, per runtime."""

    @pytest.mark.parametrize("runtime", ["codex", "claude-code"])
    async def test_each_runtime_reads_the_shared_collector(self, tmp_path: Path, runtime: str) -> None:
        from sova.core.steps import get_address_review_step_names
        from sova.runs import lifecycle
        from sova.runs.pool import ProjectAgents

        pa = ProjectAgents()
        pa.project_dir = tmp_path
        config = MagicMock()
        config.agent.runtime = runtime
        with (
            patch.object(lifecycle, "get_project_agents", return_value=pa),
            patch("sova.runs.lifecycle.load_config", return_value=config),
            patch.object(lifecycle, "_resolve_command_context", new=AsyncMock(return_value=(3688, _ISSUE))),
            patch.object(lifecycle, "start_agent", new=AsyncMock(return_value={"status": "started"})) as start,
            patch.object(
                lifecycle, "check_write_ownership", new=AsyncMock(return_value=MagicMock(refusal={"error": "stop"}))
            ),
        ):
            await lifecycle.start_command("address-pr", {"pr": 3688}, autonomous=False)

        if runtime == "codex":
            # The host-owned address-review pipeline, whose address_review step is the replayed AddressReviewStep.
            start.assert_awaited_once()
            assert start.await_args.kwargs["pr_number"] == 3688
            assert "address_review" in get_address_review_step_names()
        else:
            # The /address-pr command, whose recipe lists the findings with the replayed `finish-address --list`.
            start.assert_not_awaited()
            recipe = (
                Path(__file__).parents[1] / "sova" / "commands" / "data" / "commands" / "address-pr.md"
            ).read_text(encoding="utf-8")
            assert "sova finish-address <PR_NUMBER> --list" in recipe


# #3688's three Fullsend inline findings, each with the decision both routes are scripted to make.
_DATE = "thread:PRRT_kwDOCg8Oo86_ykPT"  # "the year 2026 is in the future": a false positive
_EXPORTER = "thread:PRRT_kwDOCg8Oo86_ykOv"  # the exporter's metrics port: needs staging evidence
_INIT = "thread:PRRT_kwDOCg8Oo86_ykPE"  # the INIT parameters: already fixed, no push needed
_SCRIPT_3688 = [
    {
        "ref": _DATE,
        "status": "declined",
        "evidence": "False positive: the schema was cached on 2026-12-04, the date the review calls impossible.",
        "reply": "The date is correct: the schema was cached on 2026-12-04.",
    },
    {
        "ref": _EXPORTER,
        "status": "needs_input",
        "evidence": "Only a staging scrape of rbac-postgres-exporter can show the metrics port Clowder injects.",
        "reply": "Awaiting staging evidence for the exporter's metrics port.",
    },
    {
        "ref": _INIT,
        "status": "already_fixed",
        "evidence": "deploy/rbac-clowdapp.yml keeps the four INIT parameters, described as unsupported.",
        "reply": "The parameters stay, so overrides still apply.",
    },
]
# #3659's open inline findings get the same three kinds of decision: a Fullsend edge case declined, a Fullsend
# logic finding awaiting evidence, and the maintainer's query finding already fixed with no push.
_SCRIPT_3659 = [
    {
        "ref": "thread:PRRT_kwDOCg8Oo86-hT4P",
        "status": "declined",
        "evidence": "build_rh_notification never receives an empty principal list (rbac/management/tasks.py).",
        "reply": "Not reachable: the caller filters empty lists first.",
    },
    {
        "ref": "thread:PRRT_kwDOCg8Oo86-hT4Y",
        "status": "needs_input",
        "evidence": "Whether a retry may resend depends on the Kafka consumer's idempotency, owned by another team.",
        "reply": "Awaiting the consumer team's answer on idempotency.",
    },
    {
        "ref": "thread:PRRT_synthetic_maintainer",
        "status": "already_fixed",
        "evidence": "rbac/management/role/view.py already prefetches the permissions before the loop.",
        "reply": "The permissions are prefetched once.",
    },
]
# Per capture: its script, then the declined, needs-input and already-fixed refs in it.
_SCRIPTS = {
    3688: (_SCRIPT_3688, _DATE, _EXPORTER, _INIT),
    3659: (_SCRIPT_3659, *(d["ref"] for d in _SCRIPT_3659)),
}
_NONCE = "feedfacecafebeef"
_TREE = "7" * 40


def _trusted(data: dict) -> dict:
    """The capture with every reviewer trusted as a member, so the native step acts on all their findings too.

    Which authors the step acts on is replayed above; here both routes must receive the same findings to show that
    the same decisions write the same replies, resolutions and summary.
    """
    data = json.loads(json.dumps(data))
    for thread in data["threads"]:
        for comment in thread["comments"]["nodes"]:
            comment["authorAssociation"] = "MEMBER"
    for item in (*data["comments"], *data["reviews"]):
        item["author_association"] = "MEMBER"
    return data


class _Writes:
    """GitHub's write side during one route's run: thread replies and resolutions, and the summary it published."""

    def __init__(self, data: dict) -> None:
        self.reads = _gh(data)
        self.reply = AsyncMock(return_value=True)
        self.resolve = AsyncMock(return_value=True)
        self.adapter = MagicMock(post_pr_review=AsyncMock(return_value=True), get_pr_reviews=AsyncMock(return_value=[]))
        self.updated: list[str] = []

    async def run(self, *args: str, **kwargs: object) -> MagicMock:
        if "PUT" in args:  # the rewrite of SOVA's summary already on the head
            self.updated.append(next(a for a in args if a.startswith("body=")).removeprefix("body="))
            return MagicMock(success=True, stdout="{}", stderr="")
        return await self.reads(*args, **kwargs)

    def patches(self) -> tuple:
        return (
            patch("sova.adapters.review_threads.run", new=self.run),
            patch("sova.adapters.external_reviews.run", new=self.reads),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.external_reviews.reply_to_review_thread", new=self.reply),
            patch("sova.adapters.external_reviews.resolve_review_thread", new=self.resolve),
        )

    def summary_rows(self) -> list[str]:
        bodies = [c.kwargs["body"] for c in self.adapter.post_pr_review.await_args_list] + self.updated
        assert len(bodies) == 1, bodies
        return [line for line in bodies[0].splitlines() if line.startswith("| ") and not line.startswith("| #")]


async def _finish_address(project: Path, data: dict) -> tuple[_Writes, dict, dict]:
    """``sova finish-address <pr> --list``, then ``--dispositions`` (the ``/address-pr`` writer) with the scripted
    decisions, each bound to the head the listing printed; returns the writes, the outcome and the listing."""
    writes = _Writes(data)
    path = project / "dispositions.json"
    config = _config(data)
    with ExitStack() as stack:
        for p in (
            *writes.patches(),
            patch("sova.cli.commands.finish_address.load_config", return_value=config),
            patch("sova.cli.app.load_config", return_value=config),
            patch("sova.adapters.base.load_config", return_value=config),
            patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=data["head"])),
            patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PENDING))),
            patch("sova.adapters.create_adapter", return_value=writes.adapter),
            patch("sova.cli.commands.finish_address._unpushed", new=AsyncMock(return_value=False)),
            patch("sova.cli.commands.finish_address._pr_branch", new=AsyncMock(return_value="feat/x")),
            patch(
                "sova.cli.commands.finish_address._listing_path",
                new=AsyncMock(return_value=project / "sova-findings.json"),
            ),
        ):
            stack.enter_context(p)
        listed = await asyncio.to_thread(runner.invoke, app, ["finish-address", str(data["pr"]), "--list"])
        assert listed.exit_code == 0, listed.output
        listing = json.loads(listed.stdout)
        by_ref = {f["ref"]: f for f in listing["findings"]}
        # The agent decides on what --list printed: every scripted ref is listed, with its fingerprints.
        script = _SCRIPTS[data["pr"]][0]
        assert all(by_ref[d["ref"]]["fingerprint"] for d in script)
        entries = [{**d, "checked_head": listing["head"]} for d in script]
        path.write_text(json.dumps({"pr": data["pr"], "dispositions": entries}), encoding="utf-8")
        args = ["finish-address", str(data["pr"]), "--dispositions", str(path), "-p", str(project)]
        result = await asyncio.to_thread(runner.invoke, app, args)
    assert result.exit_code == 0, result.output
    return writes, json.loads(result.stdout), listing


async def _pipeline(project: Path, data: dict, runtime: str) -> tuple[_Writes, ExecutionContext, StepResult]:
    """The native address-review steps (``address_review``, then ``resolve_review_threads`` with nothing pushed)
    for ``runtime``, its agent's reply closing with the scripted decisions."""
    writes = _Writes(data)
    head = data["head"]
    ctx = _make_ctx(project, pr_number=data["pr"], issue_number=_ISSUE, worktree_dir=project)
    ctx.config.github_repo = data["repo"]
    ctx.config.github_user = data["sova_login"]
    ctx.config.agent.runtime = runtime
    ctx.adapter = writes.adapter
    ctx.pipeline_variant = "address_review"
    script = _SCRIPTS[data["pr"]][0]
    reply = f'Checked each finding.\n<sova-decisions id="{_NONCE}">\n{json.dumps(script)}\n</sova-decisions>'
    # Codex returns its last message capped as a preview, the whole answer in ``full_text``.
    if runtime == "codex":
        answer = LLMResult(text=reply[:40], full_text=reply, truncated=True, model="m", cost_usd=Decimal("0.01"))
    else:
        answer = LLMResult(text=reply, model="m", cost_usd=Decimal("0.01"))
    dispatch = AsyncMock(return_value=answer)

    async def git(*args: str, **_kwargs: object) -> MagicMock:
        # Nothing changed: HEAD is the PR head the cycle started from, the checked worktree's tree (write-tree over
        # a clean status) is HEAD's own tree, and HEAD's content equals the base's (diff --quiet exits 0).
        if args[-1] == "HEAD^{tree}" or "write-tree" in args:
            out = f"{_TREE}\n"
        elif "status" in args or "diff" in args or "read-tree" in args:
            out = ""
        else:
            out = f"{head}\n"
        return MagicMock(success=True, returncode=0, stdout=out, stderr="")

    with ExitStack() as stack:
        for p in (
            *writes.patches(),
            patch("sova.core.steps.address_review.run", new=git),
            patch("sova.core.steps._commit_fold.run", new=git),
            patch("sova.core.steps.resolve_review_threads.run", new=git),
            patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=head)),
            patch("sova.core.steps.resolve_review_threads.get_pr_head_sha", new=AsyncMock(return_value=head)),
            patch("sova.core.steps.address_review.dispatch_prompt", new=dispatch),
            patch("sova.core.steps.address_review._decisions_nonce", return_value=_NONCE),
            patch("sova.utils.gh.get_active_gh_user", new=AsyncMock(return_value=data["sova_login"])),
        ):
            stack.enter_context(p)
        addressed = await AddressReviewStep().execute(ctx)
        assert addressed.success, addressed.summary
        assert ctx.address_decision_errors == []
        # Every decision is bound to the tree the checked worktree became, which the resolve step compares.
        assert {d["checked_tree"] for d in ctx.address_decisions} == {_TREE}
        result = await ResolveReviewThreadsStep().execute(ctx)
    return writes, ctx, result


@pytest.mark.usefixtures("reset_db_rows", "no_cli_provider_init", "quiet_logs")
class TestReplayScriptedDecisions:
    """The same decisions on both RBAC captures through the ``/address-pr`` writer and the native pipeline, per runtime.

    Each capture carries a false positive (declined), a finding awaiting evidence the agent cannot get (needs
    input) and an already-fixed finding that needs no push; #3688's are the date, exporter and INIT findings.
    """

    @pytest.mark.parametrize("pr", [3659, 3688])
    @pytest.mark.parametrize("runtime", ["claude-code", "codex"])
    async def test_both_entry_points_write_the_same_outcome(self, tmp_path: Path, runtime: str, pr: int) -> None:
        data = _trusted(_fixture(pr))
        script, declined, needs_input, already_fixed = _SCRIPTS[pr]
        command, outcome, listing = await _finish_address(tmp_path, data)
        native, ctx, result = await _pipeline(tmp_path, data, runtime)

        # Only the already-fixed finding is answered and closed, with no push, by both routes.
        thread_id = already_fixed.removeprefix("thread:")
        for writes in (command, native):
            assert [c.args[0] for c in writes.reply.await_args_list] == [thread_id]
            assert [c.args[0] for c in writes.resolve.await_args_list] == [thread_id]
            assert writes.reply.await_args.args[1].startswith(f"Already fixed at `{data['head'][:7]}`.")
        assert command.reply.await_args.args[1] == native.reply.await_args.args[1]
        # The declined finding, the one awaiting evidence, and every claim no decision named stay open, the same in
        # both; the pipeline keeps the deliberate decisions apart from the unprocessed claims.
        native_open = {
            item["ref"]: item["reason"]
            for kind in ("declined", "needs_input", "pending", "needs_assessment", "unprocessed", "write_failed")
            for item in ctx.address_outcome[kind]
        }
        reasons = {r["ref"]: r["reason"] for r in outcome["remaining"]}
        assert native_open == reasons
        assert (reasons[declined], reasons[needs_input]) == ("declined", "needs_input")
        assert already_fixed not in reasons
        # A summary entry restating a decided thread shares its decision, and nothing decided reads as unprocessed:
        # the unprocessed findings are exactly the listed ones no decision names, directly or through the chain of
        # findings each one repeats.
        assert declined in {r["ref"] for r in ctx.address_outcome["declined"]}
        assert needs_input in {r["ref"] for r in ctx.address_outcome["needs_input"]}
        listed = {f["ref"]: f for f in listing["findings"]}
        named = {d["ref"] for d in script}

        def decided(ref: str) -> bool:
            seen: set[str] = set()
            while ref and ref not in seen:
                if ref in named:
                    return True
                seen.add(ref)
                ref = listed.get(ref, {}).get("duplicate_of", "")
            return False

        undecided = {ref for ref in listed if not decided(ref)}
        assert undecided
        assert {r["ref"] for r in ctx.address_outcome["unprocessed"]} == undecided
        assert {ref for ref, reason in reasons.items() if reason == "unprocessed"} == undecided
        # The summary's rows agree: the command rewrites the round already on the head, the pipeline posts a
        # round of its own (it counts against the budget), and both list each finding with the same action.
        rows = command.summary_rows()
        assert rows == native.summary_rows()
        replies = {d["ref"]: d["reply"] for d in script}
        assert any(f"Declined (open): {replies[declined]}" in row for row in rows)
        assert any(f"Needs input (open): {replies[needs_input]}" in row for row in rows)
        assert result.success
        assert result.summary.startswith("Code: no change pushed. GitHub: 1 thread resolved")
