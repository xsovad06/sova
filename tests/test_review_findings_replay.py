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
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.config.models import ProjectConfig
from sova.core.steps.address_review import AddressReviewStep
from sova.core.steps.address_review import _load_all_findings as load_all_findings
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
