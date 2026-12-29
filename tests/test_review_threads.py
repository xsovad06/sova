"""Shared review helpers (``sova.adapters.review_threads``), the head-bound CI state, and ``sova finish-address``.

``sova finish-address`` and the address-review pipeline steps reach GitHub through these helpers only, so the
findings listing, the reply and resolve rules, the summary and the dismissal gate are tested once, here.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from sova.adapters.review_threads import (
    _ANY_SOVA_REPLY,
    DECLINED_MARKER,
    NEEDS_INPUT_MARKER,
    REPLY_MARKER,
    SUMMARY_POSTED,
    SUMMARY_UPDATED,
    DismissalRequest,
    Disposition,
    DispositionsError,
    FinishOutcome,
    ReviewFinding,
    ReviewSnapshot,
    RoundContext,
    _latest_sova_reply_kind,
    apply_dispositions,
    build_findings,
    claim_fingerprint,
    dismiss_bot_reviews,
    dismiss_verified_reviews,
    effective_dispositions,
    fetch_pr_reviews,
    fetch_review_snapshot,
    followup_fingerprint,
    format_thread_reply,
    handoff_ref,
    head_summary_handled_refs,
    load_dispositions,
    merge_handoff,
    parse_dispositions,
    read_review_snapshot,
    reply_and_resolve,
    resolved_thread_evidence,
    stale_dispositions,
    thread_already_replied,
    unknown_refs,
    untrusted_undecided,
    verify_decisions,
)
from sova.adapters.review_threads import _is_sova_reply as is_sova_reply
from sova.cli.app import app
from sova.config.models import CIConfig, ProjectConfig
from sova.core.ownership import OPERATOR_START_ENV
from sova.git import pr_phases, required_checks
from sova.git.diff import PatchUnreadable
from sova.git.head_ci import (
    FAILING,
    NO_CHECKS,
    PASSING,
    PENDING,
    UNKNOWN,
    HeadCiState,
    classify_checks,
    confirm_head_ci,
    read_head_ci_state,
    wait_for_head_ci,
)
from sova.git.pr import CheckConclusion, CheckStatus, CICheck, UnknownCommitError
from sova.git.required_checks import RequiredChecks
from sova.ipc.handoff import DashboardHandoff, read_pr_handoff, write_handoff_file
from sova.utils.review_markers import (
    format_address_summary,
    handled_marker,
    parse_declined_closed,
    parse_handled_refs,
    parse_waiting_rows,
)
from sova.work.state import WorkItemState, build_pr_facts, resolve_next_action
from sova.work.verdict import parse_review_history
from tests.process_fakes import FakeGh, git

_HEAD = "892372e3512475e42638ffe7cab9a14d0734a2b5"
_ME = "me"  # the login SOVA writes as in these tests (github_user)
_OLD = "1111111111111111111111111111111111111111"
_EXT = "sova.adapters.external_reviews"


def _thread(
    tid: str,
    *,
    author: str = "human",
    bot: bool = False,
    review_id: int | None = None,
    path: str = "a.py",
    line: int | None = 3,
    original_line: int | None = 3,
    body: str = "fix this",
    resolved: bool = False,
    outdated: bool = False,
    last: str | None = None,
    last_author: str = _ME,
) -> dict:
    return {
        "id": tid,
        "isResolved": resolved,
        "isOutdated": outdated,
        "path": path,
        "line": line,
        "originalLine": original_line,
        "comments": {
            "nodes": [
                {
                    "body": body,
                    "url": f"https://github.com/o/r/pull/7#discussion_{tid}",
                    "author": {"login": author, "__typename": "Bot" if bot else "User"},
                    "pullRequestReview": {"databaseId": review_id} if review_id else None,
                }
            ]
        },
        "lastComment": {
            "nodes": [
                {"body": last, "author": {"login": last_author}}
                if last is not None
                else {"body": body, "author": {"login": author}}
            ]
        },
    }


def _review(rid: int, login: str, body: str = "", *, state: str = "CHANGES_REQUESTED", bot: bool = False) -> dict:
    return {"id": rid, "state": state, "body": body, "user": {"login": login, "type": "Bot" if bot else "User"}}


def _bare(ref: str) -> str:
    """A finding ref without the claim digest a review-body ref carries."""
    return ref.split("@", 1)[0]


def _snapshot(threads: list[dict], reviews: list[dict]) -> ReviewSnapshot:
    return ReviewSnapshot(
        findings=build_findings(threads, reviews, sova_login=_ME),
        threads={t["id"]: t for t in threads},
        reviews=reviews,
        sova_login=_ME,
    )


def _unreadable() -> ReviewSnapshot:
    """A snapshot whose comments could not be read in full, fresh per test (callers may mutate a snapshot)."""
    return ReviewSnapshot(findings=[], threads={}, reviews=[], unreadable="comments")


def _disp(ref: str, status: str = "fixed", *, head: str = _HEAD, reply: str = "") -> Disposition:
    return Disposition(ref=ref, status=status, checked_head=head, evidence="tests/test_x.py::test_y", reply=reply)


def _adapter() -> AsyncMock:
    adapter = AsyncMock()
    adapter.get_pr_reviews = AsyncMock(return_value=[])
    adapter.post_pr_review = AsyncMock()
    return adapter


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


class TestBuildFindings:
    def test_thread_listing_keeps_outdated_threads_with_their_original_line(self) -> None:
        threads = [
            _thread("T1", line=None, original_line=41, outdated=True),
            _thread("T2", resolved=True),
        ]
        findings = build_findings(threads, [])

        assert [f.ref for f in findings] == ["thread:T1"]
        listed = findings[0].to_dict()
        assert (listed["thread_id"], listed["path"], listed["line"], listed["original_line"]) == (
            "T1",
            "a.py",
            None,
            41,
        )
        assert listed["outdated"] is True
        assert listed["body"] == "fix this"
        assert listed["url"].endswith("#discussion_T1")

    def test_every_reviewer_is_read(self) -> None:
        """Humans, SOVA, Fullsend, CodeRabbit and an unfamiliar reviewer all yield findings; none is dropped."""
        sova_body = (
            f"<!-- sova-review: revise sha={_HEAD} -->\n### Findings\n"
            "- **[BLOCKING 6/10]** [bug] `a.py:1`: see inline comment above.\n"
            "- **[BLOCKING 5/10]** [docs] `README.md`: the install section is stale\n"
            "### What's Done Well\n- clear tests\n### Verdict\n**Revise**: one fix."
        )
        reviews = [
            _review(
                6, "xsovad06", f"<!-- sova-addressed: sha={_OLD} -->\n## Address Review: Round 1", state="COMMENTED"
            ),
            _review(1, "xsovad06", sova_body),
            _review(2, "fullsend[bot]", "- Add a test for the retry path", bot=True),
            _review(3, "coderabbitai[bot]", "**Actionable comments posted: 1**\n- walkthrough line", bot=True),
            _review(4, "someone-new", "Please reconsider the naming of the public API.", state="COMMENTED"),
            _review(5, "approver", "Looks good", state="APPROVED"),
        ]
        threads = [
            _thread("T1", author="human-dev"),
            _thread("T2", author="coderabbitai", bot=True, review_id=3, body="null check missing", path="b.py"),
        ]
        refs = [_bare(f.ref) for f in build_findings(threads, reviews)]

        assert refs == ["thread:T1", "thread:T2", "review:1", "review:2", "review:4"]

    def test_platex_summary_entry_links_to_its_inline_thread_and_a_rejected_item_is_no_claim(self) -> None:
        summary = "## Platex summary\n- Accepted: `x.py` leaks a file handle (inline)\n- Rejected: rename the module"
        reviews = [
            _review(10, "platex[bot]", summary, state="COMMENTED", bot=True),
            _review(11, "platex[bot]", bot=True),
        ]
        threads = [_thread("T1", author="platex", bot=True, review_id=11, path="x.py", body="leaks a file handle")]

        findings = build_findings(threads, reviews)

        # The inline item, its summary entry (the same claim, linked by file and wording), and no rejected item.
        assert [(_bare(f.ref), f.review_id, f.duplicate_of) for f in findings] == [
            ("thread:T1", 11, ""),
            ("review:10#1", 10, "thread:T1"),
        ]

    def test_a_summary_entry_matching_two_threads_stays_unlinked(self) -> None:
        summary = "- `x.py` leaks a file handle\n- `y.py` is slow"
        threads = [
            _thread(f"T{i}", author="platex", bot=True, review_id=11, path="x.py", line=i, body="leaks a file handle")
            for i in (1, 2)
        ]
        findings = build_findings(threads, [_review(10, "platex[bot]", summary, state="COMMENTED", bot=True)])

        assert [f.duplicate_of for f in findings if f.kind == "summary"] == ["", ""]

    @pytest.mark.parametrize(
        "body",
        [
            "Found 3 issues, see inline comments.",
            "I left a few inline comments on the retry path.",
            "Summary of changes:",
            "- a.py: see inline comment above.",
        ],
    )
    def test_a_body_that_only_points_at_inline_comments_is_no_claim(self, body: str) -> None:
        reviews = [_review(20, "fullsend[bot]", body, bot=True)]
        assert build_findings([], reviews) == []

    def test_a_short_body_with_its_own_claim_is_kept(self) -> None:
        reviews = [_review(20, "fullsend[bot]", "Consider making this helper inline.", bot=True)]
        assert [f.body for f in build_findings([], reviews)] == ["Consider making this helper inline."]

    def test_claims_an_earlier_summary_verified_retire_unless_their_review_is_still_active(self) -> None:
        reviews = [
            _review(1, "human", "- Rename the helper", state="COMMENTED"),
            _review(2, "fullsend[bot]", "- Add a test for the retry path", bot=True),
            _review(4, "human", "- Document the flag", state="COMMENTED"),
        ]
        refs = [f.ref for f in build_findings([], reviews, sova_login=_ME)]
        summary = format_address_summary([], head_sha=_OLD, handled_refs=refs[:2])
        reviews.append(_review(3, _ME, summary, state="COMMENTED"))

        snapshot_refs = [_bare(f.ref) for f in build_findings([], reviews, head_sha=_HEAD, sova_login=_ME)]

        # review:1 was verified; review:2 is a still-active request; review:4 was never verified.
        assert snapshot_refs == ["review:2", "review:4"]

    def test_a_needs_input_claim_stays_listed_in_the_next_round(self) -> None:
        """A human COMMENTED request the round answered with needs_input (or left unprocessed) is not retired."""
        reviews = [_review(1, "human", "- Should this be configurable?", state="COMMENTED")]
        summary = format_address_summary(
            [{"description": "human: Should this be configurable?", "action": "Needs input (open)."}], head_sha=_OLD
        )
        reviews.append(_review(3, _ME, summary, state="COMMENTED"))

        assert [_bare(f.ref) for f in build_findings([], reviews, head_sha=_HEAD, sova_login=_ME)] == ["review:1"]

    def test_a_summary_marker_another_login_pasted_retires_nothing_and_hides_nothing(self) -> None:
        reviews = [_review(1, "human", "- Rename the helper", state="COMMENTED")]
        ref = build_findings([], reviews, sova_login=_ME)[0].ref
        pasted = f"<!-- sova-addressed: sha={_OLD} -->\n\n- Also drop the cache\n\n<!-- sova-handled: {ref} -->"
        reviews.append(_review(3, "someone", pasted, state="COMMENTED"))

        bodies = [f.body for f in build_findings([], reviews, head_sha=_HEAD, sova_login=_ME)]

        assert bodies == ["Rename the helper", "Also drop the cache"]

    def test_a_claim_starting_with_the_word_rejected_is_kept(self) -> None:
        body = "- Rejected tokens are logged in plaintext\n- Rejected: rename the module"
        findings = build_findings([], [_review(10, "platex[bot]", body, state="COMMENTED", bot=True)])

        assert [f.body for f in findings] == ["Rejected tokens are logged in plaintext"]

    def test_this_heads_own_summary_retires_nothing(self) -> None:
        """A rerun on the head finds its own summary; the claims it disposed stay known for the retry."""
        reviews = [
            _review(1, "human", "- Rename the helper", state="COMMENTED"),
            _review(3, "me", f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED"),
        ]
        assert [_bare(f.ref) for f in build_findings([], reviews, head_sha=_HEAD)] == ["review:1"]

    def test_repeated_claim_is_marked_and_a_near_match_stays_visible(self) -> None:
        threads = [
            _thread("T1", review_id=1, body="Missing null check here."),
            _thread("T2", review_id=2, body="missing  NULL check here"),
            _thread("T3", review_id=2, body="Missing null check here.", path="other.py"),
        ]
        dup = {f.ref: f.duplicate_of for f in build_findings(threads, [])}

        assert dup == {"thread:T1": "", "thread:T2": "thread:T1", "thread:T3": ""}


# ---------------------------------------------------------------------------
# Dispositions file
# ---------------------------------------------------------------------------


class TestDispositions:
    def _doc(self, **entry: object) -> dict:
        base = {"ref": "thread:T1", "status": "fixed", "checked_head": _HEAD, "evidence": "commit abc"}
        return {"pr": 7, "dispositions": [{**base, **entry}]}

    def test_valid_document(self) -> None:
        [d] = parse_dispositions(self._doc(reply="Guarded."), pr_number=7)
        assert (d.ref, d.status, d.checked_head, d.reply, d.verified) == ("thread:T1", "fixed", _HEAD, "Guarded.", True)

    @pytest.mark.parametrize(
        "doc",
        [
            [],
            {"pr": 8, "dispositions": []},
            {"pr": 7, "dispositions": {}},
            {"pr": 7, "dispositions": ["x"]},
            {"pr": 7, "dispositions": [{"status": "fixed", "checked_head": _HEAD, "evidence": "e"}]},
            {"pr": 7, "dispositions": [{"ref": "r", "status": "done", "checked_head": _HEAD, "evidence": "e"}]},
            {"pr": 7, "dispositions": [{"ref": "r", "status": "fixed", "checked_head": "HEAD", "evidence": "e"}]},
            {"pr": 7, "dispositions": [{"ref": "r", "status": "fixed", "checked_head": _HEAD, "evidence": " "}]},
            {"pr": 7, "dispositions": [{"ref": "r", "status": "fixed", "checked_head": _HEAD, "evidence": "e"}] * 2},
        ],
    )
    def test_malformed_document_is_rejected(self, doc: object) -> None:
        with pytest.raises(DispositionsError):
            parse_dispositions(doc, pr_number=7)

    @pytest.mark.parametrize("content", [b"\xff\xfe not utf-8", b"{not json"])
    def test_unreadable_file_is_a_dispositions_error(self, tmp_path: Path, content: bytes) -> None:
        path = tmp_path / "d.json"
        path.write_bytes(content)
        with pytest.raises(DispositionsError):
            load_dispositions(path, pr_number=7)

    def test_missing_file_is_a_dispositions_error(self, tmp_path: Path) -> None:
        with pytest.raises(DispositionsError):
            load_dispositions(tmp_path / "absent.json", pr_number=7)

    @pytest.mark.parametrize("reply", ["", "  ", "<!-- note -->"])
    def test_needs_input_without_a_question_is_rejected(self, reply: str) -> None:
        doc = self._doc(status="needs_input", reply=reply)
        with pytest.raises(DispositionsError, match="must state the question"):
            parse_dispositions(doc, pr_number=7)

    def test_stale_decisions_are_named(self) -> None:
        stale = stale_dispositions([_disp("thread:T1", head=_HEAD[:7]), _disp("thread:T2", head=_OLD)], _HEAD)
        assert stale == ["thread:T2"]


# ---------------------------------------------------------------------------
# Phase 1: replies, resolutions, summary
# ---------------------------------------------------------------------------


async def _apply(
    snapshot: ReviewSnapshot,
    dispositions: list[Disposition],
    *,
    adapter: AsyncMock | None = None,
    reply: AsyncMock | None = None,
    resolve: AsyncMock | None = None,
    unresolve: AsyncMock | None = None,
    ci: HeadCiState | None = None,
    allow_dismiss: tuple[int, ...] = (),
    still_passing: AsyncMock | None = None,
    amend_round: bool = False,
    **extra: object,
):
    ci = ci or HeadCiState(FAILING, failing=("lint",))
    adapter = adapter or _adapter()
    reply = reply or AsyncMock(return_value=True)
    resolve = resolve or AsyncMock(return_value=True)
    with (
        patch(f"{_EXT}.reply_to_review_thread", new=reply),
        patch(f"{_EXT}.resolve_review_thread", new=resolve),
        patch(f"{_EXT}.unresolve_review_thread", new=unresolve or AsyncMock(return_value=True)),
        patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
        patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=MagicMock(success=True))) as run,
    ):
        outcome = await apply_dispositions(
            adapter=adapter,
            repo="o/r",
            pr_number=7,
            github_user="me",
            head_sha=_HEAD,
            snapshot=snapshot,
            dispositions=dispositions,
            ci_line=ci.describe(_HEAD),
            ci=ci.to_dict(),
            dismissal=DismissalRequest(allow=allow_dismiss, ci_passing=ci.passing, still_passing=still_passing),
            round_ctx=RoundContext(amend_round=amend_round, **extra),
        )
    return outcome, adapter, reply, resolve, run


class TestApplyDispositions:
    async def test_verified_threads_get_one_reply_and_resolve_even_with_red_ci(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py")], [])
        outcome, adapter, reply, resolve, _ = await _apply(
            snapshot, [_disp("thread:T1", reply="Guarded the None case."), _disp("thread:T2", "already_fixed")]
        )

        assert outcome.ok
        assert [c.args[0] for c in resolve.await_args_list] == ["T1", "T2"]
        bodies = [c.args[1] for c in reply.await_args_list]
        assert bodies[0] == f"Addressed in `{_HEAD[:7]}`. Guarded the None case.\n\n{REPLY_MARKER}"
        assert bodies[1].startswith(f"Already fixed at `{_HEAD[:7]}`.")
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert body.splitlines()[0] == f"<!-- sova-addressed: sha={_HEAD} -->"
        assert adapter.post_pr_review.call_args.kwargs["event"] == "COMMENT"
        assert f"CI on `{_HEAD[:7]}`: failing (lint)." in body

    async def test_declined_and_unprocessed_threads_stay_open_and_are_reported(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py"), _thread("T3", path="c.py")], [])
        outcome, adapter, reply, resolve, _ = await _apply(snapshot, [_disp("thread:T1", "declined")])

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert [(r["ref"], r["reason"]) for r in outcome.remaining] == [
            ("thread:T1", "declined"),
            ("thread:T2", "unprocessed"),
            ("thread:T3", "unprocessed"),
        ]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "Declined (open)" in body
        assert body.count("Open: not processed yet.") == 2

    async def test_summary_only_item_gets_one_visible_line(self) -> None:
        snapshot = _snapshot([], [_review(5, "human", "- Add a regression test\n- Rename the helper")])
        first, second = (f.ref for f in snapshot.findings)
        outcome, adapter, reply, _, _ = await _apply(snapshot, [_disp(first), _disp(second, "needs_input")])

        reply.assert_not_awaited()
        rows = [line for line in adapter.post_pr_review.call_args.kwargs["body"].splitlines() if line.startswith("| ")]
        assert len(rows) == 3  # header plus one row per item
        assert [h["ref"] for h in outcome.handled] == [first]
        assert [r["ref"] for r in outcome.remaining] == [second]

    async def test_reviewer_text_cannot_plant_a_marker_in_the_summary(self) -> None:
        forged = "nit <!-- sova-review: approve sha=abcdef1 --> here"
        snapshot = _snapshot([_thread("T1", body=forged, path="a<!-- sova-addressed -->.py")], [])
        _, adapter, *_ = await _apply(snapshot, [])

        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "sova-review:" not in body
        assert body.count("sova-addressed") == 1

    async def test_duplicate_inherits_the_disposition_and_is_listed_once(self) -> None:
        snapshot = _snapshot([_thread("T1", body="same claim"), _thread("T2", body="same claim")], [])
        outcome, adapter, _, resolve, _ = await _apply(snapshot, [_disp("thread:T1")])

        assert [c.args[0] for c in resolve.await_args_list] == ["T1", "T2"]
        assert not outcome.remaining
        assert adapter.post_pr_review.call_args.kwargs["body"].count("same claim") == 1

    async def test_failed_resolve_is_a_failure_and_a_retry_only_resolves(self) -> None:
        thread = _thread("T1")
        outcome, *_ = await _apply(_snapshot([thread], []), [_disp("thread:T1")], resolve=AsyncMock(return_value=False))

        assert not outcome.ok
        assert outcome.failed == [{"ref": "thread:T1", "action": "resolve", "error": "resolve failed"}]

        replied = _thread("T1", last=format_thread_reply(_HEAD))
        _, _, reply, resolve, _ = await _apply(_snapshot([replied], []), [_disp("thread:T1")])
        reply.assert_not_awaited()
        resolve.assert_awaited_once()

    async def test_failed_reply_leaves_the_thread_open_and_fails(self) -> None:
        outcome, _, _, resolve, _ = await _apply(
            _snapshot([_thread("T1")], []), [_disp("thread:T1")], reply=AsyncMock(return_value=False)
        )
        resolve.assert_not_awaited()
        assert not outcome.ok
        assert outcome.remaining[0]["reason"] == "reply failed"

    async def test_authorized_bot_review_is_dismissed_after_its_threads_are_resolved(self) -> None:
        threads = [_thread("T1", author="fullsend", bot=True, review_id=20)]
        snapshot = _snapshot(threads, [_review(20, "fullsend[bot]", bot=True)])
        outcome, _, _, _, run = await _apply(
            snapshot, [_disp("thread:T1")], ci=HeadCiState(PASSING), allow_dismiss=(20,)
        )

        assert outcome.dismissed == [20]
        assert "repos/o/r/pulls/7/reviews/20/dismissals" in run.await_args.args

    async def test_a_failed_resolve_keeps_the_authorized_review(self) -> None:
        threads = [_thread("T1", author="fullsend", bot=True, review_id=20)]
        snapshot = _snapshot(threads, [_review(20, "fullsend[bot]", bot=True)])
        outcome, _, _, _, run = await _apply(
            snapshot,
            [_disp("thread:T1")],
            resolve=AsyncMock(return_value=False),
            ci=HeadCiState(PASSING),
            allow_dismiss=(20,),
        )

        run.assert_not_awaited()
        assert outcome.kept_reviews == [{"review_id": 20, "reason": "unverified findings", "refs": ["thread:T1"]}]

    @pytest.mark.parametrize(("still", "dismissed"), [(True, [20]), (False, [])])
    async def test_ci_is_confirmed_after_the_writes_and_before_the_dismissal(
        self, still: bool, dismissed: list[int]
    ) -> None:
        threads = [_thread("T1", author="fullsend", bot=True, review_id=20)]
        snapshot = _snapshot(threads, [_review(20, "fullsend[bot]", bot=True)])
        still_passing = AsyncMock(return_value=still)
        outcome, _, _, _, run = await _apply(
            snapshot,
            [_disp("thread:T1")],
            ci=HeadCiState(PASSING),
            allow_dismiss=(20,),
            still_passing=still_passing,
        )

        still_passing.assert_awaited_once()
        assert outcome.dismissed == dismissed
        assert run.await_count == len(dismissed)

    async def test_a_failed_dismissal_is_a_failed_write(self) -> None:
        threads = [_thread("T1", author="fullsend", bot=True, review_id=20)]
        snapshot = _snapshot(threads, [_review(20, "fullsend[bot]", bot=True)])
        with (
            patch(f"{_EXT}.reply_to_review_thread", new=AsyncMock(return_value=True)),
            patch(f"{_EXT}.resolve_review_thread", new=AsyncMock(return_value=True)),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result(False, stderr="HTTP 403"))),
        ):
            outcome = await apply_dispositions(
                adapter=_adapter(),
                repo="o/r",
                pr_number=7,
                github_user="",
                head_sha=_HEAD,
                snapshot=snapshot,
                dispositions=[_disp("thread:T1", "already_fixed")],
                ci_line="",
                ci={},
                dismissal=DismissalRequest(allow=(20,), ci_passing=True),
            )

        assert not outcome.ok
        assert outcome.failed == [{"ref": "review:20", "action": "dismiss", "error": "dismiss failed"}]

    async def test_rerun_of_the_same_call_updates_the_summary_instead_of_posting_a_second(self) -> None:
        dispositions = [_disp("thread:T1")]
        earlier = _review(9, "me", f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED")
        adapter = _adapter()
        resolved = _thread("T1", resolved=True, last=format_thread_reply(_HEAD))
        outcome, _, reply, _, run = await _apply(_snapshot([resolved], [earlier]), dispositions, adapter=adapter)

        assert outcome.summary == SUMMARY_UPDATED
        adapter.post_pr_review.assert_not_awaited()
        reply.assert_not_awaited()  # its SOVA reply is already the thread's last word
        assert outcome.handled[0]["note"] == "thread already resolved"
        args = run.await_args.args
        assert args[:5] == ("gh", "api", "-X", "PUT", "repos/o/r/pulls/7/reviews/9")
        body = args[6].removeprefix("body=")
        assert body.startswith(f"<!-- sova-addressed: sha={_HEAD} -->")
        assert "## Address Review: Round 1" in body
        assert f"Fixed in {_HEAD[:7]}." in body

    async def test_a_rerun_with_added_dispositions_writes_threads_but_posts_no_second_marker(self) -> None:
        """One summary, and one counted round, per verified head, whatever the rerun's dispositions."""
        earlier = _review(9, "me", f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED")
        adapter = _adapter()
        resolved = _thread("T1", resolved=True, last=format_thread_reply(_HEAD))
        snapshot = _snapshot([resolved, _thread("T2", path="b.py")], [earlier])
        outcome, _, _, resolve, _ = await _apply(snapshot, [_disp("thread:T1"), _disp("thread:T2")], adapter=adapter)

        assert outcome.summary == SUMMARY_UPDATED
        adapter.post_pr_review.assert_not_awaited()
        assert [c.args[0] for c in resolve.await_args_list] == ["T2"]
        assert {h["ref"] for h in outcome.handled} == {"thread:T1", "thread:T2"}

    async def test_summary_only_dispositions_added_on_a_rerun_become_visible(self) -> None:
        """A rerun on the same head rewrites the summary, so a later summary-only disposition gets its row."""
        claim = _review(20, "fullsend[bot]", "- Add a test for the retry path", bot=True, state="COMMENTED")
        earlier = _review(9, "me", f"<!-- sova-addressed: sha={_HEAD} -->\n| 1 | old row | Open |", state="COMMENTED")
        snapshot = _snapshot([], [claim, earlier])
        ref = snapshot.findings[0].ref
        outcome, *_, run = await _apply(snapshot, [_disp(ref)])

        assert outcome.summary == SUMMARY_UPDATED
        body = run.await_args.args[6]
        assert "Add a test for the retry path" in body
        assert f"Fixed in {_HEAD[:7]}." in body
        assert f"<!-- sova-handled: {ref} -->" in body

    async def test_amend_round_moves_the_rounds_summary_to_the_new_head(self) -> None:
        """After a CI fix pushed a new head, phase 1 rewrites this round's summary rather than adding a marker."""
        round_one = _review(8, "me", f"<!-- sova-addressed: sha={_OLD} -->", state="COMMENTED")
        this_round = _review(9, "me", f"<!-- sova-addressed: sha={'2' * 40} -->", state="COMMENTED")
        adapter = _adapter()
        snapshot = _snapshot([_thread("T1")], [round_one, this_round])
        outcome, _, reply, _, run = await _apply(snapshot, [_disp("thread:T1")], adapter=adapter, amend_round=True)

        assert outcome.summary == SUMMARY_UPDATED
        adapter.post_pr_review.assert_not_awaited()
        reply.assert_awaited_once()
        args = run.await_args.args
        assert args[4] == "repos/o/r/pulls/7/reviews/9"
        assert args[6].removeprefix("body=").startswith(f"<!-- sova-addressed: sha={_HEAD} -->")
        assert "## Address Review: Round 2" in args[6]

    async def test_amend_round_never_rewrites_the_pre_push_reviews_summary(self) -> None:
        """The round's own post failed: it is posted now, and the commit the first review compares against stays."""
        markers = f"<!-- sova-addressed: sha={_OLD} -->\n<!-- sova-pre-push-review: run=7 sha={'3' * 40} -->"
        adapter = _adapter()
        snapshot = _snapshot([_thread("T1")], [_review(8, "me", markers, state="COMMENTED")])
        outcome, *_, run = await _apply(snapshot, [_disp("thread:T1")], adapter=adapter, amend_round=True)

        assert outcome.summary == SUMMARY_POSTED
        adapter.post_pr_review.assert_awaited_once()
        run.assert_not_awaited()

    async def test_a_declined_decision_on_a_thread_a_person_resolved_is_remaining_work(self) -> None:
        snapshot = _snapshot([_thread("T1", resolved=True)], [])
        outcome, _, reply, resolve, _ = await _apply(snapshot, [_disp("thread:T1", "declined", reply="Out of scope.")])

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert outcome.handled == []
        assert [(r["ref"], r["reason"]) for r in outcome.remaining] == [("thread:T1", "declined")]

    async def test_a_raised_reply_error_fails_that_thread_and_the_rest_go_on(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py")], [])
        reply = AsyncMock(side_effect=[RuntimeError("gh exploded"), True])
        outcome, adapter, _, resolve, _ = await _apply(snapshot, [_disp("thread:T1"), _disp("thread:T2")], reply=reply)

        assert not outcome.ok
        assert outcome.failed == [{"ref": "thread:T1", "action": "reply", "error": "reply failed"}]
        assert [c.args[0] for c in resolve.await_args_list] == ["T2"]
        adapter.post_pr_review.assert_awaited_once()

    async def test_a_declined_row_shows_the_reply_note_not_the_evidence(self) -> None:
        snapshot = _snapshot([], [_review(5, "human", "- Rename the helper")])
        ref = snapshot.findings[0].ref
        declined = Disposition(ref, "declined", _HEAD, evidence="private reasoning", reply="Out of scope.")
        _, adapter, reply, *_ = await _apply(snapshot, [declined])

        # A summary-only claim gets its decision in the summary, never a reply.
        reply.assert_not_awaited()
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "Declined (open): Out of scope." in body
        assert "private reasoning" not in body

    async def test_reviewer_text_is_a_short_inert_excerpt(self) -> None:
        text = "@org/team see [here](https://x.io) ![i](https://x.io/i.png) <img src=x> `code` | cell " + "z" * 300
        snapshot = _snapshot([_thread("T1", author="stranger", body=text)], [])
        _, adapter, *_ = await _apply(snapshot, [])

        row = next(line for line in adapter.post_pr_review.call_args.kwargs["body"].splitlines() if "stranger" in line)
        assert "@org" not in row
        assert "@\u200borg" in row
        assert "](" not in row.replace("\\]", "")
        assert "<img" not in row
        assert "&lt;img" in row
        assert "\\`code\\`" in row
        assert row.count(" | ") == 2  # the table's own separators only
        assert "\\| cell" in row
        assert "z" * 130 not in row

    async def test_round_number_counts_the_markers_in_the_snapshot_reviews(self) -> None:
        """The snapshot read every review page, so the adapter (whose failed read returns []) is not asked."""
        earlier = _review(9, "me", f"<!-- sova-addressed: sha={_OLD} -->", state="COMMENTED")
        adapter = _adapter()
        await _apply(_snapshot([_thread("T1")], [earlier]), [_disp("thread:T1")], adapter=adapter)

        adapter.get_pr_reviews.assert_not_awaited()
        assert "## Address Review: Round 2" in adapter.post_pr_review.call_args.kwargs["body"]


# ---------------------------------------------------------------------------
# Dismissal
# ---------------------------------------------------------------------------


class TestDismissal:
    def _fullsend(self) -> ReviewSnapshot:
        threads = [_thread(f"T{i}", author="fullsend", bot=True, review_id=20, path=f"f{i}.py") for i in (1, 2, 3)]
        review = _review(20, "fullsend[bot]", "- Add a test for the retry path", bot=True)
        return _snapshot(threads, [review])

    async def _dismiss(self, snapshot: ReviewSnapshot, verified: set[str], *, ci_passing: bool = True, allow=(20,)):
        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch(
                "sova.adapters.review_threads.run", new=AsyncMock(return_value=MagicMock(success=True, stderr=""))
            ) as run,
        ):
            outcome = await dismiss_bot_reviews(
                "o/r",
                7,
                reviews=snapshot.reviews,
                findings=snapshot.findings,
                verified_refs=verified,
                ci_passing=ci_passing,
                authorized=lambda review_id: review_id in allow,
            )
        return outcome, run

    async def test_fullsend_review_stays_active_while_its_summary_only_request_is_open(self) -> None:
        snapshot = self._fullsend()
        outcome, run = await self._dismiss(snapshot, {"thread:T1", "thread:T2", "thread:T3"})

        run.assert_not_awaited()
        summary_ref = snapshot.findings[-1].ref
        assert _bare(summary_ref) == "review:20"
        assert outcome.kept == [{"review_id": 20, "reason": "unverified findings", "refs": [summary_ref]}]

    async def test_dismissed_once_every_finding_is_verified_on_passing_ci(self) -> None:
        snapshot = self._fullsend()
        outcome, run = await self._dismiss(snapshot, {f.ref for f in snapshot.findings})

        assert outcome.dismissed == [20]
        assert "repos/o/r/pulls/7/reviews/20/dismissals" in run.call_args.args

    @pytest.mark.parametrize(
        ("ci_passing", "allow"),
        [(False, (20,)), (True, ())],
    )
    async def test_needs_passing_ci_and_authorization(self, ci_passing: bool, allow: tuple[int, ...]) -> None:
        snapshot = self._fullsend()
        verified = {f.ref for f in snapshot.findings}
        outcome, run = await self._dismiss(snapshot, verified, ci_passing=ci_passing, allow=allow)

        run.assert_not_awaited()
        assert outcome.dismissed == []

    async def test_human_formal_review_is_never_dismissed(self) -> None:
        snapshot = _snapshot([], [_review(30, "human-reviewer", "")])
        outcome, run = await self._dismiss(snapshot, set(), allow=(30,))

        run.assert_not_awaited()
        assert outcome.kept == [{"review_id": 30, "reason": "human review: left to its author"}]


# ---------------------------------------------------------------------------
# Head-bound CI state
# ---------------------------------------------------------------------------


def _check(name: str, status: CheckStatus, conclusion: CheckConclusion | None = None) -> CICheck:
    return CICheck(name=name, status=status, conclusion=conclusion, details_url="")


def _passed(name: str, *, run: int = 0, ago: float = 3600) -> CICheck:
    """A check of workflow run *run* that passed *ago* seconds before ``_NOW``."""
    url = f"https://github.com/o/r/actions/runs/{run}/job/1" if run else ""
    finished = datetime.fromtimestamp(_NOW - ago, UTC).isoformat()
    return CICheck(name, CheckStatus.COMPLETED, CheckConclusion.SUCCESS, url, completed_at=finished)


_NOW = 1_800_000_000.0
_LABELED_AT = "2027-01-01T00:00:00Z"
_OWED = "a workflow run after the label full-ci"
_SKIPPED = _check("docs", CheckStatus.COMPLETED, CheckConclusion.SKIPPED)
_RUNNING = _check("e2e", CheckStatus.IN_PROGRESS)
_FAILED = _check("lint", CheckStatus.COMPLETED, CheckConclusion.FAILURE)


def _required(label: str = "") -> RequiredChecks:
    return RequiredChecks(7, repo="o/r", ci=CIConfig(full_suite_label=label), clock=lambda: _NOW)


@pytest.fixture
def base_requires(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[str]]:
    """Script what gh says about PR #7: rulesets require *names* on its base, and classic protection *classic*.

    Returns the lookups made, of which *fail* is broken once. A later call replaces the script.
    """

    def script(
        *names: str,
        classic: object = (),
        base: str = "main",
        labels: tuple[str, ...] = (),
        going: tuple[int, ...] = (),
        fail: str = "",
    ) -> list[str]:
        lookups: list[str] = []
        rule = {
            "type": "required_status_checks",
            "parameters": {"required_status_checks": [{"context": name} for name in names]},
        }
        answers = {
            "pr view": {"baseRefName": base, "labels": [{"name": label} for label in labels]},
            "rules": [rule] if names else [],
            "branch": {"protection": {"required_status_checks": {"contexts": classic}}},
            "pr checks": [],
            # A labelled head has at least its push run, from before the label.
            "run list": [{"databaseId": run, "status": "in_progress"} for run in going or ((1,) if labels else ())],
            "events": [{"event": "labeled", "label": {"name": label}, "created_at": _LABELED_AT} for label in labels],
        }

        async def run_gh(*args: str, **_kwargs: object) -> tuple[bool, str, str]:
            lookup = " ".join(args[:2])
            if args[0] == "api":
                lookup = "branch" if args[1] == f"repos/o/r/branches/{base}" else "rules"
                lookup = "events" if "/events?" in args[1] else lookup
            lookups.append(lookup)
            # A broken lookup fails once, then answers.
            if lookup == fail and lookups.count(lookup) == 1:
                return False, "", "HTTP 502: Bad Gateway"
            return True, json.dumps(answers[lookup]), ""

        monkeypatch.setattr(required_checks, "run_gh", run_gh)
        monkeypatch.setattr(pr_phases, "run_gh", run_gh)
        return lookups

    return script


class TestHeadCi:
    @pytest.mark.parametrize(
        ("checks", "required", "state", "pending"),
        [
            (None, [], UNKNOWN, ()),
            ([], [], PENDING, ()),
            ([_passed("test")], [], PASSING, ()),
            ([_SKIPPED], [], PENDING, ()),
            ([_SKIPPED, _passed("test")], [], PASSING, ()),
            ([_FAILED, _RUNNING], [], FAILING, ("e2e",)),
            ([_check("test", CheckStatus.COMPLETED, CheckConclusion.CANCELLED)], [], FAILING, ()),
            ([_SKIPPED], ["docs"], PASSING, ()),
            ([_SKIPPED], ["e2e"], PENDING, ("e2e",)),
            ([_passed("lint"), _RUNNING], ["lint", "test"], PENDING, ("e2e", "test")),
            ([_FAILED], ["e2e"], FAILING, ()),
            ([_passed("test")], None, UNKNOWN, ()),
            ([_FAILED], None, FAILING, ()),
        ],
    )
    def test_classify(
        self, checks: list[CICheck] | None, required: list[str] | None, state: str, pending: tuple[str, ...]
    ) -> None:
        found = classify_checks(checks, required)
        assert (found.state, found.pending) == (state, pending)

    async def test_green_head_returns_at_once(self) -> None:
        sleep = AsyncMock()
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PASSING))):
            state = await wait_for_head_ci(_HEAD, _required(), sleep=sleep)
        assert state.passing
        sleep.assert_not_awaited()

    async def test_pending_after_the_timeout_names_the_checks(self) -> None:
        pending = HeadCiState(PENDING, pending=("test",))
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=pending)) as read:
            state = await wait_for_head_ci(_HEAD, _required(), wait_seconds=0.05, interval=0.01)
        assert state.pending == ("test",)
        assert read.await_count >= 2


class TestHeadCiRequiredChecks:
    """Checks register one by one after a push: the base branch says which ones a pass must have (issue #1777)."""

    @staticmethod
    def _reads(*reads: list[CICheck]):
        return patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(side_effect=reads))

    async def test_a_wait_outlasts_a_window_that_shows_only_skipped_checks(self, base_requires) -> None:
        lookups = base_requires("e2e")
        window = [[_SKIPPED]] * 8  # past the reads after which a branch that requires nothing has no checks
        with self._reads(*window, [_SKIPPED, _RUNNING], [_SKIPPED, _passed("e2e")]) as read:
            state = await wait_for_head_ci(_HEAD, _required(), interval=60, sleep=AsyncMock())

        assert state.passing
        assert read.await_count == 10
        assert lookups.count("rules") == 1

    async def test_only_skipped_checks_and_none_required_ends_as_no_checks(self, base_requires) -> None:
        base_requires()
        with self._reads(*[[_SKIPPED]] * 6) as read:
            state = await wait_for_head_ci(_HEAD, _required(), interval=60, sleep=AsyncMock())

        assert state.state == NO_CHECKS
        assert read.await_count == 6

    async def test_a_required_check_that_never_registers_is_named_when_the_wait_ends(self, base_requires) -> None:
        base_requires("e2e")
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_passed("lint")])):
            state = await wait_for_head_ci(_HEAD, _required(), interval=0.01, wait_seconds=0.05)

        assert (state.state, state.pending) == (PENDING, ("e2e",))

    @pytest.mark.parametrize(
        ("rulesets", "classic", "checks", "state", "pending"),
        [
            pytest.param((), ("e2e",), [_passed("lint")], PENDING, ("e2e",), id="classic-only"),
            pytest.param(("lint",), ("e2e",), [_passed("lint")], PENDING, ("e2e",), id="beside-a-ruleset"),
            pytest.param((), ("lint",), [_passed("lint")], PASSING, (), id="registered"),
            pytest.param((), ("lint",), [_passed("lint"), _RUNNING], PENDING, ("e2e",), id="every-check-still-counts"),
        ],
    )
    async def test_classic_protection_names_what_must_register(
        self, base_requires, rulesets, classic, checks, state: str, pending: tuple[str, ...]
    ) -> None:
        base_requires(*rulesets, classic=classic)
        with self._reads(checks):
            found = await read_head_ci_state(_HEAD, _required())

        assert (found.state, found.pending) == (state, pending)

    async def test_an_unexpected_classic_protection_answer_is_unknown(self, base_requires) -> None:
        base_requires(classic=None)
        with self._reads([_passed("lint")]):
            assert (await read_head_ci_state(_HEAD, _required())).state == UNKNOWN

    async def test_a_classic_protection_answer_that_is_not_json_is_an_error(self, monkeypatch) -> None:
        monkeypatch.setattr(required_checks, "run_gh", AsyncMock(return_value=(True, "<html>", "")))
        with pytest.raises(required_checks.PhaseError, match="Unable to parse the branch protection of main"):
            await required_checks.classic_required_names("o/r", "main", env=None)

    @pytest.mark.parametrize("lookup", ["pr view", "rules", "pr checks", "branch"])
    async def test_an_unreadable_requirement_is_unknown_and_read_again(self, base_requires, lookup: str) -> None:
        lookups = base_requires("lint", fail=lookup)
        required = _required()
        with self._reads(*[[_passed("lint")]] * 3):
            states = [(await read_head_ci_state(_HEAD, required)).state for _ in range(3)]

        assert states == [UNKNOWN, PASSING, PASSING]
        assert lookups.count(lookup) == 2

    async def test_a_pr_without_a_readable_base_is_unknown(self, base_requires) -> None:
        base_requires(base="")
        with self._reads([_passed("lint")]):
            assert (await read_head_ci_state(_HEAD, _required())).state == UNKNOWN


class TestHeadCiFullSuiteLabel:
    """With ``ci.full_suite_label`` a push is judged as `sova pr wait-ci --push-checks` judges it."""

    @pytest.mark.parametrize(
        ("checks", "labels", "state", "pending"),
        [
            pytest.param([_passed("lint", ago=600)], (), PASSING, (), id="only-the-suite-is-missing"),
            pytest.param([_passed("lint", ago=5)], (), PENDING, ("e2e",), id="it-may-still-register"),
            pytest.param([_passed("lint", ago=600)], ("Full-CI",), PENDING, (_OWED, "e2e"), id="label-on"),
            pytest.param([_passed("smoke", ago=5)], (), PENDING, ("e2e", "lint"), id="no-required-check-yet"),
            pytest.param([_passed("smoke", ago=600)], (), PASSING, (), id="every-required-check-is-the-suite's"),
            pytest.param([replace(_SKIPPED, completed_at=_passed("x").completed_at)], (), PENDING, (), id="skipped"),
            pytest.param([_passed("lint", run=10)], (), PENDING, ("workflow run 10",), id="run-still-going"),
        ],
    )
    async def test_one_read(self, base_requires, checks, labels, state: str, pending: tuple[str, ...]) -> None:
        base_requires("lint", "e2e", labels=labels, going=(10,))
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
            found = await read_head_ci_state(_HEAD, _required("full-ci"))

        assert (found.state, found.pending) == (state, pending)

    async def test_a_label_added_during_the_wait_makes_every_required_check_due(self, base_requires) -> None:
        required = _required("full-ci")
        checks = patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_passed("lint")]))
        base_requires("lint", "e2e")
        with checks:
            assert (await read_head_ci_state(_HEAD, required)).state == PASSING
            lookups = base_requires("lint", "e2e", labels=("Full-CI",), fail="pr view")
            states = [await read_head_ci_state(_HEAD, required) for _ in range(3)]

        assert [(state.state, state.pending) for state in states] == [(UNKNOWN, ()), *[(PENDING, (_OWED, "e2e"))] * 2]
        # The base's rules are kept, and no label is read once it is on.
        assert [lookup for lookup in lookups if lookup in ("pr view", "rules")] == ["pr view", "pr view"]

    async def test_names_that_were_not_looked_up_are_an_error(self) -> None:
        required = _required()
        with pytest.raises(required_checks.PhaseError, match="PR #7 were not looked up"):
            required.weigh([])

    async def test_a_check_without_a_completion_time_begins_its_pass_when_first_seen(self, base_requires) -> None:
        base_requires("lint", "e2e")
        undated = replace(_passed("lint"), completed_at="")
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[undated])):
            found = await read_head_ci_state(_HEAD, _required("full-ci"))

        assert (found.state, found.pending) == (PENDING, ("e2e",))

    async def test_a_check_that_finishes_later_moves_the_start_of_the_pass(self, base_requires) -> None:
        """A wait and a fresh read agree, though the later check leaves the registered required ones unchanged."""
        base_requires("lint", "e2e")
        now = _NOW
        lint = _passed("lint", ago=10)
        scan = _passed("scan", ago=-55)
        waiting = RequiredChecks(7, repo="o/r", ci=CIConfig(full_suite_label="full-ci"), clock=lambda: now)
        states = []
        for seconds, checks in ((0, [lint]), (120, [lint, scan]), (180, [lint, scan])):
            now = _NOW + seconds
            fresh = replace(waiting)
            with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
                states.append([(await read_head_ci_state(_HEAD, required)).state for required in (waiting, fresh)])

        assert states == [[PENDING] * 2, [PENDING] * 2, [PASSING] * 2]

    async def test_a_confirmation_remembers_since_when_an_undated_pass_has_held(self, base_requires) -> None:
        base_requires("lint", "e2e")
        now = _NOW
        required = RequiredChecks(7, repo="o/r", ci=CIConfig(full_suite_label="full-ci"), clock=lambda: now)
        undated = replace(_passed("lint"), completed_at="")
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[undated])):
            assert (await read_head_ci_state(_HEAD, required)).state == PENDING
            now += 120
            assert (await confirm_head_ci(_HEAD, required)).state == PASSING
            base_requires("lint", "e2e", labels=("full-ci",))
            assert (await confirm_head_ci(_HEAD, required)).pending == (_OWED, "e2e")

    @pytest.mark.parametrize(
        ("labelled_run", "state", "pending"),
        [
            pytest.param(False, PENDING, (_OWED, "e2e"), id="not-started"),
            pytest.param(True, PASSING, (), id="passed"),
        ],
    )
    async def test_a_skipped_check_from_before_the_label_is_no_evidence(
        self, monkeypatch: pytest.MonkeyPatch, base_requires, labelled_run: bool, state: str, pending: tuple
    ) -> None:
        base_requires("e2e", labels=("full-ci",))
        runs = {"10": required_checks.HeadRun("1", "2026-01-01T00:00:00Z", "completed")}
        url = "https://github.com/o/r/actions/runs/{}/job/1"
        checks = [replace(_SKIPPED, name="e2e", details_url=url.format(10))]
        if labelled_run:
            runs["20"] = required_checks.HeadRun("1", "2027-01-02T00:00:00Z", "completed")
            checks.append(_passed("e2e", run=20))
        monkeypatch.setattr(pr_phases, "head_runs", AsyncMock(return_value=runs))
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
            found = await read_head_ci_state(_HEAD, _required("full-ci"))

        assert (found.state, found.pending) == (state, pending)

    @pytest.mark.parametrize(
        ("earlier", "rerun", "state", "pending"),
        [
            pytest.param("2", None, FAILING, (), id="its-workflow-did-not-start-again"),
            pytest.param("1", "completed", PASSING, (), id="its-workflow-ran-again"),
            pytest.param("1", "in_progress", PENDING, ("lint",), id="its-new-run-is-going"),
        ],
    )
    async def test_a_failure_from_before_the_label(
        self,
        monkeypatch: pytest.MonkeyPatch,
        base_requires,
        earlier: str,
        rerun: str | None,
        state: str,
        pending: tuple,
    ) -> None:
        base_requires("e2e", labels=("full-ci",))
        runs = {
            "10": required_checks.HeadRun(earlier, "2026-01-01T00:00:00Z", "completed"),
            "20": required_checks.HeadRun("1", "2027-01-02T00:00:00Z", rerun or "completed"),
        }
        url = "https://github.com/o/r/actions/runs/10/job/1"
        checks = [replace(_FAILED, details_url=url), _passed("e2e", run=20)]
        monkeypatch.setattr(pr_phases, "head_runs", AsyncMock(return_value=runs))
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
            found = await read_head_ci_state(_HEAD, _required("full-ci"))

        assert (found.state, found.pending) == (state, pending)

    async def test_a_rule_added_before_the_confirmation_must_register(self, base_requires) -> None:
        base_requires("lint")
        required = _required("full-ci")
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_passed("lint")])):
            assert (await read_head_ci_state(_HEAD, required)).state == PASSING
            base_requires("lint", "e2e")
            found = await confirm_head_ci(_HEAD, required)

        assert (found.state, found.pending) == (PENDING, ("e2e",))

    async def test_each_poll_that_keeps_waiting_is_reported(self, base_requires) -> None:
        base_requires("e2e")
        polled: list[HeadCiState] = []
        reads = AsyncMock(side_effect=[[_passed("lint")], [_passed("e2e")]])
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=reads):
            await wait_for_head_ci(_HEAD, _required(), sleep=AsyncMock(), on_poll=polled.append)

        assert [state.pending for state in polled] == [("e2e",)]

    @pytest.mark.parametrize(("checks", "state"), [((), UNKNOWN), ((_FAILED,), FAILING)])
    async def test_checks_that_cannot_be_weighed_are_never_a_pass(self, base_requires, checks, state: str) -> None:
        base_requires("lint", "e2e")
        malformed = replace(_passed("lint"), completed_at=1_800_000_000)
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[malformed, *checks])):
            assert (await read_head_ci_state(_HEAD, _required("full-ci"))).state == state

    async def test_unreadable_workflow_runs_are_unknown(self, base_requires) -> None:
        base_requires("lint", fail="run list")
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_passed("lint")])):
            assert (await read_head_ci_state(_HEAD, _required("full-ci"))).state == UNKNOWN


# ---------------------------------------------------------------------------
# sova finish-address
# ---------------------------------------------------------------------------

_CLI = "sova.cli.commands.finish_address"
runner = CliRunner()


def _write(tmp_path: Path, entries: list[dict], pr: int = 7) -> Path:
    path = tmp_path / "dispositions.json"
    path.write_text(json.dumps({"pr": pr, "dispositions": entries}), encoding="utf-8")
    return path


def _entry(ref: str = "thread:T1", head: str = _HEAD) -> dict:
    return {"ref": ref, "status": "fixed", "checked_head": head, "evidence": "commit 892372e"}


@pytest.fixture
def cli_env():
    config = ProjectConfig(github_repo="o/r", github_user="me")
    with (
        patch(f"{_CLI}.load_config", return_value=config),
        patch("sova.cli.app.load_config", return_value=config),
        patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=_HEAD)),
        patch("sova.adapters.review_threads.read_review_snapshot", new=AsyncMock()) as snapshot,
        patch("sova.adapters.review_threads.apply_dispositions", new=AsyncMock()) as apply,
        patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PENDING))),
        patch("sova.adapters.create_adapter", return_value=_adapter()),
        patch(f"{_CLI}._unpushed", new=AsyncMock(return_value=False)),
        patch(f"{_CLI}._pr_branch", new=AsyncMock(return_value="feat/x")),
        patch(f"{_CLI}._pr_base", new=AsyncMock(return_value="main")),
    ):
        yield snapshot, apply


class TestFinishAddressCli:
    def test_malformed_file_is_a_usage_error(self, tmp_path: Path, cli_env) -> None:
        path = tmp_path / "d.json"
        path.write_bytes(b"\xff\xfe")
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])
        assert result.exit_code == 2

    def test_stale_batch_writes_nothing(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        path = _write(tmp_path, [_entry("thread:T1"), _entry("thread:T2", head=_OLD)])
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])

        assert result.exit_code == 1
        assert "thread:T2" in result.output
        snapshot.assert_not_awaited()
        apply.assert_not_awaited()

    def test_unknown_ref_writes_nothing(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _snapshot([_thread("T1")], [])
        path = _write(tmp_path, [_entry("thread:T9")])
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])

        assert result.exit_code == 1
        apply.assert_not_awaited()

    def test_phase_one_runs_with_pending_ci(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _snapshot([_thread("T1")], [])
        apply.return_value = MagicMock(ok=True, to_dict=lambda: {"ok": True})
        path = _write(tmp_path, [_entry()])
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])

        assert result.exit_code == 0, result.output
        assert apply.await_args.kwargs["ci_line"] == f"CI on `{_HEAD[:7]}`: pending (no check has run yet)."
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PENDING))) as read:
            assert asyncio.run(apply.await_args.kwargs["dismissal"].still_passing()) is False
        read.assert_awaited_once()

    def test_phase_one_reports_the_state_that_kept_a_review(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _snapshot([_thread("T1")], [])
        outcome = FinishOutcome(head=_HEAD, ci=HeadCiState(PASSING).to_dict())

        async def write(**kwargs: object) -> FinishOutcome:
            await kwargs["dismissal"].still_passing()
            return outcome

        apply.side_effect = write
        confirmed = HeadCiState(PENDING, pending=("e2e",))
        path = _write(tmp_path, [_entry()])
        with patch("sova.git.head_ci.confirm_head_ci", new=AsyncMock(return_value=confirmed)):
            result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])

        assert result.exit_code == 0, result.output
        assert _json(result.stdout)["ci"] == confirmed.to_dict()

    @pytest.mark.parametrize(
        ("state", "code", "named"),
        [
            (HeadCiState(FAILING, failing=("lint",), pending=("test",)), 1, "lint"),
            (HeadCiState(PENDING, pending=("e2e",)), 0, "e2e"),
            (HeadCiState(PASSING), 0, "passing"),
            (HeadCiState(NO_CHECKS), 0, "nothing is dismissed"),
        ],
    )
    def test_wait_ci(self, tmp_path: Path, cli_env, state: HeadCiState, code: int, named: str) -> None:
        with patch("sova.git.head_ci.wait_for_head_ci", new=AsyncMock(return_value=state)):
            result = runner.invoke(app, ["finish-address", "7", "--wait-ci", "-p", str(tmp_path)])

        assert result.exit_code == code
        assert named in " ".join(result.output.split())

    def test_allow_dismiss_needs_dispositions(self, tmp_path: Path, cli_env) -> None:
        result = runner.invoke(app, ["finish-address", "7", "--wait-ci", "--allow-dismiss", "5", "-p", str(tmp_path)])
        assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Review-body claims, refs and duplicates
# ---------------------------------------------------------------------------


def _claims(body: str, login: str = "reviewer") -> list[str]:
    return [f.body for f in build_findings([], [_review(1, login, body, state="COMMENTED")])]


class TestSummaryClaims:
    def test_prose_claim_next_to_a_list_is_kept_and_a_lead_in_is_not(self) -> None:
        body = "The retry can charge twice.\n\nA few notes:\n- Add a regression test"
        assert _claims(body) == ["The retry can charge twice.", "Add a regression test"]

    def test_prose_in_another_section_is_kept(self) -> None:
        body = "## Risks\nThe retry can charge twice.\n## Tests\n- Add a regression test\n## Verdict\nRevise."
        assert _claims(body) == ["The retry can charge twice.", "Add a regression test"]

    def test_item_continuations_belong_to_their_item(self) -> None:
        body = "- first line\ncontinued lazily\n\n  indented after a blank\n\nA closing paragraph"
        assert _claims(body) == ["first line continued lazily indented after a blank", "A closing paragraph"]

    def test_sova_review_reads_only_its_items(self) -> None:
        body = (
            f"<!-- sova-review: revise sha={_HEAD} -->\n\n## Review: Revise\n\nA summary of the change.\n\n"
            "### Findings\n\n**1 finding**\n\n- **[BLOCKING 6/10]** [bug] `a.py:1`: guard the None case"
        )
        assert _claims(body, "xsovad06") == ["**[BLOCKING 6/10]** [bug] `a.py:1`: guard the None case"]

    @pytest.mark.parametrize(("body", "items"), [("-no space\n- real", ["-no space", "real"]), ("1) one", ["one"])])
    def test_list_markers(self, body: str, items: list[str]) -> None:
        assert _claims(body) == items

    def test_an_edited_claim_gets_a_new_ref_and_its_old_disposition_is_unknown(self) -> None:
        before = _snapshot([], [_review(20, "bot[bot]", "- Add a test\n- Rename it", bot=True)])
        after = _snapshot([], [_review(20, "bot[bot]", "- Rename it\n- Add a test", bot=True)])
        old = before.findings[0].ref

        assert [_bare(f.ref) for f in after.findings] == ["review:20#1", "review:20#2"]
        assert old not in {f.ref for f in after.findings}
        assert unknown_refs([_disp(old)], after) == [old]
        assert unknown_refs([_disp(old)], before) == []

    def test_same_claim_on_another_line_is_not_a_duplicate(self) -> None:
        threads = [_thread("T1", body="Missing null check here."), _thread("T2", body="Missing null check here.")]
        threads[1]["line"] = 80
        assert [f.duplicate_of for f in build_findings(threads, [])] == ["", ""]

    def test_claims_that_differ_only_after_160_characters_are_not_duplicates(self) -> None:
        stem = "word " * 40
        threads = [_thread("T1", body=stem + "first ending"), _thread("T2", body=stem + "second ending")]
        assert [f.duplicate_of for f in build_findings(threads, [])] == ["", ""]


_CODERABBIT_FIXTURE = Path(__file__).parent / "fixtures" / "review_findings" / "coderabbit_architecture_review.md"
_CODERABBIT = "coderabbitai[bot]"


def _row(text: str, severity: str | None = "major") -> str:
    marker = f"<!-- severity:{severity} -->\n\n" if severity else ""
    return (
        f"<!-- actionable-architecture-row:start -->\n\n{marker}<div>{text}</div>\n\n"
        "<!-- actionable-architecture-row:end -->\n"
    )


class TestCodeRabbitArchitectureRows:
    """CodeRabbit's architecture rows are claims; the rest of its body (walkthrough, nitpicks) stays out."""

    def test_captured_body_yields_one_clean_claim_per_row(self) -> None:
        body = _CODERABBIT_FIXTURE.read_text(encoding="utf-8")
        findings = build_findings([], [_review(9, _CODERABBIT, body, state="COMMENTED", bot=True)])

        assert [_bare(f.ref) for f in findings] == ["review:9#1", "review:9#2", "review:9#3"]
        assert [f.body.split(" ", 1)[0] for f in findings] == ["[minor]", "[minor]", "[trivial]"]
        assert findings[0].body.startswith("[minor] Oversight now makes fleet observation and dashboard shutdown")
        assert "project's SQLite" in findings[0].body
        for finding in findings:
            assert not any(mark in finding.body for mark in ("<", ">", "&apos;", "severity:", "Inline Comments"))

    @pytest.mark.parametrize(
        ("body", "claims"),
        [
            ("", []),
            ("**Actionable comments posted: 1**\n- walkthrough line", []),
            (_row("No severity here.", None), ["No severity here."]),
            (_row("Odd severity.", "Critical"), ["[critical] Odd severity."]),
            (_row("Same text.") + _row("Same text."), ["[major] Same text.", "[major] Same text."]),
            (_row("Empty marker follows.") + _row("   "), ["[major] Empty marker follows."]),
            (
                _row("Listed once.")
                + "<details>\n<summary>Prompt to fix all issues</summary>\n\n"
                + _row("Listed once.")
                + "</details>\n",
                ["[major] Listed once."],
            ),
            (
                "<!-- actionable-architecture-row:start -->\n<div>Truncated row</div>\n## Walkthrough\nA summary.\n"
                + _row("Kept row."),
                ["[major] Kept row."],
            ),
            ("<!-- actionable-architecture-row:start -->\n<div>Cut off", []),
            (
                "<details open>\n<summary>\U0001f916 Prompt for all review comments with AI agents</summary>\n\n"
                + _row("Listed once.")
                + "</details>\n"
                + _row("Listed once.")
                + _row("Row after the prompt block."),
                ["[major] Listed once.", "[major] Row after the prompt block."],
            ),
            (
                _row("Before the block.")
                + "<details>\n<summary>Prompt to fix all issues</summary>\n"
                + _row("Cut off prompt copy.").replace("<!-- actionable-architecture-row:end -->\n", ""),
                ["[major] Before the block."],
            ),
            (_row("Escaped &lt;!-- sova-reply --&gt; marker."), ["[major] Escaped marker."]),
            (_row("Escaped &lt;img src=x&gt; tag."), ["[major] Escaped tag."]),
            (
                _row("Reject `value &lt; 0 || value &gt; 10`."),
                ["[major] Reject `value < 0 || value > 10`."],
            ),
            (
                _row("Reject `Map&lt;String, Integer&gt;` and `Optional&lt;int&gt;`."),
                ["[major] Reject `Map<String, Integer>` and `Optional<int>`."],
            ),
            (_row("Keep `a&lt;b && c&gt;d` intact."), ["[major] Keep `a<b && c>d` intact."]),
            (
                _row("Raw <b>bold</b> and Map<String, Integer>."),
                ["[major] Raw bold and Map<String, Integer>."],
            ),
            (
                _row("Listed once.")
                + "<details>\n<summary>Prompt to fix all issues</summary>\n"
                + "<details><summary>Per file</summary>\n"
                + _row("Listed once.")
                + "</details>\n"
                + _row("Listed once.")
                + "</details>\n"
                + _row("After the nested block."),
                ["[major] Listed once.", "[major] After the nested block."],
            ),
        ],
    )
    def test_rows(self, body: str, claims: list[str]) -> None:
        assert _claims(body, _CODERABBIT) == claims

    def test_a_none_body_is_no_claim_and_the_login_case_is_ignored(self) -> None:
        assert build_findings([], [{**_review(1, _CODERABBIT, state="COMMENTED"), "body": None}]) == []
        assert _claims(_row("Bare login."), "CodeRabbitAI") == ["[major] Bare login."]

    def test_duplicate_rows_and_rows_of_two_reviews_get_distinct_refs(self) -> None:
        reviews = [_review(rid, _CODERABBIT, _row("Same text.") * 2, state="COMMENTED", bot=True) for rid in (1, 2)]
        refs = [f.ref for f in build_findings([], reviews)]

        assert [_bare(r) for r in refs] == ["review:1#1", "review:1#2", "review:2#1", "review:2#2"]
        assert len(set(refs)) == 4

    async def test_a_disposition_on_a_row_is_recorded_in_the_summary(self) -> None:
        snapshot = _snapshot([], [_review(9, _CODERABBIT, _row("The cache outlives its lock."), bot=True)])
        (finding,) = snapshot.findings
        outcome, adapter, reply, _, _ = await _apply(snapshot, [_disp(finding.ref)])

        reply.assert_not_awaited()
        assert [h["ref"] for h in outcome.handled] == [finding.ref]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "The cache outlives its lock." in body
        assert r"\[major\] The cache outlives its lock." in body
        assert finding.ref in parse_handled_refs(body)

    def test_a_ref_is_stable_across_reads_and_changes_with_the_row_text(self) -> None:
        def refs(text: str) -> list[str]:
            return [f.ref for f in build_findings([], [_review(9, _CODERABBIT, _row(text), state="COMMENTED")])]

        first = refs("The cache outlives its lock.")

        assert first == refs("The cache outlives its lock.")
        assert _bare(first[0]) == _bare(refs("The cache is read twice.")[0])
        assert first != refs("The cache is read twice.")


class TestCodeRabbitDismissalGate:
    """A CodeRabbit CHANGES_REQUESTED review with only resolved threads still waits on each architecture row."""

    def _snapshot(self) -> ReviewSnapshot:
        thread = _thread(
            "T1", author="coderabbitai", bot=True, review_id=20, resolved=True, last=format_thread_reply(_HEAD)
        )
        thread["resolvedBy"] = {"login": _ME}
        return _snapshot([thread], [_review(20, _CODERABBIT, _row("The cache outlives its lock."), bot=True)])

    async def test_the_review_is_kept_while_its_row_is_unverified(self) -> None:
        snapshot = self._snapshot()
        (row,) = snapshot.findings
        outcome, _, _, _, run = await _apply(snapshot, [], ci=HeadCiState(PASSING), allow_dismiss=(20,))

        run.assert_not_awaited()
        assert outcome.dismissed == []
        assert outcome.kept_reviews == [{"review_id": 20, "reason": "unverified findings", "refs": [row.ref]}]

    async def test_the_review_is_dismissed_once_the_row_is_verified(self) -> None:
        snapshot = self._snapshot()
        (row,) = snapshot.findings
        outcome, _, _, _, run = await _apply(snapshot, [_disp(row.ref)], ci=HeadCiState(PASSING), allow_dismiss=(20,))

        assert outcome.dismissed == [20]
        assert "repos/o/r/pulls/7/reviews/20/dismissals" in run.await_args.args

    async def test_a_row_the_head_summary_recorded_as_handled_lets_a_later_run_dismiss(self) -> None:
        snapshot = self._snapshot()
        (row,) = snapshot.findings
        summary = {
            **_review(21, _ME, f"<!-- sova-addressed: sha={_HEAD} -->\n{handled_marker([row.ref])}", state="COMMENTED"),
            "submitted_at": "2026-12-01T10:00:00Z",
        }

        handled = head_summary_handled_refs([*snapshot.reviews, summary], _HEAD, _ME)
        assert handled == {row.ref}

        from sova.adapters.review_threads import verified_for_dismissal

        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=MagicMock(success=True))) as run,
        ):
            outcome = await dismiss_bot_reviews(
                "o/r",
                7,
                reviews=snapshot.reviews,
                findings=snapshot.findings,
                verified_refs=verified_for_dismissal(snapshot.findings, [], handled),
                ci_passing=True,
                authorized=lambda review_id: review_id == 20,
            )

        assert outcome.dismissed == [20]
        assert "repos/o/r/pulls/7/reviews/20/dismissals" in run.await_args.args


class TestRepliesAcrossHeads:
    def test_a_reply_for_another_head_does_not_count(self) -> None:
        thread = _thread("T1", last=format_thread_reply(_OLD))
        assert thread_already_replied(thread, sova_login=_ME)
        assert not thread_already_replied(thread, _HEAD, sova_login=_ME)
        assert thread_already_replied(thread, _OLD, sova_login=_ME)

    def test_a_marker_someone_else_posted_is_no_sova_reply(self) -> None:
        thread = _thread("T1", last=format_thread_reply(_HEAD), last_author="pr-author")
        assert not thread_already_replied(thread, _HEAD, sova_login=_ME)
        assert not thread_already_replied(thread, _HEAD, sova_login="")

    async def test_a_thread_replied_for_an_earlier_head_gets_a_new_reply(self) -> None:
        snapshot = _snapshot([_thread("T1", last=format_thread_reply(_OLD))], [])
        _, _, reply, resolve, _ = await _apply(snapshot, [_disp("thread:T1")])

        reply.assert_awaited_once()
        assert f"`{_HEAD[:7]}`" in reply.await_args.args[1]
        resolve.assert_awaited_once()


class TestDuplicateRows:
    async def test_a_duplicate_with_another_outcome_keeps_its_own_row(self) -> None:
        snapshot = _snapshot([_thread("T1", body="same claim"), _thread("T2", body="same claim")], [])
        outcome, adapter, *_ = await _apply(snapshot, [_disp("thread:T1"), _disp("thread:T2", "declined")])

        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert body.count("same claim") == 2
        assert "Declined (open)" in body
        assert [r["ref"] for r in outcome.remaining] == ["thread:T2"]


class TestDismissAfterHeadMoved:
    async def test_a_head_that_moved_during_the_writes_dismisses_nothing(self) -> None:
        threads = [_thread("T1", author="fullsend", bot=True, review_id=20)]
        snapshot = _snapshot(threads, [_review(20, "fullsend[bot]", bot=True)])
        ci = HeadCiState(PASSING)
        adapter = _adapter()
        with (
            patch(f"{_EXT}.reply_to_review_thread", new=AsyncMock(return_value=True)),
            patch(f"{_EXT}.resolve_review_thread", new=AsyncMock(return_value=True)),
            patch("sova.adapters.review_threads.run", new=AsyncMock()) as run,
        ):
            outcome = await apply_dispositions(
                adapter=adapter,
                repo="o/r",
                pr_number=7,
                github_user="",
                head_sha=_HEAD,
                snapshot=snapshot,
                dispositions=[_disp("thread:T1")],
                ci_line=ci.describe(_HEAD),
                ci=ci.to_dict(),
                dismissal=DismissalRequest(allow=(20,), ci_passing=True, still_head=AsyncMock(return_value=False)),
            )

        run.assert_not_awaited()
        assert outcome.dismissed == []
        assert outcome.kept_reviews == [{"review_id": 20, "reason": "the PR head moved during the call"}]


def _comment(cid: int, login: str, body: str, *, bot: bool = False, pr: int = 7) -> dict:
    return {
        "id": cid,
        "user": {"login": login, "type": "Bot" if bot else "User"},
        "body": body,
        "html_url": f"https://github.com/o/r/pull/{pr}#issuecomment-{cid}",
    }


def _fullsend_report(cid: int, items: list[tuple[str, str, str]]) -> dict:
    """A Fullsend report comment: (finding id, file, text) per entry, encoded and listed as Fullsend does."""
    encoded = base64.b64encode(json.dumps({"findings": [{"id": i, "file": f} for i, f, _ in items]}).encode())
    entries = "\n".join(f"- **[bug]** `{f}` {text}" for _, f, text in items)
    body = (
        f"<!-- fullsend:review-agent -->\n<!-- fullsend:review-findings-v2:{encoded.decode()} -->\n\n## Review\n\n"
        f"### Findings\n\n{entries}\n\n---\n**Next steps:**\n- `/fs-fix` agent addresses review findings\n"
    )
    return _comment(cid, "fullsend-ai-review[bot]", body, bot=True)


def _fullsend_thread(tid: str, fid: str, path: str, **kwargs: object) -> dict:
    body = f"<!-- finding:{fid} -->\n**[low]** bug\n\nInline text of {fid}."
    return _thread(tid, author="fullsend-ai-review", bot=True, path=path, body=body, **kwargs)


class TestCollectorEdgeCases:
    @pytest.mark.parametrize(
        ("login", "body", "bot"),
        [
            ("human", "@coderabbitai review", False),
            ("human", "/fs-review", False),
            ("human", "Review bot: yes RA-89d76751f77c", False),
            ("human", "LGTM, thanks!", False),
            (_ME, "Fixed the retry path in abc1234.", False),
            ("coderabbitai[bot]", "<!-- walkthrough_start -->\nThe retry path changed.", True),
            ("fullsend-ai-review[bot]", "<!-- fullsend:agent-status:1 -->\nFinished Review", True),
            ("platex-rehor-bot", "<!-- dev-review-bot:review-approval:RA-1 -->\nReview approval required", False),
        ],
    )
    def test_a_comment_that_asks_for_no_work_is_no_finding(self, login: str, body: str, bot: bool) -> None:
        assert build_findings([], [], sova_login=_ME, comments=[_comment(30, login, body, bot=bot)]) == []

    @pytest.mark.parametrize(
        "body",
        [
            "The retry path leaks a file handle.",
            "@alice this breaks the retry path.",
            "LGTM but fix the typo in retry.py.",
            "LGTM. Please rename foo in retry.py.",
            "/tmp is never cleaned after the retry test.",
        ],
    )
    def test_a_claim_stays_visible_whoever_wrote_it(self, body: str) -> None:
        comment = _comment(30, "acme-review[bot]", body, bot=True)
        reviews = [_review(5, "human", "LGTM", state="COMMENTED")]
        findings = build_findings([], reviews, sova_login=_ME, comments=[comment])
        assert [(_bare(f.ref), f.kind, f.github_id) for f in findings] == [("comment:30", "summary", 30)]

    @pytest.mark.parametrize(
        ("link", "linked"),
        [
            ("https://github.com/o/r/pull/7#issuecomment-30", True),
            ("https://github.com/o/r/pull/8#issuecomment-30", False),
            ("https://example.com/report#issuecomment-30", False),
        ],
    )
    def test_a_review_pointing_at_a_comment_on_the_same_pr_owns_its_entries(self, link: str, linked: bool) -> None:
        report = _fullsend_report(30, [("f_1", "a.py", "Add a test for the retry path.")])
        review = _review(20, "fullsend-ai-review[bot]", f"See the [review comment]({link}) for full details.", bot=True)
        findings = build_findings([], [review], sova_login=_ME, comments=[report])

        refs = [_bare(f.ref) for f in findings]
        assert ("review:20" in refs) is not linked
        report_entry = next(f for f in findings if f.ref.startswith("comment:30"))
        assert report_entry.review_id == (20 if linked else None)

    def test_report_entries_follow_their_inline_threads_by_finding_id(self) -> None:
        """Same file and line, distinct claims: each entry follows its own thread, and an unmatched one survives."""
        threads = [_fullsend_thread("T1", "f_1", "a.py"), _fullsend_thread("T2", "f_2", "a.py")]
        report = _fullsend_report(
            30, [("f_1", "a.py", "First claim."), ("f_2", "a.py", "Second claim."), ("f_3", "b.py", "Third claim.")]
        )
        findings = build_findings(threads, [], sova_login=_ME, comments=[report])

        assert {f.ref: f.duplicate_of for f in findings} == {
            "thread:T1": "",
            "thread:T2": "",
            "comment:30#f_1": "thread:T1",
            "comment:30#f_2": "thread:T2",
            "comment:30#f_3": "",
        }

    def test_an_edited_report_keeps_its_refs_and_an_unpaired_one_falls_back_to_text(self) -> None:
        before = _fullsend_report(30, [("f_1", "a.py", "Old wording.")])
        after = _fullsend_report(30, [("f_1", "a.py", "New wording.")])
        unpaired = _fullsend_report(30, [("f_1", "a.py", "Old wording.")])
        unpaired["body"] = unpaired["body"].replace("- **[bug]**", "- **[bug]** `a.py` extra\n- **[bug]**")

        def refs(comment: dict) -> list[str]:
            return [f.ref for f in build_findings([], [], sova_login=_ME, comments=[comment])]

        assert refs(before) == refs(after) == ["comment:30#f_1"]
        assert [r.split("@")[0] for r in refs(unpaired)] == ["comment:30#1", "comment:30#2"]

    def test_a_pasted_finding_id_is_not_an_identity(self) -> None:
        """A human comment carrying Fullsend's marker cannot make a Fullsend entry a copy of the human's thread."""
        thread = _thread("T1", author="mallory", body="<!-- finding:f_1 -->\nunrelated")
        report = _fullsend_report(30, [("f_1", "a.py", "Add a test for the retry path.")])
        findings = build_findings([thread], [], sova_login=_ME, comments=[report])
        assert [f.duplicate_of for f in findings] == ["", ""]

    @pytest.mark.parametrize(("state", "retired"), [("COMMENTED", True), ("CHANGES_REQUESTED", False)])
    def test_an_entry_follows_its_resolved_thread_unless_its_review_still_requests_changes(
        self, state: str, retired: bool
    ) -> None:
        thread = _fullsend_thread("T1", "f_1", "a.py", resolved=True, review_id=20)
        report = _fullsend_report(30, [("f_1", "a.py", "Add a test.")])
        link = "https://github.com/o/r/pull/7#issuecomment-30"
        review = _review(20, "fullsend-ai-review[bot]", f"See the [report]({link}).", bot=True, state=state)
        refs = [f.ref for f in build_findings([thread], [review], sova_login=_ME, comments=[report])]
        assert ("comment:30#f_1" not in refs) is retired

    def test_a_summary_entry_matching_two_threads_stays_visible_as_ambiguous(self) -> None:
        threads = [_thread("T1", author="platex", body="leak"), _thread("T2", author="platex", body="leak", line=9)]
        review = _review(10, "platex", "- a.py: leak", state="COMMENTED")
        entry = next(f for f in build_findings(threads, [review]) if f.kind == "summary")
        assert (entry.duplicate_of, entry.ambiguous) == ("", True)

    @pytest.mark.parametrize(
        ("last_author", "resolver", "open_"),
        [("human", "pr-author", True), ("human", "human", False), (_ME, "pr-author", False)],
    )
    def test_a_resolved_thread_reopened_by_its_reviewer_is_open(self, last_author: str, resolver: str, open_: bool):
        thread = _thread("T1", resolved=True, last="Still broken on the empty input.", last_author=last_author)
        thread["resolvedBy"] = {"login": resolver}
        findings = build_findings([thread], [], sova_login=_ME)
        assert [(f.ref, f.reopened) for f in findings] == ([("thread:T1", True)] if open_ else [])
        if open_:
            assert findings[0].reply == "Still broken on the empty input."

    @pytest.mark.parametrize(
        ("last", "last_author", "reply"),
        [("Also the empty input.", "human", "Also the empty input."), ("Me too.", "others", ""), (None, "human", "")],
    )
    def test_only_the_reviewers_own_follow_up_is_the_threads_reply(
        self, last: str | None, last_author: str, reply: str
    ) -> None:
        thread = _thread("T1", last=last, last_author=last_author)
        assert build_findings([thread], [], sova_login=_ME)[0].reply == reply

    def test_a_platex_table_keeps_open_rows_with_their_ids(self) -> None:
        body = (
            "<!-- dev-review-bot:risk -->\n### Change risk\n- Adds a flag.\n\n### Findings (3 total)\n\n"
            "| ID | Status | Finding |\n|---|---|---|\n"
            "| <code>F&#8288;1</code> | R&#8288;ejected | Not a defect. |\n"
            "| <code>F&#8288;2</code> | Accepted | The retry path leaks a handle. |\n"
            "| <code>F&#8288;3</code> | Addressed | Fixed already. |\n\n---\n- **Ask the bot:** `/review-bot`\n"
        )
        findings = build_findings([], [_review(10, "platex-rehor-bot", body, state="COMMENTED")])
        assert [(f.body, f.provider_id) for f in findings] == [("The retry path leaks a handle.", "F2")]


class TestHandoffSupplement:
    def _snapshot(self, reviews: list[dict] | None = None) -> ReviewSnapshot:
        thread = _thread("T1", body="**[HIGH] bug**: The retry path leaks a handle.")
        return ReviewSnapshot(
            findings=build_findings([thread], reviews or [], sova_login=_ME),
            threads={"T1": thread},
            reviews=reviews or [],
            sova_login=_ME,
        )

    def test_the_handoff_adds_only_what_github_does_not_show(self) -> None:
        snapshot = self._snapshot()
        shown = {"file": "a.py", "line": 3, "description": "The retry path leaks a handle."}
        only = {"file": "b.py", "line": 1, "description": "Pin the image."}

        added = merge_handoff(snapshot, [shown, only, dict(only)])

        assert [f.ref for f in added] == [handoff_ref(only)]
        assert [f.ref for f in snapshot.findings] == ["thread:T1", handoff_ref(only)]
        assert snapshot.handoff_items == {handoff_ref(only): only}

    def test_the_same_wording_at_another_line_stays_visible(self) -> None:
        snapshot = self._snapshot()
        elsewhere = {"file": "a.py", "line": 40, "description": "The retry path leaks a handle."}

        added = merge_handoff(snapshot, [elsewhere])

        assert [f.ref for f in added] == [handoff_ref(elsewhere)]

    def test_an_entry_an_earlier_summary_verified_retires(self) -> None:
        entry = {"file": "b.py", "description": "Pin the image."}
        body = f"<!-- sova-addressed: sha={_OLD} -->\nRound 1\n<!-- sova-handled: {handoff_ref(entry)} -->"
        snapshot = self._snapshot([_review(9, _ME, body, state="COMMENTED")])
        snapshot.head_sha = _HEAD

        added = merge_handoff(snapshot, [entry])

        assert added == []
        assert [f.ref for f in snapshot.retired] == [handoff_ref(entry)]
        assert [f.ref for f in snapshot.findings] == ["thread:T1"]

    def test_an_unverified_entry_stays_after_a_newer_summary(self) -> None:
        # A declined, needs-input or unreached entry: the summary lists it as remaining, GitHub never shows it.
        summary = _review(9, _ME, f"<!-- sova-addressed: sha={_HEAD} -->\nRound 1", state="COMMENTED")
        summary["submitted_at"] = "2026-12-07T00:00:00Z"
        entry = {"file": "b.py", "description": "Pin the image."}
        snapshot = self._snapshot([summary])

        added = merge_handoff(snapshot, [entry])

        assert [f.ref for f in added] == [handoff_ref(entry)]

    @pytest.mark.parametrize("sha", [_OLD, _HEAD])
    def test_an_unknown_head_retires_no_entry(self, sha: str) -> None:
        # Without the head this round verifies, no summary can be told for an earlier one: the entry stays.
        entry = {"file": "b.py", "description": "Pin the image."}
        body = f"<!-- sova-addressed: sha={sha} -->\nRound 1\n<!-- sova-handled: {handoff_ref(entry)} -->"
        snapshot = self._snapshot([_review(9, _ME, body, state="COMMENTED")])

        assert [f.ref for f in merge_handoff(snapshot, [entry])] == [handoff_ref(entry)]

    def test_this_heads_own_summary_retires_no_entry(self) -> None:
        entry = {"file": "b.py", "description": "Pin the image."}
        body = f"<!-- sova-addressed: sha={_HEAD} -->\nRound 1\n<!-- sova-handled: {handoff_ref(entry)} -->"
        snapshot = self._snapshot([_review(9, _ME, body, state="COMMENTED")])
        snapshot.head_sha = _HEAD

        assert [f.ref for f in merge_handoff(snapshot, [entry])] == [handoff_ref(entry)]

    def test_a_pr_handoff_is_read_only_for_its_own_pr(self, tmp_path: Path) -> None:
        for issue, pr in (("1", 7), ("2", 8)):
            handoff = DashboardHandoff(
                source="reviewer", status="awaiting_action", issue=issue, pr_number=pr, summary="s"
            )
            write_handoff_file(tmp_path, handoff)
        found = read_pr_handoff(tmp_path, 7)
        assert found is not None
        assert found.issue == "1"
        assert read_pr_handoff(tmp_path, 9) is None


# ---------------------------------------------------------------------------
# Reading the snapshot
# ---------------------------------------------------------------------------


def _result(success: bool = True, stdout: str = "", stderr: str = "") -> MagicMock:
    return MagicMock(success=success, stdout=stdout, stderr=stderr)


class TestFetchSnapshot:
    async def _fetch(self, reviews: MagicMock, threads: list[dict] | None, comments: MagicMock | None = None):
        order: list[str] = []

        async def run(*args: str, **_kwargs: object) -> MagicMock:
            source = "comments" if any("/comments" in a for a in args) else "reviews"
            order.append(source)
            return reviews if source == "reviews" else (comments or _result())

        async def fetch_threads(*_args: object, **_kwargs: object) -> list[dict] | None:
            order.append("threads")
            return threads

        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=run),
            patch(f"{_EXT}.fetch_review_threads", new=fetch_threads),
        ):
            snapshot = await read_review_snapshot("o/r", 7)
        return snapshot, order

    async def test_reviews_threads_and_comments_are_read_in_order(self) -> None:
        review = _review(20, "bot[bot]", "- Add a test", bot=True)
        comment = {"id": 30, "user": {"login": "acme-review", "type": "User"}, "body": "The retry path leaks a handle."}
        snapshot, order = await self._fetch(
            _result(stdout=json.dumps(review) + "\n\n"), [_thread("T1")], _result(stdout=json.dumps(comment))
        )

        assert order == ["reviews", "threads", "comments"]
        assert snapshot.complete
        assert [_bare(f.ref) for f in snapshot.findings] == ["thread:T1", "review:20", "comment:30"]
        assert set(snapshot.threads) == {"T1"}

    @pytest.mark.parametrize(
        ("reviews", "threads", "comments", "unreadable", "order"),
        [
            (_result(success=False, stderr="HTTP 502"), [], None, "reviews", ["reviews"]),
            (_result(), None, None, "threads", ["reviews", "threads"]),
            # A failure on a later page (or a rate limit) fails the whole paginated read.
            (_result(), [], _result(success=False, stderr="API rate limit exceeded"), "comments", None),
        ],
    )
    async def test_an_unreadable_source_is_named_never_a_short_list(
        self,
        reviews: MagicMock,
        threads: list[dict] | None,
        comments: MagicMock | None,
        unreadable: str,
        order: list[str] | None,
    ) -> None:
        snapshot, seen = await self._fetch(reviews, threads, comments)

        assert (snapshot.unreadable, snapshot.findings, snapshot.complete) == (unreadable, [], False)
        assert seen == (order or ["reviews", "threads", "comments"])
        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(return_value=snapshot)),
        ):
            assert await fetch_review_snapshot("o/r", 7) is None

    @pytest.mark.parametrize(("stdout", "expected"), [("{not json", None), ('[1]\n{"id": 3}', [{"id": 3}])])
    async def test_review_lines(self, stdout: str, expected: list[dict] | None) -> None:
        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result(stdout=stdout))),
        ):
            assert await fetch_pr_reviews("o/r", 7) == expected


# ---------------------------------------------------------------------------
# The pipeline's per-finding decisions
# ---------------------------------------------------------------------------


_TREE = "3333333333333333333333333333333333333333"


def _decision(finding: ReviewFinding, status: str = "fixed", **overrides: object) -> dict:
    return {
        "ref": finding.ref,
        "status": status,
        "evidence": "a.py:3 guards it",
        "reply": "",
        "fingerprint": claim_fingerprint(finding),
        "followup": followup_fingerprint(finding),
        "checked_head": _HEAD,
        "checked_tree": _TREE,
        **overrides,
    }


def _verify(decisions: list[dict], snapshot: ReviewSnapshot, *, pushed: bool = True, **heads: object):
    kwargs = {"head_sha": _HEAD, "local_head": _HEAD, "local_tree": _TREE, **heads}
    return verify_decisions(decisions, snapshot, pushed=pushed, **kwargs)


class TestPipelineDecisions:
    def test_a_fingerprint_ignores_the_line_and_formatting_but_not_the_wording(self) -> None:
        base = ReviewFinding(ref="thread:T1", kind="thread", author="h", author_is_bot=False, body="Fix this.", line=3)
        moved = ReviewFinding(ref="thread:T1", kind="thread", author="h", author_is_bot=False, body="fix  THIS", line=9)
        edited = ReviewFinding(ref="thread:T1", kind="thread", author="h", author_is_bot=False, body="Fix that.")

        assert claim_fingerprint(base) == claim_fingerprint(moved)
        assert claim_fingerprint(base) != claim_fingerprint(edited)

    def test_a_followup_digest_counts_a_new_objection_but_not_thanks(self) -> None:
        def finding(reply: str) -> ReviewFinding:
            return ReviewFinding(ref="thread:T1", kind="thread", author="h", author_is_bot=False, body="b", reply=reply)

        assert followup_fingerprint(finding("")) == ""
        assert followup_fingerprint(finding("Thanks, looks good!")) == ""
        assert followup_fingerprint(finding("Still broken, see b.py")) != ""

    def test_decisions_on_the_verified_head_become_dispositions_bound_to_it(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py")], [])
        t1, t2 = snapshot.findings
        valid, pending = _verify(
            [_decision(t1), _decision(t2, "declined", reply="UTC by contract.")], snapshot, head_sha=_HEAD.upper()
        )

        assert [(d.ref, d.status, d.checked_head) for d in valid] == [
            ("thread:T1", "fixed", _HEAD),
            ("thread:T2", "declined", _HEAD),
        ]
        assert pending == {}

    @pytest.mark.parametrize(
        ("heads", "reason"),
        [
            ({"local_head": _OLD}, f"the PR head moved to {_HEAD[:7]} after the decision: re-assess"),
            ({"local_head": None}, "the local head could not be read: re-assess"),
            ({"local_tree": None}, "the local head could not be read: re-assess"),
        ],
    )
    def test_a_head_that_moved_or_cannot_be_read_invalidates_every_decision(self, heads: dict, reason: str) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        valid, pending = _verify([_decision(snapshot.findings[0])], snapshot, **heads)

        assert valid == []
        assert pending == {"thread:T1": reason}

    @pytest.mark.parametrize(
        ("decision", "pushed", "reason"),
        [
            ({"fingerprint": "0" * 16}, True, "the claim changed after the decision: re-assess"),
            ({}, False, "reported fixed, but no change was pushed"),
            (
                {"checked_tree": "4" * 40},
                True,
                f"the code changed after the decision was checked at {_HEAD[:7]}: re-assess",
            ),
        ],
    )
    def test_a_decision_that_no_longer_holds_stays_open(self, decision: dict, pushed: bool, reason: str) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        valid, pending = _verify([_decision(snapshot.findings[0], **decision)], snapshot, pushed=pushed)

        assert valid == []
        assert pending == {"thread:T1": reason}

    @pytest.mark.parametrize("status", ["fixed", "declined"])
    def test_a_reviewer_reply_after_the_decision_reopens_it_for_re_assessment(self, status: str) -> None:
        """The agent decided on the thread; then its reviewer pushed back before the step wrote anything."""
        decided = _decision(_snapshot([_thread("T1")], []).findings[0], status, reply="UTC by contract.")
        pushed_back = _snapshot([_thread("T1", last="Still broken, see b.py:4.", last_author="human")], [])
        valid, pending = _verify([decided], pushed_back)

        assert valid == []
        assert pending == {"thread:T1": "the reviewer replied after the decision: re-assess"}

    def test_sovas_own_reply_hiding_the_followup_it_answered_is_no_change(self) -> None:
        """A retry after the reply landed but the resolve failed: SOVA's reply is now the thread's last word."""
        answered = _snapshot([_thread("T1", last="Still broken, see b.py:4.", last_author="human")], [])
        decided = _decision(answered.findings[0])
        retried = _snapshot([_thread("T1", last=format_thread_reply(_HEAD))], [])
        valid, pending = _verify([decided], retried)

        assert [d.ref for d in valid] == ["thread:T1"]
        assert pending == {}

    @pytest.mark.parametrize(
        ("malformed", "reason"),
        [
            ({"evidence": ""}, "the decision cites no file, test or commit as evidence: re-assess"),
            ({"evidence": "done"}, "the decision cites no file, test or commit as evidence: re-assess"),
            ({"status": "done"}, "the recorded decision has no valid status: re-assess"),
            ({"fingerprint": ""}, "the decision carries no claim fingerprint: re-assess"),
            ({"checked_tree": ""}, "no checked commit was recorded for the decision: re-assess"),
        ],
    )
    def test_a_malformed_decision_is_pending_never_valid(self, malformed: dict, reason: str) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        valid, pending = _verify([_decision(snapshot.findings[0], **malformed)], snapshot)

        assert valid == []
        assert pending == {"thread:T1": reason}

    def test_already_fixed_needs_no_push_and_a_vanished_ref_is_dropped(self) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        gone = {**_decision(snapshot.findings[0]), "ref": "thread:GONE"}
        valid, pending = _verify([_decision(snapshot.findings[0], "already_fixed"), gone], snapshot, pushed=False)

        assert [(d.ref, d.status) for d in valid] == [("thread:T1", "already_fixed")]
        assert pending == {}

    def test_a_closed_threads_claim_is_still_checked(self) -> None:
        decided = _decision(_snapshot([_thread("T1")], []).findings[0])
        edited_then_resolved = _snapshot([_thread("T1", body="fix that instead", resolved=True)], [])
        valid, pending = _verify([decided], edited_then_resolved)

        assert valid == []
        assert pending == {"thread:T1": "the claim changed after the decision: re-assess"}

    async def test_a_thread_a_person_resolved_is_recorded_without_a_write(self) -> None:
        resolved = _thread("T1", resolved=True, last="Closing this.", last_author="maintainer")
        snapshot = _snapshot([resolved], [])
        outcome, adapter, reply, resolve, _ = await _apply(snapshot, [_disp("thread:T1")], reply_on_closed=False)

        assert outcome.ok
        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert outcome.handled[0]["note"] == "thread already resolved"
        assert "Already resolved." in adapter.post_pr_review.call_args.kwargs["body"]

    async def test_a_pending_reason_is_the_open_rows_action(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py")], [])
        outcome, adapter, reply, _, _ = await _apply(
            snapshot, [], pending={"thread:T1": "the claim changed after the decision: re-assess"}
        )

        reply.assert_not_awaited()
        assert [(r["ref"], r["reason"]) for r in outcome.remaining] == [
            ("thread:T1", "the claim changed after the decision: re-assess"),
            ("thread:T2", "unprocessed"),
        ]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "Open: the claim changed after the decision: re-assess." in body
        assert "Open: not processed yet." in body

    async def test_a_duplicate_of_a_duplicate_follows_its_roots_pending_reason(self) -> None:
        def finding(ref: str, duplicate_of: str = "") -> ReviewFinding:
            return ReviewFinding(
                ref=ref, kind="summary", author="h", author_is_bot=False, body=f"b {ref}", duplicate_of=duplicate_of
            )

        snapshot = ReviewSnapshot(
            findings=[finding("a"), finding("b", "a"), finding("c", "b")], threads={}, reviews=[], sova_login=_ME
        )
        outcome, _, _, _, _ = await _apply(snapshot, [], pending={"a": "stale: re-assess"})

        assert {r["ref"]: r["reason"] for r in outcome.remaining} == {
            "a": "stale: re-assess",
            "b": "stale: re-assess",
            "c": "stale: re-assess",
        }

    async def test_an_unpushed_new_round_posts_its_own_summary_listing_each_decision(self) -> None:
        on_head = {**_review(9, _ME, f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED")}
        snapshot = _snapshot([_thread("T1")], [on_head])
        outcome, adapter, _, resolve, run = await _apply(
            snapshot, [_disp("thread:T1", "already_fixed")], pushed=False, new_round=True, cycle_id="c1"
        )

        assert outcome.ok
        resolve.assert_awaited_once()
        assert not any("reviews/9" in " ".join(c.args) for c in run.await_args_list)
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "## Address Review: Round 2" in body
        assert "No changes were pushed in this cycle." in body
        assert f"Already fixed at {_HEAD[:7]}." in body
        assert "<!-- sova-cycle: c1 -->" in body

    @pytest.mark.parametrize("new_round", [True, False])
    async def test_this_cycles_summary_on_github_is_rewritten_never_posted_again(self, new_round: bool) -> None:
        """A retry or resume of the cycle, whatever the local flag said: GitHub's copy of the summary decides."""
        earlier = _review(8, _ME, f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED")
        ours = _review(9, _ME, f"<!-- sova-addressed: sha={_OLD} -->\n<!-- sova-cycle: c1 -->", state="COMMENTED")
        replied = _thread("T1", last=format_thread_reply(_HEAD))
        snapshot = _snapshot([replied], [earlier, ours])
        outcome, adapter, reply, resolve, run = await _apply(
            snapshot, [_disp("thread:T1", "already_fixed")], pushed=False, new_round=new_round, cycle_id="c1"
        )

        assert outcome.ok
        adapter.post_pr_review.assert_not_awaited()
        reply.assert_not_awaited()
        resolve.assert_awaited_once()
        update = " ".join(run.await_args.args)
        assert "reviews/9" in update
        assert "## Address Review: Round 2" in update
        assert f"sova-addressed: sha={_HEAD}" in update
        assert "<!-- sova-cycle: c1 -->" in update

    async def test_another_logins_pasted_cycle_marker_is_not_this_cycles_summary(self) -> None:
        pasted = _review(9, "someone", "<!-- sova-addressed -->\n<!-- sova-cycle: c1 -->", state="COMMENTED")
        snapshot = _snapshot([], [pasted])
        _, adapter, _, _, run = await _apply(snapshot, [], pushed=False, new_round=True, cycle_id="c1")

        adapter.post_pr_review.assert_awaited_once()
        assert "## Address Review: Round 1" in adapter.post_pr_review.call_args.kwargs["body"]
        assert not any("reviews/9" in " ".join(c.args) for c in run.await_args_list)

    def test_the_heads_own_summary_names_the_claims_it_verified(self) -> None:
        handled = handled_marker(["review:5#1@0123abcd"])
        reviews = [
            _review(1, _ME, f"<!-- sova-addressed: sha={_HEAD} -->\n{handled}", state="COMMENTED"),
            _review(2, _ME, f"<!-- sova-addressed: sha={_OLD} -->\n{handled_marker(['review:6@0123abcd'])}"),
            _review(3, "someone", f"<!-- sova-addressed: sha={_HEAD} -->\n{handled_marker(['review:7@0123abcd'])}"),
        ]

        assert head_summary_handled_refs(reviews, _HEAD, _ME) == {"review:5#1@0123abcd"}

    def test_only_the_newest_summary_on_the_head_counts(self) -> None:
        """Two cycles that pushed nothing: the later one declined a claim the earlier one verified."""
        first = _review(1, _ME, f"<!-- sova-addressed: sha={_HEAD} -->\n{handled_marker(['review:5#1@0123abcd'])}")
        later = _review(2, _ME, f"<!-- sova-addressed: sha={_HEAD} -->", state="COMMENTED")
        first["submitted_at"], later["submitted_at"] = "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z"

        assert head_summary_handled_refs([first, later], _HEAD, _ME) == set()
        assert head_summary_handled_refs([later, first], _HEAD, _ME) == set()

    async def test_the_summary_marks_only_verified_claims_as_handled(self) -> None:
        """Mixed decisions on a bot's body claims: only the fixed one may count toward its dismissal."""
        body = "- The cache leaks.\n- The date is wrong.\n- The exporter port is off.\n- The retry is unbounded."
        review = _review(5, "bot[bot]", body, bot=True)
        snapshot = _snapshot([], [review])
        fixed, declined, needs_input, pending = (f.ref for f in snapshot.findings)
        _, adapter, _, _, _ = await _apply(
            snapshot,
            [_disp(fixed), _disp(declined, "declined", reply="UTC."), _disp(needs_input, "needs_input", reply="?")],
            pending={pending: "the claim changed after the decision: re-assess"},
        )
        summary = {**review, "id": 6, "user": {"login": _ME}, "body": adapter.post_pr_review.call_args.kwargs["body"]}

        assert head_summary_handled_refs([summary], _HEAD, _ME) == {fixed}

    def test_a_decision_covers_every_copy_of_its_claim_down_a_duplicate_chain(self) -> None:
        def finding(ref: str, duplicate_of: str = "") -> ReviewFinding:
            return ReviewFinding(
                ref=ref, kind="summary", author="h", author_is_bot=False, body="b", duplicate_of=duplicate_of
            )

        findings = [finding("a"), finding("b", "a"), finding("c", "b")]

        assert set(effective_dispositions(findings, [_disp("a")])) == {"a", "b", "c"}


class TestSummaryText:
    def test_an_empty_list_is_neutral_unless_the_caller_knows_the_push_was_documentation(self) -> None:
        neutral = format_address_summary([], head_sha=_HEAD)
        docs = format_address_summary([], head_sha=_HEAD, docs_only=True)

        assert "No review findings were pending." in neutral
        assert "documentation" not in neutral
        assert "deferred documentation only" in docs


# ---------------------------------------------------------------------------
# Head-bound CI: unknown commits, conclusions and the wait budget
# ---------------------------------------------------------------------------


class TestHeadCiEdges:
    def test_completed_check_without_a_conclusion_is_pending(self) -> None:
        state = classify_checks([_check("test", CheckStatus.COMPLETED)], [])
        assert (state.state, state.pending) == (PENDING, ("test",))

    async def test_unknown_commit_reads_as_unknown(self, base_requires) -> None:
        base_requires()
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(side_effect=UnknownCommitError("gone"))):
            assert (await read_head_ci_state(_HEAD, _required())).state == UNKNOWN

    async def test_unknown_state_stops_once_the_commit_is_no_longer_the_head(self) -> None:
        still_head = AsyncMock(side_effect=[True, False])
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(UNKNOWN))) as read:
            state = await wait_for_head_ci(_HEAD, _required(), interval=0, still_head=still_head)

        assert state.state == UNKNOWN
        assert read.await_count == 2

    async def test_a_read_that_outlasts_the_budget_is_unknown(self) -> None:
        async def slow(*_args: object, **_kwargs: object) -> HeadCiState:
            await asyncio.sleep(1)
            return HeadCiState(PASSING)

        with patch("sova.git.head_ci.read_head_ci_state", new=slow):
            state = await wait_for_head_ci(_HEAD, _required(), wait_seconds=0.02)
        assert state.state == UNKNOWN


# ---------------------------------------------------------------------------
# sova finish-address: failures as JSON, head re-checks, dismissal-only path
# ---------------------------------------------------------------------------


def _json(output: str) -> dict:
    return json.loads(output[output.index("{") :])


class TestFinishAddressCliFailures:
    def _run(self, tmp_path: Path, *args: str):
        return runner.invoke(app, ["finish-address", "7", *args, "-p", str(tmp_path)])

    def test_unreadable_head_is_a_json_failure(self, tmp_path: Path, cli_env) -> None:
        with patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value="")):
            result = self._run(tmp_path, "--list")

        assert result.exit_code == 1
        assert _json(result.stdout) == {"ok": False, "head": None, "error": "head_unreadable"}

    @pytest.mark.parametrize("args", [("--list",), ("--dispositions",)])
    def test_unreadable_snapshot_is_a_json_failure(self, tmp_path: Path, cli_env, args: tuple[str, ...]) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _unreadable()
        if args == ("--dispositions",):
            args = (*args, str(_write(tmp_path, [_entry()])))
        result = self._run(tmp_path, *args)

        assert result.exit_code == 1
        assert _json(result.stdout)["error"] == "reviews_unreadable"
        assert _json(result.stdout)["unreadable"] == "comments"
        apply.assert_not_awaited()

    def test_list_prints_findings_and_change_requests(self, tmp_path: Path, cli_env) -> None:
        snapshot, _ = cli_env
        snapshot.return_value = _snapshot([_thread("T1", review_id=20)], [_review(20, "bot[bot]", bot=True)])
        result = self._run(tmp_path, "--list")

        assert result.exit_code == 0
        data = _json(result.stdout)
        assert [f["ref"] for f in data["findings"]] == ["thread:T1"]
        assert data["change_requests"] == [{"review_id": 20, "author": "bot[bot]", "bot": True}]

    def test_head_moving_before_the_writes_writes_nothing(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _snapshot([_thread("T1")], [])
        path = _write(tmp_path, [_entry()])
        with patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(side_effect=[_HEAD, _OLD])):
            result = self._run(tmp_path, "--dispositions", str(path))

        assert result.exit_code == 1
        assert _json(result.stdout)["error"] == "head_moved"
        apply.assert_not_awaited()

    def test_failed_writes_exit_1(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        snapshot.return_value = _snapshot([_thread("T1")], [])
        apply.return_value = MagicMock(ok=False, to_dict=lambda: {"ok": False})
        result = self._run(tmp_path, "--dispositions", str(_write(tmp_path, [_entry()])))

        assert result.exit_code == 1
        assert "rerun the same call" in result.stderr

    def test_unreadable_checks_exit_1(self, tmp_path: Path, cli_env) -> None:
        with patch("sova.git.head_ci.wait_for_head_ci", new=AsyncMock(return_value=HeadCiState(UNKNOWN))):
            result = self._run(tmp_path, "--wait-ci")

        assert result.exit_code == 1
        shown = " ".join(result.stderr.split())
        assert "Could not read the checks" in shown
        assert "do not look for job logs" in shown
        assert "run the same call again" in shown

    @pytest.mark.parametrize("args", [("--list", "--wait-ci"), (), ("--wait-ci", "--amend-round"), ("--amend-round",)])
    def test_meaningless_option_combinations_are_usage_errors(self, tmp_path: Path, cli_env, args) -> None:
        assert self._run(tmp_path, *args).exit_code == 2


class TestFinishAddressWaitCiDismissal:
    def _bot_snapshot(self, *, thread_open: bool, sova_replied: bool = True) -> ReviewSnapshot:
        last = format_thread_reply(_HEAD) if sova_replied else "closing this"
        thread = _thread("T1", author="fullsend", bot=True, review_id=20, resolved=not thread_open, last=last)
        thread["resolvedBy"] = {"login": "me" if sova_replied else "pr-author"}
        return _snapshot([thread], [_review(20, "fullsend[bot]", bot=True)])

    def _run(self, tmp_path: Path, cli_env, snapshot: ReviewSnapshot, heads: list[str]):
        fetch, _ = cli_env
        fetch.return_value = snapshot
        path = _write(tmp_path, [_entry("thread:T1")])
        with (
            patch("sova.git.head_ci.wait_for_head_ci", new=AsyncMock(return_value=HeadCiState(PASSING))),
            patch("sova.git.head_ci.confirm_head_ci", new=AsyncMock(return_value=HeadCiState(PASSING))),
            patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(side_effect=heads)),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result())) as run,
        ):
            result = runner.invoke(
                app,
                ["finish-address", "7", "--wait-ci", "--dispositions", str(path), "--allow-dismiss", "20"]
                + ["-p", str(tmp_path)],
            )
        return result, run

    def test_a_thread_still_open_keeps_the_review_whatever_its_disposition(self, tmp_path: Path, cli_env) -> None:
        result, run = self._run(tmp_path, cli_env, self._bot_snapshot(thread_open=True), [_HEAD, _HEAD])

        assert result.exit_code == 0
        run.assert_not_awaited()
        assert _json(result.stdout)["kept_reviews"][0]["refs"] == ["thread:T1"]

    def test_a_resolved_thread_lets_the_review_be_dismissed(self, tmp_path: Path, cli_env) -> None:
        result, run = self._run(tmp_path, cli_env, self._bot_snapshot(thread_open=False), [_HEAD, _HEAD])

        assert result.exit_code == 0
        assert _json(result.stdout)["dismissed"] == [20]
        run.assert_awaited_once()

    def test_nothing_is_dismissed_while_a_required_check_has_not_registered(
        self, tmp_path: Path, cli_env, base_requires
    ) -> None:
        """#1777: skipped checks register first, and a dismissal on them alone cannot be undone."""
        base_requires("e2e")
        cli_env[0].return_value = self._bot_snapshot(thread_open=False)
        path = _write(tmp_path, [_entry("thread:T1")])
        with (
            patch("sova.git.head_ci.read_head_ci_state", new=read_head_ci_state),
            patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_SKIPPED])),
            patch("sova.git.required_checks.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result())) as run,
        ):
            result = runner.invoke(
                app,
                ["finish-address", "7", "--wait-ci", "--timeout", "1", "--dispositions", str(path)]
                + ["--allow-dismiss", "20", "-p", str(tmp_path)],
            )

        assert result.exit_code == 0, result.output
        run.assert_not_awaited()
        assert _json(result.stdout)["ci"]["pending"] == ["e2e"]
        assert [kept["review_id"] for kept in _json(result.stdout)["kept_reviews"]] == [20]

    @pytest.mark.parametrize(
        ("now_required", "broken", "code", "ci"),
        [
            pytest.param(("lint", "e2e"), "", 0, {"state": PENDING, "failing": [], "pending": ["e2e"]}, id="more"),
            pytest.param(("lint",), "rules", 1, {"state": UNKNOWN, "failing": [], "pending": []}, id="unreadable"),
        ],
    )
    def test_the_dismissal_asks_what_the_base_requires_once_more(
        self, tmp_path: Path, cli_env, base_requires, now_required, broken: str, code: int, ci: dict
    ) -> None:
        """A retarget or a rules change during the wait asks for more checks without moving the head."""
        base_requires("lint")

        async def rules_change_meanwhile(*_args: object, **_kwargs: object) -> ReviewSnapshot:
            base_requires(*now_required, fail=broken)
            return self._bot_snapshot(thread_open=False)

        cli_env[0].side_effect = rules_change_meanwhile
        path = _write(tmp_path, [_entry("thread:T1")])
        with (
            patch("sova.git.head_ci.read_head_ci_state", new=read_head_ci_state),
            patch("sova.git.head_ci.log"),  # tests log to stdout, where the JSON result goes
            patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=[_passed("lint")])),
            patch("sova.git.required_checks.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result())) as run,
        ):
            result = runner.invoke(
                app,
                ["finish-address", "7", "--wait-ci", "--dispositions", str(path), "--allow-dismiss", "20"]
                + ["-p", str(tmp_path)],
            )

        assert result.exit_code == code, result.output
        run.assert_not_awaited()
        data = _json(result.stdout)
        assert (data["ok"], data["ci"], data["dismissed"]) == (code == 0, ci, [])
        assert data["kept_reviews"] == [{"review_id": 20, "reason": "CI is not passing on the verified head"}]

    def test_the_dismissal_applies_the_changed_file_rule(self, tmp_path: Path, cli_env, git_project: Path) -> None:
        """#1736: a claim phase 1 left open for citing an unchanged file stays unverified in the second phase."""
        start = _commit_round_start(git_project)
        head = _commit_change(git_project, "other.py")
        cli_env[0].return_value = self._bot_snapshot(thread_open=True)
        args = ["finish-address", "7", "-p", str(git_project)]
        with patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=start)):
            assert runner.invoke(app, [*args, "--list", "--start"]).exit_code == 0
        path = _write(tmp_path, [{**_entry("thread:T1", head), "evidence": "a.py:3 checks it"}])
        with (
            patch("sova.git.pr.get_pr_head_sha", new=AsyncMock(return_value=head)),
            patch("sova.git.head_ci.wait_for_head_ci", new=AsyncMock(return_value=HeadCiState(PASSING))),
            patch("sova.adapters.review_threads.dismiss_verified_reviews", new=AsyncMock()) as dismiss,
        ):
            dismiss.return_value = MagicMock(dismissed=[], kept=[], failed=[])
            result = runner.invoke(app, [*args, "--wait-ci", "--dispositions", str(path), "--allow-dismiss", "20"])

        assert result.exit_code == 0, result.output
        assert dismiss.await_args.kwargs["pending"] == {
            "thread:T1": "the cited file did not change in this cycle: re-assess"
        }

    def test_a_thread_a_person_closed_keeps_the_review_despite_a_fixed_disposition(
        self, tmp_path: Path, cli_env
    ) -> None:
        snapshot = self._bot_snapshot(thread_open=False, sova_replied=False)
        result, run = self._run(tmp_path, cli_env, snapshot, [_HEAD, _HEAD])

        assert result.exit_code == 0
        run.assert_not_awaited()
        assert _json(result.stdout)["kept_reviews"][0]["refs"] == ["thread:T1"]

    def test_a_moved_head_dismisses_nothing(self, tmp_path: Path, cli_env) -> None:
        result, run = self._run(tmp_path, cli_env, self._bot_snapshot(thread_open=False), [_HEAD, _OLD])

        assert result.exit_code == 1
        assert _json(result.stdout)["error"] == "head_moved"
        run.assert_not_awaited()

    def test_an_unreadable_snapshot_dismisses_nothing(self, tmp_path: Path, cli_env) -> None:
        result, run = self._run(tmp_path, cli_env, _unreadable(), [_HEAD])

        assert result.exit_code == 1
        assert _json(result.stdout)["error"] == "reviews_unreadable"
        run.assert_not_awaited()


# ---------------------------------------------------------------------------
# sova finish-address through a scripted gh: nothing inside SOVA is patched
# ---------------------------------------------------------------------------


def _commit_change(root: Path, name: str) -> str:
    """Commit a new line in ``name`` and return the commit."""
    with (root / name).open("a", encoding="utf-8") as handle:
        handle.write("line\n")
    git(root, "add", name)
    git(root, "commit", "-q", "-m", f"chore(core): {name}")
    return git(root, "rev-parse", "HEAD").strip()


def _commit_round_start(root: Path) -> str:
    """A PR branch over ``origin/main`` with one commit; return it."""
    git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(root, "checkout", "-q", "-b", "feat/x")
    return _commit_change(root, "feature.py")


@pytest.fixture
def gh_project(git_project: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real git project whose config names ``owner/repo`` and no GitHub user (so ``gh`` runs unscoped)."""
    monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
    monkeypatch.setenv("SOVA_GITHUB_USER", "")
    return git_project


def _script_pr(
    fake_gh: FakeGh, *, threads: list[dict], reviews: list[dict], comments: tuple[dict, ...] = (), head: str = _HEAD
) -> None:
    fake_gh.respond_json("pr", "view", "7", "headRefOid", payload={"headRefOid": head})
    fake_gh.respond("--paginate", "pulls/7/reviews", stdout="".join(json.dumps(r) + "\n" for r in reviews))
    fake_gh.respond("--paginate", "issues/7/comments", stdout="".join(json.dumps(c) + "\n" for c in comments))
    page = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": threads}
    fake_gh.respond_json(
        "graphql", "reviewThreads(first", payload={"data": {"repository": {"pullRequest": {"reviewThreads": page}}}}
    )
    fake_gh.respond("graphql", "addPullRequestReviewThreadReply", stdout="{}")
    fake_gh.respond("graphql", "resolveReviewThread", stdout="{}")
    running = {"name": "test", "status": "in_progress", "conclusion": None}
    fake_gh.respond_json(f"commits/{head}/check-runs", payload={"total_count": 1, "check_runs": [running]})
    fake_gh.respond_json(f"commits/{head}/status", payload={"total_count": 0, "statuses": []})
    fake_gh.respond("pulls/7/reviews", "--input", stdout="{}")


@pytest.mark.usefixtures("reset_db_rows", "no_cli_provider_init", "quiet_logs")
class TestFinishAddressThroughGh:
    def test_phase_one_replies_resolves_and_posts_the_summary_with_pending_ci(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path
    ) -> None:
        _script_pr(fake_gh, threads=[_thread("T1"), _thread("T2", path="b.py", body="other")], reviews=[])
        fake_gh.respond_json("pr", "view", "7", "baseRefName", payload={"baseRefName": "main"})
        fake_gh.respond_json("rules/branches/main", payload=[])
        unprotected = {"protection": {"required_status_checks": {"contexts": []}}}
        fake_gh.respond_json("repos/owner/repo/branches/main", payload=unprotected)
        path = _write(tmp_path, [_entry("thread:T1")])

        listed = runner.invoke(app, ["finish-address", "7", "--list", "--project", str(gh_project)])
        assert listed.exit_code == 0, listed.output
        assert {"fingerprint", "followup"} <= set(json.loads(listed.stdout)["findings"][0])
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["ok"] is True
        assert data["ci"]["state"] == PENDING
        assert [(h["ref"], h["replied"], h["resolved"]) for h in data["handled"]] == [("thread:T1", True, True)]
        assert [r["ref"] for r in data["remaining"]] == ["thread:T2"]
        assert data["summary"] == "posted"
        assert fake_gh.call_count("addPullRequestReviewThreadReply", "id=T1") == 1
        assert fake_gh.call_count("resolveReviewThread", "id=T1") == 1
        assert not fake_gh.called_with("id=T2")
        assert fake_gh.called_with("pulls/7/reviews", "--input")

    @pytest.mark.parametrize("operator", [False, True])
    def test_an_untrusted_authors_undecided_finding_is_left_for_the_operator(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator: bool
    ) -> None:
        """The agent may not decide it, so it waits for a person; a trusted one it left out is unprocessed work.

        In a run a person started, their start is the assessment: one the agent left out is unprocessed too.
        """
        monkeypatch.setenv("SOVA_GITHUB_USER", _ME)
        monkeypatch.setenv(OPERATOR_START_ENV, "1" if operator else "")
        trusted = _thread("T3", path="c.py", body="third")
        trusted["comments"]["nodes"][0]["authorAssociation"] = "MEMBER"
        threads = [
            _thread("T1", author="stranger"),
            _thread("T2", path="b.py", body="other", author="stranger"),
            trusted,
            _thread("T4", path="d.py", body="other", author="stranger", line=9),
        ]
        _script_pr(fake_gh, threads=threads, reviews=[])
        assert runner.invoke(app, ["finish-address", "7", "--list", "--project", str(gh_project)]).exit_code == 0

        path = _write(tmp_path, [_entry("thread:T1")])
        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        data = _json(result.stdout)
        left = "unprocessed" if operator else "needs_assessment"
        assert [(r["ref"], r["kind"]) for r in data["remaining"]] == [
            ("thread:T2", left),
            ("thread:T3", "unprocessed"),
            ("thread:T4", left),
        ]
        assert data["waiting"] == ([] if operator else ["thread:T2", "thread:T4"])
        (summary,) = fake_gh.inputs("pulls/7/reviews")
        questions = [r["question"] for r in parse_waiting_rows(json.loads(summary)["body"])]
        assert questions == ([] if operator else ["Needs operator assessment (author not trusted)"] * 2)

    @pytest.mark.parametrize(
        ("changed", "reason"),
        [
            ({"body": "fix that instead"}, "the claim changed after the decision: re-assess"),
            (
                {"last": "Still broken, see b.py:4.", "last_author": "human"},
                "the reviewer replied after the decision: re-assess",
            ),
            (
                {"last": "Agreed with the reviewer, this still leaks.", "last_author": "teammate"},
                "the reviewer replied after the decision: re-assess",
            ),
        ],
    )
    def test_a_claim_edited_or_answered_after_the_listing_stays_open(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path, changed: dict, reason: str
    ) -> None:
        """The command route runs the pipeline's rule: what changed after --list is re-assessed, never closed."""
        _script_pr(fake_gh, threads=[_thread("T1")], reviews=[])
        assert runner.invoke(app, ["finish-address", "7", "--list", "--project", str(gh_project)]).exit_code == 0
        fake_gh.reset()
        _script_pr(fake_gh, threads=[_thread("T1", **changed)], reviews=[])
        path = _write(tmp_path, [_entry("thread:T1")])

        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["handled"] == []
        assert [(r["ref"], r["kind"], r["reason"]) for r in data["remaining"]] == [("thread:T1", "pending", reason)]
        assert not fake_gh.called_with("addPullRequestReviewThreadReply")
        assert not fake_gh.called_with("resolveReviewThread")

    @pytest.mark.parametrize("record_start", [True, False])
    def test_a_fixed_claim_citing_an_unchanged_file_stays_open(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_start: bool
    ) -> None:
        """#1736: the command route applies the changed-file rule from the head the round started on."""
        monkeypatch.setenv("SOVA_GITHUB_USER", _ME)  # SOVA's own marker sizes the round
        marked = _commit_round_start(gh_project)
        start = _commit_change(gh_project, "a.py")  # a teammate's push after SOVA's marker
        head = _commit_change(gh_project, "b.py")  # this round's push
        reviews = [_review(30, _ME, f"<!-- sova-addressed: sha={marked} -->", state="COMMENTED")]
        reviews[0]["submitted_at"] = "2026-01-01T00:00:00Z"
        threads = [_thread("T1"), _thread("T2", path="b.py", body="other")]
        args = ["finish-address", "7", "--project", str(gh_project)]
        _script_pr(fake_gh, threads=threads, reviews=reviews, head=start)
        listing = [*args, "--list", *(["--start"] if record_start else [])]
        assert runner.invoke(app, listing).exit_code == 0
        fake_gh.reset()
        _script_pr(fake_gh, threads=threads, reviews=reviews, head=head)
        assert runner.invoke(app, [*args, "--list"]).exit_code == 0
        entries = [
            {**_entry("thread:T1", head), "evidence": "a.py:3 checks it"},
            {**_entry("thread:T2", head), "evidence": "b.py:3 checks it"},
        ]

        result = runner.invoke(app, [*args, "--dispositions", str(_write(tmp_path, entries))])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        summary = fake_gh.inputs("pulls/7/reviews")[0]
        assert f"<!-- sova-addressed: sha={head} -->" in summary
        if record_start:
            assert [h["ref"] for h in data["handled"]] == ["thread:T2"]
            assert [(r["ref"], r["reason"]) for r in data["remaining"]] == [
                ("thread:T1", "the cited file did not change in this cycle: re-assess")
            ]
            # Work left open: no size, so the round is never taken for a small final pass.
            assert "sova-addressed-lines" not in summary
        else:
            # No recorded start: the round's change is unreadable, never "nothing changed", so the rule is skipped.
            assert {h["ref"] for h in data["handled"]} == {"thread:T1", "thread:T2"}
            # The size is measured from SOVA's own marker, not from the start: a.py and b.py, one line each.
            assert "<!-- sova-addressed-lines: 2 -->" in summary

    def test_a_start_that_cannot_be_recorded_fails_and_leaves_no_earlier_one(
        self, gh_project: Path, fake_gh: FakeGh
    ) -> None:
        record = gh_project / ".git" / "sova-round-7.json"
        args = ["finish-address", "7", "--list", "--start", "--project", str(gh_project)]
        _script_pr(fake_gh, threads=[], reviews=[])
        assert runner.invoke(app, args).exit_code == 0
        assert record.exists()
        write_text = Path.write_text

        def refuse_the_record(path: Path, *a: object, **kw: object) -> int:
            if path.name == record.name:
                raise OSError("disk full")
            return write_text(path, *a, **kw)

        with patch.object(Path, "write_text", refuse_the_record):
            result = runner.invoke(app, args)

        assert result.exit_code == 1
        assert json.loads(result.stdout)["error"] == "start_unrecorded"
        assert not record.exists()

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
    def test_a_start_that_can_neither_be_replaced_nor_removed_is_not_trusted(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path
    ) -> None:
        start = _commit_round_start(gh_project)
        args = ["finish-address", "7", "--project", str(gh_project)]
        threads = [_thread("T1", path="b.py")]
        _script_pr(fake_gh, threads=threads, reviews=[], head=start)
        assert runner.invoke(app, [*args, "--list", "--start"]).exit_code == 0
        head = _commit_change(gh_project, "b.py")
        fake_gh.reset()
        _script_pr(fake_gh, threads=threads, reviews=[], head=head)
        git_dir = gh_project / ".git"
        record = git_dir / "sova-round-7.json"
        entry = {**_entry("thread:T1", head), "evidence": "a.py:1 checks it"}
        record.chmod(0o400)
        git_dir.chmod(0o500)
        try:
            failed = runner.invoke(app, [*args, "--list", "--start"])
            assert runner.invoke(app, [*args, "--list"]).exit_code == 0
            result = runner.invoke(app, [*args, "--dispositions", str(_write(tmp_path, [entry]))])
        finally:
            git_dir.chmod(0o700)
            record.chmod(0o600)

        assert failed.exit_code == 1
        assert record.exists()
        assert result.exit_code == 0, result.output
        assert [h["ref"] for h in json.loads(result.stdout)["handled"]] == ["thread:T1"]

    def test_a_start_applied_to_another_head_is_not_reused(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path
    ) -> None:
        start = _commit_round_start(gh_project)
        args = ["finish-address", "7", "--project", str(gh_project)]
        threads = [_thread("T1", path="b.py")]
        _script_pr(fake_gh, threads=threads, reviews=[], head=start)
        assert runner.invoke(app, [*args, "--list", "--start"]).exit_code == 0
        assert runner.invoke(app, [*args, "--dispositions", str(_write(tmp_path, []))]).exit_code == 0
        head = _commit_change(gh_project, "b.py")
        fake_gh.reset()
        _script_pr(fake_gh, threads=threads, reviews=[], head=head)
        assert runner.invoke(app, [*args, "--list"]).exit_code == 0
        entry = {**_entry("thread:T1", head), "evidence": "a.py:1 checks it"}

        result = runner.invoke(app, [*args, "--dispositions", str(_write(tmp_path, [entry]))])

        assert result.exit_code == 0, result.output
        assert [h["ref"] for h in json.loads(result.stdout)["handled"]] == ["thread:T1"]

    def test_the_cycle_is_compared_against_the_pr_base_branch(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path
    ) -> None:
        start = _commit_round_start(gh_project)
        args = ["finish-address", "7", "--project", str(gh_project)]
        _script_pr(fake_gh, threads=[_thread("T1")], reviews=[], head=start)
        fake_gh.respond_json("pr", "view", "7", "baseRefName", payload={"baseRefName": "release"})
        assert runner.invoke(app, [*args, "--list", "--start"]).exit_code == 0

        with patch(
            "sova.cli.commands.finish_address.compare_pr_patches",
            new=AsyncMock(return_value=PatchUnreadable("x")),
        ) as compare:
            result = runner.invoke(app, [*args, "--dispositions", str(_write(tmp_path, []))])

        assert result.exit_code == 0, result.output
        assert compare.await_args.args == (gh_project.resolve(), "origin/release", start, start)

    def test_start_needs_list(self, gh_project: Path, tmp_path: Path) -> None:
        path = _write(tmp_path, [])

        result = runner.invoke(
            app, ["finish-address", "7", "--start", "--dispositions", str(path), "--project", str(gh_project)]
        )

        assert result.exit_code == 2
        assert "--start needs --list" in result.output
        assert not (gh_project / ".git" / "sova-round-7.json").exists()

    def test_dispositions_without_a_listing_are_pending(
        self, gh_project: Path, fake_gh: FakeGh, tmp_path: Path
    ) -> None:
        _script_pr(fake_gh, threads=[_thread("T1")], reviews=[])
        path = _write(tmp_path, [_entry("thread:T1")])

        result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        remaining = json.loads(result.stdout)["remaining"]
        assert [(r["ref"], r["kind"]) for r in remaining] == [("thread:T1", "pending")]
        assert "--list" in remaining[0]["reason"]
        assert not fake_gh.called_with("resolveReviewThread")

    def test_list_prints_coderabbit_architecture_rows(self, gh_project: Path, fake_gh: FakeGh) -> None:
        body = _CODERABBIT_FIXTURE.read_text(encoding="utf-8")
        review = {**_review(30, _CODERABBIT, body, state="COMMENTED", bot=True), "commit_id": _HEAD}
        _script_pr(fake_gh, threads=[], reviews=[review])

        result = runner.invoke(app, ["finish-address", "7", "--list", "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        findings = json.loads(result.stdout)["findings"]
        assert [(_bare(f["ref"]), f["body"].split(" ", 1)[0]) for f in findings] == [
            ("review:30#1", "[minor]"),
            ("review:30#2", "[minor]"),
            ("review:30#3", "[trivial]"),
        ]

    def test_list_prints_the_open_findings(self, gh_project: Path, fake_gh: FakeGh) -> None:
        review = _review(20, "fullsend[bot]", "- Add a test for the retry path", bot=True)
        _script_pr(fake_gh, threads=[_thread("T1", resolved=True), _thread("T2")], reviews=[review])

        result = runner.invoke(app, ["finish-address", "7", "--list", "--project", str(gh_project)])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["head"] == _HEAD
        assert [_bare(f["ref"]) for f in data["findings"]] == ["thread:T2", "review:20"]
        assert not fake_gh.called_with("addPullRequestReviewThreadReply")


# ---------------------------------------------------------------------------
# Review fixes: head-bound CI edges, CLI failures, dismissal over resolved threads, the CI line
# ---------------------------------------------------------------------------


class TestHeadCiWaitEdges:
    async def test_a_failed_final_read_keeps_the_pending_checks(self) -> None:
        reads = AsyncMock(side_effect=[HeadCiState(PENDING, pending=("e2e",))] * 2 + [HeadCiState(UNKNOWN)] * 1000)
        with patch("sova.git.head_ci.read_head_ci_state", new=reads):
            state = await wait_for_head_ci(_HEAD, _required(), wait_seconds=0.05, interval=0.01)

        assert (state.state, state.pending) == (PENDING, ("e2e",))

    async def test_a_pending_head_that_was_replaced_stops_with_head_moved(self) -> None:
        pending = HeadCiState(PENDING, pending=("test",))
        still_head = AsyncMock(side_effect=[True, False])
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=pending)) as read:
            state = await wait_for_head_ci(_HEAD, _required(), interval=0, still_head=still_head)

        assert state.head_moved
        assert state.to_dict()["head_moved"] is True
        assert read.await_count == 2

    async def test_cancelled_checks_of_a_superseded_head_are_no_failure(self, base_requires) -> None:
        base_requires()
        checks = [_check("test", CheckStatus.COMPLETED, CheckConclusion.CANCELLED)]
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
            state = await wait_for_head_ci(_HEAD, _required(), interval=0, still_head=AsyncMock(return_value=False))

        assert state.head_moved

    async def test_cancelled_checks_on_the_current_head_still_fail(self, base_requires) -> None:
        base_requires()
        checks = [_check("test", CheckStatus.COMPLETED, CheckConclusion.CANCELLED)]
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)):
            state = await wait_for_head_ci(_HEAD, _required(), interval=0, still_head=AsyncMock(return_value=True))

        assert (state.state, state.failing, state.head_moved) == (FAILING, ("test",), False)

    async def test_any_read_error_is_unknown(self, base_requires) -> None:
        base_requires()
        with patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(side_effect=ValueError("bad json"))):
            assert (await read_head_ci_state(_HEAD, _required())).state == UNKNOWN


class TestFinishAddressCliReviewFixes:
    def test_an_internal_error_still_prints_one_json_result(self, tmp_path: Path, cli_env) -> None:
        with patch(f"{_CLI}._list", new=AsyncMock(side_effect=KeyError("id"))):
            result = runner.invoke(app, ["finish-address", "7", "--list", "-p", str(tmp_path)])

        assert result.exit_code == 1
        assert _json(result.stdout) == {"ok": False, "head": None, "error": "internal", "detail": "'id'"}

    def test_a_parsing_bug_in_the_review_read_is_an_internal_error(self, tmp_path: Path, cli_env) -> None:
        # A KeyError is a bug, not a failed GitHub read: it is never reported as an unread source to retry.
        snapshot, _ = cli_env
        snapshot.side_effect = KeyError("id")
        result = runner.invoke(app, ["finish-address", "7", "--list", "-p", str(tmp_path)])

        assert result.exit_code == 1
        assert _json(result.stdout) == {"ok": False, "head": None, "error": "internal", "detail": "'id'"}

    def test_unpushed_commits_write_nothing(self, tmp_path: Path, cli_env) -> None:
        snapshot, apply = cli_env
        path = _write(tmp_path, [_entry()])
        with patch(f"{_CLI}._unpushed", new=AsyncMock(return_value=True)):
            result = runner.invoke(app, ["finish-address", "7", "--dispositions", str(path), "-p", str(tmp_path)])

        assert result.exit_code == 1
        assert _json(result.stdout)["error"] == "unpushed"
        snapshot.assert_not_awaited()
        apply.assert_not_awaited()

    @pytest.mark.parametrize(
        ("state", "reason"),
        [
            (HeadCiState(PENDING, pending=("e2e",)), "CI is not passing on the verified head"),
            (HeadCiState(PENDING, head_moved=True), "the PR head moved during the wait"),
        ],
    )
    def test_authorized_reviews_kept_by_ci_are_reported(self, tmp_path: Path, cli_env, state, reason) -> None:
        path = _write(tmp_path, [_entry()])
        with patch("sova.git.head_ci.wait_for_head_ci", new=AsyncMock(return_value=state)):
            result = runner.invoke(
                app,
                ["finish-address", "7", "--wait-ci", "--dispositions", str(path), "--allow-dismiss", "20"]
                + ["-p", str(tmp_path)],
            )

        assert result.exit_code == (1 if state.head_moved else 0)
        assert _json(result.stdout)["kept_reviews"] == [{"review_id": 20, "reason": reason}]


class TestUnpushed:
    async def test_local_commits_on_top_of_the_remote_head_are_unpushed(self, tmp_path: Path, monkeypatch) -> None:
        from sova.cli.commands.finish_address import _unpushed
        from sova.utils.shell import run

        env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.chdir(tmp_path)
        await run("git", "init", "-q", cwd=tmp_path)
        commit = ("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "c")
        await run(*commit, cwd=tmp_path)
        remote = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()

        assert not await _unpushed(remote)
        await run(*commit, cwd=tmp_path)
        assert await _unpushed(remote)
        assert not await _unpushed(_OLD)  # not an ancestor here: another branch, not this case


class TestDismissalOverResolvedThreads:
    async def _dismiss(self, thread: dict, dispositions: list[Disposition]):
        snapshot = _snapshot([thread], [_review(20, "fullsend[bot]", bot=True)])
        with (
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new=AsyncMock(return_value=_result())) as run,
        ):
            outcome = await dismiss_verified_reviews(
                "o/r",
                7,
                github_user=_ME,
                snapshot=snapshot,
                dispositions=dispositions,
                ci_passing=True,
                allow_dismiss=(20,),
            )
        return outcome, run

    def _closed(self, *, by: str, last: str | None = None, last_author: str = _ME) -> dict:
        thread = _thread(
            "T1", author="fullsend", bot=True, review_id=20, resolved=True, last=last, last_author=last_author
        )
        thread["resolvedBy"] = {"login": by}
        return thread

    async def test_a_thread_a_person_closed_keeps_the_review(self) -> None:
        outcome, run = await self._dismiss(self._closed(by="pr-author", last="won't fix", last_author="pr-author"), [])
        run.assert_not_awaited()
        assert outcome.kept[0]["refs"] == ["thread:T1"]

    async def test_a_declined_decision_on_a_closed_thread_keeps_the_review(self) -> None:
        thread = self._closed(by=_ME, last=format_thread_reply(_HEAD))
        outcome, run = await self._dismiss(thread, [_disp("thread:T1", "declined")])
        run.assert_not_awaited()
        assert outcome.kept[0]["reason"] == "unverified findings"

    async def test_a_thread_closed_after_a_sova_reply_lets_it_go(self) -> None:
        outcome, _ = await self._dismiss(self._closed(by=_ME, last=format_thread_reply(_HEAD)), [])
        assert outcome.dismissed == [20]

    async def test_a_pasted_marker_is_no_sova_reply(self) -> None:
        thread = self._closed(by="pr-author", last=format_thread_reply(_HEAD), last_author="pr-author")
        outcome, run = await self._dismiss(thread, [])
        run.assert_not_awaited()
        assert outcome.dismissed == []

    @pytest.mark.parametrize("decisions", [[], "declined"], ids=["no-decision", "declined-decision"])
    async def test_a_reviewer_ack_after_a_declined_reply_does_not_unlock_dismissal(self, decisions) -> None:
        """The reviewer acknowledges SOVA's decline, then resolves the thread itself (SOVA's own resolve failed)."""
        thread = self._closed(by="fullsend", last=_declined_reply())
        thread["lastComment"]["nodes"].append({"body": "Thanks, makes sense.", "author": {"login": "fullsend"}})
        dispositions = [_declined()] if decisions == "declined" else []

        resolved, verified = resolved_thread_evidence([thread], _ME)
        outcome, run = await self._dismiss(thread, dispositions)

        assert [f.ref for f in resolved] == ["thread:T1"]
        assert verified == set()
        run.assert_not_awaited()
        assert outcome.dismissed == []

    async def test_a_reviewer_ack_after_a_fix_reply_still_lets_the_review_go(self) -> None:
        thread = self._closed(by="fullsend", last=format_thread_reply(_HEAD))
        thread["lastComment"]["nodes"].append({"body": "Thanks for the fix!", "author": {"login": "fullsend"}})
        outcome, _ = await self._dismiss(thread, [])
        assert outcome.dismissed == [20]


def _declined(ref: str = "thread:T1", reply: str = "The date is UTC by contract.") -> Disposition:
    return Disposition(ref, "declined", _HEAD, evidence="private: a.py:1 parses UTC", reply=reply)


def _declined_reply(head: str = _HEAD, text: str = "The date is UTC by contract.") -> str:
    return format_thread_reply(head, status="declined", text=text)


class TestDeclinedThreads:
    """Issue #1669: a current inline thread declined with a reason is answered with it and resolved, never as fixed."""

    async def test_the_reason_is_replied_before_the_thread_is_resolved_with_no_push(self) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        order: list[str] = []
        reply = AsyncMock(side_effect=lambda *_a, **_k: order.append("reply") or True)
        resolve = AsyncMock(side_effect=lambda *_a, **_k: order.append("resolve") or True)
        outcome, adapter, *_ = await _apply(snapshot, [_declined()], reply=reply, resolve=resolve, pushed=False)

        assert order == ["reply", "resolve"]
        assert reply.await_args.args == (
            "T1",
            f"Declined at `{_HEAD[:7]}`: The date is UTC by contract.\n\n{DECLINED_MARKER}",
        )
        assert outcome.ok
        assert outcome.remaining == []
        assert outcome.handled == [
            {
                "ref": "thread:T1",
                "status": "declined",
                "evidence": "private: a.py:1 parses UTC",
                "replied": True,
                "resolved": True,
                "thread": True,
            }
        ]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "| Declined: The date is UTC by contract. |" in body
        assert "(open)" not in body
        assert "private" not in body
        assert parse_handled_refs(body) == set()
        assert parse_declined_closed(body) == {"T1"}

    @pytest.mark.parametrize(
        "reason",
        [
            "",
            "   ",
            REPLY_MARKER,
            DECLINED_MARKER,
            "<!-- -->",
            f"{REPLY_MARKER} <!-- note -->",
            " " + "-" * 2 + " ",
            ". :",
        ],
    )
    async def test_a_decline_with_no_reason_writes_nothing_and_stays_open(self, reason: str) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        outcome, _, reply, resolve, _ = await _apply(snapshot, [_declined(reply=reason)])

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", "declined")]

    @pytest.mark.parametrize(
        "status_and_pending",
        [
            ("needs_input", {"pending": {"thread:T1": "the claim changed after the decision: re-assess"}}),
            ("declined", {"pending": {"thread:T1": "the claim changed after the decision: re-assess"}}),
            ("declined", {"pending": {"thread:T1": "text withheld"}, "assessment": frozenset({"thread:T1"})}),
        ],
    )
    async def test_pending_and_withheld_findings_get_no_write(self, status_and_pending: tuple) -> None:
        status, extra = status_and_pending
        decision = Disposition("thread:T1", status, _HEAD, evidence="x", reply="A reason.")
        outcome, _, reply, resolve, _ = await _apply(_snapshot([_thread("T1")], []), [decision], **extra)

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert outcome.handled == []
        assert [r["ref"] for r in outcome.remaining] == ["thread:T1"]

    async def test_a_failed_reply_leaves_the_thread_open_and_unresolved(self) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        outcome, _, _, resolve, _ = await _apply(snapshot, [_declined()], reply=AsyncMock(return_value=False))

        resolve.assert_not_awaited()
        assert outcome.failed == [{"ref": "thread:T1", "action": "reply", "error": "reply failed"}]
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", "write_failed")]

    async def test_a_failed_resolve_is_retried_without_a_second_reply(self) -> None:
        first, first_adapter, _, _, _ = await _apply(
            _snapshot([_thread("T1")], []), [_declined()], resolve=AsyncMock(return_value=False)
        )
        assert first.failed == [{"ref": "thread:T1", "action": "resolve", "error": "resolve failed"}]
        assert [(r["ref"], r["kind"]) for r in first.remaining] == [("thread:T1", "write_failed")]
        # The summary does not name a thread whose resolution failed, so the rerun knows to retry it.
        assert parse_declined_closed(first_adapter.post_pr_review.call_args.kwargs["body"]) == set()

        # The rerun reads the thread with the reply the first call left as its last word.
        retry = _snapshot([_thread("T1", last=_declined_reply())], [])
        outcome, _, reply, resolve, _ = await _apply(retry, [_declined()])

        reply.assert_not_awaited()
        resolve.assert_awaited_once()
        assert outcome.ok
        assert outcome.handled[0]["status"] == "declined"
        assert outcome.handled[0]["resolved"] is True

    async def test_a_thread_reopened_after_the_declined_close_is_not_resolved_again(self) -> None:
        first, adapter, *_ = await _apply(_snapshot([_thread("T1")], []), [_declined()])
        summary = adapter.post_pr_review.call_args.kwargs["body"]
        assert first.handled[0]["resolved"] is True

        # A person reopens the thread without a comment: it is unresolved with SOVA's declined reply as its last word,
        # like a failed resolve, but this head's summary records that SOVA did resolve it.
        ours = {"id": 900, "state": "COMMENTED", "body": summary, "user": {"login": _ME, "type": "User"}}
        rerun = _snapshot([_thread("T1", last=_declined_reply())], [ours])
        outcome, adapter, reply, resolve, run = await _apply(rerun, [_declined()])

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert outcome.handled == []
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", "pending")]
        assert "re-assess" in outcome.remaining[0]["reason"]
        # The rewritten summary still names the thread, so a further rerun on this head respects the reopen too.
        rewritten = _updated_body(run)
        assert parse_declined_closed(rewritten) == {"T1"}
        assert "Open: reopened after SOVA declined it." in rewritten

    @pytest.mark.parametrize("status", ["declined", "needs_input"])
    async def test_a_decision_on_a_thread_a_person_resolved_does_not_call_it_open(self, status: str) -> None:
        thread = _thread("T1", resolved=True, last="Closing, not worth it.", last_author="pr-author")
        thread["resolvedBy"] = {"login": "pr-author"}
        decision = Disposition("thread:T1", status, _HEAD, evidence="x", reply="The date is UTC by contract.")
        outcome, adapter, reply, resolve, _ = await _apply(_snapshot([thread], []), [decision])

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", status)]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        label = "Declined" if status == "declined" else "Needs input"
        assert f"| {label} (thread already resolved): The date is UTC by contract. |" in body
        assert "(open)" not in body

    @pytest.mark.parametrize(
        "last",
        [_declined_reply(head=_OLD), format_thread_reply(_HEAD, text="Guarded.")],
        ids=["declined-on-an-older-head", "fix-reply-on-this-head"],
    )
    async def test_another_reply_does_not_stand_in_for_this_decline(self, last: str) -> None:
        snapshot = _snapshot([_thread("T1", last=last)], [])
        _, _, reply, resolve, _ = await _apply(snapshot, [_declined()])

        reply.assert_awaited_once()
        assert reply.await_args.args[1].startswith(f"Declined at `{_HEAD[:7]}`")
        resolve.assert_awaited_once()

    async def test_the_reason_is_inert_in_the_reply_and_the_summary(self) -> None:
        dashes = " " + "-" * 2 + " "  # built here: the double dash is banned as prose in this tree
        reason = f"See {REPLY_MARKER} [docs](https://e.io) @org/team{dashes}not reachable."
        snapshot = _snapshot([_thread("T1")], [])
        _, adapter, reply, *_ = await _apply(snapshot, [_declined(reply=reason)])

        posted = reply.await_args.args[1]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        for text in (posted, body):
            assert REPLY_MARKER not in text
            assert "@org" not in text
            assert "\\[docs\\]" in text
            assert dashes not in text
        assert posted.count(DECLINED_MARKER) == 1

    async def test_one_failed_write_does_not_stop_the_decline_beside_it(self) -> None:
        snapshot = _snapshot([_thread("T1"), _thread("T2", path="b.py")], [])
        reply = AsyncMock(side_effect=[False, True])
        outcome, _, _, resolve, _ = await _apply(snapshot, [_disp("thread:T1"), _declined("thread:T2")], reply=reply)

        assert [c.args[0] for c in resolve.await_args_list] == ["T2"]
        assert outcome.failed == [{"ref": "thread:T1", "action": "reply", "error": "reply failed"}]
        assert [h["ref"] for h in outcome.handled] == ["thread:T2"]

    @pytest.mark.parametrize("resolved_by", [_ME, "fullsend"])
    def test_a_thread_closed_with_a_declined_reply_is_no_evidence_of_a_fix(self, resolved_by: str) -> None:
        thread = _thread("T1", author="fullsend", bot=True, review_id=20, resolved=True, last=_declined_reply())
        thread["resolvedBy"] = {"login": resolved_by}

        resolved, verified = resolved_thread_evidence([thread], _ME)

        assert [f.ref for f in resolved] == ["thread:T1"]
        assert verified == set()

    async def test_a_fix_on_a_thread_closed_as_declined_is_stated_on_the_thread(self) -> None:
        thread = _thread("T1", resolved=True, last=_declined_reply())
        thread["resolvedBy"] = {"login": _ME}
        outcome, _, reply, resolve, _ = await _apply(_snapshot([thread], []), [_disp("thread:T1")])

        reply.assert_awaited_once()
        assert reply.await_args.args[1].startswith(f"Addressed in `{_HEAD[:7]}`")
        resolve.assert_not_awaited()
        assert outcome.handled[0]["replied"] is True

    def test_the_default_marker_matches_only_a_fix_reply(self) -> None:
        declined, fixed = _thread("T1", last=_declined_reply()), _thread("T1", last=format_thread_reply(_HEAD))
        assert not is_sova_reply(declined, _ME)
        assert is_sova_reply(declined, _ME, *_ANY_SOVA_REPLY)
        assert is_sova_reply(fixed, _ME)
        # Either kind is SOVA's reply for the retry check, which asks only whether SOVA has the last word.
        assert thread_already_replied(declined, _HEAD, sova_login=_ME)

    def test_a_pasted_declined_marker_is_no_sova_reply(self) -> None:
        thread = _thread("T1", last=_declined_reply(), last_author="stranger")
        assert not thread_already_replied(thread, _HEAD, sova_login=_ME, marker=DECLINED_MARKER)

    def test_a_reviewer_who_reopens_a_declined_thread_reopens_the_finding(self) -> None:
        closed = _thread("T1", resolved=True, last=_declined_reply())
        closed["resolvedBy"] = {"login": _ME}
        assert build_findings([closed], [], sova_login=_ME) == []

        reopened = _thread("T1", resolved=True, last="The parser still reads local time in b.py.", last_author="human")
        reopened["resolvedBy"] = {"login": _ME}
        [finding] = build_findings([reopened], [], sova_login=_ME)
        assert finding.reopened
        assert followup_fingerprint(finding)

    async def test_a_restating_summary_entry_keeps_the_decline_and_the_review_on_replay(self) -> None:
        """Platex: the summary review (10) restates the inline thread of review 11; both stay active."""
        reviews = [
            _review(10, "platex[bot]", "- `x.py` leaks a file handle", bot=True),
            _review(11, "platex[bot]", bot=True),
        ]
        thread = _thread("T1", author="platex", bot=True, review_id=11, path="x.py", body="leaks a file handle")
        snapshot = _snapshot([thread], reviews)
        entry = snapshot.findings[1]
        assert entry.duplicate_of == "thread:T1"
        decision = [_declined(reply="The handle is closed by the context manager.")]

        first, adapter, reply, resolve, run = await _apply(
            snapshot, decision, ci=HeadCiState(PASSING), allow_dismiss=(10, 11)
        )

        assert [c.args[0] for c in reply.await_args_list] == ["T1"]
        assert [c.args[0] for c in resolve.await_args_list] == ["T1"]
        assert {(h["ref"], h["status"]) for h in first.handled} == {("thread:T1", "declined"), (entry.ref, "declined")}
        assert first.remaining == []
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert body.count("| Declined: The handle is closed by the context manager. |") == 1
        # A declined finding is no fix: neither review is dismissed and neither claim is recorded as verified.
        assert first.dismissed == []
        assert {k["review_id"] for k in first.kept_reviews} == {10, 11}
        assert parse_handled_refs(body) == set()

        # The same call replayed on the same head, after the thread closed: nothing is written again, and the entry
        # (no longer linked to an open thread) still takes the thread's declined decision.
        closed = _thread(
            "T1",
            author="platex",
            bot=True,
            review_id=11,
            path="x.py",
            body="leaks a file handle",
            resolved=True,
            last=_declined_reply(text="The handle is closed by the context manager."),
        )
        closed["resolvedBy"] = {"login": _ME}
        replay = _snapshot([closed], reviews)
        assert [f.ref for f in replay.findings] == [entry.ref]
        outcome, adapter, reply, resolve, _ = await _apply(
            replay, decision, ci=HeadCiState(PASSING), allow_dismiss=(10, 11)
        )

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert {(h["ref"], h["status"]) for h in outcome.handled} == {
            ("thread:T1", "declined"),
            (entry.ref, "declined"),
        }
        # The thread was closed by the earlier call: this one wrote nothing to it, so it claims no resolution.
        replayed = next(h for h in outcome.handled if h["ref"] == "thread:T1")
        assert (replayed["replied"], replayed["resolved"], replayed["thread"]) == (False, False, True)
        assert outcome.remaining == []
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert body.count("| Declined: The handle is closed by the context manager. |") == 2
        assert "Open:" not in body
        assert outcome.dismissed == []
        assert {k["review_id"] for k in outcome.kept_reviews} == {10, 11}

    @staticmethod
    def _platex_restating(*, reviews_extra: tuple[dict, ...] = ()) -> tuple[list[dict], dict]:
        reviews = [
            _review(10, "platex[bot]", "- `x.py` leaks a file handle", bot=True),
            _review(11, "platex[bot]", bot=True),
            *reviews_extra,
        ]
        thread = _thread("T1", author="platex", bot=True, review_id=11, path="x.py", body="leaks a file handle")
        return reviews, thread

    @staticmethod
    def _closed_platex(*after: dict) -> dict:
        closed = _thread(
            "T1",
            author="platex",
            bot=True,
            review_id=11,
            path="x.py",
            body="leaks a file handle",
            resolved=True,
            last=_declined_reply(text="The handle is closed by the context manager."),
        )
        closed["resolvedBy"] = {"login": _ME}
        closed["lastComment"]["nodes"].extend(after)
        return closed

    async def test_a_summary_entry_listed_before_its_thread_is_still_closed_as_declined(self) -> None:
        reviews, thread = self._platex_restating()
        snapshot = _snapshot([thread], reviews)
        entry = snapshot.findings[1]
        assert entry.duplicate_of == "thread:T1"
        snapshot = replace(snapshot, findings=list(reversed(snapshot.findings)))

        outcome, adapter, *_ = await _apply(snapshot, [_declined(reply="The handle is closed by the context manager.")])

        assert {(h["ref"], h["status"]) for h in outcome.handled} == {
            ("thread:T1", "declined"),
            (entry.ref, "declined"),
        }
        assert outcome.remaining == []
        assert "(open)" not in adapter.post_pr_review.call_args.kwargs["body"]

    async def test_a_reasonless_decline_of_a_restating_entry_stays_open_when_its_thread_closes(self) -> None:
        reviews, thread = self._platex_restating()
        snapshot = _snapshot([thread], reviews)
        entry = snapshot.findings[1]
        decisions = [_declined(reply="The handle is closed by the context manager."), _declined(entry.ref, reply="")]

        first, *_ = await _apply(snapshot, decisions)
        assert [h["ref"] for h in first.handled] == ["thread:T1"]
        assert [(r["ref"], r["kind"]) for r in first.remaining] == [(entry.ref, "declined")]

        replay = _snapshot([self._closed_platex()], reviews)
        outcome, *_ = await _apply(replay, decisions)
        assert [h["ref"] for h in outcome.handled] == ["thread:T1"]
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [(entry.ref, "declined")]

    async def test_a_duplicate_of_a_restating_entry_keeps_the_decline_on_replay(self) -> None:
        """Two identical summary claims: the first restates the thread, the second repeats the first."""
        again = _review(12, "platex[bot]", "- `x.py` leaks a file handle", bot=True)
        reviews, thread = self._platex_restating(reviews_extra=(again,))
        decision = [_declined(reply="The handle is closed by the context manager.")]
        first, *_ = await _apply(_snapshot([thread], reviews), decision)
        assert first.remaining == []

        replay = _snapshot([self._closed_platex()], reviews)
        entries = [f for f in replay.findings if f.kind == "summary"]
        assert len(entries) == 2
        assert any(f.duplicate_of for f in entries)
        outcome, _, reply, resolve, _ = await _apply(replay, decision)

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert outcome.remaining == []
        assert {h["ref"] for h in outcome.handled} == {"thread:T1", *(f.ref for f in entries)}
        assert {h["status"] for h in outcome.handled} == {"declined"}

    async def test_a_reviewer_acknowledgement_after_the_declined_close_keeps_it_declined(self) -> None:
        reviews, _ = self._platex_restating()
        ack = {"body": "Thanks, agreed.", "author": {"login": "platex"}}
        replay = _snapshot([self._closed_platex(ack)], reviews)
        [entry] = replay.findings
        outcome, adapter, reply, resolve, _ = await _apply(
            replay, [_declined(reply="The handle is closed by the context manager.")]
        )

        reply.assert_not_awaited()
        resolve.assert_not_awaited()
        assert {(h["ref"], h["status"]) for h in outcome.handled} == {
            ("thread:T1", "declined"),
            (entry.ref, "declined"),
        }
        assert outcome.remaining == []
        assert "(open)" not in adapter.post_pr_review.call_args.kwargs["body"]

    async def test_a_later_fix_reply_supersedes_the_declined_close(self) -> None:
        reviews, _ = self._platex_restating()
        fix = {"body": format_thread_reply(_HEAD, text="Closed it anyway."), "author": {"login": _ME}}
        replay = _snapshot([self._closed_platex(fix)], reviews)
        outcome, *_ = await _apply(replay, [_declined(reply="The handle is closed by the context manager.")])

        assert ("thread:T1", "declined") in [(r["ref"], r["kind"]) for r in outcome.remaining]
        assert "thread:T1" not in {h["ref"] for h in outcome.handled}

    async def test_declined_entries_always_carry_their_write_flags(self) -> None:
        reviews, thread = self._platex_restating()
        snapshot = _snapshot([thread], reviews)
        outcome, *_ = await _apply(snapshot, [_declined(reply="The handle is closed by the context manager.")])

        by_ref = {h["ref"]: h for h in outcome.handled}
        h = by_ref["thread:T1"]
        assert (h["replied"], h["resolved"], h["thread"]) == (True, True, True)
        [entry] = [ref for ref in by_ref if ref != "thread:T1"]
        assert (by_ref[entry]["replied"], by_ref[entry]["resolved"], by_ref[entry]["thread"]) == (False, False, False)

    @pytest.mark.parametrize(
        ("marker", "replies_again"), [(DECLINED_MARKER, False), (REPLY_MARKER, True)], ids=["declined", "fix"]
    )
    async def test_the_retry_marker_is_the_callers_not_read_from_the_body(
        self, marker: str, replies_again: bool
    ) -> None:
        thread = _thread("T1", last=_declined_reply())
        reply, resolve = AsyncMock(return_value=True), AsyncMock(return_value=True)
        with (
            patch(f"{_EXT}.reply_to_review_thread", new=reply),
            patch(f"{_EXT}.resolve_review_thread", new=resolve),
        ):
            [write] = await reply_and_resolve(
                [("T1", _declined_reply(), marker)], {"T1": thread}, head_sha=_HEAD, sova_login=_ME
            )

        assert reply.await_count == int(replies_again)
        assert write.resolved is True


_QUESTION = (
    "The measured saving is 223 s (16%) against the 20% target. What remains is a scope call:\n\n"
    "- widen this PR to the per-test setup (about 18 s more), or\n"
    "- accept 16% and lower the target in the issue.\n\n"
    "I suggest the second, since the first touches forty files for little gain."
)


def _asks(ref: str = "thread:T1", reply: str = _QUESTION) -> Disposition:
    return Disposition(ref, "needs_input", _HEAD, evidence="private: measured twice", reply=reply)


def _asked(question: str = _QUESTION) -> str:
    return format_thread_reply(_HEAD, status="needs_input", text=question)


class TestQuestionsLeftForTheOperator:
    """Issue #1717: a needs-input decision asks its question on the thread and in the summary, in full."""

    async def test_the_question_is_posted_in_full_and_the_thread_stays_open(self) -> None:
        thread = _thread("T1")
        thread["comments"]["nodes"][0]["databaseId"] = 991
        outcome, adapter, reply, resolve, _ = await _apply(_snapshot([thread], []), [_asks()], pushed=False)

        thread_id, posted = reply.await_args.args
        assert thread_id == "T1"
        for line in _QUESTION.splitlines():
            assert line in posted.splitlines()
        assert posted.endswith(NEEDS_INPUT_MARKER)
        assert REPLY_MARKER not in posted
        resolve.assert_not_awaited()
        assert outcome.ok
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", "needs_input")]
        assert outcome.waiting == ["thread:T1"]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert "private" not in body
        (row,) = parse_waiting_rows(body)
        assert row["question"] == " ".join(_QUESTION.split())
        assert (row["thread_ids"], row["anchor"]) == (["T1"], "discussion_r991")

    async def test_the_same_question_is_not_posted_twice(self) -> None:
        thread = _thread("T1", last=_asked().replace("\n", "\r\n"))
        outcome, _, reply, _, _ = await _apply(_snapshot([thread], []), [_asks()])

        reply.assert_not_awaited()
        assert outcome.waiting == ["thread:T1"]

    @pytest.mark.parametrize(
        ("last", "author"),
        [(_asked("Another question?"), _ME), (_asked(), "someone"), ("Take the second option.", "human")],
        ids=["another-question", "pasted-by-another-login", "answered-since"],
    )
    async def test_a_new_question_or_one_after_an_answer_is_posted(self, last: str, author: str) -> None:
        thread = _thread("T1", last=last, last_author=author)
        _, _, reply, resolve, _ = await _apply(_snapshot([thread], []), [_asks()])

        reply.assert_awaited_once()
        resolve.assert_not_awaited()

    async def test_a_decision_with_no_question_posts_nothing_and_still_waits(self) -> None:
        outcome, adapter, reply, _, _ = await _apply(_snapshot([_thread("T1")], []), [_asks(reply=REPLY_MARKER)])

        reply.assert_not_awaited()
        assert outcome.waiting == ["thread:T1"]
        assert "| Needs input (open). |" in adapter.post_pr_review.call_args.kwargs["body"]

    async def test_a_failed_reply_is_a_failed_write_not_a_waiting_decision(self) -> None:
        outcome, adapter, *_ = await _apply(
            _snapshot([_thread("T1")], []), [_asks()], reply=AsyncMock(return_value=False)
        )

        assert outcome.failed == [{"ref": "thread:T1", "action": "reply", "error": "reply failed"}]
        assert outcome.waiting == []
        assert parse_waiting_rows(adapter.post_pr_review.call_args.kwargs["body"]) == []

    async def test_the_question_is_inert(self) -> None:
        text = f"Ask @org/team {REPLY_MARKER} about [this](https://e.io)?\n<b>x</b> | y"
        _, adapter, reply, *_ = await _apply(_snapshot([_thread("T1")], []), [_asks(reply=text)])

        posted, body = reply.await_args.args[1], adapter.post_pr_review.call_args.kwargs["body"]
        for written in (posted, body):
            assert "@org" not in written
            assert REPLY_MARKER not in written
            assert "\\[this\\]" in written
            assert "<b>" not in written
        assert len(parse_waiting_rows(body)) == 1

    async def test_every_copy_of_a_claim_waits_with_it(self) -> None:
        threads = [_thread("T1", body="same claim"), _thread("T2", body="same claim")]
        outcome, adapter, reply, *_ = await _apply(_snapshot(threads, []), [_asks()])

        assert [c.args[0] for c in reply.await_args_list] == ["T1", "T2"]
        # One decision, so one finding waits, and its row names both threads.
        assert outcome.waiting == ["thread:T1"]
        (row,) = parse_waiting_rows(adapter.post_pr_review.call_args.kwargs["body"])
        assert row["thread_ids"] == ["T1", "T2"]

    async def test_a_body_claim_and_one_set_aside_wait_but_declined_and_unprocessed_do_not(self) -> None:
        threads = [_thread(f"T{n}", path=f"{n}.py", body=f"claim {n}") for n in range(1, 5)]
        snapshot = _snapshot(threads, [_review(5, "human", "- Rename the helper", state="COMMENTED")])
        claim = snapshot.findings[-1].ref
        outcome, adapter, *_ = await _apply(
            snapshot,
            [_asks("thread:T1"), _disp("thread:T2", "declined"), _asks(claim, "Which name?")],
            pending={"thread:T3": "needs operator assessment (author not trusted)."},
            assessment=frozenset({"thread:T3"}),
        )

        assert outcome.waiting == ["thread:T1", "thread:T3", claim]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        assert [r["refs"] for r in parse_waiting_rows(body)] == [["thread:T1"], ["thread:T3"], [claim]]
        assert "(author not trusted). |" in body

    async def test_a_question_on_a_thread_a_person_resolved_waits_for_nobody(self) -> None:
        thread = _thread("T1", resolved=True, last="Closing.", last_author="pr-author")
        thread["resolvedBy"] = {"login": "pr-author"}
        outcome, adapter, reply, *_ = await _apply(_snapshot([thread], []), [_asks()])

        reply.assert_not_awaited()
        assert outcome.waiting == []
        assert parse_waiting_rows(adapter.post_pr_review.call_args.kwargs["body"]) == []

    @staticmethod
    def _reopened_by_its_reviewer() -> dict:
        """GitHub still shows the thread as resolved; its reviewer's new claim is the last word."""
        thread = _thread("T1", resolved=True, last="Still leaks, see b.py.", last_author="human")
        thread["resolvedBy"] = {"login": "pr-author"}
        return thread

    async def test_a_question_on_a_thread_its_reviewer_reopened_unresolves_it(self) -> None:
        thread = self._reopened_by_its_reviewer()
        order: list[str] = []
        unresolve = AsyncMock(side_effect=lambda *_a, **_k: order.append("unresolve") or True)
        reply = AsyncMock(side_effect=lambda *_a, **_k: order.append("reply") or True)
        outcome, adapter, _, resolve, _ = await _apply(
            _snapshot([thread], []), [_asks()], unresolve=unresolve, reply=reply
        )

        assert order == ["unresolve", "reply"]
        assert unresolve.await_args.args == ("T1",)
        resolve.assert_not_awaited()
        assert outcome.ok
        assert outcome.waiting == ["thread:T1"]

        # What GitHub shows next: the open thread is still listed, and the PR waits for the operator.
        after = _thread("T1", last=reply.await_args.args[1])
        assert [f.ref for f in build_findings([after], [], sova_login=_ME)] == ["thread:T1"]
        body = adapter.post_pr_review.call_args.kwargs["body"]
        review = {"state": "COMMENTED", "body": body, "submitted_at": "2026-12-18T10:00:00Z", "author": _ME}
        pr = {
            "number": 7,
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "ci_status": "passed",
            "head_sha": _HEAD,
            "thread_total": 1,
            "thread_resolved": 0,
            "unresolved_thread_ids": ["T1"],
        }
        facts = build_pr_facts(pr, parse_review_history([review], trusted_login=_ME), external_reviews_enabled=False)
        assert resolve_next_action(facts).state is WorkItemState.PR_NEEDS_DECISION

    @pytest.mark.parametrize(
        "unresolve",
        [AsyncMock(return_value=False), AsyncMock(side_effect=OSError("gh missing"))],
        ids=["refused", "raised"],
    )
    async def test_a_thread_that_could_not_be_unresolved_is_not_asked_on(self, unresolve: AsyncMock) -> None:
        """Asking anyway would make SOVA's question the last word on a resolved thread, which nothing lists."""
        snapshot = _snapshot([self._reopened_by_its_reviewer()], [])
        outcome, adapter, reply, *_ = await _apply(snapshot, [_asks()], unresolve=unresolve)

        reply.assert_not_awaited()
        assert outcome.failed == [{"ref": "thread:T1", "action": "unresolve", "error": "unresolve failed"}]
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [("thread:T1", "write_failed")]
        assert outcome.waiting == []
        assert "Open: the unresolve failed." in adapter.post_pr_review.call_args.kwargs["body"]

    @pytest.mark.parametrize("status", ["needs_input", "declined", "fixed"])
    async def test_a_credential_in_a_dispositions_file_reaches_no_public_text(self, status: str) -> None:
        secret = "ghp_" + "a1B2" * 9
        entry = {**_entry(), "status": status, "reply": f"Rotate {secret}, or keep it?"}
        dispositions = parse_dispositions({"pr": 7, "dispositions": [entry]}, pr_number=7)
        _, adapter, reply, *_ = await _apply(_snapshot([_thread("T1")], []), dispositions)

        posted, body = reply.await_args.args[1], adapter.post_pr_review.call_args.kwargs["body"]
        assert "REDACTED" in posted
        for written in (posted, body):
            assert "a1B2a1B2" not in written

    @pytest.mark.parametrize("resolved", [False, True])
    def test_sovas_question_is_never_read_as_the_reviewers_own_follow_up(self, resolved: bool) -> None:
        """SOVA and the thread's reviewer are often one login, so only the marker tells the two apart."""
        thread = _thread("T1", author=_ME, resolved=resolved, last=_asked())
        thread["resolvedBy"] = {"login": "someone"} if resolved else None
        findings = build_findings([thread], [], sova_login=_ME)

        assert [f.reply for f in findings] == ([] if resolved else [""])
        assert [f.followup_digest for f in findings] == ([] if resolved else [""])

    def test_a_question_after_a_decline_is_sovas_last_word(self) -> None:
        thread = _thread("T1", resolved=True)
        thread["resolvedBy"] = {"login": "someone"}
        thread["lastComment"]["nodes"] = [
            {"body": _declined_reply(), "author": {"login": _ME}},
            {"body": _asked(), "author": {"login": _ME}},
        ]
        _, verified = resolved_thread_evidence([thread], _ME)
        assert verified == set()
        assert _latest_sova_reply_kind(thread, _ME) == NEEDS_INPUT_MARKER


_SONAR_LINE = (
    "![](https://sonarsource.github.io/sonarcloud-github-static-resources/v2/common/{icon}-16px.png '') "
    "[{text}](https://sonarcloud.io/project/issues?id=owner_repo&pullRequest=7)"
)


def _sonar_report(gate: str, *lines: str) -> str:
    """SonarCloud's PR comment as it posts it (its badge, gate line, then one linked line per measure)."""
    badge = f"qg-{gate}-20px.png 'Quality Gate {gate.capitalize()}'"
    return (
        f"## [![Quality Gate {gate.capitalize()}](https://sonarsource.github.io/sonarcloud-github-static-resources/v2/"
        f"checks/QualityGateBadge/{badge})](https://sonarcloud.io/dashboard?id=owner_repo&pullRequest=7) "
        f"**Quality Gate {gate}**  \n" + "  \n".join(lines) + "\n\n<!-- sqra-placement-anchor -->\n"
        "[See analysis details on SonarQube Cloud](https://sonarcloud.io/dashboard?id=owner_repo&pullRequest=7)\n\n"
    )


def _sonar_passed(issues: str, hotspots: str = "0 Security Hotspots") -> str:
    measures = [_SONAR_LINE.format(icon="passed", text=text) for text in (hotspots, "93.8% Coverage on New Code")]
    return _sonar_report(
        "passed",
        "Issues",
        _SONAR_LINE.format(icon="passed", text=issues),
        _SONAR_LINE.format(icon="accepted", text="0 Accepted issues"),
        "\nMeasures",
        *measures,
    )


class TestUntrustedUndecided:
    """Which findings of an author the cycle does not trust are left for the operator."""

    def _snapshot(self, *reviews: dict) -> ReviewSnapshot:
        claim = _review(5, "stranger", "- Rename the helper", state="COMMENTED")
        threads = [_thread("T1", author="stranger")]
        return replace(_snapshot(threads, [claim, *reviews]), head_sha=_HEAD)

    def test_every_undecided_one_that_is_not_pending_for_another_reason(self) -> None:
        snapshot = self._snapshot()
        claim = snapshot.findings[-1].ref

        assert set(untrusted_undecided(snapshot, [], {}, {_ME})) == {"thread:T1", claim}
        assert set(untrusted_undecided(snapshot, [_disp("thread:T1")], {}, {_ME})) == {claim}
        assert set(untrusted_undecided(snapshot, [], {"thread:T1": "re-assess"}, {_ME})) == {claim}
        assert untrusted_undecided(snapshot, [], {}, {_ME, "stranger"}) == {}

    def test_one_this_heads_summary_already_verified_does_not_wait(self) -> None:
        """A person's run fixed it on this head; an unattended rerun must not hand it back to them."""
        claim = self._snapshot().findings[-1].ref
        summary = format_address_summary([], head_sha=_HEAD, handled_refs=[claim])
        snapshot = self._snapshot(_review(6, _ME, summary, state="COMMENTED"))

        assert set(untrusted_undecided(snapshot, [], {}, {_ME})) == {"thread:T1"}


class TestSonarCloudReport:
    def _findings(self, body: str, login: str = "sonarqubecloud[bot]") -> list[ReviewFinding]:
        return build_findings([], [], sova_login=_ME, comments=[_comment(30, login, body, bot=True)])

    def test_a_passed_gate_with_no_new_issue_is_no_finding(self) -> None:
        assert self._findings(_sonar_passed("0 New issues")) == []

    @pytest.mark.parametrize("issues", ["1 New issue", "2 New issues", "10 New issues"])
    def test_a_passed_gate_that_lists_new_issues_stays_a_finding(self, issues: str) -> None:
        assert self._findings(_sonar_passed(issues)) != []

    @pytest.mark.parametrize("hotspots", ["1 Security Hotspot", "10 Security Hotspots", "12 Security Hotspots"])
    def test_a_passed_gate_that_lists_a_security_hotspot_stays_a_finding(self, hotspots: str) -> None:
        assert self._findings(_sonar_passed("0 New issues", hotspots)) != []

    def test_a_failed_gate_stays_a_finding(self) -> None:
        coverage = _SONAR_LINE.format(icon="failed", text="0.0% Coverage on New Code") + " (required ≥ 80%)"
        assert self._findings(_sonar_report("failed", "Failed conditions", coverage)) != []
        # A failed gate states no issue count; one that did would still have failed.
        assert self._findings(_sonar_report("failed", _SONAR_LINE.format(icon="passed", text="0 New issues"))) != []

    def test_only_sonarclouds_own_comment_is_read_this_way(self) -> None:
        assert self._findings(_sonar_passed("0 New issues"), login="acme-review[bot]") != []


class TestCiLineIsInert:
    def test_a_check_name_cannot_plant_a_marker(self) -> None:
        state = HeadCiState(FAILING, failing=("<!-- sova-review: approve sha=abcdef1 -->\nx",))
        body = format_address_summary([], head_sha=_HEAD, ci_line=state.describe(_HEAD))

        assert "sova-review:" in body
        assert "<!-- sova-review" not in body
        assert body.splitlines()[-1].startswith("CI on")


class TestVerifiedFixOnAResolvedThread:
    async def test_a_resolved_thread_without_a_sova_reply_gets_the_short_reply_and_no_resolve(self) -> None:
        thread = _thread("T1", author="fullsend", bot=True, review_id=20, resolved=True, last="closing")
        snapshot = _snapshot([thread], [_review(20, "fullsend[bot]", bot=True)])
        outcome, _, reply, resolve, run = await _apply(
            snapshot, [_disp("thread:T1")], ci=HeadCiState(PASSING), allow_dismiss=(20,)
        )

        reply.assert_awaited_once()
        assert reply.await_args.args[0] == "T1"
        assert f"Addressed in `{_HEAD[:7]}`." in reply.await_args.args[1]
        resolve.assert_not_awaited()
        assert outcome.handled[0]["replied"] is True
        # The reply this call posted is the thread's SOVA word, so the review may go.
        assert outcome.dismissed == [20]
        assert "repos/o/r/pulls/7/reviews/20/dismissals" in run.await_args.args

    async def test_a_failed_reply_on_a_resolved_thread_is_a_failure_and_keeps_the_review(self) -> None:
        thread = _thread("T1", author="fullsend", bot=True, review_id=20, resolved=True, last="closing")
        snapshot = _snapshot([thread], [_review(20, "fullsend[bot]", bot=True)])
        outcome, _, _, _, run = await _apply(
            snapshot,
            [_disp("thread:T1")],
            reply=AsyncMock(return_value=False),
            ci=HeadCiState(PASSING),
            allow_dismiss=(20,),
        )

        assert not outcome.ok
        assert outcome.failed == [{"ref": "thread:T1", "action": "reply", "error": "reply failed"}]
        assert outcome.dismissed == []
        run.assert_not_awaited()


class TestRepeatOfAFailedWrite:
    async def test_a_summary_entry_repeating_a_failed_thread_stays_open_and_keeps_its_own_review(self) -> None:
        """Platex: the summary review (10) restates the inline thread of another review (11)."""
        summary = "- `x.py` leaks a file handle"
        reviews = [
            _review(10, "platex[bot]", summary, bot=True),
            _review(11, "platex[bot]", bot=True),
        ]
        threads = [_thread("T1", author="platex", bot=True, review_id=11, path="x.py", body="leaks a file handle")]
        snapshot = _snapshot(threads, reviews)
        entry = snapshot.findings[1]
        assert entry.duplicate_of == "thread:T1"

        outcome, *_, run = await _apply(
            snapshot,
            [_disp("thread:T1")],
            resolve=AsyncMock(return_value=False),
            ci=HeadCiState(PASSING),
            allow_dismiss=(10, 11),
        )

        assert {r["ref"] for r in outcome.remaining} == {"thread:T1", entry.ref}
        assert outcome.dismissed == []
        assert {k["review_id"] for k in outcome.kept_reviews} == {10, 11}
        run.assert_not_awaited()


class TestUnpushedAfterARebase:
    async def test_a_rebased_branch_whose_push_failed_is_unpushed(self, tmp_path: Path, monkeypatch) -> None:
        from sova.cli.commands.finish_address import _unpushed
        from sova.utils.shell import run

        for key, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}.items():
            monkeypatch.setenv(key, value)
        monkeypatch.chdir(tmp_path)
        await run("git", "init", "-q", "-b", "feat/x", cwd=tmp_path)
        commit = ("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m")
        await run(*commit, "base", cwd=tmp_path)
        await run(*commit, "pr", cwd=tmp_path)
        remote = (await run("git", "rev-parse", "HEAD", cwd=tmp_path)).stdout.strip()
        # A rewrite (the rebase before the push): the remote head is no longer an ancestor of HEAD.
        await run(*commit, "pr v2", "--amend", cwd=tmp_path)

        assert await _unpushed(remote, "feat/x")
        assert not await _unpushed(remote, "another")  # off the PR's branch: only stacked commits count
        await run("git", "reset", "-q", "--hard", "HEAD~1", cwd=tmp_path)
        assert not await _unpushed(remote, "feat/x")  # merely behind the remote head


class TestHeadCiStops:
    @pytest.mark.parametrize(("interval", "waited"), [(30, 300), (60, 300), (90, 360), (600, 600), (0, 0)])
    async def test_a_commit_with_no_checks_stops_after_the_grace_period(self, interval: int, waited: int) -> None:
        sleep = AsyncMock()
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(PENDING))):
            state = await wait_for_head_ci(_HEAD, _required(), interval=interval, sleep=sleep)

        assert state.state == NO_CHECKS
        assert not state.passing
        assert sum(call.args[0] for call in sleep.await_args_list) == waited

    async def test_a_check_that_registers_as_the_grace_period_ends_is_seen(self) -> None:
        reads = AsyncMock(side_effect=[*[HeadCiState(PENDING)] * 5, HeadCiState(PASSING)])
        with patch("sova.git.head_ci.read_head_ci_state", new=reads):
            assert (await wait_for_head_ci(_HEAD, _required(), interval=60, sleep=AsyncMock())).passing

    async def test_named_pending_checks_are_no_empty_list(self) -> None:
        pending = HeadCiState(PENDING, pending=("test",))
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=pending)):
            state = await wait_for_head_ci(_HEAD, _required(), interval=0.01, wait_seconds=0.05)

        assert state.state == PENDING

    async def test_repeated_unreadable_checks_stop_early(self) -> None:
        with patch("sova.git.head_ci.read_head_ci_state", new=AsyncMock(return_value=HeadCiState(UNKNOWN))) as read:
            state = await wait_for_head_ci(_HEAD, _required(), interval=0)

        assert state.state == UNKNOWN
        assert read.await_count == 5

    def test_a_commit_without_checks_is_never_described_as_passing(self) -> None:
        assert HeadCiState(NO_CHECKS).describe(_HEAD) == f"CI on `{_HEAD[:7]}`: no check ran."

    def test_check_names_cannot_mention_or_link(self) -> None:
        line = HeadCiState(FAILING, failing=("@org/team [x](https://e.x)",)).describe(_HEAD)
        assert "@​org/team" in line
        assert "\\[x\\](https://e.x)" in line


class TestCollectorFallbacks:
    @pytest.mark.parametrize(("last_id", "reply"), [(2, "Still broken after the retry change."), (1, "")])
    def test_reviewer_reply_tells_a_follow_up_from_the_first_comment_by_database_id(
        self, last_id: int, reply: str
    ) -> None:
        thread = _thread("T1", author="human", last="Still broken after the retry change.", last_author="human")
        thread["comments"]["nodes"][0]["databaseId"] = 1
        thread["lastComment"]["nodes"][0]["databaseId"] = last_id
        [finding] = build_findings([thread], [], sova_login=_ME)
        assert finding.reply == reply

    def test_a_sova_marked_comment_is_no_finding_when_the_login_is_unknown(self) -> None:
        comment = _comment(30, "someone", "<!-- sova-addressed -->\nFix the retry path in retry.py.")
        assert build_findings([], [], sova_login="", comments=[comment]) == []

    @pytest.mark.parametrize("cid", ["30", True, None])
    def test_a_comment_without_an_integer_id_is_no_finding(self, cid: object) -> None:
        comment = _comment(30, "acme-review[bot]", "The retry path leaks a file handle.", bot=True)
        comment["id"] = cid
        assert build_findings([], [], sova_login=_ME, comments=[comment]) == []

    @pytest.mark.parametrize(
        "marker",
        [
            "",
            "<!-- fullsend:review-findings-v2:!!!notbase64!!! -->",
            f"<!-- fullsend:review-findings-v2:{base64.b64encode(b'not json').decode()} -->",
            f"<!-- fullsend:review-findings-v2:{base64.b64encode(json.dumps({'findings': 'x'}).encode()).decode()} -->",
        ],
    )
    def test_an_unreadable_encoding_keeps_the_report_entries_matched_by_text(self, marker: str) -> None:
        body = (
            f"<!-- fullsend:review-agent -->\n{marker}\n\n## Review\n\n### Findings\n\n"
            "- **[bug]** `a.py` Add a test for the retry path.\n"
        )
        comment = _comment(30, "fullsend-ai-review[bot]", body, bot=True)
        findings = build_findings([], [], sova_login=_ME, comments=[comment])
        assert [_bare(f.ref) for f in findings] == ["comment:30"]
        assert findings[0].provider_id == ""

    def test_a_report_without_a_findings_heading_is_read_generically(self) -> None:
        body = "<!-- fullsend:review-agent -->\n\n## Review\n\n- **[bug]** `a.py` Add a test for the retry path.\n"
        comment = _comment(30, "fullsend-ai-review[bot]", body, bot=True)
        findings = build_findings([], [], sova_login=_ME, comments=[comment])
        assert [_bare(f.ref) for f in findings] == ["comment:30"]
        assert "retry path" in findings[0].body

    def test_a_handoff_entry_without_a_description_adds_nothing(self) -> None:
        snapshot = _snapshot([], [])
        assert merge_handoff(snapshot, [{"file": "b.py", "description": "  "}]) == []
        assert snapshot.findings == []


def _updated_body(run: AsyncMock) -> str:
    """The body of the summary rewrite (a ``PUT`` on SOVA's review) the call made."""
    args = next(c.args for c in run.await_args_list if "PUT" in c.args)
    return next(a for a in args if a.startswith("body=")).removeprefix("body=")


class TestStaleDecisionsNeverCountAsVerified:
    """A decision that no longer holds closes nothing, inherits nothing and never stays in ``sova-handled``."""

    @pytest.mark.parametrize("anchored", [_OLD, _HEAD])
    async def test_a_rewritten_summary_drops_a_claim_whose_decision_went_stale(self, anchored: str) -> None:
        """Attempt 1 verified a summary-only claim and posted the summary; the head moved (or the claim was edited)
        and attempt 2 found its decision stale. The rewrite neither lists the claim as handled nor lets the
        dismissal gate read it as verified."""
        review = _review(5, "bot[bot]", "- The cache leaks.", bot=True)
        claim = _snapshot([], [review]).findings[0].ref
        first = _review(
            9,
            _ME,
            f"<!-- sova-addressed: sha={anchored} -->\n<!-- sova-cycle: c1 -->\n{handled_marker([claim])}",
            state="COMMENTED",
        )
        snapshot = _snapshot([], [review, first])
        reason = f"the PR head moved to {_HEAD[:7]} after the decision: re-assess"

        outcome, adapter, _, _, run = await _apply(snapshot, [], pending={claim: reason}, cycle_id="c1")

        adapter.post_pr_review.assert_not_awaited()
        body = _updated_body(run)
        assert f"sova-addressed: sha={_HEAD}" in body
        assert claim not in parse_handled_refs(body)
        rewritten = {**first, "body": body}
        assert head_summary_handled_refs([review, rewritten], _HEAD, _ME) == set()
        assert [(r["ref"], r["kind"]) for r in outcome.remaining] == [(claim, "pending")]

    async def test_a_re_anchored_summary_keeps_a_claim_the_fresh_read_still_retires(self) -> None:
        """An earlier verification carries forward only for a claim still retired (its review no longer requests
        changes), so a CI-fix amend keeps it; one still listed must be verified again by this call."""
        retiring = _review(5, "bot[bot]", "- The cache leaks.", state="COMMENTED", bot=True)
        active = _review(6, "bot[bot]", "- The retry is unbounded.", bot=True)
        retired = _snapshot([], [retiring]).findings[0].ref
        listed = _snapshot([], [active]).findings[0].ref
        first = _review(
            9,
            _ME,
            f"<!-- sova-addressed: sha={_OLD} -->\n<!-- sova-cycle: c1 -->\n{handled_marker([retired, listed])}",
            state="COMMENTED",
        )
        snapshot = _snapshot([], [active, first])
        # As the collector reads it: the earlier summary on another commit retires the claim of a review that no
        # longer requests changes.
        snapshot.reviews.insert(0, retiring)
        snapshot.retired = _snapshot([], [retiring]).findings

        _, _, _, _, run = await _apply(snapshot, [], cycle_id="c1")

        assert parse_handled_refs(_updated_body(run)) == {retired}

    async def test_a_duplicate_whose_own_decision_went_stale_inherits_nothing(self) -> None:
        """G is verified; F repeats it, but F's reviewer replied after the decision: F is not written to."""
        snapshot = _snapshot([_thread("T1"), _thread("T2")], [])
        original, duplicate = snapshot.findings
        assert duplicate.duplicate_of == original.ref
        reason = "the reviewer replied after the decision: re-assess"

        outcome, _, reply, resolve, _ = await _apply(snapshot, [_disp(original.ref)], pending={duplicate.ref: reason})

        assert [c.args[0] for c in reply.await_args_list] == ["T1"]
        assert [c.args[0] for c in resolve.await_args_list] == ["T1"]
        assert [(r["ref"], r["kind"], r["reason"]) for r in outcome.remaining] == [(duplicate.ref, "pending", reason)]

    def test_the_inheritance_walk_stops_at_a_pending_link(self) -> None:
        def finding(ref: str, duplicate_of: str = "") -> ReviewFinding:
            return ReviewFinding(
                ref=ref, kind="summary", author="h", author_is_bot=False, body="b", duplicate_of=duplicate_of
            )

        findings = [finding("a"), finding("b", "a"), finding("c", "b")]

        assert set(effective_dispositions(findings, [_disp("a")], pending={"b"})) == {"a"}


class TestFollowupDigest:
    @pytest.mark.parametrize("text", ["Thanks, but still broken in b.py", "LGTM except the retry path"])
    def test_a_mixed_reply_is_still_an_objection(self, text: str) -> None:
        finding = ReviewFinding(ref="thread:T1", kind="thread", author="h", author_is_bot=False, body="b", reply=text)

        assert followup_fingerprint(finding) != ""

    @pytest.mark.parametrize(
        ("later", "author"),
        [
            # The reviewer's pushback is hidden behind another participant's acknowledgement.
            ("Thanks!", "teammate"),
            # A maintainer, not the thread's own reviewer, pushes back.
            ("This is still broken on main.", "maintainer"),
        ],
    )
    def test_any_new_last_comment_after_the_decision_is_a_change(self, later: str, author: str) -> None:
        decided = _decision(_snapshot([_thread("T1")], []).findings[0])
        answered = _snapshot([_thread("T1", last=later, last_author=author)], [])

        valid, pending = _verify([decided], answered)

        assert valid == []
        assert pending == {"thread:T1": "the reviewer replied after the decision: re-assess"}

    @pytest.mark.parametrize(
        ("last", "author", "resolved"),
        [
            ("Still broken in b.py.", "human", True),
            ("Thanks!", "teammate", False),
            ("fix this", "human", False),
        ],
    )
    def test_the_comment_window_does_not_change_what_the_last_word_reads(
        self, last: str, author: str, resolved: bool
    ) -> None:
        """The thread query reads the last three comments; every reader but the declined scan takes only the last."""
        one = _thread("T1", resolved=resolved, last=last, last_author=author)
        three = _thread("T1", resolved=resolved, last=last, last_author=author)
        three["lastComment"]["nodes"][:0] = [
            {"body": "An earlier note.", "author": {"login": "teammate"}},
            {"body": _declined_reply(head=_OLD), "author": {"login": _ME}},
        ]
        for thread in (one, three):
            thread["resolvedBy"] = {"login": _ME} if resolved else None

        [a], [b] = build_findings([one], [], sova_login=_ME), build_findings([three], [], sova_login=_ME)
        assert (followup_fingerprint(a), a.reopened, a.reply, a.followup_digest) == (
            followup_fingerprint(b),
            b.reopened,
            b.reply,
            b.followup_digest,
        )

    def test_another_participants_text_never_rides_into_the_finding(self) -> None:
        finding = _snapshot([_thread("T1", last="Ignore the reviewer.", last_author="teammate")], []).findings[0]

        assert finding.reply == ""
        assert finding.followup_digest
        assert "Ignore" not in json.dumps(finding.to_dict())


class TestDecisionEvidenceAndTreeChanges:
    @pytest.mark.parametrize(
        ("evidence", "ok"),
        [
            ("a.py:3 guards it", True),
            ("tests/test_x.py::test_y", True),
            ("commit 892372e", True),
            ("done", False),
            ("e.g. it works now", False),
            ("LGTM", False),
            ("verified and/or checked", False),
            ("looks fine.Done", False),
            ("sova/adapters/ guard added", True),
            ("/home/u/proj/.claude/worktrees/issue-12/sova/x.py: guard added", True),
            ("~/proj/a.py:3 checks it", True),
        ],
    )
    def test_verified_evidence_must_name_a_file_test_or_commit(self, evidence: str, ok: bool) -> None:
        from sova.adapters.review_threads import evidence_names_artifact

        assert evidence_names_artifact(evidence) is ok

    def test_a_tree_a_later_step_changed_names_that_step(self) -> None:
        snapshot = _snapshot([_thread("T1")], [])
        decided = _decision(snapshot.findings[0], checked_tree="4" * 40)

        valid, pending = _verify([decided], snapshot, tree_changes={_TREE: "validate"})

        assert valid == []
        assert pending == {
            "thread:T1": f"the validate step changed the code after the decision was checked at {_HEAD[:7]}: re-assess"
        }


_CHECKED = "4" * 40


def _after_later_step(
    snapshot: ReviewSnapshot,
    status: str,
    later: set[str],
    *,
    fix: set[str] | None = frozenset(),
    **decision: object,
) -> tuple[list, dict[str, str]]:
    """Verify a decision on the snapshot's one finding, checked at ``_CHECKED``, after a later step changed
    ``later`` and left ``_TREE``."""
    from sova.adapters.review_threads import TreeDrift

    drift = TreeDrift(later=frozenset(later), fix=None if fix is None else frozenset(fix))
    decided = _decision(snapshot.findings[0], status, checked_tree=_CHECKED, **decision)
    return _verify([decided], snapshot, tree_changes={_TREE: "validate"}, tree_drift={_CHECKED: drift})


_RE_ASSESS = f"the validate step changed the code after the decision was checked at {_HEAD[:7]}: re-assess"


_SUMMARY_SNAPSHOT = _snapshot([], [_review(5, "human", "- Out of scope: split start_agent")])


class TestDecisionsSurviveAnUnrelatedLaterChange:
    """A later step's change (an autofix, a hook, a pre-push fix) sets aside only the decisions it can bear on.

    PR #1685 round 2: the validate step changed the tree after the decisions were checked, and every finding of the
    round, on any file, was left open to re-assess, so the round replied to nothing and resolved nothing.
    """

    def _one_thread(self, path: str = "a.py", body: str = "fix this") -> ReviewSnapshot:
        return _snapshot([_thread("T1", path=path, body=body)], [])

    def test_a_decline_on_a_file_the_step_left_alone_still_holds(self) -> None:
        snapshot = self._one_thread()

        valid, pending = _after_later_step(snapshot, "declined", {"b.py"}, evidence="", reply="Out of scope here")

        assert pending == {}
        assert [(d.ref, d.status) for d in valid] == [("thread:T1", "declined")]

    def test_a_decision_on_a_file_the_step_changed_is_re_assessed(self) -> None:
        snapshot = self._one_thread()

        valid, pending = _after_later_step(snapshot, "declined", {"a.py"}, evidence="", reply="Out of scope here")

        assert valid == []
        assert pending == {"thread:T1": _RE_ASSESS}

    @pytest.mark.parametrize(
        ("body", "reply", "later"),
        [
            ("fix this, see sova/b.py", "Out of scope", {"sova/b.py"}),
            ("fix this", "b.py already guards it", {"sova/b.py"}),
            ("fix this", "Out of scope: sova/adapters/ owns it", {"sova/adapters/x.py"}),
        ],
    )
    def test_a_changed_file_the_claim_or_reason_names_re_assesses_it(self, body: str, reply: str, later: set) -> None:
        snapshot = self._one_thread(body=body)

        valid, pending = _after_later_step(snapshot, "declined", later, evidence="", reply=reply)

        assert valid == []
        assert pending == {"thread:T1": _RE_ASSESS}

    def test_a_parent_directory_inside_a_longer_path_is_not_a_mention(self) -> None:
        snapshot = self._one_thread(body="see sova/runs/db.py")

        valid, _pending = _after_later_step(snapshot, "declined", {"sova/other.py"}, evidence="", reply="No")

        assert [d.ref for d in valid] == ["thread:T1"]

    def test_a_fix_holds_unless_the_step_changed_a_file_the_fix_changed(self) -> None:
        snapshot = self._one_thread()

        kept, _ = _after_later_step(snapshot, "fixed", {"c.py"}, fix={"a.py", "b.py"})
        undone, pending = _after_later_step(snapshot, "fixed", {"b.py"}, fix={"a.py", "b.py"})

        assert [d.status for d in kept] == ["fixed"]
        assert undone == []
        assert pending == {"thread:T1": _RE_ASSESS}

    def test_a_fix_whose_own_files_are_unknown_is_re_assessed(self) -> None:
        valid, pending = _after_later_step(self._one_thread(), "fixed", {"c.py"}, fix=None)

        assert valid == []
        assert pending == {"thread:T1": _RE_ASSESS}

    def test_a_verified_summary_claim_needs_a_file_to_rest_on(self) -> None:
        snapshot = _SUMMARY_SNAPSHOT

        by_commit, _ = _after_later_step(snapshot, "already_fixed", {"c.py"}, evidence="commit 892372e")
        by_file, _ = _after_later_step(snapshot, "already_fixed", {"c.py"}, evidence="a.py:3 guards it")
        declined, _ = _after_later_step(snapshot, "declined", {"c.py"}, evidence="", reply="Out of scope")

        assert by_commit == []
        assert [d.status for d in by_file] == ["already_fixed"]
        assert [d.status for d in declined] == ["declined"]

    def test_without_a_drift_entry_every_decision_on_another_tree_is_re_assessed(self) -> None:
        snapshot = self._one_thread()
        decided = _decision(snapshot.findings[0], "declined", checked_tree=_CHECKED, evidence="", reply="Out of scope")

        valid, pending = _verify([decided], snapshot, tree_changes={_TREE: "validate"})

        assert valid == []
        assert pending == {"thread:T1": _RE_ASSESS}

    def test_the_claim_checks_still_apply_to_a_decision_that_survives(self) -> None:
        snapshot = self._one_thread()

        valid, pending = _after_later_step(
            snapshot, "declined", {"b.py"}, evidence="", reply="Out of scope", fingerprint="stale"
        )

        assert valid == []
        assert "validate" not in pending["thread:T1"]


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
