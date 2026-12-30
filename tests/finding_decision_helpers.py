"""One PR on a fake GitHub with findings left for the operator, for the tests that decide them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sova.adapters import external_reviews, review_threads
from sova.adapters.review_threads import SUMMARY_FAILED, SUMMARY_UPDATED, ReviewSnapshot, build_findings
from sova.dashboard.services import finding_decisions
from sova.utils.review_markers import format_address_summary, parse_waiting_rows, waiting_row_version

ME = "octo"
HEAD = "a" * 40
PR = 7


def waiting_row(ref: str, question: str, comment_id: int | None = None) -> dict:
    return {
        "file": "docs/x.md",
        "line": 3,
        "description": f"about {ref}",
        "action": f"Needs input (open): {question}",
        "waiting": [(ref, comment_id)],
    }


class FakePr:
    """PR #7 with two waiting threads, a waiting claim that has no thread, and one finding already fixed.

    Every GitHub write the decision makes lands here; a kind named in ``failing`` (``reply``, ``resolve``,
    ``unresolve``, ``summary``) is refused, as GitHub refuses a write.
    """

    CLAIM = "review:9@abcdef12"

    def __init__(self) -> None:
        self.head = HEAD
        self.state = "OPEN"
        self.failing: set[str] = set()
        self.writes: list[str] = []
        self.threads = {t: self._thread(t) for t in ("T1", "T2")}
        rows = [
            {"file": "a.py", "line": 1, "description": "done", "action": "Fixed in aaaaaaa."},
            waiting_row("thread:T1", "Accept 16%?", 11),
            waiting_row("thread:T2", "Which name?", 12),
            waiting_row(self.CLAIM, "Which order?"),
        ]
        self.body = format_address_summary(rows, head_sha=HEAD, round_no=2)

    @staticmethod
    def _thread(tid: str) -> dict:
        first = {"databaseId": int(tid[1:]) + 10, "body": f"finding {tid}", "author": {"login": ME}}
        return {"id": tid, "isResolved": False, "comments": {"nodes": [first]}, "lastComment": {"nodes": [first]}}

    def snapshot(self) -> ReviewSnapshot:
        threads = list(self.threads.values())
        summary = {"id": 5, "state": "COMMENTED", "body": self.body, "user": {"login": ME}, "submitted_at": "2026"}
        return ReviewSnapshot(
            findings=build_findings(threads, [summary], sova_login=ME),
            threads=dict(self.threads),
            reviews=[summary],
            sova_login=ME,
            head_sha=self.head,
        )

    def rows(self) -> dict[str, dict]:
        """The rows still waiting, by ref."""
        return {row["refs"][0]: row for row in parse_waiting_rows(self.body)}

    def version(self, ref: str) -> str:
        return waiting_row_version(HEAD, self.rows()[ref])

    def comments(self, tid: str) -> list[str]:
        return [c["body"] for c in self.threads[tid]["lastComment"]["nodes"][1:]]

    def _write(self, kind: str, target: str) -> bool:
        self.writes.append(f"{kind} {target}")
        return kind not in self.failing

    async def reply(self, tid: str, body: str, **_: Any) -> bool:
        if not self._write("reply", tid):
            return False
        nodes = self.threads[tid]["lastComment"]["nodes"]
        nodes.append({"databaseId": 100 + len(self.writes), "body": body, "author": {"login": ME}})
        return True

    async def resolve(self, tid: str, **_: Any) -> bool:
        done = self._write("resolve", tid)
        self.threads[tid]["isResolved"] = self.threads[tid]["isResolved"] or done
        return done

    async def unresolve(self, tid: str, **_: Any) -> bool:
        done = self._write("unresolve", tid)
        self.threads[tid]["isResolved"] = self.threads[tid]["isResolved"] and not done
        return done

    async def update_summary(self, _repo: str, _pr: int, review_id: int, body: str, _user: str | None) -> str:
        if not self._write("summary", str(review_id)):
            return SUMMARY_FAILED
        self.body = body
        return SUMMARY_UPDATED

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Answer every GitHub call of ``finding_decisions`` and ``operator_decision`` from this PR."""

        async def read(*_: Any, **__: Any) -> ReviewSnapshot:
            return self.snapshot()

        monkeypatch.setattr(review_threads, "read_review_snapshot", read)
        monkeypatch.setattr(external_reviews, "reply_to_review_thread", self.reply)
        monkeypatch.setattr(external_reviews, "resolve_review_thread", self.resolve)
        monkeypatch.setattr(external_reviews, "unresolve_review_thread", self.unresolve)
        monkeypatch.setattr("sova.adapters.operator_decision._update_summary", self.update_summary)
        monkeypatch.setattr(
            finding_decisions,
            "get_pr_status",
            AsyncMock(side_effect=lambda *_, **__: SimpleNamespace(state=self.state)),
        )
        monkeypatch.setattr(finding_decisions, "get_pr_head_sha", AsyncMock(side_effect=lambda *_, **__: self.head))
        monkeypatch.setattr("sova.runs.context._resolve_issue_from_pr", AsyncMock(return_value="42"))


def install_starts(monkeypatch: pytest.MonkeyPatch, *, refusal: str = "", spawn_error: str = "") -> list[dict]:
    """Replace ``start_command()`` with one that keeps its order: the checks, the caller's write, then the run.

    ``refusal`` is what a check answers before the write, ``spawn_error`` what goes wrong after it. Returns the runs
    started. The real order is ``tests/test_agent_lifecycle_start.py``'s to prove.
    """
    started: list[dict] = []

    async def start(command: str, args: dict, *, autonomous: bool, before_launch: Any = None) -> dict:
        if refusal:
            return {"error": refusal, "code": "no_free_slot"}
        if before_launch and (reason := await before_launch()):
            return {"error": reason, "code": "before_launch_failed"}
        if spawn_error:
            return {"error": spawn_error, "code": "spawn_failed"}
        started.append({"command": command, "args": args, "autonomous": autonomous})
        return {"status": "started", "run_id": 31}

    monkeypatch.setattr("sova.runs.lifecycle.start_command", start)
    return started
