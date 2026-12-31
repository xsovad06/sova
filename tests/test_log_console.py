"""The server's readable terminal log: what a line says, how it looks and when a repeated problem is told again."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import string
import subprocess
import sys
import textwrap
import traceback
from collections import defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import structlog

from sova.supervisor.pr_monitor import _NOTIFY_STATES
from sova.utils.log_console import ReadableConsole, ReadableStdlibHandler, mark_told
from sova.utils.log_sentences import (
    PR_STATE_SENTENCES,
    SENTENCES,
    SOURCES,
    Sentence,
    Template,
    ToldBy,
    exception_line,
    generic,
)
from sova.utils.logging import _record_event, _TracebackMemory, project_scope
from sova.work.display import RUN_ACTIONS

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TABLE = _REPO_ROOT / "sova" / "utils" / "log_sentences.py"
_STAMP = "2026-12-31T13:20:18Z"
_REFUSED = {
    "event": "planner.llm_call_error",
    "level": "warning",
    "project": "web-shop",
    "model": "openai/gpt-6.2-sol",
    "category": "ModelUnavailableError",
    "error": "Project `p` does not have access to model `gpt-6.2-sol`",
}


class _Terminal:
    """A console with a clock the test moves, whose lines are read without their time."""

    def __init__(self, **options: Any) -> None:
        self.now = 0.0
        self.console = ReadableConsole(
            **{"show_project": True, "terminal": False, "clock": lambda: self.now, **options},
        )

    def tell(self, **event: Any) -> str | None:
        """The line of *event* without its date and time, its columns joined by one space; None when it is hidden."""
        try:
            line = self.console(None, "info", {"level": "info", "timestamp": _STAMP, **event})
        except structlog.DropEvent:
            return None
        return " ".join(line[len("2026-12-31 13:20:18") :].split())


@pytest.fixture
def terminal() -> _Terminal:
    return _Terminal()


@cache
def _logged_events() -> dict[str, list[tuple[str, set[str] | None]]]:
    """Every event name logged under ``sova/`` -> (where, its field names, or None when they are not literal)."""
    found: dict[str, list[tuple[str, set[str] | None]]] = defaultdict(list)
    levels = {"debug", "info", "warning", "error", "critical", "exception"}
    for path in (_REPO_ROOT / "sova").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            position = 0 if name in levels else 1 if name in ("warn_once", "log_once") else None
            if position is None or len(node.args) <= position:
                continue
            event = node.args[position]
            if isinstance(event, ast.Constant) and isinstance(event.value, str):
                names = {keyword.arg for keyword in node.keywords}
                where = f"{path.relative_to(_REPO_ROOT)}:{node.lineno}"
                found[event.value].append((where, None if None in names else {str(n) for n in names}))
    return found


def _named_fields(template: Template) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template.text) if name}


class TestWordingTable:
    """The table names events by string, so nothing else would notice a renamed event or field."""

    def test_every_sentence_belongs_to_an_event_the_code_logs(self) -> None:
        unknown = [event for event in SENTENCES if not event.startswith("uvicorn.") and event not in _logged_events()]
        assert unknown == []

    def test_every_template_field_is_logged_at_each_call(self) -> None:
        missing = [
            f"{where} {event}: {sorted(_named_fields(speaker) - fields)}"
            for event, speaker in SENTENCES.items()
            if isinstance(speaker, Template)
            for where, fields in _logged_events().get(event, [])
            if fields is not None and _named_fields(speaker) - fields
        ]
        assert missing == []

    def test_every_field_a_function_reads_is_logged_at_each_call(self) -> None:
        missing, checked = [], 0
        for event, speaker in SENTENCES.items():
            speaker = getattr(speaker, "otherwise", speaker)
            if not inspect.isfunction(speaker):
                continue
            nodes = list(ast.walk(ast.parse(textwrap.dedent(inspect.getsource(speaker)))))
            read = {
                node.slice.value
                for node in nodes
                if isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "fields"
                and isinstance(node.slice, ast.Constant)
            }
            # An optional field needs one call site that logs it; "exception" comes from exc_info, not a keyword.
            optional = {
                node.args[0].value
                for node in nodes
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "fields"
                and isinstance(node.args[0], ast.Constant)
            } - {"exception"}
            checked += len(read | optional)
            calls = _logged_events().get(event, [])
            if calls and all(fields is not None for _, fields in calls):
                never = optional - set().union(*(fields for _, fields in calls))
                if never:
                    missing.append(f"{event}: never logs {sorted(never)}")
            for where, fields in calls:
                if fields is not None and read - fields:
                    missing.append(f"{where} {event}: {sorted(read - fields)}")
        assert checked
        assert missing == []

    def test_an_event_left_to_another_names_one_that_is_told(self) -> None:
        left_to = {speaker.event for speaker in SENTENCES.values() if isinstance(speaker, ToldBy)}
        assert left_to
        assert SOURCES
        assert [other for other in left_to if other not in SENTENCES] == []
        assert [other for other in left_to | SOURCES if isinstance(SENTENCES.get(other), ToldBy)] == []
        # A source picked by a condition is no literal argument of the log call, so its name is looked for in the text.
        code = "".join(p.read_text(encoding="utf-8") for p in (_REPO_ROOT / "sova").rglob("*.py") if p != _TABLE)
        assert [source for source in SOURCES if f'"{source}"' not in code] == []

    def test_every_announced_pr_state_has_its_words(self) -> None:
        assert set(PR_STATE_SENTENCES) == {str(state) for state in _NOTIFY_STATES}


class TestSentences:
    @pytest.mark.parametrize(
        ("event", "expected"),
        [
            pytest.param(
                {"event": "agent.started", "action": "Review", "issue": "", "pr": 1875, "run_id": 2942},
                "Review started: PR #1875 (run 2942)",
                id="review-started",
            ),
            pytest.param(
                {"event": "command.started", "action": "Address review", "issue": "1867", "pr": 1876, "run_id": 2951},
                "Address review started: PR #1876 for issue #1867 (run 2951)",
                id="command-started",
            ),
            pytest.param(
                {"event": "agent.started", "action": "Plan", "issue": "", "pr": None, "run_id": 7},
                "Plan started (run 7)",
                id="nothing-to-name",
            ),
            pytest.param(
                {"event": "agent.stopped", "run_id": 2946, "requester": "dashboard"},
                "Run 2946 stopped from the dashboard",
                id="stopped",
            ),
            pytest.param(
                {"event": "pr_monitor.notified", "pr": 1873, "state": "approved_ci_green"},
                "PR #1873 is approved and CI is green: ready to merge",
                id="ready-to-merge",
            ),
            pytest.param(
                {"event": "queue_maintenance.updated", "added": ["12", "13"], "removed": ["9"], "queue_size": 3},
                "Queue: added #12, #13 and removed #9, 3 waiting",
                id="queue",
            ),
            pytest.param(
                {"event": "poll.progression_pending_approval", "count": 1},
                "Supervisor: 1 action waits for your approval",
                id="one-approval",
            ),
            pytest.param(
                {"event": "recovery.stale_run", "run_id": 5, "final_status": "failed"},
                "Run 5 was gone, so it is now failed",
                id="run-lost",
            ),
            pytest.param(
                {"event": "auto_handoff.start_refused", "run_id": 5, "result": {"error": "busy"}},
                "The step after run 5 did not start. busy.",
                id="next-step-refused",
            ),
            pytest.param(
                {"event": "auto_handoff.circuit_breaker", "pr": 9, "reason": "Too many cycles"},
                "PR #9 needs your decision. Too many cycles.",
                id="needs-decision",
            ),
            pytest.param(
                {"event": "auto_handoff.held_restart_required", "run_id": 5, "action_id": "address_review"},
                "After run 5: address review waits until the server is restarted",
                id="next-step-held",
            ),
            pytest.param(
                {"event": "server.projects", "projects": ["a", "b"], "supervised": ["a"]},
                "Watching 2 projects. The supervisor runs in a.",
                id="server-started",
            ),
            pytest.param(
                {"event": "ci_budget.no_billing_endpoint", "owner": "acme"},
                "GitHub does not show the CI minutes of acme, so SOVA does not hold work back for them",
                id="missing-minutes",
            ),
            pytest.param(
                {"event": "config.retired_routes_ignored", "routes": ["self_review", "simplify"]},
                "The stored model routes self_review, simplify no longer exist and are ignored",
                id="retired-routes",
            ),
            pytest.param(
                {"event": "agent.worktree_isolation_failed", "issue": "12"},
                "Issue #12 was not started: it has no worktree of its own to work in",
                id="no-worktree",
            ),
        ],
    )
    def test_what_happened_is_said_in_one_sentence(
        self, terminal: _Terminal, event: dict[str, Any], expected: str
    ) -> None:
        label = "server" if event["event"] in ("server.projects", "ci_budget.no_billing_endpoint") else "sova"
        assert terminal.tell(project="sova", **event) == f"{label} {expected}"

    def _finished(self, terminal: _Terminal, **fields: Any) -> str | None:
        base = {"action": "Review", "issue": "", "pr": 1875, "run_id": 2942, "status": "done", "findings": None}
        return terminal.tell(event="agent.completed", project="sova", **{**base, **fields})

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            pytest.param(
                {"findings": 12, "cost": 1.4546},
                "sova Review finished: PR #1875, 12 findings, $1.45 (run 2942).",
                id="findings-and-cost",
            ),
            pytest.param({"findings": 0}, "sova Review finished: PR #1875, no findings (run 2942).", id="clean"),
            pytest.param(
                {"action": "Address review", "summary": "Fixed all 4 findings. Then some more."},
                "sova Address review finished: PR #1875 (run 2942). Fixed all 4 findings.",
                id="summary",
            ),
            pytest.param(
                {"status": "interrupted", "reason": "Server restarted"},
                "sova WARN Review ended without a known result: PR #1875 (run 2942). Server restarted.",
                id="interrupted",
            ),
            pytest.param(
                {"status": "awaiting_approval"},
                "sova Review waits for your approval: PR #1875 (run 2942)",
                id="awaiting-approval",
            ),
        ],
    )
    def test_a_finished_run_says_how_it_ended(self, terminal: _Terminal, fields: dict[str, Any], expected: str) -> None:
        assert self._finished(terminal, **fields) == expected

    def test_a_failed_run_is_tagged_and_says_why(self, terminal: _Terminal) -> None:
        line = self._finished(
            terminal,
            action="Address review",
            status="failed",
            reason="address-pr completed without pushing changes",
            summary="Stopped: another run is editing this worktree",
        )
        assert line == (
            "sova FAILED Address review failed: PR #1875 (run 2942). address-pr completed without pushing changes. "
            "Stopped: another run is editing this worktree."
        )

    def test_a_crash_reason_leaves_out_the_raw_output_line(self, terminal: _Terminal) -> None:
        line = self._finished(
            terminal, status="failed", reason="Process exited with code 1; last output: 6 | [stderr] 2026-12-31T13:35"
        )
        assert str(line).endswith("Process exited with code 1.")

    def test_a_stopped_run_is_told_once(self, terminal: _Terminal) -> None:
        assert self._finished(terminal, status="stopped") is None

    def test_the_run_names_are_the_dashboards(self) -> None:
        assert {"Review", "Address review", "Plan"} <= {action.label for action in RUN_ACTIONS.values()}

    def test_a_refused_model_says_what_happens_and_what_to_do(self, terminal: _Terminal) -> None:
        assert terminal.tell(**_REFUSED) == (
            "web-shop WARN Planner: OpenAI gives no access to gpt-6.2-sol. The supervisor follows its fixed rules "
            "meanwhile. Fix: check the key's budget and allowed models at OpenAI, or choose another model in "
            "Settings, Models."
        )

    def test_an_exhausted_budget_is_called_that(self, terminal: _Terminal) -> None:
        line = terminal.tell(**{**_REFUSED, "category": "BillingError"})
        assert "Planner: the budget at OpenAI is used up." in str(line)
        unnamed = terminal.tell(**{**_REFUSED, "category": "BillingError", "model": "o3"})
        assert "Planner: the budget at the provider is used up." in str(unnamed)

    def test_a_network_failure_is_said_in_plain_words(self, terminal: _Terminal) -> None:
        line = terminal.tell(
            event="git.review_data.failed",
            level="warning",
            stderr='Post "https://api.github.com/graphql": dial tcp 140.82.121.5:443: connect: operation timed out\n',
        )
        assert line == "server WARN Could not read a PR's reviews. The connection failed."

    @pytest.mark.parametrize("source", ["list_tasks.failed", "list_tasks.rate_limited"])
    def test_a_failed_read_is_told_by_its_source_and_not_again_by_each_caller(
        self, terminal: _Terminal, source: str
    ) -> None:
        caller = {"event": "queue_maintenance.list_tasks_failed", "level": "warning", "exception": "AdapterError: x"}
        assert terminal.tell(event=source, level="warning", stderr="HTTP 500", project="alpha")
        assert terminal.tell(project="alpha", **caller) is None
        assert terminal.tell(project="beta", **caller) is not None
        terminal.now = 61.0
        assert terminal.tell(project="alpha", **caller) is not None

    def test_a_failed_read_its_source_did_not_log_is_told_by_the_caller(self, terminal: _Terminal) -> None:
        """An unresolved GitHub token is raised without a log line of its own."""
        line = terminal.tell(
            event="queue_maintenance.list_tasks_failed",
            level="warning",
            exception="Traceback (most recent call last):\nsova.adapters.base.AdapterError: no token",
        )
        assert line == "server WARN Could not read the issues. AdapterError: no token."
        line = terminal.tell(event="git.review_data.failed", level="warning", error="HTTP 502")
        assert line == "server WARN Could not read a PR's reviews. HTTP 502."

    def test_a_refused_model_with_a_next_one_says_which_is_asked(self, terminal: _Terminal) -> None:
        refused = {
            "event": "llm.fallback.advance",
            "level": "warning",
            "from_model": "openai/gpt-6.2-sol",
            "category": "ModelUnavailableError",
            "error": "no access",
        }
        line = terminal.tell(to_model="openai/gpt-6-sol", **refused)
        assert line == "server WARN Asking gpt-6-sol instead of gpt-6.2-sol: OpenAI gives no access to gpt-6.2-sol."
        assert terminal.tell(to_model=None, **refused) is None
        exhausted = terminal.tell(event="llm.fallback.exhausted", level="error", chain=["a", "b"], error="no access")
        assert exhausted == "server ERROR No model answered (a, b). no access."


class TestWhatIsShown:
    def test_a_routine_event_is_hidden(self, terminal: _Terminal) -> None:
        assert terminal.tell(event="pr_service.refreshed", repo="a/b", count=3) is None

    @pytest.mark.parametrize(("level", "tag"), [("warning", "WARN"), ("error", "ERROR")])
    def test_a_problem_without_wording_is_still_shown(self, terminal: _Terminal, level: str, tag: str) -> None:
        line = terminal.tell(
            event="git.ci_logs.fetch_failed", level=level, project="sova", pr=12, run_id=7, stderr="HTTP 404"
        )
        assert line == f"sova {tag} Git CI logs fetch failed (PR #12, run 7): HTTP 404"

    def test_an_unexpected_field_never_loses_a_problem(self, terminal: _Terminal) -> None:
        line = terminal.tell(event="watchdog.killing_agent", level="warning", run_id=5)
        assert line == "server WARN Watchdog killing agent (run 5)"

    def test_verbose_shows_routine_events_repeats_and_tracebacks(self) -> None:
        verbose = _Terminal(verbose=True)
        assert (
            verbose.tell(event="pr_service.refreshed", repo="a/b", count=3)
            == "b PR service refreshed (repo a/b, count 3)"
        )
        failure = {
            "event": "sweep.error",
            "level": "warning",
            "exception": "Traceback (most recent call last):\nOSError: x",
        }
        assert [("Traceback" in str(verbose.tell(**failure))) for _ in range(2)] == [True, True]

    def test_an_unknown_exception_is_named_with_a_pointer_to_the_log(self, terminal: _Terminal) -> None:
        trace = (
            "Traceback (most recent call last):\n  File 'a.py', line 1\nKeyError: 'x'\n\n"
            "During handling of the above exception, another exception occurred:\n\n"
            "Traceback (most recent call last):\n  File 'b.py', line 2\n    call()\n"
            "sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) no such column: a\n[SQL: SELECT a]\n"
        )
        line = terminal.tell(event="sweep.error", level="warning", exception=trace)
        assert line == (
            "server WARN Sweep error: OperationalError: (sqlite3.OperationalError) no such column: a. "
            "Details are in .claude/sova.log."
        )


class TestRepeats:
    def test_a_problem_is_told_once_an_hour_with_a_count(self, terminal: _Terminal) -> None:
        assert "gives no access" in str(terminal.tell(**_REFUSED))
        for minute in range(1, 60):
            terminal.now = minute * 60.0
            assert terminal.tell(**_REFUSED) is None
        terminal.now = 3600.0
        clock = f"{_local_clock()}"
        assert terminal.tell(**_REFUSED) == f"web-shop WARN Planner: same problem, 60 more times since {clock}"

    def test_each_project_is_told_its_own(self, terminal: _Terminal) -> None:
        assert terminal.tell(**_REFUSED)
        assert terminal.tell(**{**_REFUSED, "project": "other-shop"})
        first, second = ({**_REFUSED, **project_scope(Path(root) / "api")} for root in ("/work", "/clients"))
        assert terminal.tell(**first)
        assert terminal.tell(**second)
        assert terminal.tell(**first) is None

    def test_a_problem_back_after_a_quiet_hour_is_told_in_full(self, terminal: _Terminal) -> None:
        first = terminal.tell(**_REFUSED)
        terminal.now = 7200.0
        assert terminal.tell(**_REFUSED) == first
        terminal.now += 300
        assert terminal.tell(**_REFUSED) is None
        terminal.now += 86400
        assert terminal.tell(**_REFUSED) == first

    def test_a_solved_problem_that_returns_is_told_at_once(self, terminal: _Terminal) -> None:
        first = terminal.tell(**_REFUSED)
        assert terminal.tell(event="planner.recovered", project="web-shop") == "web-shop Planner: works again"
        assert terminal.tell(**_REFUSED) == first

    def test_a_network_outage_is_about_the_server_whichever_project_met_it(self, terminal: _Terminal) -> None:
        down = {"event": "connectivity.down", "level": "warning", "source": "gh", "failures": 3}
        first = terminal.tell(project="alpha", **down)
        assert first == "server WARN The network is down, checking again soon"
        assert terminal.tell(project="beta", **down) is None
        back = terminal.tell(project="beta", event="connectivity.recovered", source="gh", down_for_seconds=200)
        assert back == "server The network is back after 3 min"
        assert terminal.tell(project="alpha", **down) == first

    def test_the_same_news_is_told_each_time(self, terminal: _Terminal) -> None:
        ready = {"event": "pr_monitor.notified", "pr": 5, "state": "approved_ci_green"}
        assert terminal.tell(**ready) == terminal.tell(**ready) != None  # noqa: E711 (one chained comparison)

    def test_waiting_approvals_are_told_when_their_number_changes(self, terminal: _Terminal) -> None:
        waiting = [terminal.tell(event="poll.progression_pending_approval", count=n) for n in (0, 2, 2, 3)]
        assert [line is not None for line in waiting] == [False, True, False, True]
        for counts in ((2, 0, 2), (2, 3, 2)):
            changed = _Terminal()
            lines = [changed.tell(event="poll.progression_pending_approval", count=n) for n in counts]
            assert str(lines[-1]).endswith("2 actions wait for your approval"), counts


def _local_clock() -> str:
    return f"{datetime.fromisoformat(_STAMP).astimezone():%H:%M}"


class TestLayout:
    def _screen(self, width: int = 72, **options: Any) -> ReadableConsole:
        return ReadableConsole(terminal=True, width=lambda: width, **{"show_project": True, **options})

    def _plain(self, line: str) -> list[str]:
        for code in ("\033[0m", "\033[2m", "\033[36m", "\033[33m", "\033[1;31m"):
            line = line.replace(code, "")
        return line.split("\n")

    def test_a_long_line_wraps_under_its_own_text(self) -> None:
        lines = self._plain(self._screen()(None, "warning", {**_REFUSED, "timestamp": _STAMP}))
        column = lines[0].index("Planner:")
        assert lines[0][:column].split() == [f"{_local_clock()}:18", "web-shop", "WARN"]
        assert len(lines) > 3
        assert all(line[:column].isspace() and not line[column].isspace() for line in lines[1:])
        assert all(len(line) <= 72 for line in lines)
        assert any(line.strip().startswith("Fix: check") for line in lines[1:])

    def test_a_single_project_server_has_no_project_column(self) -> None:
        line = self._screen(show_project=False)(None, "warning", {**_REFUSED, "timestamp": _STAMP})
        assert "web-shop" not in line

    def test_a_long_project_name_keeps_the_columns_aligned(self) -> None:
        console = self._screen()
        starts = {
            self._plain(
                console(None, "", {"event": "agent.stopped", "run_id": 1, "project": name, "timestamp": _STAMP})
            )[0].index("Run 1")
            for name in ("a", "a-name-over-sixteen")
        }
        assert len(starts) == 1

    def test_a_service_log_line_carries_the_date_and_no_colour(self) -> None:
        console = ReadableConsole(terminal=False)
        line = console(None, "", {"event": "agent.stopped", "run_id": 1, "timestamp": _STAMP})
        assert line.startswith(f"{datetime.fromisoformat(_STAMP).astimezone():%Y-%m-%d} ")
        assert "\033" not in line
        assert "\n" not in line

    def test_text_from_outside_cannot_steer_the_terminal(self, terminal: _Terminal) -> None:
        failed = {"event": "board.move_to_column_failed", "level": "warning", "stderr": "bad \x1b[2J\x07title\u009b31m"}
        assert terminal.tell(**failed) == "server WARN Board move to column failed: bad title31m"
        terminal.now = 1800.0
        assert terminal.tell(**failed) is None
        terminal.now = 3600.0
        clock = _local_clock()
        repeated = f"server WARN Board move to column failed: bad title31m (2 more times since {clock})"
        assert terminal.tell(**failed) == repeated

    def test_a_request_path_cannot_steer_the_terminal(self, terminal: _Terminal) -> None:
        line = terminal.tell(event="board.move_failed", level="warning", route="/p/a\x1b[2J\x07b/api")
        assert "\x1b" not in str(line)
        assert "\x07" not in str(line)

    def test_a_line_of_a_service_log_stays_one_line(self) -> None:
        console = ReadableConsole(terminal=False)
        event = {"event": "watchdog.killing_agent", "level": "warning", "detail": "first\nsecond", "timestamp": _STAMP}
        assert console(None, "", event).endswith("The watchdog stops a stuck run. first second")
        unsafe = Sentence("Text", fix="a\x1b[2J\nb", note="c\x1b[2J\nd")
        with patch("sova.utils.log_console.sentence_for", return_value=unsafe):
            assert console(None, "", event).endswith("Text. Fix: a b c d")

    def test_a_failed_request_names_its_project(self, terminal: _Terminal) -> None:
        line = terminal.tell(
            event="dashboard.unhandled_exception",
            level="error",
            method="GET",
            route="/p/alpha/api/work/board",
            exception="Traceback (most recent call last):\nKeyError: 'x'",
        )
        assert str(line).startswith("alpha ERROR The request GET /p/alpha/api/work/board failed. KeyError: 'x'.")


class TestLibraryMessages:
    @pytest.fixture
    def handler(self) -> ReadableStdlibHandler:
        return ReadableStdlibHandler(ReadableConsole(terminal=False), _record_event)

    @staticmethod
    def _record(
        name: str, level: int, message: str, *args: object, exc: BaseException | None = None
    ) -> logging.LogRecord:
        info = (type(exc), exc, exc.__traceback__) if exc is not None else None
        return logging.LogRecord(name, level, "", 0, message, args, info)

    def test_uvicorns_start_is_told_in_sovas_words(
        self, handler: ReadableStdlibHandler, capsys: pytest.CaptureFixture[str]
    ) -> None:
        running = "Uvicorn running on %s://%s:%d (Press CTRL+C to quit)"
        handler.emit(self._record("uvicorn.error", logging.INFO, running, "http", "127.0.0.1", 8111))
        handler.emit(self._record("uvicorn.error", logging.INFO, "Waiting for application startup."))
        assert capsys.readouterr().err.strip().endswith("SOVA is running at http://127.0.0.1:8111")

    def test_a_library_problem_is_shown_and_its_chatter_is_not(
        self, handler: ReadableStdlibHandler, capsys: pytest.CaptureFixture[str]
    ) -> None:
        handler.emit(self._record("httpx", logging.INFO, "HTTP Request: POST https://x"))
        handler.emit(
            self._record("asyncio", logging.ERROR, "Task exception was never retrieved\nfuture: <x>", exc=OSError("no"))
        )
        shown = capsys.readouterr().err.strip().splitlines()
        assert len(shown) == 1
        record = self._record("asyncio", logging.ERROR, "lost")
        record.stack_info = "Stack (most recent call last):"
        assert _record_event(record)["stack"] == record.stack_info
        assert "ERROR  Task exception was never retrieved: OSError: no" in shown[0]

    def test_an_exception_the_route_handler_told_is_not_told_again(
        self, handler: ReadableStdlibHandler, capsys: pytest.CaptureFixture[str]
    ) -> None:
        told, new = ValueError("told"), ValueError("new")
        mark_told(told)
        for exc in (told, new):
            handler.emit(self._record("uvicorn.error", logging.ERROR, "Exception in ASGI application\n", exc=exc))
        shown = capsys.readouterr().err
        assert "ValueError: new" in shown
        assert "told" not in shown


def _group_trace() -> str:
    try:
        raise ExceptionGroup("eg", [ValueError("1")])
    except ExceptionGroup:
        return traceback.format_exc()


class TestExceptionLine:
    @pytest.mark.parametrize(
        ("trace", "expected"),
        [
            ("Traceback (most recent call last):\n  File 'x'\nTimeoutError", "TimeoutError"),
            ("Traceback (most recent call last):\n  File 'x'\na.b.C: first\nsecond: line", "C: first"),
            ("no traceback at all", "no traceback at all"),
            ("", ""),
            (_group_trace(), "ExceptionGroup: eg (1 sub-exception)"),
        ],
    )
    def test_the_last_exceptions_own_line(self, trace: str, expected: str) -> None:
        assert exception_line(trace) == expected

    def test_a_startup_traceback_logged_as_text_is_reduced_to_its_exception(self) -> None:
        assert generic("Traceback (most recent call last):\n  File 'x'\nsova.X: no", {}).text == "X: no"
        assert generic("\nSomething went wrong", {}).text == "Something went wrong"


_SETUP = """
import logging, sys
from pathlib import Path
from sova.utils.logging import ReadableOptions, bind_log_scope, get_logger, log_scope, setup_logging
setup_logging(log_file=Path(sys.argv[1]), rotate=True, console=ReadableOptions(show_project=True))
log = get_logger(component="t")
"""


def _run_server_logging(log_file: Path, script: str) -> tuple[str, list[dict[str, Any]]]:
    """Run *script* in a process with a server's logging: its stderr and the entries of its log file."""
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", _SETUP + script, str(log_file)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stderr, [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]


class TestServerLogging:
    """``setup_logging(console=...)`` in a process of its own, as it configures logging process-wide."""

    def test_the_file_keeps_every_event_as_json_with_its_project(self, tmp_path: Path) -> None:
        shown, entries = _run_server_logging(
            tmp_path / "sova.log",
            "bind_log_scope(project='alpha')\n"
            "log.info('pr_service.refreshed', count=1)\n"
            "with log_scope(project='beta'):\n"
            "    log.info('agent.stopped', run_id=3)\n"
            "logging.getLogger('asyncio').error('Unclosed client session')\n"
            "logging.getLogger('httpx').info('HTTP Request: POST https://x')\n",
        )
        assert [(e["event"], e.get("project")) for e in entries] == [
            ("pr_service.refreshed", "alpha"),
            ("agent.stopped", "beta"),
            ("Unclosed client session", "alpha"),
        ]
        assert [" ".join(line.split()[2:]) for line in shown.splitlines()] == [
            "beta Run 3 stopped",
            "alpha ERROR Unclosed client session",
        ]

    def test_a_repeated_traceback_is_written_once(self, tmp_path: Path) -> None:
        shown, entries = _run_server_logging(
            tmp_path / "sova.log",
            "for error in (OSError('a'), OSError('a'), OSError('b')):\n"
            "    try:\n        raise error\n    except OSError:\n        log.warning('sweep.error', exc_info=True)\n",
        )
        assert [entry["exception"].startswith("Traceback") for entry in entries] == [True, False, True]
        assert entries[1]["exception"] == "OSError: a"
        assert entries[1]["traceback_logged_at"] == entries[0]["timestamp"]
        assert "Traceback" not in shown

    def test_a_traceback_is_written_in_full_again_after_an_hour(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = [0.0]
        monkeypatch.setattr("sova.utils.logging.time", SimpleNamespace(monotonic=lambda: now[0]))
        memory, trace = _TracebackMemory(), "Traceback (most recent call last):\nKeyError: 'x'"
        written = []
        for at in (0.0, 10.0, 3601.0, 3602.0):
            now[0] = at
            written.append(memory.shorten({"event": "e", "exception": trace, "timestamp": str(at)}))
        assert [entry["exception"] == trace for entry in written] == [True, False, True, False]
        assert [entry.get("traceback_logged_at") for entry in written] == [None, "0.0", None, "3601.0"]

    def test_a_librarys_traceback_is_written_once_and_its_requests_are_not(self, tmp_path: Path) -> None:
        _shown, entries = _run_server_logging(
            tmp_path / "sova.log",
            "for _ in range(2):\n"
            "    try:\n        raise OSError('a')\n    except OSError:\n"
            "        logging.getLogger('asyncio').error('lost', exc_info=True)\n"
            "logging.getLogger('uvicorn.access').info('GET / 200')\n",
        )
        assert [entry["event"] for entry in entries] == ["lost", "lost"]
        assert [entry["exception"].startswith("Traceback") for entry in entries] == [True, False]

    def test_a_later_setup_removes_the_readable_handler(self, tmp_path: Path) -> None:
        shown, _entries = _run_server_logging(
            tmp_path / "sova.log",
            "from sova.utils.logging import setup_logging\n"
            "setup_logging()\n"
            "names = [type(h).__name__ for h in logging.getLogger().handlers]\n"
            "print('readable' if 'ReadableStdlibHandler' in names else 'removed', file=sys.stderr)\n",
        )
        assert shown.split() == ["removed"]

    def test_a_database_migration_leaves_the_log_setup_alone(self, tmp_path: Path) -> None:
        (tmp_path / ".claude").mkdir()
        shown, entries = _run_server_logging(
            tmp_path / "sova.log",
            "import asyncio\nfrom sova.db.session import close_db, init_db\n"
            f"async def main():\n    await init_db(Path({str(tmp_path)!r}))\n    await close_db()\n"
            "asyncio.run(main())\n"
            "logging.getLogger('asyncio').error('after the migration')\n",
        )
        assert "alembic" not in shown
        assert shown.rstrip().endswith("server            ERROR  after the migration")
        assert entries[-1]["event"] == "after the migration"
