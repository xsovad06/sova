"""What the server's terminal says for each log event: the one file to edit when the wording changes.

``sova.utils.log_console`` decides how a line looks and when it repeats; this module decides what it says. An info
event is shown only when it has a sentence here. A warning or an error is shown, in its own words or in
``generic()``'s, unless another line tells the same failure (``ToldBy``, ``UnlessTold``, or a speaker that returns
None: ``_next_model_asked`` with no next model, ``_no_model_left`` for the planner).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from sova.utils.formatting import truncate
from sova.utils.network import looks_like_network_outage

Fields = Mapping[str, Any]

_CAUSE_MAX = 220
_DETAIL_MAX = 60
_MAX_DETAILS = 3
_LOG_NOTE = "Details are in .claude/sova.log."
_RUN_ENDED = "agent.completed"
_OPEN_PRS = "the open PRs"
_ISSUES = "the issues"
# What an HTTP client says of a lost connection, beyond what looks_like_network_outage() accepts as proof of an outage.
_LOST_CONNECTION = re.compile(
    r"dial tcp|i/o timeout|TLS handshake|connection reset|connection attempts failed|ConnectError|ConnectTimeout"
    r"|ReadError|ReadTimeout",
    re.IGNORECASE,
)
_ACRONYMS = {
    "api": "API",
    "ci": "CI",
    "coderabbit": "CodeRabbit",
    "db": "database",
    "github": "GitHub",
    "json": "JSON",
    "llm": "LLM",
    "pr": "PR",
    "prs": "PRs",
    "sonarcloud": "SonarCloud",
}


@dataclass(frozen=True)
class Sentence:
    """One line of the terminal.

    ``fix`` is what the reader can do about it, and ``note`` where to read more. ``tag`` replaces the word the level
    gives (WARN, ERROR). ``once`` holds an info line back while it repeats, as every warning is. ``topic`` names a
    problem and ``resolves`` ends one, so the same problem coming back later is told at once. A ``once`` line replaces
    the others of its topic, and an empty ``text`` only resolves. ``server_wide`` is about
    the whole server, whichever project's work met it. ``told_by`` names the events that tell the same failure when
    they were logged just before.
    """

    text: str
    fix: str = ""
    note: str = ""
    tag: str = ""
    once: bool = False
    topic: str = ""
    resolves: str = ""
    server_wide: bool = False
    told_by: tuple[str, ...] = ()


Speaker = Callable[[Fields], Sentence | None]


@dataclass(frozen=True)
class Template:
    """A sentence whose ``{names}`` are fields of the log call; a missing one makes the console use ``generic()``."""

    text: str
    fix: str = ""
    note: str = ""
    topic: str = ""
    resolves: str = ""
    server_wide: bool = False

    def __call__(self, fields: Fields) -> Sentence:
        return Sentence(
            self.text.format_map(fields),
            fix=self.fix,
            note=self.note,
            topic=self.topic,
            resolves=self.resolves,
            server_wide=self.server_wide,
        )


@dataclass(frozen=True)
class ToldBy:
    """Hides an event because *event*, which the same code always logs too, reports the same thing."""

    event: str

    def __call__(self, _fields: Fields) -> None:
        return None


@dataclass(frozen=True)
class UnlessTold:
    """*otherwise*'s sentence for a failed read, hidden only when one of *events* told it from closer to its source.

    Not every failure is logged where it is raised, so the console decides by what it saw, not by the exception.
    """

    events: tuple[str, ...]
    otherwise: Callable[[Fields], Sentence]

    def __call__(self, fields: Fields) -> Sentence:
        return replace(self.otherwise(fields), told_by=self.events)


def _one_line(text: object, limit: int = _CAUSE_MAX) -> str:
    return truncate(" ".join(str(text or "").split()), limit)


def _first_sentence(text: object, limit: int = _CAUSE_MAX) -> str:
    return _one_line(re.split(r"(?<=[.!?])\s", _one_line(text, 1000), maxsplit=1)[0], limit)


def _cause(text: object, limit: int = _CAUSE_MAX) -> str:
    """*text* on one line; a network failure, which libraries word in many ways, is said in plain words."""
    raw = str(text or "")
    if looks_like_network_outage(raw) or _LOST_CONNECTION.search(raw):
        return "The connection failed"
    return _one_line(raw, limit)


def _stop(text: str) -> str:
    """*text* closed by a full stop, unless it already ends in one (or in an ellipsis)."""
    return text if not text or text.endswith((".", "!", "?")) else f"{text}."


def _capitalized(text: str) -> str:
    """*text* with its first letter upper-cased and the rest as it is, unlike ``str.capitalize()``."""
    return text[:1].upper() + text[1:]


def _target(fields: Fields) -> str:
    """What a run works on: "PR #12 for issue #7", "PR #12", "issue #7", or nothing."""
    pr = fields.get("pr") or fields.get("pr_number")
    issue = str(fields.get("issue") or "").lstrip("#")
    named = f"issue #{issue}" if issue.isdigit() else issue
    if pr:
        return f"PR #{pr} for {named}" if named else f"PR #{pr}"
    return named


def _plural(count: int, noun: str) -> str:
    if count == 0:
        return f"no {noun}s"
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _duration(seconds: float) -> str:
    return f"{round(seconds)} s" if seconds < 90 else f"{round(seconds / 60)} min"


def vendor(model: object) -> str:
    """Who serves *model*, for a sentence: "OpenAI", "Anthropic", or "the provider" when the name does not say."""
    name = str(model or "").lower()
    for prefix, label in (("openai/", "OpenAI"), ("gpt-", "OpenAI"), ("vertex", "Vertex AI"), ("ollama", "Ollama")):
        if name.startswith(prefix):
            return label
    return "Anthropic" if "claude" in name else "the provider"


def _short_model(model: object) -> str:
    return str(model or "the default model").removeprefix("openai/")


def llm_cause(model: object, category: object, error: object) -> str:
    """Why an LLM call failed, as a clause; *category* is the class name of ``sova.llm.errors``."""
    who = vendor(model)
    known = {
        "ModelUnavailableError": f"{who} gives no access to {_short_model(model)}",
        "BillingError": f"the budget at {who} is used up",
        "RateLimitError": f"{who} limits the number of requests right now",
        "ProviderUnavailableError": f"{who} cannot be reached",
        "ContentFilteredError": f"{_short_model(model)} refused the prompt",
        "LLMTimeoutError": f"{_short_model(model)} did not answer in time",
    }
    return known.get(str(category), "") or _one_line(error) or "the model call failed"


def exception_line(traceback_text: str) -> str:
    """The "Type: message" line of the last exception in *traceback_text*, without the type's module path."""
    lines = traceback_text.splitlines()
    group_header = "  + Exception Group Traceback ("
    starts = [i for i, line in enumerate(lines) if line.startswith(("Traceback (", group_header))]
    tail = lines[starts[-1] + 1 :] if starts else lines
    # An exception group indents every line; its own "Type: message" is the first one at the outermost level.
    opening = lines[starts[-1]] if starts else next(iter(lines), "")
    if opening.startswith((group_header, "  | ")):
        tail = [line[4:] for line in tail if line.startswith("  | ")]
    found = next((line for line in tail if line.strip() and not line.startswith(" ")), "")
    found = found or next((line.strip() for line in reversed(lines) if line.strip()), "")
    return re.sub(r"^(?:[A-Za-z_]\w*\.)+(?=[A-Za-z_]\w*(?::|$))", "", found)


# --- Runs ------------------------------------------------------------------------------------------------------------


def _run_started(fields: Fields) -> Sentence:
    target = _target(fields)
    return Sentence(f"{fields['action']} started" + (f": {target}" if target else "") + f" (run {fields['run_id']})")


def _run_finished(fields: Fields) -> Sentence | None:
    status = fields["status"]
    if status == "stopped":
        return None  # agent.stopped said it, and who asked
    target = _target(fields)
    head = f"{fields['action']} {{}}" + (f": {target}" if target else "")
    run = f"(run {fields['run_id']})"
    summary = _stop(_first_sentence(fields.get("summary")))
    if status == "awaiting_approval":
        return Sentence(f"{head.format('waits for your approval')} {run}")
    if status == "done":
        findings, cost = fields.get("findings"), float(fields.get("cost") or 0)
        facts = [_plural(findings, "finding")] if findings is not None else []
        facts += [f"${cost:.2f}"] if cost else []
        line = ", ".join([head.format("finished"), *facts])
        return Sentence(" ".join(part for part in (f"{line} {run}.", summary) if part))
    # A signal's own text carries the run's last output line after this marker.
    reason = _stop(_one_line(str(fields.get("reason") or "").partition("; last output:")[0]))
    if status == "interrupted":
        line = f"{head.format('ended without a known result')} {run}."
        return Sentence(" ".join(part for part in (line, reason) if part), tag="WARN")
    line = f"{head.format('failed')} {run}."
    return Sentence(" ".join(part for part in (line, reason, summary) if part), tag="FAILED")


def _run_stopped(fields: Fields) -> Sentence:
    who = {"dashboard": "from the dashboard", "watchdog": "by the watchdog"}.get(str(fields.get("requester")), "")
    return Sentence(f"Run {fields['run_id']} stopped" + (f" {who}" if who else ""))


def _run_lost(fields: Fields) -> Sentence:
    target = _target(fields)
    return Sentence(
        f"Run {fields['run_id']}"
        + (f" ({target})" if target else "")
        + f" was gone, so it is now {fields['final_status']}"
    )


def _next_step_refused(fields: Fields) -> Sentence:
    result = fields.get("result")
    why = result.get("error") if isinstance(result, Mapping) else result
    return Sentence(f"The step after run {fields['run_id']} did not start. {_stop(_one_line(why))}".rstrip())


def _needs_decision(fields: Fields) -> Sentence:
    return Sentence(
        f"{_capitalized(_target(fields)) or 'A PR'} needs your decision. {_stop(_one_line(fields['reason']))}"
    )


def _next_step_held(fields: Fields) -> Sentence:
    step = str(fields["action_id"]).replace("_", " ")
    return Sentence(f"After run {fields['run_id']}: {step} waits until the server is restarted")


# --- Pull requests ---------------------------------------------------------------------------------------------------

# By ComputedPRState value: the states pr_monitor announces.
PR_STATE_SENTENCES: dict[str, str] = {
    "approved_ci_green": "is approved and CI is green: ready to merge",
    "approved": "is approved",
    "changes_requested": "got change requests",
    "ci_failed": "has failing CI",
}


def _pr_changed(fields: Fields) -> Sentence:
    state = str(fields["state"])
    return Sentence(f"PR #{fields['pr']} {PR_STATE_SENTENCES.get(state) or 'is now ' + state.replace('_', ' ')}")


# --- Supervisor ------------------------------------------------------------------------------------------------------


def _planner_failed(fields: Fields) -> Sentence:
    who = vendor(fields.get("model"))
    category = fields.get("category")
    fixes = {
        "ModelUnavailableError": f"check the key's budget and allowed models at {who}, or choose another model in "
        "Settings, Models.",
        "BillingError": f"raise the limit at {who} or wait until it renews.",
        "ConfigurationError": "check the key on the Connections page.",
    }
    cause = llm_cause(fields.get("model"), category, fields.get("error"))
    return Sentence(
        f"Planner: {_stop(cause)} The supervisor follows its fixed rules meanwhile.",
        fix=fixes.get(str(category), ""),
        topic="planner",
    )


def _waiting_approvals(fields: Fields) -> Sentence:
    count = int(fields["count"])
    if not count:
        return Sentence("", resolves="approvals")  # nothing to say, but the next number is news again
    return Sentence(
        f"Supervisor: {_plural(count, 'action')} wait{'s' if count == 1 else ''} for your approval",
        once=True,
        topic="approvals",
    )


def _queue_changed(fields: Fields) -> Sentence:
    parts = [
        f"{verb} {', '.join(f'#{issue}' for issue in fields[key])}"
        for key, verb in (("added", "added"), ("removed", "removed"))
        if fields.get(key)
    ]
    return Sentence(f"Queue: {' and '.join(parts) or 'changed'}, {fields['queue_size']} waiting")


def _connection_back(fields: Fields) -> Sentence:
    return Sentence(
        f"The network is back after {_duration(float(fields['down_for_seconds']))}",
        resolves="network",
        server_wide=True,
    )


def _next_model_asked(fields: Fields) -> Sentence | None:
    if not fields["to_model"]:
        return None  # the last one: llm.fallback.exhausted follows
    refused, following = _short_model(fields["from_model"]), _short_model(fields["to_model"])
    cause = llm_cause(fields["from_model"], fields.get("category"), fields.get("error"))
    return Sentence(f"Asking {following} instead of {refused}: {_stop(cause)}")


def _no_model_left(fields: Fields) -> Sentence | None:
    if fields.get("role") == "planner":
        return None  # planner.llm_call_error says it with what happens next
    chain = ", ".join(_short_model(model) for model in fields["chain"])
    return Sentence(f"No model answered ({chain}). {_stop(_one_line(fields.get('error')))}")


# --- Server ----------------------------------------------------------------------------------------------------------


def _server_started(fields: Fields) -> Sentence:
    projects, supervised = list(fields["projects"]), list(fields["supervised"])
    head = f"Watching {_plural(len(projects), 'project')}"
    if not supervised:
        return Sentence(f"{head}. The supervisor is off.", server_wide=True)
    return Sentence(f"{head}. The supervisor runs in {', '.join(supervised)}.", server_wide=True)


def _missing_minutes(fields: Fields) -> Sentence:
    return Sentence(
        f"GitHub does not show the CI minutes of {fields['owner']}, so SOVA does not hold work back for them",
        server_wide=True,
    )


def _read_failed(what: str) -> Callable[[Fields], Sentence]:
    def speak(fields: Fields) -> Sentence:
        cause = next((fields[key] for key in _CAUSE_FIELDS if fields.get(key)), "")
        cause = _cause(cause or exception_line(str(fields.get("exception") or "")))
        return Sentence(f"Could not read {what}. {_stop(cause)}".rstrip())

    return speak


_OPEN_PRS_READ = ("git.list_open_prs.failed", "git.list_open_prs.parse_failed")
_MERGED_PRS_READ = ("git.list_merged_prs.failed", "git.list_merged_prs.parse_failed")
_ISSUES_READ = ("list_tasks.failed", "list_tasks.rate_limited", "list_tasks.bad_json")


def _page_failed(fields: Fields) -> Sentence:
    cause = _cause(exception_line(str(fields.get("exception") or "")))
    return Sentence(f"The request {fields['method']} {fields['route']} failed. {_stop(cause)}".rstrip(), note=_LOG_NOTE)


def _no_worktree(fields: Fields) -> Sentence:
    return Sentence(
        f"{_capitalized(_target(fields)) or 'A run'} was not started: it has no worktree of its own to work in"
    )


def _retired_routes(fields: Fields) -> Sentence:
    return Sentence(f"The stored model routes {', '.join(fields['routes'])} no longer exist and are ignored")


SENTENCES: dict[str, Speaker] = {
    # Server
    "uvicorn.listening": Template("SOVA is running at {url}", server_wide=True),
    "uvicorn.stopping": Template("Stopping SOVA", server_wide=True),
    "uvicorn.stopped": Template("SOVA stopped", server_wide=True),
    "server.projects": _server_started,
    "server.restart_required": Template(
        "SOVA's code changed since this server started, so automatic starts are on hold",
        fix="sova server restart",
        server_wide=True,
    ),
    "db.pre_migration_backup_written": Template("The database is being upgraded. A copy from before is {path}"),
    "scheduler.started": Template("New issues are picked up automatically", server_wide=True),
    "scheduler.crash": Template(
        "Automatic pickup of issues crashed and stays off", fix="sova server restart", note=_LOG_NOTE, server_wide=True
    ),
    "connectivity.down": Template("The network is down, checking again soon", topic="network", server_wide=True),
    "connectivity.recovered": _connection_back,
    # Runs
    "agent.started": _run_started,
    "command.started": _run_started,
    _RUN_ENDED: _run_finished,
    "agent.stopped": _run_stopped,
    "agent.outcome_validation_failed": ToldBy(_RUN_ENDED),
    "task_run.downgraded": ToldBy(_RUN_ENDED),
    "recovery.stale_run": _run_lost,
    "watchdog.killing_agent": Template("The watchdog stops a stuck run. {detail}"),
    "watchdog.step_limit_applies": Template(
        "Run {run_id} may spend {limit_minutes} min on {step}, so the watchdog stops it after {kill_after_minutes} min"
        " instead of {step_kill_minutes}"
    ),
    "auto_handoff.held_restart_required": _next_step_held,
    "auto_handoff.start_refused": _next_step_refused,
    "auto_handoff.ownership_refused": ToldBy("auto_handoff.start_refused"),
    "auto_handoff.circuit_breaker": _needs_decision,
    "start_command.stale_copy_replaced": Template(
        "The {command} command {where} is {reason}, so SOVA's current one was used"
    ),
    "agent.worktree_isolation_failed": _no_worktree,
    "command.worktree_isolation_failed": _no_worktree,
    # Pages
    "dashboard.unhandled_exception": _page_failed,
    "snapshot.rebuild_failed": Template("The Work page could not refresh and shows its last state", note=_LOG_NOTE),
    "work_items.graph_timeout": Template("Issue dependencies take long to load, so the Work page shows without them"),
    "work_titles.deadline_passed": Template("Titles take long to load, so {asked} items show only their number"),
    # Pull requests
    "pr_monitor.notified": _pr_changed,
    "git.list_open_prs.failed": _read_failed(_OPEN_PRS),
    "work_items.prs_failed": UnlessTold(_OPEN_PRS_READ, _read_failed(_OPEN_PRS)),
    "planner.open_prs_failed": UnlessTold(_OPEN_PRS_READ, _read_failed(_OPEN_PRS)),
    "git.list_merged_prs.failed": _read_failed("the merged PRs"),
    "work_board.merged_prs_failed": UnlessTold(_MERGED_PRS_READ, _read_failed("the merged PRs")),
    "list_tasks.failed": _read_failed(_ISSUES),
    "queue_maintenance.list_tasks_failed": UnlessTold(_ISSUES_READ, _read_failed(_ISSUES)),
    "planner.issue_counts_unavailable": UnlessTold(_ISSUES_READ, _read_failed(_ISSUES)),
    "git.conditional.probe_failed": _read_failed("what changed on GitHub"),
    "git.review_data.failed": _read_failed("a PR's reviews"),
    # Supervisor and models
    "config.retired_routes_ignored": _retired_routes,
    "planner.llm_call_error": _planner_failed,
    "planner.recovered": Template("Planner: works again", resolves="planner"),
    "poll.progression_pending_approval": _waiting_approvals,
    "queue_maintenance.updated": _queue_changed,
    "ci_budget.no_billing_endpoint": _missing_minutes,
    "llm.fallback.advance": _next_model_asked,
    "llm.fallback.exhausted": _no_model_left,
}

# Every event an ``UnlessTold`` sentence gives way to.
SOURCES = frozenset(
    event for speaker in SENTENCES.values() if isinstance(speaker, UnlessTold) for event in speaker.events
)

_CAUSE_FIELDS = ("error", "detail", "reason", "stderr", "final_error", "message")
_HIDDEN_FIELDS = frozenset(
    {"event", "level", "timestamp", "component", "project", "project_path", "exception", "stack"}
    | {"issue", "pr", "pr_number", "run_id"}
    | set(_CAUSE_FIELDS)
)


def _words(event: str) -> str:
    """``git.list_open_prs.failed`` as "Git list open prs failed"."""
    words = [word for word in re.split(r"[._]+", event) if word]
    text = " ".join(_ACRONYMS.get(word, word) for i, word in enumerate(words) if i == 0 or word != words[i - 1])
    return text[:1].upper() + text[1:]


def generic(event: str, fields: Fields) -> Sentence:
    """The sentence of an event with no wording of its own: its name in words, its cause and a few short fields."""
    if event.startswith("Traceback ("):
        return Sentence(exception_line(event), note=_LOG_NOTE)
    trace = str(fields.get("exception") or "")
    first = next((line for line in event.splitlines() if line.strip()), event)
    head = _one_line(first) if " " in event else _words(event)
    cause = next((_cause(fields[key]) for key in _CAUSE_FIELDS if fields.get(key)), "")
    cause = cause or (_cause(exception_line(trace)) if trace else "")
    about = [_target(fields)] if _target(fields) else []
    about += [f"run {fields['run_id']}"] if fields.get("run_id") else []
    details = [
        f"{key.replace('_', ' ')} {value}"
        for key, value in fields.items()
        if key not in _HIDDEN_FIELDS and isinstance(value, (str, int, float)) and 0 < len(str(value)) <= _DETAIL_MAX
    ]
    about += details[:_MAX_DETAILS]
    text = head + (f" ({', '.join(about)})" if about else "") + (f": {cause}" if cause else "")
    return Sentence(text, note=_LOG_NOTE if trace else "")


def sentence_for(event: str, fields: Fields, *, problem: bool) -> Sentence | None:
    """What to say for *event*, or None to say nothing. *problem* is a warning or an error, which is never lost."""
    speaker = SENTENCES.get(event)
    if speaker is None:
        return generic(event, fields) if problem else None
    try:
        return speaker(fields)
    except Exception:  # noqa: BLE001 (a log line with an unexpected field must still be told and never raise)
        return generic(event, fields)
