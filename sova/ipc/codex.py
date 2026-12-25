"""Codex CLI stream event parser.

Maps documented ``codex exec --json`` lifecycle events onto SOVA's existing
``StreamEvent`` / ``LLMResult`` models (see ``sova/llm/models.py``), the same
models ``ClaudeCodeRuntime.parse_output()`` targets. User-visible agent
messages and concise command/file-change progress become ``content`` events;
``turn.completed`` becomes exactly one terminal ``result`` event carrying the
thread ID and token usage; an ``error`` that is only the CLI's own stream
reconnect note (``Reconnecting... 2/5``) is progress, not an outcome, and
becomes a ``content`` event; ``turn.failed`` / any other ``error`` become one terminal
``result`` with ``stop_reason="error"``, carrying whatever usage that event
itself happened to report (a turn that failed or was cancelled part-way still
spent whatever tokens it had already consumed before failing). Reasoning
items produce no output at all, and unknown event or item types are ignored
(logged at debug) so a future Codex schema addition cannot terminate stream
processing.

A stream that ends (process exit, kill, cancellation) before any terminal
event (``turn.completed``, ``turn.failed``, ``error``) ever arrives produces
no terminal ``result`` at all: there is simply no further line to call
``parse_line()`` on. This is a deliberate contract, not an oversight: the
parser has no "stream closed" signal to react to, so the caller (today
``sova.core.agent_dispatch._run_agent_process()``) is the one that must treat
a drained stream with no result as a failure, never synthesize a free or
zero-cost success for it.

``CodexStreamParser`` is stateful: it remembers the thread ID reported by
``thread.started`` for a later ``turn.completed``, and latches after the
first terminal event so a duplicate ``turn.completed`` / ``turn.failed`` /
``error`` cannot emit a second result for the same turn. ``turn.started``
and ``thread.started`` lift that latch, so a thread running several turns
reports each one rather than only the first. One instance therefore
belongs to exactly one Codex process's output stream.

``CodexRuntime.parse_output()`` does **not** satisfy that on its own,
because it delegates to a single parser held on the runtime object, and the
runtime itself is a module-level singleton (``get_runtime()``): that
convenience parser is shared by every concurrent Codex agent, so their
thread IDs and terminal latches would interleave. ``AgentRuntime`` instead
exposes ``create_stream_parser()``, which ``CodexRuntime`` overrides to
return a brand-new ``CodexStreamParser`` on every call. The dashboard's
stream tailer (``sova/runs/output.py``) calls it once
per spawned process and keeps the result on that process's own
``AgentState``, so each agent's thread id, model, cost-source provenance,
last message, and terminal latch all stay isolated from every other
concurrent agent.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from sova.ipc.claude_stream import KIND_PROGRESS, KIND_TOOL
from sova.llm.egress import scan_and_redact
from sova.llm.models import CostSource, LLMResult, StreamEvent, StreamMessage, estimate_openai_cost
from sova.utils.logging import get_logger

log = get_logger(component="ipc.codex")

# Models a metered spawn ran with no LiteLLM price entry, already logged: every parser is per spawn, so a
# per-instance set would repeat the warning on each spawn of the same unpriced model.
_UNPRICED_MODELS_LOGGED: set[str] = set()


def metered_cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> tuple[Decimal, CostSource]:
    """A metered Codex spawn's estimated cost and provenance: ``ESTIMATED``, or ``UNKNOWN`` at $0 when unpriced.

    Shared by the stream parser and rollout recovery (``sova.ipc.codex_recovery``), so a recovered spawn is priced
    like its own stream would have been, and a model's pricing gap is logged once per process on either path.
    """
    cost = estimate_openai_cost(model, input_tokens, cached_tokens, output_tokens)
    if cost is None:
        if model not in _UNPRICED_MODELS_LOGGED:
            _UNPRICED_MODELS_LOGGED.add(model)
            log.warning(
                "codex.cost_unpriced_model",
                model=model or "(unreported)",
                hint=(
                    "no LiteLLM price entry for this model, or litellm not installed (see "
                    "llm.litellm_price_table_unavailable); cost recorded as $0 unknown"
                    if model
                    else "no model reported: set codex.model so the cost can be estimated; recorded as $0 unknown"
                ),
            )
        return Decimal("0"), CostSource.UNKNOWN
    return cost, CostSource.ESTIMATED


# Margin applied to the scan window beyond the caller's own cap, so an
# unbounded aggregated command output string (can approach the 10 MB
# subprocess line limit) never turns the regex scan into an expensive
# full-buffer walk, while still leaving room to move the cut off a secret
# and onto a whitespace boundary.
#
# Sizing, and what it does and does not bound. Strategy 2 in
# ``_redact_and_truncate`` drops this many characters from the tail of the
# redacted window, so it bounds a sliced secret only when the pattern's
# *value* sits at the end of its match and has a fixed minimum width. Every
# such pattern in ``_SENSITIVE_PATTERNS`` is covered: the widest requirement
# is ``github_pat_\w{82,}``, whose value can fall at most 81 characters short
# of matching, so 256 is comfortable headroom.
#
# It does not bound a pattern whose match needs trailing context after an
# unbounded value, because the sliced fragment is then as long as the value:
# a JWT (third segment ``{10,}``) and a connection string (password up to
# ``@``). For those, strategy 2 can leave the front of the match visible,
# which for a JWT is its header and payload segments (the signature is always
# inside the dropped tail, so the token stays unusable) and for a connection
# string longer than the margin is the leading characters of the password.
# That residual is accepted rather than fixed: only a whitespace cut
# (strategies 1 and 3) is provably safe, and strategy 2 exists precisely to
# avoid collapsing an unbroken blob back to a whitespace cut. Weigh it before
# adding a pattern with an unbounded value plus trailing context.
# ``TestBoundaryMarginResidual`` in ``tests/test_codex_parser.py`` pins the
# behaviour so it cannot regress silently in either direction.
_BOUNDARY_MARGIN_CHARS = 256
# Cap applied to the final, already-redacted content text.
_MAX_CONTENT_CHARS = 2000
_MAX_COMMAND_CHARS = 200
# Head (not tail) of a command's aggregated output: redaction runs before
# truncation, so slicing from the front keeps the scan and the cut aligned.
_MAX_OUTPUT_HEAD_CHARS = 500
_MAX_FILE_CHANGE_PATHS = 10

_NO_OP_EVENT_TYPES = frozenset({"item.updated"})
# The note ``codex exec --json`` sends as an ``error`` event while it retries a dropped model stream itself
# ("Reconnecting... 2/5", optionally followed by the cause). Anchored and exact: any other ``error`` stays terminal,
# also one whose message merely mentions reconnecting.
_RECONNECT_DIAGNOSTIC_RE = re.compile(r"Reconnecting(?:\.\.\.|\u2026) \d+/\d+(?:\s|$)")


_WHITESPACE_RE = re.compile(r"\s")


def _last_whitespace_in(text: str, start: int, stop: int) -> int | None:
    """Index of the last whitespace character in ``text[start:stop]``, else None."""
    matches = list(_WHITESPACE_RE.finditer(text, start, stop))
    return matches[-1].start() if matches else None


def _redact_and_truncate(text: str, max_chars: int = _MAX_CONTENT_CHARS) -> str:
    """Redact secrets, then truncate.

    Order matters: truncating first could slice a secret in half below the
    redaction regex's match width, leaving a mangled fragment that no longer
    matches. Bounding the scan window is itself a truncation and carries the
    same hazard, so the window cut is moved back onto a whitespace boundary
    before anything is scanned: no value matched by ``_SENSITIVE_PATTERNS``
    holds whitespace, so a secret straddling the cut is either scanned whole
    (and redacted) or dropped whole. Once that holds, the final cut to
    ``max_chars`` only ever slices already-redacted text.

    Three cut strategies are tried in order, all of them safe; they differ
    only in how much text survives.

    1. The last whitespace inside the margin region (``[max_chars, window)``).
       This is the only strategy that both cuts on whitespace and keeps the
       full ``max_chars`` the caller asked for.
    2. Redact the whole window and drop the margin region afterwards. Only
       the window's tail can hold a boundary-sliced fragment, because
       redaction never reorders text, and the margin covers every pattern
       whose secret value ends its match at a fixed minimum width. It does
       not cover a pattern needing trailing context after an unbounded value
       (JWT, connection string); see ``_BOUNDARY_MARGIN_CHARS`` for what can
       still surface there and why that is accepted. Used when the margin region
       holds no whitespace at all (an unbroken token spanning the cut), where
       strategy 1 would otherwise have to back the cut up far below
       ``max_chars`` and throw away most of the caller's budget: a command
       printing a 3 KB compact-JSON blob after a short header collapsed to
       just the header.
    3. The last whitespace anywhere before ``max_chars``. Strategy 2 drops a
       fixed character count from text that redaction may have shrunk, so on
       a secret-dense window it can consume the whole string: a ``curl``
       carrying a bearer token redacts down to 32 characters and vanishes
       from the stream entirely. Falling back to an early whitespace cut
       keeps such a line visible, truncated, rather than dropping it.

    A window with no whitespace anywhere that also redacts away to nothing
    has no cut point left and yields an empty string; the caller then emits
    no event for it.
    """
    if not text:
        return text
    window = max_chars + _BOUNDARY_MARGIN_CHARS
    if len(text) <= window:
        return scan_and_redact(text).redacted_text[:max_chars]

    boundary = _last_whitespace_in(text, max_chars, window)
    if boundary is not None:
        return scan_and_redact(text[:boundary]).redacted_text[:max_chars]

    redacted = scan_and_redact(text[:window]).redacted_text
    trimmed = redacted[:-_BOUNDARY_MARGIN_CHARS][:max_chars]
    if trimmed:
        return trimmed

    early = _last_whitespace_in(text, 0, max_chars)
    if early is None:
        return ""
    return scan_and_redact(text[:early]).redacted_text[:max_chars]


def _coerce_usage_int(usage: Any, key: str) -> int:
    """Defensively coerce a usage field to a non-negative int, else 0.

    Missing, null, non-dict ``usage``, non-integer, negative, or
    string-encoded values all coerce to 0 rather than being parsed:
    a bad usage payload must never suppress the terminal result.

    A key that is present but unusable is logged at debug. Without that,
    an upstream schema change (ints becoming strings, counts moving into
    a nested object) degrades to silent zeros in every token column with
    nothing in the run log to point at the cause.
    """
    if not isinstance(usage, dict):
        return 0
    if key not in usage:
        return 0
    value = usage[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        log.debug("codex.unusable_usage_value", key=key, value_type=type(value).__name__)
        return 0
    return value


_TOKEN_USAGE_KEYS = ("input_tokens", "output_tokens")


def _usage_reported(usage: Any) -> bool:
    """Whether *usage* carries a usable token count, so a priced estimate from it is a real reading.

    A missing, non-dict or malformed payload coerces to zero tokens, and pricing those zeros would label an unknown
    spend a confirmed $0 estimate. An explicit zero count is a reading.
    """
    if not isinstance(usage, dict):
        return False
    counts = (usage.get(key) for key in _TOKEN_USAGE_KEYS)
    return any(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts)


def _coerce_reasoning_tokens(usage: Any) -> int | None:
    """Read the reasoning-token count from either shape Codex may report.

    ``codex exec --json`` reports usage flat, but the OpenAI Responses API
    that backs it nests the same breakdown under
    ``output_tokens_details.reasoning_tokens``. Accepting both mirrors the
    ``item_type`` / ``type`` tolerance elsewhere in this parser: whichever
    shape arrives, the count is captured.

    Returns ``None``, not 0, when neither shape's field is present at all:
    matches the ``cache_creation_tokens`` convention this codebase uses
    elsewhere, where ``None`` means "unreported" and 0 means "confirmed
    zero". A turn that reported no reasoning breakdown at all must stay
    unreported so ``ExecutionContext.add_usage()`` does not count it as a
    confirmed-zero reading (issue #1128 review, round 4). 0 is still
    returned when the field is present but carries an unusable value, per
    ``_coerce_usage_int``'s own fail-safe.
    """
    if not isinstance(usage, dict):
        return None
    if "reasoning_output_tokens" in usage:
        return _coerce_usage_int(usage, "reasoning_output_tokens")
    if "output_tokens_details" in usage:
        # Key present, even if its value is not a usable dict: _coerce_usage_int
        # already coerces that case to 0, matching its own fail-safe for a bad
        # value on a present field, rather than this function's "field absent"
        # None.
        return _coerce_usage_int(usage.get("output_tokens_details"), "reasoning_tokens")
    return None


def _str_field(obj: Any, key: str) -> str:
    """Read a string field, mapping missing, ``None``, and non-string values to ``""``.

    ``str(obj.get(key, ""))`` only falls back on a missing key: an explicit
    JSON ``null`` still reaches ``str()`` and renders as the literal text
    ``"None"``, which then gets stored and displayed as if it were real
    content.
    """
    if not isinstance(obj, dict):
        return ""
    value = obj.get(key)
    return value if isinstance(value, str) else ""


def _error_message(data: dict[str, Any]) -> str:
    """The cause an ``error`` or ``turn.failed`` event reports: its ``error`` object's message, else its own."""
    error = data.get("error")
    if isinstance(error, dict):
        return _str_field(error, "message")
    if error:
        # A bare scalar under "error" still carries the cause; rendering
        # it beats falling through to the unrelated last agent message.
        return str(error)
    return _str_field(data, "message")


def _is_reconnect_diagnostic(data: dict[str, Any]) -> bool:
    """Whether an ``error`` event is the CLI's retryable stream-reconnect note, the only non-terminal ``error``."""
    return _RECONNECT_DIAGNOSTIC_RE.match(_error_message(data)) is not None


def _tool_event(text: str) -> StreamEvent:
    """A content event of one tool line, marked as such for a consumer that must not infer it from the text.

    An agent message stays a plain content event: a line-less event is read as answer text.
    """
    return StreamEvent(type="content", text=text, lines=[text], kinds=[KIND_TOOL])


class CodexStreamParser:
    """Stateful parser mapping Codex JSONL events to StreamEvent/LLMResult."""

    def __init__(
        self,
        max_content_chars: int = _MAX_CONTENT_CHARS,
        cost_source: CostSource = CostSource.UNKNOWN,
        model: str = "",
    ) -> None:
        self._thread_id = ""
        # The thread id only when thread.started carried it as a string: the rollout file name is built from it
        # (sova.ipc.codex_recovery), where _thread_id's str() of a non-string value would name no real session.
        self._session_id = ""
        self._model = ""
        # Lowest-precedence model fallback, supplied by the caller from the
        # spawn's own configuration (CodexConfig.model, i.e. the value SOVA
        # passed to `codex exec --model`), used only when the stream reports
        # no model of its own. Today's Codex JSONL may carry no model field
        # at all, and without this a run whose model SOVA itself selected
        # would still be recorded as the empty string. Empty means
        # CodexConfig.model was unset too, so the CLI picked its own default
        # and SOVA genuinely does not know which model ran.
        self._configured_model = model
        self._last_message_text = ""
        self._last_message_truncated = False
        # The same message redacted but not capped: see LLMResult.full_text.
        self._last_message_full_text: str | None = None
        # Numbers the spawn's agent messages, across its turns: an item id need not be unique over them.
        self._message_count = 0
        self._terminal_emitted = False
        # Overridable per instance: the default is a display cap for a
        # terminal stream, but a non-display consumer (e.g. the reviewer's
        # repo-context sub-call) can budget for a larger last-message copy.
        self._max_content_chars = max_content_chars
        # Resolved once by the caller from the spawn's own auth mode (see
        # CodexRuntime.create_stream_parser()), never inferred here from the
        # stream itself: the terminal event carries no cost figure to read
        # one way or the other, only token counts. Defaults to UNKNOWN so a
        # caller that does not know or care about auth mode (tests) keeps
        # an unpriced $0. ESTIMATED (a metered spawn) prices each terminal
        # result from its own usage and model (_cost_of()), falling back to
        # UNKNOWN per result when the model has no price entry.
        self._cost_source = cost_source

    @property
    def session_id(self) -> str:
        """The current thread's id as ``thread.started`` reported it, ``""`` before one or for a non-string id."""
        return self._session_id

    @property
    def cost_source(self) -> CostSource:
        """The cost provenance this spawn's results carry, before a per-result downgrade for an unpriced model."""
        return self._cost_source

    def _cost_of(self, model: str, usage: Any, *, failure: bool = False) -> tuple[Decimal, CostSource]:
        """The dollar cost and provenance of one terminal result's token *usage* on *model*.

        Only a metered spawn (``ESTIMATED``) is priced; a subscription or unknown spawn stays at $0. A metered
        spawn whose model has no price entry is ``UNKNOWN`` at $0. Missing or malformed usage on a priced model
        depends on the event. A ``turn.failed`` or ``error`` (*failure*) usually carries none, and the spec's edge
        case applies: a $0 ``ESTIMATED``, so one failed turn does not turn the step's summed estimate into a lower
        bound; a session whose failure reported no usage is not billed, so recovery still prices it from its
        rollout (``sova.core.agent_dispatch``). A ``turn.completed`` without usage is an anomaly and stays
        ``UNKNOWN`` (stricter than the spec on purpose): a $0 estimate would read as a complete figure for a turn
        that did run. The model is priced first, so an unpriced model's gap is logged whatever shape the usage has.
        """
        if self._cost_source is not CostSource.ESTIMATED:
            return Decimal("0"), self._cost_source
        cost, source = metered_cost(
            model,
            _coerce_usage_int(usage, "input_tokens"),
            _coerce_usage_int(usage, "cached_input_tokens"),
            _coerce_usage_int(usage, "output_tokens"),
        )
        if not _usage_reported(usage):
            return Decimal("0"), source if failure else CostSource.UNKNOWN
        return cost, source

    @property
    def model(self) -> str:
        """The best model known before a terminal event: the thread's own, else the configured one."""
        return self._model or self._configured_model

    def parse_line(self, line: str) -> StreamEvent | None:
        """Parse a single line of Codex ``exec --json`` output.

        Returns None for blank lines, no-op lifecycle events, unknown
        event/item types, and suppressed duplicate terminal events.
        """
        stripped = line.strip()
        if not stripped:
            return None

        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
        # Not JSON at all, or valid JSON that is not an object (a bare scalar
        # or list): surface the line rather than dropping it. Uses the stripped
        # form so a stray line renders like every other runtime's content event
        # instead of carrying its trailing newline and indentation through.
        if not isinstance(data, dict):
            return StreamEvent(type="content", text=_redact_and_truncate(stripped))

        raw_type = data.get("type")
        event_type = raw_type if isinstance(raw_type, str) else ""

        if event_type == "thread.started":
            self._reset_for_thread(data)
            return None
        if event_type == "turn.started":
            self._reset_for_turn()
            return None
        if event_type == "item.started":
            return self._on_item_started(data)
        if event_type == "item.completed":
            return self._on_item_completed(data)
        if event_type == "turn.completed":
            return self._on_turn_completed(data)
        if event_type == "error" and _is_reconnect_diagnostic(data):
            return self._on_reconnect_diagnostic(data)
        if event_type in ("turn.failed", "error"):
            return self._on_terminal_failure(data, event_type)
        if event_type in _NO_OP_EVENT_TYPES:
            return None

        log.debug("codex.unknown_event", event_type=event_type)
        return None

    def _reset_for_thread(self, data: dict[str, Any]) -> None:
        # A reused parser instance may see a new thread after a prior turn's
        # terminal event; adopt the new thread id and start its first turn.
        raw_thread_id = data.get("thread_id")
        self._thread_id = "" if raw_thread_id is None else str(raw_thread_id)
        self._session_id = raw_thread_id if isinstance(raw_thread_id, str) else ""
        # Thread-level model, carried across every turn of this thread unless
        # a later turn.completed reports its own (see _on_turn_completed).
        # Unconditional, like thread_id above: a second thread.started with no
        # model field must clear a stale value from the prior thread, not
        # leave it attributed to a thread that may use a different model.
        self._model = _str_field(data, "model")
        self._reset_for_turn()

    def _reset_for_turn(self) -> None:
        # The terminal latch suppresses a duplicate terminal event for the
        # turn that emitted it, so it has to lift when the next turn opens.
        # A thread that runs several turns would otherwise report only the
        # first one's usage and drop every later result. The thread id is
        # deliberately kept: it spans the whole thread, not one turn.
        self._terminal_emitted = False
        self._last_message_text = ""
        self._last_message_truncated = False
        self._last_message_full_text = None

    @staticmethod
    def _item_payload(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """The event's item and its type, both empty when the payload is missing or malformed."""
        item = data.get("item")
        if not isinstance(item, dict):
            return {}, ""
        return item, str(item.get("item_type") or item.get("type") or "")

    def _on_item_started(self, data: dict[str, Any]) -> StreamEvent | None:
        item, item_type = self._item_payload(data)
        if item_type == "mcp_tool_call":
            name = ".".join(part for part in (_str_field(item, "server"), _str_field(item, "tool")) if part)
            return _tool_event(_redact_and_truncate(f"[{name or 'tool'}]", _MAX_COMMAND_CHARS))
        if item_type != "command_execution":
            return None
        command = _redact_and_truncate(_str_field(item, "command"), _MAX_COMMAND_CHARS)
        if not command:
            return None
        return _tool_event(f"$ {command}")

    def _on_item_completed(self, data: dict[str, Any]) -> StreamEvent | None:
        item, item_type = self._item_payload(data)
        if not item_type:
            return None

        if item_type == "reasoning":
            return None
        if item_type == "agent_message":
            return self._render_agent_message(item)
        if item_type == "command_execution":
            return self._render_command_completed(item)
        if item_type == "file_change":
            return self._render_file_change(item)

        log.debug("codex.unknown_item_type", item_type=item_type)
        return None

    def _render_agent_message(self, item: dict[str, Any]) -> StreamEvent | None:
        raw_text = _str_field(item, "text")
        # A blank message carries no answer: it must not replace an earlier real one.
        if not raw_text.strip():
            return None
        rendered = _redact_and_truncate(raw_text, self._max_content_chars)
        # Recorded even when the preview comes out empty (an unbroken blob that
        # redacts away under the boundary margin): the message still happened,
        # so its full text must not be lost, nor the turn report an earlier
        # message's preview and full text as its last answer.
        self._last_message_text = rendered
        # Necessary (not sufficient) condition for truncation: redaction only
        # ever shrinks text (secrets are replaced by a shorter "[REDACTED:...]"
        # tag), so a raw message that was already within the cap can never be
        # cut by the cap step. This can still over-report on a raw message
        # just over the cap that redaction happens to shrink back under it,
        # but that false positive is far cheaper than the false negative a
        # length check on the already-capped `rendered` text produces.
        self._last_message_truncated = len(raw_text) > self._max_content_chars
        # Redacted as one whole string, so a secret straddling the preview cut
        # is still caught; only the display cap is skipped.
        full_text = scan_and_redact(raw_text).redacted_text
        self._last_message_full_text = full_text
        self._message_count += 1
        # An empty preview still yields the event: it carries the message, and no consumer prints an empty text.
        message = StreamMessage(f"message-{self._message_count}", full_text)
        return StreamEvent(type="content", text=rendered, message=message)

    def _render_command_completed(self, item: dict[str, Any]) -> StreamEvent:
        command = _redact_and_truncate(_str_field(item, "command"), _MAX_COMMAND_CHARS)
        output = _redact_and_truncate(_str_field(item, "aggregated_output"), _MAX_OUTPUT_HEAD_CHARS)
        exit_code = item.get("exit_code")

        parts = [f"$ {command}" if command else "$ (command)"]
        if isinstance(exit_code, int) and not isinstance(exit_code, bool):
            parts.append(f"exit {exit_code}")
        if output:
            parts.append(output)
        return _tool_event(" | ".join(parts))

    def _render_file_change(self, item: dict[str, Any]) -> StreamEvent | None:
        changes = item.get("changes")
        if not isinstance(changes, list):
            return None
        paths = [str(c["path"]) for c in changes if isinstance(c, dict) and c.get("path")]
        if not paths:
            return None

        shown = paths[:_MAX_FILE_CHANGE_PATHS]
        summary = f"{len(paths)} file(s) changed: {', '.join(shown)}"
        if len(paths) > _MAX_FILE_CHANGE_PATHS:
            summary += f" (+{len(paths) - _MAX_FILE_CHANGE_PATHS} more)"
        return _tool_event(_redact_and_truncate(summary))

    def _on_turn_completed(self, data: dict[str, Any]) -> StreamEvent | None:
        # ``text`` is the last agent message as rendered for the stream, so it
        # is redacted and capped at ``_MAX_CONTENT_CHARS``. That diverges from
        # ``ClaudeCodeRuntime.parse_output()``, which passes its result text
        # through verbatim, so a consumer that treats the result as the turn's
        # full answer reads ``full_text``, the same message redacted but not
        # capped.
        if self._terminal_emitted:
            log.debug("codex.duplicate_terminal_event", event_type="turn.completed")
            return None
        self._terminal_emitted = True

        usage = data.get("usage")
        # Most specific wins: the turn's own model (covering a currently
        # undocumented per-turn override), then the thread-level model
        # captured at thread.started, then the configured model this spawn
        # asked for. Observed beats configured, since a CLI that silently
        # substituted a different model should be reported as what it ran.
        model = _str_field(data, "model") or self._model or self._configured_model
        input_tokens = _coerce_usage_int(usage, "input_tokens")
        output_tokens = _coerce_usage_int(usage, "output_tokens")
        cache_read_tokens = _coerce_usage_int(usage, "cached_input_tokens")
        cost_usd, cost_source = self._cost_of(model, usage)
        result = LLMResult(
            text=self._last_message_text,
            model=model,
            cost_usd=cost_usd,
            cost_source=cost_source,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            reasoning_output_tokens=_coerce_reasoning_tokens(usage),
            session_id=self._thread_id,
            stop_reason="end_turn",
            truncated=self._last_message_truncated,
            full_text=self._last_message_full_text,
        )
        return StreamEvent(type="result", text=result.text, result=result)

    def _on_reconnect_diagnostic(self, data: dict[str, Any]) -> StreamEvent:
        # The CLI retries the model stream itself and reports each attempt as an ``error`` event. It ends nothing:
        # the turn's own ``turn.completed`` (or ``turn.failed``) still decides it, and a stream that ends without
        # one fails in the caller. Surfaced as a progress line, so the run log shows the retries while a
        # conversation keeps the note out of the turn's answer text.
        message = _redact_and_truncate(_error_message(data))
        log.info("codex.stream_reconnecting", message=message, after_terminal=self._terminal_emitted)
        return StreamEvent(type="content", text=message, lines=[message], kinds=[KIND_PROGRESS])

    def _on_terminal_failure(self, data: dict[str, Any], event_type: str) -> StreamEvent | None:
        # Every ``error`` but the reconnect diagnostic (_is_reconnect_diagnostic()) is terminal for the turn, so an
        # unrecognised one can never be swallowed. If Codex emits another non-fatal ``error``, the latch set here
        # swallows the real ``turn.completed``, so the turn reports failure carrying only whatever usage the error
        # event itself happened to include. Deliberate: reporting a failure that succeeded is recoverable, while
        # reporting success on a failed turn is not, and lifting the latch for a later ``turn.completed`` would
        # emit two terminal results for one turn.
        if self._terminal_emitted:
            log.debug("codex.duplicate_terminal_event", event_type=event_type)
            return None
        self._terminal_emitted = True

        usage = data.get("usage")
        message = _redact_and_truncate(_error_message(data)) or self._last_message_text

        model = _str_field(data, "model") or self._model or self._configured_model
        input_tokens = _coerce_usage_int(usage, "input_tokens")
        output_tokens = _coerce_usage_int(usage, "output_tokens")
        cache_read_tokens = _coerce_usage_int(usage, "cached_input_tokens")
        cost_usd, cost_source = self._cost_of(model, usage, failure=True)
        result = LLMResult(
            text=message,
            model=model,
            cost_usd=cost_usd,
            cost_source=cost_source,
            # Read on this path too, not only on turn.completed: a turn that
            # failed or was cancelled part-way still consumed whatever tokens
            # it had already spent, and reporting zero for all of them is the
            # same "unpriced run looks free" blind spot the cost_source split
            # above exists to close. Every coercion helper tolerates a missing
            # or malformed payload, so an error event carrying no usage at all
            # still reports 0 tokens; on a metered spawn of a priced model its
            # cost is a $0 estimate (_cost_of()), and recovery prices the
            # session from its rollout, since a usage-less result is unbilled.
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            reasoning_output_tokens=_coerce_reasoning_tokens(usage),
            session_id=self._thread_id,
            stop_reason="error",
        )
        return StreamEvent(type="result", text=result.text, result=result)
