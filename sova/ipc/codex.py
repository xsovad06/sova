"""Codex CLI stream event parser: maps ``codex exec --json`` events onto ``StreamEvent`` / ``LLMResult``.

docs/architecture/sova-ipc.md lists the mapping. Reasoning items produce no output, and an unknown event or item type is
ignored, so a future Codex schema addition cannot terminate stream processing.

A stream that ends before any terminal event produces no ``result`` at all, since nothing tells the parser that the
stream closed. The caller must treat that as a failure, never as a free success.

``CodexStreamParser`` is stateful, so one instance belongs to exactly one Codex process: shared, concurrent agents'
thread ids and terminal latches would interleave. ``CodexRuntime.create_stream_parser()`` returns a new one per call;
``CodexRuntime.parse_output()`` uses one held on the singleton runtime, for a single stream only.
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


# Extra scan window beyond the caller's cap: it bounds the regex scan of an output that can approach 10 MB. Strategy 2
# in ``_redact_and_truncate`` drops this many characters, so it must exceed the widest fixed-width value in
# ``_SENSITIVE_PATTERNS`` (``github_pat_\w{82,}``).
# It does not bound an unbounded value with trailing context: the head of a JWT or of a long connection-string password
# can stay visible. Accepted, explained in docs/architecture/sova-ipc.md and pinned by ``TestBoundaryMarginResidual``:
# weigh it before adding such a pattern.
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

    In that order, because a cut can slice a secret below its pattern's match width and leave a fragment no pattern
    finds. Bounding the scan window is such a cut too, so three safe ones are tried in order; they differ in how much
    text survives.

    1. The last whitespace inside the margin region (``[max_chars, window)``): no sensitive value holds whitespace, and
       the full ``max_chars`` are kept.
    2. Without whitespace there, redact the window and drop the margin region, the only part that can hold a sliced
       fragment (``_BOUNDARY_MARGIN_CHARS`` names the exceptions). Backing the cut up to an earlier whitespace would
       throw away most of an unbroken blob.
    3. The last whitespace before ``max_chars``, when redaction shrank the text so far that strategy 2 leaves nothing (a
       ``curl`` carrying a bearer token).

    Empty when the window holds no whitespace and redacts away to nothing.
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
    """A usage field as a non-negative int, else 0: a bad usage payload must never suppress the terminal result.

    A present but unusable value is logged at debug, or an upstream schema change would show only as silent zeros.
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
    """The reasoning-token count from either shape Codex may report, or ``None`` when neither is present.

    ``codex exec --json`` reports usage flat, the OpenAI Responses API nests it under ``output_tokens_details``.
    ``None`` means "unreported", so ``ExecutionContext.add_usage()`` does not count it as a confirmed zero; a present
    but unusable value is 0, as in ``_coerce_usage_int``.
    """
    if not isinstance(usage, dict):
        return None
    if "reasoning_output_tokens" in usage:
        return _coerce_usage_int(usage, "reasoning_output_tokens")
    if "output_tokens_details" in usage:
        # Present, if maybe not a dict: _coerce_usage_int() makes that 0, not this function's "field absent" None.
        return _coerce_usage_int(usage.get("output_tokens_details"), "reasoning_tokens")
    return None


def _str_field(obj: Any, key: str) -> str:
    """Read a string field, mapping missing, ``None``, and non-string values to ``""``.

    ``str(obj.get(key, ""))`` would render an explicit JSON ``null`` as the text ``"None"``.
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
        # Used only when the stream reports no model: what SOVA passed to `codex exec --model` (CodexConfig.model).
        # Empty means the CLI picked its own default, which SOVA does not know.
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
        # From the spawn's auth mode (CodexRuntime.create_stream_parser()), since the stream carries no cost figure.
        # UNKNOWN keeps an unpriced $0; ESTIMATED prices each terminal result (_cost_of()).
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

        Only a metered spawn (``ESTIMATED``) is priced; any other stays at $0, and a model with no price entry is
        ``UNKNOWN`` at $0. Missing usage on a priced model depends on the event. A failure (*failure*) usually carries
        none and is a $0 ``ESTIMATED``, so one failed turn does not turn the step's estimate into a lower bound; that
        session is not billed, so recovery still prices it from its rollout. A ``turn.completed`` without usage is an
        anomaly and stays ``UNKNOWN``: a $0 estimate would read as complete for a turn that did run. The model is priced
        first, so an unpriced model is logged whatever shape the usage has.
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
        # Not a JSON object: surface the line rather than dropping it, stripped like every other runtime's content
        # event.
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
        # Cleared when this thread names no model: the prior thread's value may be wrong for it.
        self._model = _str_field(data, "model")
        self._reset_for_turn()

    def _reset_for_turn(self) -> None:
        # A new turn lifts the terminal latch, or a thread of several turns would report only the first one's usage. The
        # thread id stays: it spans the whole thread.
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
        # Recorded even when the preview redacts away to nothing, or an earlier message would pass for the last answer.
        self._last_message_text = rendered
        # May over-report: redaction only shrinks text, so a message just over the cap can fit after all. That is far
        # cheaper than the false negative a length check on the capped text would give.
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
        # ``text`` is the last message as shown in the stream, redacted and capped, unlike ``ClaudeCodeRuntime``'s
        # verbatim result. A consumer that needs the full answer reads ``full_text``, redacted but not capped.
        if self._terminal_emitted:
            log.debug("codex.duplicate_terminal_event", event_type="turn.completed")
            return None
        self._terminal_emitted = True

        usage = data.get("usage")
        # Most specific first: the turn's own model, the thread's, then the configured one. Observed beats configured: a
        # CLI that silently substituted a model should be reported as what it ran.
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
        # The CLI retries the stream itself and reports each attempt as an ``error`` event. It ends nothing: the turn's
        # own terminal event still decides. As a progress line it stays out of a conversation's answer text.
        message = _redact_and_truncate(_error_message(data))
        log.info("codex.stream_reconnecting", message=message, after_terminal=self._terminal_emitted)
        return StreamEvent(type="content", text=message, lines=[message], kinds=[KIND_PROGRESS])

    def _on_terminal_failure(self, data: dict[str, Any], event_type: str) -> StreamEvent | None:
        # Every ``error`` but the reconnect diagnostic ends the turn, so an unrecognised one is never swallowed. Should
        # Codex emit another non-fatal one, the latch hides the real ``turn.completed`` and the turn reads as failed.
        # Deliberate: reporting success on a failed turn is the worse mistake.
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
            # Read here too: a failed turn still consumed tokens, and reporting zero would make it look free. An error
            # event without usage reports 0 and stays unbilled, so recovery prices the session from its rollout.
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            reasoning_output_tokens=_coerce_reasoning_tokens(usage),
            session_id=self._thread_id,
            stop_reason="error",
        )
        return StreamEvent(type="result", text=result.text, result=result)
