"""Output streaming and stream-json parsing for agent processes."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from sova.ipc.claude_stream import claude_event_lines
from sova.llm.models import combine_cost_sources
from sova.runs.output_stream import get_output_stream_service
from sova.utils.formatting import strip_ansi
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.ipc.runtime import StreamParser
    from sova.runs.pool import AgentState

log = get_logger(component="dashboard.output")


async def get_output(
    since: int = 0, slug: str | None = None, *, run_id: int
) -> tuple[list[str], list[datetime | None]]:
    """Get output lines since the given cursor for a specific agent run, with each line's write time.

    For an agent in memory ``since`` counts the run's lifetime lines (``output_seq``), which equals an index into
    the deque until the deque evicts and stays valid after, so a poller that resumes from the ``seq`` it was given
    never misses a line or reads one twice on a long run. Out of memory it is a stored ``line_number``.
    The two lists always have equal length. Falls back to the DB-persisted output when the agent is not
    in memory, then to a legacy log file for pre-migration runs, whose lines have no time (``None``).
    """
    from sova.core.output import read_lines, read_lines_from_file
    from sova.runs.pool import get_project_agents

    pa = get_project_agents(slug)

    agent = pa.agents.get(run_id)
    if agent is not None:
        lines, times = list(agent.output_lines), list(agent.output_times)
        start = _memory_offset(agent, len(lines), since)
        if agent.times_misaligned is True or len(lines) != len(times):
            # AgentState.buffer() keeps the two index-aligned. A writer that bypassed it would put every time on the
            # wrong line, and equal lengths at the cap would no longer reveal that, so the flag is sticky: log once,
            # send no times from then on (the client shows no time column) and keep the text readable.
            if agent.times_misaligned is not True:
                agent.times_misaligned = True
                log.warning("output_times.misaligned", run_id=run_id, lines=len(lines), times=len(times))
            return lines[start:], [None] * len(lines[start:])
        return lines[start:], times[start:]
    lines, times, total = await read_lines(pa.project_dir, run_id, since)
    if lines or total > 0:
        return lines, times
    file_output_path = pa.project_dir / ".claude" / "agent-output" / f"{run_id}.stdout"
    lines, times, _total = read_lines_from_file(file_output_path, since)
    if lines:
        return lines, times
    legacy_path = pa.project_dir / ".claude" / "agent-output" / f"{run_id}.log"
    lines, times, _total = read_lines_from_file(legacy_path, since)
    return lines, times


def _memory_offset(agent: AgentState, held: int, since: int) -> int:
    """Index into the deque of lifetime line number ``since``: the deque holds lines ``evicted`` to ``output_seq``."""
    evicted = max(0, agent.output_seq - held)
    return max(0, since - evicted)


def get_output_seq(slug: str | None = None, *, run_id: int) -> int | None:
    """Lines an in-memory agent has buffered over its life, or ``None`` when the agent is not in memory.

    Read with no ``await`` between it and ``get_output()`` or an SSE subscribe, it is exactly the number
    of lines that call sees: ``_buffer_line()`` counts a line and publishes it in one step.
    """
    from sova.runs.pool import get_project_agents

    agent = get_project_agents(slug).agents.get(run_id)
    return agent.output_seq if agent is not None else None


async def _buffer_line(agent: AgentState, text: str) -> None:
    """Append a line to the agent's deque, push it to SSE subscribers, and persist it to the DB.

    The append, the sequence count and the publish run with no ``await`` between them, so a subscriber
    that reads ``output_seq`` when it subscribes receives exactly the lines numbered from there on. The
    DB flush may suspend, so it comes after. ANSI escapes and trailing newlines are stripped first, and a line
    left empty is dropped, the same rule ``OutputWriter.write_line()`` applies. The live sequence matches the stored
    ``line_number`` only for a run this writer alone persists (``agent.output_writer`` set); a developer or researcher
    run is persisted by its own engine (``make_output_writer()``), so its stream and buffer are not the stored rows.
    """
    text = strip_ansi(text).rstrip("\n")
    if not text:
        return
    stamp = datetime.now(timezone.utc)
    agent.buffer(text, stamp)

    oss = get_output_stream_service()
    if oss.has_subscribers(agent.run_id):
        oss.publish(agent.run_id, text, stamp)

    if agent.output_writer:
        agent.output_writer.write_line(text)
        if agent.output_writer.should_flush():
            await agent.output_writer.flush()


async def _read_output(agent: AgentState) -> None:
    """Background task to read stdout lines into the agent's deque and DB."""
    try:
        if agent.process is None:
            return
        async for line in agent.process.stdout_lines():
            for text in _parse_stream_lines(line, agent):
                await _buffer_line(agent, text)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (reader task must report and exit cleanly, never crash the event loop)
        log.exception("output_reader.failed", run_id=agent.run_id)
        msg = "[ERROR] Output reader crashed: agent may still be running"
        try:
            await _buffer_line(agent, msg)
        except (OSError, RuntimeError, SQLAlchemyError):
            log.debug("output_reader.error_line_write_failed", run_id=agent.run_id, exc_info=True)


def _parse_runtime_stream_line(line: str, agent: AgentState, parser: StreamParser) -> str:
    """Extract readable text from a line via a per-process runtime stream parser.

    Used for runtimes (currently only Codex) that expose a stateful
    ``create_stream_parser()`` result on ``agent.stream_parser``, so their
    own event format never needs to be understood here. The parser is passed
    in rather than read off *agent* so this function never has to assume the
    caller already proved it is set. A terminal failure result sets
    ``agent.stream_failure`` rather than raising, so ``_wait_and_finalize()``
    can downgrade even a zero exit code.

    Terminal-event deduplication (so a duplicate ``turn.completed``/
    ``turn.failed`` never surfaces twice) is enforced entirely inside
    ``CodexStreamParser.parse_line()``'s own internal latch; this function
    has no ``terminal_result`` attribute to consult and only ever reads the
    ``stop_reason`` of the single ``StreamEvent`` returned for this line.

    Also records ``result.model`` onto ``agent.runtime_model`` when the
    runtime reported one, so a later cost record (``sova.runs.db._record_cost()``)
    can attribute spend to the model the runtime actually ran instead of
    hardcoding the Claude Code default. ``result.cost_usd``/token counts are
    likewise recorded unconditionally (even when cost is exactly zero): a
    Codex subscription spawn, or a metered one on a model with no price entry,
    reports ``cost_usd=Decimal("0")``, and ``_record_cost()`` needs
    ``last_result_cost`` actually set (not left at its ``None`` default) to
    tell "confirmed zero" apart from "no terminal event ever arrived".

    Accumulated across calls, not overwritten: a thread that runs several
    turns (``CodexStreamParser._reset_for_turn`` lifts its terminal latch for
    exactly this reason) reports each turn's own usage, not a thread-cumulative
    total, so a later ``turn.completed`` must add to the running total rather
    than replace it. The cost source is combined the same way, so an unpriced
    turn keeps the summed cost marked ``unknown`` whatever turn came last.
    """
    event = parser.parse_line(line)
    if event is None:
        return ""
    if event.type != "result" or event.result is None:
        return event.text or ""

    result = event.result
    if result.session_id:
        agent.runtime_session_id = result.session_id
    if result.model:
        agent.runtime_model = result.model
    agent.last_result_cost_source = combine_cost_sources(agent.last_result_cost_source, result.cost_source)
    agent.last_result_cost = float(result.cost_usd) + (agent.last_result_cost or 0.0)
    agent.last_result_input_tokens = result.input_tokens + (agent.last_result_input_tokens or 0)
    agent.last_result_output_tokens = result.output_tokens + (agent.last_result_output_tokens or 0)
    agent.last_result_cache_read_tokens = result.cache_read_tokens + (agent.last_result_cache_read_tokens or 0)
    if result.cache_creation_tokens is not None:
        agent.last_result_cache_write_tokens = result.cache_creation_tokens + (
            agent.last_result_cache_write_tokens or 0
        )
    if result.reasoning_output_tokens is not None:
        agent.last_result_reasoning_tokens = result.reasoning_output_tokens + (agent.last_result_reasoning_tokens or 0)
    if result.stop_reason == "error":
        agent.stream_failure = result.text or "runtime reported a terminal failure"
        return f"\n--- Result [error]: {agent.stream_failure} ---"

    # ``result.text`` is the last agent message, already emitted as its own
    # content event, so echoing it would duplicate. A token summary marks the
    # end of the turn in the log viewer the way the Claude path's cost marker
    # does, without repeating content.
    return f"\n--- Result [tokens: {result.input_tokens} in / {result.output_tokens} out] ---"


def _add_reported_tokens(total: int | None, usage: dict[str, Any], key: str) -> int | None:
    """Add a Claude result event's ``usage[key]`` to *total*, or keep *total* when the event did not report it.

    A missing key, or a value that is not a non-negative int, adds nothing, so a field that no
    event reported stays ``None`` (a NULL column) and a malformed value cannot crash the reader.
    """
    value = usage.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return total
    return (total or 0) + value


def _parse_stream_line(line: str, agent: AgentState) -> str:
    """Readable text of an agent output line, with the lines of a multi-line event joined by newlines."""
    return "\n".join(_parse_stream_lines(line, agent))


def _parse_stream_lines(line: str, agent: AgentState) -> list[str]:
    """Extract the readable output lines from one agent output line.

    A Claude assistant event yields a line per text block and per tool call, an errored tool
    result yields one line, and every other event at most one.
    """
    if not line.strip():
        return []
    if agent.stream_parser is not None:
        text = _parse_runtime_stream_line(line, agent, agent.stream_parser)
        return [text] if text else []

    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return [line]
    if not isinstance(data, dict):
        return [line]

    if agent.phase_tally is not None:
        agent.phase_tally.observe(data)
    if data.get("type") in ("assistant", "user"):
        return claude_event_lines(data)
    text = _parse_claude_stream_text(data, agent)
    return [text] if text else []


def _parse_claude_stream_text(data: dict[str, Any], agent: AgentState) -> str:
    """Extract text from a Claude Code stream-json event that is not an assistant or user event."""
    msg_type = data.get("type", "")

    if msg_type == "content_block_delta":
        delta = data.get("delta", {})
        if delta.get("type") == "text_delta":
            return delta.get("text", "")

    if msg_type == "result":
        from sova.llm.models import build_claude_cli_result

        # Shared with the runtime stream path (build_claude_cli_result) so
        # the real model id (under "modelUsage") and cache token fields are
        # parsed consistently, instead of a bare ``total_cost_usd`` lookup
        # that drops the model and provenance entirely. ``is not None``, not
        # truthy: a genuinely confirmed ``total_cost_usd: 0`` must still mark
        # last_result_cost as "a terminal result arrived" rather than being
        # indistinguishable from "no result event yet", the same falsy-zero
        # bug the runtime path was fixed for.
        result = build_claude_cli_result(data)
        if result.model:
            agent.runtime_model = result.model
        agent.last_result_cost_source = result.cost_source
        agent.last_result_cost = float(result.cost_usd)
        # Summed, unlike the cost above: a session that resumes after background
        # tasks emits one result per segment, and while total_cost_usd is
        # cumulative across them, the token usage and num_turns cover their own
        # segment only. Tokens are read from the raw usage dict because
        # build_claude_cli_result() fills a missing key with 0, which would turn
        # a field no event reported into 0 instead of NULL. The key names below
        # are the ones build_claude_cli_result() reads: rename them in both places.
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        agent.last_result_input_tokens = _add_reported_tokens(agent.last_result_input_tokens, usage, "input_tokens")
        agent.last_result_output_tokens = _add_reported_tokens(agent.last_result_output_tokens, usage, "output_tokens")
        agent.last_result_cache_read_tokens = _add_reported_tokens(
            agent.last_result_cache_read_tokens, usage, "cache_read_input_tokens"
        )
        agent.last_result_cache_write_tokens = _add_reported_tokens(
            agent.last_result_cache_write_tokens, usage, "cache_creation_input_tokens"
        )
        if result.num_turns is not None:
            agent.last_result_num_turns = (agent.last_result_num_turns or 0) + result.num_turns
        return f"\n--- Result [cost: ${result.cost_usd}] ---"

    return ""


async def _read_stderr(agent: AgentState) -> None:
    """Background task to capture stderr lines into the agent's output deque and DB.

    A run with no dashboard writer (its own engine persists its rows) also keeps the last lines in
    ``agent.stderr_tail``, which finalization stores once the engine's rows are committed.
    """
    try:
        if agent.process is None:
            return
        async for line in agent.process.stderr_lines():
            if line.strip():
                text = f"[stderr] {line}"
                if agent.output_writer is None:
                    agent.stderr_tail.append(strip_ansi(text).rstrip("\n"))
                await _buffer_line(agent, text)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (reader task must report and exit cleanly, never crash the event loop)
        log.exception("stderr_reader.failed", run_id=agent.run_id)
