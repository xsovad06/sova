"""Regenerate a project's checked-in generated files after a sandboxed agent call (``render_cmd``, issue #1800).

Claude Code refuses writes to ``.claude/commands/`` and ``.claude/skills/`` from inside its sandbox, whatever the
sandbox settings allow, so an agent that edits a source of those files cannot render them. SOVA's own process does it
instead, in the run's worktree, before the check, the review stamp and the commit read the files.

A failed render decides nothing: it is logged, and the project's check (its drift tests) judges what is on disk.
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import weakref
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from sova.core.check_cache import UNREADABLE, worktree_path_states
from sova.core.context import RENDERED_PATHS_KEY, ExecutionContext
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.llm.egress import scan_and_redact
from sova.utils.env import scrub_check_env
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="core.render")

RENDER_TIMEOUT_SECONDS = 300

_OUTPUT_READ_BYTES = 64 * 1024
_OUTPUT_TAIL_CHARS = 2000
_LISTED_FILES = 20

# One render at a time per worktree. Weak values: an entry lives only as long as a render holds or awaits its lock.
_LOCKS: weakref.WeakValueDictionary[Path, asyncio.Lock] = weakref.WeakValueDictionary()


async def render_generated_files(ctx: ExecutionContext, command: str) -> None:
    """Run *command* in the run's worktree and record on *ctx* what it changed. Raises only when cancelled.

    Never falls back to the project's main checkout: without a worktree nothing runs.
    """
    worktree = ctx.worktree_dir
    if worktree is None:
        return
    lock = _LOCKS.setdefault(worktree, asyncio.Lock())
    async with lock:
        changed_earlier = ctx.render_changed_tree  # by the render of a call that ran at the same time
        # True until compared: a cancelled render leaves files nobody looked at.
        ctx.render_changed_tree = True
        # The render has its own bound, so a slow one must not use up the step's time and fail it.
        with ctx.step_clock_paused():
            before = await _path_states(worktree)
            try:
                failure, output = await _run_render(ctx, worktree, command)
            finally:
                # Also after a cancellation: a later render finds these files written and reports no change.
                changed, complete = await _uninterrupted(_record_changes(ctx, worktree, before))
    if failure:
        log.warning("render.failed", command=command, reason=failure, output=output)
        _write_lines(ctx, f"Regenerating files with `{command}` {failure}. The project's check decides.", output)
    if changed is None:
        log.warning("render.changes_unknown", command=command)
        _write_lines(
            ctx, f"SOVA could not list what `{command}` changed: check that new generated files are committed."
        )
        return
    ctx.render_changed_tree = changed_earlier or bool(changed) or not complete
    log.info("render.done", command=command, failed=bool(failure), changed=len(changed), files=changed[:_LISTED_FILES])
    if changed:
        more = f" and {len(changed) - _LISTED_FILES} more" if len(changed) > _LISTED_FILES else ""
        _write_lines(ctx, f"SOVA regenerated {len(changed)} file(s): {', '.join(changed[:_LISTED_FILES])}{more}")


async def _record_changes(
    ctx: ExecutionContext, worktree: Path, before: dict[str, str] | None
) -> tuple[list[str] | None, bool]:
    """The paths that changed, and whether every path could be read."""
    after = await _path_states(worktree)
    changed = _changed_paths(before, after)
    if changed:
        ctx.rendered_paths.update(changed)
        await _store_rendered_paths(ctx)
    return changed, after is not None and UNREADABLE not in after.values()


async def _uninterrupted[T](work: Coroutine[Any, Any, T]) -> T:
    """Await *work* to its end even when cancelled meanwhile, then raise the cancellation."""
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([task])
        raise


async def _path_states(worktree: Path) -> dict[str, str] | None:
    """The worktree's state, read a second time when the first read fails."""
    for _ in range(2):
        try:
            states = await worktree_path_states(worktree)
        except Exception:  # noqa: BLE001 (an unreadable worktree counts as changed and must not fail the step)
            log.warning("render.fingerprint_failed", exc_info=True)
            continue
        if states is not None:
            return states
    return None


def _changed_paths(before: dict[str, str] | None, after: dict[str, str] | None) -> list[str] | None:
    """What differs between two reads, or None when one failed.

    SOVA's own runtime state is left out: another process may write it meanwhile, and no commit may take it.
    """
    if before is None or after is None:
        return None
    return sorted(
        path
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path) and not path.startswith(RUNTIME_STATE_PATHS)
    )


async def _store_rendered_paths(ctx: ExecutionContext) -> None:
    """Put the paths on the run's record now, not at the end of the step: a run stopped before that is resumed too.

    The step then runs again, but its render finds the files already written and reports no change.
    """
    if ctx.task_run_id is None:
        return
    try:
        async with await get_session(ctx.project_dir) as session, session.begin():
            task_run = await session.get(TaskRun, ctx.task_run_id)
            if task_run is not None:
                stored = task_run.assessment_json or {}
                task_run.assessment_json = {**stored, RENDERED_PATHS_KEY: sorted(ctx.rendered_paths)}
    except Exception:  # noqa: BLE001 (the engine stores them again when the step ends)
        log.warning("render.paths_not_stored", run_id=ctx.task_run_id, exc_info=True)


async def _run_render(ctx: ExecutionContext, worktree: Path, command: str) -> tuple[str, str]:
    """Run *command*. Returns why it failed ("" when it did not) and the tail of its output."""
    try:
        with tempfile.TemporaryDirectory(prefix="sova-render-", ignore_cleanup_errors=True) as scratch:
            # Into a file, since run() returns no output of a command it had to kill.
            output = Path(scratch) / "output"
            result = await run(
                "sh",
                "-c",
                'exec sh -c "$1" >"$2" 2>&1',
                "sh",
                command,
                str(output),
                cwd=worktree,
                timeout=RENDER_TIMEOUT_SECONDS,
                env=scrub_check_env(config=ctx.config, quiet=True),
            )
            tail = _output_tail(output)
    except Exception as exc:  # noqa: BLE001 (a render that cannot start is reported and must not fail the step)
        return f"could not run ({exc})", ""
    if result.timed_out:
        return f"timed out after {RENDER_TIMEOUT_SECONDS}s", tail
    return ("" if result.success else f"failed with exit code {result.returncode}"), tail


def _output_tail(path: Path) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - _OUTPUT_READ_BYTES))
        text = handle.read().decode("utf-8", errors="replace")
    # Redacted before the cut, which could drop a secret's label and keep its value.
    return scan_and_redact(text).redacted_text.strip()[-_OUTPUT_TAIL_CHARS:]


def _write_lines(ctx: ExecutionContext, message: str, output: str = "") -> None:
    if ctx.output_writer is not None:
        for line in (message, *output.splitlines()):
            ctx.output_writer.write_line(line)
