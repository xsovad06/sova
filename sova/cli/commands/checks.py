"""CLI commands: sova checks should-skip, record, prose, turn.

``should-skip`` and ``record`` let a command's full-check instruction (develop.md,
simplify.md, review.md, pr.md) avoid re-running an identical check the autonomous
pipeline already ran earlier in the same cycle (see sova.core.check_cache).
``prose`` runs the comment and docstring length check (sova.core.local_prose_rules).
``turn`` runs a full check in the machine-wide turn (sova.utils.check_turn).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer

if TYPE_CHECKING:
    from sova.core.local_prose_rules import ProseLimits
    from sova.core.local_sonar_rules import RuleFinding

app = typer.Typer(
    name="checks",
    help="Reuse full check-command results within a pipeline cycle, and run local checks.",
    no_args_is_help=True,
)

_CHECK_CMD_ARGUMENT = typer.Argument(help="The full check command, e.g. 'make check'.")
_CWD_OPTION = typer.Option(
    "--cwd", exists=True, file_okay=False, help="Worktree directory to check. Defaults to the current directory."
)


@app.command("should-skip")
def should_skip_cmd(
    check_cmd: Annotated[str, _CHECK_CMD_ARGUMENT],
    cwd: Annotated[Optional[Path], _CWD_OPTION] = None,
) -> None:
    """Exit 0 when an identical full check already passed earlier in this pipeline run, else 1."""
    from sova.core.check_cache import should_skip

    resolved_cwd = cwd if cwd is not None else Path.cwd()
    try:
        skip = asyncio.run(should_skip(resolved_cwd, check_cmd))
    except Exception as exc:  # noqa: BLE001 (any lookup failure degrades to running the real check)
        typer.echo(f"run (cache lookup failed: {exc})")
        raise typer.Exit(code=1) from None
    if skip:
        typer.echo("skip")
        raise typer.Exit(code=0)
    typer.echo("run")
    raise typer.Exit(code=1)


@app.command("record")
def record_cmd(
    check_cmd: Annotated[str, _CHECK_CMD_ARGUMENT],
    passed: Annotated[bool, typer.Option("--passed/--failed", help="Outcome of the check that just ran.")],
    cwd: Annotated[Optional[Path], _CWD_OPTION] = None,
) -> None:
    """Record a full check's outcome so a later call site in this cycle can reuse it.

    Always exits 0. The documented call is chained after the real check
    command (``<check> && sova checks record <check> --passed``), so a
    non-zero exit here would turn a passing check into an apparent failure
    and send the agent into its fix-and-re-run loop over nothing.
    """
    from sova.core.check_cache import record_result

    resolved_cwd = cwd if cwd is not None else Path.cwd()
    try:
        recorded = asyncio.run(record_result(resolved_cwd, check_cmd, passed=passed))
    except Exception as exc:  # noqa: BLE001 (advisory bookkeeping must never fail the check it follows)
        typer.echo(f"not recorded: {exc}")
        return
    typer.echo("recorded" if recorded else "not recorded")


@app.command("prose")
def prose_cmd(
    base: Annotated[str, typer.Option("--base", help="The ref the change is taken against, e.g. origin/main.")],
    cwd: Annotated[Optional[Path], _CWD_OPTION] = None,
) -> None:
    """Report over-long added comment blocks and function docstrings in Python files.

    Exits 1 with findings, 0 without and 2 on a usage error (an unresolvable
    --base, not a git repository). Runs even when ``validation.prose_budget``
    is off: the switch is read by the step and by invariants/prose-budget.sh.
    """
    from sova.core.local_prose_rules import prose_findings
    from sova.core.new_code_coverage import merge_base
    from sova.utils.shell import run

    async def findings(root: Path, limits: ProseLimits) -> list[RuleFinding] | str:
        resolved = await run("git", "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}", cwd=root)
        if not resolved.success:
            return f"cannot resolve --base {base!r}"
        base_sha = await merge_base(root, resolved.stdout.strip())
        if base_sha is None:
            return f"no merge base between HEAD and {base!r}"
        found = await prose_findings(root, base_sha, limits)
        return found if found is not None else "git could not list the added lines"

    start = cwd if cwd is not None else Path.cwd()
    top = asyncio.run(run("git", "rev-parse", "--show-toplevel", cwd=start))
    if not top.success:
        typer.echo(f"Not a git repository: {start}", err=True)
        raise typer.Exit(code=2)
    root = Path(top.stdout.strip())
    result = asyncio.run(findings(root, _prose_limits(root)))
    if isinstance(result, str):
        typer.echo(f"Usage error: {result}", err=True)
        raise typer.Exit(code=2)
    for f in result:
        typer.echo(f"{f.path}:{f.line}: [{f.rule}] {f.message}")
    raise typer.Exit(code=1 if result else 0)


def _prose_limits(root: Path) -> ProseLimits:
    """The project's limits, or the defaults (with a warning) when its config cannot be loaded."""
    from sova.config.loader import load_config
    from sova.core.local_prose_rules import ProseLimits

    try:
        return ProseLimits.from_config(load_config(root).validation)
    except Exception as exc:  # noqa: BLE001 (an unloadable config must not stop a check that has defaults)
        typer.echo(f"Config not loaded ({exc}); using the default limits.", err=True)
        return ProseLimits()


# `sova checks turn` ends with this when it did not run the command (EX_TEMPFAIL: try again later). Outside
# pytest's 0 to 5 and make's 2, so it is never read as the command's own verdict.
TURN_BUSY_EXIT_CODE = 75

# An agent's Bash call has a time limit of its own, so a wait inside it has to stay short.
_DEFAULT_TURN_WAIT_SECONDS = 60

# Seconds a stopped check gets to exit after SIGTERM before what is left of it is killed (as in sova.utils.shell).
_STOP_GRACE_SECONDS = 2

# Seconds between two looks at what the running check has started.
_TREE_WATCH_SECONDS = 1.0


@app.command("turn")
def turn_cmd(
    command: Annotated[list[str], typer.Argument(help="The check to run, after `--`.")],
    max_wait: Annotated[
        int, typer.Option("--max-wait", min=0, help="Seconds to wait for another full check to finish.")
    ] = _DEFAULT_TURN_WAIT_SECONDS,
) -> None:
    """Run a full check while no other full check runs on this machine, and exit with its exit code.

    When another one is still running after --max-wait seconds, the command is not started and the exit code is 75.
    """
    raise typer.Exit(code=asyncio.run(_run_in_turn(command, max_wait)))


async def _run_in_turn(command: list[str], max_wait: int) -> int:
    from sova.utils.check_turn import (
        CHECK_WAIT_DIR_ENV_KEY,
        TurnOwner,
        TurnState,
        acquire_check_turn,
        announced_wait,
        release_check_turn,
    )
    from sova.utils.env import with_pytest_worker_cap

    def say(message: str) -> None:
        typer.echo(f"check-turn: {message}", err=True)

    with announced_wait():
        turn = await acquire_check_turn(
            TurnOwner.from_env(),
            max_wait=max_wait,
            on_wait=lambda holder, _waited: say(f"waiting up to {max_wait}s for another full check: {holder}"),
        )
    try:
        if turn.state is TurnState.TIMED_OUT:
            say(f"NOT RUN: `{' '.join(command)}` was not started. This is not a test failure.")
            say(f"Another full check is still running on this machine: {turn.holder}.")
            say("Run only the tests for the files you changed, and leave the full suite to the SOVA pipeline, which")
            say("runs it when its turn comes. Do not report or record this check as passed or failed.")
            return TURN_BUSY_EXIT_CODE
        env = {key: value for key, value in os.environ.items() if key != CHECK_WAIT_DIR_ENV_KEY}
        if turn.state is TurnState.UNAVAILABLE:
            say(f"running without the machine-wide turn: {turn.reason}")
        else:
            env = turn.mark_env(with_pytest_worker_cap(env, project_dir=Path.cwd(), solo=True))
        return await _run_attached(command, env)
    finally:
        release_check_turn(turn)


async def _run_attached(command: list[str], env: dict[str, str]) -> int:
    """Run *command* on this terminal and return its exit code (128 plus the signal number when one killed it).

    In this process's own process group, unlike ``sova.utils.shell.run()``: whatever stops the agent's Bash call
    signals that group, and the check must not outlive the turn it runs in. A SIGTERM, Ctrl-C or a command killed by
    a signal ends everything the command started before this returns.
    """
    loop = asyncio.get_running_loop()
    stop_requested = asyncio.Event()
    # Before the spawn: a SIGTERM while the command starts must not end this process and leave the command running.
    with contextlib.suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, stop_requested.set)
    try:
        try:
            proc = await asyncio.create_subprocess_exec(*command, env=env)
        except OSError as exc:
            typer.echo(f"check-turn: {command[0]} cannot be started: {exc}", err=True)
            return 127
        return await _wait_or_stop(proc, stop_requested)
    finally:
        with contextlib.suppress(NotImplementedError):
            loop.remove_signal_handler(signal.SIGTERM)


async def _wait_or_stop(proc: asyncio.subprocess.Process, stop_requested: asyncio.Event) -> int:
    from sova.utils.process import ProcessTree

    tree = ProcessTree(proc.pid)

    async def watch_tree() -> None:
        while True:
            tree.refresh()
            await asyncio.sleep(_TREE_WATCH_SECONDS)

    watcher = asyncio.create_task(watch_tree())
    exited = asyncio.create_task(proc.wait())
    stopped = asyncio.create_task(stop_requested.wait())
    try:
        await asyncio.wait({exited, stopped}, return_when=asyncio.FIRST_COMPLETED)
        # A signal to the whole group can end the command before its workers, so its own exit is not enough here. After
        # a normal exit nothing is stopped: a background process the command left running on purpose stays.
        interrupted = stop_requested.is_set() or (exited.done() and exited.result() < 0)
        if interrupted and not await tree.stop(grace=_STOP_GRACE_SECONDS):
            return 128 + signal.SIGKILL  # stuck in the kernel: waiting for it could take forever
        code = await exited
    except asyncio.CancelledError:  # Ctrl-C
        await tree.stop(grace=_STOP_GRACE_SECONDS)
        raise
    finally:
        for task in (watcher, exited, stopped):
            task.cancel()
    return code if code >= 0 else 128 - code
