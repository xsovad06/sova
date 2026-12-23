"""CLI commands: sova checks should-skip, record, prose.

``should-skip`` and ``record`` let a command's full-check instruction (develop.md,
simplify.md, review.md, pr.md) avoid re-running an identical check the autonomous
pipeline already ran earlier in the same cycle (see sova.core.check_cache).
``prose`` runs the comment and docstring length check (sova.core.local_prose_rules).
"""

from __future__ import annotations

import asyncio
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
