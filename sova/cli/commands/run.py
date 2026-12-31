"""CLI commands: sova run, sova watch, sova parallel."""

from __future__ import annotations

import asyncio
import signal
import time
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich.console import Console
from sqlalchemy.exc import SQLAlchemyError

from sova.cli._project import init_project_db, resolve_cli_project
from sova.config.loader import load_config
from sova.core.planning import normalize_goal
from sova.db.session import get_session
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from sova.config.models import RolesConfig
    from sova.core.context import ExecutionContext
    from sova.db.models import TaskRun

console = Console(stderr=True)
log = get_logger(component="cli.run")


def run_issue(
    issue: Annotated[Optional[str], typer.Argument(help="Issue number (optional for project-scope roles).")] = None,
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    role: Annotated[Optional[str], typer.Option("--role", "-r", help="Force a specific role.")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Skip pipeline gate checks.")] = False,
    budget_override: Annotated[
        bool, typer.Option("--budget-override", help="Explicitly confirm bypassing the per-issue budget check.")
    ] = False,
    override_suitability: Annotated[
        bool,
        typer.Option("--override-suitability", help="Run on an epic or human-only issue instead of refusing it."),
    ] = False,
    resume: Annotated[Optional[int], typer.Option("--resume", help="Resume from a previous run ID.")] = None,
    pr: Annotated[Optional[int], typer.Option("--pr", help="PR number (skips PR discovery).")] = None,
    run_id: Annotated[Optional[int], typer.Option("--run-id", help="Reuse an existing TaskRun.")] = None,
    goal: Annotated[
        Optional[str], typer.Option("--goal", help="What the planner should favor; it also proposes issues for it.")
    ] = None,
    canonical_role: Annotated[bool, typer.Option("--canonical-role", hidden=True)] = False,
) -> None:
    """Run the agent workflow for a single issue or a project-scope role."""
    if not issue and not role:
        console.print("[red]Either an issue number or --role is required.[/red]")
        raise typer.Exit(code=2)
    if run_id is not None and run_id == resume:
        # A resume writes the new run's own spend to --run-id and seeds the runaway guard with the resumed chain
        # (issue #1373). The same row for both would overwrite that row's earlier spend.
        console.print("[red]--run-id must name a new run, not the run passed to --resume.[/red]")
        raise typer.Exit(code=2)
    try:
        planner_goal = normalize_goal(goal)
    except ValueError as exc:
        console.print(f"[red]{exc}.[/red]")
        raise typer.Exit(code=2) from exc
    try:
        asyncio.run(
            _run_workflow(
                issue or "",
                project_dir=project,
                role_name=role,
                force=force,
                budget_override=budget_override,
                override_suitability=override_suitability,
                resume_run_id=resume,
                pr_number=pr,
                task_run_id=run_id,
                role_is_canonical=canonical_role,
                planner_goal=planner_goal,
            )
        )
    except asyncio.CancelledError:
        # Terminated by SIGTERM (see _install_sigterm_handler). Exit with the
        # conventional 128+signal code so a parent process observes a
        # signal-shaped exit even though the handler intercepted the signal
        # itself (see normalize_signal_exit() in sova.ipc.control).
        console.print("[yellow]Workflow terminated (SIGTERM)[/yellow]")
        raise typer.Exit(code=128 + signal.SIGTERM) from None


async def _run_workflow(
    issue: str,
    *,
    project_dir: Path | None,
    role_name: str | None,
    force: bool,
    budget_override: bool = False,
    override_suitability: bool = False,
    resume_run_id: int | None = None,
    pr_number: int | None = None,
    task_run_id: int | None = None,
    role_is_canonical: bool = False,
    planner_goal: str = "",
) -> None:
    from sova.adapters import create_adapter
    from sova.core.context import (
        ADDRESS_CYCLE_KEY,
        RENDERED_PATHS_KEY,
        TEST_FAILURE_EVIDENCE_KEY,
        ExecutionContext,
    )
    from sova.core.pre_push_review import PRE_PUSH_REVIEW_KEY
    from sova.git.worktree import get_primary_worktree_root
    from sova.roles.dispatcher import dispatch
    from sova.utils.agent_leases import acquire_lease, release_lease
    from sova.utils.logging import bind_log_scope, project_scope, rotation_kwargs, setup_logging

    # When called from inside a linked git worktree (e.g. a dashboard-spawned
    # agent running in .claude/worktrees/<id>), Path.cwd() is the worktree
    # directory, not the project root.  Resolve to the primary worktree root so
    # that config, DB, and pipeline operations all use the correct base path.
    resolved_dir = project_dir or await get_primary_worktree_root()
    config = load_config(resolved_dir)

    # Appends without rotating: the server owns this shared file's rotation, so concurrent runs never rename it
    # under one another (issue #1675). With no server for the project, the run rolls an oversized file over once
    # at its start, under the rotation lock, so the configured limits still bound it.
    setup_logging(
        log_file=resolved_dir / ".claude" / "sova.log",
        rotate=False,
        **rotation_kwargs(config.server.log_max_bytes, config.server.log_backup_count),
    )
    bind_log_scope(**project_scope(resolved_dir), **({} if task_run_id is None else {"run_id": task_run_id}))
    await init_project_db(resolved_dir)

    adapter = create_adapter(config)

    if resume_run_id is not None:
        # The resumed run may have been killed mid-spawn with no recovery sweep since (issue #1395). Before the
        # checkpoint is read, so the cost the resume starts from includes what this recovers.
        from sova.ipc.codex_recovery import reconcile_codex_spawns_safely

        await reconcile_codex_spawns_safely(resolved_dir, resume_run_id)
    checkpoint = await _resume_checkpoint(resume_run_id, issue)

    if override_suitability and resume_run_id is None and task_run_id is None:
        # dispatch() has no role for a human-only issue, so an override without --role would fail after this point.
        # A dashboard-spawned run (--run-id) was already pinned by start_agent(), so it skips the second tracker read.
        from sova.runs.validation import RolePinUnavailable, pin_override_role

        try:
            role_name = await pin_override_role(issue.lstrip("#").strip(), role_name, resolved_dir)
        except RolePinUnavailable as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc

    # A resume continues the resumed run's role. Without it dispatch() picks a role from the tracker state, which
    # for a developer address-review run whose PR is in review is the reviewer: it reviews the pushed code again
    # instead of finishing the unpushed fixes.
    dispatch_role = role_name or await _known_checkpoint_role(checkpoint.get("role"), config.roles)
    actual_role = dispatch_role or config.roles.default

    # A tracker-selected dashboard role is already canonical. Applying nicknames here
    # could run a different role from the one the dashboard checked and recorded.
    roles = config.roles.model_copy(update={"nicknames": {}}) if role_is_canonical else config.roles
    is_planner = _is_planner(dispatch_role, roles)
    if planner_goal and not is_planner:
        console.print("[red]--goal is only for the planner role (--role planner).[/red]")
        raise typer.Exit(code=2)

    # A dashboard-spawned run (--run-id) was already checked, or deliberately not, by start_agent(), and a
    # resume continues a run that started. Only an issue the user typed on the command line is checked here.
    if task_run_id is None and resume_run_id is None and not override_suitability:
        await _refuse_unsuitable_issue(issue, role_name, resolved_dir)

    # Generate a run_label for issue-less runs
    run_label = ""
    if not issue:
        run_label = f"{actual_role}-{int(time.time())}"

    seed_cost = checkpoint.get("cost_usd", Decimal("0"))
    ctx = ExecutionContext(
        project_dir=resolved_dir,
        config=config,
        adapter=adapter,
        issue_number=issue,
        role=actual_role,
        run_label=run_label,
        force=force or bool(resume_run_id),
        override_suitability=override_suitability,
        budget_override=budget_override,
        resume_run_id=resume_run_id,
        completed_steps=frozenset(checkpoint.get("completed_steps", set())),
        resume_step=checkpoint.get("current_step", ""),
        branch_name=checkpoint.get("branch_name", ""),
        worktree_dir=checkpoint.get("worktree_dir"),
        pr_number=pr_number or checkpoint.get("pr_number"),
        cost_usd=seed_cost,
        prior_cost_usd=seed_cost,
        task_run_id=task_run_id,
        confidence_score=checkpoint.get("confidence_score"),
        confidence_details=checkpoint.get("confidence_details"),
        test_failure_evidence=checkpoint.get(TEST_FAILURE_EVIDENCE_KEY) or "",
        rendered_paths=set(checkpoint.get(RENDERED_PATHS_KEY) or ()),
        planner_goal=planner_goal,
    )

    ctx.restore_address_cycle(checkpoint.get(ADDRESS_CYCLE_KEY))
    ctx.restore_pre_push(checkpoint.get(PRE_PUSH_REVIEW_KEY))

    if resume_run_id:
        console.print(f"[bold]Resuming workflow for {ctx.display_label} from run #{resume_run_id}[/bold]")
    else:
        console.print(f"[bold]Starting workflow for {ctx.display_label}[/bold]")

    _install_sigterm_handler(task_run_id)

    # One lease per run, held until it ends, so every check and agent started elsewhere on the machine
    # counts this run when it splits the cores (sova.utils.agent_leases).
    lease = acquire_lease()
    try:
        if is_planner:
            await _gather_planner_facts(ctx)
        role, result = await dispatch(ctx, role_name=dispatch_role, config=roles)
        # Inside the try: a SIGTERM landing during this write takes the shielded shutdown path below,
        # which records the cost itself, instead of cancelling the write with nothing to replace it.
        # ctx.task_run_id, not task_run_id: dispatch() opens a TaskRun for a role outside WorkflowEngine
        # when none was passed (issue #1403), and its cost belongs there too.
        await _persist_run_cost(ctx, ctx.task_run_id)
    except asyncio.CancelledError:
        await asyncio.shield(_handle_sigterm_shutdown(ctx, ctx.task_run_id))
        raise
    except Exception:
        # A role that raised after spending still owes its cost to the TaskRun.
        await _persist_run_cost(ctx, ctx.task_run_id)
        raise
    finally:
        release_lease(lease)
        await _drain_feed()

    if result.success:
        console.print(f"[green]Workflow completed ({role.name}): {result.summary}[/green]")
        for correction in result.findings if is_planner else ():
            console.print(f"  corrected {correction}", markup=False)
    elif result.awaiting_approval:
        console.print(f"[yellow]Workflow paused ({role.name}): {result.summary}[/yellow]")
    else:
        console.print(f"[red]Workflow failed ({role.name}): {result.error}[/red]")
        raise typer.Exit(code=1)


def _is_planner(role: str | None, roles_config: RolesConfig) -> bool:
    """Whether *role*, a nickname included, is the planner; an unknown role is dispatch()'s to refuse."""
    from sova.roles.dispatcher import UnknownRoleError, get_role

    try:
        return role is not None and get_role(role, config=roles_config).name == "planner"
    except UnknownRoleError:
        return False


async def _gather_planner_facts(ctx: ExecutionContext) -> None:
    """Give the planner what it plans from; exits 1 when a part of it could not be read."""
    from sova.cli.commands.planner_facts import PlannerFactsError, gather_planner_facts

    try:
        ctx.planner_facts = await gather_planner_facts(
            ctx.adapter,
            ctx.config,
            project_dir=ctx.project_dir,
            github_user=ctx.config.github_user,
            run_id=ctx.task_run_id,
        )
    except PlannerFactsError as exc:
        console.print(f"Workflow failed (planner): {exc}", style="red", markup=False)
        raise typer.Exit(code=1) from exc


# How long an ending run waits for its last feed events before it reports its result, well inside the 10 s a stop
# gives before SIGKILL.
_FEED_DRAIN_TIMEOUT_S = 3.0


async def _drain_feed() -> None:
    """Wait, bounded, for feed events still being stored: the loop cancels them when the process exits.

    At the deadline this returns without cancelling the drain: a write blocked on a locked database ends only at
    SQLite's own busy timeout, and a cancel would wait for that here. Closing the loop still does, after the run
    has reported its result.
    """
    from sova.work.feed import get_feed_service

    drain = asyncio.ensure_future(get_feed_service().drain_persist())
    _, pending = await asyncio.wait({drain}, timeout=_FEED_DRAIN_TIMEOUT_S)
    if pending:
        log.warning("run.feed_drain_timeout")


async def _resume_checkpoint(resume_run_id: int | None, issue: str) -> dict:
    """The checkpoint of the run being resumed, or an empty one; exits 1 when it cannot be loaded."""
    if resume_run_id is None:
        return {}
    checkpoint = await _load_checkpoint(resume_run_id, issue)
    if checkpoint.get("error"):
        console.print(f"[red]Cannot resume: {checkpoint['error']}[/red]")
        raise typer.Exit(code=1)
    console.print(
        f"[bold]Resuming from run #{resume_run_id} "
        f"(skipping {len(checkpoint.get('completed_steps', set()))} completed steps)[/bold]"
    )
    return checkpoint


async def _known_checkpoint_role(role: str | None, roles_config: RolesConfig) -> str | None:
    """The checkpoint's role, or None when it records none; exits 1 when SOVA no longer has that role.

    Falling back to state-based dispatch would resume the run as a different role, with ``force=True``.
    """
    if not role:
        return None
    from sova.roles.dispatcher import UnknownRoleError, get_role_async

    try:
        await get_role_async(role, config=roles_config)
    except UnknownRoleError as exc:
        console.print(f"[red]Cannot resume: role {role!r} of the resumed run no longer exists[/red]")
        console.print("[red]Pass --role to choose one.[/red]")
        raise typer.Exit(code=1) from exc
    return role


async def _refuse_unsuitable_issue(issue: str, role: str | None, project_dir: Path) -> None:
    """Exit 1 when the typed *issue* is an epic or human-only issue for *role*; no issue is never refused.

    *role* is the ``--role`` as typed, None when the run's role is chosen from the tracker state.
    """
    if not issue:
        return
    from sova.runs.validation import check_issue_suitability

    blocked = await check_issue_suitability(issue.lstrip("#").strip(), role, project_dir)
    if blocked:
        console.print(f"[red]{blocked['error']}[/red]")
        console.print("[red]Pass --override-suitability to run it anyway.[/red]")
        raise typer.Exit(code=1)


async def _persist_run_cost(ctx: ExecutionContext, task_run_id: int | None) -> None:
    """Record this run's own spend on the TaskRun after ``dispatch()`` returns or raises.

    WorkflowEngine writes ``total_cost_usd`` itself, but only for the roles it runs (developer,
    researcher). Reviewer, triage and planner add to ``ctx.cost_usd`` and bypass the engine, so
    nothing else persists their spend (issue #1368). The write is an assignment guarded by "only
    raise the recorded value": a role the engine already finalized holds the same figure and is left
    untouched (no double count), and a context with no spend never zeroes a cost the dashboard
    finalizer stored from the runtime stream.

    The recorded figure is ``ctx.own_cost_usd``: on ``--resume`` the context starts from the
    resumed chain's spend, which those runs' own rows already hold, so storing the cumulative total
    here would count it twice in the per-issue budget sum.

    A failed write is logged, not raised: it must not replace the role's own outcome.
    """
    run_cost = ctx.own_cost_usd
    if task_run_id is None or run_cost <= 0:
        return

    try:
        from sova.db.models import TaskRun
        from sova.ipc.codex_recovery import flag_counted, lock_run_cost

        async with await get_session(ctx.project_dir) as session, session.begin():
            # Under the reconcile's lock, so a Codex recovery still landing cannot fall between the read and the
            # write; the context is read under it too, after any such recovery added its dollars.
            await lock_run_cost(session, task_run_id)
            task_run = await session.get(TaskRun, task_run_id)
            if task_run is None:
                return
            run_cost = ctx.own_cost_usd
            recorded = task_run.total_cost_usd if task_run.total_cost_usd is not None else Decimal("0")
            if run_cost > recorded:
                task_run.total_cost_usd = run_cost
                # The total now holds the counted sessions' stream dollars: flag them, so a reconcile in another
                # process (a dead-run sweep, a resume) records them without adding the dollars a second time.
                await flag_counted(session, task_run_id, ctx.codex_sessions_counted)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("run.cost_persist_failed", run_id=task_run_id, cost_usd=str(run_cost), exc_info=True)


async def _handle_sigterm_shutdown(ctx: ExecutionContext, task_run_id: int | None) -> None:
    """Best-effort cleanup during the SIGTERM->SIGKILL grace period.

    Commits any partial work (tracked and new files) so a terminated process
    does not lose in-progress edits, and (when this run is DB-tracked via
    --run-id) records elapsed cost so a delayed or absent external finalizer
    still sees accurate numbers. Only this run's own spend is stored
    (``ctx.own_cost_usd``): a resume starts from the resumed chain's
    spend, which those runs' rows already hold. Status is deliberately left untouched here:
    whichever process classifies the final exit (the dashboard's
    _finalize_task_run, or the liveness sweep for a standalone run with no
    dashboard) decides "stopped" vs "interrupted" vs "failed" from the exit
    code and any TerminationRecord, not this handler.

    Only stages when ctx.worktree_dir is already set. Before create_worktree
    runs (e.g. during sync/assess, or for roles that never create a
    worktree), ctx.working_dir falls back to project_dir, the primary
    checkout; staging there could capture the operator's own uncommitted
    edits on whatever branch they have checked out.
    """
    from sova.core.steps.commit_convention import resolve_default_scope, resolve_default_type
    from sova.git.worktree import preserve_partial_work

    if ctx.partial_work_blocked:
        # A step that could not put its branch back (an interrupted /rearrange-commits) set this: a commit now
        # would record the PR on top of that broken base, exactly what the engine's timeout path refuses too.
        log.error("run.sigterm_partial_work_blocked", reason=ctx.partial_work_blocked)
    elif ctx.worktree_dir is not None:
        commit = ctx.config.commit
        await preserve_partial_work(
            ctx.worktree_dir,
            "sigterm",
            run_id=ctx.task_run_id,
            step_name=ctx.current_step,
            commit_type=resolve_default_type(commit.types, preferred="chore"),
            scope=resolve_default_scope(commit.scopes),
            config=ctx.config,
        )

    if task_run_id is None:
        return

    from sova.ipc.codex_recovery import reconcile_codex_spawns_safely, settle_session_writes, write_run_cost

    try:
        async with await get_session(ctx.project_dir) as session, session.begin():
            await write_run_cost(session, task_run_id, lambda: ctx.own_cost_usd, ctx.codex_sessions_counted)
    except Exception:  # noqa: BLE001 (best-effort cleanup during shutdown must not raise)
        log.warning("run.sigterm_db_update_failed", run_id=task_run_id, exc_info=True)

    # The Codex spawn the cancellation just stopped never reported its usage; its rollout file did (issue #1395).
    # Its session write may still be in flight, so it is waited for first. The cancelled step never wrote its own
    # CostRecords, so a spawn billed in ctx.runtime_usage is still unrecorded on the step and is recovered from its
    # rollout too, once; its dollars are already in ctx (and in the total written above, which flagged it
    # counted), so only its record is written. The recovered dollars of the rest join ctx before the reconcile
    # commits. Both waits are bounded and logged, so neither can hold up the exit.
    await settle_session_writes(ctx.codex_session_writes)
    await reconcile_codex_spawns_safely(
        ctx.project_dir,
        task_run_id,
        counted=frozenset(ctx.codex_sessions_counted),
        on_recovered=ctx.add_recovered_cost,
    )


def _install_sigterm_handler(task_run_id: int | None) -> None:
    """Cancel the running workflow task when SIGTERM arrives.

    Lets the caller catch asyncio.CancelledError around dispatch() and run
    _handle_sigterm_shutdown() within the grace period before the parent
    (or OS) escalates to SIGKILL. add_signal_handler is POSIX-only; on a
    platform where it is unavailable, the signal falls back to the default
    disposition (immediate termination), same as before this feature existed.
    """
    try:
        loop = asyncio.get_running_loop()
        main_task = asyncio.current_task()
    except RuntimeError:
        return

    def _on_sigterm() -> None:
        log.warning("run.sigterm_received", run_id=task_run_id)
        if main_task is not None:
            main_task.cancel()

    try:
        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
    except (NotImplementedError, RuntimeError):
        log.debug("run.sigterm_handler_unavailable")


async def _load_checkpoint(run_id: int, issue: str) -> dict:
    """Load checkpoint data from a previous TaskRun for resume."""
    from sqlalchemy import select

    from sova.core.context import ADDRESS_CYCLE_KEY, RENDERED_PATHS_KEY, TEST_FAILURE_EVIDENCE_KEY
    from sova.core.output import COMPLETED_STEP_STATUSES, PRUNED_COMPLETED_STEPS_KEY
    from sova.core.pre_push_review import PRE_PUSH_REVIEW_KEY
    from sova.db.models import StepExecution, TaskRun

    async with await get_session() as session:
        async with session.begin():
            task_run = await session.get(TaskRun, run_id)
            if task_run is None:
                return {"error": f"Run #{run_id} not found"}

            if issue and not task_run.issue_number:
                return {"error": f"Run #{run_id} is an issue-less run, cannot resume with issue #{issue}"}
            if not issue and task_run.issue_number:
                return {"error": f"Run #{run_id} is for issue #{task_run.issue_number}, cannot resume without an issue"}
            if issue and task_run.issue_number and task_run.issue_number != issue.lstrip("#").strip():
                return {"error": f"Run #{run_id} is for issue #{task_run.issue_number}, not #{issue}"}

            resumable = {"paused", "failed", "interrupted", "done", "awaiting_approval", "stopped"}
            if task_run.status not in resumable:
                return {"error": f"Run #{run_id} has status '{task_run.status}' (must be {', '.join(resumable)})"}

            stmt = select(StepExecution).where(StepExecution.task_run_id == run_id)
            result = await session.execute(stmt)
            steps = result.scalars().all()

            # A run past output.step_retention_days lost its step rows; the pruning recorded the completed ones.
            assessment = task_run.assessment_json or {}
            completed_steps = {s.step_name for s in steps if s.status in COMPLETED_STEP_STATUSES}
            completed_steps |= set(assessment.get(PRUNED_COMPLETED_STEPS_KEY) or ())

            worktree_dir = None
            if task_run.worktree_path:
                wt = Path(task_run.worktree_path)
                if wt.exists():
                    worktree_dir = wt

            chain_cost = await _resume_chain_cost(session, task_run)

            return {
                "completed_steps": completed_steps,
                "current_step": task_run.current_step or "",
                "branch_name": task_run.branch_name or "",
                "worktree_dir": worktree_dir,
                "pr_number": task_run.pr_number,
                "cost_usd": chain_cost,
                "role": task_run.role,
                "confidence_score": assessment.get("confidence_score"),
                "confidence_details": assessment.get("confidence_details"),
                ADDRESS_CYCLE_KEY: assessment.get(ADDRESS_CYCLE_KEY),
                PRE_PUSH_REVIEW_KEY: assessment.get(PRE_PUSH_REVIEW_KEY),
                TEST_FAILURE_EVIDENCE_KEY: assessment.get(TEST_FAILURE_EVIDENCE_KEY),
                RENDERED_PATHS_KEY: assessment.get(RENDERED_PATHS_KEY),
            }


async def _resume_chain_cost(session: AsyncSession, task_run: TaskRun) -> Decimal:
    """The spend of *task_run* and every run it resumed, following ``resumed_from_id`` (issue #1373).

    Each run stores only its own spend, so the resumed run's row alone would hide what the runs before it spent
    from the per-run runaway guard the sum seeds. A missing ancestor, or one recorded for another issue, ends the
    walk with a warning (the seed then undercounts rather than failing the resume or charging another issue's
    spend), and a cycle ends it at the first repeated run.
    """
    from sova.db.models import TaskRun

    resumed_run_id = task_run.id
    total = Decimal("0")
    visited: set[int] = set()
    run: TaskRun | None = task_run
    while run is not None and run.id not in visited:
        visited.add(run.id)
        if run.total_cost_usd is not None:
            total += run.total_cost_usd
        parent_id = run.resumed_from_id
        if parent_id is None:
            break
        run = await session.get(TaskRun, parent_id)
        if run is None:
            log.warning("run.resume_chain_parent_missing", run_id=resumed_run_id, missing_run_id=parent_id)
        elif run.issue_number != task_run.issue_number:
            log.warning(
                "run.resume_chain_parent_other_issue",
                run_id=resumed_run_id,
                parent_run_id=parent_id,
                parent_issue=run.issue_number,
            )
            break
    log.info("run.resume_cost_seed", run_id=resumed_run_id, cost_usd=str(total), chain_length=len(visited))
    return total


def watch(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Continuous autonomous mode: poll for issues and start each through the same checks as a dashboard start.

    Picks up only issues from a trusted origin (see ``watch.accept_label``), within ``task_source.milestone`` and
    ``task_source.labels``, and starts each as automatic work: a refused start is skipped, never forced.
    """
    asyncio.run(_watch(project_dir=project))


async def _watch(*, project_dir: Path | None) -> None:
    from sova.adapters import create_adapter
    from sova.runs.pool import set_project_dir
    from sova.scheduler.watch import WatchLoop

    resolved_dir = resolve_cli_project(project_dir)
    config = load_config(resolved_dir)

    await init_project_db(resolved_dir)
    # start_agent() runs each issue in the default agent pool, so point that pool at this project.
    set_project_dir(resolved_dir)

    loop = WatchLoop(config=config, adapter=create_adapter(config), project_dir=resolved_dir)
    console.print(f"[bold]Watch mode started (polling every {config.watch.interval_active}s)[/bold]")
    try:
        await loop.run()
    finally:
        loop.stop()
        console.print("\n[bold]Watch mode stopped.[/bold]")


def parallel(
    issues: Annotated[list[str], typer.Argument(help="Issue numbers to process concurrently.")],
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Skip pipeline gate checks.")] = False,
) -> None:
    """Run multiple issues concurrently."""
    asyncio.run(_parallel(issues=issues, project_dir=project, force=force))


async def _parallel(*, issues: list[str], project_dir: Path | None, force: bool) -> None:
    from sova.adapters import create_adapter
    from sova.core.context import ExecutionContext
    from sova.roles.dispatcher import dispatch
    from sova.utils.agent_leases import pipeline_lease

    resolved_dir = resolve_cli_project(project_dir)
    config = load_config(resolved_dir)

    await init_project_db(resolved_dir)

    adapter = create_adapter(config)
    max_concurrent = config.max_parallel_agents

    console.print(f"[bold]Processing {len(issues)} issues (max {max_concurrent} concurrent)[/bold]")

    semaphore = asyncio.Semaphore(max_concurrent)

    async def process_issue(issue: str) -> tuple[str, str, str]:
        async with semaphore:
            ctx = ExecutionContext(
                project_dir=resolved_dir,
                config=config,
                adapter=adapter,
                issue_number=issue,
                role=config.roles.default,
                force=force,
            )
            try:
                # One lease per pipeline, not per process: these run concurrently in this one, and a lease
                # that marked the environment would make the independent agents it spawns skip their own.
                with pipeline_lease(inherit=False):
                    _, result = await dispatch(ctx, config=config.roles)
                # A paused run (a step's handoff) is resumable work, not a failure: the row keeps them apart.
                outcome = "ok"
                if not result.success:
                    outcome = "paused" if result.awaiting_approval else "fail"
                return issue, outcome, result.summary
            except Exception as exc:  # noqa: BLE001 (one issue must not abort the batch; the error lands in the result row)
                return issue, "fail", str(exc)

    try:
        results = await asyncio.gather(*[process_issue(i) for i in issues])
    finally:
        await _drain_feed()

    console.print("\n[bold]Results:[/bold]")
    badges = {"ok": "[green]OK[/green]", "paused": "[yellow]PAUSED[/yellow]", "fail": "[red]FAIL[/red]"}
    for issue, outcome, summary in results:
        status = badges[outcome]
        console.print(f"  #{issue}: {status}: {summary}")
