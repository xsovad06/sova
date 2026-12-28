"""The paths SOVA rendered survive a resume, so a new rendered file still reaches the commit (issue #1800)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.cli.commands.run import _run_workflow
from sova.config.models import ProjectConfig
from sova.core.check_cache import worktree_path_states
from sova.core.context import RENDERED_PATHS_KEY, ExecutionContext
from sova.core.render import render_generated_files
from sova.core.steps.commit import CommitStep
from sova.core.workflow import WorkflowEngine
from sova.db.models import TaskRun
from sova.db.session import close_db, get_session
from sova.roles.base import RoleResult
from tests.process_fakes import git, init_git_project

pytestmark = pytest.mark.usefixtures("_dispose_project_engines")

_RENDERED = ".claude/commands/new.md"
_RENDER = f"mkdir -p .claude/commands && cp source.md {_RENDERED}"


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    """A branch whose source is committed and not rendered yet. The project itself is ``tmp_path``."""
    root = init_git_project(tmp_path / "worktree")
    git(root, "checkout", "-q", "-b", "feat/issue-42")
    (root / "source.md").write_text("new\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "docs(core): source")
    return root


async def _new_run(project: Path, worktree: Path) -> int:
    async with await get_session(project) as session, session.begin():
        run = TaskRun(
            issue_number="42",
            role="developer",
            status="interrupted",
            branch_name="feat/issue-42",
            worktree_path=str(worktree),
            assessment_json={"kept": 1},
        )
        session.add(run)
        await session.flush()
        return run.id


async def _resume(project: Path, run_id: int) -> ExecutionContext:
    """The context ``sova run --resume`` hands to the role."""
    role = MagicMock()
    role.name = "developer"
    dispatch = AsyncMock(return_value=(role, RoleResult(success=True, summary="done")))
    with (
        patch("sova.cli.commands.run.load_config", return_value=ProjectConfig(github_repo="o/r")),
        patch("sova.adapters.create_adapter", return_value=MagicMock()),
        patch("sova.utils.logging.setup_logging"),
        patch("sova.roles.dispatcher.dispatch", new=dispatch),
        patch("sova.cli.commands.run._install_sigterm_handler"),
    ):
        await close_db()  # a resume is a new process; init_db() would orphan the engine this one already opened
        await _run_workflow("42", project_dir=project, role_name=None, force=False, resume_run_id=run_id)
    return dispatch.await_args.args[0]


def _ctx(project: Path, worktree: Path, run_id: int | None) -> ExecutionContext:
    return ExecutionContext(
        project_dir=project,
        config=ProjectConfig(),
        adapter=AsyncMock(),
        issue_number="42",
        worktree_dir=worktree,
        task_run_id=run_id,
    )


async def _commit(ctx: ExecutionContext, worktree: Path) -> list[str]:
    with patch.object(CommitStep, "_propose_commit_subject", AsyncMock(return_value="docs(core): render")):
        result = await CommitStep().execute(ctx)
    assert result.success, result.error
    return git(worktree, "show", "--name-only", "--format=", "HEAD").split()


@pytest.mark.parametrize("rerenders", [True, False], ids=["the-step-reruns", "the-step-had-completed"])
async def test_a_file_rendered_before_the_stop_is_committed_after_it(
    tmp_path: Path, worktree: Path, rerenders: bool
) -> None:
    run_id = await _new_run(tmp_path, worktree)
    await render_generated_files(_ctx(tmp_path, worktree, run_id), _RENDER)

    resumed = await _resume(tmp_path, run_id)
    if rerenders:
        await render_generated_files(resumed, _RENDER)
        assert resumed.render_changed_tree is False

    assert await _commit(resumed, worktree) == [_RENDERED]


async def test_a_second_resume_still_knows_the_file(tmp_path: Path, worktree: Path) -> None:
    """Each resume has a run record of its own, which the engine fills at the step boundaries."""
    first = await _new_run(tmp_path, worktree)
    await render_generated_files(_ctx(tmp_path, worktree, first), _RENDER)
    resumed = await _resume(tmp_path, first)
    second = await _new_run(tmp_path, worktree)
    engine = WorkflowEngine(steps=[], ctx=resumed)
    engine._task_run_id = second
    await engine._sync_task_run_context()

    async with await get_session(tmp_path) as session:
        assert (await session.get(TaskRun, second)).assessment_json == {"kept": 1, RENDERED_PATHS_KEY: [_RENDERED]}
    assert await _commit(await _resume(tmp_path, second), worktree) == [_RENDERED]


async def test_an_unwritable_record_does_not_fail_the_render(tmp_path: Path, worktree: Path) -> None:
    ctx = _ctx(tmp_path, worktree, await _new_run(tmp_path, worktree))
    failing = AsyncMock(side_effect=OSError("disk full"))
    with patch("sova.core.render.get_session", failing) as opened, capture_logs() as logs:
        await render_generated_files(ctx, _RENDER)

    opened.assert_awaited()
    assert "render.paths_not_stored" in [entry["event"] for entry in logs]
    assert ctx.rendered_paths == {_RENDERED}


@pytest.mark.parametrize("cancels", [1, 2], ids=["once", "again-while-recording"])
async def test_a_file_a_cancelled_render_wrote_is_committed(tmp_path: Path, worktree: Path, cancels: int) -> None:
    run_id = await _new_run(tmp_path, worktree)
    ctx = _ctx(tmp_path, worktree, run_id)
    started = tmp_path / "started"
    task = asyncio.create_task(render_generated_files(ctx, f"{_RENDER} && touch '{started}' && sleep 60"))
    async with asyncio.timeout(20):
        while not started.exists():
            await asyncio.sleep(0.01)
    reading = asyncio.Event()

    async def slow_read(cwd: Path) -> dict[str, str] | None:
        reading.set()
        await asyncio.sleep(0.2)
        return await worktree_path_states(cwd)

    with patch("sova.core.render.worktree_path_states", slow_read):
        task.cancel()
        if cancels > 1:
            async with asyncio.timeout(20):
                await reading.wait()
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    resumed = await _resume(tmp_path, run_id)
    await render_generated_files(resumed, _RENDER)

    assert resumed.rendered_paths == {_RENDERED}
    assert await _commit(resumed, worktree) == [_RENDERED]
