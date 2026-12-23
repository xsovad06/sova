"""Step 3b: Capture test baseline snapshot before development begins.

Runs the project's test suite in the fresh worktree and stores per-test
results as a JSON artifact. Downstream steps (ValidateStep, MonitorCIStep)
diff current results against this baseline to distinguish true regressions
from pre-existing failures. It first links the project's ``.venv`` and
``worktree.copy_files`` into the worktree, so the suite runs with the project's
dependencies and records per-test results rather than an exit code.

Non-fatal: a failed capture does not block the pipeline.
"""

from __future__ import annotations

from pathlib import Path

from sova.core.check_cache import clear_marker, seed_outputs, snapshot_untracked
from sova.core.context import ExecutionContext
from sova.core.full_check import CheckQueueTimeoutError, full_check_env, full_check_turn
from sova.core.steps.base import BaseStep, StepResult
from sova.core.test_baseline import baseline_path, run_test_suite, save_baseline
from sova.git.worktree import link_worktree_env
from sova.utils.logging import get_logger

log = get_logger(component="step.capture_baseline")


async def _snapshot_untracked(worktree: Path) -> set[str] | None:
    """The untracked paths before the baseline run, or None when they cannot be read (advisory)."""
    try:
        return await snapshot_untracked(worktree)
    except Exception:  # noqa: BLE001 (the snapshot is advisory; without it nothing is seeded)
        log.warning("step.capture_baseline.snapshot_failed", exc_info=True)
        return None


async def _seed_outputs(worktree: Path, pre_untracked: set[str] | None) -> None:
    """Note the baseline run's untracked outputs for the check cache (advisory)."""
    try:
        await seed_outputs(worktree, pre_untracked)
    except Exception:  # noqa: BLE001 (seeding is advisory; a baseline run's outputs only cost a later reuse)
        log.warning("step.capture_baseline.seed_failed", exc_info=True)


async def _link_env(ctx: ExecutionContext, worktree: Path) -> None:
    """Link the worktree's environment before the baseline run (advisory: the run proceeds without it)."""
    try:
        await link_worktree_env(ctx.project_dir, worktree, ctx.config.worktree.copy_files)
    except Exception:  # noqa: BLE001 (a missing link only degrades the baseline as it did before this step linked)
        log.warning("step.capture_baseline.link_env_failed", exc_info=True)


class CaptureBaselineStep(BaseStep):
    name = "capture_baseline"
    no_artifact = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if not ctx.config.testing.baseline_enabled:
            log.info("step.capture_baseline.disabled")
            return StepResult(success=True, summary="Test baseline capture disabled via config")

        if ctx.worktree_dir is None:
            log.warning("step.capture_baseline.no_worktree")
            return StepResult(success=True, summary="No worktree, skipping baseline capture")

        # Belt-and-suspenders alongside WorktreeStep's own clear: a reused
        # worktree must not carry a stale check-cache marker into this cycle.
        clear_marker(ctx.worktree_dir)

        test_cmd = ctx.config.test_cmd
        if not test_cmd or not test_cmd.strip():
            log.info("step.capture_baseline.no_test_cmd")
            return StepResult(success=True, summary="No test command configured, skipping baseline")

        await _link_env(ctx, ctx.worktree_dir)

        try:
            pre_untracked = await _snapshot_untracked(ctx.worktree_dir)
            async with full_check_turn(ctx, check="baseline") as turn:
                snapshot = await run_test_suite(
                    test_cmd=test_cmd,
                    cwd=ctx.worktree_dir,
                    cmd_timeout=ctx.config.testing.baseline_timeout,
                    env=full_check_env(ctx.config, turn),
                )
            await _seed_outputs(ctx.worktree_dir, pre_untracked)
            path = save_baseline(snapshot, ctx.worktree_dir)
            ctx.test_baseline_path = path

            test_count = len(snapshot.tests)
            mode_label = "per-test" if snapshot.is_per_test else "exit-code only"
            summary = f"Baseline captured ({mode_label}, {test_count} tests, exit code {snapshot.exit_code})"
            log.info("step.capture_baseline.done", mode=snapshot.mode, tests=test_count)
            return StepResult(success=True, summary=summary)

        except CheckQueueTimeoutError as exc:
            return StepResult(success=True, summary=f"Test baseline not measured (non-fatal): {exc}")
        except Exception as exc:  # noqa: BLE001 (baseline capture is non-fatal; the pipeline continues without it)
            log.warning("step.capture_baseline.failed", error=str(exc), exc_info=True)
            return StepResult(
                success=True,
                summary=f"Baseline capture failed (non-fatal): {exc}",
            )

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        # Skip if baseline already exists (resume after crash)
        if ctx.worktree_dir and baseline_path(ctx.worktree_dir).exists():
            ctx.test_baseline_path = baseline_path(ctx.worktree_dir)
            log.info("step.capture_baseline.already_exists", path=str(ctx.test_baseline_path))
            return True
        return False
