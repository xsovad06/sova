"""Tests for pre-push hook stdin handling in the validate step.

Regression cover for the hang where ValidateStep ran a pre-push hook without
feeding it the ref lines git supplies on stdin. Hooks that loop over those
lines blocked on read until the step timeout killed them, producing no output
and an empty auto-fix prompt.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

from sova.core.steps.validate import ValidateStep, build_pre_push_stdin
from sova.utils.shell import ShellResult, run


async def _init_repo(path: Path) -> None:
    await run("git", "init", "-q", "-b", "main", cwd=path)
    await run("git", "config", "user.email", "test@example.com", cwd=path)
    await run("git", "config", "user.name", "Test User", cwd=path)
    await run("git", "commit", "-q", "--allow-empty", "-m", "init", cwd=path)
    # Mirror HEAD to refs/remotes/origin/main so the fold logic (which diffs
    # against origin/<base>) has a base to resolve, matching test_commit_fold.py.
    head = (await run("git", "rev-parse", "HEAD", cwd=path)).stdout.strip()
    await run("git", "update-ref", "refs/remotes/origin/main", head, cwd=path)


class TestBuildPrePushStdin:
    async def test_emits_a_well_formed_ref_line(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)

        payload = await build_pre_push_stdin(tmp_path, "feat/thing")
        local_ref, local_sha, remote_ref, remote_sha = payload.split()

        assert payload.endswith("\n")
        assert local_ref == remote_ref == "refs/heads/feat/thing"
        assert len(local_sha) == 40
        assert local_sha != "0" * 40
        assert remote_sha == "0" * 40  # no upstream yet

    async def test_falls_back_to_current_branch_when_unset(self, tmp_path: Path) -> None:
        await _init_repo(tmp_path)

        payload = await build_pre_push_stdin(tmp_path, "")

        assert payload.startswith("refs/heads/main ")


class TestValidateStepTimeout:
    async def test_hook_timeout_does_not_trigger_an_llm_fix(self, tmp_path: Path) -> None:
        """A killed hook has no diagnosable output, so do not spend an LLM call on it."""
        from tests.core_helpers import _make_ctx

        ctx = _make_ctx(tmp_path)
        timed_out = ShellResult(returncode=-1, stdout="", stderr="Command timed out after 120s", timed_out=True)

        with (
            patch("sova.core.steps.validate.find_pre_push_hook", AsyncMock(return_value=".githooks/pre-push")),
            patch("sova.core.steps.validate.build_pre_push_stdin", AsyncMock(return_value="ref sha ref sha\n")),
            patch("sova.core.steps.validate.run", AsyncMock(return_value=timed_out)),
            patch("sova.core.steps.validate.dispatch_prompt", AsyncMock()) as mock_invoke,
        ):
            result = await ValidateStep().execute(ctx)

        assert not result.success
        assert result.error == "hook_timeout"
        mock_invoke.assert_not_called()

    async def test_retry_timeout_stops_instead_of_spending_more_attempts(self, tmp_path: Path) -> None:
        from sova.llm.models import LLMResult
        from tests.core_helpers import _make_ctx

        ctx = _make_ctx(tmp_path)
        failed = ShellResult(returncode=1, stdout="FAIL: lint\n", stderr="")
        pre_dispatch_head = ShellResult(returncode=0, stdout="abc123\n", stderr="")
        timed_out = ShellResult(returncode=-1, stdout="", stderr="Command timed out after 120s", timed_out=True)

        with (
            patch("sova.core.steps.validate.find_pre_push_hook", AsyncMock(return_value=".githooks/pre-push")),
            patch("sova.core.steps.validate.build_pre_push_stdin", AsyncMock(return_value="ref sha ref sha\n")),
            patch(
                "sova.core.steps.validate.run",
                AsyncMock(side_effect=[failed, pre_dispatch_head, pre_dispatch_head, timed_out]),
            ),
            patch("sova.core.steps.validate.fold_fix_into_branch", AsyncMock(return_value=False)),
            patch("sova.core.steps.validate.has_unresolved_marker_commits", AsyncMock(return_value=False)),
            patch("sova.core.steps.validate.dispatch_prompt", AsyncMock()) as mock_invoke,
        ):
            mock_invoke.return_value = LLMResult(text="fixed", model="sonnet", cost_usd=Decimal("0.02"))
            result = await ValidateStep().execute(ctx)

        assert not result.success
        assert result.error == "hook_timeout"
        assert mock_invoke.await_count == 1  # stopped rather than burning attempt 2


class TestValidateStepEndToEnd:
    async def test_retry_sends_the_fix_commit_sha_not_the_stale_one(self, tmp_path: Path) -> None:
        """Regression: a retry that reuses the pre-fix stdin validates the wrong commit."""
        from sova.llm.models import LLMResult
        from tests.core_helpers import _make_ctx

        await _init_repo(tmp_path)
        await run("git", "config", "core.hooksPath", ".githooks", cwd=tmp_path)
        hooks = tmp_path / ".githooks"
        hooks.mkdir()
        hook = hooks / "pre-push"
        # Scratch files the hook/fix write to live outside the repo: the new
        # untracked-file gate in ValidateStep.validate_output()/_worktree_is_dirty()
        # would otherwise see them (and the hook script itself) as a leftover fix.
        scratch_dir = tmp_path.with_name(tmp_path.name + "-scratch")
        scratch_dir.mkdir()
        received_shas = scratch_dir / "received_shas.txt"
        fixed_marker = scratch_dir / ".fixed"
        hook.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nread -r _lref lsha _rref _rsha\n"
            f'echo "$lsha" >> "{received_shas}"\n'
            f'test -f "{fixed_marker}" && exit 0\nexit 1\n'
        )
        hook.chmod(0o755)
        await run("git", "add", ".githooks/pre-push", cwd=tmp_path)
        await run("git", "commit", "-q", "-m", "add pre-push hook", cwd=tmp_path)

        ctx = _make_ctx(tmp_path, worktree_dir=tmp_path)

        async def _fake_fix(*_args: object, **_kwargs: object) -> LLMResult:
            # Simulate the LLM committing a fix itself (against instructions):
            # a real file change, so _unwind_ordinary_commits/fold_fix_into_branch
            # has something to fold, and HEAD still moves before the retry.
            (tmp_path / "fixed.txt").write_text("fixed\n")
            await run("git", "add", "fixed.txt", cwd=tmp_path)
            await run(
                "git",
                "commit",
                "-q",
                "-m",
                "fix(core): address pre-push hook violations",
                cwd=tmp_path,
            )
            fixed_marker.write_text("1")
            return LLMResult(text="fixed", model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.steps.validate.dispatch_prompt", AsyncMock(side_effect=_fake_fix)):
            result = await ValidateStep().execute(ctx)

        assert result.success, result.summary
        first_sha, retry_sha = received_shas.read_text().splitlines()
        assert first_sha != retry_sha
        head = await run("git", "rev-parse", "HEAD", cwd=tmp_path)
        assert retry_sha == head.stdout.strip()
