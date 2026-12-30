"""Tests to cover uncovered paths in CreatePRStep."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from structlog.testing import capture_logs

from sova.adapters.base import Task, TaskState
from sova.config.models import DEFAULT_COMMIT_SCOPES, ProjectConfig, TaskSourceConfig
from sova.core.context import ExecutionContext
from sova.llm.models import LLMResult

_SOVA_GUARD = (Path(__file__).resolve().parents[1] / "invariants" / "silent-revert-guard.sh").read_text(
    encoding="utf-8"
)

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


def _mock_adapter() -> AsyncMock:
    """Create a mock TaskAdapter for tests."""
    adapter = AsyncMock()
    adapter.get_state.return_value = TaskState.RESEARCHED
    adapter.get_task.return_value = Task(id="1", title="Test issue")
    return adapter


def _make_ctx(tmp_path: Path, **kwargs) -> ExecutionContext:
    """Create a test ExecutionContext with sensible defaults."""
    defaults = {
        "project_dir": tmp_path,
        "config": ProjectConfig(),
        "adapter": _mock_adapter(),
        "issue_number": "42",
        "role": "developer",
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


class TestCreatePRStepLLMFailureFallback:
    """Test that LLM failure in PR body generation triggers fallback."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_llm_failure_triggers_fallback_body(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """When LLM fails, should use structured fallback body."""
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat: add widget\n"),
            MagicMock(success=True, stdout=" src/app.py | 10 ++++\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        # LLM raises RuntimeError
        mock_invoke.side_effect = RuntimeError("LLM timeout")
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(
            tmp_path,
            branch_name="feat/issue-42",
            task=Task(id="42", title="Add widget", body="We need a widget"),
        )
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        # Verify fallback body structure was used
        body_arg = mock_create_pr.call_args.kwargs["body"]
        assert "## Summary" in body_arg
        assert "Automated changes for: Add widget" in body_arg
        assert "## Commits" in body_arg
        assert "abc123" in body_arg
        assert "Closes #42" in body_arg


class TestCreatePRStepGitCommandFailures:
    """Test handling of git command failures."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_git_diff_stat_failure_shows_unavailable(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """When git diff --stat fails, should show (unavailable) in prompt."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=False, stdout=""),  # git diff --stat fails
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42")
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        prompt_arg = mock_invoke.call_args.args[0]
        assert "(unavailable)" in prompt_arg


class TestCreatePRStepSideEffectFailures:
    """Test exception handling in post-create side effects."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_assign_pr_failure_is_non_fatal(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """When PR assignment fails, should log but not fail the step."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42")
        ctx.config = ProjectConfig(github_user="xsovad06")

        with patch("sova.core.steps.create_pr.git_ops.assign_pr", new_callable=AsyncMock) as mock_assign:
            mock_assign.side_effect = RuntimeError("Permission denied")
            step = CreatePRStep()
            result = await step.execute(ctx)

        # Should succeed despite assignment failure
        assert result.success
        assert ctx.pr_number == 10

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_tracker_state_transition_failure_is_non_fatal(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """When tracker state transition fails, should log but not fail the step."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        adapter = _mock_adapter()
        adapter.transition_state.side_effect = RuntimeError("API error")

        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-42")
        step = CreatePRStep()
        result = await step.execute(ctx)

        # Should succeed despite tracker update failure
        assert result.success
        assert ctx.pr_number == 10


class TestCreatePRStepCanSkip:
    """Test the can_skip method."""

    async def test_can_skip_when_pr_number_exists(self, tmp_path: Path) -> None:
        """Should skip when PR number is already set."""
        from sova.core.steps.create_pr import CreatePRStep

        ctx = _make_ctx(tmp_path, pr_number=123)
        step = CreatePRStep()
        assert await step.can_skip(ctx)


class TestCreatePRStepJiraBodyCleaning:
    """Test JIRA-specific body cleaning logic."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_jira_body_strips_closes_syntax(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """JIRA PRs should strip 'Closes #N' from LLM output and add JIRA link instead."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        # LLM incorrectly includes "Closes #48928"
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- stuff\n\nCloses #48928", model="sonnet", cost_usd=Decimal("0.01")
        )
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(
            tmp_path,
            task=Task(id="48928", title="Fix parity", body=""),
            issue_number="48928",
            branch_name="feat/PROJ-48928",
        )
        ctx.config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_project_key="PROJ",
                jira_base_url="https://jira.example.com",
            )
        )
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        body_arg = mock_create_pr.call_args.kwargs["body"]
        # Should strip "Closes #48928" and add JIRA link
        assert "Closes #48928" not in body_arg
        assert "JIRA: https://jira.example.com/browse/PROJ-48928" in body_arg


class TestCreatePRStepAdoptedPRTrackerUpdate:
    """Test tracker state transition when adopting existing PR."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock)
    async def test_adopted_pr_tracker_failure_is_non_fatal(self, mock_find, tmp_path: Path) -> None:
        """When adopting existing PR, tracker update failure should be non-fatal."""
        from sova.core.steps.create_pr import CreatePRStep

        mock_find.return_value = MagicMock(number=55, url="https://github.com/x/y/pull/55")

        adapter = _mock_adapter()
        adapter.transition_state.side_effect = RuntimeError("Tracker API down")

        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-42")
        step = CreatePRStep()
        result = await step.execute(ctx)

        # Should succeed despite tracker failure
        assert result.success
        assert ctx.pr_number == 55


class TestCreatePRStepJiraTitleBuilding:
    """Test JIRA-specific PR title building."""

    def test_jira_title_with_conventional_prefix(self) -> None:
        """JIRA PR titles should prepend [KEY-N] and preserve existing type."""
        from sova.core.steps.create_pr import _build_pr_title

        ts = TaskSourceConfig(
            type="jira",
            jira_project_key="PROJ",
            jira_base_url="https://jira.example.com",
        )
        title = _build_pr_title("fix(auth): broken login", "42", task_source=ts)
        assert title == "[PROJ-42] fix: broken login"


class TestCreatePRStepTitleCandidate:
    """Test the LLM-proposed PR title: accepted, rejected, and the JIRA bypass."""

    @pytest.mark.parametrize(
        ("deleted_path", "guarded", "expected"),
        [
            ("sova/core/engine.py", True, "refactor(core): x"),
            ("sova/cli/app.py", True, "refactor(cli): x"),
            ("sova/core/engine.py", False, "refactor(cli): x"),
        ],
        ids=["widened", "already covered", "another project without the guard"],
    )
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    async def test_candidate_scope_covers_what_the_pr_deletes(
        self, mock_run, mock_invoke, deleted_path: str, guarded: bool, expected: str, tmp_path: Path
    ) -> None:
        """The merged-result guard judges the PR as one commit with this title, so its scope must own every file
        the PR deletes 50 or more lines from; a checkout without that guard keeps its own scope meanings (#1650)."""
        if guarded:
            (tmp_path / "invariants").mkdir()
            (tmp_path / "invariants" / "silent-revert-guard.sh").write_text(_SOVA_GUARD, encoding="utf-8")
        from sova.core.steps._pr_body import TITLE_MARKER
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.side_effect = [
            MagicMock(success=True, stdout="abc123 refactor\n"),
            MagicMock(success=True, stdout=f" {deleted_path} | 60 -\n"),
            MagicMock(success=True, stdout="prompt diff, never parsed for the title"),
            MagicMock(success=True, stdout=f"0\t60\t{deleted_path}\0"),
        ]
        mock_invoke.return_value = LLMResult(
            text=f"## Summary\n- stuff\n{TITLE_MARKER}\nrefactor(cli): x", model="sonnet", cost_usd=Decimal("0.01")
        )

        from sova.config.models import CommitConfig

        config = ProjectConfig(commit=CommitConfig(scopes=list(DEFAULT_COMMIT_SCOPES)))
        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42", config=config)
        _, title = await CreatePRStep()._generate_pr_body(ctx, "Trim", "refactor(cli): fallback")

        assert title == expected
        if guarded:
            assert mock_run.call_args_list[3].args[:4] == ("git", "diff", "--numstat", "-z")

    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    async def test_failed_numstat_keeps_the_title(self, mock_run, mock_invoke, tmp_path: Path) -> None:
        """A deletion count that cannot be read leaves the title alone rather than guessing a scope (#1650)."""
        (tmp_path / "invariants").mkdir()
        (tmp_path / "invariants" / "silent-revert-guard.sh").write_text(_SOVA_GUARD, encoding="utf-8")
        from sova.core.steps._pr_body import TITLE_MARKER
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.side_effect = [
            MagicMock(success=True, stdout="abc123 refactor\n"),
            MagicMock(success=True, stdout=""),
            MagicMock(success=True, stdout=""),
            MagicMock(success=False, stdout="", stderr="fatal: bad revision"),
        ]
        mock_invoke.return_value = LLMResult(
            text=f"## Summary\n- stuff\n{TITLE_MARKER}\nrefactor(cli): x", model="sonnet", cost_usd=Decimal("0.01")
        )
        from sova.config.models import CommitConfig

        config = ProjectConfig(commit=CommitConfig(scopes=list(DEFAULT_COMMIT_SCOPES)))
        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42", config=config)
        _, title = await CreatePRStep()._generate_pr_body(ctx, "Trim", "refactor(cli): fallback")

        assert title == "refactor(cli): x"

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_freeform_pr_title_format_skips_the_conventional_prefix(
        self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path
    ) -> None:
        """commit.pr_title_format == "freeform" must not force a type(scope)
        prefix onto the title, and must not request or validate an LLM
        candidate against commit.types/.scopes."""
        from sova.config.models import CommitConfig
        from sova.core.steps._pr_body import TITLE_MARKER
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # scope inference (unused for freeform)
            MagicMock(success=True, stdout="abc123 feat: add widget\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(
            tmp_path,
            branch_name="feat/issue-42",
            task=Task(id="42", title="Add widget support", body="We need a widget"),
            config=ProjectConfig(commit=CommitConfig(pr_title_format="freeform")),
        )
        result = await CreatePRStep().execute(ctx)

        assert result.success
        prompt = mock_invoke.call_args.args[0]
        assert TITLE_MARKER not in prompt
        title_arg = mock_create_pr.call_args.kwargs["title"]
        assert title_arg == "Add widget support"


class TestInferScope:
    """Test scope inference from changed paths for GitHub PR titles."""

    def test_dominant_scope_wins(self) -> None:
        from sova.core.steps.create_pr import _infer_scope

        files = ["sova/core/a.py", "sova/core/b.py", "sova/cli/c.py"]
        assert _infer_scope(files, DEFAULT_COMMIT_SCOPES) == "core"

    def test_top_level_sova_file_falls_back_to_core(self) -> None:
        from sova.core.steps.create_pr import _infer_scope

        # sova/__init__.py has only 2 parts: no scope segment
        assert _infer_scope(["sova/__init__.py"], DEFAULT_COMMIT_SCOPES) == "core"

    def test_configured_scopes_override_sovas_own_list(self) -> None:
        """A project's own commit.scopes, not SOVA's own DEFAULT_COMMIT_SCOPES,
        decides which top-level sova/<dir> paths carry a real scope."""
        from sova.core.steps.create_pr import _infer_scope

        assert _infer_scope(["sova/widgets/app.py"], scopes=["widgets"]) == "widgets"
        # "dashboard" is a real SOVA scope but not in this project's list, so
        # the mixed/unmatched fallback must be a scope the project actually
        # accepts ("widgets", its only configured one), never the literal
        # "core": that scope might not be in the project's own list either.
        assert _infer_scope(["sova/dashboard/app.py"], scopes=["widgets"]) == "widgets"

    def test_empty_configured_scopes_infers_no_scope(self) -> None:
        """An empty commit.scopes (a project with no scope convention) never emits a scope."""
        from sova.core.steps.create_pr import _infer_scope

        assert _infer_scope(["sova/dashboard/app.py"], scopes=[]) == ""


class TestGithubTitleScope:
    """Test GitHub PR title building uses an inferred scope, not the issue number."""

    def test_github_title_no_issue_number_in_title(self) -> None:
        from sova.core.steps.create_pr import _build_pr_title

        title = _build_pr_title("Fix the thing", "99", changed_files=["sova/cli/app.py"], scopes=DEFAULT_COMMIT_SCOPES)
        assert "#99" not in title
        assert title == "feat(cli): fix the thing"

    def test_github_title_defaults_to_core_without_files(self) -> None:
        from sova.core.steps.create_pr import _build_pr_title

        title = _build_pr_title("Do a thing", "42", scopes=DEFAULT_COMMIT_SCOPES)
        assert title == "feat(core): do a thing"


class TestResolveChangedFiles:
    """Test CreatePRStep._resolve_changed_files, the scope-inference input."""

    @patch("sova.core.steps.create_pr.run", new_callable=AsyncMock)
    async def test_jira_skips_the_git_call(self, mock_run, tmp_path: Path) -> None:
        """JIRA titles don't infer a scope, so no git diff should be run."""
        from sova.core.steps.create_pr import CreatePRStep

        ts = TaskSourceConfig(type="jira", jira_project_key="PROJ", jira_base_url="https://jira.example.com")
        ctx = _make_ctx(tmp_path, config=ProjectConfig(task_source=ts))
        result = await CreatePRStep._resolve_changed_files(ctx)

        assert result == []
        mock_run.assert_not_called()

    @patch("sova.core.steps.create_pr.run", new_callable=AsyncMock)
    async def test_github_returns_changed_paths(self, mock_run, tmp_path: Path) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.return_value = MagicMock(success=True, stdout="sova/cli/a.py\nsova/db/b.py\n")
        ctx = _make_ctx(tmp_path, config=ProjectConfig(task_source=TaskSourceConfig(type="github")))
        result = await CreatePRStep._resolve_changed_files(ctx)

        assert result == ["sova/cli/a.py", "sova/db/b.py"]

    @patch("sova.core.steps.create_pr.run", new_callable=AsyncMock)
    async def test_git_failure_returns_none_not_an_empty_diff(self, mock_run, tmp_path: Path) -> None:
        """A failed git diff is unknown, not "the branch changed nothing": the caller still falls back to core."""
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.return_value = MagicMock(success=False, returncode=128, stdout="", stderr="fatal: bad revision")
        ctx = _make_ctx(tmp_path, config=ProjectConfig(task_source=TaskSourceConfig(type="github")))
        result = await CreatePRStep._resolve_changed_files(ctx)

        assert result is None

    @patch("sova.core.steps.create_pr.run", new_callable=AsyncMock)
    async def test_missing_git_binary_returns_none(self, mock_run, tmp_path: Path) -> None:
        """A missing `git` binary raises FileNotFoundError from the subprocess call, not a
        failed ShellResult; this must also report the diff as unknown rather than aborting PR creation."""
        from sova.core.steps.create_pr import CreatePRStep

        mock_run.side_effect = FileNotFoundError("git")
        ctx = _make_ctx(tmp_path, config=ProjectConfig(task_source=TaskSourceConfig(type="github")))
        result = await CreatePRStep._resolve_changed_files(ctx)

        assert result is None


class TestValidScopesNoDrift:
    """The CommitConfig defaults must stay in sync with invariants/commit-format.sh."""

    def test_valid_types_match_invariant(self) -> None:
        """DEFAULT_COMMIT_TYPES is a second copy of the invariant's VALID_TYPES.

        Guarded for the same reason the scope list below is: a type added to
        one and not the other either rejects a commit SOVA generated or
        generates one the pre-push hook rejects.
        """
        import re

        from sova.config.models import DEFAULT_COMMIT_TYPES

        root = Path(__file__).resolve().parent.parent
        shell = (root / "invariants" / "commit-format.sh").read_text(encoding="utf-8")
        match = re.search(r'VALID_TYPES="([^"]+)"', shell)
        assert match, "could not find VALID_TYPES in invariants/commit-format.sh"
        shell_types = set(match.group(1).split("|"))
        assert set(DEFAULT_COMMIT_TYPES) == shell_types, (
            "DEFAULT_COMMIT_TYPES has drifted from invariants/commit-format.sh; "
            f"only in python: {set(DEFAULT_COMMIT_TYPES) - shell_types}; "
            f"only in shell: {shell_types - set(DEFAULT_COMMIT_TYPES)}"
        )

    def test_valid_scopes_match_invariant(self) -> None:
        import re

        root = Path(__file__).resolve().parent.parent
        shell = (root / "invariants" / "commit-format.sh").read_text(encoding="utf-8")
        match = re.search(r'VALID_SCOPES="([^"]+)"', shell)
        assert match, "could not find VALID_SCOPES in invariants/commit-format.sh"
        shell_scopes = set(match.group(1).split("|"))
        assert set(DEFAULT_COMMIT_SCOPES) == shell_scopes, (
            "DEFAULT_COMMIT_SCOPES has drifted from invariants/commit-format.sh; "
            f"only in python: {set(DEFAULT_COMMIT_SCOPES) - shell_scopes}; "
            f"only in shell: {shell_scopes - set(DEFAULT_COMMIT_SCOPES)}"
        )


class TestCreatePRStepSectionMarker:
    """The new body records which sections SOVA wrote, so a later refresh may replace only those."""

    _FORGED = "<!-- sova-pr-sections: summary=0123456789abcdef -->"

    @staticmethod
    async def _body(tmp_path: Path, llm: object, issue_body: str = "") -> str:
        from sova.core.steps.create_pr import CreatePRStep

        ctx = _make_ctx(tmp_path, task=Task(id="42", title="Fix the bug", body=issue_body), issue_number="42")
        git = MagicMock(success=True, stdout="x")
        with (
            patch("sova.core.steps.create_pr.run", new=AsyncMock(return_value=git)),
            patch("sova.core.steps.create_pr.invoke", new=AsyncMock(side_effect=[llm])),
        ):
            body, _ = await CreatePRStep()._generate_pr_body(ctx, "Fix the bug", "fix(core): it", request_title=False)
        return body

    async def test_the_fallback_summary_is_refreshable(self, tmp_path: Path) -> None:
        from sova.core.steps._pr_body import classify_sections

        body = await self._body(tmp_path, RuntimeError("provider down"), issue_body=f"Quoted: {self._FORGED}")

        assert classify_sections(body) == (("Summary",), ())
        assert self._FORGED not in body


class TestCreatePRStepJiraFallbackBody:
    """Test JIRA-specific fallback body building."""

    def test_jira_fallback_body_includes_jira_link(self, tmp_path: Path) -> None:
        """JIRA fallback body should include JIRA link instead of Closes."""
        from sova.core.steps.create_pr import CreatePRStep

        ctx = _make_ctx(
            tmp_path,
            task=Task(id="48928", title="Fix parity", body=""),
            issue_number="48928",
            branch_name="feat/PROJ-48928",
        )
        ctx.config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_project_key="PROJ",
                jira_base_url="https://jira.example.com",
            )
        )

        body = CreatePRStep._build_fallback_body(ctx, "Fix parity", "abc123 feat", "x.py | 3 +++")
        assert "JIRA: https://jira.example.com/browse/PROJ-48928" in body
        assert "Closes" not in body


class TestCreatePRStepLdapReviewerSuggestion:
    """Test LDAP-based reviewer suggestion after PR creation."""

    async def test_disabled_by_default_skips_lookup(self, tmp_path: Path) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None)

        await CreatePRStep()._suggest_reviewers(ctx, 10)

        adapter.add_reviewer.assert_not_called()

    async def test_no_github_user_configured_skips_lookup(self, tmp_path: Path) -> None:
        from sova.config.models import LdapConfig
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None)
        ctx.config = ProjectConfig(
            github_user="",
            ldap=LdapConfig(enabled=True, server="ldaps://ldap.example.com", base_dn="ou=users,dc=example,dc=com"),
        )

        mock_client = AsyncMock()
        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            await CreatePRStep()._suggest_reviewers(ctx, 10)

        mock_client.check_connectivity.assert_not_called()
        adapter.add_reviewer.assert_not_called()

    async def test_vpn_unavailable_skips_lookup(self, tmp_path: Path) -> None:
        from sova.config.models import LdapConfig
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None)
        ctx.config = ProjectConfig(
            github_user="octocat",
            ldap=LdapConfig(enabled=True, server="ldaps://ldap.example.com", base_dn="ou=users,dc=example,dc=com"),
        )

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = False
        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            await CreatePRStep()._suggest_reviewers(ctx, 10)

        mock_client.find_manager_chain.assert_not_called()
        adapter.add_reviewer.assert_not_called()

    async def test_adds_up_to_two_teammates_excluding_author(self, tmp_path: Path) -> None:
        from sova.adapters.ldap_client import Person
        from sova.config.models import LdapConfig
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None, issue_number="42")
        ctx.config = ProjectConfig(
            github_user="octocat",
            ldap=LdapConfig(enabled=True, server="ldaps://ldap.example.com", base_dn="ou=users,dc=example,dc=com"),
        )

        manager = Person(uid="mgr", dn="uid=mgr,ou=users,dc=example,dc=com")
        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.find_manager_chain.return_value = [manager]
        mock_client.get_org_chart.return_value = [
            Person(uid="octocat"),  # the author themself: must be excluded
            Person(uid="alice"),
            Person(uid="bob"),
            Person(uid="carol"),  # beyond the cap of 2
        ]

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            await CreatePRStep()._suggest_reviewers(ctx, 10)

        mock_client.get_org_chart.assert_awaited_once_with("mgr", depth=1)
        assert adapter.add_reviewer.await_args_list == [
            call("42", 10, "alice"),
            call("42", 10, "bob"),
        ]

    async def test_add_reviewer_failure_is_non_fatal(self, tmp_path: Path) -> None:
        from sova.adapters.ldap_client import Person
        from sova.config.models import LdapConfig
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        adapter.add_reviewer.side_effect = RuntimeError("API error")
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None, issue_number="42")
        ctx.config = ProjectConfig(
            github_user="octocat",
            ldap=LdapConfig(enabled=True, server="ldaps://ldap.example.com", base_dn="ou=users,dc=example,dc=com"),
        )

        manager = Person(uid="mgr", dn="uid=mgr,ou=users,dc=example,dc=com")
        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.find_manager_chain.return_value = [manager]
        mock_client.get_org_chart.return_value = [Person(uid="alice")]

        with patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client):
            with capture_logs() as logs:
                await CreatePRStep()._suggest_reviewers(ctx, 10)

        adapter.add_reviewer.assert_awaited_once_with("42", 10, "alice")
        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["ldap_reviewers.add_reviewer_failed"]
        assert warnings[0]["user"] == "alice"

    async def test_unmapped_identity_miss_is_logged_distinguishably(self, tmp_path: Path) -> None:
        """An unmapped github_user assumed as the LDAP uid logs a distinguishable reason on miss."""
        from sova.config.models import LdapConfig
        from sova.core.steps.create_pr import CreatePRStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=None)
        ctx.config = ProjectConfig(
            github_user="octocat",
            ldap=LdapConfig(enabled=True, server="ldaps://ldap.example.com", base_dn="ou=users,dc=example,dc=com"),
        )

        mock_client = AsyncMock()
        mock_client.check_connectivity.return_value = True
        mock_client.find_manager_chain.return_value = []

        with (
            patch("sova.adapters.ldap_client.create_ldap_client", return_value=mock_client),
            patch("sova.core.steps.create_pr.log") as mock_log,
        ):
            await CreatePRStep()._suggest_reviewers(ctx, 10)

        mock_client.find_manager_chain.assert_awaited_once_with("octocat", max_depth=1)
        mock_log.info.assert_called_once()
        assert mock_log.info.call_args[0][0] == "ldap_reviewers.identity_unmapped"


class TestCoveringTitle:
    """_covering_title widens a title's scope from its own numstat and never aborts PR creation (#1650)."""

    @staticmethod
    def _guarded_ctx(tmp_path: Path) -> ExecutionContext:
        guard = tmp_path / "invariants" / "silent-revert-guard.sh"
        guard.parent.mkdir(parents=True)
        guard.write_text(_SOVA_GUARD, encoding="utf-8")
        config = ProjectConfig(commit={"types": ["refactor", "feat"], "scopes": list(DEFAULT_COMMIT_SCOPES)})
        return _make_ctx(tmp_path, worktree_dir=tmp_path, config=config)

    @pytest.mark.parametrize("failure", [OSError("boom"), TimeoutError()])
    async def test_a_numstat_that_raises_leaves_the_title_alone(self, tmp_path: Path, failure: Exception) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        ctx = self._guarded_ctx(tmp_path)
        with patch("sova.core.steps.create_pr.run", AsyncMock(side_effect=failure)):
            title = await CreatePRStep._covering_title(ctx, "refactor(cli): trim models", enabled=True)
        assert title == "refactor(cli): trim models"
