"""Error and edge paths of `sova pr` (issue #1337): the CLI wiring and the lookups that must never read as a pass."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
import typer
from typer.testing import CliRunner

from sova.cli.app import app
from sova.cli.commands import pr_phases as cli
from sova.git import pr_phases, required_checks
from sova.git.pr import CheckConclusion, CheckStatus, CICheck
from sova.git.pr_phases import PhaseError, Verdict
from sova.git.worktree import GCResult
from sova.utils.shell import ShellResult

runner = CliRunner()


def _ctx(root: Path, **config: object) -> cli._Context:
    cfg = MagicMock(github_repo="o/r", github_user="")
    cfg.integration.delete_branch = config.get("delete_branch", True)
    cfg.task_source.type = config.get("source", "github")
    return cli._Context(root=root, config=cfg, env=None)


def _invoke(root: Path, *args: str) -> object:
    with patch.object(cli, "_context", AsyncMock(return_value=_ctx(root))):
        return runner.invoke(app, ["pr", *args])


def _check(conclusion: CheckConclusion, name: str = "test") -> CICheck:
    return CICheck(name, CheckStatus.COMPLETED, conclusion, "https://x/job/1")


class TestContext:
    async def test_context_defaults_to_the_primary_checkout(self, tmp_path: Path) -> None:
        config = MagicMock(github_user="me")
        with (
            patch("sova.git.worktree.get_primary_worktree_root", AsyncMock(return_value=tmp_path)),
            patch.object(cli, "load_config", MagicMock(return_value=config)) as load,
            patch("sova.utils.gh.resolve_gh_env", AsyncMock(return_value={"GH_TOKEN": "t"})) as env,
        ):
            ctx = await cli._context(None)
        assert ctx.root == tmp_path
        assert ctx.env == {"GH_TOKEN": "t"}
        load.assert_called_once_with(tmp_path)
        env.assert_awaited_once_with("me")

    async def test_context_uses_the_given_project(self, tmp_path: Path) -> None:
        primary = AsyncMock()
        with (
            patch("sova.git.worktree.get_primary_worktree_root", primary),
            patch.object(cli, "load_config", MagicMock(return_value=MagicMock(github_user=""))),
            patch("sova.utils.gh.resolve_gh_env", AsyncMock(return_value=None)),
        ):
            ctx = await cli._context(tmp_path)
        assert ctx.root == tmp_path
        primary.assert_not_awaited()

    async def test_current_pr_reads_the_branch_pr(self, tmp_path: Path) -> None:
        with patch("sova.utils.shell.run", AsyncMock(return_value=ShellResult(0, "42\n", ""))):
            assert await cli._current_pr(tmp_path, None) == 42

    @pytest.mark.parametrize("result", [ShellResult(1, "", "no pull requests found"), ShellResult(0, "\n", "")])
    async def test_current_pr_without_a_pr_is_an_error(self, tmp_path: Path, result: ShellResult) -> None:
        with patch("sova.utils.shell.run", AsyncMock(return_value=result)), pytest.raises(PhaseError):
            await cli._current_pr(tmp_path, None)


@pytest.mark.usefixtures("no_cli_provider_init")
class TestCommands:
    def test_wait_ci_without_a_number_uses_the_current_branch_pr(self, git_project: Path, fake_gh: object) -> None:
        # Real config and context resolution, `gh` faked at the process boundary: the branch's PR (9) must reach
        # the head lookup and the check reads, and the verdict is the exit code.
        check = {"name": "test", "status": "completed", "conclusion": "success", "html_url": "https://x/1"}
        fake_gh.respond("pr view --json number", stdout="9\n")
        fake_gh.respond_json("pr view 9", payload={"headRefOid": "abc", "baseRefName": "main"})
        fake_gh.respond("rules/branches/main", stdout="[]")
        fake_gh.respond_json("commits/abc/check-runs", payload={"check_runs": [check]})
        fake_gh.respond_json("commits/abc/status", payload={"statuses": []})
        result = runner.invoke(app, ["pr", "wait-ci"])
        assert result.exit_code == 0, result.stdout
        assert result.stdout.splitlines()[-1] == "CI PASSED: all 1 checks passed or were skipped (head abc)"
        assert fake_gh.called_with("pr", "view", "9", "--json", "headRefOid,baseRefName")

    @pytest.mark.parametrize(("flags", "request_label"), [((), True), (("--push-checks",), False)])
    def test_wait_ci_passes_the_full_suite_setting(
        self, git_project: Path, fake_gh: object, flags: tuple[str, ...], request_label: bool
    ) -> None:
        with (
            patch.dict("os.environ", {"SOVA_CI_FULL_SUITE_LABEL": " full-ci ", "SOVA_CI_NO_CHECKS_GRACE_PERIOD": "45"}),
            patch.object(pr_phases, "wait_ci", AsyncMock(return_value=Verdict("CI PASSED", "ok"))) as wait,
        ):
            result = runner.invoke(app, ["pr", "wait-ci", "7", *flags])
        assert result.exit_code == 0, result.stdout
        assert wait.await_args.kwargs["full_suite"] == pr_phases.FullSuiteLabel("full-ci", request_label, 45)

    def test_change_requests_passes_the_full_suite_label(self, git_project: Path, fake_gh: object) -> None:
        change = AsyncMock(return_value=Verdict("NO_CHANGE_REQUESTS"))
        with (
            patch.dict("os.environ", {"SOVA_CI_FULL_SUITE_LABEL": "full-ci"}),
            patch.object(pr_phases, "change_requests", change),
        ):
            assert runner.invoke(app, ["pr", "change-requests", "7", "--head", "a" * 40]).exit_code == 0
        assert change.await_args.kwargs["full_suite_label"] == "full-ci"

    def test_mergeability_exits_with_the_verdict_code(self, tmp_path: Path) -> None:
        with patch.object(pr_phases, "mergeability", AsyncMock(return_value=Verdict("CONFLICTING", "moved"))):
            result = _invoke(tmp_path, "mergeability", "7")
        assert result.stdout.strip() == "CONFLICTING: moved"
        assert result.exit_code == 21

    def test_a_failed_lookup_prints_one_error_line_and_exits_one(self, tmp_path: Path) -> None:
        with patch.object(pr_phases, "mergeability", AsyncMock(side_effect=PhaseError("HTTP 502"))):
            result = _invoke(tmp_path, "mergeability", "7")
        assert result.stdout.strip() == "ERROR: HTTP 502"
        assert result.exit_code == 1

    def test_post_merge_of_an_open_pr_cleans_nothing(self, tmp_path: Path) -> None:
        with patch.object(pr_phases, "pr_view", AsyncMock(return_value={"state": "OPEN"})):
            result = _invoke(tmp_path, "post-merge", "7")
        assert result.stdout.strip() == "ERROR: PR #7 is not merged (OPEN): nothing cleaned up"
        assert result.exit_code == 1

    @pytest.mark.parametrize(
        ("token", "code"),
        [
            ("NO_CHANGE_REQUESTS", 0),
            ("STALE_DISMISSED", 0),
            ("HEAD_CHANGED", 50),
            ("CHANGES_REQUESTED", 70),
            ("DISMISS_FAILED", 71),
            ("CI_NOT_PASSED", 72),
        ],
    )
    def test_change_requests_exits_with_the_verdict_code(self, tmp_path: Path, token: str, code: int) -> None:
        sha = "ABCDEF0123456789abcdef0123456789ABCDEF01"
        change = AsyncMock(return_value=Verdict(token, "why"))
        with patch.object(pr_phases, "change_requests", change):
            result = _invoke(tmp_path, "change-requests", "7", "--head", f" {sha} ")
        assert result.stdout.strip() == f"{token}: why"
        assert result.exit_code == code
        assert change.await_args.args == (7,)
        assert change.await_args.kwargs["head"] == sha.lower()
        assert change.await_args.kwargs["github_user"] == ""

    @pytest.mark.parametrize("head", ["abc123", "g" * 40, "a" * 41])
    def test_change_requests_rejects_a_head_that_is_not_a_full_sha(self, tmp_path: Path, head: str) -> None:
        change = AsyncMock()
        with patch.object(pr_phases, "change_requests", change):
            result = _invoke(tmp_path, "change-requests", "7", "--head", head)
        assert result.exit_code == 2
        change.assert_not_awaited()

    def test_change_requests_requires_a_head(self, tmp_path: Path) -> None:
        assert _invoke(tmp_path, "change-requests", "7").exit_code == 2

    def test_base_prints_the_resolved_base(self, tmp_path: Path) -> None:
        with patch.object(pr_phases, "resolve_base", AsyncMock(return_value="release")):
            result = _invoke(tmp_path, "base")
        assert result.stdout.strip() == "release"
        assert result.exit_code == 0

    @pytest.mark.parametrize(
        ("hits", "output", "code"), [(["double dash in body line 2"], "HIT double", 1), ([], "TEXT_OK", 0)]
    )
    def test_check_text_prints_each_hit(self, tmp_path: Path, hits: list[str], output: str, code: int) -> None:
        body = tmp_path / "body.md"
        body.write_text("Closes #7\n", encoding="utf-8")
        check = AsyncMock(return_value=hits)
        with (
            patch.object(pr_phases, "resolve_base", AsyncMock(return_value="main")),
            patch.object(pr_phases, "check_text", check),
        ):
            result = _invoke(tmp_path, "check-text", "--body-file", str(body), "--issue", "7")
        assert result.stdout.startswith(output)
        assert result.exit_code == code
        assert check.await_args.args[1:] == ("main", "Closes #7\n")


class TestRunScript:
    async def test_a_script_without_a_verdict_is_an_error(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        with pytest.raises(typer.Exit) as exc:
            await cli._run_script("dropped-files", "no-such-script.sh", [], tmp_path)
        assert exc.value.exit_code == pr_phases.ERROR_EXIT
        assert "ERROR: no-such-script.sh printed no verdict" in capsys.readouterr().out

    async def test_a_script_that_outlasts_its_timeout_is_an_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        timed_out = ShellResult(-1, "", "Command timed out after 300s", timed_out=True)
        with patch("sova.utils.shell.run", AsyncMock(return_value=timed_out)), pytest.raises(typer.Exit) as exc:
            await cli._run_script("dropped-files", "dropped-file-check.sh", ["7", "main"], tmp_path)
        assert exc.value.exit_code == pr_phases.ERROR_EXIT
        assert "ERROR: dropped-file-check.sh did not finish" in capsys.readouterr().out

    async def test_a_script_runs_with_the_resolved_account_and_repository(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        ctx.env = {"GH_TOKEN": "resolved-token"}
        done = ShellResult(0, "GATE_PASS abc\n", "")
        with patch("sova.utils.shell.run", AsyncMock(return_value=done)) as shell, pytest.raises(typer.Exit):
            await cli._run_script("revert-gate", "revert-gate.sh", ["7"], tmp_path, cli._gh_scope(ctx))
        env = shell.await_args.kwargs["env"]
        assert env["GH_TOKEN"] == "resolved-token"
        assert env["GH_REPO"] == "o/r"

    async def _gate_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        method: str = "rebase",
        queue: AsyncMock | None = None,
        view: AsyncMock | None = None,
        allowed: tuple[str, ...] | None = ("rebase",),
    ) -> dict[str, str]:
        ctx = _ctx(tmp_path)
        ctx.config.integration.merge_method = method
        done = ShellResult(0, "GATE_PASS abc\n", "")
        monkeypatch.setenv("SOVA_MERGE_METHOD_ERROR", "inherited from the parent shell")
        with (
            patch.object(cli, "_context", AsyncMock(return_value=ctx)),
            patch.object(pr_phases, "pr_view", view or AsyncMock(return_value={"baseRefName": "main"})),
            patch("sova.git.merge.should_use_merge_queue", queue or AsyncMock(return_value=False)),
            patch("sova.git.merge.read_allowed_merge_methods", AsyncMock(return_value=allowed)),
            patch("sova.utils.shell.run", AsyncMock(return_value=done)) as shell,
            pytest.raises(typer.Exit),
        ):
            await cli._gated_script("revert-gate", "revert-gate.sh", 7, tmp_path)
        return shell.await_args.kwargs["env"]

    async def test_the_gate_gets_the_merge_method_the_cli_loaded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = await self._gate_env(tmp_path, monkeypatch, method="rebase")
        assert env["SOVA_MERGE_METHOD"] == "rebase"
        # An inherited error must not reach the script and end the gate on a method that did resolve.
        assert env["SOVA_MERGE_METHOD_ERROR"] == ""

    async def test_a_pr_the_merge_enqueues_is_judged_as_queue_whatever_the_method(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Queue first, as `sova pr merge` decides: a sole-rebase repository still gets no rebase replay."""
        env = await self._gate_env(tmp_path, monkeypatch, method="auto", queue=AsyncMock(return_value=True))
        assert env["SOVA_MERGE_METHOD"] == "queue"
        assert env["SOVA_MERGE_METHOD_ERROR"] == ""

    async def test_an_unreadable_base_is_left_for_the_script_to_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed lookup must not raise before the script's guard check, so a base without the guard still skips."""
        view = AsyncMock(side_effect=PhaseError("gh pr view failed"))
        env = await self._gate_env(tmp_path, monkeypatch, method="auto", view=view)
        assert env["SOVA_MERGE_METHOD"] == ""
        assert "gh pr view failed" in env["SOVA_MERGE_METHOD_ERROR"]

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(PhaseError("gh failed:\nline two\n  line three"), id="multi-line"),
            pytest.param(OSError("gh not found"), id="os-error"),
            pytest.param(ValueError("not enough values to unpack"), id="value-error"),
        ],
    )
    async def test_a_failed_queue_lookup_is_one_line_for_the_script_to_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        """Any lookup failure is left to the script, as one line, so the gate's last line stays its verdict."""
        env = await self._gate_env(tmp_path, monkeypatch, method="auto", queue=AsyncMock(side_effect=failure))
        assert env["SOVA_MERGE_METHOD"] == ""
        assert env["SOVA_MERGE_METHOD_ERROR"].startswith("cannot tell whether the merge enqueues PR #7: ")
        assert "\n" not in env["SOVA_MERGE_METHOD_ERROR"]

    async def test_an_unresolved_auto_is_left_for_the_script_to_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = await self._gate_env(tmp_path, monkeypatch, method="auto", allowed=("merge", "squash"))
        assert env["SOVA_MERGE_METHOD"] == ""
        assert "several merge methods (merge, squash)" in env["SOVA_MERGE_METHOD_ERROR"]


@pytest.mark.usefixtures("no_cli_provider_init")
class TestMergeCommand:
    def run(
        self,
        tmp_path: Path,
        subject: AsyncMock,
        merge: AsyncMock | None = None,
        resolved: AsyncMock | None = None,
        *,
        use_queue: bool = False,
    ) -> object:
        merge = merge or AsyncMock(return_value=Verdict("MERGED", "PR #7 merged at abc"))
        resolved = resolved or AsyncMock(side_effect=lambda _pr, cfg, **_: cfg)
        with (
            patch.object(pr_phases, "pr_view", AsyncMock(return_value={"baseRefName": "main"})),
            patch("sova.git.merge.should_use_merge_queue", AsyncMock(return_value=use_queue)),
            patch("sova.cli.commands.pr._merge_subject", subject),
            patch.object(pr_phases, "merge", merge),
            patch.object(pr_phases, "direct_merge_config", resolved),
        ):
            return _invoke(tmp_path, "merge", "7", "--match-head", "abc", "--issue", "42")

    @pytest.mark.parametrize(
        ("resolved", "line", "code"),
        [
            pytest.param(PhaseError("cannot read the merge methods"), "ERROR: cannot read", 1, id="unreadable"),
            pytest.param(Verdict("MERGE_FAILED", "several"), "MERGE_FAILED: several", 52, id="several"),
        ],
    )
    def test_an_unresolved_auto_skips_the_title_check_and_ends_in_the_merge(
        self, tmp_path: Path, resolved, line, code
    ) -> None:
        """Under auto the method is resolved first (#1709): a lookup failure must not end as a title verdict, and
        `merge()` (which holds a PR into a red main first, #1704) reports the refusal."""
        subject = AsyncMock(return_value="")
        refusal = Verdict("MERGE_FAILED", "several") if isinstance(resolved, Verdict) else None
        merge = AsyncMock(return_value=refusal) if refusal else AsyncMock(side_effect=resolved)
        answer = AsyncMock(side_effect=[resolved])
        result = self.run(tmp_path, subject, merge, answer)
        assert result.stdout.strip().startswith(line), result.stdout
        assert result.exit_code == code
        subject.assert_not_awaited()
        merge.assert_awaited_once()
        assert merge.await_args.kwargs["title_checked"] is False

    def test_a_red_main_hold_outranks_an_unresolved_auto(self, tmp_path: Path) -> None:
        """The hold runs inside merge(), so an unresolved method must reach it rather than stop before it."""
        subject = AsyncMock(return_value="")
        held = AsyncMock(return_value=Verdict("MAIN_RED", "main is red (issue #9)"))
        answer = AsyncMock(side_effect=[Verdict("MERGE_FAILED", "several")])
        result = self.run(tmp_path, subject, held, answer)
        assert result.stdout.strip().startswith("MAIN_RED:"), result.stdout
        assert result.exit_code == 53
        subject.assert_not_awaited()

    def test_merges_with_the_checked_subject(self, tmp_path: Path) -> None:
        merge = AsyncMock(return_value=Verdict("MERGED", "PR #7 merged at abc"))
        result = self.run(tmp_path, AsyncMock(return_value="feat(x): y (#7)"), merge)
        assert result.exit_code == 0
        assert result.stdout.strip() == "MERGED: PR #7 merged at abc"
        kwargs = merge.await_args.kwargs
        assert kwargs["subject"] == "feat(x): y (#7)"
        assert kwargs["issue_number"] == "42"
        assert kwargs["use_queue"] is False
        assert kwargs["title_checked"] is True

    def test_the_subject_check_and_the_merge_share_the_resolved_method(self, tmp_path: Path) -> None:
        """One lookup decides both (#1709): the subject check must not fall back to a lookup of its own."""
        from sova.config.models import IntegrationConfig

        subject = AsyncMock(return_value="")
        merge = AsyncMock(return_value=Verdict("MERGED", "PR #7 merged at abc"))
        resolved = AsyncMock(return_value=IntegrationConfig(merge_method="rebase"))
        result = self.run(tmp_path, subject, merge, resolved)
        assert result.exit_code == 0, result.stdout
        subject.assert_awaited_once_with(pr=7, project_dir=ANY, validate_only=False, method="rebase")
        assert merge.await_args.kwargs["cfg"].merge_method == "rebase"

    def test_a_queued_merge_validates_the_title_without_a_method(self, tmp_path: Path) -> None:
        subject = AsyncMock(return_value="")
        merge = AsyncMock(return_value=Verdict("ENQUEUED", "PR #7 enqueued"))
        resolved = AsyncMock()
        result = self.run(tmp_path, subject, merge, resolved, use_queue=True)
        assert result.exit_code == 0, result.stdout
        subject.assert_awaited_once_with(pr=7, project_dir=ANY, validate_only=True, method="")
        resolved.assert_not_awaited()
        assert merge.await_args.kwargs["use_queue"] is True

    def test_an_invalid_title_fails_the_merge(self, tmp_path: Path) -> None:
        from sova.cli.commands.pr import MERGE_SUBJECT_INVALID_TITLE

        merge = AsyncMock()
        result = self.run(tmp_path, AsyncMock(side_effect=typer.Exit(code=MERGE_SUBJECT_INVALID_TITLE)), merge)
        assert "MERGE_FAILED: title invalid" in result.stdout
        assert result.exit_code == 52
        merge.assert_not_awaited()

    def test_an_unchecked_title_fails_the_merge(self, tmp_path: Path) -> None:
        result = self.run(tmp_path, AsyncMock(side_effect=typer.Exit(code=1)))
        assert "MERGE_FAILED: the title could not be checked" in result.stdout
        assert result.exit_code == 52


def _git_answers(answers: dict[tuple[str, ...], tuple[bool, str]]) -> AsyncMock:
    """A `_git` stand-in: the first key that prefixes the call's args answers; anything else succeeds empty."""

    async def fake(_root: Path, *args: str) -> tuple[bool, str]:
        for key, answer in answers.items():
            if args[: len(key)] == key:
                return answer
        return True, ""

    return AsyncMock(side_effect=fake)


class TestPostMergeActions:
    DATA = {
        "baseRefName": "main",
        "headRefName": "feat/x",
        "headRefOid": "sha",
        "isCrossRepository": False,
        "mergeCommit": {"oid": "m1"},
    }

    def actions(self, tmp_path: Path, **config: object) -> cli._PostMerge:
        return cli._PostMerge(7, _ctx(tmp_path, **config), dict(self.DATA))

    async def test_a_failed_sync_names_the_git_command(self, tmp_path: Path) -> None:
        with patch.object(cli, "_git", _git_answers({("pull",): (False, "diverged")})):
            lines = await self.actions(tmp_path).sync()
        assert lines == ["FAILED sync main: git pull --ff-only origin main: diverged"]

    async def test_no_worktree_on_the_branch(self, tmp_path: Path) -> None:
        with patch.object(cli, "_git", _git_answers({("worktree", "list"): (True, f"worktree {tmp_path}\n")})):
            assert await self.actions(tmp_path).worktrees() == ["OK worktrees: none on feat/x"]

    async def test_an_unreadable_worktree_list_raises(self, tmp_path: Path) -> None:
        with (
            patch.object(cli, "_git", _git_answers({("worktree", "list"): (False, "fatal")})),
            pytest.raises(RuntimeError, match="git worktree list failed: fatal"),
        ):
            await cli._branch_worktrees(tmp_path, "feat/x")

    async def test_a_gone_local_branch(self, tmp_path: Path) -> None:
        with patch.object(cli, "_git", _git_answers({("show-ref",): (False, "")})):
            assert await self.actions(tmp_path).local_branch() == ["OK local branch: feat/x is already gone"]

    async def test_a_squash_merged_branch_is_force_deleted_on_an_empty_diff(self, tmp_path: Path) -> None:
        git = _git_answers(
            {
                ("rev-parse",): (True, "tip1"),
                ("merge-base",): (False, ""),
                ("diff", "--quiet", "origin/main"): (False, ""),
            }
        )
        with patch.object(cli, "_git", git):
            assert await self.actions(tmp_path).local_branch() == ["OK local branch deleted: feat/x"]
        calls = [call.args[1:] for call in git.await_args_list]
        assert ("diff", "--quiet", "m1", "tip1") in calls
        # The delete names the commit the check read, so a branch moved in between is kept by git itself.
        assert ("update-ref", "-d", "refs/heads/feat/x", "tip1") in calls

    async def test_a_failed_force_delete_is_reported(self, tmp_path: Path) -> None:
        git = _git_answers({("update-ref", "-d"): (False, "ref moved")})
        with patch.object(cli, "_git", git):
            assert await self.actions(tmp_path).local_branch() == ["FAILED local branch feat/x: ref moved"]

    async def test_a_branch_checked_out_in_a_worktree_is_kept(self, tmp_path: Path) -> None:
        listing = f"worktree {tmp_path}\nbranch refs/heads/feat/x\n"
        git = _git_answers({("rev-parse",): (True, "tip1"), ("worktree", "list"): (True, listing)})
        with patch.object(cli, "_git", git):
            lines = await self.actions(tmp_path).local_branch()
        assert lines == ["KEPT local branch feat/x: it is checked out in a worktree"]
        assert "update-ref" not in [call.args[1] for call in git.await_args_list]

    async def test_an_unresolvable_branch_tip_is_a_failure(self, tmp_path: Path) -> None:
        git = _git_answers({("rev-parse",): (False, "bad ref")})
        with patch.object(cli, "_git", git):
            assert await self.actions(tmp_path).local_branch() == ["FAILED local branch feat/x: bad ref"]

    async def test_a_branch_that_differs_is_kept(self, tmp_path: Path) -> None:
        git = _git_answers({("merge-base",): (False, ""), ("diff",): (False, "")})
        with patch.object(cli, "_git", git):
            lines = await self.actions(tmp_path).local_branch()
        assert lines == ["KEPT local branch feat/x: its tip is not in origin/main or the merge commit"]
        assert "update-ref" not in [call.args[1] for call in git.await_args_list]

    async def test_a_fork_pr_touches_no_local_checkout(self, tmp_path: Path) -> None:
        actions = cli._PostMerge(7, _ctx(tmp_path), {**self.DATA, "isCrossRepository": True})
        git = _git_answers({})
        with patch.object(cli, "_git", git):
            assert (await actions.local_branch())[0].startswith("SKIPPED local branch: fork PR")
            assert (await actions.worktrees())[0].startswith("SKIPPED worktrees: fork PR")
        git.assert_not_awaited()

    async def test_a_worktree_with_an_active_agent_is_kept(self, tmp_path: Path) -> None:
        listing = f"worktree {tmp_path}\n\nworktree {tmp_path}/wt\nbranch refs/heads/feat/x\n"
        git = _git_answers({("worktree", "list"): (True, listing)})
        with (
            patch.object(cli, "_git", git),
            patch("sova.git.worktree.check_worktree_active_agent", AsyncMock(return_value=4242)),
        ):
            lines = await self.actions(tmp_path).worktrees()
        assert lines == [f"KEPT worktree {tmp_path}/wt: an agent (pid 4242) is running in it"]
        assert ("worktree", "remove", f"{tmp_path}/wt") not in [call.args[1:] for call in git.await_args_list]

    async def test_a_worktree_that_cannot_be_verified_is_kept(self, tmp_path: Path) -> None:
        listing = f"worktree {tmp_path}\n\nworktree {tmp_path}/wt\nbranch refs/heads/feat/x\n"
        with (
            patch.object(cli, "_git", _git_answers({("worktree", "list"): (True, listing)})),
            patch("sova.git.worktree.check_worktree_active_agent", AsyncMock(side_effect=RuntimeError("no db"))),
        ):
            lines = await self.actions(tmp_path).worktrees()
        assert lines == [f"KEPT worktree {tmp_path}/wt: no db"]

    async def test_a_remote_branch_that_moved_is_kept(self, tmp_path: Path) -> None:
        listed = ShellResult(0, "other\trefs/heads/feat/x", "")
        git = _git_answers({})
        with patch("sova.utils.shell.run", AsyncMock(return_value=listed)), patch.object(cli, "_git", git):
            lines = await self.actions(tmp_path).remote_branch()
        assert lines == ["KEPT remote branch feat/x: it is at other, not the merged head"]
        git.assert_not_awaited()

    async def test_the_remote_delete_leases_the_merged_head(self, tmp_path: Path) -> None:
        listed = ShellResult(0, "sha\trefs/heads/feat/x", "")
        git = _git_answers({})
        with patch("sova.utils.shell.run", AsyncMock(return_value=listed)), patch.object(cli, "_git", git):
            await self.actions(tmp_path).remote_branch()
        assert git.await_args.args[1:] == (
            "push",
            "origin",
            "--force-with-lease=refs/heads/feat/x:sha",
            "--delete",
            "feat/x",
        )

    async def test_the_remote_branch_is_kept_when_delete_branch_is_off(self, tmp_path: Path) -> None:
        lines = await self.actions(tmp_path, delete_branch=False).remote_branch()
        assert lines == ["SKIPPED remote branch: integration.delete_branch is false"]

    @pytest.mark.parametrize(
        ("listed", "push", "expected"),
        [
            (ShellResult(2, "", ""), (True, ""), "OK remote branch: feat/x is already gone"),
            (ShellResult(128, "", "no route\n"), (True, ""), "FAILED remote branch feat/x: no route"),
            (ShellResult(0, "sha\trefs/heads/feat/x", ""), (False, "denied"), "FAILED remote branch feat/x: denied"),
        ],
    )
    async def test_remote_branch_outcomes(
        self, tmp_path: Path, listed: ShellResult, push: tuple[bool, str], expected: str
    ) -> None:
        with (
            patch("sova.utils.shell.run", AsyncMock(return_value=listed)),
            patch.object(cli, "_git", _git_answers({("push",): push})),
        ):
            assert await self.actions(tmp_path).remote_branch() == [expected]

    async def test_a_non_github_project_skips_the_linked_issues(self, tmp_path: Path) -> None:
        lines = await self.actions(tmp_path, source="jira").issues()
        assert lines[0].startswith("SKIPPED linked issues: not a GitHub project")

    async def test_an_unreadable_stash_list_fails(self, tmp_path: Path) -> None:
        with patch.object(cli, "_git", _git_answers({("stash",): (False, "broken")})):
            assert await self.actions(tmp_path).stashes() == ["FAILED stashes: broken"]

    async def test_a_stash_named_for_the_branch_is_kept(self, tmp_path: Path) -> None:
        listing = "stash@{0}: On feat/x: wip\nstash@{1}: On main: other"
        with patch.object(cli, "_git", _git_answers({("stash",): (True, listing)})):
            lines = await self.actions(tmp_path).stashes()
        assert lines == ["KEPT stash (drop only after a person confirms): stash@{0}: On feat/x: wip"]

    async def test_cleanup_errors_are_failures(self, tmp_path: Path) -> None:
        gc = GCResult(errors=["locked"])
        with patch("sova.git.worktree.cleanup_by_issue_state", AsyncMock(return_value=gc)):
            lines = await self.actions(tmp_path).cleanup()
        assert lines[-1] == "FAILED cleanup --all: locked"
        assert lines[0] == "OK cleanup --all: removed 0 worktree(s) and 0 branch(es) of closed issues"

    async def test_a_raising_action_fails_and_the_rest_still_run(self, tmp_path: Path) -> None:
        actions = self.actions(tmp_path)
        ok = AsyncMock(return_value=["OK fine"])
        for name in ("worktrees", "local_branch", "remote_branch", "issues", "stashes", "cleanup"):
            setattr(actions, name, ok)
        actions.sync = AsyncMock(side_effect=RuntimeError("boom"))
        assert await actions.run() is False
        assert ok.await_count == 6


class TestPhaseHelpers:
    def test_a_verdict_without_detail_is_the_bare_token(self) -> None:
        assert Verdict("MERGEABLE").line == "MERGEABLE"

    def test_exit_code_reads_the_table(self) -> None:
        assert pr_phases.exit_code("merge", "HEAD_CHANGED") == 50

    async def test_a_failed_git_call_is_an_error(self) -> None:
        with (
            patch.object(pr_phases, "run", AsyncMock(return_value=ShellResult(128, "", "not a repo\n"))),
            pytest.raises(PhaseError, match="git config user.email failed: not a repo"),
        ):
            await pr_phases._git(Path("."), "config", "user.email")

    async def test_gh_returns_the_shell_result(self) -> None:
        with patch.object(required_checks, "run", AsyncMock(return_value=ShellResult(1, "out", "err"))):
            assert await required_checks.run_gh("pr", "view", env=None) == (False, "out", "err")

    def test_json_documents_skips_whitespace_between_pages(self) -> None:
        assert required_checks.json_documents("[1]\n\n  [2] ") == [[1], [2]]

    @pytest.mark.parametrize("out", ["not json", "[1, 2]"])
    async def test_an_unparseable_pr_view_is_an_error(self, out: str) -> None:
        with (
            patch.object(required_checks, "run_gh", AsyncMock(return_value=(True, out, ""))),
            pytest.raises(PhaseError, match="Unable to parse PR #7"),
        ):
            await required_checks.pr_view(7, "state", repo="o/r", env=None)

    async def test_required_names_with_no_required_checks_are_empty(self) -> None:
        answer = (False, "", "no required checks reported on the 'feat/x' branch")
        with patch.object(required_checks, "run_gh", AsyncMock(return_value=answer)):
            assert await required_checks._gh_required_names(7, repo="o/r", env=None) == []

    async def test_unparseable_required_names_are_an_error(self) -> None:
        with (
            patch.object(required_checks, "run_gh", AsyncMock(return_value=(False, "{oops", "HTTP 502"))),
            pytest.raises(PhaseError, match="HTTP 502"),
        ):
            await required_checks._gh_required_names(7, repo="o/r", env=None)

    async def test_unparseable_workflow_runs_are_an_error(self) -> None:
        with (
            patch.object(required_checks, "run_gh", AsyncMock(return_value=(True, "{oops", ""))),
            pytest.raises(PhaseError, match="Unable to list the workflow runs of abc: unexpected output"),
        ):
            await required_checks.head_runs("abc", repo="o/r", env=None)

    async def test_wait_ci_without_a_head_is_an_error(self) -> None:
        view = AsyncMock(return_value={"headRefOid": "", "baseRefName": "main"})
        with patch.object(pr_phases, "pr_view", view), pytest.raises(PhaseError, match="head and base"):
            await pr_phases.wait_ci(7, repo="o/r", env=None)

    async def test_failed_checks_keeps_failures_and_cancels(self) -> None:
        checks = [
            _check(CheckConclusion.SUCCESS, "ok"),
            _check(CheckConclusion.FAILURE, "bad"),
            _check(CheckConclusion.CANCELLED, "gone"),
        ]
        with (
            patch.object(pr_phases, "pr_view", AsyncMock(return_value={"headRefOid": "abc"})),
            patch.object(pr_phases, "get_ci_checks_for_sha", AsyncMock(return_value=checks)),
        ):
            failed = await pr_phases.failed_checks(7, repo="o/r", env=None)
        assert [c.name for c in failed] == ["bad", "gone"]

    async def test_failed_checks_with_unreadable_checks_is_an_error(self) -> None:
        with (
            patch.object(pr_phases, "pr_view", AsyncMock(return_value={"headRefOid": "abc"})),
            patch.object(pr_phases, "get_ci_checks_for_sha", AsyncMock(return_value=None)),
            pytest.raises(PhaseError, match="checks of PR #7"),
        ):
            await pr_phases.failed_checks(7, repo="o/r", env=None)

    async def test_an_unexpected_mergeable_value_is_an_error(self) -> None:
        view = AsyncMock(return_value={"state": "OPEN", "mergeable": "SURPRISE"})
        with patch.object(pr_phases, "pr_view", view), pytest.raises(PhaseError, match="SURPRISE"):
            await pr_phases.mergeability(7, repo="o/r", env=None)
