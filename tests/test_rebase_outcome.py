"""The Work card's line for a finished rebase: why it failed, from its cause, and the action that fixes it."""

from __future__ import annotations

import pytest

from sova.dashboard.services.rebase_outcome import _FAILURES, describe_rebase_crash, describe_rebase_result
from sova.git.rebase import RebaseFailure
from sova.supervisor.rebase import AutoRebaseFailure

_SECRET = "fatal: could not read Username for 'https://github.com': token=ghp_secret"


def _failed(cause: str, **extra: object) -> dict:
    return {"status": "failed", "pr_number": 77, "error": _SECRET, "cause": cause, **extra}


class TestEveryCauseIsExplained:
    @pytest.mark.parametrize("cause", [*RebaseFailure, *AutoRebaseFailure])
    def test_each_cause_has_its_own_explanation(self, cause: str) -> None:
        """A new cause value must get an entry: the unexpected fallback would hide what actually went wrong."""
        assert cause in _FAILURES

        outcome = describe_rebase_result(_failed(cause), issue_number=42)

        assert outcome.ok is False
        assert outcome.message.startswith("Rebase failed: ")


class TestFixActions:
    @pytest.mark.parametrize(
        "cause",
        [RebaseFailure.CONFLICTS, RebaseFailure.COMMIT_CAP, RebaseFailure.GIT, AutoRebaseFailure.CHECKS],
    )
    def test_what_an_auto_rebase_cannot_get_past_is_fixed_by_address_pr(self, cause: str) -> None:
        outcome = describe_rebase_result(_failed(cause), issue_number=42)

        assert outcome.fix is not None
        assert (outcome.fix["label"], outcome.fix["handler"]) == ("Address PR", "run_command")
        assert outcome.fix["handler_args"] == {"command": "address-pr", "pr": 77, "issue": "42"}

    @pytest.mark.parametrize(
        ("result", "handler", "args"),
        [
            (_failed(RebaseFailure.CONFLICTS), "run_command", {"command": "address-pr", "pr": 77}),
            (_failed(RebaseFailure.FETCH), "trigger_rebase", {"pr": 77}),
            # The lookup itself failed, so the result names no PR: the card's own number keeps the retry usable.
            ({**_failed(AutoRebaseFailure.PR_LOOKUP), "pr_number": None}, "trigger_rebase", {"pr": 77}),
        ],
    )
    def test_the_fix_of_a_pr_with_no_issue_names_the_pr(self, result: dict, handler: str, args: dict) -> None:
        outcome = describe_rebase_result(result, issue_number=None, pr_number=77)

        assert outcome.fix is not None
        assert (outcome.fix["handler"], outcome.fix["handler_args"]) == (handler, args)

    def test_a_crash_on_a_pr_with_no_issue_offers_a_retry_of_that_pr(self) -> None:
        outcome = describe_rebase_crash(None, pr_number=77)

        assert outcome.fix is not None
        assert outcome.fix["handler_args"] == {"pr": 77}

    def test_a_rebase_that_could_not_be_undone_names_the_ref_that_keeps_the_work(self) -> None:
        """It is not in the stash: the worktree may have been clean, or the stash itself failed."""
        ref = "refs/sova/snapshot/0123456789abcdef"

        outcome = describe_rebase_result(_failed(RebaseFailure.UNRESTORED, recovery_ref=ref), issue_number=42)

        assert outcome.fix is None
        assert f"git reset --hard {ref}, git reset {ref}~1" in outcome.message
        assert "git stash" not in outcome.message


class TestMessages:
    def test_a_branch_name_is_quoted_in_the_recovery_command(self) -> None:
        outcome = describe_rebase_result(
            _failed(RebaseFailure.UNRESTORED, recovery_ref="refs/sova/snapshot/abc", recovery_branch="feat/$HOME"),
            issue_number=42,
        )

        assert "git symbolic-ref HEAD 'refs/heads/feat/$HOME'" in outcome.message

    def test_a_long_file_list_is_counted(self) -> None:
        files = [f"f{i}.py" for i in range(5)]
        outcome = describe_rebase_result(_failed(RebaseFailure.CONFLICTS, unresolved_files=files), issue_number=42)

        assert "f0.py, f1.py, f2.py (and 2 more)" in outcome.message
        assert "f3.py" not in outcome.message

    def test_success_and_skip(self) -> None:
        assert describe_rebase_result({"status": "success"}, issue_number=42).message == "Rebased"
        skipped = describe_rebase_result({"status": "skipped", "reason": "Branch HEAD changed"}, issue_number=42)
        assert (skipped.ok, skipped.message, skipped.fix) == (True, "Rebase skipped: Branch HEAD changed", None)
