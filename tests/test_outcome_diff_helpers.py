"""Direct tests of the diff-guard helpers extracted into sova/runs/outcome.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from sova.core.pr_diff_guard import PinDowngrade
from sova.runs import outcome


def _agent(pr_number: int | None) -> MagicMock:
    agent = MagicMock()
    agent.pr_number = pr_number
    agent.project_dir = Path("/proj")
    return agent


def _pin(file: str, package: str) -> PinDowngrade:
    return PinDowngrade(file=file, package=package, from_version="2.0", to_version="1.0")


class TestResolveDiffRefs:
    async def test_no_pr_number_diffs_head_against_the_configured_base_without_a_read(self) -> None:
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock) as fetch:
            result = await outcome._resolve_diff_refs(_agent(None), "/repo", "main", "address-pr")

        assert result == ("HEAD", "main")
        fetch.assert_not_awaited()

    async def test_pr_fields_name_the_branches(self) -> None:
        with patch(
            "sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=("feat/x\trelease", False)
        ) as fetch:
            result = await outcome._resolve_diff_refs(_agent(7), "/repo", "main", "address-pr")

        assert result == ("feat/x", "release")
        fetch.assert_awaited_once()

    async def test_a_blank_column_falls_back_to_head_or_the_configured_base(self) -> None:
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=("\t", False)):
            result = await outcome._resolve_diff_refs(_agent(7), "/repo", "main", "address-pr")

        assert result == ("HEAD", "main")

    async def test_an_empty_read_without_a_network_failure_falls_back(self) -> None:
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(None, False)):
            result = await outcome._resolve_diff_refs(_agent(7), "/repo", "main", "address-pr")

        assert result == ("HEAD", "main")

    async def test_a_network_blocked_read_is_an_unverified_outcome(self) -> None:
        with patch("sova.runs.gh_reads._fetch_pr_fields", new_callable=AsyncMock, return_value=(None, True)):
            result = await outcome._resolve_diff_refs(_agent(7), "/repo", "main", "address-pr")

        assert isinstance(result, outcome.OutcomeValidation)
        assert result.network_blocked is True
        assert "PR #7" in (result.failure_reason or "")


class TestIntroducedPinDowngrades:
    @staticmethod
    def _check(*results: tuple[list[PinDowngrade], bool]) -> AsyncMock:
        return AsyncMock(side_effect=list(results))

    async def test_a_downgrade_the_pre_run_span_already_had_is_not_introduced(self) -> None:
        old, new = _pin("requirements.txt", "requests"), _pin("pyproject.toml", "httpx")
        check = self._check(([old], False), ([old, new], False))
        with patch("sova.core.pr_diff_guard.check_pin_downgrades", check):
            result = await outcome._introduced_pin_downgrades("/repo", ("a", "b"), ("a", "c"), "address-pr")

        assert result == [new]

    async def test_the_same_package_in_another_file_is_still_introduced(self) -> None:
        old, other_file = _pin("requirements.txt", "requests"), _pin("pyproject.toml", "requests")
        check = self._check(([old], False), ([old, other_file], False))
        with patch("sova.core.pr_diff_guard.check_pin_downgrades", check):
            result = await outcome._introduced_pin_downgrades("/repo", ("a", "b"), ("a", "c"), "address-pr")

        assert result == [other_file]

    async def test_an_inconclusive_diff_on_either_side_is_unverified(self) -> None:
        for pre, post in ((True, False), (False, True)):
            check = self._check(([], pre), ([], post))
            with patch("sova.core.pr_diff_guard.check_pin_downgrades", check):
                result = await outcome._introduced_pin_downgrades("/repo", ("a", "b"), ("a", "c"), "address-pr")

            assert isinstance(result, outcome.OutcomeValidation)
            assert result.network_blocked is True
