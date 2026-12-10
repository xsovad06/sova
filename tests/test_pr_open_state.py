"""Tests for the three-valued PR open check and every site that carries a PR number forward (#1281)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.dashboard.services.work_item_service import _build_task_item, _safe_prs
from sova.git import pr as pr_module
from sova.git.pr import (
    OPEN_PR_LIST_LIMIT,
    PRLookupError,
    PROpenState,
    PRStatus,
    get_pr_open_state,
    list_open_prs,
    pr_open_state_from_list,
)
from sova.utils.shell import ShellResult
from sova.work.state import WorkItemState

pytestmark = pytest.mark.usefixtures("no_launch_gh")


def _status(state: str) -> PRStatus:
    return PRStatus(number=7, state=state, mergeable="", review_decision="", url="", title="")


@pytest.fixture(autouse=True)
def _clear_open_cache() -> None:
    from sova.work import pr_state

    pr_module._pr_open_cache.clear()
    pr_state._pr_fetch_failed_until.clear()
    pr_state._confirm_backoff_until.clear()


class TestPrOpenStateFromList:
    def test_listed_pr_is_open(self) -> None:
        assert pr_open_state_from_list(7, {7, 8}) is PROpenState.OPEN

    def test_absent_pr_is_not_open(self) -> None:
        assert pr_open_state_from_list(9, {7, 8}) is PROpenState.NOT_OPEN

    def test_empty_list_from_successful_fetch_means_not_open(self) -> None:
        assert pr_open_state_from_list(7, set()) is PROpenState.NOT_OPEN

    def test_failed_fetch_is_unknown(self) -> None:
        assert pr_open_state_from_list(7, None) is PROpenState.UNKNOWN

    def test_length_alone_does_not_make_a_list_unknown(self) -> None:
        """Truncation is the fetcher's call (see TestOpenPrNumbers), not the classifier's."""
        big = set(range(1000, 1000 + OPEN_PR_LIST_LIMIT))
        assert pr_open_state_from_list(7, big) is PROpenState.NOT_OPEN


class TestGetPrOpenState:
    @pytest.mark.parametrize(
        ("gh_state", "expected"),
        [
            ("OPEN", PROpenState.OPEN),
            ("MERGED", PROpenState.NOT_OPEN),
            ("CLOSED", PROpenState.NOT_OPEN),
        ],
    )
    async def test_maps_github_state(self, gh_state: str, expected: PROpenState) -> None:
        with patch("sova.git.pr.get_pr_status", new=AsyncMock(return_value=_status(gh_state))):
            assert await get_pr_open_state(7, repo="o/r") is expected

    async def test_lookup_failure_is_unknown_and_not_cached(self) -> None:
        lookup = AsyncMock(side_effect=[RuntimeError("rate limited"), _status("OPEN")])
        with patch("sova.git.pr.get_pr_status", new=lookup):
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.UNKNOWN
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.OPEN
        assert lookup.await_count == 2

    @pytest.mark.parametrize("exc", [KeyError("number"), ValueError("bad payload"), OSError("gh missing")])
    async def test_malformed_payload_or_os_error_is_unknown(self, exc: Exception) -> None:
        with patch("sova.git.pr.get_pr_status", new=AsyncMock(side_effect=exc)):
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.UNKNOWN

    async def test_confirmed_result_is_cached(self) -> None:
        lookup = AsyncMock(return_value=_status("MERGED"))
        with patch("sova.git.pr.get_pr_status", new=lookup):
            await get_pr_open_state(7, repo="o/r")
            await get_pr_open_state(7, repo="o/r")
        assert lookup.await_count == 1

    @pytest.mark.parametrize("gh_state", ["", "DRAFTED", "unexpected"])
    async def test_missing_or_unexpected_state_is_unknown_and_not_cached(self, gh_state: str) -> None:
        lookup = AsyncMock(side_effect=[_status(gh_state), _status("MERGED")])
        with patch("sova.git.pr.get_pr_status", new=lookup):
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.UNKNOWN
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.NOT_OPEN
        assert lookup.await_count == 2

    async def test_merged_is_not_looked_up_again_after_the_short_ttl(self) -> None:
        """A merged PR is terminal: only a CLOSED one can reopen, so only it is re-checked."""
        lookup = AsyncMock(return_value=_status("MERGED"))
        with patch("sova.git.pr.get_pr_status", new=lookup), patch("sova.git.pr.time.monotonic") as clock:
            clock.return_value = 0.0
            await get_pr_open_state(7, repo="o/r")
            clock.return_value = pr_module._PR_OPEN_CACHE_TTL + 1
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.NOT_OPEN
            assert lookup.await_count == 1
            clock.return_value = pr_module._PR_MERGED_CACHE_TTL + 1
            await get_pr_open_state(7, repo="o/r")
        assert lookup.await_count == 2

    async def test_closed_is_rechecked_after_the_short_ttl(self) -> None:
        lookup = AsyncMock(return_value=_status("CLOSED"))
        with patch("sova.git.pr.get_pr_status", new=lookup), patch("sova.git.pr.time.monotonic") as clock:
            clock.return_value = 0.0
            await get_pr_open_state(7, repo="o/r")
            clock.return_value = pr_module._PR_OPEN_CACHE_TTL + 1
            await get_pr_open_state(7, repo="o/r")
        assert lookup.await_count == 2

    async def test_cache_expires_so_a_reopen_is_seen(self) -> None:
        lookup = AsyncMock(side_effect=[_status("CLOSED"), _status("OPEN")])
        with patch("sova.git.pr.get_pr_status", new=lookup), patch("sova.git.pr.time.monotonic") as clock:
            clock.return_value = 0.0
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.NOT_OPEN
            clock.return_value = pr_module._PR_OPEN_CACHE_TTL + 1
            assert await get_pr_open_state(7, repo="o/r") is PROpenState.OPEN


class TestOpenStateCacheBound:
    def test_expired_entries_are_evicted_past_the_cap(self) -> None:
        cap = pr_module._PR_OPEN_CACHE_MAX
        for n in range(cap + 1):
            pr_module._pr_open_cache[("o/r", "u", n)] = (0.0, PROpenState.NOT_OPEN)
        pr_module._evict_expired_open_states(pr_module._PR_OPEN_CACHE_TTL + 1)
        assert pr_module._pr_open_cache == {}

    def test_live_entries_are_capped_oldest_first(self) -> None:
        cap = pr_module._PR_OPEN_CACHE_MAX
        for n in range(cap + 5):
            pr_module._pr_open_cache[("o/r", "u", n)] = (1000.0 + n * 0.01, PROpenState.OPEN)
        pr_module._evict_expired_open_states(999.0)
        assert len(pr_module._pr_open_cache) == cap
        assert ("o/r", "u", 0) not in pr_module._pr_open_cache
        assert ("o/r", "u", cap + 4) in pr_module._pr_open_cache

    def test_small_cache_is_left_alone(self) -> None:
        pr_module._pr_open_cache[("o/r", "u", 1)] = (0.0, PROpenState.OPEN)
        pr_module._evict_expired_open_states(pr_module._PR_OPEN_CACHE_TTL + 1)
        assert len(pr_module._pr_open_cache) == 1


class TestListOpenPrsRaiseOnError:
    async def test_cli_failure_raises_when_asked(self) -> None:
        failed = ShellResult(returncode=1, stdout="", stderr="boom")
        with patch("sova.git.pr.run", return_value=failed), patch("sova.git.pr.resolve_gh_env", return_value={}):
            with pytest.raises(PRLookupError):
                await list_open_prs(repo="o/r", raise_on_error=True)

    async def test_bad_json_raises_when_asked(self) -> None:
        bad = ShellResult(returncode=0, stdout="not json", stderr="")
        with patch("sova.git.pr.run", return_value=bad), patch("sova.git.pr.resolve_gh_env", return_value={}):
            with pytest.raises(PRLookupError):
                await list_open_prs(repo="o/r", raise_on_error=True)


class TestListOpenPrsWithStateFailureNotCached:
    async def test_failed_fetch_is_never_cached_as_no_open_prs(self, tmp_path: Path) -> None:
        """A non-raising caller's failed fetch must not serve [] to a later raise_on_error caller."""
        from sova.work import pr_state

        async def _failing_list(*, raise_on_error: bool = False, **_kw: object) -> list[dict]:
            if raise_on_error:
                raise PRLookupError("down")
            return []

        cfg = MagicMock(github_repo="o/r", github_user="u")
        pr_state._pr_cache.clear()
        with (
            patch("sova.config.context.get_project_dir", return_value=tmp_path),
            patch("sova.work.pr_state.load_config", return_value=cfg),
            patch("sova.git.pr.list_open_prs", new=_failing_list),
        ):
            assert await pr_state.list_open_prs_with_state() == []
            with pytest.raises(PRLookupError):
                await pr_state.list_open_prs_with_state(raise_on_error=True)
        assert ("o/r", "u") not in pr_state._pr_cache


class TestListOpenPrsWithStateDefaultProjectDir:
    """sova.work never reads the dashboard's startup default itself: each dashboard caller passes it."""

    @pytest.mark.parametrize(
        ("explicit", "context", "default", "expected"),
        [
            ("explicit", "context", "default", "explicit"),
            (None, "context", "default", "context"),
            (None, None, "default", "default"),
        ],
    )
    async def test_resolves_explicit_then_context_then_default(
        self, tmp_path: Path, explicit: str | None, context: str | None, default: str, expected: str
    ) -> None:
        from sova.work import pr_state

        load = MagicMock(return_value=MagicMock(github_repo=""))
        with (
            patch("sova.config.context.get_project_dir", return_value=tmp_path / context if context else None),
            patch("sova.work.pr_state.load_config", new=load),
        ):
            await pr_state.list_open_prs_with_state(
                tmp_path / explicit if explicit else None, default_project_dir=tmp_path / default
            )
        load.assert_called_once_with(tmp_path / expected)

    async def test_without_any_project_it_falls_back_to_the_cwd(self, tmp_path: Path, monkeypatch) -> None:
        from sova.work import pr_state

        monkeypatch.chdir(tmp_path)
        load = MagicMock(return_value=MagicMock(github_repo=""))
        with (
            patch("sova.config.context.get_project_dir", return_value=None),
            patch("sova.work.pr_state.load_config", new=load),
        ):
            assert await pr_state.list_open_prs_with_state() == []
        load.assert_called_once_with(tmp_path.resolve())

    async def test_a_dashboard_caller_supplies_the_startup_default(self, tmp_path: Path) -> None:
        listing = AsyncMock(return_value=[])
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=tmp_path),
            patch("sova.work.pr_state.list_open_prs_with_state", new=listing),
        ):
            assert await _safe_prs(None) == []
        listing.assert_awaited_once()
        assert listing.call_args.kwargs["default_project_dir"] == tmp_path

    def test_callers_outside_the_dashboard_pass_their_project(self) -> None:
        """Outside the dashboard there is no startup default, so every call names its project explicitly."""
        import ast

        root = Path(__file__).resolve().parent.parent / "sova"
        bare: list[str] = []
        for path in root.rglob("*.py"):
            rel = path.relative_to(root)
            if rel.parts[0] in ("dashboard", "work"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if name != "list_open_prs_with_state":
                    continue
                first = (
                    node.args[0]
                    if node.args
                    else next((kw.value for kw in node.keywords if kw.arg == "project_dir"), None)
                )
                # A literal None (or no project at all) resolves through the contextvar or the cwd, not a project.
                if first is None or (isinstance(first, ast.Constant) and first.value is None):
                    bare.append(f"{rel}:{node.lineno}")
        assert bare == []


class TestListOpenPrsWithStateFailurePause:
    """A failed listing pauses further `gh pr list` calls briefly instead of re-firing on every poll."""

    @staticmethod
    def _patches(tmp_path: Path, listing: AsyncMock):
        cfg = MagicMock(github_repo="o/r", github_user="u")
        return (
            patch("sova.config.context.get_project_dir", return_value=tmp_path),
            patch("sova.work.pr_state.load_config", return_value=cfg),
            patch("sova.git.pr.list_open_prs", new=listing),
        )

    async def test_two_calls_after_a_failure_make_one_gh_call(self, tmp_path: Path) -> None:
        from sova.work import pr_state

        pr_state._pr_cache.clear()
        pr_state._pr_fetch_failed_until.clear()
        listing = AsyncMock(side_effect=PRLookupError("down"))
        first, second, third = self._patches(tmp_path, listing)
        with first, second, third:
            assert await pr_state.list_open_prs_with_state() == []
            with pytest.raises(PRLookupError):
                await pr_state.list_open_prs_with_state(raise_on_error=True)
            assert await pr_state.list_open_prs_with_state() == []
        assert listing.await_count == 1

    async def test_pause_ends_and_a_success_clears_it(self, tmp_path: Path) -> None:
        from sova.work import pr_state

        pr_state._pr_cache.clear()
        pr_state._pr_fetch_failed_until.clear()
        listing = AsyncMock(side_effect=[PRLookupError("down"), []])
        first, second, third = self._patches(tmp_path, listing)
        with first, second, third, patch("sova.work.pr_state.time.monotonic") as clock:
            clock.return_value = 100.0
            assert await pr_state.list_open_prs_with_state() == []
            clock.return_value = 100.0 + pr_state._PR_FETCH_FAILURE_PAUSE + 1
            assert await pr_state.list_open_prs_with_state(raise_on_error=True) == []
        assert listing.await_count == 2
        assert ("o/r", "u") not in pr_state._pr_fetch_failed_until

    async def test_invalidation_lifts_the_pause(self, tmp_path: Path) -> None:
        from sova.work import pr_state

        pr_state._pr_cache.clear()
        pr_state._pr_fetch_failed_until.clear()
        listing = AsyncMock(side_effect=[PRLookupError("down"), []])
        first, second, third = self._patches(tmp_path, listing)
        with first, second, third:
            await pr_state.list_open_prs_with_state()
            pr_state.invalidate_pr_cache("o/r")
            assert await pr_state.list_open_prs_with_state(raise_on_error=True) == []
        assert listing.await_count == 2


class TestOpenPrsEndpoint:
    async def test_failed_listing_is_an_error_not_an_empty_list(self) -> None:
        from fastapi import HTTPException

        from sova.dashboard.routers.prs import get_open_prs

        with patch(
            "sova.dashboard.routers.prs.list_open_prs_with_state",
            new=AsyncMock(side_effect=PRLookupError("down")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_open_prs()
        assert exc_info.value.status_code == 502

    async def test_success_asks_for_raised_failures(self) -> None:
        from sova.dashboard.routers.prs import get_open_prs

        listing = AsyncMock(return_value=[])
        with (
            patch("sova.dashboard.routers.prs.list_open_prs_with_state", new=listing),
            patch("sova.dashboard.routers.prs.get_default_project_dir", return_value=Path("/startup")),
        ):
            assert await get_open_prs() == {"prs": []}
        listing.assert_awaited_once_with(raise_on_error=True, default_project_dir=Path("/startup"))


class TestOpenPrNumbers:
    def test_fetched_list_gives_its_numbers(self) -> None:
        from sova.work.pr_state import known_open_pr_numbers

        assert known_open_pr_numbers([{"number": 1}, {"number": 2}], MagicMock(github_repo="o/r")) == {1, 2}

    def test_list_at_the_fetch_limit_is_none(self) -> None:
        from sova.work.pr_state import known_open_pr_numbers

        full = [{"number": n} for n in range(1000, 1000 + OPEN_PR_LIST_LIMIT)]
        assert known_open_pr_numbers(full, MagicMock(github_repo="o/r")) is None
        assert known_open_pr_numbers(full[:-1], MagicMock(github_repo="o/r")) == {pr["number"] for pr in full[:-1]}

    @pytest.mark.parametrize(
        ("prs", "cfg"),
        [(None, MagicMock(github_repo="o/r")), ([], None), ([], MagicMock(github_repo=""))],
    )
    def test_unknown_open_state_is_none(self, prs: list[dict] | None, cfg: MagicMock | None) -> None:
        from sova.work.pr_state import known_open_pr_numbers

        assert known_open_pr_numbers(prs, cfg) is None


class TestSafePrs:
    async def test_failed_fetch_is_none_not_an_empty_list(self) -> None:
        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            new=AsyncMock(side_effect=PRLookupError("down")),
        ):
            assert await _safe_prs(None) is None


class TestBuildTaskItemStalePr:
    @staticmethod
    def _task(pr_number: int | None) -> dict:
        task = {"issue": "42", "title": "t", "state": "researched", "labels": [], "priority": 2}
        task["last_run"] = {"id": 1, "status": "failed", "role": "developer", "pr_number": pr_number}
        return task

    def _build(self, pr_number: int | None, open_prs: set[int] | None) -> dict:
        return _build_task_item(self._task(pr_number), None, None, None, open_pr_numbers=open_prs)

    @staticmethod
    def _action_prs(item: dict) -> list[object]:
        actions = [item["primary_action"], *item["secondary_actions"], *item["handoff_actions"]]
        return [a["handler_args"]["pr"] for a in actions if a and "pr" in a.get("handler_args", {})]

    def test_merged_pr_is_dropped(self) -> None:
        item = self._build(100, {200})
        assert item["pr_number"] is None
        assert item["primary_action"]["handler_args"]["role"] == "developer"
        assert self._action_prs(item) == []

    def test_open_pr_is_kept(self) -> None:
        item = self._build(100, {100, 200})
        assert item["pr_number"] == 100
        assert self._action_prs(item) == [100]

    def test_empty_successful_list_drops_the_pr(self) -> None:
        assert self._build(100, set())["pr_number"] is None

    def test_failed_fetch_keeps_todays_behavior(self) -> None:
        assert self._build(100, None)["pr_number"] == 100

    def test_no_pr_number_makes_no_check(self) -> None:
        assert self._build(None, set())["pr_number"] is None

    def test_default_without_open_list_keeps_the_pr(self) -> None:
        assert _build_task_item(self._task(100), None, None, None)["pr_number"] == 100


class TestBuildTaskItemClosedPrInReview:
    @staticmethod
    def _task(**last_run: object) -> dict:
        task = {"issue": "42", "title": "t", "state": "in_review", "labels": [], "priority": 2}
        task["last_run"] = {"id": 1, "status": "done", "role": "developer", **last_run}
        return task

    @staticmethod
    def _assert_closed_pr_row(item: dict) -> None:
        assert item["state"] == WorkItemState.PR_MERGED_ISSUE_OPEN
        assert item["pr_number"] is None
        assert item["primary_action"] is None
        assert item["secondary_actions"] == []
        assert "#100" in item["matched_reason"]

    def test_list_proving_the_last_run_pr_closed_reclassifies_the_row(self) -> None:
        self._assert_closed_pr_row(_build_task_item(self._task(pr_number=100), None, None, None, open_pr_numbers={200}))

    def test_queue_provided_closed_pr_number_reclassifies_the_row(self) -> None:
        self._assert_closed_pr_row(
            _build_task_item(self._task(pr_number=None, closed_pr_number=100), None, None, None, open_pr_numbers={200})
        )

    @pytest.mark.parametrize("open_prs", [{100}, None])
    def test_open_or_unknown_pr_stays_awaiting_review(self, open_prs: set[int] | None) -> None:
        item = _build_task_item(self._task(pr_number=100), None, None, None, open_pr_numbers=open_prs)
        assert item["state"] == WorkItemState.PR_AWAITING_REVIEW
        assert item["primary_action"]["id"] == "review_pr"

    def test_no_pr_anywhere_stays_awaiting_review(self) -> None:
        item = _build_task_item(self._task(pr_number=None), None, None, None, open_pr_numbers={200})
        assert item["state"] == WorkItemState.PR_AWAITING_REVIEW

    @pytest.mark.parametrize(
        ("task_extra", "kwargs"),
        [
            ({"runs_unknown": True}, {"open_pr_numbers": {200}}),
            ({}, {"open_pr_numbers": None}),
            ({}, {"open_pr_numbers": {200}, "linked_by_open_pr": True}),
        ],
        ids=["run-history-unreadable", "open-pr-list-unknown", "pr-links-it-as-a-second-issue"],
    )
    def test_no_proof_that_no_pr_exists_stays_awaiting_review(self, task_extra: dict, kwargs: dict) -> None:
        task = {"issue": "42", "title": "t", "state": "in_review", "labels": [], "last_run": None, **task_extra}
        assert _build_task_item(task, None, None, None, **kwargs)["state"] == WorkItemState.PR_AWAITING_REVIEW

    def test_no_pr_and_no_run_needs_the_user_without_review_actions(self) -> None:
        """#1425: an in-review label no PR or run ever backed must not read as Awaiting Review."""
        task = {"issue": "42", "title": "t", "state": "in_review", "labels": [], "priority": 2, "last_run": None}
        item = _build_task_item(task, None, None, None, open_pr_numbers={200})

        assert item["state"] == WorkItemState.IN_REVIEW_NO_PR
        assert item["state_label"] == "In Review, No PR"
        assert item["primary_action"] is None
        assert item["secondary_actions"] == []
        assert "no PR exists" in item["matched_reason"]

    def test_a_running_agent_without_a_run_record_is_not_reclassified(self) -> None:
        task = {"issue": "42", "title": "t", "state": "in_review", "labels": [], "priority": 2, "last_run": None}
        item = _build_task_item(task, None, {"role": "reviewer", "pid": 1}, None, open_pr_numbers={200})
        assert item["state"] == WorkItemState.AGENT_RUNNING

    def test_spec_awaiting_approval_keeps_its_override_without_the_closed_pr_reason(self) -> None:
        task = self._task(pr_number=100, status="awaiting_approval", role="researcher")
        item = _build_task_item(task, None, None, None, open_pr_numbers={200})
        assert item["state"] == WorkItemState.SPEC_REVIEW
        assert item["matched_reason"] == ""

    def test_other_labels_are_not_reclassified(self) -> None:
        task = self._task(pr_number=100)
        task["state"] = "in_progress"
        assert _build_task_item(task, None, None, None, open_pr_numbers={200})["state"] == WorkItemState.IN_PROGRESS


class TestRecoverLastPrNumber:
    @staticmethod
    def _states(mapping: dict[int, PROpenState]) -> AsyncMock:
        async def _lookup(pr: int, **_kw: object) -> PROpenState:
            return mapping[pr]

        return AsyncMock(side_effect=_lookup)

    @staticmethod
    def _cfg(repo: str = "o/r") -> MagicMock:
        return MagicMock(github_repo=repo, github_user="u")

    async def test_older_open_pr_wins_over_newer_merged_one(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import _first_open_pr

        states = self._states({300: PROpenState.NOT_OPEN, 200: PROpenState.OPEN, 100: PROpenState.NOT_OPEN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
        ):
            assert await _first_open_pr([300, 200, 100], tmp_path) == 200

    async def test_several_open_prs_are_ambiguous_not_the_newest(self, tmp_path: Path) -> None:
        """#1666: recovery guessed the newest of two open PRs and the run edited the wrong one."""
        from sova.runs.lifecycle import AmbiguousPRError, _first_open_pr

        states = self._states({300: PROpenState.OPEN, 200: PROpenState.NOT_OPEN, 100: PROpenState.OPEN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
            pytest.raises(AmbiguousPRError) as excinfo,
        ):
            await _first_open_pr([300, 200, 100], tmp_path)
        assert excinfo.value.candidates == [300, 100]

    async def test_all_not_open_recovers_nothing(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import _first_open_pr

        states = self._states({300: PROpenState.NOT_OPEN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
        ):
            assert await _first_open_pr([300], tmp_path) is None

    async def test_unknown_falls_back_to_the_newest_unconfirmed(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import _first_open_pr

        states = self._states({300: PROpenState.UNKNOWN, 200: PROpenState.NOT_OPEN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
        ):
            assert await _first_open_pr([300, 200], tmp_path) == 300

    async def test_no_repo_makes_no_github_call(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import _first_open_pr

        lookup = AsyncMock()
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg("")),
            patch("sova.git.pr.get_pr_open_state", new=lookup),
        ):
            assert await _first_open_pr([300], tmp_path) == 300
        lookup.assert_not_awaited()

    async def test_no_repo_with_several_candidates_is_ambiguous(self, tmp_path: Path) -> None:
        """#1666: with no repo no state can be confirmed, so the newest of two is still a guess."""
        from sova.runs.lifecycle import AmbiguousPRError, _first_open_pr

        lookup = AsyncMock()
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg("")),
            patch("sova.git.pr.get_pr_open_state", new=lookup),
            pytest.raises(AmbiguousPRError) as excinfo,
        ):
            await _first_open_pr([300, 200], tmp_path)
        assert excinfo.value.candidates == [300, 200]
        lookup.assert_not_awaited()

    async def test_duplicate_candidates_are_one_pr(self, tmp_path: Path) -> None:
        """Two failed runs on the same open PR are a retry, not two PRs to choose between."""
        from sova.runs.lifecycle import _first_open_pr

        states = self._states({300: PROpenState.OPEN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
        ):
            assert await _first_open_pr([300, 300], tmp_path) == 300
        states.assert_awaited_once()

    @classmethod
    async def _first_open_pr_at_deadline(cls, tmp_path: Path, first: PROpenState, candidates: list[int]) -> int | None:
        """``_first_open_pr()`` where the newest candidate answers *first* and later lookups outlive the deadline."""
        from sova.runs import lifecycle as agent_lifecycle

        async def _lookup(pr: int, **_kw: object) -> PROpenState:
            if pr == candidates[0]:
                return first
            await asyncio.sleep(10)
            return PROpenState.OPEN

        with (
            patch("sova.runs.lifecycle.load_config", return_value=cls._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=AsyncMock(side_effect=_lookup)),
            patch.object(agent_lifecycle, "_RECOVER_PR_DEADLINE", 0.01),
        ):
            return await agent_lifecycle._first_open_pr(candidates, tmp_path)

    async def test_deadline_returns_the_last_candidate_being_looked_up(self, tmp_path: Path) -> None:
        assert await self._first_open_pr_at_deadline(tmp_path, PROpenState.NOT_OPEN, [300, 200]) == 200

    @pytest.mark.parametrize(
        ("first", "candidates", "unresolved"),
        [
            (PROpenState.NOT_OPEN, [300, 200, 100], [200, 100]),
            (PROpenState.UNKNOWN, [300, 200], [300, 200]),
            (PROpenState.OPEN, [300, 200], [300, 200]),
        ],
        ids=["two-unanswered", "unconfirmed-and-unanswered", "open-and-unanswered"],
    )
    async def test_deadline_with_another_unresolved_candidate_is_ambiguous(
        self, tmp_path: Path, first: PROpenState, candidates: list[int], unresolved: list[int]
    ) -> None:
        from sova.runs.lifecycle import AmbiguousPRError

        with pytest.raises(AmbiguousPRError) as excinfo:
            await self._first_open_pr_at_deadline(tmp_path, first, candidates)
        assert excinfo.value.candidates == unresolved

    async def test_an_open_pr_beside_an_unconfirmed_one_is_ambiguous(self, tmp_path: Path) -> None:
        """#1666: PR 100 may be open as well, so recovering PR 300 would still be a guess."""
        from sova.runs.lifecycle import AmbiguousPRError, _first_open_pr

        states = self._states({300: PROpenState.OPEN, 200: PROpenState.NOT_OPEN, 100: PROpenState.UNKNOWN})
        with (
            patch("sova.runs.lifecycle.load_config", return_value=self._cfg()),
            patch("sova.git.pr.get_pr_open_state", new=states),
            pytest.raises(AmbiguousPRError) as excinfo,
        ):
            await _first_open_pr([300, 200, 100], tmp_path)
        assert excinfo.value.candidates == [300, 100]

    async def test_unreadable_config_keeps_a_lone_candidate(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import _first_open_pr

        with patch("sova.runs.lifecycle.load_config", side_effect=ValueError("bad config")):
            assert await _first_open_pr([300], tmp_path) == 300

    async def test_unreadable_config_with_several_candidates_is_ambiguous(self, tmp_path: Path) -> None:
        from sova.runs.lifecycle import AmbiguousPRError, _first_open_pr

        with (
            patch("sova.runs.lifecycle.load_config", side_effect=ValueError("bad config")),
            pytest.raises(AmbiguousPRError) as excinfo,
        ):
            await _first_open_pr([300, 200], tmp_path)
        assert excinfo.value.candidates == [300, 200]


class TestDeveloperStartPrNumber:
    """A developer start with a caller-supplied PR (a Rerun button on an old run row) drops it once it is closed."""

    @staticmethod
    async def _pr_for_start(
        tmp_path: Path, requested: int | None, state: PROpenState, *, resuming: bool = False
    ) -> tuple[int | None, AsyncMock]:
        from sova.runs.lifecycle import _developer_pr_number

        recover = AsyncMock(return_value=500)
        with (
            patch(
                "sova.runs.lifecycle.load_config",
                return_value=MagicMock(github_repo="o/r", github_user="u"),
            ),
            patch("sova.git.pr.get_pr_open_state", new=AsyncMock(return_value=state)),
            patch("sova.runs.lifecycle._recover_last_pr_number", new=recover),
        ):
            return await _developer_pr_number("42", requested, tmp_path, resuming=resuming), recover

    async def test_merged_requested_pr_is_dropped_for_a_recovered_open_one(self, tmp_path: Path) -> None:
        pr, recover = await self._pr_for_start(tmp_path, 88, PROpenState.NOT_OPEN)
        assert pr == 500
        recover.assert_awaited_once_with("42", tmp_path)

    @pytest.mark.parametrize("state", [PROpenState.OPEN, PROpenState.UNKNOWN])
    async def test_open_or_unconfirmed_requested_pr_is_kept(self, tmp_path: Path, state: PROpenState) -> None:
        pr, recover = await self._pr_for_start(tmp_path, 88, state)
        assert pr == 88
        recover.assert_not_awaited()

    async def test_resumed_run_with_a_merged_pr_recovers_no_other_pr(self, tmp_path: Path) -> None:
        pr, recover = await self._pr_for_start(tmp_path, 88, PROpenState.NOT_OPEN, resuming=True)
        assert pr is None
        recover.assert_not_awaited()

    @pytest.mark.parametrize("state", [PROpenState.OPEN, PROpenState.UNKNOWN])
    async def test_resumed_run_keeps_an_open_or_unconfirmed_pr(self, tmp_path: Path, state: PROpenState) -> None:
        pr, recover = await self._pr_for_start(tmp_path, 88, state, resuming=True)
        assert pr == 88
        recover.assert_not_awaited()

    async def test_no_requested_pr_recovers_one(self, tmp_path: Path) -> None:
        pr, recover = await self._pr_for_start(tmp_path, None, PROpenState.OPEN)
        assert pr == 500
        recover.assert_awaited_once()

    async def test_start_agent_applies_it_to_developer_runs_only(self, tmp_path: Path) -> None:
        from sova.runs import lifecycle as agent_lifecycle

        pick = AsyncMock(return_value=None)
        recover = AsyncMock(return_value=None)
        with (
            patch.object(agent_lifecycle, "_developer_pr_number", new=pick),
            patch.object(agent_lifecycle, "_recover_last_pr_number", new=recover),
            patch.object(agent_lifecycle, "get_project_agents", return_value=MagicMock(project_dir=tmp_path)),
            patch.object(
                agent_lifecycle,
                "fetch_launch_task",
                AsyncMock(return_value=Task("42", "Review", state=TaskState.IN_REVIEW)),
            ),
            patch.object(agent_lifecycle, "check_memory_pressure", side_effect=RuntimeError("stop here")),
        ):
            for role in ("developer", None, "reviewer"):
                with pytest.raises(RuntimeError, match="stop here"):
                    await agent_lifecycle.start_agent("42", role=role, pr_number=88)
            # An unspecified role leaves a supplied PR alone but still recovers a missing one.
            with pytest.raises(RuntimeError, match="stop here"):
                await agent_lifecycle.start_agent("42", role=None)
        assert [c.args for c in pick.await_args_list] == [("42", 88, tmp_path)]
        recover.assert_awaited_once_with("42", tmp_path)

    @pytest.mark.parametrize("role", ["developer", None])
    async def test_start_agent_refuses_ambiguous_recovery_before_the_spawn(
        self, project_agents: Any, fake_gh: Any, monkeypatch: pytest.MonkeyPatch, role: str | None
    ) -> None:
        """Two failed developer runs on #42 name PRs 100 and 300, and GitHub reports both open."""
        from sqlalchemy import func, select

        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs.lifecycle import start_agent

        project_dir = project_agents.project_dir
        await self._seed_two_open_prs(project_dir, fake_gh, monkeypatch)

        result = await start_agent("42", role=role)

        assert result["code"] == "pr_ambiguous"
        assert result["candidates"] == [300, 100]
        assert "#300, #100" in result["error"]
        assert project_agents.agents == {}
        async with await get_session(project_dir=project_dir) as session:
            assert await session.scalar(select(func.count()).select_from(TaskRun)) == 3

    @staticmethod
    async def _seed_two_open_prs(project_dir: Path, fake_gh: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Failed developer runs on #42 name PRs 100 and 300, and GitHub reports both open."""
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        monkeypatch.setenv("SOVA_GITHUB_REPO", "o/r")
        monkeypatch.setattr(
            "sova.runs.validation._fetch_launch_task",
            AsyncMock(return_value=Task("42", "Review", state=TaskState.IN_REVIEW)),
        )
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                for pr in (100, 300, 300):
                    session.add(TaskRun(issue_number="42", role="developer", status="failed", pr_number=pr))
        for pr in (300, 100):
            fake_gh.respond("pr", "view", str(pr), "number,state", stdout=f'{{"number": {pr}, "state": "OPEN"}}\n')

    @pytest.mark.parametrize("role", ["developer", None])
    async def test_start_agent_with_an_explicit_pr_starts_on_it_beside_another_open_one(
        self,
        project_agents: Any,
        fake_gh: Any,
        monkeypatch: pytest.MonkeyPatch,
        role: str | None,
    ) -> None:
        """#1666 AC1: the requested PR (CLI --pr, a rerun, or any caller forwarding a pr_number) wins over recovery."""
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs.lifecycle import start_agent
        from tests.process_fakes import add_issue_worktree

        project_dir = project_agents.project_dir
        await self._seed_two_open_prs(project_dir, fake_gh, monkeypatch)
        worktree = add_issue_worktree(project_dir, "42", "feat/pr-100")
        fake_gh.respond("pr", "view", "100", "--json headRefName", stdout='{"headRefName": "feat/pr-100"}\n')

        result = await start_agent("42", role=role, pr_number=100)

        assert "code" not in result, result
        assert result["status"] == "started", result
        assert project_agents.agents[result["run_id"]].worktree_path == worktree
        async with await get_session(project_dir=project_dir) as session:
            run = await session.get(TaskRun, result["run_id"])
        assert run is not None
        assert run.pr_number == 100

    async def test_start_agent_leaves_an_issue_worktree_on_another_prs_branch_untouched(
        self, project_agents: Any, fake_gh: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1666: ``worktrees/42`` holds PR 300's branch, so a run on PR 100 gets its own worktree."""
        from sova.runs.lifecycle import start_agent
        from tests.process_fakes import add_issue_worktree, git

        project_dir = project_agents.project_dir
        await self._seed_two_open_prs(project_dir, fake_gh, monkeypatch)
        other = add_issue_worktree(project_dir, "42", "feat/pr-300")
        head_before = git(other, "rev-parse", "HEAD")
        git(project_dir, "branch", "feat/pr-100", "feat/pr-300")
        git(project_dir, "push", "-q", "origin", "feat/pr-100")
        fake_gh.respond("pr", "view", "100", "--json headRefName", stdout='{"headRefName": "feat/pr-100"}\n')

        result = await start_agent("42", role="developer", pr_number=100)

        assert result["status"] == "started", result
        selected = project_agents.agents[result["run_id"]].worktree_path
        assert selected != other
        assert git(selected, "branch", "--show-current").strip() == "feat/pr-100"
        assert git(other, "branch", "--show-current").strip() == "feat/pr-300"
        assert git(other, "rev-parse", "HEAD") == head_before

    async def test_start_agent_resume_with_a_merged_pr_does_not_spawn_with_another_pr(self, tmp_path: Path) -> None:
        from sova.runs import lifecycle as agent_lifecycle

        class _StopLock:
            async def __aenter__(self) -> None:
                raise RuntimeError("stop here")

            async def __aexit__(self, *_exc: object) -> None:
                return None

        agents = MagicMock(project_dir=tmp_path, _lock=_StopLock(), agents={})
        recover = AsyncMock(return_value=500)
        capture = AsyncMock(return_value=None)
        with (
            patch(
                "sova.runs.lifecycle.load_config",
                return_value=MagicMock(github_repo="o/r", github_user="u"),
            ),
            patch(
                "sova.runs.validation.load_config",
                return_value=MagicMock(github_repo="o/r", github_user="u"),
            ),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value={"GH_TOKEN": "test-token"})),
            patch("sova.git.pr.get_pr_open_state", new=AsyncMock(return_value=PROpenState.NOT_OPEN)),
            patch.object(agent_lifecycle, "_recover_last_pr_number", new=recover),
            patch.object(agent_lifecycle, "get_project_agents", return_value=agents),
            patch.object(agent_lifecycle, "check_memory_pressure", return_value=(None, None)),
            patch.object(agent_lifecycle, "check_network_connectivity", return_value=(None, None)),
            patch("sova.runs.gh_reads._capture_pr_head_sha", new=capture),
            pytest.raises(RuntimeError, match="stop here"),
        ):
            await agent_lifecycle.start_agent("42", role="developer", resume_run_id=5, pr_number=88)
        recover.assert_not_awaited()
        capture.assert_not_awaited()


# The "custom" checkpoint role is not a built-in, so get_role_async() looks it up in the database; without the
# shared test DB that lookup passed only when an earlier test on the same worker had initialised a session.
@pytest.mark.usefixtures("reset_db_rows")
class TestRunKeepsStoredPrForDispatch:
    """`sova run` hands the stored PR to dispatch() untouched: only DeveloperRole resets on a closed PR."""

    @staticmethod
    async def _dispatched_ctx(
        tmp_path: Path, role_name: str | None, pr_number: int | None, checkpoint_role: str | None = None
    ) -> ExecutionContext:
        from sova.cli.commands.run import _run_workflow
        from sova.roles.base import RoleResult

        worktree = tmp_path / "wt"
        worktree.mkdir()
        checkpoint = {
            "role": checkpoint_role,
            "pr_number": 88,
            "branch_name": "feat/issue-42",
            "worktree_dir": worktree,
            "completed_steps": {"create_worktree", "validate", "push"},
        }
        role = MagicMock()
        role.name = "reviewer"
        dispatch = AsyncMock(return_value=(role, RoleResult(success=True, summary="done")))
        lookup = AsyncMock(return_value=PROpenState.NOT_OPEN)
        with (
            patch("sova.cli.commands.run.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.runs.validation.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.init_db", new=AsyncMock()),
            patch("sova.utils.logging.setup_logging"),
            patch("sova.roles.dispatcher.dispatch", new=dispatch),
            patch("sova.cli.commands.run._install_sigterm_handler"),
            patch("sova.cli.commands.run._load_checkpoint", new=AsyncMock(return_value=checkpoint)),
            patch("sova.git.pr.get_pr_open_state", new=lookup),
        ):
            await _run_workflow(
                "42", project_dir=tmp_path, role_name=role_name, force=False, resume_run_id=5, pr_number=pr_number
            )
        lookup.assert_not_awaited()
        return dispatch.await_args.args[0]

    @pytest.mark.parametrize(
        ("role_name", "checkpoint_role"),
        [(None, None), (None, "reviewer"), ("reviewer", None), (None, "custom"), ("developer", "developer")],
    )
    @pytest.mark.parametrize("pr_number", [None, 99])
    async def test_a_not_open_pr_reaches_dispatch_unchanged(
        self, tmp_path: Path, role_name: str | None, checkpoint_role: str | None, pr_number: int | None
    ) -> None:
        """No --role on an IN_REVIEW issue lets dispatch() pick the reviewer, which needs the real PR and branch."""
        ctx = await self._dispatched_ctx(tmp_path, role_name, pr_number, checkpoint_role)
        assert ctx.pr_number == (pr_number or 88)
        assert ctx.branch_name == "feat/issue-42"
        assert ctx.worktree_dir == tmp_path / "wt"
        assert ctx.completed_steps == frozenset({"create_worktree", "validate", "push"})


class TestDeveloperResumeWithClosedCheckpointPr:
    """`sova run --resume` on a checkpoint holding a merged PR reaches the development pipeline via dispatch()."""

    @pytest.mark.parametrize("role_name", ["developer", None])
    async def test_resume_runs_development_on_a_fresh_branch(self, tmp_path: Path, role_name: str | None) -> None:
        from sova.cli.commands.run import _run_workflow
        from sova.core.workflow import WorkflowResult

        worktree = tmp_path / "wt"
        worktree.mkdir()
        checkpoint = {
            "role": "developer",
            "pr_number": 88,
            "branch_name": "feat/issue-42",
            "worktree_dir": worktree,
            "completed_steps": {"create_worktree", "develop", "push", "create_pr"},
        }
        adapter = AsyncMock()
        adapter.get_state.return_value = TaskState.IN_PROGRESS
        seen: dict[str, object] = {}

        class _RecordingEngine:
            def __init__(self, steps: list, ctx: ExecutionContext) -> None:
                seen["steps"] = [step.name for step in steps]
                seen["ctx"] = ctx

            async def run(self) -> WorkflowResult:
                ctx = seen["ctx"]
                seen["at_run"] = (ctx.pr_number, ctx.branch_name, ctx.worktree_dir, ctx.completed_steps)
                return WorkflowResult(success=True, final_status="done")

        lookup = AsyncMock(return_value=PROpenState.NOT_OPEN)
        with (
            patch("sova.cli.commands.run.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.runs.validation.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.adapters.create_adapter", return_value=adapter),
            patch("sova.db.session.init_db", new=AsyncMock()),
            patch("sova.utils.logging.setup_logging"),
            patch("sova.cli.commands.run._install_sigterm_handler"),
            patch("sova.cli.commands.run._load_checkpoint", new=AsyncMock(return_value=checkpoint)),
            patch("sova.roles.developer.get_pr_open_state", new=lookup),
            patch("sova.roles.developer.WorkflowEngine", new=_RecordingEngine),
        ):
            await _run_workflow("42", project_dir=tmp_path, role_name=role_name, force=False, resume_run_id=5)

        lookup.assert_awaited_once()
        assert lookup.await_args.args == (88,)
        assert "create_worktree" in seen["steps"]
        assert "address_review" not in seen["steps"]
        assert seen["at_run"] == (None, "feat/issue-42-after-pr-88", None, frozenset())


class TestStartFreshAfterClosedPr:
    @staticmethod
    def _ctx(tmp_path: Path, **kwargs: object) -> ExecutionContext:
        return ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            pr_number=88,
            branch_name="feat/issue-42",
            worktree_dir=tmp_path,
            completed_steps=frozenset({"push"}),
            **kwargs,
        )

    def test_issue_run_gets_a_branch_the_closed_pr_never_used(self, tmp_path: Path) -> None:
        from sova.core.steps.create_worktree import start_fresh_after_closed_pr

        ctx = self._ctx(tmp_path, issue_number="42")
        start_fresh_after_closed_pr(ctx, 88)
        assert (ctx.pr_number, ctx.worktree_dir, ctx.completed_steps) == (None, None, frozenset())
        assert ctx.branch_name == "feat/issue-42-after-pr-88"

    def test_issue_less_run_uses_its_label(self, tmp_path: Path) -> None:
        from sova.core.steps.create_worktree import start_fresh_after_closed_pr

        ctx = self._ctx(tmp_path, run_label="developer 1")
        start_fresh_after_closed_pr(ctx, 7)
        assert ctx.branch_name == "feat/developer-1-after-pr-7"


class TestDeveloperRoutesOnPrState:
    @staticmethod
    def _ctx(tmp_path: Path, pr_number: int | None, repo: str = "o/r") -> ExecutionContext:
        adapter = AsyncMock()
        adapter.get_task.return_value = MagicMock(state=TaskState.IN_REVIEW)
        return ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(github_repo=repo),
            adapter=adapter,
            issue_number="42",
            role="developer",
            force=True,
            pr_number=pr_number,
        )

    @pytest.mark.parametrize(
        ("state", "address_review"),
        [(PROpenState.NOT_OPEN, False), (PROpenState.OPEN, True), (PROpenState.UNKNOWN, True)],
    )
    async def test_routing(self, tmp_path: Path, state: PROpenState, address_review: bool) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=state)),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
            patch.object(role, "_execute_development", new=AsyncMock()) as develop,
        ):
            await role.execute(ctx)

        assert address.await_count == int(address_review)
        assert develop.await_count == int(not address_review)
        assert ctx.pr_number == (88 if address_review else None)

    @pytest.mark.parametrize(("state", "address_review"), [(PROpenState.OPEN, True), (PROpenState.NOT_OPEN, False)])
    async def test_gate_3_applies_to_development_but_not_to_an_open_pr(
        self, tmp_path: Path, state: PROpenState, address_review: bool
    ) -> None:
        """A triaged issue (PR opened by /pr, or only "Part of" the issue) must not block addressing its PR.

        Regression: the dashboard's address action on PR #1391 failed in a second because
        issue #1130 was still triaged. Once the PR is closed the run starts fresh development,
        where the gate still applies.
        """
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        ctx.force = False
        ctx.adapter.get_task.return_value = MagicMock(state=TaskState.TRIAGED, labels=[])
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=state)),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
            patch.object(role, "_execute_development", new=AsyncMock()) as develop,
        ):
            result = await role.execute(ctx)

        assert address.await_count == int(address_review)
        develop.assert_not_awaited()
        if not address_review:
            assert not result.success
            assert "Gate 3" in result.error

    @pytest.mark.parametrize(
        ("state", "labels", "blocked"),
        [
            (TaskState.DONE, [], True),
            (TaskState.HUMAN_ONLY, [], True),
            (TaskState.TRIAGED, ["agent:on-hold"], True),
            (TaskState.TRIAGED, [" Agent:On-Hold "], True),
            (TaskState.TRIAGED, ["agent:triaged"], False),
            (TaskState.IN_REVIEW, [], False),
        ],
    )
    async def test_open_pr_is_not_addressed_for_an_issue_closed_off_from_agents(
        self, tmp_path: Path, state: TaskState, labels: list[str], blocked: bool
    ) -> None:
        """Gate 3 is lifted for an open PR, but a done, human-only or on-hold issue is still refused."""
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        ctx.force = False
        ctx.adapter.get_task.return_value = MagicMock(state=state, labels=labels)
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=PROpenState.OPEN)),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
        ):
            result = await role.execute(ctx)

        assert address.await_count == int(not blocked)
        if blocked:
            assert not result.success
            assert "Gate 3" in result.error

    async def test_force_addresses_an_open_pr_of_a_closed_off_issue(self, tmp_path: Path) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        ctx.adapter.get_task.return_value = MagicMock(state=TaskState.DONE, labels=[])
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=PROpenState.OPEN)),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
        ):
            await role.execute(ctx)

        address.assert_awaited_once()

    async def test_closed_pr_leaves_its_branch_and_worktree(self, tmp_path: Path) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        ctx.branch_name = "feat/issue-42"
        ctx.worktree_dir = tmp_path
        ctx.completed_steps = frozenset({"create_worktree", "push"})
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=PROpenState.NOT_OPEN)),
            patch.object(role, "_execute_development", new=AsyncMock()),
        ):
            await role.execute(ctx)

        assert ctx.branch_name == "feat/issue-42-after-pr-88"
        assert ctx.worktree_dir is None
        assert ctx.completed_steps == frozenset()

    async def test_drop_is_logged_as_a_dropped_pr_number(self, tmp_path: Path) -> None:
        import structlog

        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        with (
            structlog.testing.capture_logs() as logs,
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=PROpenState.NOT_OPEN)),
            patch.object(role, "_execute_development", new=AsyncMock()),
        ):
            await role.execute(self._ctx(tmp_path, 88))

        [entry] = [e for e in logs if e["event"] == "developer.pr_not_open"]
        assert entry["pr"] == 88
        assert "dropped" in entry["message"]
        assert "#88" in entry["message"]

    async def test_merged_pr_then_new_run_replays_the_1251_sequence(self, tmp_path: Path) -> None:
        """A later run carrying a merged PR's number runs the development pipeline on a fresh branch."""
        from sova.core.workflow import WorkflowResult
        from sova.roles.developer import DeveloperRole

        seen: dict[str, object] = {}

        class _RecordingEngine:
            def __init__(self, steps: list, ctx: ExecutionContext) -> None:
                seen["ctx"] = ctx
                seen["steps"] = [step.name for step in steps]

            async def run(self) -> WorkflowResult:
                ctx = seen["ctx"]
                seen["at_run"] = (ctx.pr_number, ctx.branch_name, ctx.worktree_dir, ctx.completed_steps)
                return WorkflowResult(success=True, final_status="done")

        role = DeveloperRole()
        ctx = self._ctx(tmp_path, 88)
        ctx.branch_name = "feat/issue-42"
        ctx.worktree_dir = tmp_path
        ctx.completed_steps = frozenset({"create_worktree", "develop", "push", "create_pr"})
        with (
            patch("sova.roles.developer.get_pr_open_state", new=AsyncMock(return_value=PROpenState.NOT_OPEN)),
            patch("sova.roles.developer.WorkflowEngine", new=_RecordingEngine),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
        ):
            result = await role.execute(ctx)

        address.assert_not_awaited()
        assert result.success
        assert "create_worktree" in seen["steps"]
        assert "address_review" not in seen["steps"]
        assert seen["at_run"] == (None, "feat/issue-42-after-pr-88", None, frozenset())

    async def test_no_pr_number_makes_no_check(self, tmp_path: Path) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        lookup = AsyncMock()
        with (
            patch("sova.roles.developer.get_pr_open_state", new=lookup),
            patch.object(role, "_execute_development", new=AsyncMock()),
        ):
            await role.execute(self._ctx(tmp_path, None))
        lookup.assert_not_awaited()

    async def test_no_repo_makes_no_check(self, tmp_path: Path) -> None:
        from sova.roles.developer import DeveloperRole

        role = DeveloperRole()
        lookup = AsyncMock()
        with (
            patch("sova.roles.developer.get_pr_open_state", new=lookup),
            patch.object(role, "_execute_address_review", new=AsyncMock()) as address,
        ):
            await role.execute(self._ctx(tmp_path, 88, repo=""))
        lookup.assert_not_awaited()
        address.assert_awaited_once()


class TestGetWorkItemsStalePr:
    """get_work_items() derives the open list from the one PR fetch it already makes."""

    @staticmethod
    async def _pr_number_for_issue(
        prs: list[dict] | None, repo: str = "o/r", lookup: PROpenState = PROpenState.NOT_OPEN
    ) -> int | None:
        from sova.dashboard.services.work_item_service import get_work_items

        task = {
            "issue": "42",
            "title": "t",
            "state": "researched",
            "labels": [],
            "priority": 2,
            "last_run": {"id": 1, "status": "failed", "role": "developer", "pr_number": 100},
        }
        cfg = MagicMock(github_repo=repo, github_user="u")
        cfg.pipeline.max_address_review_cycles = 0
        cfg.max_parallel_agents = 3
        with (
            patch(
                "sova.dashboard.services.work_item_service._fetch_all_sources",
                new=AsyncMock(return_value=([task], prs, [], {"agents": [], "completed": []})),
            ),
            patch("sova.dashboard.services.work_item_service._load_graph_or_none", new=AsyncMock(return_value=None)),
            patch("sova.dashboard.services.work_item_service.fetch_sova_verdicts", new=AsyncMock(return_value={})),
            patch("sova.runs.pool.get_project_agents", MagicMock(return_value=None)),
            patch("sova.dashboard.services.work_item_service.load_config", return_value=cfg),
            patch(
                "sova.work.pr_state.get_pr_open_state",
                new=AsyncMock(return_value=lookup),
            ),
        ):
            result = await get_work_items(project_dir=None)
        return next(i for i in result["items"] if i["issue_number"] == "42")["pr_number"]

    async def test_successful_fetch_without_the_pr_drops_it(self) -> None:
        assert await self._pr_number_for_issue([]) is None

    async def test_failed_fetch_keeps_the_pr(self) -> None:
        assert await self._pr_number_for_issue(None) == 100

    async def test_unconfigured_repo_keeps_the_pr(self) -> None:
        assert await self._pr_number_for_issue([], repo="") == 100

    async def test_pr_missing_from_a_stale_cached_list_is_confirmed_open(self) -> None:
        """A PR opened after the cached list was built is kept once a direct lookup says it is open."""
        assert await self._pr_number_for_issue([], lookup=PROpenState.OPEN) == 100

    async def test_lookup_outage_keeps_the_pr(self) -> None:
        assert await self._pr_number_for_issue([], lookup=PROpenState.UNKNOWN) == 100

    async def test_lookup_confirming_closed_drops_the_pr(self) -> None:
        assert await self._pr_number_for_issue([], lookup=PROpenState.NOT_OPEN) is None


class TestConfirmOpenPrNumbers:
    """The per-row lookup is limited to PRs the cached open list cannot settle."""

    @staticmethod
    async def _confirm(open_numbers: set[int] | None, candidates: list[int], lookup: AsyncMock) -> set[int] | None:
        from sova.work.pr_state import confirm_open_pr_numbers

        cfg = MagicMock(github_repo="o/r", github_user="u")
        with patch("sova.work.pr_state.get_pr_open_state", new=lookup):
            return await confirm_open_pr_numbers(open_numbers, candidates, cfg)

    async def test_pr_below_the_newest_listed_needs_no_lookup(self) -> None:
        lookup = AsyncMock(return_value=PROpenState.NOT_OPEN)
        result = await self._confirm({500}, [100, 200, 300], lookup)
        assert result == {500}
        lookup.assert_not_awaited()

    async def test_pr_above_the_newest_listed_is_looked_up(self) -> None:
        lookup = AsyncMock(return_value=PROpenState.OPEN)
        assert await self._confirm({500}, [100, 501], lookup) == {500, 501}
        lookup.assert_awaited_once()

    async def test_unknown_lookup_backs_off_instead_of_retrying_every_poll(self) -> None:
        lookup = AsyncMock(return_value=PROpenState.UNKNOWN)
        candidates = [601, 602]
        assert await self._confirm({500}, candidates, lookup) == {500, 601, 602}
        assert lookup.await_count == 2
        assert await self._confirm({500}, candidates, lookup) == {500, 601, 602}
        assert lookup.await_count == 2

    async def test_lookups_are_bounded(self) -> None:
        from sova.work.pr_state import _CONFIRM_CONCURRENCY

        running = peak = 0

        async def lookup(*_args: object, **_kwargs: object) -> PROpenState:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0)
            running -= 1
            return PROpenState.NOT_OPEN

        await self._confirm(set(), list(range(1, 21)), AsyncMock(side_effect=lookup))
        assert 0 < peak <= _CONFIRM_CONCURRENCY

    async def test_confirmed_candidates_do_not_make_a_short_list_unknown(self) -> None:
        """99 fetched PRs plus 2 confirmed last-run PRs must still drop a PR that is not open."""
        from sova.work.pr_state import known_open_pr_numbers

        fetched = [{"number": n} for n in range(1000, 1000 + OPEN_PR_LIST_LIMIT - 1)]
        cfg = MagicMock(github_repo="o/r", github_user="u")
        open_numbers = known_open_pr_numbers(fetched, cfg)
        lookup = AsyncMock(return_value=PROpenState.OPEN)
        merged = await self._confirm(open_numbers, [2000, 2001], lookup)
        assert merged is not None and len(merged) >= OPEN_PR_LIST_LIMIT
        assert pr_open_state_from_list(5, merged) is PROpenState.NOT_OPEN

    async def test_truncated_list_makes_no_lookups(self) -> None:
        from sova.work.pr_state import known_open_pr_numbers

        full = [{"number": n} for n in range(1000, 1000 + OPEN_PR_LIST_LIMIT)]
        lookup = AsyncMock()
        open_numbers = known_open_pr_numbers(full, MagicMock(github_repo="o/r"))
        assert await self._confirm(open_numbers, [2000], lookup) is None
        lookup.assert_not_awaited()


@pytest.mark.usefixtures("reset_db_rows")
class TestQueueLastRunPrNumber:
    """The queue's ``last_run.pr_number`` never falls back to a PR the open list proves is not open."""

    @staticmethod
    async def _seed(*runs: tuple[str, int | None]) -> None:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        session = await get_session()
        async with session.begin():
            for role, pr in runs:
                session.add(TaskRun(issue_number="42", role=role, status="done", pr_number=pr))

    @staticmethod
    def _one_queued_issue() -> object:
        from sova.adapters.base import Task
        from sova.dashboard.services import queue_service

        task = Task(id="42", title="t", state=TaskState.IN_PROGRESS)
        return patch.object(queue_service, "_get_actionable_tasks", new=AsyncMock(return_value=[task]))

    async def _queue_last_run(
        self, open_prs: list[dict] | None, *, repo: str = "o/r", lookup: PROpenState = PROpenState.NOT_OPEN
    ) -> dict:
        from sova.dashboard.services import queue_service

        async def _fetched() -> list[dict] | None:
            return open_prs

        with (
            self._one_queued_issue(),
            patch(
                "sova.dashboard.services.queue_service.load_config",
                return_value=ProjectConfig(github_repo=repo, github_user="u"),
            ),
            patch("sova.work.pr_state.get_pr_open_state", new=AsyncMock(return_value=lookup)),
        ):
            queue = await queue_service.get_priority_queue(None, open_prs=asyncio.ensure_future(_fetched()))
        return queue[0]["last_run"]

    async def _queue_pr(self, open_prs: list[dict] | None, **kwargs: Any) -> int | None:
        return (await self._queue_last_run(open_prs, **kwargs))["pr_number"]

    async def test_merged_pr_from_an_earlier_run_is_not_inherited(self) -> None:
        await self._seed(("developer", 1257), ("triage", None))
        assert await self._queue_pr([{"number": 1300}]) is None

    async def test_pr_proven_closed_is_recorded_as_closed_pr_number(self) -> None:
        await self._seed(("developer", 1257), ("triage", None))
        last_run = await self._queue_last_run([{"number": 1300}])
        assert (last_run["pr_number"], last_run["closed_pr_number"]) == (None, 1257)

    @pytest.mark.parametrize("open_prs", [[{"number": 1257}], None])
    async def test_open_or_unknown_pr_records_no_closed_pr_number(self, open_prs: list[dict] | None) -> None:
        await self._seed(("developer", 1257), ("triage", None))
        assert "closed_pr_number" not in await self._queue_last_run(open_prs)

    async def test_issue_without_any_pr_records_no_closed_pr_number(self) -> None:
        await self._seed(("triage", None))
        assert "closed_pr_number" not in await self._queue_last_run([{"number": 1300}])

    async def test_closed_pr_followed_by_an_open_one_records_no_closed_pr_number(self) -> None:
        await self._seed(("developer", 1257), ("developer", 1300), ("reviewer", None))
        last_run = await self._queue_last_run([{"number": 1300}])
        assert (last_run["pr_number"], "closed_pr_number" in last_run) == (1300, False)

    async def test_1251_sequence_runs_carrying_the_merged_pr_show_none(self) -> None:
        await self._seed(("developer", 1257), ("triage", 1257), ("researcher", 1257), ("developer", 1257))
        assert await self._queue_pr([{"number": 1300}]) is None

    async def test_older_open_pr_wins_over_a_newer_merged_one(self) -> None:
        await self._seed(("developer", 1300), ("developer", 1320), ("reviewer", None))
        assert await self._queue_pr([{"number": 1300}, {"number": 1400}]) == 1300

    async def test_open_pr_is_kept(self) -> None:
        await self._seed(("developer", 1300), ("reviewer", None))
        assert await self._queue_pr([{"number": 1300}]) == 1300

    async def test_failed_fetch_keeps_the_highest_pr(self) -> None:
        await self._seed(("developer", 1300), ("developer", 1320), ("triage", None))
        assert await self._queue_pr(None) == 1320

    async def test_supplied_config_is_used_without_a_second_load(self) -> None:
        from sova.dashboard.services import queue_service

        await self._seed(("developer", 1300), ("triage", None))

        async def _fetched() -> list[dict] | None:
            return [{"number": 1400}]

        load = MagicMock(side_effect=AssertionError("load_config must not run"))
        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", new=load),
            patch("sova.work.pr_state.get_pr_open_state", new=AsyncMock(return_value=PROpenState.NOT_OPEN)),
        ):
            queue = await queue_service.get_priority_queue(
                None,
                open_prs=asyncio.ensure_future(_fetched()),
                cfg=ProjectConfig(github_repo="o/r", github_user="u"),
            )
        assert queue[0]["last_run"]["pr_number"] is None
        load.assert_not_called()

    async def test_unconfigured_repo_keeps_the_highest_pr(self) -> None:
        await self._seed(("developer", 1300), ("developer", 1320), ("triage", None))
        assert await self._queue_pr([], repo="") == 1320

    @pytest.mark.parametrize(
        ("lookup", "expected"),
        [(PROpenState.OPEN, 1500), (PROpenState.UNKNOWN, 1500), (PROpenState.NOT_OPEN, None)],
    )
    async def test_pr_newer_than_the_cached_list_is_looked_up(self, lookup: PROpenState, expected: int | None) -> None:
        await self._seed(("developer", 1500), ("triage", None))
        assert await self._queue_pr([{"number": 1300}], lookup=lookup) == expected

    async def test_pr_behind_a_listed_open_one_is_never_looked_up(self) -> None:
        """1500 (newer than the list) cannot win over the run's own open 1300, so it costs no lookup."""
        from sova.dashboard.services import queue_service

        await self._seed(("developer", 1500), ("developer", 1300))
        lookup = AsyncMock(return_value=PROpenState.OPEN)

        async def _fetched() -> list[dict]:
            return [{"number": 1300}]

        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.work.pr_state.get_pr_open_state", new=lookup),
        ):
            queue = await queue_service.get_priority_queue(None, open_prs=asyncio.ensure_future(_fetched()))
        assert queue[0]["last_run"]["pr_number"] == 1300
        lookup.assert_not_awaited()

    async def test_empty_open_list_with_many_historical_prs_makes_bounded_lookups(self) -> None:
        from sova.dashboard.services import queue_service

        await self._seed(*(("developer", pr) for pr in range(1200, 1210)))
        lookup = AsyncMock(return_value=PROpenState.NOT_OPEN)

        async def _fetched() -> list[dict]:
            return []

        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.work.pr_state.get_pr_open_state", new=lookup),
        ):
            queue = await queue_service.get_priority_queue(None, open_prs=asyncio.ensure_future(_fetched()))
        assert queue[0]["last_run"]["pr_number"] is None
        assert lookup.await_count == queue_service._MAX_PR_CANDIDATES_PER_ISSUE

    async def test_issue_outside_the_queue_costs_no_lookup(self) -> None:
        from sova.dashboard.services import queue_service
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        await self._seed(("developer", 1500))
        session = await get_session()
        async with session.begin():
            session.add(TaskRun(issue_number="99", role="developer", status="done", pr_number=1600))
        lookup = AsyncMock(return_value=PROpenState.NOT_OPEN)

        async def _fetched() -> list[dict]:
            return []

        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.work.pr_state.get_pr_open_state", new=lookup),
        ):
            await queue_service.get_priority_queue(None, open_prs=asyncio.ensure_future(_fetched()))
        assert [c.args[0] for c in lookup.await_args_list] == [1500]

    async def test_queue_endpoint_reads_the_cached_open_list_itself(self) -> None:
        from sova.dashboard.services import queue_service

        await self._seed(("developer", 1257), ("triage", None))
        listing = AsyncMock(return_value=[{"number": 1300}])
        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.work.pr_state.list_open_prs_with_state", new=listing),
            patch("sova.runs.pool.get_default_project_dir", return_value=Path("/startup")),
        ):
            queue = await queue_service.get_priority_queue(None)
        assert queue[0]["last_run"]["pr_number"] is None
        listing.assert_awaited_once_with(None, raise_on_error=True, default_project_dir=Path("/startup"))

    async def test_no_pr_numbers_fetch_no_open_list(self) -> None:
        from sova.dashboard.services import queue_service

        await self._seed(("triage", None))
        listing = AsyncMock(return_value=[])
        with (
            self._one_queued_issue(),
            patch("sova.work.pr_state.list_open_prs_with_state", new=listing),
        ):
            queue = await queue_service.get_priority_queue(None)
        assert queue[0]["last_run"]["pr_number"] is None
        assert "pr_candidates" not in queue[0]["last_run"]
        listing.assert_not_awaited()

    async def test_work_items_poll_shares_one_open_pr_fetch_with_the_queue(self) -> None:
        from sova.dashboard.services.work_item_service import _fetch_all_sources

        await self._seed(("developer", 1257), ("triage", None))
        listing = AsyncMock(return_value=[{"number": 1300}])
        with (
            self._one_queued_issue(),
            patch("sova.dashboard.services.queue_service.load_config", return_value=ProjectConfig(github_repo="o/r")),
            patch("sova.work.pr_state.list_open_prs_with_state", new=listing),
            patch(
                "sova.runs.lifecycle.get_unified_agents",
                new=AsyncMock(return_value={"agents": [], "completed": []}),
            ),
            patch("sova.runs.handoff_store.get_all_handoffs", return_value=[]),
        ):
            queue, prs, _, _ = await _fetch_all_sources(project_dir=None, slug=None)
        assert queue[0]["last_run"]["pr_number"] is None
        assert prs == [{"number": 1300}]
        listing.assert_awaited_once()


class TestTaskPrNumbers:
    """``_task_pr_numbers()`` picks a work item's PR and the PR it records as no longer open."""

    @staticmethod
    def _numbers(
        pr_data: dict | None, last_run: dict | None, open_pr_numbers: set[int] | None = None
    ) -> tuple[int | None, int | None]:
        from sova.dashboard.services.work_item_service import _task_pr_numbers

        return _task_pr_numbers("42", pr_data, last_run, open_pr_numbers)

    def test_linked_pr_wins_over_the_last_run(self) -> None:
        last_run = {"pr_number": 5, "closed_pr_number": 4}
        assert self._numbers({"number": 9}, last_run, {5}) == (9, None)

    def test_no_pr_and_no_last_run(self) -> None:
        assert self._numbers(None, None) == (None, None)

    def test_last_run_without_pr_passes_on_the_queue_closed_pr(self) -> None:
        assert self._numbers(None, {"pr_number": None, "closed_pr_number": 4}, {7}) == (None, 4)

    def test_queue_closed_pr_that_the_fresh_list_shows_open_is_discarded(self) -> None:
        assert self._numbers(None, {"pr_number": None, "closed_pr_number": 4}, {4}) == (None, None)

    def test_last_run_pr_proven_closed_becomes_closed_pr(self) -> None:
        assert self._numbers(None, {"pr_number": 5}, {7}) == (None, 5)

    @pytest.mark.parametrize("open_pr_numbers", [{5}, None])
    def test_last_run_pr_open_or_unknown_is_kept(self, open_pr_numbers: set[int] | None) -> None:
        assert self._numbers(None, {"pr_number": 5}, open_pr_numbers) == (5, None)


class TestFetchOpenPrs:
    """``_fetch_open_prs()`` awaits the caller's listing, else fetches it, and reports a failure as ``None``."""

    async def test_awaits_the_provided_listing_without_fetching(self) -> None:
        from sova.dashboard.services import queue_service

        async def _provided() -> list[dict]:
            return [{"number": 1}]

        listing = AsyncMock()
        with patch("sova.work.pr_state.list_open_prs_with_state", new=listing):
            assert await queue_service._fetch_open_prs(None, _provided()) == [{"number": 1}]
        listing.assert_not_awaited()

    async def test_fetches_when_no_listing_is_provided(self) -> None:
        from sova.dashboard.services import queue_service

        listing = AsyncMock(return_value=[{"number": 2}])
        with (
            patch("sova.work.pr_state.list_open_prs_with_state", new=listing),
            patch("sova.runs.pool.get_default_project_dir", return_value=Path("/startup")),
        ):
            assert await queue_service._fetch_open_prs(Path("/p"), None) == [{"number": 2}]
        listing.assert_awaited_once_with(Path("/p"), raise_on_error=True, default_project_dir=Path("/startup"))

    async def test_failed_fetch_returns_none(self) -> None:
        from sova.dashboard.services import queue_service

        listing = AsyncMock(side_effect=RuntimeError("gh down"))
        with patch("sova.work.pr_state.list_open_prs_with_state", new=listing):
            assert await queue_service._fetch_open_prs(None, None) is None
