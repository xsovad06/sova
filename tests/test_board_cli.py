"""Tests for `sova board add` (sova.cli.commands.board, over sova.git.board).

`gh` is replaced by a scripted fake keyed on the subcommand, so each branch of the old
prose (scope remedies, GraphQL fallback, partial failure, existing item) is pinned
without a network call.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import SQLAlchemyError
from typer.testing import CliRunner

from sova.cli.app import app
from sova.cli.commands import board
from sova.git import board as git_board
from sova.utils.shell import ShellResult

runner = CliRunner()


@pytest.fixture(autouse=True)
def _no_provider_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app callback would load the real config and build an LLM provider; these commands never use either."""
    # sova.cli.app names the Typer object, so the module is looked up by import.
    monkeypatch.setattr(importlib.import_module("sova.cli.app"), "_init_llm_provider", lambda: None)


@pytest.fixture(autouse=True)
def _cwd_is_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real root lookup runs git, whose debug log line lands in the captured stdout these tests compare."""

    async def cwd_root(cwd: Path) -> Path:
        return cwd

    monkeypatch.setattr(board, "project_root", cwd_root)


URL_1 = "https://github.com/acme/widgets/issues/11"
URL_2 = "https://github.com/acme/widgets/issues/12"
REPO_JSON = json.dumps({"owner": {"login": "acme"}, "name": "widgets"})
READ_ORG = ShellResult(1, "", "error: your authentication token is missing required scopes [read:org]")
PROJECT_SCOPE = ShellResult(1, "", "error: your authentication token is missing required scopes [project]")
# What gh prints for a token with no project scope at all: the server names read:project, not project.
READ_PROJECT_SCOPE = ShellResult(1, "", "error: your authentication token is missing required scopes [read:project]")
READ_ORG_AND_READ_PROJECT = ShellResult(
    1, "", "error: your authentication token is missing required scopes [read:org read:project]"
)
# What `gh api graphql` prints: GitHub's INSUFFICIENT_SCOPES message, unlike the `gh project` wording above.
GRAPHQL_PROJECT_SCOPE = ShellResult(
    1,
    "",
    "gh: Your token has not been granted the required scopes to execute this query. The 'id' field requires "
    "one of the following scopes: ['read:project'], but your token has only been granted the: ['repo'] scopes. "
    "Please modify your token's scopes at: https://github.com/settings/tokens.",
)
_TOKEN_VARS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN")


def _arg(args: tuple[str, ...], prefix: str) -> str:
    found = next((arg.removeprefix(prefix) for arg in args if arg.startswith(prefix)), None)
    if found is None:
        raise AssertionError(f"no {prefix!r} argument in {args}")
    return found


def _default_graphql(args: tuple[str, ...]) -> ShellResult:
    """A title-less project id, an issue id derived from the issue number, and a successful mutation."""
    query = _arg(args, "query=")
    if "repository(" in query:
        return ShellResult(0, f"I_{_arg(args, 'num=')}\n", "")
    if "addProjectV2ItemById" in query:
        return ShellResult(0, "", "")
    return ShellResult(0, "NODE_ID\n", "")


class FakeGh:
    """Records every gh call; `item_add` maps the --url argument to a result.

    Without a `graphql` callable, each issue lookup returns ``I_<number>``, so a mutation that adds the wrong
    issue is visible in `mutation_items()`.
    """

    def __init__(
        self,
        item_add: Callable[[str], ShellResult],
        graphql: Callable[[str], ShellResult] | None = None,
        project_list: ShellResult | None = None,
    ):
        self._project_list = project_list or ShellResult(1, "", "project list not scripted")
        self.calls: list[tuple[str, ...]] = []
        self._item_add = item_add
        self._graphql = graphql

    async def __call__(self, *args: str) -> ShellResult:
        self.calls.append(args)
        if args[:2] == ("repo", "view"):
            return ShellResult(0, REPO_JSON, "")
        if args[:2] == ("project", "list"):
            return self._project_list
        if args[:2] == ("project", "item-add"):
            return self._item_add(args[args.index("--url") + 1])
        if args[:2] == ("api", "graphql"):
            if self._graphql is None:
                return _default_graphql(args)
            return self._graphql(_arg(args, "query="))
        raise AssertionError(f"unexpected gh call {args}")

    def count(self, *prefix: str) -> int:
        return sum(1 for call in self.calls if call[: len(prefix)] == prefix)

    def item_add_urls(self) -> list[str]:
        return [call[call.index("--url") + 1] for call in self._calls("project", "item-add")]

    def issue_lookups(self) -> list[str]:
        return [_arg(call, "num=") for call in self._graphql_calls("repository(")]

    def mutation_items(self) -> list[str]:
        return [_arg(call, "item=") for call in self._graphql_calls("addProjectV2ItemById")]

    def _calls(self, *prefix: str) -> list[tuple[str, ...]]:
        return [call for call in self.calls if call[: len(prefix)] == prefix]

    def _graphql_calls(self, marker: str) -> list[tuple[str, ...]]:
        return [call for call in self._calls("api", "graphql") if marker in _arg(call, "query=")]


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeGh) -> None:
    monkeypatch.setattr(git_board, "_gh", fake)


def _run(urls: list[str]) -> list[git_board.BoardOutcome]:
    return asyncio.run(git_board.add_issues_to_board(urls, 7))


class TestAddAll:
    def test_all_added(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeGh(lambda _url: ShellResult(0, "", "")))

        assert [o.line() for o in _run([URL_1, URL_2])] == [f"{URL_1}: added", f"{URL_2}: added"]

    def test_an_oversized_issue_number_fails_that_url_and_the_batch_goes_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeGh(lambda _url: ShellResult(0, "", ""))
        _install(monkeypatch, fake)
        huge = "https://github.com/acme/widgets/issues/" + "9" * 5000

        outcomes = _run([huge, URL_2])

        assert [o.status for o in outcomes] == ["failed", "added"]
        assert outcomes[0].detail == "the issue number is not a usable number"
        assert fake.item_add_urls() == [URL_2]

    def test_partial_failure_still_reports_every_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def item_add(url: str) -> ShellResult:
            return ShellResult(0, "", "") if url == URL_1 else ShellResult(1, "", "GraphQL: not found")

        _install(monkeypatch, FakeGh(item_add, lambda _query: ShellResult(1, "", "GraphQL: not found")))

        outcomes = _run([URL_1, URL_2])

        assert [o.status for o in outcomes] == ["added", "failed"]
        assert "owner acme, project 7" in outcomes[1].detail

    @pytest.mark.parametrize("failure", [PROJECT_SCOPE, READ_PROJECT_SCOPE, READ_ORG_AND_READ_PROJECT])
    def test_project_scope_prints_remedy_and_skips_the_fallback(
        self, monkeypatch: pytest.MonkeyPatch, failure: ShellResult
    ) -> None:
        for var in _TOKEN_VARS:
            monkeypatch.delenv(var, raising=False)
        fake = FakeGh(lambda _url: failure)
        _install(monkeypatch, fake)

        outcomes = _run([URL_1, URL_2])

        assert all(o.failed and "gh auth refresh -s project" in o.detail for o in outcomes)
        assert fake.count("api", "graphql") == 0
        assert fake.count("project", "item-add") == 1

    @pytest.mark.parametrize("var", _TOKEN_VARS)
    def test_project_scope_with_a_token_variable_set_names_it(self, monkeypatch: pytest.MonkeyPatch, var: str) -> None:
        for other in _TOKEN_VARS:
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(var, "x")
        _install(monkeypatch, FakeGh(lambda _url: PROJECT_SCOPE))

        (outcome,) = _run([URL_1])

        assert f"{var} is set" in outcome.detail
        assert "gh auth refresh -s project" not in outcome.detail

    def test_unknown_owner_type_failed_fallback_reports_only_the_fallback_reason_and_stays_sticky(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeGh(lambda _url: ShellResult(1, "", "unknown owner type"), lambda _q: ShellResult(1, "", "gone"))
        _install(monkeypatch, fake)

        outcomes = _run([URL_1, URL_2])

        assert [o.failed for o in outcomes] == [True, True]
        for outcome in outcomes:
            assert "could not resolve project id" in outcome.detail
            assert "; fallback:" not in outcome.detail
            assert "could not add to board" not in outcome.detail
        assert fake.item_add_urls() == [URL_1]

    def test_unrecognised_failure_tries_the_fallback_without_becoming_sticky(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeGh(lambda _url: ShellResult(1, "", "HTTP 502"))
        _install(monkeypatch, fake)

        outcomes = _run([URL_1, URL_2])

        assert [o.line() for o in outcomes] == [f"{URL_1}: added", f"{URL_2}: added"]
        assert fake.item_add_urls() == [URL_1, URL_2]
        assert fake.issue_lookups() == ["11", "12"]
        assert fake.mutation_items() == ["I_11", "I_12"]

    @pytest.mark.parametrize(
        "lookup",
        [ShellResult(1, "", "GraphQL: Could not resolve to a ProjectV2 with the number 7"), ShellResult(0, "", "")],
        ids=["not-found", "null-project"],
    )
    def test_deterministic_project_lookup_failure_is_not_retried_for_later_urls(
        self, monkeypatch: pytest.MonkeyPatch, lookup: ShellResult
    ) -> None:
        fake = FakeGh(lambda _url: READ_ORG, lambda _query: lookup)
        _install(monkeypatch, fake)

        outcomes = _run([URL_1, URL_2, "https://github.com/acme/widgets/issues/13"])

        assert [o.failed for o in outcomes] == [True, True, True]
        assert all("could not resolve project id" in o.detail for o in outcomes)
        assert fake.count("api", "graphql") == 1

    def test_fallback_project_scope_failure_gives_the_refresh_remedy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in _TOKEN_VARS:
            monkeypatch.delenv(var, raising=False)
        _install(monkeypatch, FakeGh(lambda _url: READ_ORG, lambda _query: GRAPHQL_PROJECT_SCOPE))

        (outcome,) = _run([URL_1])

        assert "gh auth refresh -s project" in outcome.detail

    def test_fallback_title_joins_the_discovered_board_note(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def graphql(query: str) -> ShellResult:
            return ShellResult(0, "PVT_1\tSOVA Roadmap\n", "") if "projectV2" in query else ShellResult(0, "NODE\n", "")

        _install(monkeypatch, FakeGh(lambda _url: READ_ORG, graphql, project_list=ONE_BOARD))

        outcomes = asyncio.run(git_board.add_issues_to_board([URL_1], 0))

        assert [o.line() for o in outcomes] == [
            'board: acme#4 "SOVA Roadmap" (discovered, none configured)',
            f"{URL_1}: added",
        ]

    def test_fallback_failure_is_reported_per_issue(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def graphql(query: str) -> ShellResult:
            if "addProjectV2ItemById" in query:
                return ShellResult(1, '{"errors":[{"message":"nope"}]}', "GraphQL: nope")
            return ShellResult(0, "NODE_ID\n", "")

        _install(monkeypatch, FakeGh(lambda _url: READ_ORG, graphql))

        outcomes = _run([URL_1, URL_2])

        assert [o.failed for o in outcomes] == [True, True]
        assert "nope" in outcomes[0].detail

    def test_non_issue_url_fails_without_calling_gh_for_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeGh(lambda _url: ShellResult(0, "", ""))
        _install(monkeypatch, fake)

        (outcome,) = _run(["https://github.com/acme/widgets/pull/3"])

        assert outcome.failed
        assert fake.count("project", "item-add") == 0

    def test_unresolvable_repo_fails_every_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def broken(*args: str) -> ShellResult:
            return ShellResult(1, "", "not a repo")

        monkeypatch.setattr(git_board, "_gh", broken)

        assert all(o.failed for o in _run([URL_1, URL_2]))

    def test_fallback_issue_id_failure_skips_the_mutation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def graphql(query: str) -> ShellResult:
            if "repository(" in query:
                return ShellResult(1, "", "GraphQL: Could not resolve to an Issue")
            return ShellResult(0, "NODE_ID\n", "")

        fake = FakeGh(lambda _url: READ_ORG, graphql)
        _install(monkeypatch, fake)

        (outcome,) = _run([URL_1])

        assert outcome.failed
        assert outcome.detail == "could not resolve issue id: GraphQL: Could not resolve to an Issue"
        assert not any(any("addProjectV2ItemById" in arg for arg in call) for call in fake.calls)

    @pytest.mark.parametrize(
        "stdout",
        ["not json", json.dumps({"name": "widgets"}), json.dumps({"owner": None, "name": "widgets"})],
        ids=["invalid-json", "missing-owner", "null-owner"],
    )
    def test_malformed_repo_view_fails_every_url(self, monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
        async def repo_view(*args: str) -> ShellResult:
            assert args[:2] == ("repo", "view")
            return ShellResult(0, stdout, "")

        monkeypatch.setattr(git_board, "_gh", repo_view)

        outcomes = _run([URL_1, URL_2])

        assert all(o.failed for o in outcomes)
        assert all("gh repo view" in o.detail for o in outcomes)


ONE_BOARD = ShellResult(0, json.dumps({"projects": [{"number": 4}], "totalCount": 1}), "")
NO_BOARD = ShellResult(0, json.dumps({"projects": [], "totalCount": 0}), "")
TWO_BOARDS = ShellResult(0, json.dumps({"projects": [{"number": 4}, {"number": 9}], "totalCount": 2}), "")


class TestBoardDiscovery:
    """With no configured board number, the repo owner's only board is used, as before the #1363 cut."""

    @pytest.mark.parametrize(
        ("listing", "expected"), [(NO_BOARD, "no project board found"), (TWO_BOARDS, "2 project boards")]
    )
    def test_zero_or_many_boards_skip_with_the_reason(
        self, monkeypatch: pytest.MonkeyPatch, listing: ShellResult, expected: str
    ) -> None:
        fake = FakeGh(lambda _url: ShellResult(0, "", ""), project_list=listing)
        _install(monkeypatch, fake)

        (outcome,) = asyncio.run(git_board.add_issues_to_board([URL_1, URL_2], 0))

        assert outcome.status == "skip"
        assert not outcome.failed
        assert outcome.line().startswith("skip: ")
        assert expected in outcome.line()
        assert fake.count("project", "item-add") == 0

    def test_a_failed_listing_for_read_org_names_the_scope_and_the_config_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(monkeypatch, FakeGh(lambda _url: ShellResult(0, "", ""), project_list=READ_ORG))

        (outcome,) = asyncio.run(git_board.add_issues_to_board([URL_1], 0))

        assert outcome.failed
        assert "missing read:org scope" in outcome.detail
        assert "task_source.github_project_number" in outcome.detail

    @pytest.mark.parametrize("listing", [PROJECT_SCOPE, READ_PROJECT_SCOPE, READ_ORG_AND_READ_PROJECT])
    def test_a_listing_blocked_by_project_scope_gives_the_refresh_remedy(
        self, monkeypatch: pytest.MonkeyPatch, listing: ShellResult
    ) -> None:
        for var in _TOKEN_VARS:
            monkeypatch.delenv(var, raising=False)
        _install(monkeypatch, FakeGh(lambda _url: ShellResult(0, "", ""), project_list=listing))

        (outcome,) = asyncio.run(git_board.add_issues_to_board([URL_1], 0))

        assert outcome.failed
        assert "gh auth refresh -s project" in outcome.detail

    @pytest.mark.parametrize("listing", [ShellResult(1, "", "boom"), ShellResult(0, "not json", "")])
    def test_a_failed_listing_is_a_failure_not_a_skip(
        self, monkeypatch: pytest.MonkeyPatch, listing: ShellResult
    ) -> None:
        _install(monkeypatch, FakeGh(lambda _url: ShellResult(0, "", ""), project_list=listing))

        (outcome,) = asyncio.run(git_board.add_issues_to_board([URL_1], 0))

        assert outcome.failed
        assert outcome.line().startswith("failed: could not")


class TestGh:
    def test_gh_missing_binary_is_a_failed_result_not_an_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def missing(*_args: str, timeout: int) -> ShellResult:
            raise FileNotFoundError("No such file or directory: 'gh'")

        monkeypatch.setattr(git_board, "run", missing)

        result = asyncio.run(git_board._gh("repo", "view"))

        assert not result.success
        assert result.returncode == 127
        assert result.stdout == ""
        assert result.stderr.startswith("could not run gh:")


def _config(number: int) -> SimpleNamespace:
    return SimpleNamespace(task_source=SimpleNamespace(github_project_number=number))


class TestAddCommand:
    def test_failed_discovery_exits_nonzero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeGh(lambda _url: ShellResult(0, "", ""), project_list=ShellResult(1, "", "boom")))
        monkeypatch.setattr("sova.cli.commands.board.load_config", lambda _root: _config(0))

        result = runner.invoke(app, ["board", "add", URL_1])

        assert result.exit_code == 1
        assert result.stdout.startswith("failed:")

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("invalid JSON value for key"),
            PermissionError(".claude/sova.db"),
            sqlite3.OperationalError("database is locked"),
            SQLAlchemyError("connection lost"),
        ],
        ids=["runtime", "os", "sqlite", "sqlalchemy"],
    )
    def test_config_load_failure_falls_back_to_discovery_and_says_so(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        """A broken config row used to drop board membership entirely; discovery still finds the only board."""
        fake = FakeGh(lambda _url: ShellResult(0, "", ""), project_list=ONE_BOARD)
        _install(monkeypatch, fake)

        def broken(_root: object) -> SimpleNamespace:
            raise error

        monkeypatch.setattr("sova.cli.commands.board.load_config", broken)

        result = runner.invoke(app, ["board", "add", URL_1])

        assert result.exit_code == 0
        assert "Configuration error" in result.output
        assert "Traceback" not in result.output
        assert result.stdout.strip().splitlines() == [
            "board: acme#4 (discovered, none configured)",
            f"{URL_1}: added",
        ]
        add_call = next(call for call in fake.calls if call[:2] == ("project", "item-add"))
        assert add_call[2] == "4"
