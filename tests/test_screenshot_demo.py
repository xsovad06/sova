"""Tests for the demo behind scripts/screenshots/capture.py: its gh stand-in and its seed script's guard (#1587)."""

from __future__ import annotations

import json
import runpy
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts" / "screenshots"
answer = runpy.run_path(str(SCRIPTS / "fake_gh.py"))["answer"]
_NOW = datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc)
_DEMO = runpy.run_path(str(SCRIPTS / "demo_data.py"))
_DATA = _DEMO["github"](_NOW, _NOW - timedelta(hours=15))
_COMMENTS = "repos/bookshop-demo/bookshop/issues/184/comments"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["api", _COMMENTS, "-f", "body=x"], id="field-without-method"),
        pytest.param(["api", _COMMENTS, "--input", "-"], id="input-without-method"),
        pytest.param(["api", "-X", "POST", _COMMENTS, "-f", "body=x"], id="post"),
        pytest.param(["api", "graphql", "-f", "query=mutation($id: ID!) { x }"], id="mutation"),
        pytest.param(["api", "graphql", "--input", "-"], id="graphql-input"),
        pytest.param(["api", "graphql", "-F", "query=@q.graphql"], id="graphql-query-file"),
        pytest.param(["api", "--method=POST", _COMMENTS], id="attached-method"),
        pytest.param(["api", "-XPOST", _COMMENTS], id="attached-short-method"),
        pytest.param(["api", _COMMENTS, "--field=body=x"], id="attached-field"),
        pytest.param(["api", _COMMENTS, "-fbody=x"], id="attached-short-field"),
        pytest.param(["issue", "edit", "184", "--add-label", "x"], id="issue-edit"),
        pytest.param(["pr", "merge", "224"], id="pr-merge"),
    ],
)
def test_stand_in_refuses_a_write(args: list[str]) -> None:
    """The dashboard must never show a write as done when nothing received it."""
    assert answer(_DATA, args) is None


def test_stand_in_answers_the_reads() -> None:
    """A GET with fields and a GraphQL query stay reads."""
    assert answer(_DATA, ["api", "--method", "GET", _COMMENTS, "-f", "per_page=1"]) == "[]"
    query = "query=query { repository { pr224: pullRequest(number: 224) { x } } }"
    review = json.loads(answer(_DATA, ["api", "graphql", "-f", query]))["data"]["repository"]["pr224"]
    assert review["reviewThreads"]["totalCount"] == 4
    every = json.loads(answer(_DATA, ["pr", "list", "--state", "all", "--json", "number"]))
    assert {224, 223} <= {pr["number"] for pr in every}
    assert answer(_DATA, ["pr", "list", "--head", "feat/issue-188", "--json", "number"]) == "[]"
    assert answer(_DATA, ["pr", "list", "--state=merged", "--label", "x", "--json", "number"]) == "[]"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["api", "graphql", "-f", "query=query { viewer { login } }"], id="unknown-query"),
        pytest.param(["api", "--include", "repos/bookshop-demo/bookshop/releases"], id="unknown-probe"),
        pytest.param(["pr", "list", "--search", "author:x", "--json", "number"], id="unknown-search"),
        pytest.param(["pr", "list", "--jq=.", "--json", "number"], id="jq"),
        pytest.param(["pr", "list", "--author", "x", "--json", "number"], id="unknown-filter"),
        pytest.param(["pr", "view", "224", "--json", "number,nope"], id="unknown-field"),
    ],
)
def test_stand_in_reports_a_read_it_cannot_answer(args: list[str]) -> None:
    """Empty data would draw a page wrongly without anything in the log."""
    assert answer(_DATA, args) is None


def test_a_merge_of_today_stays_after_midnight() -> None:
    midnight = _NOW.replace(hour=0)
    early = midnight + timedelta(minutes=30)
    assert _DEMO["merged_at"](timedelta(hours=1.6), early, midnight) == midnight + timedelta(minutes=15)
    assert _DEMO["merged_at"](timedelta(days=1), early, midnight) == early - timedelta(days=1)


def test_seed_refuses_to_run_outside_the_demo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Started by hand on a real project, it would add invented runs to that project's database."""
    monkeypatch.delenv("BOOKSHOP_DEMO", raising=False)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setattr(sys, "argv", ["seed.py", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"start it through capture\.py"):
        runpy.run_path(str(SCRIPTS / "seed.py"), run_name="__main__")
    assert not list(tmp_path.iterdir())
