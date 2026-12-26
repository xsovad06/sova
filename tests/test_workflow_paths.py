"""Path filters of a labelled workflow (`sova/git/workflow_paths.py`): what a pull request's files start."""

from __future__ import annotations

import json

import pytest

from sova.git.workflow_paths import owed_run


def _workflow(**trigger: object) -> str:
    """A workflow file with one `pull_request` trigger that reacts to a label (JSON is valid YAML)."""
    return json.dumps({"on": {"pull_request": {"types": ["opened", "labeled"], **trigger}}})


def _skips(path: str, **trigger: object) -> bool:
    return owed_run([path], {"ci.yml": _workflow(**trigger)}, "main") is None


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("*.md", "README.md", True),
        ("*.md", "docs/README.md", False),
        ("docs/*", "docs/a.md", True),
        ("docs/*", "docs/guide/a.md", False),
        ("docs/**", "docs/guide/a.md", True),
        ("docs/**", "src/docs/a.md", False),
        ("docs/**/*.md", "docs/a.md", True),
        ("docs/**/*.md", "docs/guide/deep/a.md", True),
        ("**/README.md", "README.md", True),
        ("**/README.md", "src/README.md", True),
        ("**/README.md", "src/OLD-README.md", False),
        ("a**/b", "ab", False),
        ("**.md", "src/a.md", True),
        ("a.md", "aXmd", False),
        ("Docs/**", "docs/a.md", False),
    ],
)
def test_a_pattern_matches_as_githubs_filter_syntax_says(pattern: str, path: str, matches: bool) -> None:
    assert _skips(path, **{"paths-ignore": [pattern]}) is matches
    assert _skips(path, paths=[pattern]) is not matches


@pytest.mark.parametrize(
    ("patterns", "skipped"),
    [
        (["docs/**", "!docs/runbooks.md"], False),
        (["!docs/runbooks.md", "docs/**"], True),
        (["docs/**", "!docs/runbooks.md", "docs/run*"], True),
    ],
    ids=["re-included", "overruled", "ignored-again"],
)
def test_the_last_matching_pattern_decides(patterns: list[str], skipped: bool) -> None:
    assert _skips("docs/runbooks.md", **{"paths-ignore": patterns}) is skipped


def test_one_file_that_passes_the_filter_owes_the_run() -> None:
    workflow = {"ci.yml": _workflow(**{"paths-ignore": "docs/**"})}
    assert owed_run(["docs/a.md", "docs/b.md"], workflow, "main") is None
    assert owed_run(["docs/a.md", "src/app.py"], workflow, "main") == "ci.yml runs for src/app.py"


@pytest.mark.parametrize("pattern", ["docs/[ab].md", "docs/a.mdx?", "docs/+", "docs/\\*"])
@pytest.mark.parametrize("key", ["paths", "paths-ignore"])
def test_a_pattern_it_does_not_support_owes_the_run(key: str, pattern: str) -> None:
    assert not _skips("docs/a.md", **{key: [pattern]})


@pytest.mark.parametrize("key", ["paths", "paths-ignore"])
@pytest.mark.parametrize("empty", [None, []])
def test_an_empty_filter_filters_nothing(key: str, empty: object) -> None:
    assert not _skips("docs/a.md", **{key: empty})


@pytest.mark.parametrize(
    "text",
    [
        "on: pull_request",
        "on: [push, pull_request]",
        "on: {pull_request: }",
        "on: {pull_request: {paths-ignore: ['**']}}",
        "on: {pull_request: {types: unlabeled, paths-ignore: ['**']}}",
        "on: {push: {types: [labeled], paths-ignore: ['**']}}",
    ],
)
def test_a_workflow_that_ignores_labels_neither_owes_a_run_nor_excuses_one(text: str) -> None:
    assert "no workflow" in str(owed_run(["docs/a.md"], {"other.yml": text}, "main"))
    skipping = _workflow(**{"paths-ignore": ["docs/**"]})
    assert owed_run(["docs/a.md"], {"ci.yml": skipping, "other.yml": text}, "main") is None


@pytest.mark.parametrize("text", ["", "on: [", "- a list", "on: {pull_request: {types: [labeled]}}"])
def test_an_unreadable_or_unfiltered_workflow_owes_the_run(text: str) -> None:
    skipping = _workflow(**{"paths-ignore": ["docs/**"]})
    assert "other.yml" in str(owed_run(["docs/a.md"], {"ci.yml": skipping, "other.yml": text}, "main"))


def test_the_filters_of_pull_request_target_count_too() -> None:
    text = "on:\n  pull_request_target:\n    types: labeled\n    paths: ['src/**']\n"
    assert owed_run(["docs/a.md"], {"ci.yml": text}, "main") is None
    assert owed_run(["src/app.py"], {"ci.yml": text}, "main") is not None


@pytest.mark.parametrize(
    ("branch_filter", "reacts"),
    [
        ({"branches": ["main"]}, True),
        ({"branches": "ma*"}, True),
        ({"branches": ["release"]}, False),
        ({"branches": ["**", "!main"]}, False),
        ({"branches": []}, False),
        ({"branches-ignore": ["release"]}, True),
        ({"branches-ignore": ["main"]}, False),
    ],
    ids=["named", "wildcard", "another", "negated", "empty", "ignores-another", "ignores-the-base"],
)
def test_a_workflow_whose_branch_filter_keeps_the_base_out_excuses_no_run(
    branch_filter: dict[str, object], reacts: bool
) -> None:
    assert _skips("docs/a.md", **{"paths-ignore": ["docs/**"]}, **branch_filter) is reacts


def test_a_branch_pattern_it_does_not_support_owes_the_run() -> None:
    assert not _skips("docs/a.md", **{"paths-ignore": ["docs/**"], "branches": ["release/[0-9]"]})


@pytest.mark.parametrize("name", ["a-release.yml", "release.yml"], ids=["sorts-first", "sorts-last"])
def test_an_unsupported_branch_pattern_owes_the_run_beside_a_workflow_that_reacts(name: str) -> None:
    skipping = {"paths-ignore": ["docs/**"]}
    workflows = {"ci.yml": _workflow(**skipping), name: _workflow(**skipping, branches=["release/[0-9]"])}
    assert owed_run(["docs/a.md"], workflows, "main") == f"the filters of {name} could not be read"


def test_an_unsupported_branch_pattern_owes_the_run_beside_a_trigger_that_reacts() -> None:
    trigger = {"types": ["labeled"], "paths-ignore": ["docs/**"]}
    on = {"pull_request": trigger, "pull_request_target": {**trigger, "branches": ["release/[0-9]"]}}
    assert "could not be read" in str(owed_run(["docs/a.md"], {"ci.yml": json.dumps({"on": on})}, "main"))


def test_a_pr_that_edits_a_workflow_is_not_judged_by_the_base_branch() -> None:
    path = ".github/workflows/ci.yml"
    assert path in str(owed_run([path], {"ci.yml": _workflow(**{"paths-ignore": ["**"]})}, "main"))
