"""Path filters of a labelled workflow (`sova/git/workflow_paths.py`): what a pull request's files start."""

from __future__ import annotations

import json

import pytest

from sova.git.workflow_paths import owed_run


def _workflow(**trigger: object) -> str:
    """A workflow file with one `pull_request` trigger that reacts to a label (JSON is valid YAML)."""
    return json.dumps({"on": {"pull_request": {"types": ["opened", "labeled"], **trigger}}})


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


def test_an_unsupported_branch_pattern_owes_the_run_beside_a_trigger_that_reacts() -> None:
    trigger = {"types": ["labeled"], "paths-ignore": ["docs/**"]}
    on = {"pull_request": trigger, "pull_request_target": {**trigger, "branches": ["release/[0-9]"]}}
    assert "could not be read" in str(owed_run(["docs/a.md"], {"ci.yml": json.dumps({"on": on})}, "main"))


def test_a_pr_that_edits_a_workflow_is_not_judged_by_the_base_branch() -> None:
    path = ".github/workflows/ci.yml"
    assert path in str(owed_run([path], {"ci.yml": _workflow(**{"paths-ignore": ["**"]})}, "main"))
