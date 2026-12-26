"""Whether adding a label to a pull request should start a workflow run, judged by the workflows' path filters.

Whatever this module cannot read or does not understand counts as a run that is owed: a mistake here may stop a
merge, never let one through.
"""

from __future__ import annotations

import re

import yaml

_PR_EVENTS = ("pull_request", "pull_request_target")
_WORKFLOWS_DIR = ".github/workflows/"
_WILDCARDS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}
# `**/` also stands for no folder at all, but only as a whole path segment.
_WILDCARD = re.compile(r"((?<![^/])\*\*/|\*\*|\*)")


def owed_run(files: list[str], workflows: dict[str, str], base: str) -> str | None:
    """Why a label should have started a run, or None when path filters skip every one of the changed *files*.

    *workflows* holds the text of each workflow file on the PR's *base* branch, by name.
    """
    if not files:
        return "GitHub lists no changed file"
    if edited := next((path for path in files if path.startswith(_WORKFLOWS_DIR)), None):
        return f"the PR changes {edited}, so the base branch's path filters may not apply"
    reacting = False
    for name, text in sorted(workflows.items()):
        try:
            triggers = _label_triggers(text)
            passing = next((path for trigger in triggers for path in files if _passes(trigger, path)), None)
            # Every trigger, not only up to the first match: any branch pattern it cannot read owes the run.
            targeted = [_targets(trigger, base) for trigger in triggers]
        except (yaml.YAMLError, ValueError):
            return f"the filters of {name} could not be read"
        if passing:
            return f"{name} runs for {passing}"
        reacting = reacting or True in targeted
    return None if reacting else "no workflow of the base branch runs when a label is added"


def _label_triggers(text: str) -> list[dict]:
    """The pull request triggers in a workflow file that name the ``labeled`` type, which is not a default one."""
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError("not a workflow")
    on = doc.get("on", doc.get(True))  # YAML 1.1 reads a bare `on` key as true
    if not isinstance(on, dict):
        return []
    triggers = [on[event] for event in _PR_EVENTS if isinstance(on.get(event), dict)]
    return [trigger for trigger in triggers if "labeled" in _items(trigger.get("types"))]


def _targets(trigger: dict, base: str) -> bool:
    """Whether the trigger's branch filter lets a pull request into *base* start it."""
    if "branches" in trigger:
        return _matches(_items(trigger["branches"]), base)
    return not _matches(_items(trigger.get("branches-ignore")), base)


def _passes(trigger: dict, path: str) -> bool:
    """Whether a change to *path* alone gets past the trigger's path filter."""
    if trigger.get("paths"):
        return _matches(_items(trigger["paths"]), path)
    return not _matches(_items(trigger.get("paths-ignore")), path)


def _matches(patterns: list[str], path: str) -> bool:
    """GitHub's rule: the last pattern that matches decides, and a leading ``!`` makes it a no."""
    matched = False
    for pattern in patterns:
        if _regex(pattern.removeprefix("!")).fullmatch(path):
            matched = not pattern.startswith("!")
    return matched


def _regex(pattern: str) -> re.Pattern[str]:
    if set(pattern) & set("?+[]\\"):
        raise ValueError(f"unsupported path pattern {pattern}")
    return re.compile("".join(_WILDCARDS.get(part) or re.escape(part) for part in _WILDCARD.split(pattern)))


def _items(value: object) -> list[str]:
    """A YAML value that may be one item or a list of them."""
    if value is None:
        return []
    return [str(item) for item in value] if isinstance(value, list) else [str(value)]
