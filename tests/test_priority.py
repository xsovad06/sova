"""Tests for sova.adapters.priority: the Priority registry."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sova.adapters.priority import Priority
from sova.utils.files import read_text_or_none

# The four-level 'critical/high/medium/low' issue-priority list (no blocker,
# no undefined) that predated this registry. A reintroduction of this exact
# straggler shape, outside the registry itself, means a new call site is
# re-deriving its own priority table instead of reading sova/adapters/priority.py.
_STRAGGLER_PRIORITY_PATTERNS = (
    re.compile(r'Literal\[\s*"critical",\s*"high",\s*"medium",\s*"low"\s*\]'),
    re.compile(r'"critical"\s*\|\s*"high"\s*\|\s*"medium"\s*\|\s*"low"'),
)

# Same straggler shape in a JS/Jinja object literal: exactly the four keys
# 'critical', 'high', 'medium', 'low' in that order with nothing else in the
# literal (a six-key object that also has 'blocker'/'undefined' does not
# match, since those keys sit outside the matched span).
_STRAGGLER_JS_PATTERN = re.compile(
    r"\{\s*critical\s*:\s*[^,{}]+,\s*high\s*:\s*[^,{}]+,\s*medium\s*:\s*[^,{}]+,\s*low\s*:\s*[^,{}]+\s*\}",
    re.IGNORECASE,
)


class TestFromLabels:
    def test_unknown_priority_value_resolves_undefined(self) -> None:
        assert Priority.from_labels(["priority: urgent"]) == Priority.UNDEFINED


class TestFromJira:
    @pytest.mark.parametrize("name", [None, "", "   "])
    def test_no_name_is_not_unrecognized(self, name: str | None) -> None:
        assert Priority.lookup_jira(name) is Priority.UNDEFINED

    @pytest.mark.parametrize(
        ("overrides", "name", "expected"),
        [
            ({" MAJOR ": "Blocker"}, "Major", Priority.BLOCKER),
            ({"showstopper": "critical"}, "Showstopper", Priority.CRITICAL),
            ({"p9 - showstopper": "low"}, "P9 - Showstopper", Priority.LOW),
            ({"major": "not-a-level"}, "Major", Priority.HIGH),
        ],
    )
    def test_override_is_checked_before_the_built_in_names(
        self, overrides: dict[str, str], name: str, expected: Priority
    ) -> None:
        assert Priority.from_jira(name, overrides) is expected


class TestNoStragglerPriorityTables:
    """Guard against a new call site re-deriving its own 4-level priority
    table instead of reading Priority. Excludes this module's own fixtures
    (the patterns above) and the registry itself, which legitimately defines
    the level names; review-finding severity ratings (reviewer.py,
    formatting.py, address_review.py) are a distinct 'severity' domain,
    not issue priority, and use their own int-scored shapes rather than
    this pattern.
    """

    def test_no_hardcoded_four_level_priority_list(self) -> None:
        repo_root = Path(__file__).parent.parent
        offenders = []
        for path in (repo_root / "sova").rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            text = read_text_or_none(path)
            if text is None:
                continue
            for pattern in _STRAGGLER_PRIORITY_PATTERNS:
                if pattern.search(text):
                    offenders.append(str(path.relative_to(repo_root)))

        # The duplicate tables this registry replaced mostly lived in the
        # frontend (core/priority.js's icon map, supervisor.html's sort order), not
        # Python, so a template or JS straggler needs its own scan.
        dashboard_root = repo_root / "sova" / "dashboard"
        frontend_paths = list(dashboard_root.rglob("*.html")) + list(dashboard_root.rglob("*.js"))
        for path in frontend_paths:
            if "__pycache__" in path.parts:
                continue
            text = read_text_or_none(path)
            if text is None:
                continue
            if _STRAGGLER_JS_PATTERN.search(text):
                offenders.append(str(path.relative_to(repo_root)))

        assert not offenders, f"Straggler priority table(s) found outside the registry: {offenders}"
