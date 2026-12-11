"""A shrink-only ceiling on private-name patches in the start_agent and finalize tests (#1680).

A test that patches ``_create_task_run`` or ``_wait_and_finalize`` passes whether or not a run row is written, and
breaks when ``start_agent()`` is split even though its behaviour is unchanged. New tests there use the
``project_agents``, ``fake_runtime`` and ``fake_gh`` fixtures and assert on the ``TaskRun`` row and the handoff file
instead. Each file lists the private names it may still patch, exactly: the list may only shrink, so remove an
entry when a rewrite removes its patch and never add one (the same convention as the import-layering baseline). A
list, not a count, so replacing the one permitted patch with another private one fails too.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent

ALLOWED_PRIVATE_PATCHES: dict[str, list[str]] = {
    "test_agent_lifecycle_start.py": [],
    "test_agent_lifecycle_finalize.py": ["_DB_TERMINAL_POLL_INTERVAL"],
}

_PATCHERS = frozenset({"patch", "object", "setattr"})
_MOCK_MODULES = frozenset({"unittest.mock", "mock"})
# The keyword each patcher's first and second argument can also be passed as.
_KEYWORDS = {"patch": ("target", None), "object": ("target", "attribute"), "setattr": ("target", "name")}


def _string(node: ast.expr) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _argument(node: ast.Call, position: int, keyword: str | None) -> ast.expr | None:
    if len(node.args) > position:
        return node.args[position]
    return next((kw.value for kw in node.keywords if keyword is not None and kw.arg == keyword), None)


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _multiple_names(node: ast.Call) -> list[str]:
    """The attributes ``patch.multiple(target, _x=..., **{"_y": ...})`` replaces."""
    names = [kw.arg for kw in node.keywords if kw.arg is not None]
    for kw in node.keywords:
        if kw.arg is None and isinstance(kw.value, ast.Dict):
            names += [key for key in map(_string, filter(None, kw.value.keys)) if key is not None]
    return names


def private_patch_targets(source: str) -> list[str]:
    """The private names *source* patches: ``patch("m._x")``, ``patch.object(m, "_x")``, ``setattr`` and
    ``patch.multiple(m, _x=...)`` alike.

    Positional or keyword targets, and ``patch`` under an alias (``from unittest.mock import patch as replace``).
    """
    tree = ast.parse(source)
    patch_names = {"patch"} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module in _MOCK_MODULES
        for alias in node.names
        if alias.name == "patch" and alias.asname
    }
    targets = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
            continue
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name == "multiple":  # mock.patch.multiple, under any module alias
                targets += [target for target in _multiple_names(node) if _is_private(target)]
                continue
        else:
            name = "patch" if node.func.id in patch_names else node.func.id
        if name not in _PATCHERS:
            continue
        first_keyword, second_keyword = _KEYWORDS[name]
        first = _argument(node, 0, first_keyword)
        second = _argument(node, 1, second_keyword)
        dotted = _string(first) if first is not None else None
        if dotted is not None and name in ("patch", "setattr"):
            target = dotted.rsplit(".", 1)[-1]  # patch("m._x"), monkeypatch.setattr("m._x", ...)
        elif second is not None and (attribute := _string(second)) is not None:
            target = attribute  # patch.object(m, "_x"), monkeypatch.setattr(m, "_x", ...)
        else:
            continue
        if _is_private(target):
            targets.append(target)
    return targets


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('patch("sova.runs.lifecycle._create_task_run")', ["_create_task_run"]),
        ('patch.object(agent_lifecycle, "_wait_and_finalize", new_callable=AsyncMock)', ["_wait_and_finalize"]),
        (
            'monkeypatch.setattr(agent_lifecycle, "_transition_to_in_progress", AsyncMock())',
            ["_transition_to_in_progress"],
        ),
        ('monkeypatch.setattr("sova.runs.db._finalize_task_run", stub)', ["_finalize_task_run"]),
        ('patch.object(agent_lifecycle, "spawn_direct", spawn)', []),
        ('patch("sova.runs.lifecycle.OutputWriter")', []),
        ('patch.object(Proc, "__init__")', []),
        ('patch(target="sova.runs.lifecycle._create_task_run")', ["_create_task_run"]),
        ('patch.object(agent_lifecycle, attribute="_wait_and_finalize")', ["_wait_and_finalize"]),
        (
            'from unittest.mock import patch as replace\nreplace("sova.runs.lifecycle._create_task_run")',
            ["_create_task_run"],
        ),
        ("patch.multiple(agent_lifecycle, _wait_and_finalize=stub, spawn_direct=spawn)", ["_wait_and_finalize"]),
        (
            'mock.patch.multiple("sova.runs.lifecycle", **{"_create_task_run": stub, "OutputWriter": w})',
            ["_create_task_run"],
        ),
    ],
)
def test_private_patch_targets(source: str, expected: list[str]) -> None:
    assert private_patch_targets(source) == expected


@pytest.mark.parametrize("name", sorted(ALLOWED_PRIVATE_PATCHES))
def test_only_the_allowed_private_names_are_patched(name: str) -> None:
    # Occurrences, not membership: a second patch of an allowed name is a new private patch too.
    patched = Counter(private_patch_targets((TESTS_DIR / name).read_text(encoding="utf-8")))
    allowed = Counter(ALLOWED_PRIVATE_PATCHES[name])

    added = sorted((patched - allowed).elements())
    assert not added, (
        f"{name} patches private names it may not: {added}. Test through project_agents, fake_runtime and fake_gh, "
        "and assert on the TaskRun row and the handoff file instead"
    )
    removed = sorted((allowed - patched).elements())
    assert not removed, f"{name} no longer patches {removed}: remove them from ALLOWED_PRIVATE_PATCHES"
