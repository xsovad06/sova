"""A shrink-only ceiling on private-name patches in the start_agent and finalize tests (#1680).

A test that patches ``_create_task_run`` or ``_wait_and_finalize`` passes whether or not a run row is written, and
breaks when ``start_agent()`` is split even though its behaviour is unchanged. New tests there use the
``project_agents``, ``fake_runtime`` and ``fake_gh`` fixtures and assert on the ``TaskRun`` row and the handoff file
instead. Each ceiling may only go down: lower it when a rewrite removes patches, never raise it (the same convention
as the import-layering baseline).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent

CEILINGS = {
    "test_agent_lifecycle_start.py": 0,
    "test_agent_lifecycle_finalize.py": 1,
}

_PATCHERS = frozenset({"patch", "object", "setattr"})


def _string(node: ast.expr) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def private_patch_targets(source: str) -> list[str]:
    """The private names *source* patches: ``patch("m._x")``, ``patch.object(m, "_x")`` and ``setattr`` alike."""
    targets = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        if name not in _PATCHERS or not node.args:
            continue
        dotted = _string(node.args[0])
        if dotted is not None and name in ("patch", "setattr"):
            target = dotted.rsplit(".", 1)[-1]  # patch("m._x"), monkeypatch.setattr("m._x", ...)
        elif len(node.args) >= 2 and (attribute := _string(node.args[1])) is not None:
            target = attribute  # patch.object(m, "_x"), monkeypatch.setattr(m, "_x", ...)
        else:
            continue
        if target.startswith("_") and not target.startswith("__"):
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
    ],
)
def test_private_patch_targets(source: str, expected: list[str]) -> None:
    assert private_patch_targets(source) == expected


@pytest.mark.parametrize("name", sorted(CEILINGS))
def test_private_patches_stay_under_the_ceiling(name: str) -> None:
    count = len(private_patch_targets((TESTS_DIR / name).read_text(encoding="utf-8")))

    assert count <= CEILINGS[name], (
        f"{name} patches {count} private names, above its ceiling of {CEILINGS[name]}: test through project_agents, "
        "fake_runtime and fake_gh, and assert on the TaskRun row and the handoff file instead"
    )
    assert count == CEILINGS[name], f"{name} now patches {count} private names: lower its ceiling to {count}"
