"""The comment and docstring standard (issue #1742) has one wording in every file that states it."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_COMMANDS = _ROOT / "sova" / "commands" / "data" / "commands"
_FILES = [_COMMANDS / "develop.md", _COMMANDS / "review.md", _COMMANDS / "simplify.md"]
_FILES += [_ROOT / "templates" / "AGENTS.md", _ROOT / "AGENTS.md"]
_LABEL = "- **Comments and docstrings**:"


def test_the_standard_is_worded_identically_everywhere() -> None:
    statements = {
        path.relative_to(_ROOT).as_posix(): [
            line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(_LABEL)
        ]
        for path in _FILES
    }
    assert all(len(lines) == 1 for lines in statements.values()), statements
    assert len({lines[0] for lines in statements.values()}) == 1, statements
