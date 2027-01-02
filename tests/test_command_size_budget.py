"""Shrink-only size caps for the distributable commands and skills.

A command or skill is loaded whole into an agent's context, so one that grows without a limit costs every run. A file
over the default limit holds a cap in `_COMMAND_CAPS` or `_SKILL_CAPS`. It fails over its cap, and also more than
`_SLACK_CHARS` under it: every cut must lower the cap in the same diff, or a later PR could fill the freed room
unnoticed.

A PR that adds text to a capped file offsets it within the cap or raises the cap with a stated reason in the same diff;
review enforces the reason. `test_instruction_surface_budget.py` owns rules, guidelines and `CLAUDE.md`. Size is
characters of the decoded text, not bytes.
"""

from __future__ import annotations

from pathlib import Path

from sova.utils.files import read_text_or_none

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMMANDS_DIR = _REPO_ROOT / "sova" / "commands" / "data" / "commands"
_SKILLS_DIR = _REPO_ROOT / "sova" / "commands" / "data" / "skills"

_DEFAULT_COMMAND_CAP = 12_000
_DEFAULT_SKILL_CAP = 8_000
# How far under its cap a capped file may sit before the cap must come down.
_SLACK_CHARS = 1_000

# Command file name -> cap. Only files over _DEFAULT_COMMAND_CAP belong here. Lower an entry in
# the same diff as any cut, and delete it once the file is at or under the default.
_COMMAND_CAPS: dict[str, int] = {
    # Raised for the closing summary, the `SOVA_OPERATOR_START` identity exception, dependency-bot and CI-fix rules
    # (#1322, #1176), declined-thread replies (#1669), `sova pr set-body` (#1724), the CI wait's exit 1 (#1777), the
    # guarded fast check (#1862) and the per-call token line (#1867).
    "address-pr.md": 42_850,
    "find-task.md": 15_500,
    # Raised from the #1363 target of 24,000 by 2,500 for folding open issues before filing: the fold search,
    # the fold comment posted only after confirmation, and the separate `folded=` and `deferred=` tracker
    # fields that keep fold targets and cap deferrals out of the created-issue and disclosure paths.
    "health-audit.md": 26_500,
    # Raised for the full-suite label and 4 CI-wait calls (#1703), and for the one FAILED line that stops the cleanup
    # (#1870).
    "integrate-pr.md": 30_400,
    # Raised for `--push-checks` (#1703) and the per-call token (#1867).
    "pr.md": 23_400,
    # Raised for the Test Coverage check (#1383), the most-repeated-rules pass (#1361), the full and the fast check
    # (#1455), the Issue Acceptance Criteria bullet and the Autonomous Run Limits bullet (#1716).
    "review.md": 13_400,  # raised: #1742 +200 (comments), #1816 +300 (tests), #1787 +100 (no public vulnerability)
    # Raised for the most-repeated-rules pass and the double-dash check (#1361), the per-criterion acceptance check
    # (#1418), and the decoding and post guards (#1439).
    "review-pr.md": 25_300,  # #1816 raised this by 450 for the two-sided rule on tests (missing and redundant)
}
# Skill directory name -> cap for its SKILL.md. Only skills over _DEFAULT_SKILL_CAP belong here.
_SKILL_CAPS: dict[str, int] = {
    # Raised for "Before Filing a New Issue", the rule that triage adds `agent:*` labels (#1361) and the declined offer
    # to fix on the branch (#1787).
    "issue-template": 9_150,
}


def _size(path: Path) -> int:
    text = read_text_or_none(path)
    assert text is not None, f"{path} is missing or not valid UTF-8"
    return len(text)


def check_caps(sizes: dict[str, int], caps: dict[str, int], default_cap: int, *, kind: str) -> list[str]:
    """Every way `sizes` (name -> measured chars) breaks the shrink-only rule against `caps`."""
    problems = []
    for name, size in sorted(sizes.items()):
        cap = caps.get(name)
        if cap is None:
            if size > default_cap:
                problems.append(
                    f"{kind} {name} is {size} chars, over the default cap of {default_cap}: cut it, or add a "
                    "cap entry for it in the same diff with a stated reason"
                )
        elif size <= default_cap:
            problems.append(
                f"{kind} {name} is {size} chars, at or under the default cap of {default_cap}: delete its cap entry"
            )
        elif size > cap:
            problems.append(
                f"{kind} {name} is {size} chars, over its cap of {cap}: cut it, or raise the cap with a stated reason"
            )
        elif cap - size > _SLACK_CHARS:
            problems.append(
                f"{kind} {name} is {size} chars, {cap - size} under its cap of {cap}: "
                f"lower the cap to at most {size + _SLACK_CHARS}"
            )
    problems.extend(
        f"{kind} {name} has a cap entry but no such file: remove the stale entry"
        for name in sorted(set(caps) - set(sizes))
    )
    return problems


def _command_sizes() -> dict[str, int]:
    return {path.name: _size(path) for path in sorted(_COMMANDS_DIR.glob("*.md"))}


def _skill_sizes(skills_dir: Path = _SKILLS_DIR) -> dict[str, int]:
    """SKILL.md size per skill directory. A directory with no SKILL.md is not a skill yet, so it is skipped."""
    return {path.parent.name: _size(path) for path in sorted(skills_dir.glob("*/SKILL.md"))}


def test_every_command_is_within_its_cap() -> None:
    sizes = _command_sizes()
    assert sizes, f"no commands found in {_COMMANDS_DIR}"
    problems = check_caps(sizes, _COMMAND_CAPS, _DEFAULT_COMMAND_CAP, kind="command")
    assert not problems, "\n".join(problems)


def test_every_skill_is_within_its_cap() -> None:
    sizes = _skill_sizes()
    assert sizes, f"no SKILL.md files found in {_SKILLS_DIR}"
    problems = check_caps(sizes, _SKILL_CAPS, _DEFAULT_SKILL_CAP, kind="skill")
    assert not problems, "\n".join(problems)


class TestCheckCaps:
    """The rule itself, against synthetic sizes, so a regression in it cannot hide behind today's files."""

    def test_file_at_default_without_entry_passes(self) -> None:
        assert check_caps({"a.md": 12_000}, {}, 12_000, kind="command") == []

    def test_file_over_default_without_entry_fails_naming_size_and_default(self) -> None:
        (problem,) = check_caps({"a.md": 12_001}, {}, 12_000, kind="command")
        assert "a.md" in problem
        assert "12001" in problem
        assert "12000" in problem

    def test_entry_for_file_at_or_under_default_is_stale(self) -> None:
        assert check_caps({"a.md": 12_000}, {"a.md": 12_500}, 12_000, kind="command")
        assert check_caps({"a.md": 100}, {"a.md": 12_500}, 12_000, kind="command")

    def test_entry_for_missing_file_is_stale(self) -> None:
        (problem,) = check_caps({}, {"gone.md": 20_000}, 12_000, kind="command")
        assert "gone.md" in problem
        assert "no such file" in problem

    def test_file_over_its_cap_fails(self) -> None:
        (problem,) = check_caps({"a.md": 20_001}, {"a.md": 20_000}, 12_000, kind="command")
        assert "a.md" in problem
        assert "20001" in problem
        assert "20000" in problem

    def test_file_exactly_at_its_cap_passes(self) -> None:
        assert check_caps({"a.md": 20_000}, {"a.md": 20_000}, 12_000, kind="command") == []

    def test_cap_exactly_slack_above_size_passes(self) -> None:
        assert check_caps({"a.md": 20_000}, {"a.md": 21_000}, 12_000, kind="command") == []

    def test_cap_one_char_more_than_slack_above_size_fails(self) -> None:
        (problem,) = check_caps({"a.md": 20_000}, {"a.md": 21_001}, 12_000, kind="command")
        assert "lower the cap to at most 21000" in problem

    def test_skill_default_is_applied_per_kind(self) -> None:
        assert check_caps({"s": 8_000}, {}, 8_000, kind="skill") == []
        assert check_caps({"s": 8_001}, {}, 8_000, kind="skill")
