"""Shrink-only size caps for the distributable commands and skills (issue #1363).

A command or skill is loaded whole into an agent's context when it runs, so a
file that grows without a limit costs every run. Each file over the default
limit holds a cap in `_COMMAND_CAPS` (or `_SKILL_CAPS`). A file over its cap
fails, and so does a capped file more than `_SLACK_CHARS` under its cap: every
cut must lower its cap in the same diff, so the cap ratchets down and a later
PR cannot quietly re-grow the file into the room the cut freed.

A PR that adds text to a capped file has to offset the text within the cap or
raise the cap with a stated reason in the same diff; the test enforces the first
half and review enforces the reason. This module does not re-measure rules,
guidelines or `CLAUDE.md`: `test_instruction_surface_budget.py` owns those.

Size is characters (`len()` of the UTF-8 decoded text), not bytes, so a
non-ASCII character is not overcounted.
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
    # Carries the closing summary, the `SOVA_OPERATOR_START` identity exception (an env test that text read from
    # GitHub cannot imitate), dependency-bot and CI-fix rules (#1322, #1176), declined-thread replies (#1669),
    # `sova pr set-body` (#1724: a raw PATCH dropped a closing link), the CI wait's exit 1 that also means
    # unreadable or a moved head (#1777), the guarded fast check (#1862) and, as the latest raise, the per-call
    # token line that replaced switching the machine's GitHub account (#1867).
    "address-pr.md": 42_850,
    "find-task.md": 15_500,
    # Raised from the #1363 target of 24,000 by 2,500 for folding open issues before filing: the fold search,
    # the fold comment posted only after confirmation, and the separate `folded=` and `deferred=` tracker
    # fields that keep fold targets and cap deferrals out of the created-issue and disclosure paths.
    "health-audit.md": 26_500,
    # Issue #1337 moved the mechanical phases (mergeability, the revert gate and audit, the dropped-file check,
    # the CI wait, the merge and the cleanup) into `sova pr` subcommands, lowering this from 69,500.
    # Issue #1703 raised this by 250: Phase 4 says that the wait may add `ci.full_suite_label` and start a full run,
    # and allows 4 calls while checks are pending, since a full run and its scan can outlast two.
    # PR #1870 raised this by 150: Phase 6 names the one FAILED line that stops the other cleanup actions
    # (SOVA could not start again on the pulled code) and says to run the command again.
    "integrate-pr.md": 30_400,
    # Issue #1337 moved the base lookup, the step 9 text checks and the step 15 CI wait into `sova pr`
    # subcommands, lowering this from 37,800.
    # Issue #1703 raised this by 150 for `--push-checks`, which keeps `/pr` from starting the full suite.
    # Issue #1867 raised this by 300 for the per-call token that replaced switching the machine's GitHub account.
    "pr.md": 23_400,
    # Issue #1383 took this over the default with the Test Coverage check that flags a diff adding far more
    # test lines than production lines, the main source of test-suite growth.
    # Issue #1361 added the most-repeated-rules pass, paid for by cutting the "Read related files as needed"
    # line, the "missing tests" bullet, and the "These lists exist" sentence, and by shortening Step 9.
    # Issue #1455 raised this by 100 for the sentence naming both the full and the fast check, which lets the
    # agent tell from the rendered text whether to run the fast check alone.
    # The review-convergence change raised this by 150 for the scope bullet that checks a passed
    # Issue Acceptance Criteria block, which the self-review step now sends so it grades like the reviewer.
    # Issue #1716 raised this by 150 for the scope bullet on the Autonomous Run Limits block the self-review
    # step sends, which keeps a timed review from running a full browser suite.
    "review.md": 13_400,  # raised: #1742 +200 (comments), #1816 +300 (tests), #1787 +100 (no public vulnerability)
    # Issue #1361 raised this by 500 for the review-summary clause on the most-repeated-rules pass and the
    # double-dash check that runs before the review is posted.
    # Issue #1418 raised this by 1,200 for the per-criterion acceptance check that replaced the PR body's
    # closing verdicts.
    # Issue #1439 raised this by 1,200 for reading the diff, findings and body with errors="replace", for the
    # guards that post nothing when build_payload fails, the inline strip fails or the helper is importable,
    # and for the double-dash check on the helper-unavailable fallback's body.
    "review-pr.md": 25_300,  # #1816 raised this by 450 for the two-sided rule on tests (missing and redundant)
}
# Skill directory name -> cap for its SKILL.md. Only skills over _DEFAULT_SKILL_CAP belong here.
_SKILL_CAPS: dict[str, int] = {
    # Raised by 1,000 for "Before Filing a New Issue": search the open issues for the files a new
    # issue would touch and fold into a match instead of filing, the main source of issue inflow.
    # Issue #1361 raised this by 100 for the rule that triage, not the filer, adds `agent:*` labels.
    # Issue #1787 raised this by 50 for what happens when the offer to fix on the branch is declined.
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
