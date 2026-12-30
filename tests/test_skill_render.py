"""Tests for sova/commands/skill_render.py: rendering commands/*.md as Codex SKILL.md packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from sova.commands.catalog import CommandEntry
from sova.commands.manifest import MANIFEST_FILENAME
from sova.commands.skill_render import (
    SKILL_NAME_PREFIX,
    SkillRenderError,
    materialize_combined_skill_sources,
    render_codex_skill,
    render_codex_skills,
)


def _write_command(
    commands_dir: Path,
    filename: str,
    *,
    name: str,
    description: str = "A command.",
    body: str = "Do the thing.",
    runtimes: str | None = None,
) -> None:
    lines = ["---", f"name: {name}", f"description: {description}", "user-invocable: true"]
    if runtimes is not None:
        lines.append(f"runtimes: {runtimes}")
    lines += ["---", body, ""]
    (commands_dir / filename).write_text("\n".join(lines), encoding="utf-8")


class TestRenderCodexSkill:
    def test_unknown_workflow_reference_raises(self, tmp_path: Path) -> None:
        """A `name` workflow reference to a command not in skill_names must fail loudly, not ship."""
        _write_command(tmp_path, "foo.md", name="foo", body="Run the `bar` workflow to continue.")
        entry = CommandEntry(
            name="foo", description="d", category="core", user_invocable=True, path=tmp_path / "foo.md"
        )

        with pytest.raises(SkillRenderError, match="workflow reference"):
            render_codex_skill(entry, skill_names=[])

    def test_backticked_cross_reference_keeps_its_argument_hint(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "foo.md", name="foo", body="Run `/bar <PR_NUMBER>` to resume.")
        entry = CommandEntry(
            name="foo", description="d", category="core", user_invocable=True, path=tmp_path / "foo.md"
        )

        rendered = render_codex_skill(entry, skill_names=["bar"])

        assert f"Run the `{SKILL_NAME_PREFIX}bar` skill <PR_NUMBER> to resume." in rendered
        assert "`the `" not in rendered

    def test_trailing_command_word_is_absorbed(self, tmp_path: Path) -> None:
        """ "Follow the `/bar` command workflow" must not leave a dangling "skill command"."""
        _write_command(tmp_path, "foo.md", name="foo", body="Follow the `/bar` command workflow.")
        entry = CommandEntry(
            name="foo", description="d", category="core", user_invocable=True, path=tmp_path / "foo.md"
        )

        rendered = render_codex_skill(entry, skill_names=["bar"])

        assert f"Follow the `{SKILL_NAME_PREFIX}bar` skill workflow." in rendered
        assert "skill command" not in rendered

    def test_unknown_placeholder_in_description_raises(self, tmp_path: Path) -> None:
        """A description idiom no substitution covers must fail loudly, not ship into the frontmatter."""
        description = "Does {{ some_new_var }} things."
        _write_command(tmp_path, "foo.md", name="foo", description=description)
        entry = CommandEntry(
            name="foo",
            description=description,
            category="core",
            user_invocable=True,
            path=tmp_path / "foo.md",
        )

        with pytest.raises(SkillRenderError, match="placeholder"):
            render_codex_skill(entry, skill_names=[])

    def test_description_already_quoted_in_frontmatter_is_not_double_quoted(self, tmp_path: Path) -> None:
        raw_description = "Does foo: things, and more."
        _write_command(tmp_path, "foo.md", name="foo", description=f'"{raw_description}"', body="Body.")
        entry = CommandEntry(
            name="foo",
            description=f'"{raw_description}"',
            category="core",
            user_invocable=True,
            path=tmp_path / "foo.md",
        )

        rendered = render_codex_skill(entry, skill_names=[])

        assert rendered.count('"') == 2
        assert f'description: "{raw_description}"' in rendered

    def test_no_frontmatter_raises(self, tmp_path: Path) -> None:
        (tmp_path / "bad.md").write_text("No frontmatter here.\n", encoding="utf-8")
        entry = CommandEntry(
            name="bad", description="d", category="core", user_invocable=True, path=tmp_path / "bad.md"
        )

        with pytest.raises(SkillRenderError):
            render_codex_skill(entry, skill_names=[])


class TestAssertFullyRendered:
    def test_uncovered_placeholder_raises(self) -> None:
        from sova.commands.skill_render import _assert_fully_rendered

        with pytest.raises(SkillRenderError, match="placeholder"):
            _assert_fully_rendered("foo", "still has {{ some_new_var }} in it")

    def test_uncovered_backticked_command_reference_raises(self) -> None:
        """A backticked `/bar` that survived every rewrite pass must fail loudly, never ship."""
        from sova.commands.skill_render import _assert_fully_rendered

        with pytest.raises(SkillRenderError, match="command reference"):
            _assert_fully_rendered("foo", "run `/bar` first")

    def test_bare_reference_inside_inline_code_span_does_not_raise(self) -> None:
        """A longer inline-code example (a URL path, not a command) must not false-positive."""
        from sova.commands.skill_render import _assert_fully_rendered

        assert _assert_fully_rendered("foo", "see `gh api repos/.../pulls/<N>/comments`") is None

    def test_description_label_appears_in_error(self) -> None:
        from sova.commands.skill_render import _assert_fully_rendered

        with pytest.raises(SkillRenderError, match="description"):
            _assert_fully_rendered("foo", "still has $ARGUMENTS in it", label="description")


class TestRenderCodexSkills:
    def test_claude_only_command_is_excluded(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "foo.md", name="foo")
        _write_command(tmp_path, "claude-only.md", name="claude-only", runtimes="claude-code")

        rendered = render_codex_skills(tmp_path)

        assert "foo" in rendered
        assert "claude-only" not in rendered

    def test_codex_restricted_command_is_included(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "codex-only.md", name="codex-only", runtimes="codex")

        rendered = render_codex_skills(tmp_path)

        assert "codex-only" in rendered

    def test_duplicate_frontmatter_name_raises(self, tmp_path: Path) -> None:
        """Two different canonical files declaring the same frontmatter `name:` must not silently collide."""
        _write_command(tmp_path, "foo.md", name="dup")
        _write_command(tmp_path, "foo2.md", name="dup")

        with pytest.raises(SkillRenderError, match="duplicate"):
            render_codex_skills(tmp_path)


class TestMaterializeCombinedSkillSources:
    def test_name_collision_raises(self, tmp_path: Path) -> None:
        standalone = tmp_path / "skills"
        skill_dir = standalone / "foo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: foo\n---\nHand-authored.\n", encoding="utf-8")

        scratch = tmp_path / "scratch"
        with pytest.raises(SkillRenderError, match="collision"):
            materialize_combined_skill_sources(standalone, {"foo": "---\nname: sova-foo\n---\nBody.\n"}, scratch)

    def test_standalone_skill_squatting_the_reserved_prefix_raises(self, tmp_path: Path) -> None:
        """A standalone directory whose *name already carries the reserved prefix* (e.g.
        `skills/sova-foo/`) is rejected up front, before the ordinary collision check even
        runs: it isn't actually a command-derived skill, it's a standalone one squatting on
        a namespace reserved for command-derived output (issue #1136 finding)."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "sova-foo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: sova-foo\n---\nHand-authored.\n", encoding="utf-8")

        scratch = tmp_path / "scratch"
        with pytest.raises(SkillRenderError, match="reserved"):
            materialize_combined_skill_sources(
                standalone, {"foo": "---\nname: sova-foo\n---\nBody.\n"}, scratch, name_prefix="sova-"
            )

    def test_missing_manifest_does_not_silently_drop_unchanged_managed_content(self, tmp_path: Path) -> None:
        """A manifest lost to corruption or manual deletion must not be read as positive
        evidence the on-disk content is foreign: that would silently and permanently
        exclude a SOVA-managed skill from every future sync, with no way for even --force
        to recover it, since the exclusion happens before update_skills() ever sees the
        entry (issue #1136 finding). When the on-disk content still matches what would be
        rendered today, there's nothing to distinguish it from SOVA's own prior output, so
        it must flow through rather than being skipped."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "a-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: a-skill\n---\nUnchanged body.\n", encoding="utf-8")

        existing_target = tmp_path / "installed"
        existing_skill = existing_target / "a-skill"
        existing_skill.mkdir(parents=True)
        (existing_skill / "SKILL.md").write_text("---\nname: a-skill\n---\nUnchanged body.\n", encoding="utf-8")
        # No manifest file at all: simulates a deleted/corrupted .sova-manifest.json.

        scratch = tmp_path / "scratch"
        materialize_combined_skill_sources(
            standalone, {}, scratch, name_prefix="sova-", existing_target_dir=existing_target
        )

        assert (scratch / "a-skill" / "SKILL.md").read_text(encoding="utf-8") == (
            "---\nname: a-skill\n---\nUnchanged body.\n"
        )

    def test_does_not_skip_a_standalone_skill_sova_already_manages(self, tmp_path: Path) -> None:
        """A bare-named standalone skill lands at the same path on every sync (issue #1136): a
        second sync must not mistake its own prior install for pre-existing hand-authored content,
        or it would never be able to update itself again."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "design-taste"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: design-taste\n---\nUpdated body.\n", encoding="utf-8")

        existing_target = tmp_path / "installed"
        existing_skill = existing_target / "design-taste"
        existing_skill.mkdir(parents=True)
        (existing_skill / "SKILL.md").write_text("---\nname: design-taste\n---\nStale body.\n", encoding="utf-8")
        (existing_target / MANIFEST_FILENAME).write_text(
            '{"version": 1, "commands": {"design-taste/SKILL.md": {"hash": "x", "managed": true}}}',
            encoding="utf-8",
        )

        scratch = tmp_path / "scratch"
        materialize_combined_skill_sources(
            standalone, {}, scratch, name_prefix="sova-", existing_target_dir=existing_target
        )

        assert (scratch / "design-taste" / "SKILL.md").read_text(encoding="utf-8") == (
            "---\nname: design-taste\n---\nUpdated body.\n"
        )

    def test_name_prefix_does_not_reach_standalone_frontmatter_name(self, tmp_path: Path) -> None:
        """A standalone skill is a different artifact class: it installs bare even when
        extra (command-derived) entries in the same call get name_prefix (issue #1136)."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "hand-authored"
        skill_dir.mkdir(parents=True)
        skill_dir_name = "hand-authored"
        (skill_dir / "SKILL.md").write_text(f"---\nname: {skill_dir_name}\n---\nBody.\n", encoding="utf-8")

        scratch = tmp_path / "scratch"
        materialize_combined_skill_sources(standalone, {}, scratch, name_prefix="sova-")

        content = (scratch / "hand-authored" / "SKILL.md").read_text(encoding="utf-8")
        assert "name: hand-authored" in content
        assert "sova-" not in content

    def test_claude_only_frontmatter_keys_are_stripped(self, tmp_path: Path) -> None:
        """Codex has no tool-permission concept: allowed_tools is Claude-only noise, not useful metadata."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "hand-authored"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: hand-authored\nallowed_tools: Read, Grep\n---\nBody.\n", encoding="utf-8"
        )

        scratch = tmp_path / "scratch"
        materialize_combined_skill_sources(standalone, {}, scratch, name_prefix="sova-")

        content = (scratch / "hand-authored" / "SKILL.md").read_text(encoding="utf-8")
        assert "allowed_tools" not in content
        assert "name: hand-authored" in content
        assert "Body." in content

    def test_sibling_file_raises_instead_of_being_silently_dropped(self, tmp_path: Path) -> None:
        """A SKILL.md referencing a sibling file must not ship a package missing that file."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "multi-file"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: multi-file\n---\nSee checklist.md.\n", encoding="utf-8")
        (skill_dir / "checklist.md").write_text("The checklist.\n", encoding="utf-8")

        scratch = tmp_path / "scratch"
        with pytest.raises(SkillRenderError, match="checklist.md"):
            materialize_combined_skill_sources(standalone, {}, scratch)

    def test_frontmatter_name_directory_mismatch_raises(self, tmp_path: Path) -> None:
        """A declared name that disagrees with its directory would otherwise reach the installed tree unnoticed."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "hand-authored"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: something-else\n---\nBody.\n", encoding="utf-8")

        scratch = tmp_path / "scratch"
        with pytest.raises(SkillRenderError, match="does not match"):
            materialize_combined_skill_sources(standalone, {}, scratch, name_prefix="sova-")

    def test_standalone_skill_unrendered_idiom_raises(self, tmp_path: Path) -> None:
        """A standalone skill using an unresolvable {{ var }} must fail loudly, not ship verbatim."""
        standalone = tmp_path / "skills"
        skill_dir = standalone / "hand-authored"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: hand-authored\n---\nUse {{ some_new_var }} here.\n", encoding="utf-8"
        )

        scratch = tmp_path / "scratch"
        with pytest.raises(SkillRenderError, match="placeholder"):
            materialize_combined_skill_sources(standalone, {}, scratch)


class TestRenderSelfSkills:
    def test_renders_combined_tree_with_manifest(self, tmp_path: Path) -> None:
        """A full self-render produces one manifest covering both command-derived and standalone skills."""
        from sova.commands.skill_render import render_self_skills

        commands_dir = tmp_path / "commands"
        commands_dir.mkdir()
        _write_command(commands_dir, "foo.md", name="foo")

        standalone_dir = tmp_path / "skills"
        skill_dir = standalone_dir / "bar"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: bar\n---\nBody.\n", encoding="utf-8")

        target = tmp_path / ".agents" / "skills"
        result = render_self_skills(root=tmp_path, target_dir=target)

        assert result.installed == 2
        assert (target / "sova-foo" / "SKILL.md").is_file()
        assert (target / "bar" / "SKILL.md").is_file()
        assert (target / ".sova-manifest.json").is_file()


class TestFrontmatterNameLineRePinned:
    """python:S8786 regex-DoS avoidance pinning for _parse_frontmatter_name_line (issue #1193)."""

    def _declared_name(self, line: str) -> str | None:
        from sova.commands.skill_render import _parse_frontmatter_name_line

        return _parse_frontmatter_name_line(line.rstrip())

    def test_single_quoted_name(self) -> None:
        assert self._declared_name("name: 'foo'") == "foo"
