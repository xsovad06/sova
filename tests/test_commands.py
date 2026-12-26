"""Tests for SOVA command distribution and adaptation system."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def one_log_event(mock_info: MagicMock, event: str) -> dict[str, object]:
    """Return the kwargs of the single `event` logged through `mock_info`."""
    calls = [call for call in mock_info.call_args_list if call.args and call.args[0] == event]
    assert len(calls) == 1
    return calls[0].kwargs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def canonical_dir(tmp_path: Path) -> Path:
    """Create a fake canonical commands directory with sample commands."""
    cmd_dir = tmp_path / "canonical"
    cmd_dir.mkdir()

    # A core workflow command with template variables
    (cmd_dir / "develop.md").write_text(
        "---\n"
        "name: develop\n"
        "description: Develop a feature.\n"
        "user-invocable: true\n"
        "category: core\n"
        "---\n"
        "\n"
        "Run `{{ lint_cmd }}` to lint.\n"
        "Run `{{ test_cmd }}` to test.\n"
        "Scopes: {{ scopes }}\n"
    )

    # An autonomous-only command
    (cmd_dir / "review-pr.md").write_text(
        "---\nname: review-pr\ndescription: Review a PR.\nuser-invocable: true\n"
        "category: autonomous\n---\n\nReview it.\n"
    )

    # A project management command (no template vars)
    (cmd_dir / "standup.md").write_text(
        "---\n"
        "name: standup\n"
        "description: Daily standup.\n"
        "user-invocable: true\n"
        "category: management\n"
        "---\n"
        "\n"
        "Show standup.\n"
    )

    return cmd_dir


@pytest.fixture
def target_dir(tmp_path: Path) -> Path:
    """Create a fake target project commands directory."""
    cmd_dir = tmp_path / "target" / ".claude" / "commands"
    cmd_dir.mkdir(parents=True)
    return cmd_dir


# ---------------------------------------------------------------------------
# catalog.py: command discovery and classification
# ---------------------------------------------------------------------------


class TestCatalog:
    def test_discover_commands(self, canonical_dir: Path) -> None:
        """discover() finds all .md files with valid frontmatter."""
        from sova.commands.catalog import discover

        commands = discover(canonical_dir)
        assert len(commands) == 3
        names = {c.name for c in commands}
        assert names == {"develop", "review-pr", "standup"}

    def test_command_entry_fields(self, canonical_dir: Path) -> None:
        """CommandEntry has expected fields from frontmatter."""
        from sova.commands.catalog import discover

        commands = {c.name: c for c in discover(canonical_dir)}
        dev = commands["develop"]
        assert dev.description == "Develop a feature."
        assert dev.category == "core"
        assert dev.user_invocable is True
        assert dev.path == canonical_dir / "develop.md"

    def test_discover_skips_non_md(self, tmp_path: Path) -> None:
        """discover() ignores non-.md files."""
        from sova.commands.catalog import discover

        (tmp_path / "readme.txt").write_text("not a command")
        (tmp_path / "valid.md").write_text(
            "---\nname: valid\ndescription: ok\nuser-invocable: true\ncategory: core\n---\nContent.\n"
        )
        commands = discover(tmp_path)
        assert len(commands) == 1
        assert commands[0].name == "valid"

    def test_discover_skips_missing_frontmatter(self, tmp_path: Path) -> None:
        """discover() skips .md files without valid YAML frontmatter."""
        from sova.commands.catalog import discover

        (tmp_path / "bad.md").write_text("# No frontmatter here\nJust content.\n")
        commands = discover(tmp_path)
        assert len(commands) == 0

    def test_get_canonical_dir(self) -> None:
        """get_canonical_dir() returns the repo's commands/ directory."""
        from sova.commands.catalog import get_canonical_dir

        result = get_canonical_dir()
        assert result.name == "commands"
        assert result.is_dir()

    def test_classify_commands(self, canonical_dir: Path) -> None:
        """classify() groups commands by category."""
        from sova.commands.catalog import classify, discover

        commands = discover(canonical_dir)
        groups = classify(commands)
        assert "core" in groups
        assert "autonomous" in groups
        assert "management" in groups
        assert len(groups["core"]) == 1
        assert groups["core"][0].name == "develop"

    def test_parse_inputs_outputs(self, tmp_path: Path) -> None:
        """discover() parses inputs and outputs from YAML list frontmatter."""
        from sova.commands.catalog import discover

        (tmp_path / "cmd.md").write_text(
            "---\n"
            "name: cmd\n"
            "description: Test command\n"
            "user-invocable: true\n"
            "category: core\n"
            "inputs:\n"
            "  - issue_number\n"
            "  - branch_name\n"
            "outputs:\n"
            "  - files_changed\n"
            "  - test_results\n"
            "---\n"
            "\nContent.\n"
        )
        commands = discover(tmp_path)
        assert len(commands) == 1
        assert commands[0].inputs == ["issue_number", "branch_name"]
        assert commands[0].outputs == ["files_changed", "test_results"]

    def test_parse_empty_inputs_outputs(self, tmp_path: Path) -> None:
        """discover() handles commands without inputs/outputs gracefully."""
        from sova.commands.catalog import discover

        (tmp_path / "cmd.md").write_text(
            "---\nname: cmd\ndescription: No IO\nuser-invocable: true\ncategory: core\n---\nContent.\n"
        )
        commands = discover(tmp_path)
        assert len(commands) == 1
        assert commands[0].inputs == []
        assert commands[0].outputs == []

    def test_parse_yaml_simple_lists(self) -> None:
        """_parse_yaml_simple handles mixed scalar and list values."""
        from sova.commands.catalog import _parse_yaml_simple

        text = "name: test\ndescription: A test\ninputs:\n  - a\n  - b\noutputs:\n  - c\ncategory: core"
        result = _parse_yaml_simple(text)
        assert result["name"] == "test"
        assert result["inputs"] == ["a", "b"]
        assert result["outputs"] == ["c"]
        assert result["category"] == "core"


# ---------------------------------------------------------------------------
# templates.py: template rendering
# ---------------------------------------------------------------------------


class TestTemplates:
    def test_render_replaces_variables(self) -> None:
        """render_command() replaces template variables with config values."""
        from sova.commands.templates import render_command

        content = "Run `{{ lint_cmd }}` to lint.\nRun `{{ test_cmd }}` to test.\n"
        variables = {"lint_cmd": "ruff check .", "test_cmd": "pytest"}
        result = render_command(content, variables)
        assert "ruff check ." in result
        assert "pytest" in result
        assert "{{" not in result

    def test_render_preserves_unknown_variables(self) -> None:
        """render_command() leaves unknown variables as-is (undefined=keep)."""
        from sova.commands.templates import render_command

        content = "Run `{{ lint_cmd }}` and {{ unknown_var }}.\n"
        variables = {"lint_cmd": "make lint"}
        result = render_command(content, variables)
        assert "make lint" in result
        assert "{{ unknown_var }}" in result

    def test_render_empty_variables(self) -> None:
        """render_command() with empty dict returns original content."""
        from sova.commands.templates import render_command

        content = "No variables here.\n"
        result = render_command(content, {})
        assert result == content

    def test_build_variables_from_config(self) -> None:
        """build_variables() extracts template vars from ProjectConfig."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        variables = build_variables(cfg)
        assert variables["test_cmd"] == "pytest"
        assert variables["lint_cmd"] == "ruff check ."

    def test_build_variables_check_cmd_explicit(self) -> None:
        """build_variables() uses explicit check_cmd when configured."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .", check_cmd="make check")
        variables = build_variables(cfg)
        assert variables["check_cmd"] == "make check"

    def test_build_variables_check_cmd_fallback(self) -> None:
        """build_variables() composes check_cmd from lint + test when not set."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        variables = build_variables(cfg)
        assert variables["check_cmd"] == "ruff check . && pytest"

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"fast_check_cmd": "make ci-fast", "check_cmd": "make ci"}, "make ci-fast"),
            ({"check_cmd": "make ci"}, "make ci"),
            ({"lint_cmd": "ruff check .", "test_cmd": "pytest"}, "ruff check . && pytest"),
            ({"fast_check_cmd": "   ", "check_cmd": "make ci"}, "make ci"),
            (
                {"fast_check_cmd": "  ", "check_cmd": " ", "lint_cmd": "ruff check .", "test_cmd": "pytest"},
                "ruff check . && pytest",
            ),
        ],
    )
    def test_build_variables_fast_check_cmd(self, kwargs: dict[str, str], expected: str) -> None:
        """fast_check_cmd renders as configured, else falls back to the resolved check_cmd."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        assert build_variables(ProjectConfig(**kwargs))["fast_check_cmd"] == expected

    def test_build_variables_includes_scopes(self) -> None:
        """build_variables() includes scopes from config when available."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        variables = build_variables(cfg)
        assert "scopes" in variables

    def test_render_scopes_list(self) -> None:
        """render_command() handles scopes as a comma-separated string."""
        from sova.commands.templates import render_command

        content = "Scopes: {{ scopes }}\n"
        variables = {"scopes": "agent, dashboard, cli"}
        result = render_command(content, variables)
        assert "agent, dashboard, cli" in result

    def test_build_variables_includes_arguments_as_claude_literal_token(self) -> None:
        """{{ arguments }} must render as Claude's own $ARGUMENTS substitution token."""
        from sova.commands.templates import build_variables, render_command
        from sova.config.models import ProjectConfig

        variables = build_variables(ProjectConfig())
        assert variables["arguments"] == "$ARGUMENTS"
        assert render_command("Task: {{ arguments }}\n", variables) == "Task: $ARGUMENTS\n"

    def test_workflow_reference_re_matches_name_followed_by_workflow(self) -> None:
        from sova.commands.templates import workflow_reference_re

        pattern = workflow_reference_re("test")
        assert pattern.search("Run the `test` workflow now.")
        assert not pattern.search("Run the `test-full` workflow now.")
        assert not pattern.search("Run the `test` command now.")


class TestFenceAwareProse:
    """split_fenced_lines()/dedash_prose(): the shared code-vs-prose split both renderers rely on."""

    def test_dedash_keeps_inline_code_spans(self) -> None:
        from sova.commands.templates import dedash_prose

        sep = " -" + "- "
        assert dedash_prose(f"run `git diff{sep}<file>`{sep}then") == f"run `git diff{sep}<file>`: then"

    def test_split_marks_fenced_and_delimiter_lines(self) -> None:
        from sova.commands.templates import split_fenced_lines

        paired = split_fenced_lines("prose\n```bash\ncode\n```\nmore prose")

        assert paired == [
            (False, "prose"),
            (True, "```bash"),
            (True, "code"),
            (True, "```"),
            (False, "more prose"),
        ]

    def test_split_handles_tilde_fences_and_indentation(self) -> None:
        from sova.commands.templates import split_fenced_lines

        paired = split_fenced_lines("a\n  ~~~\n  code\n  ~~~\nb")

        assert [fenced for fenced, _ in paired] == [False, True, True, True, False]

    def test_split_tilde_fence_is_not_closed_by_nested_backtick_fence(self) -> None:
        from sova.commands.templates import split_fenced_lines

        text = "prose\n~~~\nExample:\n```\nnested\n```\nstill inside\n~~~\nmore prose"
        paired = split_fenced_lines(text)

        assert [fenced for fenced, _ in paired] == [False, True, True, True, True, True, True, True, False]

    def test_split_four_backtick_fence_is_not_closed_by_nested_triple_backtick(self) -> None:
        from sova.commands.templates import split_fenced_lines

        text = "prose\n````\n```bash\ncode\n```\n````\nmore prose"
        paired = split_fenced_lines(text)

        assert [fenced for fenced, _ in paired] == [False, True, True, True, True, True, False]

    def test_dedash_rewrites_prose_only(self) -> None:
        from sova.commands.templates import dedash_prose

        sep = " -" + "- "  # assembled: invariants/no-double-dash.sh flags the literal on any added line
        text = f"Fixed{sep}updated the hint\n```bash\ngit diff origin/main{sep}path\n```\nDone{sep}really"

        result = dedash_prose(text)

        assert "Fixed: updated the hint" in result
        assert f"git diff origin/main{sep}path" in result
        assert "Done: really" in result

    def test_dedash_preserves_an_unterminated_fence_as_code(self) -> None:
        """A body whose last fence is never closed must not have its tail rewritten as prose."""
        from sova.commands.templates import dedash_prose

        sep = " -" + "- "
        assert dedash_prose(f"```\nfoo{sep}bar") == f"```\nfoo{sep}bar"


# ---------------------------------------------------------------------------
# manifest.py: manifest tracking
# ---------------------------------------------------------------------------


class TestManifest:
    def test_create_manifest(self, target_dir: Path) -> None:
        """create_manifest() writes a valid JSON manifest."""
        from sova.commands.manifest import create_manifest

        entries = {"develop.md": "abc123", "standup.md": "def456"}
        create_manifest(target_dir, entries)

        manifest_path = target_dir / ".sova-manifest.json"
        assert manifest_path.exists()
        data = json.loads(manifest_path.read_text())
        assert data["version"] == 1
        assert data["commands"]["develop.md"]["hash"] == "abc123"
        assert data["commands"]["develop.md"]["managed"] is True

    def test_read_manifest(self, target_dir: Path) -> None:
        """read_manifest() loads and parses manifest JSON."""
        from sova.commands.manifest import create_manifest, read_manifest

        entries = {"develop.md": "abc123"}
        create_manifest(target_dir, entries)

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert "develop.md" in manifest.commands
        assert manifest.commands["develop.md"].hash == "abc123"

    def test_read_manifest_non_utf8_file_returns_none(self, target_dir: Path) -> None:
        """read_manifest() treats undecodable bytes like invalid JSON instead of raising."""
        from sova.commands.manifest import MANIFEST_FILENAME, read_manifest

        (target_dir / MANIFEST_FILENAME).write_bytes(b"\xff\xfe\x00 not utf-8")

        assert read_manifest(target_dir) is None

    def test_read_manifest_missing_file(self, target_dir: Path) -> None:
        """read_manifest() returns None if manifest doesn't exist."""
        from sova.commands.manifest import read_manifest

        manifest = read_manifest(target_dir)
        assert manifest is None

    def test_update_manifest_entry(self, target_dir: Path) -> None:
        """update_manifest() updates individual entries."""
        from sova.commands.manifest import create_manifest, read_manifest, update_manifest

        create_manifest(target_dir, {"develop.md": "old_hash"})
        update_manifest(target_dir, "develop.md", "new_hash")

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert manifest.commands["develop.md"].hash == "new_hash"

    def test_manifest_tracks_managed_vs_local(self, target_dir: Path) -> None:
        """Manifest distinguishes managed (SOVA) commands from local ones."""
        from sova.commands.manifest import create_manifest, read_manifest

        entries = {"develop.md": "abc123"}
        create_manifest(target_dir, entries)

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert manifest.commands["develop.md"].managed is True

    def test_file_hash(self) -> None:
        """file_hash() returns consistent SHA-256 for file content."""
        from sova.commands.manifest import file_hash

        first = file_hash("hello world\n")
        second = file_hash("hello world\n")
        assert first == second
        assert file_hash("a") != file_hash("b")

    def test_frontmatter_re_pinned(self) -> None:
        from sova.commands.catalog import _FRONTMATTER_RE

        m = _FRONTMATTER_RE.match("---\nname: foo\ndescription: bar\n---\nBody content")
        assert m is not None
        assert m.group(1) == "name: foo\ndescription: bar"

    def test_frontmatter_re_adversarial(self) -> None:
        """python:S8786 pinning: no super-linear backtrack with no closing fence."""
        import time

        from sova.commands.catalog import _FRONTMATTER_RE

        text = "---\n" + ("key: " + "a" * 2000 + "\n") * 10
        start = time.monotonic()
        _FRONTMATTER_RE.match(text)
        assert time.monotonic() - start < 2.0


# ---------------------------------------------------------------------------
# distribution.py: install/update/diff
# ---------------------------------------------------------------------------


class TestDistribution:
    def test_install_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() copies and adapts commands to target."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        result = install_commands(canonical_dir, target_dir, cfg)

        assert (target_dir / "develop.md").exists()
        assert (target_dir / "standup.md").exists()
        assert result.installed > 0

        # Verify template rendering
        content = (target_dir / "develop.md").read_text()
        assert "ruff check ." in content
        assert "pytest" in content

    def test_install_creates_manifest(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() creates a manifest tracking installed commands."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        manifest_path = target_dir / ".sova-manifest.json"
        assert manifest_path.exists()

    def test_install_preserves_local_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() does not touch project-specific commands."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        # Create a local command
        (target_dir / "my-custom.md").write_text("# My Custom Command\n")

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Local command preserved
        assert (target_dir / "my-custom.md").exists()
        assert (target_dir / "my-custom.md").read_text() == "# My Custom Command\n"

    def test_install_skips_autonomous_by_default(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() skips autonomous commands unless opted in."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg, include_autonomous=False)

        assert not (target_dir / "review-pr.md").exists()
        assert (target_dir / "develop.md").exists()

    def test_install_includes_autonomous_when_opted_in(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() includes autonomous commands when opted in."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg, include_autonomous=True)

        assert (target_dir / "review-pr.md").exists()

    def test_install_commands_with_adapter_filters_runtime_restricted(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """A command restricted to one runtime's frontmatter is skipped for an adapter it doesn't name."""
        from sova.agents.codex import CodexAdapter
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (canonical_dir / "claude-only.md").write_text(
            "---\nname: claude-only\ndescription: Claude-only workflow.\nuser-invocable: true\n"
            "category: core\nruntimes: [claude-code]\n---\n\nBody.\n"
        )

        cfg = ProjectConfig()
        result = install_commands(canonical_dir, target_dir, cfg, adapter=CodexAdapter())

        assert not (target_dir / "claude-only.md").exists()
        assert (target_dir / "develop.md").exists()
        assert result.skipped >= 1

    def test_install_rewrites_workflow_reference_to_claude_slash_syntax(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """The provider-neutral `name` workflow syntax becomes a real `/name` slash reference for Claude."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (canonical_dir / "develop.md").write_text(
            (canonical_dir / "develop.md").read_text() + "\nSee the `standup` workflow for daily context.\n"
        )

        install_commands(canonical_dir, target_dir, ProjectConfig(), include_autonomous=True)

        content = (target_dir / "develop.md").read_text()
        assert "the `/standup` workflow" in content
        assert "`standup` workflow" not in content

    def test_install_rewrites_arguments_placeholder_to_claude_token(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """{{ arguments }} in a canonical command installs as Claude's literal $ARGUMENTS token."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (canonical_dir / "develop.md").write_text(
            (canonical_dir / "develop.md").read_text() + "\nTask: {{ arguments }}\n"
        )

        install_commands(canonical_dir, target_dir, ProjectConfig(), include_autonomous=True)

        content = (target_dir / "develop.md").read_text()
        assert "Task: $ARGUMENTS" in content
        assert "{{ arguments }}" not in content

    def test_install_commands_with_adapter_keeps_matching_runtime(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.agents.claude_code import ClaudeCodeAdapter
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (canonical_dir / "claude-only.md").write_text(
            "---\nname: claude-only\ndescription: Claude-only workflow.\nuser-invocable: true\n"
            "category: core\nruntimes: [claude-code]\n---\n\nBody.\n"
        )

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg, adapter=ClaudeCodeAdapter())

        assert (target_dir / "claude-only.md").exists()

    def test_install_commands_without_adapter_ignores_runtime_restriction(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """No adapter given (every pre-existing call site) keeps prior unrestricted behavior."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (canonical_dir / "claude-only.md").write_text(
            "---\nname: claude-only\ndescription: Claude-only workflow.\nuser-invocable: true\n"
            "category: core\nruntimes: [claude-code]\n---\n\nBody.\n"
        )

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        assert (target_dir / "claude-only.md").exists()

    def test_update_changes_only_modified(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() only writes commands whose source changed."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Update source
        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew content.\n"
        )

        import time

        time.sleep(0.01)  # ensure mtime differs

        result = update_commands(canonical_dir, target_dir, cfg)
        assert result.updated >= 1
        assert result.skipped >= 1

    def test_update_detects_customized_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() detects when user modified a managed command."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # User customizes a managed command
        (target_dir / "standup.md").write_text("# My Custom Standup\n")

        # Source also changed
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated standup.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg)
        assert len(result.conflicts) >= 1
        assert "standup.md" in result.conflicts

    def test_update_commands_logs_outcome(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() logs one structured event naming the updated files."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew content.\n"
        )

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_commands(canonical_dir, target_dir, cfg)

        kwargs = one_log_event(mock_info, "commands.updated")
        assert kwargs["target_dir"] == str(target_dir)
        assert kwargs["updated"] == result.updated
        assert kwargs["skipped"] == result.skipped
        assert "develop.md" in kwargs["files"]

    def test_update_commands_logs_filtered_separately_from_skipped(self, canonical_dir: Path, target_dir: Path) -> None:
        """A command excluded upfront by include_autonomous=False is reported as
        `filtered`, distinct from `skipped` (examined by _update_files and found
        unchanged), rather than folded into the same count."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg, include_autonomous=False)

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_commands(canonical_dir, target_dir, cfg, include_autonomous=False)

        kwargs = one_log_event(mock_info, "commands.updated")
        assert kwargs["filtered"] == 1
        assert kwargs["skipped"] == result.skipped - 1
        assert kwargs["skipped"] >= 0

    def test_update_commands_logs_partial_result_on_mid_loop_exception(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """A write failure partway through the update loop must not drop the
        `commands.updated` event: the files already written before the raise are
        still named in it, not discarded along with the stack frame."""
        from unittest.mock import patch

        from sova.commands import distribution
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew content.\n"
        )
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New content.\n"
        )

        real_write_rendered = distribution._write_rendered
        written: list[str] = []

        def flaky_write_rendered(target_dir_arg: Path, target_path: Path, rendered: str) -> None:
            if len(written) == 1:
                raise ValueError("boom")
            real_write_rendered(target_dir_arg, target_path, rendered)
            written.append(target_path.name)

        with (
            patch.object(distribution, "_write_rendered", side_effect=flaky_write_rendered),
            patch("sova.commands.distribution.log.info") as mock_info,
            pytest.raises(ValueError, match="boom"),
        ):
            update_commands(canonical_dir, target_dir, cfg)

        assert written == ["develop.md"]
        kwargs = one_log_event(mock_info, "commands.updated")
        assert kwargs["files"] == ["develop.md"]

    def test_install_commands_logs_target_and_filenames(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() names the target directory and every file it wrote."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = install_commands(canonical_dir, target_dir, cfg)

        kwargs = one_log_event(mock_info, "commands.installed")
        assert kwargs["target_dir"] == str(target_dir)
        assert kwargs["written"] == result.installed
        assert kwargs["skipped"] == 0
        assert kwargs["filtered"] == result.skipped
        assert sorted(kwargs["files"]) == ["develop.md", "review-pr.md", "standup.md"]

    def test_update_commands_logs_locally_modified_filename(self, canonical_dir: Path, target_dir: Path) -> None:
        """A file skipped for local modification is named in the event, not folded into a count."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# My Custom Standup\n")
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated standup.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_commands(canonical_dir, target_dir, cfg)

        kwargs = one_log_event(mock_info, "commands.updated")
        assert "standup.md" in kwargs["conflicts"]
        assert kwargs["conflicts"] == result.conflicts
        assert "standup.md" not in kwargs["files"]

    def test_update_commands_logs_manifest_only_rewrite(self, canonical_dir: Path, target_dir: Path) -> None:
        """A manifest repair writes no command file but still dirties the target, so it is logged."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands, update_commands
        from sova.commands.manifest import ManifestEntry, read_manifest, write_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Corrupt one recorded hash so the next sync repairs the manifest only:
        # the on-disk file already matches canonical, so nothing is rewritten.
        manifest = read_manifest(target_dir)
        assert manifest is not None
        manifest.commands["develop.md"] = ManifestEntry(hash="stale", managed=True)
        write_manifest(target_dir, manifest)

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_commands(canonical_dir, target_dir, cfg)

        kwargs = one_log_event(mock_info, "commands.updated")
        assert result.updated == 0
        assert kwargs["files"] == []
        assert kwargs["manifest_written"] is True
        assert read_manifest(target_dir).commands["develop.md"].hash != "stale"  # type: ignore[union-attr]

        # A genuine no-op leaves the manifest alone, so the two are distinguishable.
        with patch("sova.commands.distribution.log.info") as mock_info:
            update_commands(canonical_dir, target_dir, cfg)

        assert one_log_event(mock_info, "commands.updated")["manifest_written"] is False

    def test_update_non_utf8_local_file_does_not_raise(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() must not crash reading a locally-corrupted (non-UTF-8) managed file."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Corrupt the installed file with invalid UTF-8 bytes.
        (target_dir / "standup.md").write_bytes(b"\xff\xfe not valid utf-8")

        # Source also changed, so the file is a candidate for update.
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated standup.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)
        assert result.updated == 1
        assert (target_dir / "standup.md").read_text(encoding="utf-8").endswith("New standup.\n")

    def test_update_non_utf8_local_file_is_conflict_when_not_forced(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """A locally-corrupted (unreadable) managed file must be reported as a conflict,

        not silently overwritten, when force=False (including the default body-less
        "Sync All" flow).
        """
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        original_bytes = b"\xff\xfe not valid utf-8"
        (target_dir / "standup.md").write_bytes(original_bytes)

        # Source also changed, so the file is a candidate for update.
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated standup.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, force=False)
        assert "standup.md" in result.conflicts
        assert (target_dir / "standup.md").read_bytes() == original_bytes

    def test_diff_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """diff_commands() shows what changed since last install."""
        from sova.commands.distribution import diff_commands, install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Source changed
        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew content.\n"
        )

        diff = diff_commands(canonical_dir, target_dir, cfg)
        assert len(diff.changed) >= 1

    def test_diff_detects_new_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """diff_commands() detects new commands in canonical that aren't installed."""
        from sova.commands.distribution import diff_commands, install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Add a new command to canonical
        (canonical_dir / "new-cmd.md").write_text(
            "---\nname: new-cmd\ndescription: Brand new.\nuser-invocable: true\ncategory: core\n---\n\nNew.\n"
        )

        diff = diff_commands(canonical_dir, target_dir, cfg)
        assert "new-cmd.md" in diff.new
        assert "new-cmd.md" not in diff.unchanged

    def test_diff_reports_files_matching_the_manifest_as_unchanged(self, canonical_dir: Path, target_dir: Path) -> None:
        """`unchanged` is the positive evidence of a match, so a changed file must not be in it."""
        from sova.commands.distribution import diff_commands, install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew content.\n"
        )

        diff = diff_commands(canonical_dir, target_dir, cfg)

        assert "develop.md" in diff.changed
        assert "develop.md" not in diff.unchanged
        assert diff.unchanged, "every untouched command matches its manifest hash"
        assert not set(diff.unchanged) & set(diff.changed + diff.new)

    def test_diff_unreadable_canonical_file_skipped_not_raised(self, canonical_dir: Path, target_dir: Path) -> None:
        """A canonical command file with invalid UTF-8 bytes is skipped, not raised.

        Regression test: diff_commands() must not let UnicodeDecodeError propagate
        from a single corrupted canonical file (bad checkout, non-UTF-8 edit), since
        that would fail the whole diff (and the dashboard's installation-review
        endpoint). Commands are discovered via discover(), which parses frontmatter
        from every canonical file up front and already skips unreadable ones (see
        catalog._parse_command_file), so a corrupted canonical command file is
        indistinguishable from one deleted upstream and surfaces as "removed"
        (the pre-existing, non-crashing classification for "not present in the
        current discover() scan"), rather than raising.
        """
        from sova.commands.distribution import diff_commands, install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (canonical_dir / "develop.md").write_bytes(b"\xff\xfe not valid utf-8")

        diff = diff_commands(canonical_dir, target_dir, cfg)
        assert "develop.md" not in diff.changed
        assert "develop.md" not in diff.new
        assert "develop.md" not in diff.unchanged
        assert "develop.md" in diff.removed

    def test_diff_unreadable_canonical_guideline_skipped_not_raised(
        self, guidelines_dir: Path, rules_dir: Path
    ) -> None:
        """A canonical guideline file with invalid UTF-8 bytes is skipped, not raised.

        Regression test: unlike commands (pre-filtered by discover()'s own
        frontmatter parse, see the sibling command test above), guidelines are
        collected by a plain glob with no read (_collect_guidelines()), so this
        exercises _diff_files()'s own unreadable-canonical-file guard directly: the
        filename stays out of new/changed/removed entirely, since it's still added
        to canonical_names before the failed read.
        """
        from sova.commands.distribution import diff_guidelines, install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (guidelines_dir / "security.md").write_bytes(b"\xff\xfe not valid utf-8")

        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert "security.md" not in diff.changed
        assert "security.md" not in diff.new
        assert "security.md" not in diff.removed
        assert "security.md" not in diff.unchanged, "a skipped file was never compared, so it cannot count as a match"

    def test_list_commands(self, canonical_dir: Path, target_dir: Path) -> None:
        """list_commands() shows canonical and local commands."""
        from sova.commands.distribution import install_commands, list_commands
        from sova.config.models import ProjectConfig

        # Add a local command
        (target_dir / "my-custom.md").write_text("# Custom\n")

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        listing = list_commands(target_dir)
        managed_names = {e.filename for e in listing.managed}
        local_names = {e.filename for e in listing.local}

        assert "develop.md" in managed_names
        assert "my-custom.md" in local_names


class TestUpdateFilenamesAllowList:
    def test_filenames_restricts_to_subset(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() with filenames only updates the named subset."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew develop.\n"
        )
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["develop.md"])

        assert result.updated == 1
        assert "New develop." in (target_dir / "develop.md").read_text()
        assert "New standup." not in (target_dir / "standup.md").read_text()

    def test_empty_filenames_updates_nothing(self, canonical_dir: Path, target_dir: Path) -> None:
        """update_commands() with filenames=[] is an explicit empty selection."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Updated.\nuser-invocable: true\ncategory: core\n---\n\nNew develop.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, filenames=[])

        assert result.updated == 0
        assert "New develop." not in (target_dir / "develop.md").read_text()

    def test_empty_filenames_still_logs_one_event(self, canonical_dir: Path, target_dir: Path) -> None:
        """An explicit empty selection is a no-op, but it must still log exactly once."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        with patch("sova.commands.distribution.log.info") as mock_info:
            update_commands(canonical_dir, target_dir, cfg, filenames=[])

        kwargs = one_log_event(mock_info, "commands.updated")
        assert kwargs["updated"] == 0
        assert kwargs["files"] == []

    def test_empty_filenames_on_fresh_target_creates_no_manifest(self, canonical_dir: Path, target_dir: Path) -> None:
        """An explicit empty selection on a never-installed target must not create a manifest."""
        from sova.commands.distribution import update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()

        result = update_commands(canonical_dir, target_dir, cfg, filenames=[])

        assert result.updated == 0
        assert not (target_dir / ".sova-manifest.json").exists()

    def test_unknown_filename_is_a_noop(self, canonical_dir: Path, target_dir: Path) -> None:
        """A filenames entry not present in the canonical source updates nothing for it."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["does-not-exist.md"])

        assert result.updated == 0

    def test_filenames_with_force_overrides_conflict(self, canonical_dir: Path, target_dir: Path) -> None:
        """filenames + force=True updates a locally modified file instead of flagging a conflict."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Locally customized\n")
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated.\nuser-invocable: true\ncategory: management\n---\n\n"
            "New standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)

        assert result.updated == 1
        assert result.conflicts == []
        assert "New standup." in (target_dir / "standup.md").read_text()

    def test_filenames_with_force_restores_local_edit_when_canonical_unchanged(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """force=True restores a locally-modified file even when canonical hasn't changed.

        Selective sync (the review-changes modal) presents a locally-modified
        file as a "local_modified" conflict the user can accept, which sends
        force=True. The canonical file itself may not have changed since
        install: the old "canonical unchanged" skip fired before force was
        ever consulted, silently no-opping the restore.
        """
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Locally customized\n")

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)

        assert result.updated == 1
        assert result.conflicts == []
        assert "# Locally customized" not in (target_dir / "standup.md").read_text()

    def test_filenames_with_force_restores_locally_deleted_when_canonical_unchanged(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """force=True restores a locally-deleted file even when canonical hasn't changed."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").unlink()

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)

        assert result.updated == 1
        assert result.conflicts == []
        assert (target_dir / "standup.md").is_file()

    def test_force_with_no_local_drift_is_a_noop_skip(self, canonical_dir: Path, target_dir: Path) -> None:
        """force=True on a file with no local drift and no canonical change still skips."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)

        assert result.updated == 0
        assert result.skipped >= 1
        assert result.conflicts == []

    def test_force_no_op_skip_repairs_stale_manifest_hash(self, canonical_dir: Path, target_dir: Path) -> None:
        """force=True on a no-op skip (installed content already matches canonical)
        still repairs a stale manifest hash, so a later non-force sync doesn't
        keep reporting a conflict for a file that is actually already clean.
        """
        from sova.commands.distribution import install_commands, update_commands
        from sova.commands.manifest import read_manifest, update_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Simulate a stale manifest entry: the installed file already matches
        # canonical content, but the manifest still records an old hash.
        update_manifest(target_dir, "standup.md", "stale-hash-does-not-match-content")

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"], force=True)

        assert result.updated == 0
        assert result.skipped >= 1
        assert result.conflicts == []

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert manifest.commands["standup.md"].hash != "stale-hash-does-not-match-content"

        # A subsequent non-force sync must no longer see this as a conflict.
        rerun = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"])
        assert rerun.conflicts == []

    def test_non_force_repairs_stale_manifest_when_content_already_matches(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """A non-force sync must also repair a stale manifest hash when the
        installed file already matches canonical content, not just report a
        conflict. Without this, "Sync All" (non-force) reports a false
        conflict for a file the review modal cannot even surface, because
        _build_category_diffs already classifies it as clean.
        """
        from sova.commands.distribution import install_commands, update_commands
        from sova.commands.manifest import read_manifest, update_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        # Simulate a stale manifest entry: the installed file already matches
        # canonical content, but the manifest still records an old hash (e.g.
        # a prior sync crashed between write_text and update_manifest).
        update_manifest(target_dir, "standup.md", "stale-hash-does-not-match-content")

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"])

        assert result.updated == 0
        assert result.skipped >= 1
        assert result.conflicts == []

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert manifest.commands["standup.md"].hash != "stale-hash-does-not-match-content"

    def test_deleted_manifest_adopts_matching_file_without_force(self, canonical_dir: Path, target_dir: Path) -> None:
        """A deleted/corrupted manifest with content that still matches canonical
        must self-repair on a plain non-force sync, not require --force.

        Without this, every file silently becomes a reported conflict the
        moment the manifest goes missing, even though nothing local actually
        diverged from canonical, and --force would be the wrong fix anyway,
        since it would also blindly overwrite genuinely unmanaged, divergent
        content sitting at the same path (see test_filenames_with_force_
        overwrites_preexisting_unmanaged_content_without_manifest below).
        """
        from sova.commands.distribution import install_commands, update_commands
        from sova.commands.manifest import MANIFEST_FILENAME, read_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        (target_dir / MANIFEST_FILENAME).unlink()

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"])

        assert result.updated == 0
        assert result.skipped == 1
        assert result.conflicts == []

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert "standup.md" in manifest.commands

    def test_filenames_without_force_reports_conflict_for_divergent_content_without_manifest(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """A file with no manifest entry whose content genuinely diverges from
        canonical must still be reported as a conflict without --force, even
        after the "adopt a matching file" recovery path above.
        """
        from sova.commands.distribution import update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "standup.md").write_text("# Hand-authored, not canonical\n", encoding="utf-8")

        result = update_commands(canonical_dir, target_dir, cfg, filenames=["standup.md"])

        assert result.updated == 0
        assert result.conflicts == ["standup.md"]
        assert (target_dir / "standup.md").read_text(encoding="utf-8") == "# Hand-authored, not canonical\n"

    def test_guidelines_filenames_restricts_to_subset(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """update_guidelines() with filenames only updates the named subset."""
        from sova.commands.distribution import install_guidelines, update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (guidelines_dir / "security.md").write_text("# Updated security\n")
        (guidelines_dir / "testing.md").write_text("# Updated testing\n")

        result = update_guidelines(guidelines_dir, rules_dir, cfg, filenames=["security.md"])

        assert result.updated == 1
        assert "Updated security" in (rules_dir / "security.md").read_text()
        assert "Updated testing" not in (rules_dir / "testing.md").read_text()


def _track_retired(target: Path, filename: str, content: str | None, *, managed: bool = True) -> None:
    """Record ``filename`` in ``target``'s manifest as installed from a source that no longer exists.

    ``content`` is written to disk and its hash recorded; ``None`` leaves the
    file absent, recording a placeholder hash.
    """
    from sova.commands.manifest import Manifest, ManifestEntry, file_hash, read_manifest, write_manifest

    manifest = read_manifest(target) or Manifest()
    if content is not None:
        (target / filename).write_text(content)
    recorded = file_hash(content) if content is not None else "gone"
    manifest.commands[filename] = ManifestEntry(hash=recorded, managed=managed)
    write_manifest(target, manifest)


def _manifest_names(target: Path) -> set[str]:
    from sova.commands.manifest import read_manifest

    manifest = read_manifest(target)
    assert manifest is not None
    return set(manifest.commands)


class TestRetiredManifestEntries:
    """Issue #1350: entries for files retired from the canonical source are cleared by a sync."""

    @pytest.mark.parametrize(
        ("filenames", "prune_stale"),
        [(["develop.md"], False), (["unknown.md"], False), (None, False), (None, True)],
        ids=["selective", "selective-matching-nothing", "full", "full-prune"],
    )
    def test_file_less_retired_entry_is_dropped(
        self, canonical_dir: Path, target_dir: Path, filenames: list[str] | None, prune_stale: bool
    ) -> None:
        from sova.commands.distribution import diff_commands, install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", None)
        assert diff_commands(canonical_dir, target_dir, cfg).removed == ["retired.md"]

        result = update_commands(canonical_dir, target_dir, cfg, filenames=filenames, prune_stale=prune_stale)

        assert result.removed == ["retired.md"]
        assert result.conflicts == []
        assert "retired.md" not in _manifest_names(target_dir)
        assert diff_commands(canonical_dir, target_dir, cfg).removed == []

    def test_explicit_empty_selection_drops_nothing(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", None)

        result = update_commands(canonical_dir, target_dir, cfg, filenames=[])

        assert result.removed == []
        assert "retired.md" in _manifest_names(target_dir)

    @pytest.mark.parametrize(
        ("filenames", "prune_stale", "deleted"),
        [(None, True, True), (None, False, False), (["develop.md"], True, False)],
        ids=["full-prune", "full-without-prune", "selective"],
    )
    def test_unmodified_retired_file_is_deleted_only_by_a_pruning_full_sync(
        self,
        canonical_dir: Path,
        target_dir: Path,
        filenames: list[str] | None,
        prune_stale: bool,
        deleted: bool,
    ) -> None:
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", "Old command.\n")

        result = update_commands(canonical_dir, target_dir, cfg, filenames=filenames, prune_stale=prune_stale)

        assert (target_dir / "retired.md").exists() is not deleted
        assert ("retired.md" in _manifest_names(target_dir)) is not deleted
        assert result.removed == (["retired.md"] if deleted else [])

    def test_locally_modified_retired_file_is_a_conflict_and_kept(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", "Old command.\n")
        (target_dir / "retired.md").write_text("Edited locally.\n")

        result = update_commands(canonical_dir, target_dir, cfg, prune_stale=True)

        assert result.conflicts == ["retired.md"]
        assert result.removed == []
        assert (target_dir / "retired.md").read_text() == "Edited locally.\n"
        assert "retired.md" in _manifest_names(target_dir)

    def test_sync_without_autonomous_keeps_installed_autonomous_commands(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        (target_dir / "review-pr.md").unlink()

        result = update_commands(canonical_dir, target_dir, cfg, include_autonomous=False, prune_stale=True)

        assert result.removed == []
        assert "review-pr.md" in _manifest_names(target_dir)

    def test_sync_without_autonomous_never_deletes_an_installed_unedited_autonomous_command(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """The hash-matching prune path must use the un-narrowed canonical set, not the autonomous-filtered one."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        assert (target_dir / "review-pr.md").is_file()

        result = update_commands(canonical_dir, target_dir, cfg, include_autonomous=False, prune_stale=True)

        assert result.removed == []
        assert (target_dir / "review-pr.md").is_file()
        assert "review-pr.md" in _manifest_names(target_dir)

    def test_command_unsupported_by_the_runtime_is_pruned(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.agents.claude_code import ClaudeCodeAdapter
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Codex only.\nuser-invocable: true\ncategory: management\n"
            "runtimes: [codex]\n---\n\nShow standup.\n"
        )

        result = update_commands(canonical_dir, target_dir, cfg, adapter=ClaudeCodeAdapter(), prune_stale=True)

        assert result.removed == ["standup.md"]
        assert not (target_dir / "standup.md").exists()

    def test_empty_canonical_source_prunes_and_drops_nothing(self, tmp_path: Path, target_dir: Path) -> None:
        from sova.commands.distribution import update_commands
        from sova.config.models import ProjectConfig

        _track_retired(target_dir, "develop.md", "Installed.\n")
        _track_retired(target_dir, "retired.md", None)
        empty = tmp_path / "empty"
        empty.mkdir()

        result = update_commands(empty, target_dir, ProjectConfig(), prune_stale=True)

        assert result.removed == []
        assert (target_dir / "develop.md").exists()
        assert _manifest_names(target_dir) == {"develop.md", "retired.md"}

    def test_no_runtime_supported_command_prunes_and_drops_nothing(self, canonical_dir: Path, target_dir: Path) -> None:
        """Every canonical command targeting another runtime must not read as "everything was retired"."""
        from sova.agents.claude_code import ClaudeCodeAdapter
        from sova.commands.distribution import canonical_command_names, install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", None)
        installed = _manifest_names(target_dir)
        for path in canonical_dir.glob("*.md"):
            text = path.read_text()
            retargeted = text.replace("\n---\n", "\nruntimes: [codex]\n---\n", 1)
            assert retargeted != text, f"{path.name} has no frontmatter to retarget"
            path.write_text(retargeted)
        assert canonical_command_names(canonical_dir, ClaudeCodeAdapter()) == set()

        result = update_commands(canonical_dir, target_dir, cfg, adapter=ClaudeCodeAdapter(), prune_stale=True)

        assert result.removed == []
        assert _manifest_names(target_dir) == installed
        assert all((target_dir / name).exists() for name in installed - {"retired.md"})

    @pytest.mark.parametrize("prune_stale", [True, False], ids=["full-prune", "drop-only"])
    def test_manifest_key_outside_target_dir_is_never_touched(
        self, canonical_dir: Path, target_dir: Path, prune_stale: bool
    ) -> None:
        """A committed manifest naming ``../outside.md`` with that file's hash must not delete it."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.commands.manifest import ManifestEntry, file_hash, read_manifest, write_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        outside = target_dir.parent / "outside.md"
        outside.write_text("Not SOVA's.\n")
        manifest = read_manifest(target_dir)
        assert manifest is not None
        manifest.commands["../outside.md"] = ManifestEntry(hash=file_hash("Not SOVA's.\n"), managed=True)
        manifest.commands["../missing.md"] = ManifestEntry(hash="gone", managed=True)
        write_manifest(target_dir, manifest)

        result = update_commands(canonical_dir, target_dir, cfg, prune_stale=prune_stale, force=True)

        assert outside.read_text() == "Not SOVA's.\n"
        assert result.removed == []
        assert {"../outside.md", "../missing.md"} <= _manifest_names(target_dir)

    def test_prune_force_false_keeps_an_edited_retired_file_under_force(
        self, canonical_dir: Path, target_dir: Path
    ) -> None:
        """The bulk sync forces current files but only reports an edited retired one."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "retired.md", "Old command.\n")
        _track_retired(target_dir, "edited.md", "Old command.\n")
        (target_dir / "edited.md").write_text("Edited locally.\n")

        result = update_commands(canonical_dir, target_dir, cfg, force=True, prune_stale=True, prune_force=False)

        assert result.removed == ["retired.md"]
        assert result.conflicts == ["edited.md"]
        assert (target_dir / "edited.md").read_text() == "Edited locally.\n"

    def test_selection_matching_nothing_without_canonical_names_never_reads_the_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without ``canonical_names`` (the skills path) the pre-#1350 early return still holds."""
        from sova.commands import distribution

        source = tmp_path / "alpha.md"
        source.write_text("# Alpha\n")
        target = tmp_path / "target"
        target.mkdir()
        reads: list[Path] = []
        monkeypatch.setattr(distribution, "read_manifest", lambda path: reads.append(path))

        result = distribution._update_files([("alpha.md", source)], target, {}, filenames=["nope.md"])

        assert reads == []
        assert result.removed == []
        assert result.updated == 0

    def test_unmanaged_entries_are_never_touched(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)
        _track_retired(target_dir, "local-gone.md", None, managed=False)
        _track_retired(target_dir, "local.md", "Mine.\n", managed=False)

        result = update_commands(canonical_dir, target_dir, cfg, prune_stale=True)

        assert result.removed == []
        assert result.conflicts == []
        assert (target_dir / "local.md").exists()
        assert {"local-gone.md", "local.md"} <= _manifest_names(target_dir)

    def test_guidelines_drop_on_selective_sync_and_prune_on_full_sync(
        self, guidelines_dir: Path, rules_dir: Path
    ) -> None:
        from sova.commands.distribution import diff_guidelines, install_guidelines, update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_guidelines(guidelines_dir, rules_dir, cfg)
        _track_retired(rules_dir, "gone.md", None)
        _track_retired(rules_dir, "retired.md", "Old rule.\n")
        _track_retired(rules_dir, "edited.md", "Old rule.\n")
        (rules_dir / "edited.md").write_text("Edited locally.\n")

        selective = update_guidelines(guidelines_dir, rules_dir, cfg, filenames=["security.md"], prune_stale=True)
        assert selective.removed == ["gone.md"]
        assert (rules_dir / "retired.md").exists()

        full = update_guidelines(guidelines_dir, rules_dir, cfg, prune_stale=True)
        assert full.removed == ["retired.md"]
        assert full.conflicts == ["edited.md"]
        assert not (rules_dir / "retired.md").exists()
        assert (rules_dir / "edited.md").exists()
        assert diff_guidelines(guidelines_dir, rules_dir, cfg).removed == ["edited.md"]


# ---------------------------------------------------------------------------
# CLI integration (sova commands list/diff/update)
# ---------------------------------------------------------------------------


class TestCommandsCLI:
    def test_commands_list(self) -> None:
        """sova commands list runs without error."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["commands", "list", "--help"])
        assert result.exit_code == 0

    def test_commands_diff(self) -> None:
        """sova commands diff runs without error."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["commands", "diff", "--help"])
        assert result.exit_code == 0

    def test_commands_update(self) -> None:
        """sova commands update runs without error."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["commands", "update", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Guidelines distribution
# ---------------------------------------------------------------------------


@pytest.fixture
def guidelines_dir(tmp_path: Path) -> Path:
    """Create a fake guidelines directory with sample templates."""
    guide_dir = tmp_path / "guidelines"
    guide_dir.mkdir()

    (guide_dir / "security.md").write_text(
        "# Security Guidelines for {{ project_name }}\n\n"
        "Run `{{ test_cmd }}` to verify.\n"
        "Base branch: {{ base_branch }}\n"
    )

    (guide_dir / "testing.md").write_text("# Testing Guidelines\n\nUse `{{ lint_cmd }}` for linting.\n")

    return guide_dir


@pytest.fixture
def rules_dir(tmp_path: Path) -> Path:
    """Create a fake target project rules directory."""
    rd = tmp_path / "target" / ".claude" / "rules"
    rd.mkdir(parents=True)
    return rd


class TestGuidelines:
    def test_install_guidelines(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """install_guidelines() copies and renders guideline templates."""
        from sova.commands.distribution import install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        result = install_guidelines(guidelines_dir, rules_dir, cfg)

        assert result.installed == 2
        assert (rules_dir / "security.md").exists()
        assert (rules_dir / "testing.md").exists()

    def test_install_guidelines_renders_variables(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """Template variables in guidelines are replaced with config values."""
        from sova.commands.distribution import install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(
            github_repo="owner/myapp",
            test_cmd="pytest",
            lint_cmd="ruff check .",
            base_branch="develop",
        )
        install_guidelines(guidelines_dir, rules_dir, cfg)

        content = (rules_dir / "security.md").read_text()
        assert "myapp" in content
        assert "pytest" in content
        assert "develop" in content
        assert "{{ project_name }}" not in content
        assert "{{ test_cmd }}" not in content

    def test_install_guidelines_creates_manifest(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """install_guidelines() creates a manifest in the rules directory."""
        from sova.commands.distribution import install_guidelines
        from sova.commands.manifest import read_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        manifest = read_manifest(rules_dir)
        assert manifest is not None
        assert "security.md" in manifest.commands
        assert "testing.md" in manifest.commands

    def test_update_guidelines_incremental(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """update_guidelines() only updates changed guidelines."""
        from sova.commands.distribution import install_guidelines, update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        # Update without changes
        result = update_guidelines(guidelines_dir, rules_dir, cfg)
        assert result.updated == 0
        assert result.skipped == 2

        # Modify source
        (guidelines_dir / "security.md").write_text("# Updated security guide for {{ project_name }}\n")
        result = update_guidelines(guidelines_dir, rules_dir, cfg)
        assert result.updated == 1
        assert result.skipped == 1

    def test_update_guidelines_detects_conflicts(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """update_guidelines() detects user-modified guidelines."""
        from sova.commands.distribution import install_guidelines, update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        # User modifies installed file AND source changes
        (rules_dir / "security.md").write_text("# My custom security guide\n")
        (guidelines_dir / "security.md").write_text("# New upstream version for {{ project_name }}\n")

        result = update_guidelines(guidelines_dir, rules_dir, cfg)
        assert "security.md" in result.conflicts

        forced = update_guidelines(guidelines_dir, rules_dir, cfg, force=True)
        assert "security.md" not in forced.conflicts
        assert forced.updated == 1

    def test_update_guidelines_logs_outcome(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """update_guidelines() logs one structured event naming the updated files."""
        from unittest.mock import patch

        from sova.commands.distribution import install_guidelines, update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)
        (guidelines_dir / "security.md").write_text("# Updated security guide for {{ project_name }}\n")

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_guidelines(guidelines_dir, rules_dir, cfg)

        kwargs = one_log_event(mock_info, "guidelines.updated")
        assert kwargs["target_dir"] == str(rules_dir)
        assert kwargs["updated"] == result.updated
        assert "security.md" in kwargs["files"]

    def test_update_guidelines_missing_source_dir_still_logs_once(self, tmp_path: Path, rules_dir: Path) -> None:
        """A missing guidelines source directory returns early, but must still log once."""
        from unittest.mock import patch

        from sova.commands.distribution import update_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()

        with patch("sova.commands.distribution.log.info") as mock_info:
            update_guidelines(tmp_path / "nonexistent", rules_dir, cfg)

        kwargs = one_log_event(mock_info, "guidelines.updated")
        assert kwargs["updated"] == 0
        assert kwargs["files"] == []

    def test_install_guidelines_missing_source_dir_still_logs_once(self, tmp_path: Path, rules_dir: Path) -> None:
        """A missing guidelines source directory installs nothing, but must still log once."""
        from unittest.mock import patch

        from sova.commands.distribution import install_guidelines
        from sova.config.models import ProjectConfig

        with patch("sova.commands.distribution.log.info") as mock_info:
            install_guidelines(tmp_path / "nonexistent", rules_dir, ProjectConfig())

        kwargs = one_log_event(mock_info, "guidelines.installed")
        assert kwargs["target_dir"] == str(rules_dir)
        assert kwargs["written"] == 0
        assert kwargs["files"] == []

    def test_install_guidelines_empty_dir(self, tmp_path: Path, rules_dir: Path) -> None:
        """install_guidelines() handles missing guidelines directory gracefully."""
        from sova.commands.distribution import install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        result = install_guidelines(tmp_path / "nonexistent", rules_dir, cfg)
        assert result.installed == 0

    def test_get_guidelines_dir(self) -> None:
        """get_guidelines_dir() returns SOVA's packaged guidelines/ directory."""
        from sova.commands.catalog import get_guidelines_dir

        guidelines_dir = get_guidelines_dir()
        assert guidelines_dir.name == "guidelines"
        assert guidelines_dir.is_dir()
        # guidelines/ is packaged data under sova/commands/data/, so it
        # resolves correctly from both an editable checkout and a wheel install.
        assert guidelines_dir.parent.name == "data"
        assert (guidelines_dir / "testing.md").is_file()

    def test_build_variables_includes_project_name(self) -> None:
        """build_variables() includes project_name derived from github_repo."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="myorg/cool-project", test_cmd="pytest", lint_cmd="ruff")
        variables = build_variables(cfg)
        assert variables["project_name"] == "cool-project"

    def test_build_variables_project_name_fallback(self) -> None:
        """build_variables() uses github_repo as-is when no slash present."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="", test_cmd="pytest", lint_cmd="ruff")
        variables = build_variables(cfg)
        assert variables["project_name"] == "project"

    def test_build_variables_project_name_trailing_slash(self) -> None:
        """build_variables() handles trailing-slash repos gracefully."""
        from sova.commands.templates import build_variables
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/", test_cmd="pytest", lint_cmd="ruff")
        variables = build_variables(cfg)
        assert variables["project_name"] == "owner"


# ---------------------------------------------------------------------------
# diff_guidelines: guideline diff detection
# ---------------------------------------------------------------------------


class TestDiffGuidelines:
    def test_diff_no_manifest_all_new(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """diff_guidelines() reports all guidelines as new when no manifest exists."""
        from sova.commands.distribution import diff_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert set(diff.new) == {"security.md", "testing.md"}
        assert diff.changed == []
        assert diff.removed == []

    def test_diff_up_to_date(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """diff_guidelines() returns empty diff when installed matches canonical."""
        from sova.commands.distribution import diff_guidelines, install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert diff.changed == []
        assert diff.new == []
        assert diff.removed == []

    def test_diff_detects_changed(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """diff_guidelines() detects when a canonical guideline has changed."""
        from sova.commands.distribution import diff_guidelines, install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (guidelines_dir / "security.md").write_text("# Updated security guide\n")

        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert "security.md" in diff.changed
        assert "testing.md" not in diff.changed

    def test_diff_detects_new(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """diff_guidelines() detects new guidelines added to canonical."""
        from sova.commands.distribution import diff_guidelines, install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (guidelines_dir / "performance.md").write_text("# Performance Guidelines\n")

        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert "performance.md" in diff.new

    def test_diff_detects_removed(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """diff_guidelines() detects guidelines removed from canonical."""
        from sova.commands.distribution import diff_guidelines, install_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (guidelines_dir / "testing.md").unlink()

        diff = diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert "testing.md" in diff.removed

    def test_diff_empty_guidelines_dir(self, tmp_path: Path, rules_dir: Path) -> None:
        """diff_guidelines() returns empty diff when no canonical guidelines exist."""
        from sova.commands.distribution import diff_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        diff = diff_guidelines(tmp_path / "nonexistent", rules_dir, cfg)
        assert diff.changed == []
        assert diff.new == []
        assert diff.removed == []


# ---------------------------------------------------------------------------
# Skills distribution
# ---------------------------------------------------------------------------


@pytest.fixture
def skills_dir(tmp_path: Path) -> Path:
    """Create a fake skills directory with sample skill subdirectories."""
    sd = tmp_path / "skills"
    sd.mkdir()

    alpha = sd / "alpha"
    alpha.mkdir()
    (alpha / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

    beta = sd / "beta"
    beta.mkdir()
    (beta / "SKILL.md").write_text("# Beta Skill\n\nLint with `{{ lint_cmd }}`.\n")

    # A directory without SKILL.md should be ignored
    gamma = sd / "gamma"
    gamma.mkdir()
    (gamma / "README.md").write_text("# Not a skill\n")

    return sd


@pytest.fixture
def skills_target(tmp_path: Path) -> Path:
    """Create a fake target project skills directory."""
    st = tmp_path / "target" / ".claude" / "skills"
    st.mkdir(parents=True)
    return st


class TestSkillsDistribution:
    def test_collect_skills(self, skills_dir: Path) -> None:
        """_collect_skills() finds only directories with SKILL.md."""
        from sova.commands.distribution import _collect_skills

        files = _collect_skills(skills_dir)
        keys = [k for k, _ in files]
        assert "alpha/SKILL.md" in keys
        assert "beta/SKILL.md" in keys
        assert not any("gamma" in k for k in keys)

    def test_collect_skills_empty(self, tmp_path: Path) -> None:
        """_collect_skills() returns empty list for missing directory."""
        from sova.commands.distribution import _collect_skills

        assert _collect_skills(tmp_path / "nonexistent") == []

    def test_install_skills(self, skills_dir: Path, skills_target: Path) -> None:
        """install_skills() copies skill files into subdirectories."""
        from sova.commands.distribution import install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        result = install_skills(skills_dir, skills_target, cfg)

        assert result.installed == 2
        assert (skills_target / "alpha" / "SKILL.md").exists()
        assert (skills_target / "beta" / "SKILL.md").exists()

        content = (skills_target / "alpha" / "SKILL.md").read_text()
        assert "pytest" in content

    def test_install_skills_renders_variables(self, skills_dir: Path, skills_target: Path) -> None:
        """Template variables in skills are replaced with config values."""
        from sova.commands.distribution import install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)

        content = (skills_target / "beta" / "SKILL.md").read_text()
        assert "ruff check ." in content
        assert "{{ lint_cmd }}" not in content

    def test_update_skills_incremental(self, skills_dir: Path, skills_target: Path) -> None:
        """update_skills() only updates changed skills."""
        from sova.commands.distribution import install_skills, update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)

        result = update_skills(skills_dir, skills_target, cfg)
        assert result.updated == 0
        assert result.skipped == 2

        (skills_dir / "alpha" / "SKILL.md").write_text("# Updated alpha\n")
        result = update_skills(skills_dir, skills_target, cfg)
        assert result.updated == 1
        assert result.skipped == 1

    @staticmethod
    def _install_prefixed_alpha(skills_dir: Path, skills_target: Path, cfg: object) -> None:
        """Write a `sova-alpha/SKILL.md` directly, simulating a prior install from before
        issue #1136 removed `name_prefix` support from `install_skills()`: prefixing is now
        solely `materialize_combined_skill_sources()`'s job, so these tests build the
        pre-existing on-disk state by hand instead."""
        from sova.commands.distribution import _install_files
        from sova.commands.templates import build_variables

        target_rel = "sova-alpha/SKILL.md"
        source_path = skills_dir / "alpha" / "SKILL.md"
        _install_files([(target_rel, source_path)], skills_target, build_variables(cfg))

    def test_update_skills_prune_stale_removes_unmodified_retired_entry(
        self, skills_dir: Path, skills_target: Path
    ) -> None:
        """A managed entry no longer in the source tree, with unmodified on-disk content,
        is deleted and its manifest entry dropped: this is the issue #1136 migration case
        where a standalone skill lost its `sova-` prefix and the old `sova-<name>/SKILL.md`
        would otherwise sit on disk forever alongside the new bare-named one."""
        from sova.commands.distribution import update_skills
        from sova.commands.manifest import read_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        self._install_prefixed_alpha(skills_dir, skills_target, cfg)
        assert (skills_target / "sova-alpha" / "SKILL.md").is_file()

        # Simulate the renamed source tree: "alpha" now installs bare, with no
        # prefixed sibling in the new source at all.
        bare_source = skills_dir.parent / "skills-bare"
        bare_source.mkdir()
        (bare_source / "alpha").mkdir()
        (bare_source / "alpha" / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

        result = update_skills(bare_source, skills_target, cfg, prune_stale=True)

        assert "sova-alpha/SKILL.md" in result.removed
        assert not (skills_target / "sova-alpha").exists()
        assert (skills_target / "alpha" / "SKILL.md").is_file()
        manifest = read_manifest(skills_target)
        assert manifest is not None
        assert "sova-alpha/SKILL.md" not in manifest.commands

    def test_update_skills_prune_stale_preserves_locally_modified_entry(
        self, skills_dir: Path, skills_target: Path
    ) -> None:
        """A managed but locally-modified retired entry is reported as a conflict, not deleted:
        project-owned edits to a since-renamed skill must survive a migration unless the
        caller explicitly passes --force."""
        from sova.commands.distribution import update_skills
        from sova.commands.manifest import read_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        self._install_prefixed_alpha(skills_dir, skills_target, cfg)
        (skills_target / "sova-alpha" / "SKILL.md").write_text("# Locally edited\n")

        bare_source = skills_dir.parent / "skills-bare"
        bare_source.mkdir()
        (bare_source / "alpha").mkdir()
        (bare_source / "alpha" / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

        result = update_skills(bare_source, skills_target, cfg, prune_stale=True)

        assert "sova-alpha/SKILL.md" in result.conflicts
        assert (skills_target / "sova-alpha" / "SKILL.md").read_text() == "# Locally edited\n"
        manifest = read_manifest(skills_target)
        assert manifest is not None
        assert "sova-alpha/SKILL.md" in manifest.commands

    def test_update_skills_prune_stale_force_removes_locally_modified_entry(
        self, skills_dir: Path, skills_target: Path
    ) -> None:
        """An explicit --force on a locally-modified retired entry is the user asking for
        it to go anyway, unlike the unforced case above."""
        from sova.commands.distribution import update_skills
        from sova.commands.manifest import read_manifest
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        self._install_prefixed_alpha(skills_dir, skills_target, cfg)
        (skills_target / "sova-alpha" / "SKILL.md").write_text("# Locally edited\n")

        bare_source = skills_dir.parent / "skills-bare"
        bare_source.mkdir()
        (bare_source / "alpha").mkdir()
        (bare_source / "alpha" / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

        result = update_skills(bare_source, skills_target, cfg, force=True, prune_stale=True)

        assert "sova-alpha/SKILL.md" in result.removed
        assert "sova-alpha/SKILL.md" not in result.conflicts
        assert not (skills_target / "sova-alpha").exists()
        manifest = read_manifest(skills_target)
        assert manifest is not None
        assert "sova-alpha/SKILL.md" not in manifest.commands

    def test_update_skills_without_prune_stale_leaves_retired_entry(
        self, skills_dir: Path, skills_target: Path
    ) -> None:
        """Default behavior (prune_stale=False) is unchanged: a retired entry is left alone."""
        from sova.commands.distribution import update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        self._install_prefixed_alpha(skills_dir, skills_target, cfg)

        bare_source = skills_dir.parent / "skills-bare"
        bare_source.mkdir()
        (bare_source / "alpha").mkdir()
        (bare_source / "alpha" / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

        result = update_skills(bare_source, skills_target, cfg)

        assert result.removed == []
        assert (skills_target / "sova-alpha" / "SKILL.md").is_file()

    def test_diff_skills(self, skills_dir: Path, skills_target: Path) -> None:
        """diff_skills() detects changed and new skills."""
        from sova.commands.distribution import diff_skills, install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)

        (skills_dir / "alpha" / "SKILL.md").write_text("# Changed\n")
        diff = diff_skills(skills_dir, skills_target, cfg)
        assert "alpha/SKILL.md" in diff.changed

    def test_collect_skills_skips_non_directories(self, skills_dir: Path) -> None:
        """_collect_skills() skips files that are not directories."""
        from sova.commands.distribution import _collect_skills

        # Add a regular file in the skills directory
        (skills_dir / "stray-file.txt").write_text("not a skill")
        files = _collect_skills(skills_dir)
        keys = [k for k, _ in files]
        assert not any("stray-file" in k for k in keys)
        assert "alpha/SKILL.md" in keys

    def test_update_skills_empty_dir(self, tmp_path: Path, skills_target: Path) -> None:
        """update_skills() handles missing skills directory gracefully."""
        from sova.commands.distribution import update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        result = update_skills(tmp_path / "nonexistent", skills_target, cfg)
        assert result.updated == 0

    def test_update_skills_logs_outcome(self, skills_dir: Path, skills_target: Path) -> None:
        """update_skills() logs one structured event naming the updated files."""
        from unittest.mock import patch

        from sova.commands.distribution import install_skills, update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)
        (skills_dir / "alpha" / "SKILL.md").write_text("# Updated alpha\n")

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_skills(skills_dir, skills_target, cfg)

        kwargs = one_log_event(mock_info, "skills.updated")
        assert kwargs["target_dir"] == str(skills_target)
        assert kwargs["updated"] == result.updated
        assert "alpha/SKILL.md" in kwargs["files"]
        assert kwargs["removed"] == result.removed

    def test_update_skills_logs_prune_stale_removals(self, skills_dir: Path, skills_target: Path) -> None:
        """A prune_stale removal is visible in the logged event's `removed` field."""
        from unittest.mock import patch

        from sova.commands.distribution import update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        self._install_prefixed_alpha(skills_dir, skills_target, cfg)

        bare_source = skills_dir.parent / "skills-bare"
        bare_source.mkdir()
        (bare_source / "alpha").mkdir()
        (bare_source / "alpha" / "SKILL.md").write_text("# Alpha Skill\n\nRun `{{ test_cmd }}` to verify.\n")

        with patch("sova.commands.distribution.log.info") as mock_info:
            result = update_skills(bare_source, skills_target, cfg, prune_stale=True)

        kwargs = one_log_event(mock_info, "skills.updated")
        assert kwargs["removed"] == result.removed
        assert "sova-alpha/SKILL.md" in kwargs["removed"]

    def test_update_skills_missing_source_dir_still_logs_once(self, tmp_path: Path, skills_target: Path) -> None:
        """A missing skills source directory returns early, but must still log once."""
        from unittest.mock import patch

        from sova.commands.distribution import update_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()

        with patch("sova.commands.distribution.log.info") as mock_info:
            update_skills(tmp_path / "nonexistent", skills_target, cfg)

        kwargs = one_log_event(mock_info, "skills.updated")
        assert kwargs["updated"] == 0
        assert kwargs["files"] == []

    def test_install_skills_missing_source_dir_still_logs_once(self, tmp_path: Path, skills_target: Path) -> None:
        """A missing skills source directory installs nothing, but must still log once."""
        from unittest.mock import patch

        from sova.commands.distribution import install_skills
        from sova.config.models import ProjectConfig

        with patch("sova.commands.distribution.log.info") as mock_info:
            install_skills(tmp_path / "nonexistent", skills_target, ProjectConfig())

        kwargs = one_log_event(mock_info, "skills.installed")
        assert kwargs["target_dir"] == str(skills_target)
        assert kwargs["written"] == 0
        assert kwargs["files"] == []

    def test_install_skills_empty_dir(self, tmp_path: Path, skills_target: Path) -> None:
        """install_skills() handles missing skills directory gracefully."""
        from sova.commands.distribution import install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        result = install_skills(tmp_path / "nonexistent", skills_target, cfg)
        assert result.installed == 0


class TestFindSkillDebris:
    """A prior three-file skill layout (README.md, design-standards.md) folded into a
    single SKILL.md leaves orphaned siblings on disk with nothing to flag them (issue
    #1136 finding)."""

    def test_no_manifest_reports_nothing(self, tmp_path: Path) -> None:
        from sova.commands.distribution import find_skill_debris

        assert find_skill_debris(tmp_path / "nonexistent") == {}

    def test_reports_leftover_sibling_in_a_managed_skill_directory(self, skills_dir: Path, skills_target: Path) -> None:
        from sova.commands.distribution import find_skill_debris, install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)
        (skills_target / "alpha" / "README.md").write_text("Leftover.\n")

        debris = find_skill_debris(skills_target)

        assert debris == {"alpha": ["README.md"]}

    def test_unmanaged_directory_is_not_reported(self, skills_dir: Path, skills_target: Path) -> None:
        """A project-owned skill directory SOVA never installed must never be reported,
        even if it happens to hold more than one file."""
        from sova.commands.distribution import find_skill_debris, install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)
        local = skills_target / "local-only"
        local.mkdir()
        (local / "SKILL.md").write_text("# Local\n")
        (local / "NOTES.md").write_text("Notes.\n")

        assert find_skill_debris(skills_target) == {}

    def test_no_debris_reports_empty(self, skills_dir: Path, skills_target: Path) -> None:
        from sova.commands.distribution import find_skill_debris, install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)

        assert find_skill_debris(skills_target) == {}


class TestSyncRuntimeSkillsAndReport:
    """`sova commands skills-update`/`skills-sync` must also refresh a non-Claude
    runtime's own skills mirror (e.g. Codex's .agents/skills/), not only .claude/skills/.
    """

    @pytest.fixture(autouse=True)
    def _empty_canonical_commands(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep these tests focused on skills_dir: no real commands/*.md get rendered as extra skills."""
        empty = tmp_path / "empty-canonical-commands"
        empty.mkdir()
        monkeypatch.setattr("sova.agents.sync.get_canonical_dir", lambda: empty)

    def test_claude_code_runtime_prints_nothing(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        cfg = ProjectConfig()
        assert cfg.agent.runtime == "claude-code"

        _sync_runtime_skills_and_report(tmp_path, cfg)

        assert not (tmp_path / ".agents").exists()
        assert capsys.readouterr().err == ""

    def test_codex_runtime_preexisting_unmanaged_command_derived_skill_is_a_conflict_not_an_overwrite(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A locally-modified file already at the Codex mirror target must be reported, not clobbered.

        Uses a command-derived skill's prefixed name: that name is reserved for
        SOVA's own output, so pre-existing content there always goes through
        the ordinary manifest-conflict path. A standalone skill's bare name
        instead goes through materialize_combined_skill_sources()'s
        existing-content check and is silently preserved, never reported (see
        test_codex_runtime_preserves_preexisting_unmanaged_standalone_skill).
        """
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        commands_dir = tmp_path / "real-canonical-commands"
        commands_dir.mkdir()
        (commands_dir / "foo.md").write_text(
            "---\nname: foo\ndescription: Foo command.\nuser-invocable: true\n---\nDo the foo thing.\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("sova.agents.sync.get_canonical_dir", lambda: commands_dir)
        preexisting = tmp_path / ".agents" / "skills" / "sova-foo"
        preexisting.mkdir(parents=True)
        (preexisting / "SKILL.md").write_text("Hand-authored, not canonical.\n", encoding="utf-8")

        cfg = ProjectConfig()
        cfg.agent.runtime = "codex"

        _sync_runtime_skills_and_report(tmp_path, cfg)

        err = capsys.readouterr().err
        assert "sova-foo/SKILL.md" in err
        assert "Conflicts" in err
        assert (preexisting / "SKILL.md").read_text(encoding="utf-8") == "Hand-authored, not canonical.\n"

    def test_codex_runtime_preserves_preexisting_unmanaged_standalone_skill(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A standalone skill's bare name is where its own sync would also write (issue #1136):
        pre-existing unmanaged content there is preserved by never being attempted at all, even
        with force=True, since materialize_combined_skill_sources() excludes it upfront."""
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        preexisting = tmp_path / ".agents" / "skills" / "alpha"
        preexisting.mkdir(parents=True)
        (preexisting / "SKILL.md").write_text("Hand-authored, not canonical.\n", encoding="utf-8")

        cfg = ProjectConfig()
        cfg.agent.runtime = "codex"

        _sync_runtime_skills_and_report(tmp_path, cfg, force=True)

        assert (preexisting / "SKILL.md").read_text(encoding="utf-8") == "Hand-authored, not canonical.\n"
        assert "Conflicts" not in capsys.readouterr().err

    def test_codex_runtime_force_overwrites_preexisting_unmanaged_command_derived_skill(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        commands_dir = tmp_path / "real-canonical-commands"
        commands_dir.mkdir()
        (commands_dir / "foo.md").write_text(
            "---\nname: foo\ndescription: Foo command.\nuser-invocable: true\n---\nDo the foo thing.\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("sova.agents.sync.get_canonical_dir", lambda: commands_dir)
        preexisting = tmp_path / ".agents" / "skills" / "sova-foo"
        preexisting.mkdir(parents=True)
        (preexisting / "SKILL.md").write_text("Hand-authored, not canonical.\n", encoding="utf-8")

        cfg = ProjectConfig()
        cfg.agent.runtime = "codex"

        _sync_runtime_skills_and_report(tmp_path, cfg, force=True)

        assert "Hand-authored, not canonical." not in (preexisting / "SKILL.md").read_text(encoding="utf-8")
        assert "Conflicts" not in capsys.readouterr().err

    def test_codex_runtime_installs_and_reports(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        cfg = ProjectConfig()
        cfg.agent.runtime = "codex"

        _sync_runtime_skills_and_report(tmp_path, cfg)

        assert (tmp_path / ".agents" / "skills" / "alpha" / "SKILL.md").is_file()
        assert "Skills synced for runtime 'codex': 2" in capsys.readouterr().err

    def test_warns_about_orphaned_codex_mirror_after_switch_to_claude_code(
        self, tmp_path: Path, skills_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.cli.commands.commands import _sync_runtime_skills_and_report
        from sova.commands.manifest import MANIFEST_FILENAME
        from sova.config.models import ProjectConfig

        monkeypatch.setattr("sova.cli.commands.commands.get_skills_dir", lambda: skills_dir)
        codex_skills = tmp_path / ".agents" / "skills"
        codex_skills.mkdir(parents=True)
        (codex_skills / MANIFEST_FILENAME).write_text(
            '{"version": 1, "commands": {"sova-alpha/SKILL.md": {"hash": "x", "managed": true}}}',
            encoding="utf-8",
        )

        cfg = ProjectConfig()  # back to claude-code
        _sync_runtime_skills_and_report(tmp_path, cfg)

        err = capsys.readouterr().err.replace("\n", "")
        assert "codex" in err
        assert str(codex_skills) in err


# ---------------------------------------------------------------------------
# Reverse diff (drift detection)
# ---------------------------------------------------------------------------


class TestReverseDiff:
    def test_no_manifest(self, canonical_dir: Path, target_dir: Path) -> None:
        """reverse_diff_commands() returns empty when no manifest exists."""
        from sova.commands.distribution import reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        assert result.modified == []
        assert result.deleted == []
        assert result.unmanaged == []

    def test_no_local_changes(self, canonical_dir: Path, target_dir: Path) -> None:
        """reverse_diff_commands() returns empty when nothing was modified."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        assert result.modified == []
        assert result.deleted == []

    def test_detects_modified(self, canonical_dir: Path, target_dir: Path) -> None:
        """reverse_diff_commands() detects locally modified managed files."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# My improved standup\n")

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        modified_names = [e.filename for e in result.modified]
        assert "standup.md" in modified_names

        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert "My improved standup" in entry.local_content
        assert "Show standup." in entry.canonical_content

    def test_detects_deleted(self, canonical_dir: Path, target_dir: Path) -> None:
        """reverse_diff_commands() detects managed files deleted locally."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").unlink()

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        assert "standup.md" in result.deleted

    def test_detects_unmanaged(self, canonical_dir: Path, target_dir: Path) -> None:
        """reverse_diff_commands() lists files not tracked by manifest."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "my-local.md").write_text("# Local command\n")

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        assert "my-local.md" in result.unmanaged

    def test_upstream_also_changed(self, canonical_dir: Path, target_dir: Path) -> None:
        """DriftEntry.upstream_also_changed is True when canonical also differs from manifest."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Local changes\n")
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Updated.\nuser-invocable: true\ncategory: management\n---\n\nUpstream.\n"
        )

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert entry.upstream_also_changed is True

    def test_upstream_not_changed(self, canonical_dir: Path, target_dir: Path) -> None:
        """DriftEntry.upstream_also_changed is False when only local was modified."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Local only\n")

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert entry.upstream_also_changed is False

    def test_canonical_removed(self, canonical_dir: Path, target_dir: Path) -> None:
        """When canonical file is removed but local exists, upstream_also_changed is True."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Modified locally\n")
        (canonical_dir / "standup.md").unlink()

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert entry.upstream_also_changed is True
        assert entry.canonical_content == ""
        assert entry.canonical_removed is True

    def test_unreadable_local_file_skipped_not_raised(self, canonical_dir: Path, target_dir: Path) -> None:
        """A managed local file with invalid UTF-8 bytes is skipped, not raised.

        Regression test: reverse_diff_commands() must not let UnicodeDecodeError
        propagate from a single corrupted managed file, since that would fail the
        whole diff (and the dashboard's installation-review endpoint) instead of
        just omitting the one unreadable entry.
        """
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_bytes(b"\xff\xfe not valid utf-8")

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        assert "standup.md" not in [e.filename for e in result.modified]

    def test_unreadable_canonical_file_treated_as_removed(self, canonical_dir: Path, target_dir: Path) -> None:
        """A canonical source file with invalid UTF-8 bytes degrades like canonical_removed=True.

        Regression test: reverse_diff_commands() must not let UnicodeDecodeError
        propagate from a corrupted canonical file, since that would fail the whole
        diff (and the dashboard's installation-review endpoint). There's nothing to
        diff the local drift against, so it's treated the same as an upstream
        removal rather than aborting.
        """
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Modified locally\n")
        (canonical_dir / "standup.md").write_bytes(b"\xff\xfe not valid utf-8")

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert entry.canonical_removed is True
        assert entry.canonical_content == ""
        assert entry.upstream_also_changed is True

    def test_unreadable_canonical_guideline_treated_as_removed(self, guidelines_dir: Path, rules_dir: Path) -> None:
        """A canonical guideline file with invalid UTF-8 bytes degrades like canonical_removed=True.

        Regression test: unlike commands (whose corrupted canonical file is already
        filtered out by discover() before _reverse_diff_files() ever sees it, so
        canonical_removed=True is reached via the pre-existing "not in
        canonical_lookup" branch, see the sibling command test above), guidelines
        are collected by a plain glob with no pre-read, so this exercises
        _reverse_diff_files()'s own read-guard branch directly: the try/except
        around raw_canonical = canonical_path.read_text(...).
        """
        from sova.commands.distribution import install_guidelines, reverse_diff_guidelines
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(github_repo="owner/myapp", test_cmd="pytest", lint_cmd="ruff check .")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (rules_dir / "security.md").write_text("# Locally modified\n")
        (guidelines_dir / "security.md").write_bytes(b"\xff\xfe not valid utf-8")

        result = reverse_diff_guidelines(guidelines_dir, rules_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "security.md")
        assert entry.canonical_removed is True
        assert entry.canonical_content == ""
        assert entry.upstream_also_changed is True

    def test_canonical_still_present_is_not_canonical_removed(self, canonical_dir: Path, target_dir: Path) -> None:
        """canonical_removed distinguishes "upstream changed" from "upstream removed":
        both set upstream_also_changed=True, but only the latter means the filename
        is gone from source_files and a "sync" of it would be a no-op."""
        from sova.commands.distribution import install_commands, reverse_diff_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Modified locally\n")
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Standup.\nuser-invocable: true\n"
            "category: management\n---\n\nAlso changed upstream.\n"
        )

        result = reverse_diff_commands(canonical_dir, target_dir, cfg)
        entry = next(e for e in result.modified if e.filename == "standup.md")
        assert entry.upstream_also_changed is True
        assert entry.canonical_removed is False

    def test_reverse_diff_guidelines(self, tmp_path: Path) -> None:
        """reverse_diff_guidelines() works for guidelines (same engine)."""
        from sova.commands.distribution import install_guidelines, reverse_diff_guidelines
        from sova.config.models import ProjectConfig

        guidelines_dir = tmp_path / "guidelines"
        guidelines_dir.mkdir()
        (guidelines_dir / "arch.md").write_text("Architecture: {{ project_name }}\n")

        rules_dir = tmp_path / "rules"
        rules_dir.mkdir()

        cfg = ProjectConfig(github_repo="org/myapp")
        install_guidelines(guidelines_dir, rules_dir, cfg)

        (rules_dir / "arch.md").write_text("Architecture: myapp with extra notes\n")

        result = reverse_diff_guidelines(guidelines_dir, rules_dir, cfg)
        assert len(result.modified) == 1
        assert result.modified[0].filename == "arch.md"


# ---------------------------------------------------------------------------
# Reverse template rendering
# ---------------------------------------------------------------------------


class TestReverseRender:
    def test_basic(self) -> None:
        """reverse_render() replaces known values with template placeholders."""
        from sova.commands.templates import reverse_render

        content = "Run pytest to lint.\n"
        variables = {"test_cmd": "pytest"}
        result = reverse_render(content, variables)
        assert "{{ test_cmd }}" in result
        assert "pytest" not in result

    def test_multiple_variables(self) -> None:
        """reverse_render() handles multiple variables."""
        from sova.commands.templates import reverse_render

        content = "Run ruff check . then pytest.\n"
        variables = {"lint_cmd": "ruff check .", "test_cmd": "pytest"}
        result = reverse_render(content, variables)
        assert "{{ lint_cmd }}" in result
        assert "{{ test_cmd }}" in result

    def test_longer_values_first(self) -> None:
        """reverse_render() replaces longer values first to avoid partial matches."""
        from sova.commands.templates import reverse_render

        content = "Run ruff check . && pytest to check.\n"
        variables = {"check_cmd": "ruff check . && pytest", "lint_cmd": "ruff check ."}
        result = reverse_render(content, variables)
        assert "{{ check_cmd }}" in result

    def test_empty_variables(self) -> None:
        """reverse_render() is a no-op with empty dict."""
        from sova.commands.templates import reverse_render

        content = "Some content.\n"
        result = reverse_render(content, {})
        assert result == content

    def test_no_match(self) -> None:
        """reverse_render() leaves content unchanged when no values match."""
        from sova.commands.templates import reverse_render

        content = "Nothing to replace here.\n"
        variables = {"test_cmd": "pytest"}
        result = reverse_render(content, variables)
        assert result == content

    def test_overlapping_value_and_placeholder_name(self) -> None:
        """reverse_render() does not corrupt placeholders when values overlap names."""
        from sova.commands.templates import reverse_render

        content = "Clone org/repo for the repo"
        variables = {"github_repo": "org/repo", "project_name": "repo"}
        result = reverse_render(content, variables)
        assert result == "Clone {{ github_repo }} for the {{ project_name }}"


# ---------------------------------------------------------------------------
# CLI: drift and backport subcommands
# ---------------------------------------------------------------------------


class TestDriftCLI:
    def test_drift_help(self) -> None:
        """sova commands drift --help runs without error."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["commands", "drift", "--help"])
        assert result.exit_code == 0
        assert "reverse diff" in result.output.lower()

    def _invoke_drift(self, canonical_dir: Path, target_dir: Path, extra_args: list[str] | None = None) -> object:
        """Helper to invoke drift_cmd with patched canonical dir and config."""
        from unittest.mock import patch

        from typer.testing import CliRunner

        from sova.cli.commands.commands import app as commands_app
        from sova.config.models import ProjectConfig

        runner = CliRunner()
        project_root = target_dir.parent.parent
        args = ["drift", "--project", str(project_root)] + (extra_args or [])
        with (
            patch("sova.cli.commands.commands.get_canonical_dir", return_value=canonical_dir),
            patch("sova.cli.commands.commands.load_config", return_value=ProjectConfig()),
        ):
            return runner.invoke(commands_app, args)

    def test_drift_no_drift(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift shows clean message when no modifications exist."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        result = self._invoke_drift(canonical_dir, target_dir)
        assert result.exit_code == 0
        assert "No local drift" in result.output

    def test_drift_shows_modified(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift shows modified files with diff output."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# My improved standup\nNew content here.\n")

        result = self._invoke_drift(canonical_dir, target_dir)
        assert result.exit_code == 0
        assert "standup.md" in result.output
        assert "Locally modified" in result.output

    def test_drift_no_show_diff(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift --no-show-diff shows only file names."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Changed\n")

        result = self._invoke_drift(canonical_dir, target_dir, ["--no-show-diff"])
        assert result.exit_code == 0
        assert "standup.md" in result.output

    def test_drift_shows_unmanaged(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift shows unmanaged files."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "my-local.md").write_text("# Local\n")

        result = self._invoke_drift(canonical_dir, target_dir)
        assert result.exit_code == 0
        assert "my-local.md" in result.output
        assert "Unmanaged" in result.output

    def test_drift_shows_deleted(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift shows deleted managed files."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").unlink()

        result = self._invoke_drift(canonical_dir, target_dir)
        assert result.exit_code == 0
        assert "standup.md" in result.output
        assert "deleted" in result.output.lower()

    def test_drift_upstream_also_changed(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands drift annotates when upstream also changed."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Local\n")
        (canonical_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Changed.\nuser-invocable: true\ncategory: management\n---\n\nNew.\n"
        )

        result = self._invoke_drift(canonical_dir, target_dir)
        assert result.exit_code == 0
        assert "upstream also changed" in result.output

    def test_backport_help(self) -> None:
        """sova commands backport --help runs without error."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["commands", "backport", "--help"])
        assert result.exit_code == 0
        assert "back-port" in result.output.lower()

    def test_backport_dry_run(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands backport --dry-run shows content without writing."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_commands(canonical_dir, target_dir, cfg)

        (target_dir / "standup.md").write_text("# Improved standup with pytest\n")

        from typer.testing import CliRunner

        from sova.cli.commands.commands import app as commands_app

        runner = CliRunner()
        project_root = target_dir.parent.parent
        with patch("sova.cli.commands.commands.get_canonical_dir", return_value=canonical_dir):
            result = runner.invoke(
                commands_app, ["backport", "standup.md", "--dry-run", "--project", str(project_root)]
            )
        assert result.exit_code == 0
        assert "Would write to" in result.output

    def test_backport_file_not_found(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands backport reports error for missing files."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        from typer.testing import CliRunner

        from sova.cli.commands.commands import app as commands_app

        runner = CliRunner()
        project_root = target_dir.parent.parent
        result = runner.invoke(commands_app, ["backport", "nonexistent.md", "--project", str(project_root)])
        assert result.exit_code == 1

    def test_backport_invalid_kind(self, canonical_dir: Path, target_dir: Path) -> None:
        """sova commands backport reports error for invalid kind."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg)

        from typer.testing import CliRunner

        from sova.cli.commands.commands import app as commands_app

        runner = CliRunner()
        project_root = target_dir.parent.parent
        result = runner.invoke(
            commands_app, ["backport", "standup.md", "--kind", "invalid", "--project", str(project_root)]
        )
        assert result.exit_code == 1


class TestSymlinkedEntriesAreNeverWrittenThrough:
    """A symlinked installed entry must not send the render to the link's target.

    Path.write_text follows symlinks, so a project that shares a command via a
    symlink into ~/.claude/commands (the pattern _copy2_skip_identical in
    sova/git/worktree.py documents) had that shared file silently overwritten by
    any install or sync, with the symlink left pointing at corrupted content and
    the manifest recording the write as successful. Issue #1094.
    """

    def test_install_leaves_the_link_target_untouched(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        shared = target_dir.parent / "shared-develop.md"
        shared.write_text("SHARED GLOBAL COMMAND\n", encoding="utf-8")
        (target_dir / "develop.md").symlink_to(shared)

        install_commands(canonical_dir, target_dir, ProjectConfig(lint_cmd="ruff check ."))

        assert shared.read_text(encoding="utf-8") == "SHARED GLOBAL COMMAND\n"

    def test_install_replaces_the_symlink_with_a_regular_file(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        shared = target_dir.parent / "shared-develop.md"
        shared.write_text("SHARED GLOBAL COMMAND\n", encoding="utf-8")
        (target_dir / "develop.md").symlink_to(shared)

        install_commands(canonical_dir, target_dir, ProjectConfig(lint_cmd="ruff check ."))

        installed = target_dir / "develop.md"
        assert not installed.is_symlink()
        assert "ruff check ." in installed.read_text(encoding="utf-8")

    def test_replacement_is_logged(self, canonical_dir: Path, target_dir: Path) -> None:
        """Undoing a deliberate symlink must not be silent."""
        from unittest.mock import patch

        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        shared = target_dir.parent / "shared-develop.md"
        shared.write_text("SHARED GLOBAL COMMAND\n", encoding="utf-8")
        (target_dir / "develop.md").symlink_to(shared)

        with patch("sova.commands.distribution.log.warning") as mock_warning:
            install_commands(canonical_dir, target_dir, ProjectConfig())

        events = [call.args[0] for call in mock_warning.call_args_list if call.args]
        assert "commands.symlink_replaced" in events

    def test_update_leaves_the_link_target_untouched(self, canonical_dir: Path, target_dir: Path) -> None:
        """The update path writes too, so it needs the same guard as install."""
        from sova.commands.distribution import install_commands, update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(lint_cmd="ruff check .")
        install_commands(canonical_dir, target_dir, cfg)

        # Re-point an installed, manifest-tracked entry at a shared file, then
        # change canonical so the update actually rewrites it.
        shared = target_dir.parent / "shared-develop.md"
        shared.write_text("SHARED GLOBAL COMMAND\n", encoding="utf-8")
        installed = target_dir / "develop.md"
        installed.unlink()
        installed.symlink_to(shared)
        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Develop a feature.\n---\n\nUpdated: `{{ lint_cmd }}`.\n",
            encoding="utf-8",
        )

        update_commands(canonical_dir, target_dir, cfg, force=True)

        assert shared.read_text(encoding="utf-8") == "SHARED GLOBAL COMMAND\n"

    def test_write_outside_the_target_directory_is_refused(self, target_dir: Path) -> None:
        """The containment guarantee is enforced, not merely assumed of callers.

        A filename is always a single component from a directory listing, so this
        cannot trigger through normal flow; it fails loudly rather than skipping
        the file, which would leave the manifest recording a hash for something
        never written. SonarCloud flagged the unguarded helper as a path-traversal
        sink (pythonsecurity:S2083).
        """
        from sova.commands.distribution import _write_rendered

        escaped = target_dir / ".." / "escaped.md"
        with pytest.raises(ValueError, match="refusing to write outside"):
            _write_rendered(target_dir, escaped, "content")

        assert not (target_dir.parent / "escaped.md").exists()

    def test_write_inside_a_subdirectory_is_allowed(self, target_dir: Path) -> None:
        """Skills install as `<name>/SKILL.md`, so nested destinations must pass."""
        from sova.commands.distribution import _write_rendered

        nested = target_dir / "my-skill" / "SKILL.md"
        nested.parent.mkdir(parents=True, exist_ok=True)
        _write_rendered(target_dir, nested, "skill body")

        assert nested.read_text(encoding="utf-8") == "skill body"

    def test_regular_file_write_is_unchanged(self, canonical_dir: Path, target_dir: Path) -> None:
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        (target_dir / "develop.md").write_text("stale content\n", encoding="utf-8")

        install_commands(canonical_dir, target_dir, ProjectConfig(lint_cmd="ruff check ."))

        assert "ruff check ." in (target_dir / "develop.md").read_text(encoding="utf-8")


class TestCommandShellSnippets:
    """Shell snippets in the shipped commands must be valid `gh` invocations."""

    @staticmethod
    def _jq_arg_offender_lines(text: str) -> list[int]:
        """1-indexed lines where `--jq` is followed later by `--arg`.

        Shell continuation lines (trailing `\\`) are joined before matching,
        so a `--jq \\` / `--arg ...` split across two physical lines is still
        caught; the offending line number reported is where the snippet starts.
        `--arg` need not be adjacent to `--jq`: a jq expression (or other
        flags) between them, e.g. `--jq '.[].databaseId' --arg sha ...`,
        is still an invalid `gh` invocation and must still be caught.
        """
        import re

        lines = text.splitlines()
        offenders = []
        i = 0
        while i < len(lines):
            start_lineno = i + 1
            joined = lines[i]
            while joined.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                joined = joined.rstrip()[:-1] + " " + lines[i]
            if re.search(r"--jq\b.*--arg\b", joined):
                offenders.append(start_lineno)
            i += 1
        return offenders

    def test_no_command_passes_arguments_to_gh_jq(self) -> None:
        """`gh`'s `--jq` takes one expression and has no `--arg`.

        `gh run list ... --jq --arg sha "$HEAD_SHA" '<expr>'` fails with
        `unknown command "sha"` before listing anything, which left `/pr`'s
        CI wait unable to find the run it was waiting for. Filter with the
        command's own flag (`gh run list --commit`) or pipe to a real `jq`.
        """
        from sova.commands.catalog import get_canonical_dir

        offenders = [
            f"{path.name}:{lineno}"
            for path in sorted(get_canonical_dir().glob("*.md"))
            for lineno in self._jq_arg_offender_lines(path.read_text(encoding="utf-8"))
        ]
        assert offenders == []

    def test_continuation_split_invocation_is_detected(self) -> None:
        """A `--jq` / `--arg` split across a shell continuation must still be caught."""
        text = "gh run list --jq \\\n  --arg sha \"$HEAD_SHA\" '.[]'\n"
        assert self._jq_arg_offender_lines(text) == [1]

    def test_arg_after_jq_expression_is_detected(self) -> None:
        """`--arg` following a jq expression (not immediately after `--jq`) is still invalid."""
        text = "gh run list --json databaseId --jq '.[].databaseId' --arg sha \"$HEAD_SHA\"\n"
        assert self._jq_arg_offender_lines(text) == [1]
