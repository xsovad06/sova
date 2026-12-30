"""Tests for SOVA command distribution and adaptation system."""

from __future__ import annotations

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
    def test_command_entry_fields(self, canonical_dir: Path) -> None:
        """CommandEntry has expected fields from frontmatter."""
        from sova.commands.catalog import discover

        commands = {c.name: c for c in discover(canonical_dir)}
        dev = commands["develop"]
        assert dev.description == "Develop a feature."
        assert dev.category == "core"
        assert dev.user_invocable is True
        assert dev.path == canonical_dir / "develop.md"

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

    def test_build_variables_includes_arguments_as_claude_literal_token(self) -> None:
        """{{ arguments }} must render as Claude's own $ARGUMENTS substitution token."""
        from sova.commands.templates import build_variables, render_command
        from sova.config.models import ProjectConfig

        variables = build_variables(ProjectConfig())
        assert variables["arguments"] == "$ARGUMENTS"
        assert render_command("Task: {{ arguments }}\n", variables) == "Task: $ARGUMENTS\n"


class TestFenceAwareProse:
    """split_fenced_lines()/dedash_prose(): the shared code-vs-prose split both renderers rely on."""

    def test_dedash_keeps_inline_code_spans(self) -> None:
        from sova.commands.templates import dedash_prose

        sep = " -" + "- "
        assert dedash_prose(f"run `git diff{sep}<file>`{sep}then") == f"run `git diff{sep}<file>`: then"

    def test_split_handles_tilde_fences_and_indentation(self) -> None:
        from sova.commands.templates import split_fenced_lines

        paired = split_fenced_lines("a\n  ~~~\n  code\n  ~~~\nb")

        assert [fenced for fenced, _ in paired] == [False, True, True, True, False]


# ---------------------------------------------------------------------------
# manifest.py: manifest tracking
# ---------------------------------------------------------------------------


class TestManifest:
    def test_read_manifest_non_utf8_file_returns_none(self, target_dir: Path) -> None:
        """read_manifest() treats undecodable bytes like invalid JSON instead of raising."""
        from sova.commands.manifest import MANIFEST_FILENAME, read_manifest

        (target_dir / MANIFEST_FILENAME).write_bytes(b"\xff\xfe\x00 not utf-8")

        assert read_manifest(target_dir) is None

    def test_update_manifest_entry(self, target_dir: Path) -> None:
        """update_manifest() updates individual entries."""
        from sova.commands.manifest import create_manifest, read_manifest, update_manifest

        create_manifest(target_dir, {"develop.md": "old_hash"})
        update_manifest(target_dir, "develop.md", "new_hash")

        manifest = read_manifest(target_dir)
        assert manifest is not None
        assert manifest.commands["develop.md"].hash == "new_hash"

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
    def test_install_skips_autonomous_by_default(self, canonical_dir: Path, target_dir: Path) -> None:
        """install_commands() skips autonomous commands unless opted in."""
        from sova.commands.distribution import install_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        install_commands(canonical_dir, target_dir, cfg, include_autonomous=False)

        assert not (target_dir / "review-pr.md").exists()
        assert (target_dir / "develop.md").exists()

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


class TestUpdateFilenamesAllowList:
    def test_empty_filenames_on_fresh_target_creates_no_manifest(self, canonical_dir: Path, target_dir: Path) -> None:
        """An explicit empty selection on a never-installed target must not create a manifest."""
        from sova.commands.distribution import update_commands
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()

        result = update_commands(canonical_dir, target_dir, cfg, filenames=[])

        assert result.updated == 0
        assert not (target_dir / ".sova-manifest.json").exists()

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


# ---------------------------------------------------------------------------
# CLI integration (sova commands list/diff/update)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# diff_guidelines: guideline diff detection
# ---------------------------------------------------------------------------


class TestDiffGuidelines:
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
    def test_collect_skills_empty(self, tmp_path: Path) -> None:
        """_collect_skills() returns empty list for missing directory."""
        from sova.commands.distribution import _collect_skills

        assert _collect_skills(tmp_path / "nonexistent") == []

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

    def test_collect_skills_skips_non_directories(self, skills_dir: Path) -> None:
        """_collect_skills() skips files that are not directories."""
        from sova.commands.distribution import _collect_skills

        # Add a regular file in the skills directory
        (skills_dir / "stray-file.txt").write_text("not a skill")
        files = _collect_skills(skills_dir)
        keys = [k for k, _ in files]
        assert not any("stray-file" in k for k in keys)
        assert "alpha/SKILL.md" in keys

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

    def test_reports_leftover_sibling_in_a_managed_skill_directory(self, skills_dir: Path, skills_target: Path) -> None:
        from sova.commands.distribution import find_skill_debris, install_skills
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig(test_cmd="pytest", lint_cmd="ruff check .")
        install_skills(skills_dir, skills_target, cfg)
        (skills_target / "alpha" / "README.md").write_text("Leftover.\n")

        debris = find_skill_debris(skills_target)

        assert debris == {"alpha": ["README.md"]}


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


# ---------------------------------------------------------------------------
# Reverse template rendering
# ---------------------------------------------------------------------------


class TestReverseRender:
    def test_empty_variables(self) -> None:
        """reverse_render() is a no-op with empty dict."""
        from sova.commands.templates import reverse_render

        content = "Some content.\n"
        result = reverse_render(content, {})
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
