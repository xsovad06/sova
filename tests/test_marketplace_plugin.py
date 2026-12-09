"""Structural validation for the plugins/sova/ Claude Code plugin package.

Validates the package SOVA publishes to the Claude AI Helpers Marketplace
(https://github.com/openshift-eng/ai-helpers) against that marketplace's
documented plugin.json / OWNERS / command frontmatter conventions, and
against SOVA's own root-level marketplace.json used for direct install.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from sova.commands import marketplace_export

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PLUGIN_DIR = _REPO_ROOT / "plugins" / "sova"
_COMMANDS_DIR = _PLUGIN_DIR / "commands"
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)", re.DOTALL)
_TEMPLATE_VAR_RE = re.compile(r"\{\{\s*\w+\s*\}\}")
_WORKFLOW_REFERENCE_RE = re.compile(r"`[\w-]+`\s+workflow\b")
_REQUIRED_SECTIONS = ("## Name", "## Synopsis", "## Description", "## Implementation")


def _parse_frontmatter(path: Path) -> tuple[dict[str, str], str]:
    content = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(content)
    assert match, f"{path} is missing YAML frontmatter delimited by '---'"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        fields[key.strip()] = value.strip().strip('"')
    return fields, match.group(2)


def _load_changelog_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """scripts/changelog.py is a standalone script, not a package module."""
    path = _REPO_ROOT / "scripts" / "changelog.py"
    spec = importlib.util.spec_from_file_location("changelog_script_for_marketplace", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first (@dataclass resolves the module of the class it decorates through sys.modules), and
    # removed again by monkeypatch so the entry does not outlive the test.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _command_files() -> list[Path]:
    return sorted(_COMMANDS_DIR.glob("*.md"))


class TestPluginManifest:
    def test_plugin_json_is_valid(self) -> None:
        path = _PLUGIN_DIR / ".claude-plugin" / "plugin.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["name"] == "sova"
        assert data["description"]
        assert re.match(r"^\d+\.\d+\.\d+$", data["version"])
        assert data["author"]["name"]

    def test_plugin_json_version_matches_the_last_release(self) -> None:
        """plugin.json's version must be derived from CHANGELOG.md's last release, not hand-set.

        Prevents the version drift called out in issue #324's review: a hardcoded
        "1.0.0" that never tracked the package's actual version.
        """
        path = _PLUGIN_DIR / ".claude-plugin" / "plugin.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == marketplace_export.read_release_version()

    def test_release_heading_format_matches_the_changelog_generator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """read_release_version() must parse the heading scripts/changelog.py writes, or `make marketplace` breaks."""
        changelog_script = _load_changelog_script(monkeypatch)
        changelog_path = tmp_path / "CHANGELOG.md"
        changelog_path.write_text(
            changelog_script.render_changelog([("1.2.3 (2026-01-01)", []), ("1.2.2 (2025-12-01)", [])]),
            encoding="utf-8",
        )
        monkeypatch.setattr(marketplace_export, "_CHANGELOG_PATH", changelog_path)
        assert marketplace_export.read_release_version() == "1.2.3"

    def test_changelog_release_is_not_behind_the_latest_tag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pushed `vX.Y.Z` tag without a regenerated CHANGELOG would make plugin.json lag `sova --version`.

        The CHANGELOG may be ahead of the tags (the release commit lands before its tag), never behind.
        Skipped where no release tag is visible (a clone without tags, or before the first release tag exists);
        the CI test job fetches tags, so once a tag exists it runs there.
        """
        changelog_script = _load_changelog_script(monkeypatch)
        try:
            tags = changelog_script.release_tags(_REPO_ROOT)
        except RuntimeError:
            pytest.skip("not a git checkout")
        if not tags:
            pytest.skip("no vX.Y.Z release tag in this checkout")
        released = tuple(int(part) for part in marketplace_export.read_release_version().split("."))
        latest_name, latest = max(tags, key=lambda tag: tag[1])
        assert released >= latest, f"CHANGELOG.md's last release is older than tag {latest_name}"

    def test_owners_file_present(self) -> None:
        content = (_PLUGIN_DIR / "OWNERS").read_text(encoding="utf-8")
        assert "approvers:" in content
        assert "reviewers:" in content
        assert "ai-helpers-admins" in content

    def test_readme_present(self) -> None:
        content = (_PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
        assert "/plugin install sova@" in content


class TestRootMarketplace:
    def test_marketplace_json_registers_sova_plugin(self) -> None:
        path = _REPO_ROOT / ".claude-plugin" / "marketplace.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        plugins = {p["name"]: p for p in data["plugins"]}
        assert "sova" in plugins
        assert plugins["sova"]["source"] == "./plugins/sova"

    def test_marketplace_json_matches_plugin_json(self) -> None:
        """description/version must be copied from plugin.json, not hand-duplicated.

        plugin.json is the single source of truth for these fields (see
        marketplace_export._sync_marketplace_json); a hand-edited marketplace.json
        entry would silently diverge from the plugin it describes.
        """
        marketplace_data = json.loads((_REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
        plugin_data = json.loads((_PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        entry = next(p for p in marketplace_data["plugins"] if p["name"] == "sova")
        assert entry["description"] == plugin_data["description"]
        assert entry["version"] == plugin_data["version"]


class TestPluginCommands:
    def test_command_files_match_selected_commands(self) -> None:
        stems = {p.stem for p in _command_files()}
        assert stems == set(marketplace_export.SELECTED_COMMANDS)

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_frontmatter_has_required_fields(self, path: Path) -> None:
        fields, _ = _parse_frontmatter(path)
        assert fields.get("description"), f"{path} frontmatter missing 'description'"
        assert "argument-hint" in fields, f"{path} frontmatter missing 'argument-hint'"

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_body_has_required_sections(self, path: Path) -> None:
        _, body = _parse_frontmatter(path)
        for section in _REQUIRED_SECTIONS:
            assert section in body, f"{path} is missing required section '{section}'"

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_name_section_matches_plugin_prefix(self, path: Path) -> None:
        _, body = _parse_frontmatter(path)
        assert f"sova:{path.stem}" in body, f"{path} 'Name' section must be 'sova:{path.stem}'"

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_no_sova_template_variables_leak(self, path: Path) -> None:
        content = path.read_text(encoding="utf-8")
        assert not _TEMPLATE_VAR_RE.search(content), (
            f"{path} contains an unresolved SOVA template variable "
            "(e.g. {{ check_cmd }}); standalone marketplace users have no renderer for it"
        )

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_no_hard_sova_dependencies(self, path: Path) -> None:
        content = path.read_text(encoding="utf-8")
        # "sova checks": the pipeline-scoped full-check reuse cache (issue
        # #1158). Its canonical `if sova checks should-skip ...` block renders
        # as a plausible-looking bash script calling a CLI a standalone plugin
        # user does not have, so _SUBSTITUTIONS collapses it back to the plain
        # check command.
        for forbidden in ("sova.toml", "sova install", "sova checks", "SOVA pipeline"):
            assert forbidden not in content, f"{path} references SOVA-specific setup: {forbidden!r}"

    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_no_unresolved_workflow_cross_references(self, path: Path) -> None:
        """No raw "`name` workflow" cross-reference syntax may survive rendering.

        `_IN_PLUGIN_WORKFLOW_RE` turns a bundled name into a real `/name` slash
        reference; `_SUBSTITUTIONS` rewrites every other (unbundled) name into
        plain prose. A match here means a canonical command grew a new
        cross-reference that neither path accounts for, leaving a standalone
        marketplace user pointed at a workflow they cannot run (issue #1124,
        PR #1143 round 2: `find-task`, `develop-full`, `extract-knowledge`, and
        `review-pr` all leaked through this way).
        """
        content = path.read_text(encoding="utf-8")
        leaked = _WORKFLOW_REFERENCE_RE.findall(content)
        assert not leaked, f"{path} has unresolved workflow cross-reference(s): {leaked!r}"


# A `/name` slash reference to a canonical command the plugin does not bundle is a dead end for a standalone user.
# `/verify-local` is allowed: the canonical `/pr` guards it in both directions ("If the project has a `/verify-local`
# command" and "Skip if no `/verify-local` command exists"), so the reference is conditional, never a dead end.
_SLASH_ALLOWLIST = frozenset({"verify-local"})
_UNBUNDLED = sorted(
    {p.stem for p in marketplace_export._COMMANDS_DIR.glob("*.md")} - set(marketplace_export.SELECTED_COMMANDS),
    key=len,
    reverse=True,
)
# A command token: not part of a path (`.claude/commands/integrate-pr.md`) or a longer name (`/review-full`).
_SLASH_RE = re.compile(rf"(?<![\w./-])/({'|'.join(map(re.escape, _UNBUNDLED))})(?![\w-])")


class TestStandaloneReferences:
    @pytest.mark.parametrize("path", _command_files(), ids=lambda p: p.stem)
    def test_no_slash_reference_to_an_unbundled_command(self, path: Path) -> None:
        names = {m.group(1) for m in _SLASH_RE.finditer(path.read_text(encoding="utf-8"))} - _SLASH_ALLOWLIST
        assert not names, (
            f"{path} names unbundled command(s) {sorted(names)}: reword the canonical text or add a "
            "_SUBSTITUTIONS entry in sova/commands/marketplace_export.py, then run `make marketplace`"
        )

    def test_a_path_or_a_longer_name_is_not_a_slash_reference(self) -> None:
        text = "see `.claude/commands/integrate-pr.md` and run /review-pr-x or /integrate-pr now"
        assert [m.group(1) for m in _SLASH_RE.finditer(text)] == ["integrate-pr"]

    def test_exported_pr_runs_no_sova_pr_call(self) -> None:
        assert "sova pr" not in (_COMMANDS_DIR / "pr.md").read_text(encoding="utf-8")

    def test_exported_pr_drops_the_title_scope_call_and_keeps_the_title_line_clean(self) -> None:
        """The strip is tied to the paragraph's wording: a reword must not ship `sova pr title-scope` to a plugin-only
        install, and the **Title** line must still end before **Body** (#1650)."""
        text = (_COMMANDS_DIR / "pr.md").read_text(encoding="utf-8")
        assert "title-scope" not in text
        title_line = next(line for line in text.splitlines() if line.strip().startswith("**Title**"))
        assert not title_line.rstrip().endswith(":")
        assert text.index("**Title**") < text.index("**Body**")

    def test_every_substitution_matches_a_selected_command(self) -> None:
        """A pattern that matches nothing is dead: the prose it targeted changed, so it silently does nothing."""
        texts = []
        for name in marketplace_export.SELECTED_COMMANDS:
            text = (marketplace_export._COMMANDS_DIR / f"{name}.md").read_text(encoding="utf-8")
            for pattern, replacement in marketplace_export._IN_PLUGIN_WORKFLOW_RE:
                text = pattern.sub(replacement, text)
            texts.append(text)
        dead = []
        for pattern, replacement in marketplace_export._SUBSTITUTIONS:
            if not any(pattern.search(text) for text in texts):
                dead.append(pattern.pattern[:80])
            texts = [pattern.sub(replacement, text) for text in texts]
        assert not dead, f"dead _SUBSTITUTIONS pattern(s), remove or update them: {dead}"

    @pytest.mark.parametrize(
        ("rows", "verdict"),
        [
            ('[{"name":"a","bucket":"pass","link":"x"},{"name":"b","bucket":"skipping","link":"y"}]', "CI PASSED"),
            ('[{"name":"a","bucket":"pass","link":"x"},{"name":"b","bucket":"fail","link":"y"}]', "CI FAILED"),
            ('[{"name":"a","bucket":"cancel","link":"x"}]', "CI CANCELED"),
        ],
    )
    def test_exported_ci_wait_prints_the_verdicts_the_prompt_reads(
        self, tmp_path: Path, rows: str, verdict: str
    ) -> None:
        out = self._wait_ci(tmp_path, rows)
        assert out.splitlines()[-1].startswith(verdict), out

    @staticmethod
    def _bin(tmp_path: Path, gh_body: str) -> dict[str, str]:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        for name, body in (("gh", gh_body), ("sleep", "exit 0")):
            fake = bin_dir / name
            fake.write_text(f"#!/usr/bin/env bash\n{body}\n")
            fake.chmod(0o755)
        return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}

    def _wait_ci(self, tmp_path: Path, rows: str, rules: str = "[]", runs: str = "1") -> str:
        env = self._bin(
            tmp_path,
            'case "$1 $2" in \'pr view\') case "$*" in *baseRefName*) echo main ;; *) echo abc123 ;; esac ;; '
            "'api repos/{owner}/{repo}/rules/branches/main') "
            f"printf '%s' '{rules}' ;; api*) echo {runs} ;; *) printf '%s' '{rows}' ;; esac",
        )
        result = subprocess.run(
            ["bash", "-c", marketplace_export._GENERIC_WAIT_CI], capture_output=True, text=True, timeout=30, env=env
        )
        return result.stdout.strip()

    def test_exported_ci_wait_never_passes_while_a_required_check_is_unregistered(self, tmp_path: Path) -> None:
        rules = '["build","sonar"]'
        out = self._wait_ci(tmp_path, '[{"name":"build","bucket":"pass","link":"x"}]', rules=rules)
        assert out.splitlines()[-1].startswith("CI PENDING"), out
        assert "missing: 1 required check(s) not registered" in out

    def test_exported_ci_wait_passes_once_every_required_check_passed(self, tmp_path: Path) -> None:
        rows = '[{"name":"build","bucket":"pass","link":"x"},{"name":"lint","bucket":"fail","link":"y"}]'
        out = self._wait_ci(tmp_path, rows, rules='["build"]')
        assert out.splitlines()[-1].startswith("CI PASSED"), out
        assert "(head abc123)" in out

    def test_exported_ci_wait_reports_no_ci_triggered_without_checks_or_runs(self, tmp_path: Path) -> None:
        out = self._wait_ci(tmp_path, "[]", runs="0")
        assert out.splitlines()[-1] == "NO CI TRIGGERED: no check and no workflow run for head abc123", out

    def test_exported_ci_wait_reports_no_checks_when_a_run_exists(self, tmp_path: Path) -> None:
        out = self._wait_ci(tmp_path, "[]", runs="1")
        assert out.splitlines()[-1].startswith("NO CHECKS"), out

    def _check_text(self, tmp_path: Path, body: str, message: str = "feat(x): add b") -> str:
        git_env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_AUTHOR_NAME": "T",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "T",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        tmp_path.mkdir(exist_ok=True)
        repo = tmp_path / "repo"
        repo.mkdir()

        def git(*args: str) -> None:
            subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=git_env)

        git("init", "-q", "-b", "main")
        git("config", "user.email", "t@example.com")
        git("commit", "-q", "--allow-empty", "-m", "base")
        git("update-ref", "refs/remotes/origin/main", "HEAD")
        git("commit", "-q", "--allow-empty", "-m", message)
        body_file = tmp_path / "body.md"
        body_file.write_text(body, encoding="utf-8")
        env = {**git_env, **self._bin(tmp_path, "echo main"), "BODY_FILE": str(body_file), "ISSUE": "1340"}
        result = subprocess.run(
            ["bash", "-c", marketplace_export._GENERIC_CHECK_TEXT],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            cwd=repo,
        )
        return result.stdout.strip()

    def test_exported_text_check_flags_attribution_in_the_body(self, tmp_path: Path) -> None:
        assert "Generated with Claude" in self._check_text(tmp_path, "Summary\n\nGenerated with Claude Code\n")

    def test_exported_text_check_ignores_code_and_flags_prose(self, tmp_path: Path) -> None:
        dd = " " + "-" * 2 + " "
        body = f"Closes #1340\n`Closes #12`\n```bash\ngit diff{dd}file.txt\n```\n`a{dd}b`\n"
        assert self._check_text(tmp_path, body) == ""
        flagged = self._check_text(tmp_path / "second", f"Closes #12\nprose{dd}dash\n")
        assert "Closes #12" in flagged
        assert "prose" in flagged


class TestNoDrift:
    """Guards against plugins/sova/commands/*.md drifting from commands/*.md.

    Issue #324's review flagged that hand-authored plugin commands have no
    mechanism to catch them silently diverging from the canonical source they're
    supposed to package. marketplace_export.render_command() mechanically derives
    the marketplace file from the canonical commands/{name}.md; if a maintainer
    edits either side without running `make marketplace`, this test fails.
    """

    @pytest.mark.parametrize("name", marketplace_export.SELECTED_COMMANDS)
    def test_generated_command_matches_source(self, name: str) -> None:
        checked_in = (_COMMANDS_DIR / f"{name}.md").read_text(encoding="utf-8")
        regenerated = marketplace_export.render_command(name)
        assert checked_in == regenerated, (
            f"plugins/sova/commands/{name}.md is out of sync with sova/commands/data/commands/{name}.md. "
            "Run `make marketplace` and commit the result."
        )

    def test_manifest_source_hashes_match_current_commands(self) -> None:
        manifest = json.loads((_PLUGIN_DIR / ".marketplace-manifest.json").read_text(encoding="utf-8"))
        for rel_path, recorded_hash in manifest["source_hashes"].items():
            actual = hashlib.sha256((_REPO_ROOT / rel_path).read_bytes()).hexdigest()
            assert actual == recorded_hash, (
                f"{rel_path} changed since the marketplace package was last generated. "
                "Run `make marketplace` and commit the result."
            )

    def test_manifest_covers_exactly_the_selected_commands(self) -> None:
        manifest = json.loads((_PLUGIN_DIR / ".marketplace-manifest.json").read_text(encoding="utf-8"))
        recorded = {Path(p).stem for p in manifest["source_hashes"]}
        assert recorded == set(marketplace_export.SELECTED_COMMANDS)


class TestExportEndToEnd:
    """Exercises export()/main() against an isolated fixture repo, not the real one.

    The structural tests above only read files already generated by a prior
    `make marketplace` run; none of them call export()/main() themselves, leaving
    the write path (export, _sync_marketplace_json, _build_plugin_json, main) and
    render_command's error branch uncovered. Every path constant is monkeypatched
    to a tmp_path fixture so this never touches the real repo tree.
    """

    @staticmethod
    def _write_command(path: Path, description: str = "Test command") -> None:
        path.write_text(
            f"---\nname: test\ndescription: {description}\ncategory: core\n---\n## Name\n\ntest\n\nBody text.\n",
            encoding="utf-8",
        )

    def _isolate(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str = "9.9.9") -> dict[str, Path]:
        repo_root = tmp_path
        commands_dir = repo_root / "commands"
        commands_dir.mkdir()
        plugin_dir = repo_root / "plugins" / "sova"
        plugin_commands_dir = plugin_dir / "commands"
        plugin_json_path = plugin_dir / ".claude-plugin" / "plugin.json"
        plugin_json_path.parent.mkdir(parents=True)
        marketplace_json_path = repo_root / ".claude-plugin" / "marketplace.json"
        marketplace_json_path.parent.mkdir(parents=True)
        manifest_path = plugin_dir / ".marketplace-manifest.json"
        changelog_path = repo_root / "CHANGELOG.md"

        for name in marketplace_export.SELECTED_COMMANDS:
            self._write_command(commands_dir / f"{name}.md")

        marketplace_json_path.write_text(
            json.dumps(
                {
                    "plugins": [
                        {
                            "name": "sova",
                            "description": "stale",
                            "version": "0.0.0",
                            "source": "./plugins/sova",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        changelog_path.write_text(
            f"# Changelog\n\n## Unreleased\n\n- later\n\n## {version} (2026-11-27)\n\n## 0.1.0 (2026-01-01)\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(marketplace_export, "_REPO_ROOT", repo_root)
        monkeypatch.setattr(marketplace_export, "_COMMANDS_DIR", commands_dir)
        monkeypatch.setattr(marketplace_export, "_PLUGIN_DIR", plugin_dir)
        monkeypatch.setattr(marketplace_export, "_PLUGIN_COMMANDS_DIR", plugin_commands_dir)
        monkeypatch.setattr(marketplace_export, "_PLUGIN_JSON_PATH", plugin_json_path)
        monkeypatch.setattr(marketplace_export, "_MARKETPLACE_JSON_PATH", marketplace_json_path)
        monkeypatch.setattr(marketplace_export, "_MANIFEST_PATH", manifest_path)
        monkeypatch.setattr(marketplace_export, "_CHANGELOG_PATH", changelog_path)

        return {
            "plugin_commands_dir": plugin_commands_dir,
            "plugin_json_path": plugin_json_path,
            "marketplace_json_path": marketplace_json_path,
            "manifest_path": manifest_path,
            "changelog_path": changelog_path,
        }

    def test_export_writes_plugin_json_marketplace_json_and_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = self._isolate(tmp_path, monkeypatch)

        hashes = marketplace_export.export()

        assert marketplace_export.read_release_version() == "9.9.9"

        plugin_json = json.loads(paths["plugin_json_path"].read_text(encoding="utf-8"))
        assert plugin_json["name"] == "sova"
        assert plugin_json["version"] == "9.9.9"

        marketplace_json = json.loads(paths["marketplace_json_path"].read_text(encoding="utf-8"))
        entry = marketplace_json["plugins"][0]
        assert entry["version"] == "9.9.9"
        assert entry["description"] == plugin_json["description"]
        assert entry["source"] == "./plugins/sova"  # untouched marketplace-only field

        manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
        assert manifest["version"] == "9.9.9"
        assert set(hashes) == {f"commands/{name}.md" for name in marketplace_export.SELECTED_COMMANDS}
        assert manifest["source_hashes"] == hashes

        for name in marketplace_export.SELECTED_COMMANDS:
            assert (paths["plugin_commands_dir"] / f"{name}.md").exists()

    def test_export_refuses_a_changelog_with_no_release(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Before any release there is no version to publish, and inventing one would mislabel the plugin."""
        paths = self._isolate(tmp_path, monkeypatch)
        paths["changelog_path"].write_text("# Changelog\n\n## Unreleased\n\n- x\n", encoding="utf-8")

        with pytest.raises(ValueError, match="no released version"):
            marketplace_export.export()

    def test_export_deletes_obsolete_command_files(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        paths = self._isolate(tmp_path, monkeypatch)
        paths["plugin_commands_dir"].mkdir(parents=True, exist_ok=True)
        stale_path = paths["plugin_commands_dir"] / "retired-command.md"
        self._write_command(stale_path)

        marketplace_export.export()

        assert not stale_path.exists()
        stems = {p.stem for p in paths["plugin_commands_dir"].glob("*.md")}
        assert stems == set(marketplace_export.SELECTED_COMMANDS)

    def test_main_prints_export_summary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._isolate(tmp_path, monkeypatch)

        marketplace_export.main()

        out = capsys.readouterr().out
        assert f"Exported {len(marketplace_export.SELECTED_COMMANDS)} commands" in out

    def test_render_command_raises_on_missing_frontmatter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        commands_dir = tmp_path / "commands"
        commands_dir.mkdir()
        (commands_dir / "develop.md").write_text("no frontmatter here\n", encoding="utf-8")
        monkeypatch.setattr(marketplace_export, "_COMMANDS_DIR", commands_dir)

        with pytest.raises(ValueError, match="no valid frontmatter"):
            marketplace_export.render_command("develop")
