"""Technology guidance (#1740): one file per project type, outside ``.claude/rules/``, named by the coding prompts."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any, get_args
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.cli.commands.project import _uninstall
from sova.commands.catalog import get_guidelines_dir
from sova.commands.distribution import install_guidelines
from sova.commands.manifest import read_manifest, write_manifest
from sova.commands.self_render import SELF_PROJECT_TYPE, render_self_guidance, repo_root
from sova.commands.tech_guidance import (
    GUIDANCE_SUBDIR,
    diff_tech_guidance,
    get_tech_guidelines_dir,
    guidance_line,
    reverse_diff_tech_guidance,
    review_tech_guidance,
    sync_tech_guidance,
)
from sova.config.models import ProjectConfig
from sova.config.settings_meta import REGISTRY
from sova.core.context import ExecutionContext
from sova.core.steps.address_review import AddressReviewStep
from sova.core.steps.develop import DevelopStep
from sova.git.worktree import ensure_claude_artifacts, missing_claude_artifacts
from sova.knowledge.personas import detect_persona
from sova.llm.models import LLMResult
from sova.mcp.server import create_server

_TYPES = sorted(path.stem for path in get_tech_guidelines_dir().glob("*.md"))
_AUTO = ProjectConfig()
_OFF = ProjectConfig(project_type="none")
_LINE = "Before changing code, read `.claude/guidance/django.md`: the mistakes reviews keep finding in this technology."

runner = CliRunner()


def _django(root: Path) -> Path:
    """A Django project as real ones lay it out: manage.py one directory down, dependencies in a Pipfile."""
    (root / "backend").mkdir(parents=True, exist_ok=True)
    (root / "backend" / "manage.py").write_text("", encoding="utf-8")
    (root / "Pipfile").write_text('[packages]\nDjango = "*"\n', encoding="utf-8")
    return root


def _installed(root: Path) -> list[str]:
    return sorted(path.name for path in (root / GUIDANCE_SUBDIR).glob("*.md"))


class TestShippedFiles:
    def test_every_explicit_type_has_a_file_and_every_file_a_type(self) -> None:
        choices = get_args(ProjectConfig.model_fields["project_type"].annotation)
        meta = next(entry for entry in REGISTRY if entry.key == "project_type")

        assert list(choices) == ["auto", "none", *_TYPES]
        assert meta.options == choices

    def test_no_file_shares_a_name_with_a_topic_guideline(self) -> None:
        """The dashboard sync sends both kinds in one list of names."""
        topics = {path.stem for path in get_guidelines_dir().glob("*.md")}

        assert _TYPES
        assert not topics & set(_TYPES)

    @pytest.mark.parametrize("name", _TYPES)
    def test_a_file_is_short_and_needs_no_rendering(self, name: str) -> None:
        text = (get_tech_guidelines_dir() / f"{name}.md").read_text(encoding="utf-8")

        assert len(text.splitlines()) < 100
        assert not re.search(r"\{\{\s*\w+\s*\}\}", text)

    def test_the_package_ships_the_files(self) -> None:
        pyproject = (repo_root() / "pyproject.toml").read_text(encoding="utf-8")

        assert '"data/guidelines/tech/*.md"' in pyproject

    def test_this_repository_carries_a_current_copy_of_its_own_file(self, tmp_path: Path) -> None:
        render_self_guidance(tmp_path)

        checked_in = repo_root() / GUIDANCE_SUBDIR
        assert detect_persona(repo_root()) == SELF_PROJECT_TYPE
        assert _installed(repo_root()) == [f"{SELF_PROJECT_TYPE}.md"]
        for path in (tmp_path / GUIDANCE_SUBDIR).iterdir():
            assert (checked_in / path.name).read_text(encoding="utf-8") == path.read_text(encoding="utf-8"), (
                f"{path.name} is out of date. Run `make commands-render` and commit the result."
            )


class TestSync:
    def test_a_detected_project_gets_exactly_its_own_tracked_file(self, tmp_path: Path) -> None:
        result = sync_tech_guidance(_django(tmp_path), _AUTO)

        assert result.updated_files == ["django.md"]
        assert _installed(tmp_path) == ["django.md"]
        manifest = read_manifest(tmp_path / GUIDANCE_SUBDIR)
        assert manifest is not None
        assert manifest.commands["django.md"].managed
        assert not (tmp_path / ".claude" / "rules").exists()

    @pytest.mark.parametrize("marker", [None, "go.mod"], ids=["nothing-detected", "type-without-a-file"])
    def test_a_project_without_a_matching_file_gets_nothing(self, marker: str | None, tmp_path: Path) -> None:
        if marker is not None:
            (tmp_path / marker).write_text("module x\n", encoding="utf-8")

        result = sync_tech_guidance(tmp_path, _AUTO)

        assert (result.updated, result.conflicts, result.removed) == (0, [], [])
        assert not (tmp_path / ".claude").exists()

    def test_a_changed_type_replaces_the_file(self, tmp_path: Path) -> None:
        sync_tech_guidance(_django(tmp_path), _AUTO)
        (tmp_path / "Pipfile").write_text('[packages]\nfastapi = "*"\n', encoding="utf-8")

        pending = diff_tech_guidance(tmp_path, _AUTO)
        result = sync_tech_guidance(tmp_path, _AUTO)

        assert (pending.new, pending.removed) == (["fastapi.md"], ["django.md"])
        assert result.removed == ["django.md"]
        assert _installed(tmp_path) == ["fastapi.md"]

    def test_a_setting_overrides_detection_and_none_removes_the_file(self, tmp_path: Path) -> None:
        _django(tmp_path)

        sync_tech_guidance(tmp_path, ProjectConfig(project_type="fastapi"))
        assert _installed(tmp_path) == ["fastapi.md"]

        assert diff_tech_guidance(tmp_path, _OFF).removed == ["fastapi.md"]
        assert sync_tech_guidance(tmp_path, _OFF).removed == ["fastapi.md"]
        assert _installed(tmp_path) == []

    def test_a_selective_sync_keeps_an_edited_leftover(self, tmp_path: Path) -> None:
        sync_tech_guidance(_django(tmp_path), _AUTO)
        (tmp_path / GUIDANCE_SUBDIR / "django.md").write_text("Edited here.\n", encoding="utf-8")
        fastapi = ProjectConfig(project_type="fastapi")

        result = sync_tech_guidance(tmp_path, fastapi, force=True, filenames=["django.md"])

        assert (result.updated_files, result.conflicts) == (["fastapi.md"], ["django.md"])

    def test_a_stray_byte_does_not_hide_a_dependency(self, tmp_path: Path) -> None:
        _django(tmp_path)
        (tmp_path / "Pipfile").write_bytes(b'# caf\xe9\n[packages]\nDjango = "*"\n')

        assert detect_persona(tmp_path) == "django"

    def test_an_unreadable_dependency_file_removes_nothing(self, tmp_path: Path) -> None:
        sync_tech_guidance(_django(tmp_path), _AUTO)

        with patch.object(Path, "read_text", side_effect=PermissionError("no access")):
            with pytest.raises(PermissionError):
                detect_persona(tmp_path)
        with patch("sova.commands.tech_guidance.detect_persona", side_effect=PermissionError("no access")):
            assert sync_tech_guidance(tmp_path, _AUTO) is None
            assert diff_tech_guidance(tmp_path, _AUTO) is None
            assert reverse_diff_tech_guidance(tmp_path, _AUTO) is None
            assert review_tech_guidance(tmp_path, _AUTO) is None

        assert _installed(tmp_path) == ["django.md"]

    def test_local_work_is_never_overwritten_or_deleted(self, tmp_path: Path) -> None:
        guidance = _django(tmp_path) / GUIDANCE_SUBDIR
        guidance.mkdir(parents=True)
        (guidance / "django.md").write_text("Our own rules.\n", encoding="utf-8")
        assert sync_tech_guidance(tmp_path, _AUTO).conflicts == ["django.md"]
        assert (guidance / "django.md").read_text(encoding="utf-8") == "Our own rules.\n"

        (guidance / "django.md").unlink()
        sync_tech_guidance(tmp_path, _AUTO)
        (guidance / "django.md").write_text("Edited here.\n", encoding="utf-8")
        result = sync_tech_guidance(tmp_path, ProjectConfig(project_type="fastapi"))

        assert (result.updated_files, result.conflicts) == (["fastapi.md"], ["django.md"])
        assert (guidance / "django.md").read_text(encoding="utf-8") == "Edited here.\n"


@pytest.mark.usefixtures("no_cli_provider_init", "quiet_logs")
class TestCommandLine:
    """``sova install`` and ``sova commands``, run on a real temporary project."""

    @pytest.fixture
    def project(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        root = _django(tmp_path / "project")
        monkeypatch.chdir(root)
        return root

    @staticmethod
    def _run(*args: str) -> Any:
        return runner.invoke(app, list(args))

    def test_install_and_quick_sync_manage_the_file(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # The database stage is not under test, and a real one leaves its connection open after the command.
        monkeypatch.setattr("sova.db.session.init_db", AsyncMock())
        monkeypatch.setattr("sova.cli.commands.project.get_session", AsyncMock(side_effect=RuntimeError("no database")))

        first = self._run("install", str(project), "--no-dashboard")
        assert "Technology guidance installed: django.md" in first.stderr
        assert _installed(project) == ["django.md"]
        assert not (project / ".claude" / "rules" / "django.md").exists()

        (project / "Pipfile").write_text('[packages]\nfastapi = "*"\n', encoding="utf-8")
        second = self._run("install", str(project), "--no-dashboard", "--update")
        assert "Technology guidance removed: django.md" in second.stderr
        assert _installed(project) == ["fastapi.md"]

    def test_diff_and_drift_report_the_file_like_a_guideline(self, project: Path) -> None:
        sync_tech_guidance(project, _AUTO)
        assert "django.md" not in self._run("commands", "diff", "--project", str(project)).stderr
        assert "django.md" not in self._run("commands", "drift", "--project", str(project)).stderr

        installed = project / GUIDANCE_SUBDIR / "django.md"
        installed.write_text("Edited here.\n", encoding="utf-8")
        drift = self._run("commands", "drift", "--project", str(project)).stderr
        assert "Technology guidance" in drift
        assert "~ django.md" in drift

        (project / "Pipfile").write_text('[packages]\nfastapi = "*"\n', encoding="utf-8")
        diff = self._run("commands", "diff", "--project", str(project)).stderr
        assert "+ fastapi.md" in diff
        assert "- django.md" in diff
        # `sova commands update` leaves guidelines alone, so the diff names the command that applies this one.
        assert "Apply with: sova install --update" in diff

        with patch("sova.commands.tech_guidance.detect_persona", side_effect=PermissionError("no access")):
            for command in ("diff", "drift"):
                output = self._run("commands", command, "--project", str(project)).stderr
                assert "could not be determined" in output.replace("\n", " ")

    def test_diff_reports_topic_guidelines_only_where_they_are_managed(self, project: Path) -> None:
        rules = project / ".claude" / "rules"
        assert "guidelines" not in self._run("commands", "diff", "--project", str(project)).stderr

        install_guidelines(get_guidelines_dir(), rules, _AUTO)
        manifest = read_manifest(rules)
        assert manifest is not None
        name = sorted(manifest.commands)[0]
        del manifest.commands[name]
        write_manifest(rules, manifest)
        (rules / name).unlink()

        diff = self._run("commands", "diff", "--project", str(project)).stderr
        assert "New guidelines available:" in diff
        assert f"+ {name}" in diff
        assert "Apply with: sova install --update" in diff

    def test_backport_finds_an_edited_file(self, project: Path) -> None:
        sync_tech_guidance(project, _AUTO)
        (project / GUIDANCE_SUBDIR / "django.md").write_text("Edited here.\n", encoding="utf-8")

        result = self._run(
            "commands", "backport", "django.md", "--kind", "guidelines", "--dry-run", "--project", str(project)
        )

        assert "Edited here." in result.stderr
        assert "tech/django.md" in result.stderr.replace("\n", "")

    def test_address_pr_sends_the_agent_to_the_file(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        sync_tech_guidance(project, _AUTO)
        recipe = project / ".claude" / "commands" / "address-pr.md"
        recipe.parent.mkdir()
        recipe.write_text("Address the PR.\n", encoding="utf-8")
        invoke = AsyncMock(return_value=LLMResult(text="done", model="m", cost_usd=Decimal("0")))
        monkeypatch.setattr("sova.llm.client.invoke_command", invoke)

        self._run("address-pr", "7", "--project", str(project))

        assert invoke.await_args is not None
        assert invoke.await_args.args == ("/address-pr", f"7\n\n{_LINE}")

    def test_uninstall_removes_it_with_the_rules(self, project: Path) -> None:
        sync_tech_guidance(project, _AUTO)

        _uninstall(path=project)
        assert _installed(project) == ["django.md"]

        assert _uninstall(path=project, remove_rules=True) == []
        assert not (project / GUIDANCE_SUBDIR).exists()


class TestGuidanceLine:
    def test_it_names_the_file_only_where_the_agent_can_read_it(self, tmp_path: Path) -> None:
        primary, worktree = _django(tmp_path / "primary"), tmp_path / "worktree"
        worktree.mkdir()
        sync_tech_guidance(primary, _AUTO)
        assert guidance_line(primary, worktree, _AUTO) == ""

        assert ".claude/guidance" in missing_claude_artifacts(primary, worktree)
        ensure_claude_artifacts(primary, worktree)

        assert guidance_line(primary, worktree, _AUTO) == _LINE
        assert (worktree / GUIDANCE_SUBDIR / "django.md").is_file()
        assert guidance_line(primary, worktree, _OFF) == ""

    def test_a_worktree_with_the_file_of_an_earlier_type_is_not_sent_to_it(self, tmp_path: Path) -> None:
        primary, worktree = _django(tmp_path / "primary"), tmp_path / "worktree"
        worktree.mkdir()
        sync_tech_guidance(primary, _AUTO)
        ensure_claude_artifacts(primary, worktree)

        assert guidance_line(primary, worktree, ProjectConfig(project_type="fastapi")) == ""

    def test_an_unreadable_project_does_not_fail_the_run(self, tmp_path: Path) -> None:
        sync_tech_guidance(_django(tmp_path), _AUTO)

        with patch("sova.commands.tech_guidance.detect_persona", side_effect=PermissionError("no access")):
            assert guidance_line(tmp_path, tmp_path, _AUTO) == ""


async def _develop_args(ctx: ExecutionContext) -> str:
    reply = LLMResult(text="done", model="m", cost_usd=Decimal("1.50"))
    with patch("sova.core.steps.develop.dispatch_command", AsyncMock(return_value=reply)) as dispatch:
        await DevelopStep().execute(ctx)
    return dispatch.call_args.kwargs["args"]


async def _address_prompt(ctx: ExecutionContext) -> str:
    findings = [{"file": "a.py", "line": 1, "severity": "high", "description": "A bug.", "suggestion": ""}]
    reply = LLMResult(text="done", model="m", cost_usd=Decimal("0"))
    with patch("sova.core.steps.address_review.dispatch_prompt", AsyncMock(return_value=reply)) as dispatch:
        await AddressReviewStep()._dispatch_fix(ctx, findings, set(), "nonce")
    # Each quoted finding carries a random id.
    return re.sub(r'id="[0-9a-f]+"', 'id=""', dispatch.call_args.args[1])


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(_develop_args, "{before}\n\n{line}", id="develop"),
        pytest.param(_address_prompt, "{line}\n\n{before}", id="address-review"),
    ],
)
async def test_a_step_prompt_gains_one_line_when_the_file_is_there(build: Any, expected: str, tmp_path: Path) -> None:
    primary, worktree = _django(tmp_path / "primary"), tmp_path / "worktree"
    worktree.mkdir()
    adapter = AsyncMock()
    adapter.get_comments.return_value = []
    ctx = ExecutionContext(
        project_dir=primary, config=ProjectConfig(), adapter=adapter, issue_number="42", worktree_dir=worktree
    )
    before = await build(ctx)
    sync_tech_guidance(primary, _AUTO)
    ensure_claude_artifacts(primary, worktree)

    after = await build(ctx)

    assert ".claude/guidance" not in before
    assert after == expected.format(before=before, line=_LINE)


@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        ("sova_develop", {"issue_number": 42}, f"42\n\n{_LINE}"),
        ("sova_address_review", {"pr_number": 7}, f"7\n\n{_LINE}"),
        ("sova_review", {}, ""),
    ],
)
async def test_only_the_mcp_tools_that_change_code_name_the_file(
    tool: str, arguments: dict[str, int], expected: str, tmp_path: Path
) -> None:
    sync_tech_guidance(_django(tmp_path), _AUTO)
    invoke = AsyncMock(return_value=LLMResult(text="done", model="m", cost_usd=Decimal("0")))

    with patch("sova.mcp.tools.invoke_command", invoke), patch("sova.mcp.tools.load_config", return_value=_AUTO):
        await create_server().call_tool(tool, {**arguments, "project_dir": str(tmp_path)})

    assert invoke.await_args is not None
    assert invoke.await_args.kwargs["args"] == expected
