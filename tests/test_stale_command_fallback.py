"""Stale managed-command detection and the current-recipe fallback (issues #1251, #1516).

The #1251 incident ran a squash recipe whose fix had shipped in SOVA but never
reached the project, because nothing noticed that the project's installed copy
of `/address-pr` predated it. A safety-critical command (one that rewrites,
pushes or merges a PR branch) whose copy is out of date now runs SOVA's current
recipe, rendered with the project's config, instead of the copy: never the
unfixed recipe, and never a block the operator has to sync, commit and rebase
away. A sync that overwrites an installed command logs it, so the overwrite is
traceable.

Staleness is judged against the copy a run would actually execute
(`_resolve_command_prompt()` prefers `.claude/commands/<name>.md`); when no
copy is installed, the run receives the freshly rendered canonical recipe.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.agents.claude_code import ClaudeCodeAdapter
from sova.commands.catalog import get_canonical_dir
from sova.commands.distribution import diff_commands, install_commands, update_commands
from sova.commands.manifest import ManifestEntry, file_hash, read_manifest, write_manifest
from sova.commands.staleness import (
    BRANCH_TEMPLATE_DIR,
    SAFETY_CRITICAL_COMMANDS,
    StaleCopy,
    StaleReason,
    find_stale_command,
)
from sova.config.models import ProjectConfig


def _commands_dir(project: Path) -> Path:
    return project / ".claude" / "commands"


@pytest.fixture
def cfg() -> ProjectConfig:
    return ProjectConfig()


@pytest.fixture
def project(tmp_path: Path, cfg: ProjectConfig) -> Path:
    """A project with every canonical command freshly installed."""
    install_commands(get_canonical_dir(), _commands_dir(tmp_path), cfg, adapter=ClaudeCodeAdapter())
    return tmp_path


def _age_manifest_entry(project: Path, filename: str, old_content: str) -> None:
    """Make an installed command look synced from an older canonical version, with no local edits."""
    commands = _commands_dir(project)
    (commands / filename).write_text(old_content, encoding="utf-8")
    manifest = read_manifest(commands)
    assert manifest is not None
    manifest.commands[filename] = ManifestEntry(hash=file_hash(old_content), managed=True)
    write_manifest(commands, manifest)


class TestFindStaleCommand:
    def test_safety_critical_set_covers_every_history_rewriting_command(self) -> None:
        assert SAFETY_CRITICAL_COMMANDS == {"address-pr", "pr", "rearrange-commits", "review-full", "integrate-pr"}
        canonical = {p.stem for p in get_canonical_dir().glob("*.md")}
        assert canonical >= SAFETY_CRITICAL_COMMANDS, "a safety-critical command was renamed or removed"

    def test_copy_synced_from_older_canonical_is_stale(self, project: Path, cfg: ProjectConfig) -> None:
        _age_manifest_entry(project, "address-pr.md", "old recipe: git reset --soft origin/$BASE\n")

        assert find_stale_command(project, "address-pr", cfg) == StaleCopy(StaleReason.OUTDATED, customized=False)

    def test_installed_copy_without_manifest_is_stale(self, project: Path, cfg: ProjectConfig) -> None:
        """No sync record means no evidence the project ever received the fixed recipe."""
        (_commands_dir(project) / ".sova-manifest.json").unlink()

        assert find_stale_command(project, "integrate-pr", cfg) == StaleCopy(StaleReason.UNVERIFIED, customized=False)


class TestBranchCopyStaleness:
    """A slash command resolves from the worktree, so its copy is judged there.

    `ensure_claude_artifacts()` never overwrites a tracked file, so a branch
    that commits `.claude/commands/` and was forked before a recipe fix keeps
    the old copy even when the primary checkout is current. An untracked copy
    is refreshed on reuse, so its message must not send the operator to rebase.
    """

    @pytest.fixture
    def worktree(self, tmp_path: Path, cfg: ProjectConfig) -> Path:
        wt = tmp_path / "worktree"
        install_commands(get_canonical_dir(), _commands_dir(wt), cfg, adapter=ClaudeCodeAdapter())
        return wt

    def test_worktree_without_an_installed_copy_is_never_stale(
        self, project: Path, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """No copy in the worktree means none executes there, whatever state the primary's copy is in."""
        _age_manifest_entry(project, "address-pr.md", "old recipe\n")
        bare = tmp_path / "bare-worktree"
        bare.mkdir()

        assert find_stale_command(project, "address-pr", cfg, run_dir=bare) is None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-f", ".")
    _git(repo, "commit", "-q", "-m", message)


def _sova_checkout(root: Path, cfg: ProjectConfig) -> Path:
    """A SOVA-shaped branch: tracked templates plus the copies rendered from them, forked from `origin/<base>`."""
    wt = root / "sova-worktree"
    templates = wt / BRANCH_TEMPLATE_DIR
    shutil.copytree(get_canonical_dir(), templates)
    install_commands(templates, _commands_dir(wt), cfg, adapter=ClaudeCodeAdapter())
    _git(wt, "init", "-q", "-b", cfg.base_branch)
    _git(wt, "config", "user.name", "test")
    _git(wt, "config", "user.email", "test@example.com")
    _git(wt, "config", "commit.gpgsign", "false")
    _commit_all(wt, "base")
    _git(wt, "update-ref", f"refs/remotes/origin/{cfg.base_branch}", "HEAD")
    _git(wt, "checkout", "-q", "-b", "feat/fix")
    return wt


def _edit_branch_template(wt: Path, cfg: ProjectConfig, *filenames: str) -> None:
    """Change templates on the branch and re-render their copies, the way `make commands-render` does."""
    for filename in filenames:
        template = wt / BRANCH_TEMPLATE_DIR / filename
        template.write_text(template.read_text(encoding="utf-8") + "\nBranch fix.\n", encoding="utf-8")
    update_commands(wt / BRANCH_TEMPLATE_DIR, _commands_dir(wt), cfg, adapter=ClaudeCodeAdapter())
    _commit_all(wt, "branch template fix")


def _land_on_base(wt: Path, cfg: ProjectConfig, filename: str) -> None:
    """Move `origin/<base>` past the fork point with a change to one template, leaving the branch where it is."""
    fork = _git(wt, "rev-parse", f"origin/{cfg.base_branch}")
    _git(wt, "checkout", "-q", "-b", "base-work", fork)
    template = wt / BRANCH_TEMPLATE_DIR / filename
    template.write_text(template.read_text(encoding="utf-8") + "\nBase fix.\n", encoding="utf-8")
    _commit_all(wt, "base template fix")
    _git(wt, "update-ref", f"refs/remotes/origin/{cfg.base_branch}", "HEAD")
    _git(wt, "checkout", "-q", "feat/fix")


class TestBranchTemplateExemption:
    """A branch that fixes a command template carries the fixed copy, which the primary's canonical lacks.

    Comparing that copy with the primary checkout's canonical can only say
    "stale", and rebasing never helps because the fix is the branch's own. The
    copy is current when it matches the branch's own template and the base has
    not changed that template since the fork point. Any doubt keeps it stale.
    """

    @pytest.fixture
    def sova_branch(self, tmp_path: Path, cfg: ProjectConfig) -> Path:
        return _sova_checkout(tmp_path, cfg)

    def test_missing_base_ref_stays_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        """No `origin/<base>` means no way to prove the base left the template alone."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _git(sova_branch, "update-ref", "-d", f"refs/remotes/origin/{cfg.base_branch}")

        stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

    def test_base_ref_follows_the_configured_base_branch(self, tmp_path: Path, project: Path) -> None:
        develop = ProjectConfig(base_branch="develop")
        wt = _sova_checkout(tmp_path, develop)
        _edit_branch_template(wt, develop, "address-pr.md")
        assert find_stale_command(project, "address-pr", develop, run_dir=wt) is None

        _land_on_base(wt, develop, "address-pr.md")

        assert find_stale_command(project, "address-pr", develop, run_dir=wt) is not None

    def test_base_fix_in_the_canonical_stays_stale_when_the_base_ref_lags(
        self, project: Path, sova_branch: Path, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """`origin/<base>` is never fetched, so it can still equal the fork point after the base fixed the template.

        The base fix has reached the primary checkout's canonical template, but
        the remote-tracking ref shows nothing changed since the fork. The ref
        alone would clear the branch's older copy; the canonical must agree too.
        """
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        advanced = tmp_path / "advanced-canonical"
        shutil.copytree(get_canonical_dir(), advanced)
        fixed = advanced / "address-pr.md"
        fixed.write_text(fixed.read_text(encoding="utf-8") + "\nBase fix.\n", encoding="utf-8")

        with (
            capture_logs() as logs,
            patch("sova.commands.staleness.get_canonical_dir", return_value=advanced),
        ):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None
        # Distinguishes this from a plain base change in the logs: a primary
        # checkout that is itself behind the fork point needs a pull there.
        differs = [e for e in logs if e["event"] == "staleness.canonical_differs_from_fork"]
        assert [e["template"] for e in differs] == [(BRANCH_TEMPLATE_DIR / "address-pr.md").as_posix()]

    def test_git_that_cannot_run_stays_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        """Only merge-base fails, so the template is still read as tracked and the failure is the fork-point lookup."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        real_run = subprocess.run

        def fail_merge_base(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["git", "merge-base"]:
                raise subprocess.TimeoutExpired(args, 10)
            return real_run(args, **kwargs)  # type: ignore[call-overload,no-any-return]

        with (
            capture_logs() as logs,
            patch("sova.commands.staleness.subprocess.run", side_effect=fail_merge_base),
        ):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None
        assert [e["args"][0] for e in logs if e["event"] == "staleness.git_failed"] == ["merge-base"]

    def test_untracked_template_stays_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _git(sova_branch, "rm", "-q", "--cached", f"{BRANCH_TEMPLATE_DIR.as_posix()}/address-pr.md")

        assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is not None

    def test_template_without_frontmatter_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        """An unparseable template is skipped by the comparison, which must not read as "nothing changed"."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        (sova_branch / BRANCH_TEMPLATE_DIR / "address-pr.md").write_text("no frontmatter\n", encoding="utf-8")
        _commit_all(sova_branch, "break template")

        assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is not None

    def test_comparison_that_raises_stays_stale_without_raising(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        """Defensive floor only: the real diff swallows unreadable files, so this guards a future regression there."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        # The first call is the primary comparison, which must keep working; only the branch one fails.
        primary = diff_commands(get_canonical_dir(), _commands_dir(sova_branch), cfg, adapter=ClaudeCodeAdapter())

        with (
            capture_logs() as logs,
            patch("sova.commands.staleness.diff_commands", side_effect=[primary, OSError("disk gone")]),
        ):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None
        assert [e["filename"] for e in logs if e["event"] == "staleness.branch_template_unreadable"] == [
            "address-pr.md"
        ]

    def test_template_directory_constant_matches_the_packaged_layout(self) -> None:
        """A directory move must not silently disable the exemption for this repository."""
        repo_root = Path(__file__).resolve().parents[1]

        assert (repo_root / BRANCH_TEMPLATE_DIR).resolve() == get_canonical_dir().resolve()


class TestStaleCommandVerdict:
    def test_unevaluable_check_counts_as_stale(self, project: Path) -> None:
        """An unverified copy must not run: the run takes SOVA's current recipe instead."""
        from sova.runs.validation import check_stale_command

        with patch("sova.commands.staleness.load_config", side_effect=RuntimeError("boom")):
            assert check_stale_command(project, "address-pr") == StaleCopy(StaleReason.UNCHECKED, customized=False)


class TestCurrentRecipePrompt:
    """`_resolve_command_prompt()` inlines SOVA's current recipe, rendered for the target project."""

    @pytest.fixture
    def custom_cfg(self) -> ProjectConfig:
        return ProjectConfig(base_branch="develop", check_cmd="make verify-everything")

    def test_current_installed_copy_runs_as_a_slash_command(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.context import _resolve_command_prompt

        prompt = _resolve_command_prompt("address-pr", {"pr": 7}, project, run_dir=project)

        assert prompt.text == "/address-pr pr=7"
        assert not prompt.inlined

    def test_uninstalled_command_is_rendered_with_the_projects_config(
        self, tmp_path: Path, custom_cfg: ProjectConfig
    ) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", return_value=custom_cfg):
            prompt = _resolve_command_prompt("review-full", None, tmp_path)

        assert prompt.inlined
        assert "make verify-everything" in prompt.text

    def test_unloadable_config_refuses_a_command_that_follows_a_safety_critical_recipe(self, project: Path) -> None:
        """`/develop-full` attaches `/rearrange-commits`, which must not render with a default base branch."""
        from sova.commands.recipes import RecipeUnavailable, follows_safety_critical_recipe
        from sova.runs.context import _resolve_command_prompt

        assert follows_safety_critical_recipe("develop-full")
        assert not follows_safety_critical_recipe("standup")
        with (
            patch("sova.runs.context.load_config", side_effect=RuntimeError("db locked")),
            pytest.raises(RecipeUnavailable, match="config could not be read"),
        ):
            _resolve_command_prompt("develop-full", None, project, use_current_recipe=True)

    def test_config_without_the_stored_settings_refuses_a_safety_critical_recipe(self, project: Path) -> None:
        """A database outage serves defaults, so a stored `base_branch` of develop would render as main."""
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        with (
            patch("sova.runs.context.load_config", return_value=ProjectConfig()),
            patch("sova.runs.context.stored_settings_unavailable", return_value=True),
            pytest.raises(RecipeUnavailable, match="config could not be read"),
        ):
            _resolve_command_prompt("integrate-pr", None, project, use_current_recipe=True)

    def test_unloadable_config_renders_another_command_with_defaults(self, tmp_path: Path) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", side_effect=RuntimeError("db locked")):
            prompt = _resolve_command_prompt("standup", None, tmp_path)

        assert prompt.inlined
        assert "{{" not in prompt.text

    def test_current_recipe_for_a_command_without_a_template_is_refused(self, tmp_path: Path) -> None:
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        with pytest.raises(RecipeUnavailable, match="no packaged recipe"):
            _resolve_command_prompt("not-a-command", None, tmp_path, use_current_recipe=True)


class TestFollowedRecipes:
    """A recipe that says "Follow the `/x` workflow" carries `/x`'s current text when its copy is not current."""

    def test_a_plain_mention_is_not_followed(self) -> None:
        from sova.commands.recipes import catalog_names, followed_recipes

        catalog = catalog_names()
        assert followed_recipes("Then run `/pr`. The remedy is `/address-pr`.", catalog) == []
        assert followed_recipes("Follow the `/not-in-catalog` workflow.", catalog) == []

    def test_safety_critical_reference_missing_from_the_package_refuses_the_run(
        self, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """A missing `/rearrange-commits` template must not leave the run following the project's stale copy."""
        from sova.commands import recipes
        from sova.commands.recipes import RecipeUnavailable

        body = "Follow the `/rearrange-commits` workflow."
        with (
            patch("sova.commands.recipes.get_canonical_dir", return_value=tmp_path),
            pytest.raises(RecipeUnavailable, match="no packaged recipe for /rearrange-commits"),
        ):
            recipes._check_referenced_recipes_load(body, set(), cfg)

    def test_referenced_recipe_that_cannot_load_refuses_the_run(self, project: Path, cfg: ProjectConfig) -> None:
        """A template the catalog skipped must not be dropped: the run would follow its stale copy."""
        from sova.commands import recipes
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        real_render = recipes.render_canonical_command

        def render(canonical_dir: Path, filename: str, config: ProjectConfig) -> str:
            if filename == "simplify.md":
                raise OSError("unreadable")
            return real_render(canonical_dir, filename, config)

        catalog = recipes.catalog_names() - {"simplify"}
        with (
            patch("sova.runs.context.load_config", return_value=cfg),
            patch("sova.commands.recipes.catalog_names", return_value=catalog),
            patch("sova.commands.recipes.render_canonical_command", side_effect=render),
            pytest.raises(RecipeUnavailable, match="/simplify"),
        ):
            _resolve_command_prompt("review-full", None, project, use_current_recipe=True)

    def test_current_referenced_copy_is_left_to_its_file(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.context import _resolve_command_prompt

        _age_manifest_entry(project, "rearrange-commits.md", "old recipe\n")
        target = _commands_dir(project) / "review.md"
        target.write_text(target.read_text(encoding="utf-8") + "\nLocal note.\n", encoding="utf-8")

        with patch("sova.runs.context.load_config", return_value=cfg):
            prompt = _resolve_command_prompt("review-full", None, project, use_current_recipe=True)

        assert prompt.attached == ("rearrange-commits",)
        assert '<recipe name="review">' not in prompt.text
        assert '<recipe name="simplify">' not in prompt.text

    def test_referenced_copies_are_judged_in_the_run_directory(
        self, project: Path, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """The agent reads followed recipes from the worktree, so a missing copy there is attached."""
        from sova.runs.context import _resolve_command_prompt

        worktree = tmp_path / "worktree"
        install_commands(get_canonical_dir(), _commands_dir(worktree), cfg, adapter=ClaudeCodeAdapter())
        (_commands_dir(worktree) / "simplify.md").unlink()

        with patch("sova.runs.context.load_config", return_value=cfg):
            prompt = _resolve_command_prompt("review-full", None, project, run_dir=worktree, use_current_recipe=True)

        assert prompt.attached == ("simplify",)

    def test_note_without_attachments_names_only_the_recipe(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", return_value=cfg):
            prompt = _resolve_command_prompt("review-full", None, project, use_current_recipe=True)

        assert prompt.attached == ()
        assert "<recipe" not in prompt.text
        assert prompt.text.startswith(
            "This is SOVA's current /review-full recipe, given inline. "
            "Do not read or run .claude/commands/review-full.md.\n\n"
        )


def _start_command_patches(project_dir: Path, worktree: Path, *, stale: list, prompt: object) -> list:
    """Everything start_command() reaches for besides the stale-copy verdict and the prompt."""
    import asyncio

    pa = MagicMock(project_dir=project_dir, agents={}, max_concurrent=3, _lock=asyncio.Lock())
    process = MagicMock(pid=4321)
    runtime = MagicMock(name="runtime")
    runtime.spawn = AsyncMock(return_value=process)
    runtime.create_stream_parser.return_value = None
    prompt_patch = (
        patch("sova.runs.lifecycle._resolve_command_prompt", side_effect=prompt)
        if isinstance(prompt, Exception)
        else patch("sova.runs.lifecycle._resolve_command_prompt", return_value=prompt)
    )
    return [
        patch("sova.runs.lifecycle.get_project_agents", return_value=pa),
        patch("sova.runs.lifecycle._resolve_command_context", AsyncMock(return_value=(7, "42"))),
        patch("sova.runs.lifecycle.check_write_ownership", AsyncMock(return_value=MagicMock(refusal=None))),
        patch("sova.runs.lifecycle.load_config", return_value=ProjectConfig()),
        patch("sova.runs.context.load_config", return_value=ProjectConfig()),
        patch("sova.runs.mcp_token.load_config", return_value=ProjectConfig()),
        patch("sova.runs.lifecycle.check_memory_pressure", return_value=(None, None)),
        patch("sova.runs.lifecycle.check_network_connectivity", return_value=(None, None)),
        patch("sova.runs.lifecycle.check_stale_command", side_effect=stale),
        patch("sova.runs.gh_reads._capture_pr_head_sha", AsyncMock(return_value="abc")),
        patch("sova.runs.lifecycle._check_issue_conflict", AsyncMock(return_value=None)),
        patch("sova.runs.lifecycle._evict_completed_for_issue"),
        patch("sova.runs.lifecycle._resolve_branch_name", AsyncMock(return_value="feat/x")),
        patch("sova.runs.lifecycle._resolve_issue_worktree", AsyncMock(return_value=worktree)),
        prompt_patch,
        patch("sova.runs.lifecycle._resolve_project_gh_env", AsyncMock(return_value=None)),
        patch("sova.runs.lifecycle._create_task_run", AsyncMock(return_value=99)),
        patch("sova.runs.lifecycle._project_runtime_async", AsyncMock(return_value=runtime)),
        patch("sova.runs.lifecycle._update_task_run_pid", AsyncMock()),
        patch("sova.runs.lifecycle._update_task_run_output_path", AsyncMock()),
        patch("sova.runs.lifecycle._link_run_to_lifecycle", AsyncMock()),
        patch("sova.runs.lifecycle.OutputWriter"),
        patch("sova.runs.lifecycle._wait_and_finalize", AsyncMock()),
        patch("sova.runs.lifecycle._start_resource_monitoring"),
        patch("sova.runs.lifecycle.hold_spawn_claim"),
        patch("sova.runs.lifecycle.acquire_lease_for", return_value=None),
        patch("sova.runs.output._read_output", AsyncMock()),
        patch("sova.runs.output._read_stderr", AsyncMock()),
    ]


class TestStartCommandUsesTheCurrentRecipe:
    """A stale copy no longer blocks a run: the run receives SOVA's current recipe instead (#1516)."""

    @pytest.fixture
    def dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        project_dir, worktree = tmp_path / "primary", tmp_path / "worktree"
        project_dir.mkdir()
        worktree.mkdir()
        return project_dir, worktree

    async def _start(self, dirs: tuple[Path, Path], *, stale: list, prompt: object) -> tuple[dict, dict]:
        from contextlib import ExitStack

        from sova.runs.lifecycle import start_command
        from sova.runs.validation import ReviewMove

        mocks: dict = {}
        with ExitStack() as stack:
            unmoved = AsyncMock(return_value=ReviewMove())
            stack.enter_context(patch("sova.runs.lifecycle.move_to_review_for_launch", unmoved))
            for p in _start_command_patches(*dirs, stale=stale, prompt=prompt):
                mock = stack.enter_context(p)
                mocks[p.attribute] = mock
            mocks["_buffer_line"] = stack.enter_context(patch("sova.runs.output._buffer_line", AsyncMock()))
            result = await start_command("address-pr", {"pr": 7}, autonomous=False)
        return result, mocks

    async def test_stale_branch_copy_starts_without_a_rebase(self, dirs: tuple[Path, Path]) -> None:
        from sova.runs.context import CommandPrompt

        prompt = CommandPrompt("current recipe text", inlined=True, attached=("review",))
        result, mocks = await self._start(
            dirs, stale=[None, StaleCopy(StaleReason.OUTDATED, customized=True)], prompt=prompt
        )

        assert result["notice"] == (
            "Ran SOVA's current /address-pr; the edited copy on branch feat/x is older and was not used."
        )
        assert mocks["check_stale_command"].call_args_list[1].args == (dirs[0], "address-pr", dirs[1])
        assert mocks["_resolve_command_prompt"].call_args.kwargs["use_current_recipe"] is True
        lines = [c.args[1] for c in mocks["_buffer_line"].await_args_list]
        assert lines[1] == "[SOVA] Also attached SOVA's current /review."

    async def test_current_copy_runs_the_projects_own_and_carries_no_notice(self, dirs: tuple[Path, Path]) -> None:
        from sova.runs.context import CommandPrompt

        result, mocks = await self._start(dirs, stale=[None, None], prompt=CommandPrompt("/address-pr pr=7"))

        assert "notice" not in result
        assert mocks["_resolve_command_prompt"].call_args.kwargs["use_current_recipe"] is False
        mocks["_buffer_line"].assert_not_awaited()

    async def test_unrenderable_recipe_is_refused_without_a_run(self, dirs: tuple[Path, Path]) -> None:
        from sova.commands.recipes import RecipeUnavailable

        result, mocks = await self._start(
            dirs,
            stale=[StaleCopy(StaleReason.OUTDATED, customized=False)],
            prompt=RecipeUnavailable("SOVA's packaged recipe for /address-pr could not be read (disk gone)."),
        )

        assert result["code"] == "stale_command"
        assert result["error"].startswith("Could not load the current /address-pr recipe. ")
        assert "The older copy in this project was not run." in result["error"]
        mocks["_create_task_run"].assert_not_awaited()
        mocks["_project_runtime_async"].assert_not_awaited()

    def test_notice_names_the_worktree_when_the_branch_is_unknown(self) -> None:
        from sova.runs.lifecycle import _current_recipe_notice

        notice = _current_recipe_notice("pr", StaleCopy(StaleReason.OUTDATED, customized=False), "in worktree 42")

        assert notice == "Ran SOVA's current /pr; the copy in worktree 42 is older."


class TestSyncOverwriteLog:
    def test_overwriting_an_out_of_date_copy_is_logged(self, project: Path, cfg: ProjectConfig) -> None:
        old = "old recipe\n"
        _age_manifest_entry(project, "address-pr.md", old)

        with capture_logs() as logs:
            result = update_commands(get_canonical_dir(), _commands_dir(project), cfg, adapter=ClaudeCodeAdapter())

        assert "address-pr.md" in result.updated_files
        events = [e for e in logs if e["event"] == "commands.sync.overwritten"]
        assert len(events) == 1
        assert events[0]["filename"] == "address-pr.md"
        assert events[0]["old_hash"] == file_hash(old)
        new_text = (_commands_dir(project) / "address-pr.md").read_text(encoding="utf-8")
        assert events[0]["new_hash"] == file_hash(new_text)

    def test_forced_overwrite_of_an_untracked_copy_is_logged(self, project: Path, cfg: ProjectConfig) -> None:
        commands = _commands_dir(project)
        custom = "hand-written pr recipe\n"
        (commands / "pr.md").write_text(custom, encoding="utf-8")
        manifest = read_manifest(commands)
        assert manifest is not None
        del manifest.commands["pr.md"]
        write_manifest(commands, manifest)

        with capture_logs() as logs:
            update_commands(get_canonical_dir(), commands, cfg, force=True, adapter=ClaudeCodeAdapter())

        events = [e for e in logs if e["event"] == "commands.sync.overwritten"]
        assert [e["filename"] for e in events] == ["pr.md"]
        assert events[0]["old_hash"] == file_hash(custom)
