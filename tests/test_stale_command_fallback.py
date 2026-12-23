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
from sova.utils.files import read_text_or_none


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

    @pytest.mark.parametrize("command", sorted(SAFETY_CRITICAL_COMMANDS))
    def test_fresh_install_is_current(self, project: Path, cfg: ProjectConfig, command: str) -> None:
        assert find_stale_command(project, command, cfg) is None

    def test_copy_synced_from_older_canonical_is_stale(self, project: Path, cfg: ProjectConfig) -> None:
        _age_manifest_entry(project, "address-pr.md", "old recipe: git reset --soft origin/$BASE\n")

        assert find_stale_command(project, "address-pr", cfg) == StaleCopy(StaleReason.OUTDATED, customized=False)

    def test_edited_copy_synced_from_older_canonical_is_stale_and_customized(
        self, project: Path, cfg: ProjectConfig
    ) -> None:
        """The project edited an outdated copy: running SOVA's recipe also sets that edit aside."""
        _age_manifest_entry(project, "address-pr.md", "old recipe\n")
        (_commands_dir(project) / "address-pr.md").write_text("old recipe\nProject note.\n", encoding="utf-8")

        assert find_stale_command(project, "address-pr", cfg) == StaleCopy(StaleReason.OUTDATED, customized=True)

    def test_installed_copy_without_manifest_is_stale(self, project: Path, cfg: ProjectConfig) -> None:
        """No sync record means no evidence the project ever received the fixed recipe."""
        (_commands_dir(project) / ".sova-manifest.json").unlink()

        assert find_stale_command(project, "integrate-pr", cfg) == StaleCopy(StaleReason.UNVERIFIED, customized=False)

    def test_installed_copy_missing_from_manifest_is_stale(self, project: Path, cfg: ProjectConfig) -> None:
        commands = _commands_dir(project)
        manifest = read_manifest(commands)
        assert manifest is not None
        del manifest.commands["pr.md"]
        write_manifest(commands, manifest)

        assert find_stale_command(project, "pr", cfg) is not None

    def test_uninstalled_command_is_never_stale(self, tmp_path: Path, cfg: ProjectConfig) -> None:
        """Without an installed copy the run gets the freshly rendered canonical recipe."""
        assert find_stale_command(tmp_path, "address-pr", cfg) is None

    def test_local_customization_of_a_current_copy_is_not_stale(self, project: Path, cfg: ProjectConfig) -> None:
        """A local edit on top of the current canonical is the project's choice, not a missed fix."""
        target = _commands_dir(project) / "rearrange-commits.md"
        target.write_text(target.read_text(encoding="utf-8") + "\nProject-specific note.\n", encoding="utf-8")

        assert find_stale_command(project, "rearrange-commits", cfg) is None

    def test_non_safety_command_is_never_checked(self, project: Path, cfg: ProjectConfig) -> None:
        _age_manifest_entry(project, "standup.md", "old standup\n")

        assert find_stale_command(project, "standup", cfg) is None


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

    @pytest.mark.parametrize("committed", [True, False])
    def test_outdated_branch_copy_is_stale_whether_or_not_the_branch_tracks_it(
        self, project: Path, worktree: Path, cfg: ProjectConfig, committed: bool
    ) -> None:
        _age_manifest_entry(worktree, "address-pr.md", "old recipe: git reset --soft origin/$BASE\n")
        subprocess.run(["git", "init", "-q"], cwd=worktree, check=True)
        if committed:
            subprocess.run(["git", "add", "-f", ".claude/commands"], cwd=worktree, check=True)

        assert find_stale_command(project, "address-pr", cfg) is None
        stale = find_stale_command(project, "address-pr", cfg, run_dir=worktree)

        assert stale == StaleCopy(StaleReason.OUTDATED, customized=False)

    def test_current_branch_copy_passes_without_asking_git(
        self, project: Path, worktree: Path, cfg: ProjectConfig
    ) -> None:
        """A current copy needs no template exemption, so it must not pay for a git subprocess."""
        with patch("sova.commands.staleness.git_tracked_paths") as mock_tracked:
            assert find_stale_command(project, "integrate-pr", cfg, run_dir=worktree) is None

        mock_tracked.assert_not_called()

    def test_branch_copy_is_ignored_when_the_primary_checkout_has_none(
        self, tmp_path: Path, worktree: Path, cfg: ProjectConfig
    ) -> None:
        """Without a primary copy the prompt is inlined from SOVA, so the branch copy never runs."""
        primary = tmp_path / "primary"
        primary.mkdir()
        _age_manifest_entry(worktree, "pr.md", "old pr recipe\n")

        assert find_stale_command(primary, "pr", cfg, run_dir=worktree) is None

    def test_worktree_without_an_installed_copy_is_never_stale(
        self, project: Path, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """No copy in the worktree means none executes there, whatever state the primary's copy is in."""
        _age_manifest_entry(project, "address-pr.md", "old recipe\n")
        bare = tmp_path / "bare-worktree"
        bare.mkdir()

        assert find_stale_command(project, "address-pr", cfg, run_dir=bare) is None

    def test_run_dir_equal_to_project_dir_is_judged_as_the_primary(self, project: Path, cfg: ProjectConfig) -> None:
        _age_manifest_entry(project, "address-pr.md", "old recipe\n")

        with patch("sova.commands.staleness.git_tracked_paths") as mock_tracked:
            assert find_stale_command(project, "address-pr", cfg, run_dir=project) is not None

        mock_tracked.assert_not_called()

    def test_config_is_loaded_from_the_project_not_the_worktree(
        self, project: Path, worktree: Path, cfg: ProjectConfig
    ) -> None:
        """A worktree has no sova.db; loading config there would render with defaults."""
        with patch("sova.commands.staleness.load_config", return_value=cfg) as mock_load:
            find_stale_command(project, "address-pr", run_dir=worktree)

        mock_load.assert_called_once_with(project)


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

    def test_copy_rendered_from_the_branchs_own_template_edit_is_current(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        differs = diff_commands(get_canonical_dir(), _commands_dir(sova_branch), cfg, adapter=ClaudeCodeAdapter())
        assert "address-pr.md" in differs.changed, "the branch copy must differ from the primary canonical"

        with capture_logs() as logs:
            assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is None

        events = [e for e in logs if e["event"] == "staleness.branch_template_current"]
        assert [e["filename"] for e in events] == ["address-pr.md"]

    def test_base_change_to_the_same_template_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _land_on_base(sova_branch, cfg, "address-pr.md")

        stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

    def test_base_change_to_another_template_leaves_each_copy_judged_on_its_own_path(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md", "pr.md")
        _land_on_base(sova_branch, cfg, "pr.md")

        assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is None
        stale = find_stale_command(project, "pr", cfg, run_dir=sova_branch)
        assert stale is not None

    def test_copy_matching_neither_the_branch_template_nor_the_canonical_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _age_manifest_entry(sova_branch, "address-pr.md", "recipe from neither source\n")
        _commit_all(sova_branch, "stale copy")

        stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

    def test_copy_with_no_manifest_entry_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        commands = _commands_dir(sova_branch)
        manifest = read_manifest(commands)
        assert manifest is not None
        del manifest.commands["address-pr.md"]
        write_manifest(commands, manifest)

        assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is not None

    def test_missing_base_ref_stays_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        """No `origin/<base>` means no way to prove the base left the template alone."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _git(sova_branch, "update-ref", "-d", f"refs/remotes/origin/{cfg.base_branch}")

        stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

    def test_unrelated_histories_stay_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        _git(sova_branch, "checkout", "-q", "--orphan", "unrelated")
        _git(sova_branch, "commit", "-q", "--allow-empty", "-m", "unrelated root")
        _git(sova_branch, "update-ref", f"refs/remotes/origin/{cfg.base_branch}", "HEAD")
        _git(sova_branch, "checkout", "-q", "-f", "feat/fix")

        assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is not None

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

    @pytest.mark.parametrize("command", ["rev-parse", "hash-object"])
    @pytest.mark.parametrize("failure", ["exit", "raise"])
    def test_unanswered_template_comparison_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig, command: str, failure: str
    ) -> None:
        """Neither blob id can be read, or git cannot run: no proof the canonical matches the fork, so no exemption."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        real_run = subprocess.run

        def fail_command(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["git", command]:
                if failure == "raise":
                    raise subprocess.TimeoutExpired(args, 10)
                return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal")
            return real_run(args, **kwargs)  # type: ignore[call-overload,no-any-return]

        with (
            capture_logs() as logs,
            patch("sova.commands.staleness.subprocess.run", side_effect=fail_command),
        ):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None
        failed = [e["args"][0] for e in logs if e["event"] == "staleness.git_failed"]
        assert failed == ([command] if failure == "raise" else [])

    def test_diff_exit_code_other_than_zero_or_one_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        real_run = subprocess.run

        def fail_diff(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["git", "diff"]:
                return subprocess.CompletedProcess(args, 129, stdout="", stderr="usage")
            return real_run(args, **kwargs)  # type: ignore[call-overload,no-any-return]

        with patch("sova.commands.staleness.subprocess.run", side_effect=fail_diff):
            assert find_stale_command(project, "address-pr", cfg, run_dir=sova_branch) is not None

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

    def test_unanswered_ls_files_stays_stale(self, project: Path, sova_branch: Path, cfg: ProjectConfig) -> None:
        _edit_branch_template(sova_branch, cfg, "address-pr.md")

        with patch("sova.commands.staleness.git_tracked_paths", return_value=None):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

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

    def test_template_with_non_utf8_bytes_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        """The real unreadable-template path: the comparison skips the file, which must not read as a match."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        (sova_branch / BRANCH_TEMPLATE_DIR / "address-pr.md").write_bytes(b"---\nname: x\n---\n\xff\xfe")
        _commit_all(sova_branch, "corrupt template")

        with capture_logs() as logs:
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None
        assert not [e for e in logs if e["event"] == "staleness.branch_template_current"]

    def test_template_that_becomes_unreadable_during_the_comparison_stays_stale(
        self, project: Path, sova_branch: Path, cfg: ProjectConfig
    ) -> None:
        """Readable when discovered but not when hashed: skipped by the diff, so there is no positive match."""
        _edit_branch_template(sova_branch, cfg, "address-pr.md")
        template = sova_branch / BRANCH_TEMPLATE_DIR / "address-pr.md"
        real_read = read_text_or_none

        def unreadable_template(path: Path) -> str | None:
            return None if path == template else real_read(path)

        with patch("sova.commands.distribution.read_text_or_none", side_effect=unreadable_template):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=sova_branch)

        assert stale is not None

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

    def test_checkout_without_the_template_directory_is_unchanged(
        self, project: Path, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """A non-SOVA project has nothing to compare against, so the exemption never asks git anything."""
        wt = tmp_path / "plain-worktree"
        install_commands(get_canonical_dir(), _commands_dir(wt), cfg, adapter=ClaudeCodeAdapter())
        _age_manifest_entry(wt, "address-pr.md", "old recipe\n")
        _git(wt, "init", "-q")
        _git(wt, "add", "-f", ".claude/commands")
        real_run = subprocess.run
        git_calls: list[list[str]] = []

        def record(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            git_calls.append(args[:2])
            return real_run(args, **kwargs)  # type: ignore[call-overload,no-any-return]

        with patch("sova.commands.staleness.subprocess.run", side_effect=record):
            stale = find_stale_command(project, "address-pr", cfg, run_dir=wt)

        assert stale is not None
        assert ["git", "merge-base"] not in git_calls

    def test_template_directory_constant_matches_the_packaged_layout(self) -> None:
        """A directory move must not silently disable the exemption for this repository."""
        repo_root = Path(__file__).resolve().parents[1]

        assert (repo_root / BRANCH_TEMPLATE_DIR).resolve() == get_canonical_dir().resolve()


class TestStaleCommandVerdict:
    def test_stale_copy_is_reported(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.validation import check_stale_command

        _age_manifest_entry(project, "rearrange-commits.md", "old recipe\n")

        with patch("sova.commands.staleness.load_config", return_value=cfg):
            stale = check_stale_command(project, "rearrange-commits")

        assert stale == StaleCopy(StaleReason.OUTDATED, customized=False)

    def test_current_command_passes(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.validation import check_stale_command

        with patch("sova.commands.staleness.load_config", return_value=cfg):
            assert check_stale_command(project, "review-full") is None

    def test_non_safety_command_skips_config_load(self, project: Path) -> None:
        """Every dashboard command passes through here: only the safety-critical ones may pay for a config load."""
        from sova.runs.validation import check_stale_command

        # find_stale_command loads the config through the binding in sova.commands.staleness; the
        # agent_validation binding is patched too so a future direct load there is caught as well.
        mock_load = MagicMock()
        with (
            patch("sova.commands.staleness.load_config", mock_load),
            patch("sova.runs.validation.load_config", mock_load),
        ):
            assert check_stale_command(project, "agent-resume") is None
        mock_load.assert_not_called()

    def test_unevaluable_check_counts_as_stale(self, project: Path) -> None:
        """An unverified copy must not run: the run takes SOVA's current recipe instead."""
        from sova.runs.validation import check_stale_command

        with patch("sova.commands.staleness.load_config", side_effect=RuntimeError("boom")):
            assert check_stale_command(project, "address-pr") == StaleCopy(StaleReason.UNCHECKED, customized=False)


def _rendered_body(command: str, cfg: ProjectConfig) -> str:
    from sova.commands.recipes import render_current_recipe

    return render_current_recipe(command, cfg)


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

    def test_stale_copy_is_replaced_by_the_recipe_rendered_with_the_projects_config(
        self, project: Path, custom_cfg: ProjectConfig
    ) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", return_value=custom_cfg):
            prompt = _resolve_command_prompt("review-full", {"pr": 7}, project, use_current_recipe=True)

        assert prompt.inlined
        assert not prompt.text.startswith("/review-full")
        assert "Do not read or run .claude/commands/review-full.md." in prompt.text
        assert "make verify-everything" in prompt.text
        assert _rendered_body("review-full", custom_cfg).replace("$ARGUMENTS", "pr=7") in prompt.text

    def test_uninstalled_command_is_rendered_with_the_projects_config(
        self, tmp_path: Path, custom_cfg: ProjectConfig
    ) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", return_value=custom_cfg):
            prompt = _resolve_command_prompt("review-full", None, tmp_path)

        assert prompt.inlined
        assert "make verify-everything" in prompt.text

    def test_sova_own_rendered_copy_is_never_read_for_a_packaged_command(
        self, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        """SOVA's `.claude/commands/` was rendered with SOVA's config, not the target project's."""
        from sova.runs.context import _resolve_command_prompt

        sova_root = tmp_path / "sova-root"
        (sova_root / ".claude" / "commands").mkdir(parents=True)
        (sova_root / ".claude" / "commands" / "pr.md").write_text("SOVA ROOT COPY\n", encoding="utf-8")
        project = tmp_path / "project"
        project.mkdir()

        with (
            patch("sova.runs.context._SOVA_ROOT", sova_root),
            patch("sova.runs.context.load_config", return_value=cfg),
        ):
            prompt = _resolve_command_prompt("pr", None, project)

        assert "SOVA ROOT COPY" not in prompt.text
        assert _rendered_body("pr", cfg).replace("$ARGUMENTS", "") in prompt.text

    def test_command_without_a_packaged_template_still_comes_from_sova_root(self, tmp_path: Path) -> None:
        """`agent-resume` lives only in SOVA's own `.claude/commands/`."""
        from sova.runs.context import _resolve_command_prompt

        sova_root = tmp_path / "sova-root"
        (sova_root / ".claude" / "commands").mkdir(parents=True)
        (sova_root / ".claude" / "commands" / "only-sova.md").write_text("---\nx: y\n---\nResume $ARGUMENTS\n")
        project = tmp_path / "project"
        project.mkdir()

        with patch("sova.runs.context._SOVA_ROOT", sova_root):
            prompt = _resolve_command_prompt("only-sova", {"issue": "4"}, project)

        assert prompt.text == "Resume issue=4\n"

    def test_unloadable_config_refuses_a_safety_critical_recipe(self, project: Path) -> None:
        """Defaults could name the wrong base branch in a squash, so there is no default-config fallback."""
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        with (
            patch("sova.runs.context.load_config", side_effect=RuntimeError("db locked")),
            pytest.raises(RecipeUnavailable, match="config could not be read"),
        ):
            _resolve_command_prompt("address-pr", None, project, use_current_recipe=True)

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

    def test_config_without_the_stored_settings_still_renders_another_command(self, tmp_path: Path) -> None:
        from sova.runs.context import _resolve_command_prompt

        with (
            patch("sova.runs.context.load_config", return_value=ProjectConfig()),
            patch("sova.runs.context.stored_settings_unavailable", return_value=True),
        ):
            prompt = _resolve_command_prompt("standup", None, tmp_path)

        assert prompt.inlined

    def test_unloadable_config_renders_another_command_with_defaults(self, tmp_path: Path) -> None:
        from sova.runs.context import _resolve_command_prompt

        with patch("sova.runs.context.load_config", side_effect=RuntimeError("db locked")):
            prompt = _resolve_command_prompt("standup", None, tmp_path)

        assert prompt.inlined
        assert "{{" not in prompt.text

    def test_unreadable_template_refuses_instead_of_using_the_stale_copy(
        self, project: Path, cfg: ProjectConfig
    ) -> None:
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        with (
            patch("sova.runs.context.load_config", return_value=cfg),
            patch("sova.commands.recipes.render_canonical_command", side_effect=OSError("disk gone")),
            pytest.raises(RecipeUnavailable, match="could not be read"),
        ):
            _resolve_command_prompt("integrate-pr", None, project, use_current_recipe=True)

    def test_current_recipe_for_a_command_without_a_template_is_refused(self, tmp_path: Path) -> None:
        from sova.commands.recipes import RecipeUnavailable
        from sova.runs.context import _resolve_command_prompt

        with pytest.raises(RecipeUnavailable, match="no packaged recipe"):
            _resolve_command_prompt("not-a-command", None, tmp_path, use_current_recipe=True)


class TestFollowedRecipes:
    """A recipe that says "Follow the `/x` workflow" carries `/x`'s current text when its copy is not current."""

    # Pinned so a rewording that stops (or starts) a recipe being followed is a deliberate change.
    EXPECTED = {
        "develop-full": ["develop", "review", "rearrange-commits"],
        "review-full": ["simplify", "review", "rearrange-commits"],
    }

    def test_every_packaged_recipe_follows_exactly_the_pinned_recipes(self, cfg: ProjectConfig) -> None:
        from sova.commands.recipes import catalog_names, followed_recipes

        catalog = catalog_names()
        for path in sorted(get_canonical_dir().glob("*.md")):
            followed = followed_recipes(_rendered_body(path.stem, cfg), catalog)
            assert followed == self.EXPECTED.get(path.stem, []), path.stem

    def test_a_plain_mention_is_not_followed(self) -> None:
        from sova.commands.recipes import catalog_names, followed_recipes

        catalog = catalog_names()
        assert followed_recipes("Then run `/pr`. The remedy is `/address-pr`.", catalog) == []
        assert followed_recipes("Follow the `/not-in-catalog` workflow.", catalog) == []

    def test_stale_referenced_copies_are_attached_and_named(self, project: Path, cfg: ProjectConfig) -> None:
        from sova.runs.context import _resolve_command_prompt

        for name in ("review.md", "simplify.md", "rearrange-commits.md"):
            _age_manifest_entry(project, name, "old recipe\n")

        with patch("sova.runs.context.load_config", return_value=cfg):
            prompt = _resolve_command_prompt("review-full", None, project, use_current_recipe=True)

        assert prompt.attached == ("simplify", "review", "rearrange-commits")
        assert "follow /simplify, /review, /rearrange-commits, follow the matching <recipe> block" in prompt.text
        for name in prompt.attached:
            block = f'<recipe name="{name}">\n{_rendered_body(name, cfg).replace("$ARGUMENTS", "")}\n</recipe>'
            assert block in prompt.text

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

    def test_other_reference_missing_from_the_package_is_left_out_of_the_prompt(
        self, tmp_path: Path, cfg: ProjectConfig
    ) -> None:
        from sova.commands import recipes

        with patch("sova.commands.recipes.get_canonical_dir", return_value=tmp_path):
            recipes._check_referenced_recipes_load("Follow the `/not-packaged` workflow.", set(), cfg)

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

    async def test_stale_primary_copy_starts_with_the_current_recipe_and_a_notice(
        self, dirs: tuple[Path, Path]
    ) -> None:
        from sova.runs.context import CommandPrompt

        prompt = CommandPrompt("current recipe text", inlined=True)
        result, mocks = await self._start(
            dirs, stale=[StaleCopy(StaleReason.OUTDATED, customized=False)], prompt=prompt
        )

        assert result["status"] == "started"
        assert result["notice"] == "Ran SOVA's current /address-pr; this project's copy is older."
        assert mocks["check_stale_command"].call_count == 1, "the branch copy is moot once the recipe is inlined"
        assert mocks["_resolve_command_prompt"].call_args.kwargs == {"run_dir": dirs[1], "use_current_recipe": True}
        assert mocks["_project_runtime_async"].return_value.spawn.call_args.args[0] == "current recipe text"
        lines = [c.args[1] for c in mocks["_buffer_line"].await_args_list]
        assert lines == ["[SOVA] Ran SOVA's current /address-pr; this project's copy is older."]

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

    @pytest.mark.parametrize(
        ("reason", "state"),
        [(StaleReason.UNVERIFIED, "has no sync record"), (StaleReason.UNCHECKED, "could not be checked")],
    )
    def test_notice_names_why_the_copy_was_set_aside(self, reason: StaleReason, state: str) -> None:
        from sova.runs.lifecycle import _current_recipe_notice

        notice = _current_recipe_notice("pr", StaleCopy(reason, customized=False), "primary")

        assert notice == f"Ran SOVA's current /pr; this project's copy {state}."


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

    def test_up_to_date_sync_logs_no_overwrite(self, project: Path, cfg: ProjectConfig) -> None:
        with capture_logs() as logs:
            update_commands(get_canonical_dir(), _commands_dir(project), cfg, adapter=ClaudeCodeAdapter())

        assert not [e for e in logs if e["event"] == "commands.sync.overwritten"]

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
