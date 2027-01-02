"""Tests for scripts/affected_tests.py: the test files a change selects for `make check-fast` (#1695)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "affected_tests.py"

_spec = importlib.util.spec_from_file_location("_sova_test_affected_tests_script", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
affected = importlib.util.module_from_spec(_spec)
# Registered first: @dataclass resolves the module of the class it decorates through sys.modules.
sys.modules[_spec.name] = affected
_spec.loader.exec_module(affected)

WHOLE_SUITE = None

# A miniature repository: path to content. Each test file refers to the product a different way.
TREE = {
    "sova/__init__.py": "",
    "sova/pkg/__init__.py": "",
    "sova/pkg/alpha.py": "from sova.pkg.gamma import g\n",
    "sova/pkg/beta.py": "",
    "sova/pkg/gamma.py": "",
    "sova/pkg/delta.py": "",
    "sova/pkg/orphan.py": "",
    "sova/pkg/web/templates/page.html": "",
    "sova/pkg/assets/static/js/app.js": "",
    "sova/commands/data/commands/build.md": "",
    "tests/__init__.py": "",
    "tests/conftest.py": "",
    "tests/helpers.py": 'PAGE = "page.html"\n',
    "tests/fixtures/unnamed.json": "{}",
    "tests/test_alpha.py": "from sova.pkg import alpha\n",
    "tests/test_beta.py": 'from unittest.mock import patch\n\nTARGET = patch("sova.pkg.beta.run")\n',
    "tests/test_delta.py": "from sova.pkg import (\n    beta as b,  # alias and comment are skipped\n    delta,\n)\n",
    "tests/test_page.py": "from tests.helpers import PAGE\n",
    "tests/test_static.py": 'from pathlib import Path\n\nJS = Path("sova") / "pkg" / "assets" / "static" / "js"\n',
    "tests/test_docs.py": 'NAMED = "named.md"\n',
    "tests/test_check.py": 'SCRIPT = "check.sh"\n',
    "docs/guide.md": "",
    "docs/named.md": "",
    "invariants/check.sh": "",
    "scripts/tool.py": "",
}


def _write_tree(root: Path) -> None:
    for rel, content in TREE.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@pytest.fixture
def index(tmp_path: Path):
    _write_tree(tmp_path)
    return affected.Index(tmp_path)


def _index_with(root: Path, extra: dict[str, str]):
    """The miniature tree plus *extra* files, indexed."""
    _write_tree(root)
    for rel, content in extra.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return affected.Index(root)


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        pytest.param("tests/test_alpha.py", {"tests/test_alpha.py"}, id="a-test-file-selects-itself"),
        pytest.param("tests/test_removed.py", set(), id="a-deleted-test-file-selects-nothing"),
        pytest.param("sova/pkg/alpha.py", {"tests/test_alpha.py"}, id="module-imported-from-its-package"),
        pytest.param("sova/pkg/beta.py", {"tests/test_beta.py", "tests/test_delta.py"}, id="module-in-a-patch-target"),
        pytest.param("sova/pkg/delta.py", {"tests/test_delta.py"}, id="module-in-a-parenthesized-import"),
        pytest.param("sova/pkg/gamma.py", {"tests/test_alpha.py"}, id="untested-module-uses-its-importers-tests"),
        pytest.param("sova/pkg/orphan.py", WHOLE_SUITE, id="module-nothing-refers-to"),
        pytest.param("sova/pkg/new_module.py", WHOLE_SUITE, id="module-not-in-the-tree"),
        pytest.param("tests/conftest.py", WHOLE_SUITE, id="conftest"),
        pytest.param("tests/runtime/conftest.py", WHOLE_SUITE, id="nested-conftest"),
        pytest.param("conftest.py", WHOLE_SUITE, id="root-conftest"),
        pytest.param("tests/runtime/__init__.py", WHOLE_SUITE, id="nested-package-marker"),
        pytest.param("pytest.ini", WHOLE_SUITE, id="pytest-config"),
        pytest.param("setup.cfg", WHOLE_SUITE, id="setup-cfg"),
        pytest.param(".coveragerc", WHOLE_SUITE, id="coverage-config"),
        pytest.param("pyproject.toml", WHOLE_SUITE, id="pyproject"),
        pytest.param("uv.lock", WHOLE_SUITE, id="lockfile"),
        pytest.param("Makefile", WHOLE_SUITE, id="makefile"),
        pytest.param(".github/workflows/ci.yml", WHOLE_SUITE, id="workflow"),
        pytest.param("tests/helpers.py", {"tests/test_page.py"}, id="helper-selects-the-tests-importing-it"),
        pytest.param("tests/fixtures/unnamed.json", WHOLE_SUITE, id="test-support-file-no-test-names"),
        pytest.param(
            "sova/pkg/web/templates/page.html", {"tests/test_page.py"}, id="file-named-through-an-imported-helper"
        ),
        pytest.param("sova/pkg/assets/static/js/app.js", {"tests/test_static.py"}, id="file-under-a-joined-path"),
        pytest.param("invariants/check.sh", {"tests/test_check.py"}, id="script-named-by-a-test"),
        pytest.param("scripts/tool.py", WHOLE_SUITE, id="file-no-test-names"),
        pytest.param("docs/guide.md", set(), id="documentation-no-test-names"),
        pytest.param("docs/named.md", {"tests/test_docs.py"}, id="documentation-a-test-names"),
        pytest.param("sova/commands/data/commands/build.md", WHOLE_SUITE, id="command-markdown-is-not-documentation"),
    ],
)
def test_a_changed_file_selects(index, changed: str, expected: set[str] | None) -> None:
    picked, reason = index.tests_for(changed)

    assert picked == expected
    assert reason


class TestHelpers:
    def test_helpers_sharing_a_file_name_stay_apart(self, tmp_path: Path) -> None:
        index = _index_with(
            tmp_path,
            {
                "tests/runtime/__init__.py": "",
                "tests/runtime/helpers.py": 'RUNTIME = "run.html"\n',
                "tests/runtime/test_run.py": "from tests.runtime.helpers import RUNTIME\n",
                "tests/runtime/test_relative.py": "from .helpers import RUNTIME\n",
                "sova/pkg/web/templates/run.html": "",
            },
        )

        assert index.tests_for("sova/pkg/web/templates/run.html")[0] == {
            "tests/runtime/test_relative.py",
            "tests/runtime/test_run.py",
        }
        # The top-level helper with the same name still serves the test that imports it.
        assert index.tests_for("sova/pkg/web/templates/page.html")[0] == {"tests/test_page.py"}

    def test_a_relative_star_import_of_a_helper_counts(self, tmp_path: Path) -> None:
        index = _index_with(
            tmp_path,
            {
                "tests/runtime/__init__.py": "",
                "tests/runtime/helpers.py": 'RUNTIME = "run.html"\n',
                "tests/runtime/test_star.py": "from .helpers import *\n",
                "sova/pkg/web/templates/run.html": "",
            },
        )

        assert index.tests_for("sova/pkg/web/templates/run.html")[0] == {"tests/runtime/test_star.py"}

    def test_a_helper_imported_through_another_helper_counts(self, tmp_path: Path) -> None:
        index = _index_with(
            tmp_path,
            {
                "tests/outer_helpers.py": "from tests.helpers import PAGE\n",
                "tests/test_outer.py": "from tests.outer_helpers import PAGE\n",
            },
        )

        assert index.tests_for("sova/pkg/web/templates/page.html")[0] == {
            "tests/test_outer.py",
            "tests/test_page.py",
        }


class TestOwnTestFile:
    """This file's miniature tree spells out made-up paths; real changes must not match them."""

    @pytest.fixture
    def index(self, tmp_path: Path):
        return _index_with(
            tmp_path,
            {
                "tests/test_affected_tests.py": Path(__file__).read_text(encoding="utf-8"),
                "scripts/affected_tests.py": "",
            },
        )

    def test_a_command_template_it_spells_out_still_selects_the_whole_suite(self, index) -> None:
        assert index.tests_for("sova/commands/data/commands/build.md")[0] is WHOLE_SUITE

    def test_a_path_pair_it_spells_out_selects_only_the_tests_that_mean_it(self, index) -> None:
        assert index.tests_for("sova/pkg/assets/static/js/app.js")[0] == {"tests/test_static.py"}

    def test_the_selector_still_selects_it(self, index) -> None:
        assert index.tests_for("scripts/affected_tests.py")[0] == {"tests/test_affected_tests.py"}


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        pytest.param("docs/guide.md", {"tests/test_instruction_surface_budget.py"}, id="a-doc-under-docs"),
        pytest.param(
            "docs/architecture/sova-commands.md", {"tests/test_instruction_surface_budget.py"}, id="architecture-entry"
        ),
        pytest.param("README.md", set(), id="a-doc-no-pointer-targets"),
    ],
)
def test_a_doc_selects_the_tests_that_resolve_doc_pointers(tmp_path: Path, doc: str, expected: set[str]) -> None:
    """The pointer test reads its doc paths at run time, so no doc file name appears in its text (#1679)."""
    index = _index_with(tmp_path, {"tests/test_instruction_surface_budget.py": "", "README.md": ""})
    assert index.tests_for(doc)[0] == expected


class TestSelect:
    def test_each_test_is_attributed_to_the_first_file_that_selects_it(self, index) -> None:
        selection = affected.select(["sova/pkg/delta.py", "sova/pkg/beta.py", "docs/guide.md"], index)

        assert selection.whole_suite == ""
        assert selection.tests == {"tests/test_beta.py": "sova/pkg/beta.py", "tests/test_delta.py": "sova/pkg/beta.py"}
        assert selection.untested == ["docs/guide.md"]
        assert selection.targets() == ["tests/test_beta.py", "tests/test_delta.py"]

    def test_one_whole_suite_file_outweighs_every_narrow_one(self, index) -> None:
        selection = affected.select(["sova/pkg/alpha.py", "uv.lock"], index)

        assert selection.whole_suite.startswith("uv.lock ")
        assert selection.targets() == ["tests/"]

    def test_a_documentation_only_change_has_no_target(self, index) -> None:
        assert affected.select(["docs/guide.md"], index).targets() == []


def _git(repo: Path, *args: str, committed: str | None = None) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_COMMITTER_DATE": committed} if committed else None,
    )


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The miniature tree committed on `main`, with a `work` branch checked out on top of it."""
    # Every repository-location variable, so an inherited one (GIT_OBJECT_DIRECTORY from a hook or a
    # rebase --exec) cannot send the fixture's own git writes outside tmp_path.
    for var in affected._GIT_LOCATION_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    root.mkdir()
    _write_tree(root)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    # Dated in the past, so a backtest over the last year does not replay it.
    _git(root, "commit", "-q", "-m", "chore(core): base", committed="2020-01-01T00:00:00")
    _git(root, "checkout", "-q", "-b", "work")
    return root


def _change_four_ways(root: Path) -> None:
    """Leave one committed, one staged, one unstaged and one untracked change on the branch."""
    (root / "sova/pkg/alpha.py").write_text("COMMITTED = 1\n", encoding="utf-8")
    _git(root, "commit", "-q", "-am", "feat(core): committed")
    (root / "sova/pkg/beta.py").write_text("STAGED = 1\n", encoding="utf-8")
    _git(root, "add", "sova/pkg/beta.py")
    (root / "docs/guide.md").write_text("unstaged\n", encoding="utf-8")
    (root / "tests/test_new.py").write_text("", encoding="utf-8")


FOUR_WAYS = ["docs/guide.md", "sova/pkg/alpha.py", "sova/pkg/beta.py", "tests/test_new.py"]


class TestChangedFiles:
    def test_committed_staged_unstaged_and_untracked_changes_all_count(self, repo: Path) -> None:
        _change_four_ways(repo)

        assert affected.changed_files(repo, "main") == FOUR_WAYS

    def test_a_base_that_moved_on_does_not_add_its_own_changes(self, repo: Path) -> None:
        _change_four_ways(repo)
        _git(repo, "stash", "-q", "--include-untracked")
        _git(repo, "checkout", "-q", "main")
        (repo / "sova/pkg/delta.py").write_text("ON_MAIN = 1\n", encoding="utf-8")
        _git(repo, "commit", "-q", "-am", "feat(core): main moves on")
        _git(repo, "checkout", "-q", "work")
        _git(repo, "stash", "pop", "-q")

        assert affected.changed_files(repo, "main") == FOUR_WAYS

    def test_a_linked_worktree_reports_its_own_changes(self, repo: Path, tmp_path: Path) -> None:
        linked = tmp_path / "linked"
        _git(repo, "worktree", "add", "-q", "-b", "other", str(linked), "main")
        (linked / "sova/pkg/delta.py").write_text("IN_WORKTREE = 1\n", encoding="utf-8")

        assert affected.changed_files(linked, "main") == ["sova/pkg/delta.py"]
        assert affected.changed_files(repo, "main") == []

    def test_an_inherited_git_dir_does_not_redirect_the_lookup(
        self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _change_four_ways(repo)
        monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere.git"))

        assert affected.changed_files(repo, "main") == FOUR_WAYS

    def test_an_unknown_base_is_reported_as_unreadable(self, repo: Path) -> None:
        assert affected.changed_files(repo, "origin/main") is None


class TestMain:
    def test_targets_go_to_stdout_and_the_reasons_to_stderr(self, repo: Path, capsys: pytest.CaptureFixture) -> None:
        _change_four_ways(repo)

        assert affected.main(["--root", str(repo), "--base", "main"]) == 0

        out, err = capsys.readouterr()
        assert out.splitlines() == [
            "tests/test_alpha.py",
            "tests/test_beta.py",
            "tests/test_delta.py",
            "tests/test_new.py",
        ]
        assert "tests/test_alpha.py  <- sova/pkg/alpha.py" in err

    def test_an_unreadable_change_selects_the_whole_suite(self, repo: Path, capsys: pytest.CaptureFixture) -> None:
        assert affected.main(["--root", str(repo), "--base", "origin/main"]) == 0

        out, err = capsys.readouterr()
        assert out.splitlines() == ["tests/"]
        assert "origin/main cannot be read" in err

    def test_an_interpreter_older_than_the_project_minimum_is_named(
        self, repo: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(affected, "MIN_PYTHON", (99, 0))

        assert affected.main(["--root", str(repo), "--base", "main"]) == 1

        out, err = capsys.readouterr()
        assert out == ""
        assert "needs Python 99.0 or newer" in err

    def test_no_change_selects_nothing(self, repo: Path, capsys: pytest.CaptureFixture) -> None:
        assert affected.main(["--root", str(repo), "--base", "main"]) == 0

        assert capsys.readouterr().out == ""

    def test_listed_files_replace_git(self, repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        """CI's docs-only path lists the changed docs itself (#1679): git's view of the branch is not consulted."""
        _change_four_ways(repo)
        listed = tmp_path / "doc-paths.txt"
        listed.write_text("docs/named.md\n\ndocs/guide.md\ndocs/named.md\n", encoding="utf-8")

        assert affected.main(["--root", str(repo), "--files", str(listed)]) == 0

        out, err = capsys.readouterr()
        assert out.splitlines() == ["tests/test_docs.py"]
        assert "1 test file(s) for 2 changed file(s)" in err

    def test_an_unreadable_file_list_selects_the_whole_suite(
        self, repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        missing = tmp_path / "missing.txt"

        assert affected.main(["--root", str(repo), "--files", str(missing)]) == 0

        out, err = capsys.readouterr()
        assert out.splitlines() == ["tests/"]
        assert f"{missing} cannot be read" in err


class TestBacktest:
    def test_it_scores_what_the_other_files_alone_select(self, repo: Path, tmp_path: Path) -> None:
        _git(repo, "checkout", "-q", "main")
        # Found: beta.py selects test_beta.py, which changed with it.
        (repo / "sova/pkg/beta.py").write_text("ONE = 1\n", encoding="utf-8")
        (repo / "tests/test_beta.py").write_text(TREE["tests/test_beta.py"] + "# edited\n", encoding="utf-8")
        _git(repo, "commit", "-q", "-am", "feat(core): found")
        # Missed: alpha.py does not select test_docs.py, which changed with it.
        (repo / "sova/pkg/alpha.py").write_text("TWO = 2\n", encoding="utf-8")
        (repo / "tests/test_docs.py").write_text(TREE["tests/test_docs.py"] + "# edited\n", encoding="utf-8")
        _git(repo, "commit", "-q", "-am", "feat(core): missed")
        # Left out of its commit: a file that no longer exists cannot be judged against the current tree.
        (repo / "sova/pkg/orphan.py").unlink()
        _git(repo, "commit", "-q", "-am", "refactor(core): remove orphan")
        junit = tmp_path / "junit.xml"
        cases = "".join(
            f'<testcase classname="tests.{test[len("tests/") : -len(".py")]}" name="t" time="{seconds}"/>'
            for test, seconds in (("tests/test_alpha.py", 1), ("tests/test_beta.py", 3), ("tests/test_delta.py", 4))
        )
        junit.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>", encoding="utf-8")

        summary = affected.backtest(repo, "main", "1 year ago", affected.Index(repo), junit)

        assert summary is not None
        lines = summary.splitlines()
        assert lines[0].endswith(": 2")
        assert lines[1] == "Whole suite selected: 0 (0%)"
        # beta.py selects test_beta.py and test_delta.py (7 of 8 seconds), alpha.py selects test_alpha.py (1 of 8).
        assert lines[2] == "Share of suite time selected: median 50%, mean 50%, 75th percentile 88%"
        assert lines[3].endswith("1/2 (50%)")

    def test_a_nested_test_file_is_found_from_its_classname(self, tmp_path: Path) -> None:
        junit = tmp_path / "junit.xml"
        junit.write_text(
            "<testsuites><testsuite>"
            '<testcase classname="tests.sub.test_x.TestY" name="a" time="2"/>'
            '<testcase classname="tests.sub.test_x" name="b" time="1"/>'
            '<testcase classname="tests.test_top.TestZ" name="c" time="4"/>'
            "</testsuite></testsuites>",
            encoding="utf-8",
        )

        seconds = affected._durations(junit, {"tests/sub/test_x.py": "", "tests/test_top.py": ""})

        assert seconds == {"tests/sub/test_x.py": 3.0, "tests/test_top.py": 4.0}

    def test_an_unknown_base_is_an_error(self, repo: Path, capsys: pytest.CaptureFixture) -> None:
        assert affected.main(["--root", str(repo), "--base", "origin/main", "--backtest"]) == 1

        assert "cannot list the commits on origin/main" in capsys.readouterr().err
