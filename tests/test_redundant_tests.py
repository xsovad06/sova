"""Tests for scripts/redundant_tests.py: the redundancy report of `make test-redundancy` (#1816)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from datetime import datetime
from pathlib import Path

import pytest
from coverage import CoverageData

REPO = Path(__file__).parent.parent
SCRIPT = REPO / "scripts" / "redundant_tests.py"

_spec = importlib.util.spec_from_file_location("_sova_test_redundant_tests_script", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
redundancy = importlib.util.module_from_spec(_spec)
# Registered first: @dataclass resolves the module of the class it decorates through sys.modules.
sys.modules[_spec.name] = redundancy
_spec.loader.exec_module(redundancy)

# The jumps every test makes in the shared fixtures around it.
FIXTURE = {(-1, 1), (1, -1)}
A, B, C, D = (10, 11), (11, 12), (12, 13), (13, -10)


class Run:
    """A recorded run: a test file of generated functions, and what each covered and how it ended."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.product = str(root / "sova" / "product.py")
        self.coverage = CoverageData(str(self.run_dir / redundancy.COVERAGE_NAME))
        self.suite = ElementTree.Element("testsuite")
        self.sources: dict[str, list[str]] = {}

    def test(
        self,
        name: str,
        *jumps: tuple[int, int],
        path: str = "tests/test_a.py",
        setup: tuple[tuple[int, int], ...] = (),
        outcome: str = "",
        cases: tuple[str, ...] = ("",),
        length: int = 2,
    ) -> None:
        """Record the test *name*, *length* source lines long, whose body made *jumps*.

        *setup* holds the jumps of a fixture of its own, *outcome* the JUnit tag of a test that did not pass and
        *cases* the bracketed parameter ids.
        """
        source = self.sources.setdefault(path, [])
        line = len(source)
        source += [f"def {name}():", *["    x = 1"] * (length - 1)]
        for case in cases:
            for phase, ran in (("setup", FIXTURE | set(setup)), ("run", set(jumps))):
                if ran:
                    self.coverage.set_context(f"{path}::{name}{case}|{phase}")
                    self.coverage.add_arcs({self.product: ran})
            attributes = {"classname": path[:-3].replace("/", "."), "name": name + case, "file": path}
            element = ElementTree.SubElement(self.suite, "testcase", attributes, line=str(line), time="0.5")
            if outcome:
                ElementTree.SubElement(element, outcome)

    def write(self) -> None:
        for path, lines in self.sources.items():
            (self.root / path).parent.mkdir(exist_ok=True)
            (self.root / path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.suite.set("timestamp", datetime.now().astimezone().isoformat())
        ElementTree.ElementTree(self.suite).write(self.run_dir / redundancy.JUNIT_NAME)
        self.coverage.write()

    def judged(self) -> dict[str, redundancy.Function]:
        """Every function of tests/test_a.py after judging."""
        self.write()
        files = redundancy.read_tests(self.run_dir / redundancy.JUNIT_NAME, redundancy.Sources(self.root))
        redundancy.judge_coverage(self.run_dir / redundancy.COVERAGE_NAME, files)
        return files["tests/test_a.py"].functions

    def main(self) -> int:
        return redundancy.main([str(self.run_dir), "--root", str(self.root)])


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def _names(functions: dict[str, redundancy.Function], flag: str) -> set[str]:
    return {name for name, function in functions.items() if getattr(function, flag)}


class TestJudging:
    def test_a_test_is_redundant_only_when_others_cover_all_of_it(self, run: Run) -> None:
        run.test("test_whole", A, B, C)
        run.test("test_part", A, B)
        run.test("test_own_branch", A, D)
        functions = run.judged()
        assert _names(functions, "redundant") == {"test_part"}
        assert functions["test_part"].covered_by == "test_whole"

    def test_of_two_equal_tests_only_the_longer_is_a_candidate(self, run: Run) -> None:
        run.test("test_short", A, B)
        run.test("test_long", A, B, length=9)
        functions = run.judged()
        assert _names(functions, "redundant") == {"test_short", "test_long"}
        assert _names(functions, "candidate") == {"test_long"}

    def test_candidates_can_all_go_without_losing_coverage(self, run: Run) -> None:
        """Each of the three is covered by the other two, so any one can go but no two."""
        run.test("test_ab", A, B)
        run.test("test_bc", B, C)
        run.test("test_ca", C, A)
        functions = run.judged()
        assert len(_names(functions, "redundant")) == 3
        assert _names(functions, "candidate") == {"test_ab"}
        assert functions["test_ab"].covered_by == ""

    def test_the_only_user_of_a_fixture_is_not_redundant(self, run: Run) -> None:
        run.test("test_whole", A, B)
        run.test("test_with_fixture", A, setup=(C,))
        assert _names(run.judged(), "redundant") == set()

    def test_a_test_whose_body_runs_no_product_line_is_not_judged(self, run: Run) -> None:
        """A test of a script or a stylesheet: only the shared fixtures around it were measured."""
        run.test("test_product", A)
        run.test("test_stylesheet")
        functions = run.judged()
        assert not functions["test_stylesheet"].judged
        assert _names(functions, "redundant") == set()

    @pytest.mark.parametrize("outcome", ["failure", "error", "skipped"])
    def test_a_test_that_did_not_pass_is_not_judged_and_covers_nothing(self, run: Run, outcome: str) -> None:
        run.test("test_broken", A, B, outcome=outcome)
        run.test("test_part", A)
        functions = run.judged()
        assert not functions["test_broken"].judged
        assert _names(functions, "redundant") == set()

    def test_parametrized_cases_are_one_function(self, run: Run) -> None:
        """The cases cover each other, which says nothing about the function; a bracket or "::" in an id is no name."""
        run.test("test_cases", A, B, cases=("[a::b|c]", "[[d]]"), length=5)
        run.test("test_other", C)
        function = run.judged()["test_cases"]
        assert (function.cases, function.lines, function.seconds) == (2, 5, 1.0)
        assert not function.redundant

    def test_a_test_of_another_file_does_not_make_one_redundant(self, run: Run) -> None:
        run.test("test_part", A)
        run.test("test_whole", A, B, path="tests/test_b.py")
        assert _names(run.judged(), "redundant") == set()


class TestReport:
    def test_an_inherited_method_is_one_function(self, run: Run, capsys: pytest.CaptureFixture[str]) -> None:
        """Only the base method can be deleted, which would take the coverage of every subclass with it."""
        run.test("test_whole", A, B)
        run.test("test_x", A)
        inherited = run.suite[-1]
        inherited.set("classname", "tests.test_a.TestA")
        run.suite.append(ElementTree.Element("testcase", inherited.attrib | {"classname": "tests.test_a.TestB"}))
        for name, jump in (("TestA", A), ("TestB", C)):
            run.coverage.set_context(f"tests/test_a.py::{name}::test_x|run")
            run.coverage.add_arcs({run.product: [jump]})
        functions = run.judged()
        assert functions["TestA::test_x"] is functions["TestB::test_x"]
        assert _names(functions, "candidate") == set()
        assert run.main() == 0
        assert "2 test functions (3 cases)" in capsys.readouterr().out

    def test_a_collection_error_on_a_class_is_not_a_crash(self, run: Run, capsys: pytest.CaptureFixture[str]) -> None:
        run.test("test_part", A)
        attributes = {"classname": "tests.test_a", "name": "TestX", "file": "tests/test_a.py"}
        ElementTree.SubElement(ElementTree.SubElement(run.suite, "testcase", attributes), "error", message="collection")
        run.write()
        assert run.main() == 0
        output = capsys.readouterr().out
        assert "1 that did not pass" in output
        assert "Incomplete" not in output

    def test_a_length_no_function_matches_is_unknown(self, run: Run) -> None:
        run.test("test_whole", A, B)
        run.test("test_part", A)
        run.suite[1].set("line", "99")
        run.write()
        assert run.main() == 0
        report = (run.run_dir / redundancy.REPORT_NAME).read_text(encoding="utf-8")
        assert "| `test_part` | unknown | 1 |" in report

    def test_ranks_the_files_by_candidate_lines(self, run: Run, capsys: pytest.CaptureFixture[str]) -> None:
        for path, length in (("tests/test_a.py", 3), ("tests/test_b.py", 30), ("tests/test_c.py", 2)):
            run.test("test_whole", A, B, path=path)
            if path != "tests/test_c.py":
                run.test("test_part", A, path=path, length=length)
        run.write()
        assert run.main() == 0
        report = (run.run_dir / redundancy.REPORT_NAME).read_text(encoding="utf-8")
        rows = [line for line in report.splitlines() if line.startswith("| tests/")]
        assert rows == [
            "| tests/test_b.py | 32 | 1.0 | 2 | 0 | 1 | 1 | 30 |",
            "| tests/test_a.py | 5 | 1.0 | 2 | 0 | 1 | 1 | 3 |",
            "| tests/test_c.py | 2 | 0.5 | 1 | 0 | 0 | 0 | 0 |",
        ]
        assert "| `test_part` | 30 | 1 | 0.50 | `test_whole` |" in report
        assert "## tests/test_c.py" not in report
        assert "2 candidates, 33 lines" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("spoil", "message"),
        [
            pytest.param(lambda run: (run.run_dir / "coverage.db").unlink(), "no coverage data", id="no data"),
            pytest.param(lambda run: (run.run_dir / "junit.xml").unlink(), "cannot read", id="no junit"),
            pytest.param(lambda run: (run.run_dir / "coverage.db").write_text("x"), "cannot read", id="not a database"),
            pytest.param(lambda run: (run.root / "tests/test_a.py").unlink(), "no test file", id="test file gone"),
            pytest.param(
                lambda run: (run.run_dir / "junit.xml").write_text(
                    '<testsuite timestamp="2026-01-01T00:00:00"><testcase name="test_a"/></testsuite>'
                ),
                "junit_family=xunit1",
                id="junit without source files",
            ),
            pytest.param(
                lambda run: os.utime(run.root / "tests/test_a.py", (2**31, 2**31)),
                "changed after the run",
                id="test file changed",
            ),
            pytest.param(
                lambda run: (run.run_dir / "junit.xml").write_text(
                    '<testsuite timestamp="1970-01-02T00:00:00+00:00">'
                    '<testcase classname="tests.test_a" name="test_part" file="tests/test_a.py" line="0"/></testsuite>'
                ),
                "changed after the run",
                id="test file changed during the run",
            ),
        ],
    )
    def test_an_unusable_run_is_an_error_and_writes_no_report(
        self, run: Run, capsys: pytest.CaptureFixture[str], spoil, message: str
    ) -> None:
        run.test("test_part", A)
        run.write()
        spoil(run)
        assert run.main() == 1
        assert message in capsys.readouterr().err
        assert not (run.run_dir / redundancy.REPORT_NAME).exists()

    @pytest.mark.parametrize(
        ("context", "lines_only", "message"),
        [
            ("tests/test_a.py::test_part|run", True, "--cov-branch"),
            ("", False, "--cov-context=test"),
        ],
    )
    def test_coverage_recorded_without_the_needed_flags_is_an_error(
        self, run: Run, capsys: pytest.CaptureFixture[str], context: str, lines_only: bool, message: str
    ) -> None:
        run.test("test_part", A)
        run.coverage = CoverageData(str(run.run_dir / "coverage.db"))
        run.coverage.erase()
        run.coverage.set_context(context)
        if lines_only:
            run.coverage.add_lines({run.product: [10, 11]})
        else:
            run.coverage.add_arcs({run.product: [A]})
        run.write()
        assert run.main() == 1
        assert message in capsys.readouterr().err


MINIATURE = {
    "pytest.ini": "[pytest]\n",
    "sova/__init__.py": "",
    "sova/product.py": "def sign(n):\n    if n < 0:\n        return -1\n    return 1\n",
    "tests/test_product.py": (
        "import pytest\n\nfrom sova.product import sign\n\n\n"
        "class TestSign:\n"
        '    @pytest.mark.parametrize("n", [1, 2])\n    def test_positive(self, n):\n        assert sign(n) == 1\n\n'
        "    def test_both(self):\n        assert sign(1) == 1\n        assert sign(-1) == -1\n\n\n"
        "def test_text():\n    assert True\n\n\n"
        "def test_failing():\n    assert sign(1) == 2\n"
    ),
    # Neither has a source line in junit.xml. The crash comes first, so it costs no other test its coverage.
    "tests/test_crashing.py": "import os\n\n\ndef test_crash():\n    os._exit(3)\n",
    "tests/test_skipped.py": "import pytest\n\npytest.skip('no such tool', allow_module_level=True)\n",
}


def _make_test_redundancy(cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    make = shutil.which("make")
    assert make is not None, "`make` is not on PATH"
    # What an outer `make test-ci` hands down must not reach the inner run.
    outer = ("MAKE", "MFLAGS", "COV", "PYTEST_", "REDUNDANCY_")
    env = {name: value for name, value in os.environ.items() if not name.startswith(outer)}
    return subprocess.run(
        [make, "-f", str(REPO / "Makefile"), "test-redundancy", f"PYTEST={sys.executable} -m pytest", *arguments],
        cwd=cwd,
        env=env | {"PYTEST_XDIST_AUTO_NUM_WORKERS": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=50,
    )


def test_the_make_target_records_a_run_the_script_can_read(tmp_path: Path) -> None:
    """The real recipe on a miniature project: the pytest and coverage formats the script reads are the ones it gets."""
    for name, content in MINIATURE.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(content, encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts")
    result = _make_test_redundancy(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    report = (tmp_path / "build" / "test-redundancy" / "report.md").read_text(encoding="utf-8")
    assert "Not judged: 1 whose body ran no line under `sova/`, 3 that did not pass." in report
    assert "Incomplete: 1 crashed the worker process" in report
    assert "| `TestSign::test_positive` | 3 | 2 |" in report
    assert "`TestSign::test_both` |\n" in report


def test_the_make_target_takes_an_absolute_directory(tmp_path: Path) -> None:
    result = _make_test_redundancy(tmp_path, "--dry-run", f"REDUNDANCY_DIR={tmp_path / 'after'}")
    assert f'COVERAGE_FILE="{tmp_path}/after/coverage.db"' in result.stdout
    assert f'--junitxml="{tmp_path}/after/junit.xml"' in result.stdout
