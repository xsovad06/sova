"""Tests for sova.core.new_code_coverage: the added lines of a change and the share its own test run covered."""

from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path

import pytest

from sova.core.new_code_coverage import (
    CoverageState,
    FileGap,
    NewCodeCoverage,
    added_lines,
    changed_python_files,
    format_gaps,
    measure,
    merge_base,
    parse_cobertura,
    renamed_paths,
    report_stamp,
)
from sova.git.diff import DiffParseError, parse_added_lines, parse_renames
from tests.cobertura_helpers import cobertura_report as _report
from tests.cobertura_helpers import make_feature_repo

_THRESHOLD = Decimal("80.0")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_feature_repo(tmp_path)


class TestParseAddedLines:
    def test_counts_added_lines_only_and_drops_deleted_files(self) -> None:
        diff = (
            "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -2,0 +3,2 @@\n+one\n+two\n"
            "@@ -9 +11 @@\n-old\n+new\n"
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
            "diff --git a/r.py b/s.py\nsimilarity index 90%\nrename from r.py\nrename to s.py\n"
            "--- a/r.py\n+++ b/s.py\n@@ -1 +1 @@\n-a\n++++ not a header\n"
        )
        assert parse_added_lines(diff) == {"x.py": {3, 4, 11}, "s.py": {1}}

    @pytest.mark.parametrize(
        ("diff", "expected"),
        [
            pytest.param(
                "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n-a\n+b\n+c\n"
                "\\ No newline at end of file\n",
                {"x.py": {1, 2}},
                id="no-newline-marker",
            ),
            pytest.param(
                "diff --git a/n.py b/n.py\nnew file mode 100644\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1,2 @@\n+a\n+b\n",
                {"n.py": {1, 2}},
                id="new-file",
            ),
            pytest.param(
                "diff --git a/m.sh b/m.sh\nold mode 100644\nnew mode 100755\n"
                "diff --git a/i.png b/i.png\nBinary files a/i.png and b/i.png differ\n",
                {},
                id="mode-only-and-binary",
            ),
            pytest.param(
                "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
                "diff --cc u.py\nindex 1,2..3\n--- a/u.py\n+++ b/u.py\n@@@ -1,1 -1,1 +1,2 @@@\n++ours\n+ theirs\n",
                {"x.py": {1}},
                id="combined-diff-skipped",
            ),
            pytest.param(
                'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n--- "a/caf\\303\\251.py"\n'
                '+++ "b/caf\\303\\251.py"\n@@ -0,0 +1 @@\n+x\n',
                {"café.py": {1}},
                id="c-quoted-path",
            ),
            pytest.param(
                "diff --git a/a b.py b/a b.py\n--- a/a b.py\t\n+++ b/a b.py\t\n@@ -0,0 +1 @@\n+x\n",
                {"a b.py": {1}},
                id="path-with-space-and-trailing-tab",
            ),
        ],
    )
    def test_header_and_marker_forms(self, diff: str, expected: dict[str, set[int]]) -> None:
        assert parse_added_lines(diff) == expected

    @pytest.mark.parametrize(
        "header",
        ["+++ sova/x.py", "+++ w/sova/x.py", "+++ i/sova/x.py", '+++ "b/bad\\q.py"'],
        ids=["noprefix", "mnemonic-worktree", "mnemonic-index", "unknown-escape"],
    )
    def test_an_unrecognised_new_side_header_is_an_error_not_a_deleted_file(self, header: str) -> None:
        diff = f"diff --git a/sova/x.py b/sova/x.py\n--- a/sova/x.py\n{header}\n@@ -0,0 +1 @@\n+x\n"
        with pytest.raises(DiffParseError):
            parse_added_lines(diff)

    def test_renames_map_each_new_path_to_its_old_one(self) -> None:
        assert parse_renames("M\0sova/a.py\0R087\0sova/old.py\0sova/new.py\0C100\0x.py\0y.py\0") == {
            "sova/new.py": "sova/old.py",
            "y.py": "x.py",
        }

    @pytest.mark.parametrize("setting", ["diff.noprefix=true", "diff.mnemonicPrefix=true"])
    async def test_added_lines_ignore_the_users_diff_prefix_config(self, repo: Path, setting: str) -> None:
        from tests.cobertura_helpers import git

        key, value = setting.split("=")
        git(repo, "config", key, value)
        (repo / "sova" / "mod.py").write_text("def a():\n    return 1\nX = 2\n", encoding="utf-8")

        assert await added_lines(repo, await merge_base(repo, "main")) == {"sova/mod.py": {3}}

    async def test_added_lines_run_no_textconv_filter(self, repo: Path) -> None:
        from tests.cobertura_helpers import git

        git(repo, "config", "diff.doubled.textconv", "sed p")
        (repo / ".git" / "info" / "attributes").write_text("*.py diff=doubled\n", encoding="utf-8")
        (repo / "sova" / "mod.py").write_text("def a():\n    return 1\nX = 2\n", encoding="utf-8")

        assert await added_lines(repo, await merge_base(repo, "main")) == {"sova/mod.py": {3}}

    async def test_renamed_paths_name_the_base_path_of_a_moved_file(self, repo: Path) -> None:
        from tests.cobertura_helpers import git

        git(repo, "mv", "sova/mod.py", "sova/moved.py")

        assert await renamed_paths(repo, await merge_base(repo, "main")) == {"sova/moved.py": "sova/mod.py"}

    async def test_changed_python_files_skips_other_files_and_ones_without_added_lines(self, repo: Path) -> None:
        added = {"README.md": {1}, "sova/empty.py": set(), "sova/mod.py": {1}}

        found = [path async for path, *_ in changed_python_files(repo, await merge_base(repo, "main"), added)]

        assert found == ["sova/mod.py"]

    async def test_a_file_moved_with_a_plain_mv_is_a_rename_not_wholly_new_code(self, repo: Path) -> None:
        from tests.cobertura_helpers import git

        (repo / "sova" / "mod.py").rename(repo / "sova" / "moved.py")
        (repo / "sova" / "moved.py").write_text("def a():\n    return 1\nX = 2\n", encoding="utf-8")
        base = await merge_base(repo, "main")

        assert await added_lines(repo, base) == {"sova/moved.py": {3}}
        assert await renamed_paths(repo, base) == {"sova/moved.py": "sova/mod.py"}
        # The throwaway index never reaches the repository's own: the move is still unstaged.
        assert git(repo, "status", "--porcelain").splitlines() == [" D sova/mod.py", "?? sova/moved.py"]


class TestMeasure:
    async def test_added_lines_cover_committed_uncommitted_and_untracked_changes(self, repo: Path) -> None:
        (repo / "sova" / "mod.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 2\n", encoding="utf-8")
        (repo / "sova" / "new.py").write_text("X = 1\nY = 2\n", encoding="utf-8")

        added = await added_lines(repo, await merge_base(repo, "main"))

        assert added == {"sova/mod.py": {3, 4, 5, 6}, "sova/new.py": {1, 2}}

    async def test_untracked_files_that_are_not_python_are_never_read(self, repo: Path) -> None:
        (repo / "sova" / "new.py").write_text("X = 1\n", encoding="utf-8")
        (repo / "data.bin").write_bytes(b"\x00\xff" * 1000)
        (repo / "notes.md").write_text("one\ntwo\n", encoding="utf-8")

        added = await added_lines(repo, await merge_base(repo, "main"))

        assert added == {"sova/new.py": {1}}

    def test_a_reused_check_pass_reads_any_report_as_unverified(self, tmp_path: Path) -> None:
        (tmp_path / "coverage.xml").write_text(_report(tmp_path, {"mod.py": {1: 1}}), encoding="utf-8")

        result = measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD, provenance_unknown=True)

        assert result.state == CoverageState.UNVERIFIED
        assert result.share is None

    @pytest.mark.parametrize(
        ("hits", "state", "share"),
        [({5: 1, 6: 1}, CoverageState.MET, Decimal("100.0")), ({5: 1, 6: 0}, CoverageState.BELOW, Decimal("50.0"))],
    )
    def test_share_counts_only_added_lines_the_report_lists(
        self, tmp_path: Path, hits: dict[int, int], state: CoverageState, share: Decimal
    ) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "sova" / "mod.py").write_text("x\n" * 6, encoding="utf-8")
        # Line 1 is unchanged and uncovered, line 4 is added but not executable: neither counts.
        report = _report(tmp_path, {"mod.py": {1: 0, **hits}})
        (tmp_path / "coverage.xml").write_text(report, encoding="utf-8")

        result = measure(tmp_path, {"sova/mod.py": {4, 5, 6}, "tests/test_mod.py": {1}}, _THRESHOLD)

        assert (result.state, result.share, result.total) == (state, share, 2)

    def test_a_report_rewritten_after_the_pipelines_check_run_is_not_measured(self, tmp_path: Path) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "sova" / "mod.py").write_text("x\n", encoding="utf-8")
        (tmp_path / "coverage.xml").write_text(_report(tmp_path, {"mod.py": {1: 1}}), encoding="utf-8")
        stamp = report_stamp(tmp_path)
        # A later targeted test run writes a partial report of its own.
        (tmp_path / "coverage.xml").write_text(_report(tmp_path, {"mod.py": {1: 0}, "other.py": {1: 1}}), "utf-8")

        result = measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD, expected_stamp=stamp)

        assert result.state == CoverageState.REPLACED
        assert "rewritten after the pipeline's check run" in result.summary()
        assert measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD, expected_stamp=report_stamp(tmp_path)).total == 1

    def test_a_share_just_below_the_threshold_never_prints_as_equal_to_it(self) -> None:
        result = NewCodeCoverage(CoverageState.BELOW, _THRESHOLD, covered=7996, total=10000)

        assert result.summary().startswith("new-code coverage 79.9% < 80.0%")

    def test_conditions_count_like_sonarcloud(self, tmp_path: Path) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "sova" / "mod.py").write_text("x\n", encoding="utf-8")
        report = _report(tmp_path, {"mod.py": {1: 1}}).replace(
            '<line number="1" hits="1"/>', '<line number="1" hits="1" branch="true" condition-coverage="50% (1/2)"/>'
        )
        (tmp_path / "coverage.xml").write_text(report, encoding="utf-8")

        result = measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD)

        assert (result.covered, result.total, result.gaps[0].partial) == (2, 3, (1,))

    @pytest.mark.parametrize(
        ("content", "state"),
        [
            (None, CoverageState.NO_REPORT),
            (b"", CoverageState.UNREADABLE),
            (b"<coverage", CoverageState.UNREADABLE),
            (b"\xff\xfe<coverage/>", CoverageState.UNREADABLE),
            (b"<html/>", CoverageState.UNREADABLE),
        ],
    )
    def test_an_unusable_report_is_a_state_of_its_own(
        self, tmp_path: Path, content: bytes | None, state: CoverageState
    ) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "sova" / "mod.py").write_text("x\n", encoding="utf-8")
        if content is not None:
            (tmp_path / "coverage.xml").write_bytes(content)

        result = measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD)

        assert (result.state, result.share) == (state, None)

    def test_a_report_older_than_a_changed_file_is_stale(self, tmp_path: Path) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "sova" / "mod.py").write_text("x\n", encoding="utf-8")
        old = int((time.time() - 3600) * 1000)
        (tmp_path / "coverage.xml").write_text(_report(tmp_path, {"mod.py": {1: 1}}, timestamp_ms=old), "utf-8")

        result = measure(tmp_path, {"sova/mod.py": {1}}, _THRESHOLD)

        assert result.state == CoverageState.STALE
        assert "sova/mod.py" in result.detail

    @pytest.mark.parametrize("added", [{}, {"docs/a.md": {1}}, {"tests/test_a.py": {1}}])
    def test_nothing_to_cover_needs_no_measured_line(self, tmp_path: Path, added: dict[str, set[int]]) -> None:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_a.py").write_text("x\n", encoding="utf-8")
        (tmp_path / "coverage.xml").write_text(_report(tmp_path, {}), encoding="utf-8")

        assert measure(tmp_path, added, _THRESHOLD).state == CoverageState.NOTHING_TO_COVER

    def test_a_source_outside_the_checkout_maps_by_its_directory_name(self, tmp_path: Path) -> None:
        parsed = parse_cobertura(_report(tmp_path, {"core/x.py": {1: 1}}, source="/elsewhere/sova"), tmp_path)

        assert parsed is not None
        assert list(parsed[0]) == ["sova/core/x.py"]

    def test_with_two_sources_a_file_maps_under_the_one_it_exists_in(self, tmp_path: Path) -> None:
        (tmp_path / "sova").mkdir()
        (tmp_path / "tools").mkdir()
        (tmp_path / "tools" / "run.py").write_text("X = 1\n", encoding="utf-8")
        report = (
            f'<coverage timestamp="1"><sources><source>{tmp_path / "sova"}</source><source>{tmp_path / "tools"}'
            '</source></sources><packages><package><classes><class name="run.py" filename="run.py"><lines>'
            '<line number="1" hits="1"/></lines></class></classes></package></packages></coverage>'
        )

        parsed = parse_cobertura(report, tmp_path)

        assert parsed is not None
        assert list(parsed[0]) == ["tools/run.py"]


class TestReporting:
    def test_gaps_render_as_line_ranges_capped_at_the_limit(self) -> None:
        gaps = (FileGap("sova/a.py", (1, 2, 3, 7), (9,)), FileGap("sova/b.py", (4,)))
        result = NewCodeCoverage(CoverageState.BELOW, _THRESHOLD, 1, 7, gaps)

        assert format_gaps(result) == "- sova/a.py: not run: 1-3, 7; branch not taken: 9\n- sova/b.py: not run: 4"
        assert format_gaps(result, limit=1).splitlines()[1:] == ["- ... and 1 more file(s)"]

    @pytest.mark.parametrize(
        ("state", "detail", "text"),
        [
            (CoverageState.NO_REPORT, "", "no coverage.xml to read; new-code coverage not checked"),
            (CoverageState.STALE, "changed after it: sova/a.py", "predates the latest edits"),
            (CoverageState.DIFF_FAILED, "", "could not list the added lines"),
            (CoverageState.UNVERIFIED, "develop reused a recorded check pass", "did not come from the pipeline"),
        ],
    )
    def test_a_state_without_a_figure_says_why(self, state: CoverageState, detail: str, text: str) -> None:
        summary = NewCodeCoverage(state, _THRESHOLD, detail=detail).summary()

        assert text in summary
        assert "%" not in summary
        assert summary.endswith(f"({detail})") if detail else "(" not in summary
