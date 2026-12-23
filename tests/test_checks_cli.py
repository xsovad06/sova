"""Tests for `sova checks should-skip/record` (sova.cli.commands.checks).

CliRunner invokes these commands synchronously, and each command's own
implementation calls asyncio.run() internally, so these tests stay sync
(an async test here would already be inside a running loop, which
asyncio.run() rejects) and set up the fixture repo via subprocess directly.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.core.check_cache import PIPELINE_STAGE_ENV_KEY

runner = CliRunner()

CHECK_CMD = "make check"


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "file.txt").write_text("initial")
    subprocess.run(["git", "add", "file.txt"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=tmp_path, check=True, capture_output=True)


class TestShouldSkipCommand:
    def test_exit_1_when_no_marker(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1

    def test_exit_0_when_marker_matches(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 0

    def test_exit_1_outside_pipeline_even_with_marker(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])
        monkeypatch.delenv(PIPELINE_STAGE_ENV_KEY, raising=False)

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1


class TestRecordCommand:
    def test_passed_writes_marker(self, tmp_path: Path) -> None:
        _init_repo(tmp_path)

        result = runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert (tmp_path / ".claude" / "agent-control" / "check-state.json").is_file()

    def test_failed_writes_marker_that_cannot_be_skipped(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        runner.invoke(app, ["checks", "record", CHECK_CMD, "--failed", "--cwd", str(tmp_path)])
        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1


class TestUnexpectedFailureDegradesSafely:
    """Both subcommands sit in a chain a real check command depends on: a lookup
    failure must mean "run the check", and a bookkeeping failure must never turn
    a passing check into a failing one."""

    def test_should_skip_exits_1_when_the_lookup_raises(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        async def boom(*args, **kwargs):
            raise RuntimeError("git exploded")

        # checks.py imports should_skip inside the command body, so patch the source module.
        monkeypatch.setattr("sova.core.check_cache.should_skip", boom)

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert "cache lookup failed" in result.output

    def test_record_exits_0_when_recording_raises(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)

        async def boom(*args, **kwargs):
            raise RuntimeError("git exploded")

        # checks.py imports record_result inside the command body, so patch the source module.
        monkeypatch.setattr("sova.core.check_cache.record_result", boom)

        result = runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert "not recorded" in result.output


def _finding_lines(stdout: str) -> list[str]:
    """The finding lines, without the debug log lines the unconfigured test logger also prints to stdout."""
    return [line for line in stdout.splitlines() if line.startswith("mod.py:")]


class TestProseCommand:
    def _branch(self, tmp_path: Path, comment_lines: int) -> None:
        _init_repo(tmp_path)
        subprocess.run(["git", "checkout", "-q", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True)
        comments = "".join(f"# reason {i}\n" for i in range(comment_lines))
        (tmp_path / "mod.py").write_text(f"{comments}X = 1\n", encoding="utf-8")

    def _base(self, tmp_path: Path) -> str:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    def test_prints_one_line_per_finding_and_exits_1(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 7)

        result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert _finding_lines(result.stdout) == [
            "mod.py:1: [prose-comment-block] Shorten this 7-line comment block to at most 6 lines: "
            "say what the code cannot, not what it does."
        ]

    def test_exits_0_without_findings(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 6)

        result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert _finding_lines(result.stdout) == []

    @pytest.mark.parametrize("args", [["--base", "no-such-ref"], []])
    def test_a_usage_error_exits_2(self, tmp_path: Path, args: list[str]) -> None:
        self._branch(tmp_path, 7)

        result = runner.invoke(app, ["checks", "prose", *args, "--cwd", str(tmp_path)])

        assert result.exit_code == 2

    def test_outside_a_git_repository_exits_2(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["checks", "prose", "--base", "main", "--cwd", str(tmp_path)])

        assert result.exit_code == 2

    @pytest.mark.parametrize(
        ("target", "message"),
        [
            ("sova.core.new_code_coverage.merge_base", "no merge base between HEAD and"),
            ("sova.core.local_prose_rules.prose_findings", "git could not list the added lines"),
        ],
    )
    def test_prose_exits_2_when_git_cannot_answer(self, tmp_path: Path, target: str, message: str) -> None:
        self._branch(tmp_path, 7)

        with patch(target, AsyncMock(return_value=None)):
            result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 2
        assert message in result.output

    def test_prose_uses_the_default_limits_when_the_config_cannot_be_loaded(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 7)

        with patch("sova.config.loader.load_config", side_effect=ValueError("bad config")):
            result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert "Config not loaded (bad config); using the default limits." in result.output
        assert len(_finding_lines(result.stdout)) == 1
