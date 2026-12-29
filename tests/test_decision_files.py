"""The reader of the prompt files `/decisions` writes (#1799): which files count, what a card gets, what is logged."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from sova.commands.catalog import get_canonical_dir
from sova.dashboard.services import decision_files
from sova.dashboard.services.decision_files import load_decisions, read_decisions
from sova.utils.shell import ShellResult

FOLDER = Path(".claude") / "agent-control" / "decisions"


@pytest.fixture(autouse=True)
def _forget_warnings() -> Iterator[None]:
    decision_files.reset_warnings()
    yield
    decision_files.reset_warnings()


def _text(ref: str = '"1717"', question: str = '"Which one?"', checked: str = "2026-12-27, PR head bb83e953") -> str:
    return f"---\nref: {ref}\nquestion: {question}\nchecked: {checked}\n---\nWhere the question came from.\n"


def _warnings(logs: list[MutableMapping[str, Any]]) -> list[tuple[str, str]]:
    return [(log["event"], Path(log["path"]).name) for log in logs if log["log_level"] == "warning"]


def _write(root: Path, name: str, content: str | bytes | None = None) -> Path:
    path = root / FOLDER / name
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _text() if content is None else content
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def _files(root: Path, issue: int | None = None, pr: int | None = None) -> list[str]:
    index = read_decisions(root)
    assert index is not None
    return [decision["file"] for decision in index.for_card(issue, pr)]


class TestCards:
    def test_a_file_gives_its_card_the_question_the_date_and_the_line_to_copy(self, tmp_path: Path) -> None:
        _write(tmp_path, "1717-answer-findings.md")

        index = read_decisions(tmp_path)

        assert index is not None
        assert index.for_card(1717, None) == [
            {
                "file": "1717-answer-findings.md",
                "question": "Which one?",
                "checked": "2026-12-27, PR head bb83e953",
                "copy": "Read .claude/agent-control/decisions/1717-answer-findings.md and start from there.",
                "open_in": "",
            }
        ]
        assert index.for_card(1718, 1717) == [], "a bare number is an issue, never a PR"

    def test_a_ref_naming_an_issue_and_a_pr_reaches_each_card_and_one_card_of_both_once(self, tmp_path: Path) -> None:
        _write(tmp_path, "1717-1793-x.md", _text(ref='"1717, 1718 ,pr:1793"'))

        assert _files(tmp_path, issue=1717) == _files(tmp_path, issue=1718) == ["1717-1793-x.md"]
        assert _files(tmp_path, pr=1793) == ["1717-1793-x.md"], "a card of a PR with no issue"
        assert _files(tmp_path, issue=1793) == []
        assert _files(tmp_path, issue=1717, pr=1793) == ["1717-1793-x.md"]

    def test_several_files_on_one_card_are_ordered_by_name(self, tmp_path: Path) -> None:
        _write(tmp_path, "7-b.md", _text(ref="7"))
        _write(tmp_path, "7-a.md", _text(ref="pr:70"))

        assert _files(tmp_path, issue=7, pr=70) == ["7-a.md", "7-b.md"]

    @pytest.mark.parametrize(
        ("written", "shown"),
        [
            pytest.param('"Keep #12: or drop it?"', "Keep #12: or drop it?", id="quoted-hash-and-colon"),
            pytest.param('"Keep \\"strict\\" mode?"', 'Keep "strict" mode?', id="escaped-quotes"),
            pytest.param('"One\\ntwo  three?"', "One two three?", id="newline"),
            pytest.param("'It''s fine?'", "It's fine?", id="single-quoted"),
            pytest.param("Plain?", "Plain?", id="unquoted"),
            pytest.param('"Broken \\q escape?"', "Broken \\q escape?", id="invalid-escape"),
            pytest.param('"' + "q" * 300 + '"', "q" * 300, id="at-the-cap"),
            pytest.param('"' + "q" * 301 + '"', "q" * 297 + "...", id="over-the-cap"),
        ],
    )
    def test_the_question_loses_its_quotes_and_is_capped(self, tmp_path: Path, written: str, shown: str) -> None:
        _write(tmp_path, "1-x.md", _text(ref="1", question=written))

        index = read_decisions(tmp_path)

        assert index is not None
        assert [decision["question"] for decision in index.for_card(1, None)] == [shown]

    def test_the_checked_value_is_capped(self, tmp_path: Path) -> None:
        _write(tmp_path, "1-x.md", _text(ref="1", checked="c" * 80))

        index = read_decisions(tmp_path)

        assert index is not None
        assert index.for_card(1, None)[0]["checked"] == "c" * 57 + "..."

    def test_an_oversized_body_does_not_hide_the_decision(self, tmp_path: Path) -> None:
        head = _text(ref="1").encode()
        # The two-byte character sits across the read limit, so its cut must not read as broken UTF-8.
        body = b"a" * (decision_files._READ_BYTES - len(head) - 1) + "é".encode() + b"b" * 10
        _write(tmp_path, "1-x.md", head + body)

        assert _files(tmp_path, issue=1) == ["1-x.md"]


class TestSkippedFiles:
    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("No frontmatter at all.\n", id="no-frontmatter"),
            pytest.param('---\nref: 1\nquestion: "Q?"\nchecked: today\nThe body.\n', id="unterminated"),
            pytest.param(_text().encode() + b"\xff\xfe", id="not-utf-8"),
            pytest.param("", id="empty"),
            pytest.param(_text(ref=""), id="empty-ref"),
            pytest.param(_text(ref="1, nope"), id="one-invalid-ref"),
            pytest.param(_text(ref="1,"), id="trailing-comma"),
            pytest.param(_text(ref="PR:1"), id="upper-case-pr"),
            pytest.param(_text(ref="9" * 5000), id="absurd-number"),
            pytest.param(_text(ref="\u0661"), id="non-ascii-digit"),
            pytest.param(_text(question='""'), id="empty-question"),
            pytest.param('---\nref: 1\nquestion: "Q?"\n---\n', id="no-checked"),
            pytest.param(_text(question='"Keep \\ud83d?"'), id="lone-surrogate-in-question"),
            pytest.param(_text(checked='"today \\ud83d"'), id="lone-surrogate-in-checked"),
        ],
    )
    def test_a_broken_file_is_logged_once_and_the_others_load(self, tmp_path: Path, content: str | bytes) -> None:
        broken = _write(tmp_path, "1-broken.md", content)
        _write(tmp_path, "1-good.md", _text(ref="1"))

        with capture_logs() as logs:
            assert _files(tmp_path, issue=1) == _files(tmp_path, issue=1) == ["1-good.md"]
        assert _warnings(logs) == [("decisions.file_skipped", "1-broken.md")]

        os.utime(broken, ns=(1, 1))
        with capture_logs() as logs:
            _files(tmp_path, issue=1)
        assert len(_warnings(logs)) == 1, "a file edited since is reported again"

    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            ("1-Upper.md", "single hyphens"),
            ("1_x.md", "single hyphens"),
            ("1 x.md", "single hyphens"),
            ("-x.md", "single hyphens"),
            ("1--x.md", "single hyphens"),
            ("1-x`id`.md", "single hyphens"),
            ("1-é.md", "single hyphens"),
            ("a" * 118 + ".md", "longer than 120 characters"),
        ],
    )
    def test_a_name_outside_the_format_is_never_offered(self, tmp_path: Path, name: str, reason: str) -> None:
        _write(tmp_path, name, _text(ref="1"))

        with capture_logs() as logs:
            assert _files(tmp_path, issue=1) == []
        assert _warnings(logs) == [("decisions.file_skipped", name)]
        assert reason in logs[0]["reason"]

    def test_the_longest_allowed_name_is_offered(self, tmp_path: Path) -> None:
        _write(tmp_path, "a" * 117 + ".md", _text(ref="1"))

        assert _files(tmp_path, issue=1) == ["a" * 117 + ".md"]

    def test_a_symlink_and_a_directory_are_skipped(self, tmp_path: Path) -> None:
        target = tmp_path / "elsewhere.md"
        target.write_text(_text(ref="1"), encoding="utf-8")
        folder = tmp_path / FOLDER
        (folder / "1-folder.md").mkdir(parents=True)
        (folder / "1-link.md").symlink_to(target)

        assert _files(tmp_path, issue=1) == []

    def test_a_file_deleted_between_listing_and_reading_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, "1-good.md", _text(ref="1"))
        _write(tmp_path, "1-gone.md", _text(ref="1"))
        read_head = decision_files._read_head

        def deleting(path: Path) -> str:
            if path.name == "1-gone.md":
                path.unlink()
            return read_head(path)

        monkeypatch.setattr(decision_files, "_read_head", deleting)
        with capture_logs() as logs:
            assert _files(tmp_path, issue=1) == ["1-good.md"]
        assert logs == []


class TestFolder:
    @pytest.mark.parametrize("prepared", ["nothing", "empty", "other-files"])
    def test_no_prompt_files_is_an_empty_answer_with_no_log(self, tmp_path: Path, prepared: str) -> None:
        if prepared != "nothing":
            (tmp_path / FOLDER).mkdir(parents=True)
        if prepared == "other-files":
            (tmp_path / FOLDER / "Notes.txt").write_text("x", encoding="utf-8")

        with capture_logs() as logs:
            assert _files(tmp_path, issue=1) == []
        assert logs == []

    def test_a_folder_that_cannot_be_read_is_not_an_empty_one(self, tmp_path: Path) -> None:
        (tmp_path / FOLDER).parent.mkdir(parents=True)
        (tmp_path / FOLDER).write_text("a file where the folder belongs", encoding="utf-8")

        with capture_logs() as logs:
            assert read_decisions(tmp_path) is None
        assert [log["event"] for log in logs] == ["decisions.folder_unreadable"]

    @pytest.mark.skipif(os.geteuid() == 0, reason="root enters a folder without execute permission")
    def test_a_folder_that_lists_but_cannot_be_entered_is_not_an_empty_one(self, tmp_path: Path) -> None:
        folder = _write(tmp_path, "1-x.md", _text(ref="1")).parent
        folder.chmod(0o600)
        try:
            with capture_logs() as logs:
                assert read_decisions(tmp_path) is None
        finally:
            folder.chmod(0o700)
        assert [log["event"] for log in logs] == ["decisions.folder_unreadable"]

    async def test_a_linked_worktree_reads_the_primary_checkouts_folder(self, tmp_path: Path) -> None:
        primary, linked = _checkouts(tmp_path)
        _write(primary, "1-x.md", _text(ref="1"))

        # The line's path is relative, so only the worktree's card has to say where the session starts.
        for checkout, open_in in ((primary, ""), (linked, str(primary.resolve()))):
            index = await load_decisions(checkout)
            assert index is not None
            found = [(decision["file"], decision["open_in"]) for decision in index.for_card(1, None)]
            assert found == [("1-x.md", open_in)], checkout

    async def test_a_project_below_the_top_of_a_worktree_reads_its_primary_folder(self, tmp_path: Path) -> None:
        primary, linked = _checkouts(tmp_path)
        nested = Path("packages") / "app"
        (linked / nested).mkdir(parents=True)
        _write(primary / nested, "1-x.md", _text(ref="1"))

        index = await load_decisions(linked / nested)

        assert index is not None
        assert [decision["open_in"] for decision in index.for_card(1, None)] == [str(primary.resolve() / nested)]

    async def test_a_checkout_with_a_separate_git_dir_reads_its_own_folder(self, tmp_path: Path) -> None:
        checkout = tmp_path / "checkout"
        subprocess.run(
            ["git", "init", "-q", f"--separate-git-dir={tmp_path / 'store'}", str(checkout)],
            check=True,
            capture_output=True,
        )
        _write(checkout, "1-x.md", _text(ref="1"))

        index = await load_decisions(checkout)

        assert index is not None
        assert [(decision["file"], decision["open_in"]) for decision in index.for_card(1, None)] == [("1-x.md", "")]

    @pytest.mark.parametrize("layout", ["separate-git-dir", "bare"])
    async def test_a_worktree_with_no_primary_checkout_reads_its_own_folder(self, tmp_path: Path, layout: str) -> None:
        if layout == "bare":
            linked = _bare_worktree(tmp_path)
        else:
            _, linked = _checkouts(tmp_path, f"--separate-git-dir={tmp_path / 'store'}")

        with capture_logs() as logs:
            empty = await load_decisions(linked)
        assert empty is not None and empty.for_card(1, None) == [] and _warnings(logs) == []

        _write(linked, "1-x.md", _text(ref="1"))
        index = await load_decisions(linked)
        assert index is not None
        assert [(decision["file"], decision["open_in"]) for decision in index.for_card(1, None)] == [("1-x.md", "")]

    async def test_output_git_cannot_have_meant_is_unknown_and_warned_about_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")

        async def old_git(*args: str, **kwargs: object) -> ShellResult:
            return ShellResult(returncode=0, stdout="--path-format=absolute\n.git\n.git\n", stderr="")

        monkeypatch.setattr(decision_files, "run", old_git)
        with capture_logs() as logs:
            assert await load_decisions(tmp_path) is None
            assert await load_decisions(tmp_path) is None
        assert [log["log_level"] for log in logs] == ["warning", "debug"]

    def test_an_unreadable_folder_is_warned_about_again_only_after_it_was_read(self, tmp_path: Path) -> None:
        folder = tmp_path / FOLDER
        folder.parent.mkdir(parents=True)
        folder.write_text("x", encoding="utf-8")

        with capture_logs() as logs:
            assert read_decisions(tmp_path) is None
            assert read_decisions(tmp_path) is None
            folder.unlink()
            assert read_decisions(tmp_path) is not None
            folder.write_text("x", encoding="utf-8")
            assert read_decisions(tmp_path) is None
        assert [log["log_level"] for log in logs] == ["warning", "debug", "warning"]

    @pytest.mark.parametrize("git", ["missing", "failing"])
    async def test_a_worktree_whose_primary_checkout_is_unknown_is_not_an_empty_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git: str
    ) -> None:
        (tmp_path / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
        if git == "missing":
            monkeypatch.setenv("PATH", str(tmp_path))

        with capture_logs() as logs:
            assert await load_decisions(tmp_path) is None
        assert "decisions.checkout_lookup_failed" in [log["event"] for log in logs]


def _checkouts(tmp_path: Path, *init: str) -> tuple[Path, Path]:
    """A repository that ignores the runtime folder, as an installed project does, and a linked worktree of it."""
    primary, linked = tmp_path / "primary", tmp_path / "linked"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-C", str(primary)]
    primary.mkdir()
    for args in (
        ["init", "-q", *init],
        ["commit", "-q", "--allow-empty", "-m", "x"],
        ["worktree", "add", "-q", "../linked"],
    ):
        subprocess.run([*git, *args], check=True, capture_output=True)
    if not init:
        (primary / ".git" / "info" / "exclude").write_text("/.claude/agent-control/\n", encoding="utf-8")
    return primary, linked


def _bare_worktree(tmp_path: Path) -> Path:
    """A linked worktree of a bare clone."""
    primary, _ = _checkouts(tmp_path)
    bare, linked = tmp_path / "repo.git", tmp_path / "of-bare"
    for args in (
        ["clone", "-q", "--bare", str(primary), str(bare)],
        ["-C", str(bare), "worktree", "add", "-q", "--detach", str(linked)],
    ):
        subprocess.run(["git", *args], check=True, capture_output=True)
    return linked


class TestCommand:
    """What `/decisions` tells an agent to write and where, against the reader that has to find it."""

    _BODY = (get_canonical_dir() / "decisions.md").read_text(encoding="utf-8")

    def _block(self, language: str, marker: str) -> str:
        blocks = re.findall(rf"```{language}\n(.*?)```", self._BODY, re.DOTALL)
        [block] = [block for block in blocks if marker in block]
        return block

    def test_the_file_the_command_describes_reaches_both_cards_it_names(self, tmp_path: Path) -> None:
        _write(tmp_path, "42-57-expired-token.md", self._block("markdown", "ref:"))

        assert _files(tmp_path, issue=42) == _files(tmp_path, pr=57) == ["42-57-expired-token.md"]

    @pytest.mark.parametrize(
        ("jql_filter", "clause"),
        [
            ('component = "My Service" AND summary ~ "a\\\\b $HOME `id`"', " AND ({})"),
            ("", ""),
        ],
        ids=["quoted", "empty"],
    )
    def test_the_jira_block_passes_the_filter_as_configured(self, tmp_path: Path, jql_filter: str, clause: str) -> None:
        (tmp_path / "filter").write_text(f"{jql_filter}\n", encoding="utf-8")
        stubs = "sova() { cat filter; }\njira() { printf '%s\\n' \"$@\"; }\n"
        script = stubs + self._block("bash", "jira issue list").replace("<jira_project_key>", "PROJ")

        ran = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=True)

        labels = '("agent:interactive-recommended", "agent:ready")'
        query = f"project = PROJ AND statusCategory != Done AND labels in {labels}{clause.format(jql_filter)}"
        assert ran.stdout.splitlines() == ["issue", "list", "-q", query, "--plain", "--paginate", "0:100"]

    def test_the_folder_block_finds_the_primary_checkout_and_refuses_a_tracked_folder(self, tmp_path: Path) -> None:
        primary, linked = _checkouts(tmp_path)
        nested = primary / "packages" / "app"
        (nested / ".claude").mkdir(parents=True)
        (nested / ".claude" / "sova.db").touch()

        (linked / "packages" / "app" / ".claude").mkdir(parents=True)

        def run(cwd: Path) -> str:
            script = self._block("bash", "--git-common-dir")
            return subprocess.run(["bash", "-c", script], cwd=cwd, capture_output=True, text=True, check=True).stdout

        root = str(primary.resolve())
        assert run(primary) == run(linked) == f"{root}\n"
        assert run(nested) == f"NOT IGNORED: {nested.resolve()}\n", "its own folder, which nothing here ignores"
        (nested / ".claude" / "sova.db").unlink()
        assert run(nested) == f"NOT IGNORED: {nested.resolve()}\n", "a project with its database elsewhere"
        assert run(linked / "packages" / "app") == run(nested), "the same folder of the primary checkout"

        separate = tmp_path / "separate"
        subprocess.run(
            ["git", "init", "-q", f"--separate-git-dir={tmp_path / 'store'}", str(separate)],
            check=True,
            capture_output=True,
        )
        assert run(separate) == f"NOT IGNORED: {separate.resolve()}\n", "its own checkout, not the git dir's parent"

        (tmp_path / "bare").mkdir()
        of_bare = _bare_worktree(tmp_path / "bare")
        assert run(of_bare) == f"NOT IGNORED: {of_bare.resolve()}\n", "no primary checkout, so its own"
