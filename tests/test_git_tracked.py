"""The committed-tree reads against a real repository: what they answer from, refuse, hide and cut."""

from __future__ import annotations

import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from sova.git import tracked
from sova.git.tracked import (
    TrackedResult,
    TrackedStatus,
    list_tracked_files,
    read_tracked_file,
    search_tracked_files,
)
from sova.llm.egress import scan_and_redact
from tests.conftest import InvariantRepo

_PASSWORD = "hunter" + "22"
_KEY_BODY = "MIIEpAIBAAKCAQEA" + "x7Qz"
_BIG = "find_me in a big file\n" + "x" * tracked.MAX_FILE_BYTES
_ODD_NAME = "src/sp ace\nné.txt"


def _redact(text: str) -> str:
    return scan_and_redact(text, keep_lines=True).redacted_text


async def _list(root: Path, path: str) -> TrackedResult:
    return await list_tracked_files(root, path)


async def _search(root: Path, path: str) -> TrackedResult:
    return await search_tracked_files(root, "find_me", redact=_redact, path=path)


async def _read(root: Path, path: str) -> TrackedResult:
    return await read_tracked_file(root, path, redact=_redact)


_TOOLS = pytest.mark.parametrize("tool", [_list, _search, _read])
_Tool = Callable[[Path, str], Awaitable[TrackedResult]]


def _hits(result: TrackedResult) -> list[tuple[str, int]]:
    assert result.status is TrackedStatus.OK, result.message
    return [(match["path"], match["line"]) for match in result.data["matches"]]


def _history(repo: InvariantRepo) -> None:
    repo.write("src/app.py", "import os\n\ndef find_me(value):\n    return value\n")
    (repo.dir / "src" / "app.py").chmod(0o755)
    repo.write("src/config.py", f'NAME = "x"\npassword = "{_PASSWORD}"\nfind_me = a.c[0]\n')
    repo.write(
        "src/key.txt",
        f"before\n-----BEGIN RSA PRIVATE KEY-----\n{_KEY_BODY}\nabc\n-----END RSA PRIVATE KEY-----\nafter_key\n",
    )
    repo.write(_ODD_NAME, "find_me too\n")
    repo.write("deploy/.env", "API=find_me\n")
    repo.write("data/generated.lock", "find_me in a lock file\n")
    repo.write("data/big.txt", _BIG)
    repo.write("data/empty.txt", "")
    (repo.dir / "data" / "latin.txt").write_bytes(b'caf\xe9 find_me\npassword = "' + _PASSWORD.encode() + b'"\n')
    (repo.dir / "data" / "blob.bin").write_bytes(b"\0find_me\n")
    repo.write(".gitattributes", "*.lock -diff\n")
    (repo.dir / "link").symlink_to("src")
    (repo.dir / "outside").symlink_to("/etc")
    repo.git("add", "-A")
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{repo.git('rev-parse', 'HEAD')},vendor/mod")
    repo.git("commit", "-q", "-m", "feat(docs): add files")


@pytest.fixture
def repo(tmp_path: Path, invariant_history: Callable[..., InvariantRepo]) -> InvariantRepo:
    return invariant_history(tmp_path, _history)


class TestOnlyTheCommitAnswers:
    @_TOOLS
    @pytest.mark.parametrize(
        "path", [".env", ".claude/sova.db", "staged.py", ".git/config", "missing.py", "src/app.py/x"]
    )
    async def test_a_path_that_is_not_committed_is_not_found(self, repo: InvariantRepo, tool: _Tool, path: str) -> None:
        repo.write(".env", "find_me=1\n")
        repo.write(".claude/sova.db", "find_me\n")
        repo.write("staged.py", "find_me\n")
        repo.git("add", "-f", "staged.py")

        result = await tool(repo.dir, path)

        # The same words whether or not the file is on disk, so an answer is no hint that it exists.
        assert result == TrackedResult(
            TrackedStatus.NOT_FOUND, f"{path!r} is not a committed file or directory of this project"
        )

    async def test_uncommitted_changes_are_invisible(self, repo: InvariantRepo) -> None:
        repo.write("src/app.py", "edited_only_on_disk\n")
        repo.git("add", "src/app.py")
        repo.write("new.py", "edited_only_on_disk\n")

        read = await _read(repo.dir, "src/app.py")
        found = await search_tracked_files(repo.dir, "edited_only_on_disk", redact=_redact)
        listed = await list_tracked_files(repo.dir)

        assert read.data["lines"] == ["1: import os", "2: ", "3: def find_me(value):", "4:     return value"]
        assert read.commit == repo.git("rev-parse", "HEAD")[:12]
        assert _hits(found) == []
        assert "new.py" not in listed.data["entries"]

    async def test_an_inherited_git_dir_does_not_redirect_a_call(
        self, repo: InvariantRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = tmp_path / "elsewhere"
        subprocess.run(["git", "init", "-q", str(other)], check=True, env=repo.env)
        monkeypatch.setenv("GIT_DIR", str(other / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(other))

        assert (await _read(repo.dir, "README.md")).data["lines"] == ["1: # project"]

    async def test_a_project_in_a_subdirectory_is_confined_to_it(self, repo: InvariantRepo) -> None:
        root = repo.dir / "src"

        assert (await list_tracked_files(root)).data["entries"] == [
            "app.py",
            "config.py",
            "key.txt",
            _ODD_NAME.removeprefix("src/"),
        ]
        assert _hits(await _search(root, "")) == [
            ("app.py", 3),
            ("config.py", 3),
            (_ODD_NAME.removeprefix("src/"), 1),
        ]
        assert (await _read(root, "app.py")).data["total_lines"] == 4
        # ":/" is git's own way out of a subdirectory.
        for path in ("README.md", ":/README.md", "src/app.py"):
            assert (await _read(root, path)).status is TrackedStatus.NOT_FOUND


class TestRefusals:
    @_TOOLS
    @pytest.mark.parametrize(
        "path",
        [
            "/etc/passwd",
            "../work/README.md",
            "src/../../x",
            "src\\app.py",
            "README.md\0",
            "\ud800",
            "x" * (tracked.MAX_PATH_BYTES + 1),
        ],
        ids=["absolute", "parent", "inner parent", "backslash", "nul", "surrogate", "too long"],
    )
    async def test_an_unsafe_path_is_refused_before_git_runs(
        self, repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch, tool: _Tool, path: str
    ) -> None:
        async def no_git(*args: str, **_kwargs: object) -> None:
            raise AssertionError(f"git ran: {args}")

        monkeypatch.setattr(tracked, "run", no_git)

        assert (await tool(repo.dir, path)).status is TrackedStatus.REFUSED

    @_TOOLS
    @pytest.mark.parametrize(
        ("path", "reason"),
        [
            ("deploy/.env", "marks a secret"),
            ("link", "'link' is a symlink"),
            ("link/app.py", "'link' is a symlink"),
            ("outside/passwd", "'outside' is a symlink"),
            ("vendor/mod", "'vendor/mod' is a symlink or a submodule"),
            ("vendor/mod/x.py", "'vendor/mod' is a symlink or a submodule"),
        ],
    )
    async def test_a_committed_secret_file_or_link_is_refused(
        self, repo: InvariantRepo, tool: _Tool, path: str, reason: str
    ) -> None:
        result = await tool(repo.dir, path)

        assert result.status is TrackedStatus.REFUSED
        assert reason in result.message
        assert result.data == {}

    @pytest.mark.parametrize(
        ("path", "lines", "reason"),
        [
            ("", {}, "path of the file"),
            ("src", {}, "is a directory"),
            ("data/blob.bin", {}, "is binary"),
            ("data/big.txt", {}, "over 1 MB"),
            ("src/app.py", {"start_line": 0}, "count from 1"),
            ("src/app.py", {"start_line": 3, "end_line": 2}, "before the start line"),
            ("src/app.py", {"start_line": 5}, "has only 4 lines"),
        ],
    )
    async def test_an_unreadable_file_or_range_says_why(
        self, repo: InvariantRepo, path: str, lines: dict[str, int], reason: str
    ) -> None:
        result = await read_tracked_file(repo.dir, path, redact=_redact, **lines)

        assert result.status is TrackedStatus.REFUSED
        assert reason in result.message

    @pytest.mark.parametrize("text", ["", "import os\nfind_me", "a\0b", "\ud800", "x" * (tracked.MAX_QUERY_CHARS + 1)])
    async def test_an_unusable_search_text_is_refused(self, repo: InvariantRepo, text: str) -> None:
        assert (await search_tracked_files(repo.dir, text, redact=_redact)).status is TrackedStatus.REFUSED


class TestListing:
    async def test_every_plain_file_is_listed_and_the_rest_is_counted(self, repo: InvariantRepo) -> None:
        result = await list_tracked_files(repo.dir)

        assert result.data["entries"] == [
            ".gitattributes",
            "README.md",
            "data/big.txt",
            "data/blob.bin",
            "data/empty.txt",
            "data/generated.lock",
            "data/latin.txt",
            "src/app.py",
            "src/config.py",
            "src/key.txt",
            _ODD_NAME,
        ]
        assert not result.truncated
        assert "secrets or local state: 1." in result.message
        assert "Symlinks and submodules left out: 3." in result.message

    @pytest.mark.parametrize("path", ["src", "./src/", "src//"])
    async def test_a_path_narrows_the_listing(self, repo: InvariantRepo, path: str) -> None:
        result = await list_tracked_files(repo.dir, path)

        assert result.data["path"] == "src"
        assert result.data["entries"] == ["src/app.py", "src/config.py", "src/key.txt", _ODD_NAME]

    async def test_too_many_files_become_one_directory_level(
        self, repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tracked, "MAX_LISTED_ENTRIES", 4)

        root = await list_tracked_files(repo.dir)
        data = await list_tracked_files(repo.dir, "data")

        assert (root.truncated, root.data["entries"]) == (True, [".gitattributes", "README.md", "data/", "src/"])
        assert "11 files are too many to list" in root.message
        assert "cut too" not in root.message
        assert (data.truncated, len(data.data["entries"])) == (True, 4)
        assert "cut too, at 4 of 5 names; continue with start_after 'data/generated.lock'" in data.message

        rest = await list_tracked_files(repo.dir, "data", start_after="data/generated.lock")

        assert (rest.truncated, rest.data["entries"]) == (True, ["data/latin.txt"])
        assert "cut too" not in rest.message
        # The path the result repeats counts against its size as JSON writes it.
        names = ["x" * 100] * 1000
        assert len(tracked._fit(names, "\x01" * 800)) < len(tracked._fit(names, ""))


class TestSearch:
    async def test_every_line_that_shows_the_text_is_found(self, repo: InvariantRepo) -> None:
        result = await _search(repo.dir, "")

        # Not deploy/.env (withheld), the binary and the big file; .gitattributes hides nothing.
        assert _hits(result) == [
            ("data/generated.lock", 1),
            ("data/latin.txt", 1),
            ("src/app.py", 3),
            ("src/config.py", 3),
            (_ODD_NAME, 1),
        ]
        assert [match["text"] for match in result.data["matches"][1:3]] == ["caf\ufffd find_me", "def find_me(value):"]
        assert "Files over 1 MB, not searched: 1." in result.message
        assert not result.truncated

    @pytest.mark.parametrize(
        ("text", "path", "hits"),
        [
            ("find_me", "src/app.py", [("src/app.py", 3)]),
            ("a.c[0", "", [("src/config.py", 3)]),
            (".*", "", []),
            ("FIND_ME", "", []),
            ("--help", "", []),
            ("-e", "", []),
        ],
        ids=["path", "literal", "pattern", "case", "option", "short option"],
    )
    async def test_the_text_is_literal_and_never_an_option(
        self, repo: InvariantRepo, text: str, path: str, hits: list[tuple[str, int]]
    ) -> None:
        assert _hits(await search_tracked_files(repo.dir, text, redact=_redact, path=path)) == hits

    @_TOOLS
    @pytest.mark.parametrize("path", [":(glob)**", ":/src", "*.md", "--help"])
    async def test_a_path_is_never_a_pattern_or_an_option(self, repo: InvariantRepo, tool: _Tool, path: str) -> None:
        assert (await tool(repo.dir, path)).status is TrackedStatus.NOT_FOUND

    async def test_the_repositorys_grep_settings_change_nothing(self, repo: InvariantRepo) -> None:
        before = await _search(repo.dir / "src", "")
        for key, value in {
            "color.grep": "always",
            "grep.fullName": "false",
            "grep.patternType": "perl",
            "submodule.recurse": "true",
        }.items():
            repo.git("config", key, value)

        assert await _search(repo.dir / "src", "") == before

    @pytest.mark.parametrize(
        # data/blob.bin is read first: a file that turns out to be binary counts towards what a search reads.
        ("limit", "value"),
        [("MAX_SEARCH_FILES", 2), ("MAX_SEARCH_BYTES", 40), ("MAX_SEARCH_MATCHES", 1)],
    )
    async def test_a_broad_search_stops_and_says_so(
        self, repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch, limit: str, value: int
    ) -> None:
        monkeypatch.setattr(tracked, limit, value)

        result = await _search(repo.dir, "")

        assert _hits(result) == [("data/generated.lock", 1)]
        assert result.truncated
        assert "give a narrower path" in result.message


class TestRedaction:
    @pytest.mark.parametrize("part", [_PASSWORD, _PASSWORD[:4], _KEY_BODY, _KEY_BODY[4:9]])
    async def test_a_search_for_part_of_a_secret_looks_like_no_match(self, repo: InvariantRepo, part: str) -> None:
        absent = await search_tracked_files(repo.dir, "text that is not there", redact=_redact)

        assert _hits(absent) == []
        assert await search_tracked_files(repo.dir, part, redact=_redact) == absent

    @pytest.mark.parametrize(
        ("path", "first"), [("src/config.py", '1: NAME = "x"'), ("data/latin.txt", "1: caf\ufffd find_me")]
    )
    async def test_a_secret_value_is_replaced_in_the_line_read(
        self, repo: InvariantRepo, path: str, first: str
    ) -> None:
        lines = (await _read(repo.dir, path)).data["lines"]

        assert _PASSWORD not in "".join(lines)
        assert lines[0] == first
        assert lines[1].startswith("2: [REDACTED:password]")

    async def test_a_range_inside_a_key_shows_none_of_it_and_later_lines_keep_their_number(
        self, repo: InvariantRepo
    ) -> None:
        inside = await read_tracked_file(repo.dir, "src/key.txt", redact=_redact, start_line=3, end_line=9)
        after = await search_tracked_files(repo.dir, "after_key", redact=_redact)

        assert inside.data["lines"] == ["3: ", "4: ", "5: ", "6: after_key"]
        assert (inside.data["end_line"], inside.data["total_lines"], inside.truncated) == (6, 6, False)
        assert _hits(after) == [("src/key.txt", 6)]

        # A redacted value that ends an unterminated last line leaves that line in place.
        repo.write("tail.txt", f"password:\n  {_PASSWORD}")
        repo.commit("feat(docs): add an unterminated file")
        assert (await _read(repo.dir, "tail.txt")).data["total_lines"] == 2

    async def test_a_redactor_that_loses_lines_is_an_error_not_a_wrong_line_number(self, repo: InvariantRepo) -> None:
        with pytest.raises(ValueError, match="number of lines"):
            await read_tracked_file(repo.dir, "src/key.txt", redact=lambda text: text.replace("\n", ""))


class TestReadLimits:
    @pytest.fixture
    def long_files(self, repo: InvariantRepo) -> InvariantRepo:
        repo.write("many.txt", "".join(f"row {n}\n" for n in range(1, 1001)))
        repo.write("wide.txt", "\n".join("é" * 400 for _ in range(300)))
        repo.write("minified.js", "a" * 3000 + "needle" + "b" * 3000 + "\r\n")
        repo.write("line_end.js", "a" * 990 + "needle\n")
        repo.commit("feat(docs): add long files")
        return repo

    @pytest.mark.parametrize(
        ("lines", "shown", "note"),
        [
            ({}, (1, 400), "Cut after line 400; continue with start line 401."),
            ({"start_line": 401, "end_line": 900}, (401, 800), "Cut after line 800"),
            ({"start_line": 990}, (990, 1000), ""),
            ({"start_line": 5, "end_line": 6}, (5, 6), ""),
        ],
    )
    async def test_a_read_is_cut_at_the_line_limit(
        self, long_files: InvariantRepo, lines: dict[str, int], shown: tuple[int, int], note: str
    ) -> None:
        result = await read_tracked_file(long_files.dir, "many.txt", redact=_redact, **lines)

        assert result.data["start_line"] == shown[0]
        assert result.data["end_line"] == shown[1]
        assert result.data["lines"] == [f"{n}: row {n}" for n in range(shown[0], shown[1] + 1)]
        assert result.truncated is bool(note)
        assert result.message.startswith(note)

    async def test_a_result_is_cut_at_the_byte_limit(self, long_files: InvariantRepo) -> None:
        read = await _read(long_files.dir, "wide.txt")
        found = await search_tracked_files(long_files.dir, "é" * 10, redact=_redact)

        for items, result in ((read.data["lines"], read), (found.data["matches"], found)):
            assert result.truncated
            assert 25 < len(items) < 100
            assert len(str(items).encode()) <= tracked.MAX_RESULT_BYTES
        assert f"continue with start line {len(read.data['lines']) + 1}" in read.message

    @pytest.mark.parametrize(
        ("path", "around"),
        [("minified.js", "[...]needle" + "b" * 494 + "[...]"), ("line_end.js", "[...]" + "a" * 494 + "needle")],
        ids=["middle", "end"],
    )
    async def test_a_long_line_is_cut_around_the_match(self, long_files: InvariantRepo, path: str, around: str) -> None:
        read = await _read(long_files.dir, path)
        found = await search_tracked_files(long_files.dir, "needle", redact=_redact, path=path)

        assert read.data["lines"] == ["1: " + "a" * 500 + "[...]"]
        assert [match["text"] for match in found.data["matches"]] == [around]
        for result in (read, found):
            assert result.truncated
            assert "Lines over 500 characters are cut" in result.message

    async def test_an_empty_file_has_no_lines(self, repo: InvariantRepo) -> None:
        result = await _read(repo.dir, "data/empty.txt")

        assert result.status is TrackedStatus.OK
        assert (result.data["lines"], result.data["total_lines"], result.truncated) == ([], 0, False)


class TestFailures:
    """No failure may look like a project without the file or the text."""

    @_TOOLS
    async def test_a_directory_without_a_commit_says_so(
        self, invariant_repo: InvariantRepo, tmp_path: Path, tool: _Tool
    ) -> None:
        plain = tmp_path / "plain"
        unborn = tmp_path / "unborn"
        plain.mkdir()
        subprocess.run(["git", "init", "-q", str(unborn)], check=True, env=invariant_repo.env)

        for root in (plain, unborn):
            assert (await tool(root, "x")).status is TrackedStatus.NO_COMMIT

    @_TOOLS
    async def test_a_broken_repository_or_missing_directory_is_a_git_failure(self, tmp_path: Path, tool: _Tool) -> None:
        broken = tmp_path / "broken"
        broken.mkdir()
        (broken / ".git").write_text("gitdir: /nonexistent\n", encoding="utf-8")

        for root in (broken, tmp_path / "missing"):
            assert (await tool(root, "x")).status is TrackedStatus.GIT_FAILED

    @_TOOLS
    async def test_a_damaged_branch_ref_is_a_git_failure(self, repo: InvariantRepo, tool: _Tool) -> None:
        ref = repo.git("symbolic-ref", "HEAD")
        (repo.dir / ".git" / ref).write_text("", encoding="utf-8")

        assert (await tool(repo.dir, "src/app.py")).status is TrackedStatus.GIT_FAILED

    async def test_a_partial_clone_never_fetches_a_missing_file(self, repo: InvariantRepo, tmp_path: Path) -> None:
        oid = repo.git("rev-parse", "HEAD:src/app.py")
        repo.git("config", "uploadpack.allowFilter", "true")
        clone = tmp_path / "clone"
        options = ["--filter=blob:none", "--no-checkout", "-q"]
        subprocess.run(["git", "clone", *options, repo.dir.as_uri(), str(clone)], check=True, env=repo.env)

        result = await _read(clone, "src/app.py")

        assert result.status is TrackedStatus.GIT_FAILED
        offline = {**repo.env, "GIT_NO_LAZY_FETCH": "1"}
        assert subprocess.run(["git", "cat-file", "-e", oid], cwd=clone, env=offline).returncode != 0

    @pytest.mark.parametrize(
        ("tool", "revision"),
        [(_search, "HEAD:src/app.py"), (_read, "HEAD:src/app.py"), (_list, "HEAD"), (_search, "HEAD"), (_read, "HEAD")],
    )
    async def test_an_object_git_cannot_read_is_a_git_failure(
        self, repo: InvariantRepo, tool: _Tool, revision: str
    ) -> None:
        oid = repo.git("rev-parse", revision)
        (repo.dir / ".git" / "objects" / oid[:2] / oid[2:]).unlink()

        assert (await tool(repo.dir, "src/app.py")).status is TrackedStatus.GIT_FAILED

    @_TOOLS
    async def test_a_call_past_its_deadline_is_a_git_failure(
        self, repo: InvariantRepo, monkeypatch: pytest.MonkeyPatch, tool: _Tool
    ) -> None:
        monkeypatch.setattr(tracked, "DEADLINE_S", 0.001)

        result = await tool(repo.dir, "src/app.py")

        assert result.status is TrackedStatus.GIT_FAILED
        assert "Not finished within" in result.message
