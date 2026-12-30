"""Tests for sova.core.steps.commit_convention: shared commit/PR title validation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sova.config.models import DEFAULT_COMMIT_SCOPES, DEFAULT_COMMIT_TYPES
from sova.core.steps.commit_convention import (
    CI_PATHS,
    COMPANION_PATHS,
    DELETION_THRESHOLD,
    EXEMPT_PATTERNS,
    MAX_LINE_LENGTH,
    PROSE_DELETION_THRESHOLD,
    SCOPE_PATHS,
    apply_covering_scope,
    build_merge_subject,
    commit_line_problem,
    covering_scope,
    deletions_from_numstat,
    describe_scope_choice,
    format_type_scope,
    infer_type_from_paths,
    is_valid_commit_line,
    lowercase_first_letter,
    match_type_prefix,
    parse_scope_paths,
    resolve_default_type,
    runs_scope_guard,
    truncate_commit_line,
)

TYPES = frozenset({"feat", "fix", "refactor", "test", "docs", "chore", "ci"})
SCOPES = frozenset({"core", "dashboard", "cli"})


class TestScopelessProject:
    def test_format_type_scope_omits_an_empty_scope(self) -> None:
        assert format_type_scope("feat", "") == "feat"

    def test_prompt_rule_names_the_list_or_a_free_choice(self) -> None:
        assert describe_scope_choice(["api", "web"]) == "one of: api, web"
        assert "or omitted" in describe_scope_choice([])


class TestCommitLineProblem:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            pytest.param("feat(core): add widget", None, id="valid"),
            pytest.param("perf(core): speed it up", "unknown type 'perf'", id="unknown-type"),
            pytest.param("feat(perf): speed it up", "unknown scope 'perf'", id="unknown-scope"),
            pytest.param("ci(perf): add step", "unknown scope 'perf'", id="ci-unknown-scope"),
            pytest.param("feat: add widget", "missing scope", id="missing-scope"),
            pytest.param("feat(core,cli): add widget", "unknown scope 'core,cli'", id="multi-scope-matches-create-pr"),
            pytest.param("feat(core): Add widget", "capitalized", id="capitalized-subject"),
            pytest.param("feat(core): " + "a" * 61, "73 characters", id="over-length-names-the-length"),
            pytest.param("no colon here", "type(scope): subject", id="malformed"),
            pytest.param("   ", "the line is empty", id="blank"),
        ],
    )
    def test_names_the_failing_part(self, line: str, expected: str | None) -> None:
        problem = commit_line_problem(line, types=TYPES, scopes=SCOPES)
        if expected is None:
            assert problem is None
        else:
            assert problem is not None
            assert expected in problem


class TestBuildMergeSubject:
    def test_jira_key_with_underscore_is_stripped(self) -> None:
        subject = build_merge_subject("[MY_PROJ-12] feat: add widget", 42, types=TYPES, scopes=SCOPES, jira=True)
        assert subject == "[MY_PROJ-12] feat: add widget (#42)"

    def test_freeform_title_is_not_checked(self) -> None:
        subject = build_merge_subject("Add the Widget", 42, types=TYPES, scopes=SCOPES, conventional=False)
        assert subject == "Add the Widget (#42)"

    @pytest.mark.parametrize(
        ("title", "message"),
        [
            pytest.param("perf(core): x", "unknown type 'perf'", id="type"),
            pytest.param("feat(perf): x", "unknown scope 'perf'", id="scope"),
            pytest.param("feat: x", "missing scope", id="missing-scope"),
            pytest.param("feat(core): " + "a" * 61, "73 characters", id="length"),
            pytest.param("feat(core): one\ntwo", "several lines", id="multi-line"),
            pytest.param("[PROJ-7] perf(core): x", "unknown type 'perf'", id="jira-prefixed-invalid"),
            pytest.param("[PROJ-7] feat(bogus): x", "unknown scope 'bogus'", id="jira-unknown-scope"),
            pytest.param("   ", "empty", id="empty"),
            pytest.param("[PROJ-12345] feat(core): " + "a" * 50, "characters, over the 72", id="jira-key-counts"),
        ],
    )
    def test_invalid_names_the_problem(self, title: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            build_merge_subject(title, 42, types=TYPES, scopes=SCOPES, jira=title.startswith("["))


class TestResolveDefaultType:
    @pytest.mark.parametrize(
        ("types", "expected"),
        [
            pytest.param(["fix", "feat"], "feat", id="prefers-feat"),
            # A project whose types omit "feat"/"fix" must get a type its own commit-format check accepts.
            pytest.param(["feature", "bugfix"], "feature", id="first-configured-when-preferred-absent"),
            pytest.param([], "feat", id="empty-types-last-resort"),
            # Both callers append a (scope) segment, which is_valid_commit_line() rejects for "ci":
            # picking it would hand them a type they cannot legally use.
            pytest.param(["ci", "chore"], "chore", id="skips-scopeless-ci"),
            pytest.param(["ci"], "ci", id="only-type-is-scopeless"),
        ],
    )
    def test_resolves(self, types: list[str], expected: str) -> None:
        assert resolve_default_type(types) == expected

    def test_honors_an_explicit_preferred_type(self) -> None:
        assert resolve_default_type(["fix", "feat"], preferred="fix") == "fix"
        assert resolve_default_type(["bugfix"], preferred="fix") == "bugfix"


class TestMatchTypePrefix:
    @pytest.mark.parametrize(
        ("text", "types"),
        [
            pytest.param("perf: speed it up", ["feat", "fix"], id="unconfigured-type"),
            pytest.param("feat: add widget", [], id="empty-types"),
        ],
    )
    def test_no_match(self, text: str, types: list[str]) -> None:
        assert match_type_prefix(text, types) is None


class TestInferTypeFromPaths:
    @pytest.mark.parametrize(
        ("files", "types", "expected"),
        [
            pytest.param(["docs/guide.md"], ["feat", "docs"], "docs", id="docs-only"),
            # A project whose commit.types omits "docs" must not get it anyway.
            pytest.param(["docs/guide.md"], ["feat", "fix"], "feat", id="docs-type-requires-configuration"),
            pytest.param(["tests/test_x.py"], ["feat", "test"], "test", id="tests-only"),
            pytest.param(["docs/guide.md", "sova/core/x.py"], ["feat", "docs"], "feat", id="mixed-uses-default"),
            pytest.param([], ["feat", "docs"], "feat", id="empty-uses-default"),
            # Docs living outside SOVA's own "docs/" layout must still be recognized.
            pytest.param(["documentation/guide.md"], ["feat", "docs"], "docs", id="documentation-directory"),
            pytest.param(["__tests__/widget.test.ts"], ["feat", "test"], "test", id="jest-tests-directory"),
            pytest.param(["pkg/widget_test.go"], ["feat", "test"], "test", id="go-test-suffix"),
            pytest.param(["src/widget.spec.ts"], ["feat", "test"], "test", id="js-spec-suffix"),
        ],
    )
    def test_infers(self, files: list[str], types: list[str], expected: str) -> None:
        assert infer_type_from_paths(files, types) == expected


class TestLowercaseFirstLetter:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("Add widget", "add widget", id="first-char-only"),
            pytest.param("LLM provider abstraction", "LLM provider abstraction", id="all-caps-word-preserved"),
            pytest.param("", "", id="empty-string"),
            pytest.param("add widget", "add widget", id="already-lowercase"),
        ],
    )
    def test_lowercases(self, text: str, expected: str) -> None:
        assert lowercase_first_letter(text) == expected


GWYM_TITLE = (
    "Make the pricing claims match the app: drop tax optimization, gate the health score trend, drop the plan parameter"
)


class TestTruncateCommitLine:
    def test_gwym_title_is_trimmed_to_a_valid_line(self) -> None:
        line = truncate_commit_line(f"docs(core): {lowercase_first_letter(GWYM_TITLE)}")

        assert len(line) <= MAX_LINE_LENGTH
        assert is_valid_commit_line(line, types=["docs"], scopes=["core"])

    def test_exact_boundary_fit_keeps_the_whole_last_word(self) -> None:
        """When the cut lands exactly on a word boundary, the last word that
        fits must survive: room for "aaa bbb" (7 chars) must not drop "bbb"
        just because a boundary-trim always ran regardless of need."""
        line = truncate_commit_line("feat(core): aaa bbb ccc", limit=19)

        assert line == "feat(core): aaa bbb"


GUARD = Path(__file__).resolve().parent.parent / "invariants" / "silent-revert-guard.sh"


class TestScopePathsMirrorTheGuard:
    def test_python_map_equals_the_bash_scope_paths(self) -> None:
        """The guard is the authority: an edit to either map without the other fails here (#1650)."""
        assert parse_scope_paths(GUARD.read_text(encoding="utf-8")) == {**SCOPE_PATHS, "*": ()}

    def test_python_counting_basis_equals_the_guards(self) -> None:
        """Check (1)'s thresholds, companion paths and exempt files: a guard edit without the helper fails here, or
        /pr and CreatePRStep would pick a scope the gate then rejects (#1650)."""
        text = GUARD.read_text(encoding="utf-8")
        assert re.search(r'^DELETION_THRESHOLD="\$\{SILENT_REVERT_THRESHOLD:-(\d+)\}"$', text, re.M).group(1) == str(
            DELETION_THRESHOLD
        )
        prose = re.search(r'^PROSE_DELETION_THRESHOLD="\$\{SILENT_REVERT_PROSE_THRESHOLD:-(\d+)\}"$', text, re.M)
        assert prose.group(1) == str(PROSE_DELETION_THRESHOLD)
        assert tuple(re.search(r'^COMPANION_PATHS="([^"]*)"$', text, re.M).group(1).split()) == COMPANION_PATHS
        exempt = re.search(r"^EXEMPT_PATTERNS=\(\n(.*?)^\)", text, re.S | re.M)
        assert tuple(re.findall(r'^\s+"([^"]+)"$', exempt.group(1), re.M)) == EXEMPT_PATTERNS
        prose_body = re.search(r"^is_prose_file\(\) \{\n(.*?)^\}", text, re.S | re.M).group(1)
        assert re.findall(r"^\s+(\S+)\) return 0 ;;$", prose_body, re.M) == ["docs/*.md"]

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param("", id="empty-body"),
            pytest.param("  # only a comment\n", id="comments-only"),
            pytest.param('  echo "sova/"\n', id="no-case"),
            pytest.param('  case "$2" in\n    db) echo "sova/db/" ;;\n  esac\n', id="other-argument"),
            pytest.param('  case "$1" in\n    db) echo "sova/db/" ;;\n', id="unclosed-case"),
            pytest.param('  case "$1" in\n    db) echo "sova/db/" ;;\n  esac\n  echo "web/"\n', id="trailing-code"),
        ],
    )
    def test_parse_scope_paths_rejects_a_body_that_is_not_one_case(self, body: str) -> None:
        """None, not the arms it could read: a partial map could equal SCOPE_PATHS by accident (#1723)."""
        assert parse_scope_paths(f"scope_paths() {{\n{body}}}\n") is None


class TestDeletionsFromNumstat:
    def test_counts_per_post_image_path(self) -> None:
        """``--numstat -z`` output: renames key by destination, odd paths stay verbatim, binaries count nothing."""
        output = (
            "0\t3\tsova/core/a.py\0"
            "1\t2\t\0old.py\0sova/db/new.py\0"
            "0\t4\tgone.md\0"
            "1\t0\tn.py\0"
            "0\t5\tsova/db/caf\u00e9 notes.py\0"
            "-\t-\timg.png\0"
        )
        assert deletions_from_numstat(output) == {
            "sova/core/a.py": 3,
            "sova/db/new.py": 2,
            "gone.md": 4,
            "n.py": 0,
            "sova/db/caf\u00e9 notes.py": 5,
        }

    def test_a_malformed_record_is_skipped_not_raised(self) -> None:
        assert deletions_from_numstat("garbage\00\t4\tok.py\0") == {"ok.py": 4}


ALL_SCOPES = list(DEFAULT_COMMIT_SCOPES)
ALL_TYPES = list(DEFAULT_COMMIT_TYPES)


class TestCoveringScope:
    def test_a_tie_is_broken_by_scope_name_whatever_the_collection_order(self) -> None:
        """Seven scopes own the dashboard through two paths each: the pick must not follow hashing or input order."""
        scopes = ["work", "supervisor", "runs", "roles", "oversight", "mcp", "ipc"]
        assert covering_scope(["sova/dashboard/app.py"], scopes) == "ipc"
        assert covering_scope(["sova/dashboard/app.py"], frozenset(scopes)) == "ipc"
        assert covering_scope(["sova/dashboard/app.py"], scopes[::-1]) == "ipc"


class TestApplyCoveringScope:
    @pytest.mark.parametrize(
        ("title", "deletions", "scopes", "expected"),
        [
            pytest.param("refactor(cli): x", {"sova/core/a.py": 60}, ALL_SCOPES, "refactor(core): x", id="widened"),
            pytest.param(
                "refactor(cli): x",
                {"sova/cli/a.py": 60, ".claude/commands/pr.md": 90},
                ALL_SCOPES,
                "refactor(cli): x",
                id="already covered",
            ),
            pytest.param("refactor(cli): x", {"sova/core/a.py": 49}, ALL_SCOPES, "refactor(cli): x", id="under 50"),
            pytest.param(
                "refactor(cli): x", {"tests/test_a.py": 90, "uv.lock": 900}, ALL_SCOPES, "refactor(cli): x", id="exempt"
            ),
            pytest.param("docs(cli): x", {"docs/guide.md": 300}, ALL_SCOPES, "docs(cli): x", id="prose threshold"),
            pytest.param("docs(cli): x", {"docs/guide.md": 400}, ALL_SCOPES, "docs(docs): x", id="prose over it"),
            pytest.param("feat(db): x", {"sova/core/a.py": 60}, ["db", "cli"], "feat(db): x", id="nothing covers"),
            pytest.param("Refactor things", {"sova/core/a.py": 60}, ALL_SCOPES, "Refactor things", id="not a line"),
            pytest.param("ci: slim the pipeline", {"sova/core/a.py": 60}, ALL_SCOPES, "ci: slim the pipeline", id="ci"),
            pytest.param("feat(accounts): x", {"a/b.py": 60}, ["accounts", "core"], "feat(accounts): x", id="own"),
        ],
    )
    def test_title(self, title: str, deletions: dict[str, int], scopes: list[str], expected: str) -> None:
        assert apply_covering_scope(title, deletions, types=ALL_TYPES, scopes=scopes) == expected

    @pytest.mark.parametrize(
        ("title", "deletions", "expected"),
        [
            pytest.param(
                "ci(docs): trim the check and the old guide",
                {"docs/old.md": 450, "invariants/check.sh": 60},
                "ci(docs): trim the check and the old guide",
                id="ci owns invariants, docs owns the guide",
            ),
            pytest.param(
                "ci(docs): trim",
                {"docs/old.md": 450, "sova/db/a.py": 60},
                "ci(core): trim",
                id="an ordinary out-of-scope deletion still widens",
            ),
            pytest.param(
                "feat(docs): trim", {"invariants/check.sh": 60}, "feat(invariants): trim", id="only ci gets the paths"
            ),
        ],
    )
    def test_a_ci_title_owns_the_infrastructure_paths(
        self, title: str, deletions: dict[str, int], expected: str
    ) -> None:
        assert apply_covering_scope(title, deletions, types=ALL_TYPES, scopes=ALL_SCOPES) == expected

    def test_ci_paths_equal_the_guards(self) -> None:
        text = GUARD.read_text(encoding="utf-8")
        match = re.search(r'^CI_PATHS="([^"]*)"$', text, re.M)
        assert match is not None
        assert tuple(match.group(1).split()) == CI_PATHS


_GUARD_TEXT = GUARD.read_text(encoding="utf-8")
_DB_ARM = '    db) echo "sova/db/" ;;\n'


class TestRunsScopeGuard:
    @staticmethod
    def _checkout(root: Path, content: bytes) -> Path:
        guard = root / "invariants" / "silent-revert-guard.sh"
        guard.parent.mkdir()
        guard.write_bytes(content)
        return root

    @pytest.mark.parametrize(
        ("old", "new", "expected"),
        [
            pytest.param("", "", True, id="this-repository"),
            pytest.param("THRESHOLD:-50}", "THRESHOLD:-5}", True, id="differs-outside-the-map"),
            pytest.param(_DB_ARM, _DB_ARM + '    # web) echo "web/" ;;\n', True, id="commented-arm"),
            pytest.param(_DB_ARM, '    db) echo "app/db/" ;;\n', False, id="other-path"),
            pytest.param(_DB_ARM, _DB_ARM + '    web) echo "web/" ;;\n', False, id="extra-scope"),
            pytest.param(_DB_ARM, "", False, id="missing-scope"),
            pytest.param(_DB_ARM, _DB_ARM + '    web) printf "web/" ;;\n', False, id="unrecognised-arm"),
            pytest.param(_DB_ARM, _DB_ARM + _DB_ARM, False, id="duplicate-arm"),
            pytest.param("scope_paths() {", "other_paths() {", False, id="no-function"),
            pytest.param(
                "# Paths any commit",
                'function scope_paths {\n  echo "*"\n}\n# Paths any commit',
                False,
                id="redefined",
            ),
            pytest.param(
                "# Paths any commit",
                ':; scope_paths() { echo "app/db/"; }\n# Paths any commit',
                False,
                id="redefined-after-separator",
            ),
            pytest.param(_DB_ARM, '    *) echo "" ;;\n' + _DB_ARM, False, id="arm-after-catch-all"),
            pytest.param(
                "  esac\n}\n", '  esac\n}; scope_paths() { echo "app/db/"; }\n', False, id="closing-redefines"
            ),
            pytest.param("  esac\n}\n", "  esac\n} >/dev/null\n", False, id="closing-redirects"),
        ],
    )
    def test_only_an_equal_scope_map_counts(self, tmp_path: Path, old: str, new: str, expected: bool) -> None:
        assert old in _GUARD_TEXT

        checkout = self._checkout(tmp_path, _GUARD_TEXT.replace(old, new).encode())

        assert runs_scope_guard(checkout) is expected

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"", id="empty"),
            pytest.param(b"#!/usr/bin/env bash\n", id="shebang-only"),
            pytest.param(_GUARD_TEXT.encode() + b"\n# \xff\n", id="not-utf-8"),
        ],
    )
    def test_guard_without_a_map(self, tmp_path: Path, content: bytes) -> None:
        assert runs_scope_guard(self._checkout(tmp_path, content)) is False

    def test_absent_guard_or_a_directory(self, tmp_path: Path) -> None:
        assert runs_scope_guard(tmp_path) is False
        (tmp_path / "invariants" / "silent-revert-guard.sh").mkdir(parents=True)
        assert runs_scope_guard(tmp_path) is False
