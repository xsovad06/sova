"""Tests for sova.core.steps.commit_convention: shared commit/PR title validation."""

from __future__ import annotations

import os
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
    infer_scope_from_paths,
    infer_type_from_paths,
    is_valid_commit_line,
    lowercase_first_letter,
    match_type_prefix,
    parse_scope_paths,
    resolve_default_scope,
    resolve_default_type,
    runs_scope_guard,
    strip_type_prefix,
    truncate_commit_line,
)

TYPES = frozenset({"feat", "fix", "refactor", "test", "docs", "chore", "ci"})
SCOPES = frozenset({"core", "dashboard", "cli"})


class TestIsValidCommitLine:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            pytest.param("feat(core): add widget", True, id="valid-type-and-scope"),
            pytest.param("ci: add workflow step", True, id="ci-is-scopeless"),
            # invariants/commit-format.sh accepts "ci(scope): ..." via its general type(scope) pattern, so
            # "ci" is scope-optional: a stricter validator would discard a perfectly pushable LLM proposal.
            pytest.param("ci(core): pin the runner image", True, id="ci-accepts-configured-scope"),
            pytest.param("ci(perf): add workflow step", False, id="ci-rejects-unconfigured-scope"),
            pytest.param("feat: add widget", False, id="non-ci-type-requires-scope"),
            pytest.param("perf(core): speed it up", False, id="unconfigured-type"),
            pytest.param("feat(perf): speed it up", False, id="unconfigured-scope"),
            pytest.param("feat(core): Add widget", False, id="uppercase-subject"),
            # lowercase_first_letter() leaves an all-caps opening word alone, so the validator must accept
            # the line it produces.
            pytest.param("feat(core): LLM provider abstraction", True, id="acronym-led-subject"),
            pytest.param("feat(core): ", False, id="blank-subject"),
            pytest.param("just some text with no colon", False, id="malformed-line"),
        ],
    )
    def test_validates(self, line: str, expected: bool) -> None:
        assert is_valid_commit_line(line, types=TYPES, scopes=SCOPES) is expected

    def test_line_over_72_chars_is_rejected(self) -> None:
        subject = "a" * 61
        line = f"feat(core): {subject}"
        assert len(line) > 72
        assert not is_valid_commit_line(line, types=TYPES, scopes=SCOPES)

    def test_line_at_exactly_72_chars_is_accepted(self) -> None:
        line = "feat(core): " + "a" * (72 - len("feat(core): "))
        assert len(line) == 72
        assert is_valid_commit_line(line, types=TYPES, scopes=SCOPES)

    @pytest.mark.parametrize("line", ["feat(core): add widget", "feat: add widget"])
    def test_empty_configured_scopes_places_no_restriction_on_scope(self, line: str) -> None:
        assert is_valid_commit_line(line, types=TYPES, scopes=[])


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
    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            pytest.param("feat(core): add widget", "feat(core): add widget (#42)", id="appends-number"),
            pytest.param("ci: add workflow step", "ci: add workflow step (#42)", id="ci-scopeless"),
            pytest.param("feat(core): LLM provider layer", "feat(core): LLM provider layer (#42)", id="acronym"),
            pytest.param("feat(core): add widget (#42)", "feat(core): add widget (#42)", id="suffix-not-doubled"),
            pytest.param("feat(core): add widget(#42)", "feat(core): add widget (#42)", id="suffix-without-space"),
            pytest.param("feat(core): add widget  (#42)", "feat(core): add widget (#42)", id="suffix-extra-space"),
            pytest.param(
                "[PROJ-7] feat(core): add widget",
                "[PROJ-7] feat(core): add widget (#42)",
                id="jira-key-kept-not-validated-as-type",
            ),
            pytest.param(
                'feat(core): quote " tick ` $HOME',
                'feat(core): quote " tick ` $HOME (#42)',
                id="shell-metacharacters-pass-through",
            ),
            pytest.param("  feat(core): add widget  ", "feat(core): add widget (#42)", id="trimmed"),
            pytest.param(
                "[PROJ-7] feat: add widget", "[PROJ-7] feat: add widget (#42)", id="jira-scopeless-as-create-pr"
            ),
        ],
    )
    def test_valid(self, title: str, expected: str) -> None:
        assert build_merge_subject(title, 42, types=TYPES, scopes=SCOPES, jira=title.startswith("[")) == expected

    def test_jira_key_with_underscore_is_stripped(self) -> None:
        subject = build_merge_subject("[MY_PROJ-12] feat: add widget", 42, types=TYPES, scopes=SCOPES, jira=True)
        assert subject == "[MY_PROJ-12] feat: add widget (#42)"

    @pytest.mark.parametrize("title", ["[WIP-1] feat: add widget", "[WIP-1] feat(core): add widget"])
    def test_bracket_prefix_is_rejected_for_a_non_jira_project(self, title: str) -> None:
        with pytest.raises(ValueError, match="not in 'type"):
            build_merge_subject(title, 42, types=TYPES, scopes=SCOPES)

    def test_freeform_title_is_not_checked(self) -> None:
        subject = build_merge_subject("Add the Widget", 42, types=TYPES, scopes=SCOPES, conventional=False)
        assert subject == "Add the Widget (#42)"

    def test_limit_counts_the_title_not_the_suffix(self) -> None:
        title = "feat(core): " + "a" * (MAX_LINE_LENGTH - len("feat(core): "))
        assert build_merge_subject(title, 42, types=TYPES, scopes=SCOPES) == f"{title} (#42)"

    def test_jira_title_at_the_limit_with_its_key_is_valid(self) -> None:
        prefix = "[PROJ-12345] feat(core): "
        title = prefix + "a" * (MAX_LINE_LENGTH - len(prefix))
        assert build_merge_subject(title, 42, types=TYPES, scopes=SCOPES, jira=True) == f"{title} (#42)"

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


class TestResolveDefaultScope:
    @pytest.mark.parametrize(
        ("scopes", "expected"),
        [
            pytest.param(["widgets", "core"], "core", id="prefers-core"),
            # A project whose scopes are entirely its own must get a scope its own commit-format check
            # accepts, not "core".
            pytest.param(["accounts", "billing"], "accounts", id="first-configured-when-core-absent"),
            pytest.param([], "", id="empty-scopes-means-no-scope"),
        ],
    )
    def test_resolves(self, scopes: list[str], expected: str) -> None:
        assert resolve_default_scope(scopes) == expected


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


class TestFormatTypeScope:
    @pytest.mark.parametrize(
        ("commit_type", "expected"),
        [
            pytest.param("feat", "feat(core)", id="ordinary-type-gets-scope"),
            pytest.param("ci", "ci", id="scopeless-ci-omits-scope"),
        ],
    )
    def test_formats(self, commit_type: str, expected: str) -> None:
        assert format_type_scope(commit_type, "core") == expected


class TestMatchTypePrefix:
    @pytest.mark.parametrize(
        ("text", "types", "expected"),
        [
            pytest.param("fix: broken login", ["feat", "fix"], "fix", id="bare-type-prefix"),
            pytest.param("fix(auth): broken login", ["feat", "fix"], "fix", id="scoped-type-prefix"),
            pytest.param("perf: speed it up", ["perf", "feat"], "perf", id="configured-non-sova-type"),
        ],
    )
    def test_matches(self, text: str, types: list[str], expected: str) -> None:
        match = match_type_prefix(text, types)
        assert match is not None
        assert match.group("type") == expected

    @pytest.mark.parametrize(
        ("text", "types"),
        [
            pytest.param("perf: speed it up", ["feat", "fix"], id="unconfigured-type"),
            pytest.param("feat: add widget", [], id="empty-types"),
        ],
    )
    def test_no_match(self, text: str, types: list[str]) -> None:
        assert match_type_prefix(text, types) is None


class TestStripTypePrefix:
    @pytest.mark.parametrize(
        ("types", "expected"),
        [
            pytest.param(["perf", "feat"], "speed it up", id="configured-prefix-stripped"),
            pytest.param(["feat", "fix"], "perf: speed it up", id="unconfigured-prefix-kept"),
        ],
    )
    def test_strips(self, types: list[str], expected: str) -> None:
        assert strip_type_prefix("perf: speed it up", types) == expected


class TestInferScopeFromPaths:
    @pytest.mark.parametrize(
        ("files", "scopes", "expected"),
        [
            pytest.param(["apps/accounts/models.py"], ["accounts", "billing"], "accounts", id="directory-segment"),
            pytest.param(["docs/pricing.md"], ["accounts", "docs"], "docs", id="top-level-directory"),
            # A single-file change outside any configured directory still names a configured scope when the
            # filename itself does (a top-level app/billing.py and a "billing" scope).
            pytest.param(["app/billing.py"], ["accounts", "billing"], "billing", id="filename-stem"),
            pytest.param(
                ["apps/accounts/a.py", "apps/accounts/b.py", "apps/billing/c.py"],
                ["accounts", "billing"],
                "accounts",
                id="most-touched-scope-wins",
            ),
            # Any unmatched path falls back to the *default* scope (first configured), not whatever scope
            # matched: ordering "billing" first means this only holds if the unmatched-path rule fired.
            pytest.param(
                ["apps/accounts/a.py", "README.md"],
                ["billing", "accounts"],
                "billing",
                id="unmatched-path-uses-default",
            ),
            pytest.param(["apps/accounts/a.py"], ["billing", "accounts"], "accounts", id="matched-scope-wins"),
            pytest.param([], ["accounts", "billing"], "accounts", id="empty-files-uses-default"),
            pytest.param(None, ["accounts", "billing"], "accounts", id="no-files-uses-default"),
            # sova/utils/db.py must not match scope "db" (which names sova/db/): the filename-stem fallback
            # applies only to a single-directory-segment path, so this falls back to the default.
            pytest.param(["sova/utils/db.py"], ["accounts", "db"], "accounts", id="deep-path-not-scoped-by-filename"),
        ],
    )
    def test_infers(self, files: list[str] | None, scopes: list[str], expected: str) -> None:
        assert infer_scope_from_paths(files, scopes) == expected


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
    def test_short_line_is_unchanged(self) -> None:
        assert truncate_commit_line("feat(core): add a widget") == "feat(core): add a widget"

    def test_gwym_title_is_trimmed_to_a_valid_line(self) -> None:
        line = truncate_commit_line(f"docs(core): {lowercase_first_letter(GWYM_TITLE)}")

        assert len(line) <= MAX_LINE_LENGTH
        assert is_valid_commit_line(line, types=["docs"], scopes=["core"])

    def test_cuts_at_a_word_boundary(self) -> None:
        line = truncate_commit_line("feat(core): " + " ".join(["word"] * 30))

        assert len(line) <= MAX_LINE_LENGTH
        assert not line.endswith("wor")

    def test_prefix_is_never_cut(self) -> None:
        line = truncate_commit_line("refactor(dashboard): " + "x" * 200)

        assert line.startswith("refactor(dashboard): ")
        assert len(line) <= MAX_LINE_LENGTH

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

    def test_empty_output_counts_nothing(self) -> None:
        assert deletions_from_numstat("") == {}

    def test_a_malformed_record_is_skipped_not_raised(self) -> None:
        assert deletions_from_numstat("garbage\00\t4\tok.py\0") == {"ok.py": 4}

    def test_reads_a_real_branch_with_quoted_paths_and_a_rename(self, tmp_path: Path) -> None:
        """The command and parser together, under settings that would hide paths from a unified-diff parser."""
        import subprocess

        from sova.core.steps.commit_convention import numstat_command

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

        git("init", "-q", "-b", "main")
        settings = {
            "user.name": "t",
            "user.email": "t@x",
            "diff.noPrefix": "true",
            "color.diff": "always",
            "commit.gpgsign": "false",
        }
        for key, value in settings.items():
            git("config", key, value)
        body = "".join(f"line {i}\n" for i in range(60))
        (tmp_path / "caf\u00e9 x.py").write_text(body, encoding="utf-8")
        (tmp_path / "old.py").write_text(body, encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", "base")
        git("checkout", "-q", "-b", "feat")
        (tmp_path / "caf\u00e9 x.py").write_text("", encoding="utf-8")
        git("mv", "old.py", "moved.py")
        git("commit", "-q", "-am", "trim")
        out = git(*numstat_command("main")[1:])
        assert deletions_from_numstat(out) == {"caf\u00e9 x.py": 60, "moved.py": 0}

    def test_guard_reports_a_trimmed_rename_under_the_same_path(self, tmp_path: Path) -> None:
        """The helper keys a rename by its destination "as the guard's own numstat does": both must name moved.py."""
        import subprocess

        from sova.core.steps.commit_convention import numstat_command

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

        git("init", "-q", "-b", "main")
        for key, value in {"user.name": "t", "user.email": "t@x", "commit.gpgsign": "false"}.items():
            git("config", key, value)
        (tmp_path / "sova" / "core").mkdir(parents=True)
        (tmp_path / "sova" / "cli").mkdir(parents=True)
        (tmp_path / "sova" / "core" / "x.py").write_text("".join(f"line {i}\n" for i in range(200)), encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", "chore(core): seed")
        git("checkout", "-q", "-b", "feat")
        git("mv", "sova/core/x.py", "sova/cli/x.py")
        (tmp_path / "sova" / "cli" / "x.py").write_text("".join(f"line {i}\n" for i in range(140)), encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", "refactor(db): move x")
        deletions = deletions_from_numstat(git(*numstat_command("main")[1:]))
        assert deletions == {"sova/cli/x.py": 60}
        guard = subprocess.run(
            ["bash", str(GUARD), str(tmp_path), "main"],
            cwd=tmp_path,
            env={**os.environ, "SILENT_REVERT_RANGE": "main..HEAD"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert "deleted 60 lines from sova/cli/x.py (scope: db)" in guard.stdout, guard.stdout
        title_scope = apply_covering_scope("refactor(db): move x", deletions, types=ALL_TYPES, scopes=ALL_SCOPES)
        assert title_scope == "refactor(cli): move x"


ALL_SCOPES = list(DEFAULT_COMMIT_SCOPES)
ALL_TYPES = list(DEFAULT_COMMIT_TYPES)


class TestCoveringScope:
    @pytest.mark.parametrize(
        ("files", "scopes", "expected"),
        [
            pytest.param(["sova/db/models.py"], ALL_SCOPES, "db", id="the one narrow owner"),
            pytest.param(["sova/dashboard/app.py"], ALL_SCOPES, "ipc", id="narrowest of several owners"),
            pytest.param(["sova/db/x.py", "sova/cli/y.py"], ALL_SCOPES, "core", id="no narrow scope covers all"),
            pytest.param(["README.md"], ALL_SCOPES, "core", id="a path no scope owns"),
            pytest.param(["README.md"], ["cli", "dashboard"], "dashboard", id="a wide scope stands in for core"),
            pytest.param(["README.md"], ["cli", "db"], None, id="no configured scope covers it"),
            pytest.param(["apps/a.py"], ["accounts"], None, id="a project's own scopes are unknown to the guard"),
        ],
    )
    def test_narrowest_configured_scope(self, files: list[str], scopes: list[str], expected: str | None) -> None:
        assert covering_scope(files, scopes) == expected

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

    def test_a_longer_scope_keeps_the_line_within_the_limit(self) -> None:
        title = "docs(docs): " + "word " * 12 + "end"
        title = title[:MAX_LINE_LENGTH]
        result = apply_covering_scope(
            title, {"sova/db/a.py": 60, "sova/cli/b.py": 60}, types=ALL_TYPES, scopes=ALL_SCOPES
        )
        assert result.startswith("docs(core): ")
        assert len(result) <= MAX_LINE_LENGTH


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
