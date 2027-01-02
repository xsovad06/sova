"""Tests for what CI runs on which event: the documentation-only skip (issues #857, #1005) and the selected
tests of a pull request push against the whole suite a label starts (issue #1746).

These tests guard the contract that keeps a documentation change from
re-running the expensive CI suite while still satisfying the required status
checks in the main-protection ruleset. They assert on the raw
workflow/command/script text (no YAML dependency for the structural checks) so
they run under the plain dev extras.

The optimization has two layers, and the second is what makes it useful:

1. whole-pull-request: every file the PR touches is markdown. This alone never
   fires on a code-carrying PR, because the PR diff still holds the code that
   was pushed earlier.
2. delta-since-last-green: every file changed since the most recent successful
   run of this workflow on this branch is markdown. This is what makes a
   documentation push on top of already-green code free.

sonarcloud.yml no longer runs this detector itself (issue #1187): it triggers
on ci.yml's own `workflow_run` completion and reuses the `coverage-xml`
artifact ci.yml's `python-test` job already produced, rather than
re-running the suite a second time just to get `sonar.python.coverage.reportPaths`
input. Its own tests below guard that wiring: PR resolution from the head
commit (not the empty-for-forks `workflow_run.pull_requests`), the explicit
Checks API report against `workflow_run.head_sha` (not the job's own
auto-status check, which would land on the wrong commit), and the single
terminal reporter that completes that check for every outcome (coverage
present, CI succeeded but skipped tests, CI did not succeed, or an
unexpected failure in a step above).

Invariants protected:

* the required check "Python Tests" is reported only by a run of the whole suite, whatever the detector or the
  test selector answers; every other pull request run is named "Python Tests (selected)"
* the detector classifies paths correctly and fails open on every bad input
* ci.yml gates only its expensive steps on the detector, so required jobs
  still run and report success, and python-test runs on push to main
  too so sonarcloud.yml's workflow_run trigger always has an artifact to
  consume
* sonarcloud.yml never re-executes CI code, only consumes its artifact and
  reports a check against the correct head SHA
* `/integrate-pr` never pushes on its own account (a push there spends a CI
  cycle on an otherwise-ready PR and delays the merge by the length of the suite)
* `/address-pr` captures documentation and knowledge BEFORE its squash, so the
  content rides the push that branch makes anyway
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from sova.commands.catalog import get_canonical_dir
from sova.commands.distribution import install_commands
from sova.commands.self_render import self_config
from sova.git.pr_phases import RED_MAIN_ISSUE_LABEL, RED_MAIN_ISSUE_TITLE

REPO_ROOT = Path(__file__).parent.parent

CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SONAR_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "sonarcloud.yml"

# Every output is written, empty, when no PR is resolved: the scan step tests
# `steps.pr.outputs.number != ''`, so an empty value is the "no PR" signal.
_NO_PR = {"number": "", "head": "", "base": ""}
DETECTOR = REPO_ROOT / ".github" / "scripts" / "detect-code-changes.sh"
INTEGRATE_SOVA = REPO_ROOT / ".claude" / "commands" / "integrate-pr.md"
INTEGRATE_DIST = get_canonical_dir() / "integrate-pr.md"
ADDRESS_SOVA = REPO_ROOT / ".claude" / "commands" / "address-pr.md"
ADDRESS_DIST = get_canonical_dir() / "address-pr.md"
INGEST_SOVA = REPO_ROOT / ".claude" / "commands" / "ingest-review.md"
INGEST_DIST = get_canonical_dir() / "ingest-review.md"

_JOB_KEY_RE = re.compile(r"^ {2}[A-Za-z0-9_-]+:")

# The jobs that run the docs-only detector themselves, each gating its own expensive steps on the verdict.
DETECTING_CI_JOBS = ("checks", "python-test")

# Steps that must run their real work on every change. Markdown can carry a leaked credential, a banned
# double dash, an emoji or a broken command frontmatter, so these never consult the detector.
UNGATED_CHECK_STEPS = (
    "ShellCheck and --help on bash scripts",
    "Check executable permissions",
    "Syntax-check dashboard JavaScript",
    "Run whole-tree invariant scans",
    "Check YAML frontmatter in all commands",
    "Install gitleaks",
    "Run gitleaks",
    "Run invariant checks",
)


_NEEDS_JQ = pytest.mark.skipif(not shutil.which("jq"), reason="jq not installed")
# The label that starts the whole suite on a pull request (`ci.full_suite_label` of this repository).
FULL_SUITE_LABEL = "full-ci"

WORKFLOW_FILES = sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml"))
_FULL_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _uses_values(node: object) -> list[str]:
    """Every `uses:` value in a parsed workflow (step and reusable-workflow job references alike)."""
    if isinstance(node, dict):
        found = [node["uses"]] if isinstance(node.get("uses"), str) else []
        return found + [value for child in node.values() for value in _uses_values(child)]
    if isinstance(node, list):
        return [value for child in node for value in _uses_values(child)]
    return []


def _action_pin_violations(workflow_text: str) -> list[str]:
    """Describe each remote action reference that is not a commit SHA carrying a version comment.

    Parsing the YAML rather than grepping it keeps a `uses:` inside a comment or a multi-line string
    out of the check; local (`./`) and `docker://` references name no tag that could be repointed.
    """
    violations = []
    lines = [line for line in workflow_text.splitlines() if not line.lstrip().startswith("#")]
    for ref in dict.fromkeys(_uses_values(yaml.safe_load(workflow_text))):
        if ref.startswith(("./", "docker://")):
            continue
        _, _, version = ref.partition("@")
        if not _FULL_SHA_RE.fullmatch(version):
            violations.append(f"not a pinned commit SHA: {ref}")
            continue
        # Every line that uses the ref carries the comment, not just the first one found.
        uses = re.compile(rf"uses:\s*[\"']?{re.escape(ref)}[\"']?(?P<rest>.*)$")
        for line in lines:
            match = uses.search(line)
            if match and not re.match(r"\s+#\s*v\d", match.group("rest")):
                violations.append(f"pinned action missing a version comment: {line.strip()}")
    return violations


@pytest.fixture(autouse=True)
def _outside_the_real_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripts these tests run must not read the CI run this suite is in, nor write to its GITHUB_ENV."""
    for name in [name for name in os.environ if name == "FULL_SUITE" or name.startswith("GITHUB_")]:
        monkeypatch.delenv(name)


@pytest.fixture(scope="module")
def ci_text() -> str:
    return CI_WORKFLOW.read_text()


@pytest.fixture(scope="module")
def sonar_text() -> str:
    return SONAR_WORKFLOW.read_text()


@pytest.fixture(scope="module")
def integrate_sova_text() -> str:
    return INTEGRATE_SOVA.read_text()


@pytest.fixture(scope="module")
def integrate_dist_text() -> str:
    return INTEGRATE_DIST.read_text()


@pytest.fixture(scope="module")
def address_sova_text() -> str:
    return ADDRESS_SOVA.read_text()


@pytest.fixture(scope="module")
def address_dist_text() -> str:
    return ADDRESS_DIST.read_text()


@pytest.fixture(scope="module")
def ingest_sova_text() -> str:
    return INGEST_SOVA.read_text()


@pytest.fixture(scope="module")
def ingest_dist_text() -> str:
    return INGEST_DIST.read_text()


def _between(text: str, start_marker: str, end_marker: str) -> str:
    """Return the slice of `text` from `start_marker` up to the next `end_marker`.

    Both markers must be present, and `end_marker` is searched for after
    `start_marker`, so a marker that also occurs earlier in the file does not
    produce an empty or inverted slice.
    """
    start = text.index(start_marker)
    return text[start : text.index(end_marker, start)]


def _job_block(workflow_text: str, job_key: str) -> str:
    """Return the text of a single job block keyed by its YAML id.

    A job block runs from `  <job_key>:` up to the next top-level job: any line
    with a 2-space-indented YAML key. The terminator matches the key itself, not
    a trailing colon, so `  python-test:  # gated` (a key with a trailing
    comment) still ends the previous block instead of being absorbed into it.
    """
    lines = workflow_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"  {job_key}:"):
            start = i
            break
    assert start is not None, f"job {job_key!r} not found"
    block: list[str] = [lines[start]]
    for line in lines[start + 1 :]:
        if _JOB_KEY_RE.match(line):
            break
        block.append(line)
    return "\n".join(block)


def _step_script(workflow_text: str, step_name: str) -> str:
    """Return the `run:` body of a named workflow step, dedented.

    Text extraction rather than a YAML parse: these tests deliberately carry no
    YAML dependency (see the module docstring), and the body is a plain block
    scalar at a fixed indent.
    """
    block = workflow_text[workflow_text.index(f"- name: {step_name}") :]
    body = block[block.index("run: |") + len("run: |\n") :]
    indent = " " * 10
    lines: list[str] = []
    for line in body.splitlines():
        if line.strip() and not line.startswith(indent):
            break
        lines.append(line[len(indent) :])
    return "\n".join(lines)


def _resolve_pr(script: str, pulls: object, head_sha: str, tmp_path: Path) -> dict[str, str]:
    """Execute the PR-resolution step against a stubbed `gh`, return its outputs.

    `pulls` is the JSON body the stub prints; pass None to make `gh` exit
    non-zero, which is how a GitHub outage reaches the step.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    if pulls is None:
        gh.write_text("#!/usr/bin/env bash\necho 'boom' >&2\nexit 1\n")
    else:
        gh.write_text(f"#!/usr/bin/env bash\ncat <<'JSON'\n{json.dumps(pulls)}\nJSON\n")
    gh.chmod(0o755)
    # A no-op `sleep` so the "no PR found yet, retry" backoff does not slow the suite.
    sleep_stub = bin_dir / "sleep"
    sleep_stub.write_text("#!/usr/bin/env bash\nexit 0\n")
    sleep_stub.chmod(0o755)

    out_file = tmp_path / "github_output"
    out_file.write_text("")
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "REPO": "xsovad06/sova",
            "HEAD_SHA": head_sha,
            "GITHUB_OUTPUT": str(out_file),
        },
    )
    parsed = _parse_output(out_file.read_text())
    parsed["__rc"] = str(result.returncode)
    return parsed


def _resolve_baseline_verdict(
    script: str,
    tmp_path: Path,
    *,
    runs_json: object = "FAIL",
    check_runs_json: object = "FAIL",
) -> dict[str, str]:
    """Execute the baseline-verdict step against a stubbed `gh`, return its outputs.

    `runs_json`/`check_runs_json` are the JSON bodies the stub prints for the
    "ci.yml/runs" and "check-runs" calls respectively; pass the literal string
    "FAIL" (the default) to make that call exit non-zero, modeling a GitHub
    outage. The stub also records every invocation's argv so the test can
    assert the runs lookup is a real GET, not a POST sent to a GET-only
    endpoint (the defect that made this step inert, PR #1218/#1187 review).
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    argv_file = tmp_path / "gh_argv"
    gh = bin_dir / "gh"

    def _branch(json_body: object, marker: str) -> str:
        if json_body == "FAIL":
            return f'  *"{marker}"*) echo boom >&2; exit 1 ;;\n'
        return f"  *\"{marker}\"*) printf '%s' '{json.dumps(json_body)}' ;;\n"

    script_body = (
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{argv_file}"\n'
        'case "$*" in\n'
        + _branch(runs_json, "ci.yml/runs")
        + _branch(check_runs_json, "check-runs")
        + '  *) echo "unexpected gh invocation: $*" >&2; exit 1 ;;\n'
        "esac\n"
    )
    gh.write_text(script_body)
    gh.chmod(0o755)

    out_file = tmp_path / "github_output"
    out_file.write_text("")
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "REPO": "xsovad06/sova",
            "HEAD_SHA": "deadbeef",
            "HEAD_REPO": "xsovad06/sova",
            "HEAD_BRANCH": "feat/x",
            "EVENT_NAME": "pull_request",
            "GITHUB_OUTPUT": str(out_file),
        },
    )
    parsed = _parse_output(out_file.read_text())
    parsed["__rc"] = str(result.returncode)
    parsed["__argv"] = argv_file.read_text() if argv_file.exists() else ""
    return parsed


def _report_check_result(script: str, env_overrides: dict[str, str], tmp_path: Path) -> str | None:
    """Execute the terminal "Report check result" step against a stubbed `gh`.

    Returns the `conclusion` value passed to the Checks API PATCH call, or
    None if `gh` was never invoked. The stub always succeeds, so this pins the
    if/elif ordering behaviourally: a reordered or inverted branch changes
    which conclusion is recorded, unlike a substring assertion over the
    surrounding text.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    argv_file = tmp_path / "gh_argv"
    gh = bin_dir / "gh"
    gh.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{argv_file}"\nexit 0\n')
    gh.chmod(0o755)

    defaults = {
        "CI_CONCLUSION": "success",
        "JOB_STATUS": "success",
        "ARTIFACT_OUTCOME": "success",
        "COVERAGE_PRESENT": "true",
        "BASELINE_VERDICT": "success",
        "TOKEN_AVAILABLE": "true",
        "PR_GUARD_RESOLVABLE": "true",
        "SCAN_OUTCOME": "success",
        "HEAD_SHA": "deadbeef",
        "DETAILS_URL": "https://example.invalid",
    }
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "REPO": "xsovad06/sova",
            "CHECK_ID": "123",
            **defaults,
            **env_overrides,
        },
    )
    assert result.returncode == 0, result.stderr
    if not argv_file.exists():
        return None
    match = re.search(r"-f conclusion=(\S+)", argv_file.read_text())
    return match.group(1) if match else None


def _run_detector(*args: str, stdin: str = "", **env: str) -> subprocess.CompletedProcess[str]:
    """Run the detector script with a controlled environment."""
    child_env = {**os.environ, **env}
    return subprocess.run(
        [str(DETECTOR), *args],
        input=stdin,
        capture_output=True,
        text=True,
        env=child_env,
        check=False,
    )


def _parse_output(stdout: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in stdout.strip().splitlines() if "=" in line)


# ---------------------------------------------------------------------------
# The detector script
# ---------------------------------------------------------------------------


class TestDetectorScript:
    def test_exists_and_is_executable(self) -> None:
        assert DETECTOR.is_file()
        assert os.access(DETECTOR, os.X_OK), f"{DETECTOR} must stay executable"

    def test_help_exits_zero(self) -> None:
        result = _run_detector("--help")
        assert result.returncode == 0
        assert "detect-code-changes.sh" in result.stdout

    def test_unknown_mode_is_usage_error(self) -> None:
        assert _run_detector("nonsense").returncode == 2

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            # Documentation: only markdown, anywhere in the tree.
            (["AGENTS.md"], "false"),
            (["README.md", "docs/VISION.md"], "false"),
            ([".claude/agent-memory/cookbook.md", ".claude/rules/architecture.md"], "false"),
            (["docs/nested/deep/guide.md"], "false"),
            (["docs/architecture/sova-commands.md"], "false"),
            # Code: anything that is not markdown, including non-md files
            # living under docs/ and .claude/.
            (["sova/core/steps/develop.py"], "true"),
            (["AGENTS.md", "sova/core/steps/develop.py"], "true"),
            (["docs/pipeline-determinism.html"], "true"),
            ([".claude/benchmark/log.sh"], "true"),
            ([".claude/commands/.sova-manifest.json"], "true"),
            (["tests/test_ci_docs_only.py"], "true"),
            ([".github/workflows/ci.yml"], "true"),
            (["Makefile"], "true"),
            (["pyproject.toml"], "true"),
            # A command, skill, persona, or guideline is executable behavior
            # authored as markdown, not documentation, regardless of extension.
            (["sova/commands/data/commands/develop.md"], "true"),
            (["sova/commands/data/skills/design-taste/SKILL.md"], "true"),
            (["sova/commands/data/personas/python.md"], "true"),
            (["sova/commands/data/guidelines/testing.md"], "true"),
            ([".claude/commands/develop.md"], "true"),
            ([".agents/skills/sova-develop/SKILL.md"], "true"),
            (["plugins/sova/commands/develop.md"], "true"),
            # A genuine markdown-named path outside those trees stays docs.
            (["docs/guidelines-overview.md"], "false"),
        ],
    )
    def test_classify(self, files: list[str], expected: str) -> None:
        result = _run_detector("classify", stdin="\n".join(files) + "\n")
        assert result.returncode == 0, result.stderr
        assert _parse_output(result.stdout)["code"] == expected

    def test_classify_empty_list_fails_open(self) -> None:
        """An empty list proves nothing, so it must not grant a skip."""
        result = _run_detector("classify", stdin="")
        assert _parse_output(result.stdout)["code"] == "true"

    def test_classify_ignores_blank_lines(self) -> None:
        result = _run_detector("classify", stdin="AGENTS.md\n\n\nREADME.md\n")
        assert _parse_output(result.stdout)["code"] == "false"

    def test_push_event_always_runs_full_suite(self) -> None:
        """A push to main has no pull request diff base."""
        out = _parse_output(_run_detector("detect", EVENT_NAME="push").stdout)
        assert out == {"code": "true", "reason": "non-pr"}

    def test_pagination_failure_discards_partial_page_list(self, tmp_path: Path) -> None:
        """A page printed before pagination fails must not count as the full list.

        `gh api --paginate` can print a complete first page and then fail on a
        later one (rate limit, network blip). If that partial output survived,
        a docs-only first page would mask a code-carrying page the failed
        request never reached, wrongly granting a skip.
        """
        fake_gh = tmp_path / "gh"
        fake_gh.write_text("#!/bin/sh\necho README.md\nexit 1\n")
        fake_gh.chmod(0o755)
        env = {
            "EVENT_NAME": "pull_request",
            "REPO": "owner/name",
            "PR_NUMBER": "1",
            "HEAD_SHA": "deadbeef",
            "HEAD_BRANCH": "feat/x",
            "WORKFLOW_FILE": "ci.yml",
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
        }
        out = _parse_output(_run_detector("detect", **env).stdout)
        assert out == {"code": "true", "reason": "no-files"}

    @pytest.mark.skipif(not shutil.which("jq"), reason="jq not installed")
    def test_mode_only_change_is_not_identical(self, tmp_path: Path) -> None:
        """A permission-only change must not be masked by a matching blob sha.

        A path whose content is byte-identical between the baseline and head
        trees but whose file mode changed (e.g. `chmod +x` on a `.sh` file) is
        a real change. Comparing on (path, blob sha) alone cannot see it, since
        both trees report the same sha for that path; the mode has to be part
        of the compared identity.
        """
        script_path = ".github/scripts/detect-code-changes.sh"
        baseline_tree = json.dumps(
            {"truncated": False, "tree": [{"path": script_path, "mode": "100644", "type": "blob", "sha": "blobsha1"}]}
        )
        head_tree = json.dumps(
            {"truncated": False, "tree": [{"path": script_path, "mode": "100755", "type": "blob", "sha": "blobsha1"}]}
        )
        fake_gh = tmp_path / "gh"
        fake_gh.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            f'  *"pulls/1/files"*) printf \'%s\\n\' "{script_path}" ;;\n'
            '  *"actions/workflows/ci.yml/runs"*) printf \'%s\\n\' "baselinesha" ;;\n'
            f"  *\"git/trees/baselinesha?recursive=1\"*) printf '%s' '{baseline_tree}' ;;\n"
            f"  *\"git/trees/deadbeef?recursive=1\"*) printf '%s' '{head_tree}' ;;\n"
            "  *) exit 1 ;;\n"
            "esac\n"
        )
        fake_gh.chmod(0o755)
        env = {
            "EVENT_NAME": "pull_request",
            "REPO": "owner/name",
            "PR_NUMBER": "1",
            "HEAD_SHA": "deadbeef",
            "HEAD_BRANCH": "feat/x",
            "WORKFLOW_FILE": "ci.yml",
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
        }
        out = _parse_output(_run_detector("detect", **env).stdout)
        assert out == {"code": "true", "reason": "code-changed"}

    @pytest.mark.parametrize(
        ("pr_files", "head_tree_paths", "expected_reason", "expected_docs"),
        [
            # A name with a space stays one path: the selector reads one path per line.
            pytest.param(
                ["AGENTS.md", "docs/a b.md"], None, "docs-only-pr", ["AGENTS.md", "docs/a b.md"], id="docs-pr"
            ),
            # The tree comparison reads its payloads with jq; without it the detector reports baseline-unusable.
            pytest.param(
                ["sova/x.py", "AGENTS.md"],
                ["AGENTS.md"],
                "docs-only-delta",
                ["AGENTS.md"],
                id="docs-delta",
                marks=_NEEDS_JQ,
            ),
            pytest.param(["sova/x.py"], ["sova/x.py"], "code-changed", None, id="code", marks=_NEEDS_JQ),
        ],
    )
    def test_a_docs_only_verdict_records_the_doc_paths(
        self,
        tmp_path: Path,
        pr_files: list[str],
        head_tree_paths: list[str] | None,
        expected_reason: str,
        expected_docs: list[str] | None,
    ) -> None:
        """The test job runs the tests that read the docs a docs-only change touched (#1679).

        The paths go to DOC_PATHS_FILE, never into the key=value output, and only on a docs-only verdict:
        for a docs-only delta that is the delta, not the whole pull request's file list.
        """

        def tree(changed: list[str]) -> str:
            entries = [{"path": p, "mode": "100644", "type": "blob", "sha": "same"} for p in ("sova/x.py", "AGENTS.md")]
            for entry in entries:
                if entry["path"] in changed:
                    entry["sha"] = "changed"
            return json.dumps({"truncated": False, "tree": entries})

        files = "\\n".join(pr_files)
        fake_gh = tmp_path / "gh"
        fake_gh.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            f"  *\"pulls/1/files\"*) printf '{files}\\n' ;;\n"
            '  *"actions/workflows/ci.yml/runs"*) printf \'%s\\n\' "baselinesha" ;;\n'
            f"  *\"git/trees/baselinesha?recursive=1\"*) printf '%s' '{tree([])}' ;;\n"
            f"  *\"git/trees/deadbeef?recursive=1\"*) printf '%s' '{tree(head_tree_paths or [])}' ;;\n"
            "  *) exit 1 ;;\n"
            "esac\n"
        )
        fake_gh.chmod(0o755)
        doc_paths = tmp_path / "doc-paths.txt"
        env = {
            "EVENT_NAME": "pull_request",
            "REPO": "owner/name",
            "PR_NUMBER": "1",
            "HEAD_SHA": "deadbeef",
            "HEAD_BRANCH": "feat/x",
            "WORKFLOW_FILE": "ci.yml",
            "DOC_PATHS_FILE": str(doc_paths),
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
        }
        result = _run_detector("detect", **env)
        assert _parse_output(result.stdout)["reason"] == expected_reason, result.stderr
        if expected_docs is None:
            assert not doc_paths.exists()
        else:
            assert doc_paths.read_text(encoding="utf-8").splitlines() == expected_docs

    @pytest.mark.skipif(not shutil.which("jq"), reason="jq not installed")
    @pytest.mark.parametrize(
        ("renamed_from", "renamed_to", "expected_reason", "expected_docs"),
        [
            pytest.param(
                "docs/old.md",
                "docs/new.md",
                "docs-only-pr",
                ["AGENTS.md", "docs/new.md", "docs/old.md"],
                id="doc-to-doc",
            ),
            pytest.param("sova/x.py", "docs/x.md", "no-baseline", None, id="code-to-doc"),
        ],
    )
    def test_a_rename_counts_both_of_its_paths(
        self,
        tmp_path: Path,
        renamed_from: str,
        renamed_to: str,
        expected_reason: str,
        expected_docs: list[str] | None,
    ) -> None:
        """A test can still read a renamed doc's old path, and a rename from code to markdown changes code (#1679)."""
        files = tmp_path / "files.json"
        files.write_text(
            json.dumps([{"filename": renamed_to, "previous_filename": renamed_from}, {"filename": "AGENTS.md"}]),
            encoding="utf-8",
        )
        # The stub applies the detector's own --jq filter to the files payload, as `gh api` would.
        fake_gh = tmp_path / "gh"
        fake_gh.write_text(
            "#!/usr/bin/env bash\n"
            'case "$*" in\n'
            '  *"pulls/1/files"*)\n'
            '    while [ "$#" -gt 0 ]; do\n'
            f'      if [ "$1" = "--jq" ]; then jq -r "$2" "{files}"; exit; fi\n'
            "      shift\n"
            "    done\n"
            "    exit 1 ;;\n"
            "  *) exit 1 ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        fake_gh.chmod(0o755)
        doc_paths = tmp_path / "doc-paths.txt"
        env = {
            "EVENT_NAME": "pull_request",
            "REPO": "owner/name",
            "PR_NUMBER": "1",
            "HEAD_SHA": "deadbeef",
            "HEAD_BRANCH": "feat/x",
            "WORKFLOW_FILE": "ci.yml",
            "DOC_PATHS_FILE": str(doc_paths),
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
        }
        result = _run_detector("detect", **env)
        assert _parse_output(result.stdout)["reason"] == expected_reason, result.stderr
        if expected_docs is None:
            assert not doc_paths.exists()
        else:
            assert sorted(doc_paths.read_text(encoding="utf-8").splitlines()) == expected_docs

    @pytest.mark.parametrize("missing", ["REPO", "PR_NUMBER", "HEAD_SHA", "HEAD_BRANCH", "WORKFLOW_FILE"])
    def test_missing_configuration_fails_open(self, missing: str) -> None:
        """A missing variable must run the suite, never skip it."""
        env = {
            "EVENT_NAME": "pull_request",
            "REPO": "owner/name",
            "PR_NUMBER": "1",
            "HEAD_SHA": "deadbeef",
            "HEAD_BRANCH": "feat/x",
            "WORKFLOW_FILE": "ci.yml",
        }
        env[missing] = ""
        out = _parse_output(_run_detector("detect", **env).stdout)
        assert out == {"code": "true", "reason": "bad-input"}

    def test_only_documented_reasons_can_skip(self) -> None:
        """code=false must be reachable from exactly three reason tokens.

        Anything else silently skipping the suite would be a correctness hole,
        so the script's emit sites are pinned here.
        """
        text = DETECTOR.read_text()
        skipping = set(re.findall(r"emit false (\S+)", text))
        assert skipping == {"docs-only-pr", "docs-only-delta", "identical"}

    def test_delta_compares_trees_not_commit_topology(self) -> None:
        """Documentation reaches a branch as an amend, which is a SIBLING.

        `git commit --amend` plus a force-push produces a commit with the same
        parent as the one that was tested, not a descendant. Every
        commit-topology test therefore reports "diverged" on exactly the case
        this optimization exists to catch, and the compare API (always
        three-dot, so it walks back to the merge base) reports the whole
        amended commit rather than what the amend changed. Only a tree
        comparison answers the real question.
        """
        text = DETECTOR.read_text()
        assert "git/trees/${sha}?recursive=1" in text
        # The commit-topology primitives must not creep back in.
        assert "/compare/" not in text
        assert "diverged" not in text.split("usage()")[-1].split("EOF\n}")[-1]

    def test_truncated_tree_fails_open(self) -> None:
        """A truncated listing cannot prove that nothing else changed."""
        text = DETECTOR.read_text()
        assert "truncated" in text
        assert 'if [ "$truncated" != "false" ]; then' in text

    def test_unreadable_tree_fails_open(self) -> None:
        text = DETECTOR.read_text()
        assert 'if ! baseline_tree="$(fetch_tree "$baseline")" || [ -z "$baseline_tree" ]; then' in text
        assert 'if ! head_tree="$(fetch_tree "$HEAD_SHA")" || [ -z "$head_tree" ]; then' in text

    def test_delta_is_a_symmetric_difference_of_path_and_blob(self) -> None:
        """A path is changed iff its (path, blob sha) pair appears in one tree.

        This catches additions, removals and content changes in one pass.
        """
        text = DETECTOR.read_text()
        assert "sort | uniq -u | cut -f1 | sort -u" in text

    def test_uses_api_not_local_git(self) -> None:
        """The script must not read a working tree.

        Its caller fetches just this one file from the base branch rather than
        checking the repository out, which only works while every lookup goes
        through the API. Reading the workspace would also make it unsafe to
        reuse from a secret-holding workflow, where the checkout is
        fork-controlled content.
        """
        text = DETECTOR.read_text()
        assert "git diff" not in text
        assert "git log" not in text
        assert "git rev-" not in text

    def test_json_is_never_passed_through_echo(self) -> None:
        """`echo` expands backslash escapes in some shells.

        The tree payload is full of them, and an expanded \\n turns valid JSON
        into a parse error. Every JSON hop must use printf.
        """
        text = DETECTOR.read_text()
        assert 'echo "$json"' not in text
        assert "printf '%s' \"$json\"" in text


# ---------------------------------------------------------------------------
# CI workflow wiring
# ---------------------------------------------------------------------------


def _steps(ci_text: str, job: str) -> list[dict]:
    return yaml.safe_load(ci_text)["jobs"][job]["steps"]


def _step(ci_text: str, job: str, name: str) -> dict:
    [step] = [step for step in _steps(ci_text, job) if step.get("name") == name]
    return step


_TOKEN_RE = re.compile(r"\s*(&&|\|\||==|!=|!|[(),]|'(?:[^']|'')*'|[\w.*-]+)")
_STATUS_FUNCTION_RE = re.compile(r"\b(always|cancelled|failure|success)\(\)")


def _as_text(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def _lookup(path: str, context: dict) -> object:
    """A context property (`github.event.pull_request.labels.*.name`); a missing one is "", as on GitHub."""
    assert path.split(".")[0] in context, (
        f"{path}: not a context this job has (true, false, null and numbers are not read)"
    )
    value: object = context
    for part in path.split("."):
        if part == "*":
            continue
        if isinstance(value, list):
            value = [item[part] for item in value]
        else:
            value = value.get(part, "") if isinstance(value, dict) else ""
    return value


def _evaluate(expression: str, context: dict) -> object:
    """The value of a GitHub Actions expression, for the syntax ci.yml uses.

    `&&` binds tighter than `||`, both return an operand, and text compares without case.
    """
    tokens: list[str] = []
    rest = expression.strip()
    while rest:
        match = _TOKEN_RE.match(rest)
        assert match, f"cannot read the expression at: {rest}"
        tokens.append(match.group(1))
        rest = rest[match.end() :].strip()

    def contains(where: object, what: object) -> bool:
        items = [_as_text(item).casefold() for item in where] if isinstance(where, list) else _as_text(where).casefold()
        return _as_text(what).casefold() in items

    functions: dict[str, Callable[..., object]] = {
        "contains": contains,
        "format": lambda template, *values: template.format(*values),
        "fromJSON": json.loads,
        "always": lambda: True,
        "cancelled": lambda: False,
        "success": lambda: not context["failed"],
    }

    def take(*wanted: str) -> bool:
        return bool(tokens) and tokens[0] in wanted and bool(tokens.pop(0))

    def either() -> object:
        value = both()
        while take("||"):
            right = both()
            value = value or right
        return value

    def both() -> object:
        value = comparison()
        while take("&&"):
            right = comparison()
            value = value and right
        return value

    def comparison() -> object:
        left = operand()
        operator = tokens[0] if tokens else ""
        if not take("==", "!="):
            return left
        right = operand()
        # GitHub compares a boolean with text as numbers, so `matrix.coverage == 'true'` is never true there.
        assert isinstance(left, str), f"compares a value that is not text: {expression}"
        assert isinstance(right, str), f"compares a value that is not text: {expression}"
        return (left.casefold() == right.casefold()) is (operator == "==")

    def operand() -> object:
        if take("!"):
            return not operand()
        if take("("):
            value = either()
            assert take(")"), expression
            return value
        token = tokens.pop(0)
        if token.startswith("'"):
            return token[1:-1].replace("''", "'")
        if not take("("):
            return _lookup(token, context)
        arguments = []
        while not take(")"):
            arguments.append(either())
            take(",")
        return functions[token](*arguments)

    value = either()
    assert not tokens, f"trailing tokens in {expression}: {tokens}"
    return value


def _render(template: object, context: dict) -> str:
    """*template* with each `${{ }}` replaced by its value."""
    return re.sub(r"\$\{\{(.*?)\}\}", lambda m: _as_text(_evaluate(m.group(1), context)), _as_text(template))


def _condition_holds(step: dict, context: dict) -> bool:
    condition = _as_text(step.get("if", "success()")).removeprefix("${{").removesuffix("}}")
    if not _STATUS_FUNCTION_RE.search(condition):
        condition = f"success() && ({condition})"
    return bool(_evaluate(condition, context))


HEAD_SHA = "d" * 40
BASELINE_SHA = "e" * 40


def _event(name: str = "pull_request", *, action: str = "synchronize", labels: tuple[str, ...] = ()) -> dict:
    """The `github` context of one event: a push to main, or a pull request event with *labels* on the PR."""
    github = {"event_name": name, "workflow": "CI", "repository": "o/r", "run_id": "77", "sha": HEAD_SHA}
    if name == "push":
        return {**github, "ref": "refs/heads/main", "event": {}}
    pull = {
        "number": 5,
        "head": {"sha": HEAD_SHA},
        "base": {"sha": "f" * 40},
        "labels": [{"name": label} for label in labels],
    }
    event = {"action": action, "pull_request": pull}
    # On a pull request github.sha is the merge commit, which no step may test.
    return {**github, "ref": "refs/pull/5/merge", "head_ref": "feat/x", "sha": "9" * 40, "event": event}


# What stands in for scripts/affected_tests.py in the checked-out tree.
SELECTORS = {
    "two-files": "print('tests/test_a.py\\ntests/test_b.py')",
    "nothing": "",
    "whole-suite": "print('tests/')",
    "fails": "print('tests/test_a.py'); raise SystemExit(2)",
}

# The programs the job starts. Each records what it was asked to run; `gh` answers from files, through the real jq.
_JOB_PROGRAMS = {
    "gh": """
case "$*" in
  *"/contents/.github/scripts/detect-code-changes.sh"*) answer=detector ;;
  *"/pulls/5/files"*) answer=files ;;
  *"/actions/workflows/ci.yml/runs"*) answer=runs ;;
  *"/git/trees/"*) answer="tree-$(sed -E 's|.*/git/trees/([0-9a-f]+).*|\\1|' <<<"$*")" ;;
  *) exit 1 ;;
esac
[ -f "$ANSWERS/$answer" ] || exit 1
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--jq" ]; then exec jq -r "$2" "$ANSWERS/$answer"; fi
  shift
done
cat "$ANSWERS/$answer"
""",
    "make": """
echo "make $*" >> "$COMMANDS"
case "$*" in *TEST_CI_COVERAGE=*) ;; *) echo full > coverage.xml ;; esac
exit "$SUITE_STATUS"
""",
    "python": """
if [ "$1 $2" = "-m pip" ]; then exit 0; fi
shift 2
echo "pytest $*" >> "$COMMANDS"
case "$*" in *--cov-report=xml*) echo partial > coverage.xml ;; esac
exit "$SELECTED_STATUS"
""",
    "git": """
[ "$*" = "ls-files tests" ] && exec find tests -type f
exit 1
""",
    "uv": "exit 0\n",
    "pip": "exit 0\n",
}


@dataclass
class JobRun:
    name: str
    conclusion: str
    commands: list[str]  # every test command the job started, in order
    summary: str
    tested_ref: str  # the ref it checked out
    coverage: str  # what the coverage-xml artifact holds: a "full" or "partial" report, and the name of each marker


@pytest.fixture(scope="module")
def bin_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The stubbed programs, written once: macOS scans every new executable the first time it starts."""
    directory = tmp_path_factory.mktemp("job-programs")
    for program, body in _JOB_PROGRAMS.items():
        (directory / program).write_text(f"#!/usr/bin/env bash\n{body}", encoding="utf-8")
        (directory / program).chmod(0o755)
    return directory


@pytest.fixture
def run_test_job(ci_text: str, tmp_path: Path, bin_dir: Path) -> Callable[..., JobRun]:
    """Run ci.yml's python-test job step by step: its real conditions, scripts and detector, with stubbed programs."""
    job = yaml.safe_load(ci_text)["jobs"]["python-test"]
    workspace, answers = tmp_path / "workspace", tmp_path / "answers"
    for directory in (workspace, answers):
        directory.mkdir()
    commands, summary, output = tmp_path / "commands", tmp_path / "summary", tmp_path / "output"
    commands.touch()
    summary.touch()

    def tree(changed: str) -> dict:
        entries = [("sova/x.py", "1"), ("AGENTS.md", changed)]
        blobs = [{"path": path, "mode": "100644", "type": "blob", "sha": sha} for path, sha in entries]
        return {"truncated": False, "tree": blobs}

    def run(
        github: dict,
        *,
        python: str = "3.12",
        files: list[dict] | None = None,
        green_head: str = "",
        detector: bool = True,
        checkout: dict[str, str] | None = None,
        selector: str = "two-files",
        selected_status: int = 0,
        suite_status: int = 0,
    ) -> JobRun:
        """*green_head* is the head of the branch's last green run, *files* the PR's files (None: a code change)."""
        content = base64.b64encode(DETECTOR.read_bytes()).decode()
        payloads = {
            "detector": {"content": content} if detector else None,
            "files": [{"filename": "sova/x.py"}] if files is None else files,
            "runs": {"workflow_runs": [{"head_sha": green_head}] if green_head else []},
            f"tree-{HEAD_SHA}": tree("new"),
            f"tree-{BASELINE_SHA}": tree("old"),
        }
        for name, payload in payloads.items():
            if payload is not None:
                (answers / name).write_text(json.dumps(payload), encoding="utf-8")
        legs = _evaluate(job["strategy"]["matrix"]["include"].strip("${} "), {"github": github})
        [leg] = [leg for leg in legs if leg["python-version"] == python]
        context: dict = {"github": github, "matrix": leg, "steps": {}, "failed": False}
        context |= {"runner": {"temp": str(tmp_path)}, "secrets": {"GITHUB_TOKEN": "t"}}
        context["env"] = {key: _render(value, context) for key, value in job.get("env", {}).items()}
        environment = {
            **os.environ,
            **context["env"],
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(summary),
            "ANSWERS": str(answers),
            "COMMANDS": str(commands),
            "SUITE_STATUS": str(suite_status),
            "SELECTED_STATUS": str(selected_status),
        }
        tested_ref = coverage = ""
        for step in job["steps"]:
            if not _condition_holds(step, context):
                continue
            ok, outputs = True, {}
            action = step.get("uses", "").partition("@")[0]
            if action == "actions/checkout":
                tested_ref = _render(step["with"]["ref"], context)
                tree_at_ref = {
                    ".github/scripts/rerun-failed-tests.sh": f'#!/bin/sh\nexec "{bin_dir}/make" re-run "$@"\n',
                    "scripts/affected_tests.py": SELECTORS[selector],
                    **{f"tests/{name}": "" for name in ("conftest.py", "test_a.py", "test_b.py", "sub/test_c.py")},
                    **(checkout or {}),
                }
                for name, body in tree_at_ref.items():
                    (workspace / name).parent.mkdir(parents=True, exist_ok=True)
                    (workspace / name).write_text(body, encoding="utf-8")
                    (workspace / name).chmod(0o755)
            elif action == "actions/upload-artifact":
                found = [workspace / name for name in step["with"]["path"].split() if (workspace / name).exists()]
                ok = bool(found)
                coverage = ",".join(f.name if f.suffix == ".marker" else f.read_text().strip() for f in found)
            elif "run" in step:
                output.write_text("", encoding="utf-8")
                own = {key: _render(value, context) for key, value in step.get("env", {}).items()}
                result = subprocess.run(
                    ["bash", "-e", "-c", _render(step["run"], context)],
                    cwd=workspace,
                    env={**environment, **own, "GITHUB_OUTPUT": str(output)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                ok, outputs = result.returncode == 0, _parse_output(output.read_text(encoding="utf-8"))
            context["steps"][step.get("id", "")] = {"outputs": outputs}
            if not ok and not step.get("continue-on-error"):
                context["failed"] = True

        return JobRun(
            name=_render(job["name"], context),
            conclusion="failure" if context["failed"] else "success",
            commands=commands.read_text(encoding="utf-8").splitlines(),
            summary=summary.read_text(encoding="utf-8"),
            tested_ref=tested_ref,
            coverage=coverage,
        )

    return run


class TestCIWorkflowGate:
    def test_a_pull_request_runs_two_jobs(self, ci_text: str) -> None:
        """GitHub rounds every job up to a whole minute, so the small checks share one job (#1679).

        The only other job, main-red-alert, runs on a failed push to main alone.
        """
        jobs = yaml.safe_load(ci_text)["jobs"]
        assert set(jobs) == {"checks", "python-test", "main-red-alert"}
        assert "github.event_name == 'push'" in jobs["main-red-alert"]["if"]

    def test_required_job_names_are_present(self, ci_text: str) -> None:
        """The main-protection ruleset requires "Static Checks" and "Python Tests" by exact string (#1679)."""
        jobs = yaml.safe_load(ci_text)["jobs"]
        assert jobs["checks"]["name"] == "Static Checks"
        # The name references the matrix, so GitHub appends no "(<matrix values>)" to it.
        assert "matrix.python-version" in jobs["python-test"]["name"]

    def test_required_jobs_have_no_job_level_condition(self, ci_text: str) -> None:
        """A required check skipped at the job level never reports, stranding every pull request."""
        jobs = yaml.safe_load(ci_text)["jobs"]
        for job in DETECTING_CI_JOBS:
            assert "if" not in jobs[job], f"{job} must run on every event"
            assert "needs" not in jobs[job], f"{job} must not wait on, or be skipped with, another job"
            assert "continue-on-error" not in jobs[job], f"a red {job} must fail the run"

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_job_uses_the_shared_detector(self, ci_text: str, job: str) -> None:
        block = _job_block(ci_text, job)
        assert '"$DETECTOR" detect' in block
        assert "WORKFLOW_FILE: ci.yml" in block
        # The baseline lookup needs actions:read.
        assert "actions: read" in block

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_detector_is_fetched_from_base_not_head(self, ci_text: str, job: str) -> None:
        """A fork must not be able to edit the script that gates its own tests.

        The script is fetched from the base branch through the contents API into RUNNER_TEMP before anything
        is checked out (the script only ever calls gh api, so a checkout would buy nothing).
        """
        block = _job_block(ci_text, job)
        assert "contents/.github/scripts/detect-code-changes.sh?ref=${BASE_SHA}" in block
        assert "BASE_SHA: ${{ github.event.pull_request.base.sha || github.sha }}" in block
        assert "${RUNNER_TEMP}/detect-code-changes.sh" in block
        assert block.index("contents/.github/scripts/detect-code-changes.sh") < block.index("actions/checkout")

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_detector_fetch_failure_falls_back_to_full_suite(self, ci_text: str, job: str) -> None:
        """A fetch failure (e.g. this script's own introducing PR) must run the suite, not fail the job."""
        block = _job_block(ci_text, job)
        assert "reason=detector-unavailable" in block
        assert 'echo "code=true" >> "$GITHUB_OUTPUT"' in block

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_gating_fails_open(self, ci_text: str, job: str) -> None:
        """Gating must never be expressed as `== 'true'`.

        A failed detector step leaves the output empty, not 'false'. A `== 'true'` test would then skip the real
        work; a `!= 'false'` test runs it.
        """
        block = _job_block(ci_text, job)
        assert "steps.decide.outputs.code != 'false'" in block
        assert "outputs.code == 'true'" not in block

    @pytest.mark.parametrize("name", UNGATED_CHECK_STEPS)
    def test_ungated_checks_never_consult_the_detector(self, ci_text: str, name: str) -> None:
        assert "steps.decide" not in str(_step(ci_text, "checks", name).get("if", ""))

    def test_each_check_reports_after_an_earlier_one_failed(self, ci_text: str) -> None:
        """One job runs every check, so a red step must not hide the result of the next one."""
        steps = _steps(ci_text, "checks")
        first_check = next(i for i, step in enumerate(steps) if step.get("name") == "Install ShellCheck")
        for step in steps[first_check:]:
            if step.get("name", "").startswith("Documentation-only"):
                continue
            assert "!cancelled()" in str(step.get("if", "")), f"{step.get('name') or step.get('uses')}"

    def test_code_checks_skip_only_on_a_docs_only_verdict(self, ci_text: str) -> None:
        """Python setup is the one gate: every Ruff, import-contract and wheel step needs a step after it."""
        python = next(step for step in _steps(ci_text, "checks") if step.get("id") == "python")
        assert python["if"] == "${{ !cancelled() && steps.decide.outputs.code != 'false' }}"
        assert "steps.python.outcome == 'success'" in _step(ci_text, "checks", "Install lint and build tools")["if"]

    def test_lint_and_build_tools_are_pinned(self, ci_text: str) -> None:
        """A new Ruff, build or ShellCheck release must not turn a required check red with no commit (#1679)."""
        script = _step(ci_text, "checks", "Install lint and build tools")["run"]
        assert 'pip install -c "$RUNNER_TEMP/constraints.txt" ruff' in script
        assert "uv export --locked --extra dev" in script
        assert re.search(r"'build==\d+\.\d+(\.\d+)?'", script)
        assert "apt-get install" not in ci_text
        assert not re.search(r"pip install (--upgrade )?(ruff|build)\b", ci_text)
        shellcheck = _step(ci_text, "checks", "Install ShellCheck")
        assert re.fullmatch(r"[0-9a-f]{64}", shellcheck["env"]["SHELLCHECK_SHA256"])
        assert "sha256sum -c -" in shellcheck["run"]
        assert "set -euo pipefail" in shellcheck["run"]

    def test_test_bash_runs_in_ci(self, ci_text: str) -> None:
        """AGENTS.md says CI enforces --help on every script; `make test-bash` is what enforces it."""
        assert _step(ci_text, "checks", "ShellCheck and --help on bash scripts")["run"] == "make test-bash"

    def test_base_branch_fetch_is_not_swallowed(self, ci_text: str) -> None:
        """The diff invariants fail on an unreadable origin/main (#1679), so the fetch must fail by name."""
        script = _step(ci_text, "checks", "Fetch base branch")["run"]
        assert "git fetch origin +main:refs/remotes/origin/main" in script
        assert "|| true" not in script

    def test_only_a_newer_push_to_the_same_branch_cancels_a_run(self, ci_text: str) -> None:
        """Every commit on main gets its own run: a shared group replaced a pending push run (#1679).

        So does every label (#1746): in the branch's group it would cancel the push's run, or be cancelled by it,
        and `sova pr wait-ci` would read the cancelled check on the same head.
        """
        concurrency = yaml.safe_load(ci_text)["concurrency"]

        def group(github: dict, **overrides: str) -> str:
            return _render(concurrency["group"], {"github": {**github, **overrides}})

        assert concurrency["cancel-in-progress"] == "${{ github.event_name != 'push' }}"
        assert group(_event("push"), sha="1") != group(_event("push"), sha="2")
        opened, pushed = _event(action="opened"), _event(labels=(FULL_SUITE_LABEL,))
        assert group(opened, run_id="1") == group(pushed, run_id="2")
        labeled = _event(action="labeled", labels=(FULL_SUITE_LABEL,))
        assert len({group(opened), group(labeled, run_id="1"), group(labeled, run_id="2")}) == 3

    def test_python_test_checks_out_the_pr_head_not_the_merge_commit(self, ci_text: str) -> None:
        """Coverage must be measured on the revision SonarCloud analyzes.

        sonarcloud.yml analyzes workflow_run.head_sha (the PR head), while the
        default `pull_request` checkout is the synthetic merge commit.
        Measuring on the merge tree and reporting against the head tree hands
        Sonar line numbers from a revision it never analyzed.
        """
        block = _job_block(ci_text, "python-test")
        assert "ref: ${{ github.event.pull_request.head.sha || github.sha }}" in block

    def test_coverage_artifact_is_published_on_every_run(self, ci_text: str) -> None:
        """The docs-only path uploads a marker instead of skipping the upload.

        sonarcloud.yml has to tell "CI deliberately produced no coverage" from
        "the artifact could not be downloaded", and a missing artifact cannot
        distinguish them. The upload is restricted to one matrix leg (so two
        legs cannot race to publish the same artifact name), but that gate
        must be the matrix leg, never the detector's verdict.
        """
        upload = _step(ci_text, "python-test", "Upload coverage report")
        assert upload["if"] == "matrix.coverage", "only the leg that measured coverage uploads it"
        assert upload["with"]["path"].split() == ["coverage.xml", "no-coverage.marker"]
        marker = _step(ci_text, "python-test", "Write the no-coverage marker (documentation-only change)")
        # A selector failure ran the full suite (`full`), which measured coverage: no marker then.
        expected = "steps.decide.outputs.code == 'false' && steps.doc-tests.outputs.full != 'true' && matrix.coverage"
        assert marker["if"] == expected

    def test_missing_coverage_fails_the_upload_rather_than_passing_silently(self, ci_text: str) -> None:
        """Neither path existing means tests ran and produced nothing."""
        block = _job_block(ci_text, "python-test")
        assert "if-no-files-found: error" in block
        assert "if-no-files-found: ignore" not in block

    def test_a_docs_only_change_runs_the_tests_that_read_the_docs(self, ci_text: str) -> None:
        """Tests cap and check repository docs, so a docs-only change still runs them (#1679)."""
        decide = _step(ci_text, "python-test", "Detect code changes")["run"]
        assert 'export DOC_PATHS_FILE="${RUNNER_TEMP}/doc-paths.txt"' in decide
        assert 'echo "doc_paths=$DOC_PATHS_FILE" >> "$GITHUB_OUTPUT"' in decide
        select = _step(ci_text, "python-test", "Select the tests that read the changed docs")
        assert select["if"] == "steps.decide.outputs.code == 'false' && steps.decide.outputs.doc_paths != ''"
        assert 'scripts/affected_tests.py --files "$DOC_PATHS"' in select["run"]
        run = _step(ci_text, "python-test", "Run the tests that read the changed docs")
        assert run["if"] == "steps.doc-tests.outputs.selected == 'true'"
        assert "--cov" not in run["run"]
        # Only a selection of this pull request's tests, or a docs-only verdict, may take the whole suite's place.
        code_change = "(steps.decide.outputs.code != 'false' && steps.pr-tests.outputs.selected != 'true')"
        full_suite = f"{code_change} || steps.doc-tests.outputs.full == 'true'"
        assert _step(ci_text, "python-test", "Run tests")["if"] == full_suite

    @pytest.mark.parametrize(
        ("verdict", "writes_list", "expected_code", "expected_reason"),
        [
            pytest.param("docs-only-pr", True, "false", "docs-only-pr", id="docs-only-with-a-list"),
            pytest.param("docs-only-pr", False, "true", "doc-paths-unavailable", id="docs-only-without-a-list"),
            pytest.param("docs-only-delta", False, "true", "doc-paths-unavailable", id="delta-without-a-list"),
            pytest.param("identical", False, "false", "identical", id="identical-needs-no-list"),
        ],
    )
    def test_a_docs_only_verdict_without_a_doc_list_runs_the_full_suite(
        self,
        ci_text: str,
        tmp_path: Path,
        verdict: str,
        writes_list: bool,
        expected_code: str,
        expected_reason: str,
    ) -> None:
        """Skipping the suite needs the list that selects the tests the docs still owe (#1679)."""
        detector = tmp_path / "detector"
        write = 'printf "AGENTS.md\\n" > "$DOC_PATHS_FILE"\n' if writes_list else ""
        script = f"#!/usr/bin/env bash\n{write}printf 'code=false\\nreason={verdict}\\n'\n"
        detector.write_text(script, encoding="utf-8")
        detector.chmod(0o755)
        output = tmp_path / "output"
        output.touch()
        result = subprocess.run(
            ["bash", "-c", _step(ci_text, "python-test", "Detect code changes")["run"]],
            env={**os.environ, "DETECTOR": str(detector), "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(output)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        out = _parse_output(output.read_text(encoding="utf-8"))
        assert out["code"] == expected_code
        assert out["reason"] == expected_reason

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_a_crashing_detector_runs_everything(self, ci_text: str, tmp_path: Path, job: str) -> None:
        """Every outcome the detector handles prints a verdict, so a non-zero exit is a crash: run, do not fail."""
        detector = tmp_path / "detector"
        detector.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        detector.chmod(0o755)
        output = tmp_path / "output"
        output.touch()
        result = subprocess.run(
            ["bash", "-c", _step(ci_text, job, "Detect code changes")["run"]],
            env={**os.environ, "DETECTOR": str(detector), "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(output)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        out = _parse_output(output.read_text(encoding="utf-8"))
        assert out["code"] == "true"
        assert out["reason"] == "detector-failed"

    def test_a_failing_selector_runs_the_full_suite(self, ci_text: str, tmp_path: Path) -> None:
        """A PR head cut before the selector took --files has one that exits 2; that must not fail Python Tests."""
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts" / "affected_tests.py").write_text("import sys\nsys.exit(2)\n", encoding="utf-8")
        doc_paths = tmp_path / "doc-paths.txt"
        doc_paths.write_text("AGENTS.md\n", encoding="utf-8")
        output = tmp_path / "output"
        output.touch()
        result = subprocess.run(
            ["bash", "-c", _step(ci_text, "python-test", "Select the tests that read the changed docs")["run"]],
            cwd=tmp_path,
            env={
                **os.environ,
                "DOC_PATHS": str(doc_paths),
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        # `full` runs `make test-ci` with its duration budget and coverage floor, never a bare pytest of tests/.
        assert _parse_output(output.read_text(encoding="utf-8")) == {"full": "true"}

    def test_a_whole_suite_selection_runs_the_full_suite(self, ci_text: str, tmp_path: Path) -> None:
        """`tests/` (a doc mapped to everything, or a list the selector could not read) is a code change's run."""
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts" / "affected_tests.py").write_text("print('tests/')\n", encoding="utf-8")
        doc_paths = tmp_path / "doc-paths.txt"
        doc_paths.write_text(".github/workflows/README.md\n", encoding="utf-8")
        output = tmp_path / "output"
        output.touch()
        result = subprocess.run(
            ["bash", "-c", _step(ci_text, "python-test", "Select the tests that read the changed docs")["run"]],
            cwd=tmp_path,
            env={
                **os.environ,
                "DOC_PATHS": str(doc_paths),
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert _parse_output(output.read_text(encoding="utf-8")) == {"full": "true"}

    @pytest.mark.parametrize("job", DETECTING_CI_JOBS)
    def test_a_detector_that_cannot_be_made_executable_runs_everything(
        self, ci_text: str, tmp_path: Path, job: str
    ) -> None:
        """A failed chmod publishes an empty path, which runs the full suite, instead of ending the step."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, body in (("gh", "printf 'IyEvYmluL3NoCg=='\n"), ("chmod", "exit 1\n")):
            (bin_dir / name).write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
            (bin_dir / name).chmod(0o755)
        script = _step(ci_text, job, "Fetch the detector from the base branch")["run"]
        output = tmp_path / "output"
        output.touch()
        result = subprocess.run(
            ["bash", "-c", script.replace("${{ github.repository }}", "o/r")],
            env={
                **os.environ,
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "BASE_SHA": "abc",
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_OUTPUT": str(output),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert _parse_output(output.read_text(encoding="utf-8")) == {"path": ""}

    def test_secrets_are_scanned_before_any_pull_request_code_runs(self, ci_text: str) -> None:
        """A script or Make target from the pull request could change the history or runner state gitleaks reads."""
        names = [step.get("name") or step.get("uses", "") for step in _steps(ci_text, "checks")]
        before = names[: names.index("Run gitleaks")]
        assert [name for name in before if not name.startswith("actions/checkout@")] == [
            "Fetch the detector from the base branch",
            "Detect code changes",
            "Fetch base branch",
            "Install gitleaks",
        ]

    def test_python_test_matrix_adds_3_14_on_push_to_main_only(self, ci_text: str) -> None:
        """A pull request pays for one interpreter; the second runs where a break still reaches main-red-alert.

        Pull requests trigger CI several times each, and the 3.14 leg failed on its own once in 289
        pull request runs (December 2026, #1695), so it runs on the push to main instead.
        """
        block = _job_block(ci_text, "python-test")
        main_legs = '[{"python-version":"3.12","coverage":true},{"python-version":"3.14","coverage":false}]'
        assert f"github.event_name == 'push' && github.ref == 'refs/heads/main' && '{main_legs}'" in block
        # Every other event (a pull request) keeps a single leg, and that leg still measures coverage.
        assert '|| \'[{"python-version":"3.12","coverage":true}]\'' in block
        # A failing leg on main has to reach the alert, which reads the result of every job it needs.
        assert "python-test" in yaml.safe_load(ci_text)["jobs"]["main-red-alert"]["needs"]


FULL_RUN = "make test-ci"
SELECTED_RUN = "pytest tests/test_a.py tests/test_b.py -n auto -q --cov=sova --cov-report=xml --timeout=60"
DOCS_ONLY = [{"filename": "AGENTS.md"}]
_NEEDS_MAPFILE = pytest.mark.skipif(
    not shutil.which("bash")
    or subprocess.run(["bash", "-c", "type mapfile"], capture_output=True, check=False).returncode != 0,
    reason="the steps that run selected files need bash 4 (mapfile)",
)


class TestFullSuiteGateWiring:
    """The gate (#1746): the ruleset requires "Python Tests", so only a run of the whole suite may carry that name.

    These tests read the workflow in Python alone, so no missing program may skip them.
    """

    def test_a_label_starts_a_run(self, ci_text: str) -> None:
        # YAML 1.1 reads the key `on` as a boolean.
        triggers = yaml.safe_load(ci_text)[True]
        assert set(triggers["pull_request"]["types"]) == {"opened", "synchronize", "reopened", "labeled"}
        assert triggers["push"] == {"branches": ["main"]}

    @pytest.mark.parametrize(
        ("github", "python", "expected"),
        [
            pytest.param(_event("push"), "3.12", "Python Tests", id="push-3.12"),
            pytest.param(_event("push"), "3.14", "Python Tests (py3.14)", id="push-3.14"),
            pytest.param(_event(labels=(FULL_SUITE_LABEL,)), "3.12", "Python Tests", id="label-on"),
            pytest.param(_event(labels=("bug", "FULL-CI")), "3.12", "Python Tests", id="label-in-another-case"),
            pytest.param(_event(), "3.12", "Python Tests (selected)", id="no-label"),
            pytest.param(
                _event(action="labeled", labels=("bug", "full-ci-later")),
                "3.12",
                "Python Tests (selected)",
                id="other-labels",
            ),
        ],
    )
    def test_the_required_name_goes_with_the_whole_suite(
        self, ci_text: str, github: dict, python: str, expected: str
    ) -> None:
        """The name and the switch every step reads are two expressions: a run named for the suite must have it on."""
        job = yaml.safe_load(ci_text)["jobs"]["python-test"]
        context = {"github": github, "matrix": {"python-version": python}}
        assert _render(job["name"], context) == expected
        full_suite = _render(job["env"]["FULL_SUITE"], context)
        assert full_suite == ("false" if expected == "Python Tests (selected)" else "true")

    def test_the_selected_run_keeps_the_duration_budget(self, ci_text: str) -> None:
        budget = _step(ci_text, "python-test", "Run tests")["env"]
        assert _step(ci_text, "python-test", "Run the selected tests")["env"] == budget

    def test_dependabot_adds_no_label(self) -> None:
        """Every label on a pull request starts a run, and Dependabot adds two by default."""
        config = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
        labels = {update["package-ecosystem"]: update.get("labels") for update in config["updates"]}
        assert labels == dict.fromkeys(labels, [])


@_NEEDS_JQ
@_NEEDS_MAPFILE
class TestWhichTestsARunExecutes:
    """The gate (#1746), run step by step: which tests each event executes, and what the run says about it."""

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param({}, id="code-change"),
            pytest.param({"action": "synchronize"}, id="a-later-push"),
            pytest.param({"suite_status": 1}, id="red-suite"),
            pytest.param({"green_head": HEAD_SHA}, id="head-already-green-on-selected-tests"),
            pytest.param({"green_head": BASELINE_SHA}, id="docs-on-top-of-a-green-head"),
            pytest.param({"files": DOCS_ONLY}, id="docs-only-pull-request"),
            pytest.param({"files": []}, id="unreadable-file-list"),
            pytest.param({"detector": False}, id="no-detector"),
        ],
    )
    def test_with_the_label_the_whole_suite_decides(self, run_test_job: Callable[..., JobRun], state: dict) -> None:
        """Neither the docs-only detector, whose baseline can be a green selected run, nor the selector has a say."""
        state = {"action": "labeled", "suite_status": 0, **state}
        run = run_test_job(_event(action=state.pop("action"), labels=(FULL_SUITE_LABEL,)), **state)
        assert run.name == "Python Tests"
        assert run.commands == [FULL_RUN]
        assert run.tested_ref == HEAD_SHA
        assert "Selected run" not in run.summary
        expected = ("failure", "") if state["suite_status"] else ("success", "full")
        assert (run.conclusion, run.coverage) == expected

    def test_without_the_label_a_head_already_green_runs_nothing(self, run_test_job: Callable[..., JobRun]) -> None:
        """What the label must not inherit: the detector calls this head identical to its own green selected run."""
        run = run_test_job(_event(action="labeled", labels=("bug",)), green_head=HEAD_SHA)
        assert (run.name, run.commands) == ("Python Tests (selected)", [])
        assert run.summary == "Selected run: 0 test files, this tree already passed (identical).\n"

    @pytest.mark.parametrize(
        ("python", "expected", "suite_status"),
        [("3.12", "make re-run", 0), ("3.12", "make re-run", 1), ("3.14", "make re-run TEST_CI_COVERAGE=", 0)],
    )
    def test_a_push_to_main_runs_the_whole_suite_on_both_versions(
        self, run_test_job: Callable[..., JobRun], python: str, expected: str, suite_status: int
    ) -> None:
        run = run_test_job(_event("push"), python=python, suite_status=suite_status)
        assert run.commands == [expected]
        assert run.tested_ref == HEAD_SHA
        assert run.conclusion == ("failure" if suite_status else "success")

    @pytest.mark.parametrize(("selected_status", "coverage"), [(0, "partial"), (1, "")])
    def test_without_the_label_only_the_selected_files_run(
        self, run_test_job: Callable[..., JobRun], selected_status: int, coverage: str
    ) -> None:
        run = run_test_job(_event(), selected_status=selected_status)
        assert run.name == "Python Tests (selected)"
        assert run.commands == [SELECTED_RUN]
        assert run.tested_ref == HEAD_SHA
        assert run.conclusion == ("failure" if selected_status else "success")
        assert "Selected run: 2 of 3 test files" in run.summary
        assert run.coverage == coverage

    @pytest.mark.parametrize(
        ("state", "before"),
        [
            pytest.param({"selector": "fails"}, [], id="selector-fails"),
            pytest.param({"selector": "nothing"}, [], id="selector-prints-nothing"),
            pytest.param({"selector": "whole-suite"}, [], id="selector-prints-tests"),
            pytest.param({"files": []}, [], id="empty-file-list"),
            pytest.param({"selected_status": 5}, [SELECTED_RUN], id="selected-files-collect-no-test"),
        ],
    )
    def test_without_a_usable_selection_the_whole_suite_runs(
        self, run_test_job: Callable[..., JobRun], state: dict, before: list[str]
    ) -> None:
        run = run_test_job(_event(), **state)
        assert run.name == "Python Tests (selected)"
        assert run.commands == [*before, FULL_RUN]
        # The last word of the summary, also after a selection that turned out to hold no test.
        assert run.summary.splitlines()[-1].startswith("Selected run: the whole suite")
        assert (run.conclusion, run.coverage) == ("success", "full")

    def test_a_red_suite_after_an_empty_selection_fails_the_run(self, run_test_job: Callable[..., JobRun]) -> None:
        assert run_test_job(_event(), selected_status=5, suite_status=1).conclusion == "failure"

    def test_a_docs_only_push_without_the_label_never_reports_the_required_check(
        self, run_test_job: Callable[..., JobRun]
    ) -> None:
        run = run_test_job(_event(), files=DOCS_ONLY)
        assert run.name == "Python Tests (selected)"
        assert run.commands == ["pytest tests/test_a.py tests/test_b.py -n auto -q --timeout=60"]
        assert run.summary == "Selected run: 2 test files, the ones that read the changed docs.\n"
        assert run.coverage == "no-coverage.marker"

    @pytest.mark.parametrize(
        ("selector", "commands", "summary", "coverage"),
        [
            ("nothing", [], "0 test files, no test reads the changed docs.", "no-coverage.marker"),
            ("fails", [FULL_RUN], "the whole suite (no code changed, but the test selector failed).", "full"),
            (
                "whole-suite",
                [FULL_RUN],
                "the whole suite (no code changed, but the test selector chose every test).",
                "full",
            ),
        ],
    )
    def test_a_docs_only_push_says_what_it_ran(
        self, run_test_job: Callable[..., JobRun], selector: str, commands: list[str], summary: str, coverage: str
    ) -> None:
        run = run_test_job(_event(), files=DOCS_ONLY, selector=selector)
        assert run.name == "Python Tests (selected)"
        assert run.commands == commands
        assert run.summary == f"Selected run: {summary}\n"
        assert (run.conclusion, run.coverage) == ("success", coverage)

    def test_a_renamed_file_selects_the_tests_of_both_names(self, run_test_job: Callable[..., JobRun]) -> None:
        """With the real selector: a test that still reads the old path is the one a rename breaks."""
        checkout = {
            "scripts/affected_tests.py": (REPO_ROOT / "scripts" / "affected_tests.py").read_text(encoding="utf-8"),
            "tests/test_a.py": "PAGE = 'old_page.html'\n",
            "tests/test_b.py": "PAGE = 'new_page.html'\n",
        }
        files = [{"filename": "templates/new_page.html", "previous_filename": "templates/old_page.html"}]
        assert run_test_job(_event(), files=files, checkout=checkout).commands == [SELECTED_RUN]


# ---------------------------------------------------------------------------
# Supply-chain hardening: pinned actions, checksum-verified gitleaks, timeouts
# ---------------------------------------------------------------------------


class TestCIWorkflowHardening:
    @pytest.mark.parametrize("workflow", WORKFLOW_FILES, ids=lambda path: path.name)
    def test_every_action_reference_is_pinned_with_a_version_comment(self, workflow: Path) -> None:
        """Every remote `uses:` in every workflow, whatever its owner, is a commit SHA plus a version comment.

        A floating tag like `@v4` can be repointed by the action's own maintainers (deliberately or via
        a compromised account) to ship different code under a version a workflow already trusted, and a
        bare 40-char hex pin is unreadable without the human-facing tag riding alongside it.
        """
        assert _action_pin_violations(workflow.read_text(encoding="utf-8")) == []

    def test_make_sync_exports_the_same_lock_as_ci(self) -> None:
        """`make sync` promises CI's versions, so its `uv export` flags must match the CI install step's."""

        def export_flags(text: str) -> list[str]:
            """The flags of the first `uv export` command line, up to its `-o` output file."""
            joined = text.replace("\\\n", " ")
            match = re.search(r"uv export (.+?) -o ", joined)
            assert match is not None, "no `uv export ... -o` command found"
            return match.group(1).split()

        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        ci_flags = export_flags(CI_WORKFLOW.read_text(encoding="utf-8"))
        sync_flags = export_flags(makefile[makefile.index("\nsync:") :])
        assert ci_flags[:3] == ["--locked", "--extra", "dev"]
        assert sync_flags == ci_flags

    def test_pin_check_reads_only_real_uses_keys(self) -> None:
        """Comments, multi-line strings and local or Docker references are not action pins to check."""
        workflow = (
            "jobs:\n"
            "  build:\n"
            "    uses: ./.github/workflows/reusable.yml\n"
            "    steps:\n"
            "      # uses: actions/checkout@v4\n"
            "      - uses: ./.github/actions/local\n"
            "      - uses: docker://alpine:3.20\n"
            f"      - uses: SonarSource/sonarqube-scan-action@{'a' * 40} # v8.5.1\n"
            "      - run: |\n"
            "          echo 'uses: actions/setup-python@v5'\n"
        )
        assert _action_pin_violations(workflow) == []

    @pytest.mark.parametrize(
        ("line", "problem"),
        [
            pytest.param("      - uses: SonarSource/sonarqube-scan-action@v8", "not a pinned commit SHA", id="tag"),
            pytest.param(f"      - uses: actions/checkout@{'b' * 40}", "missing a version comment", id="no-comment"),
        ],
    )
    def test_pin_check_flags_a_tag_or_a_bare_sha(self, line: str, problem: str) -> None:
        [violation] = _action_pin_violations(f"jobs:\n  build:\n    steps:\n{line}\n")
        assert problem in violation

    def test_pin_check_flags_a_repeated_ref_missing_its_comment_once(self) -> None:
        """A ref commented on one line does not excuse the same ref left bare on another."""
        ref = f"actions/checkout@{'c' * 40}"
        workflow = f"jobs:\n  a:\n    steps:\n      - uses: {ref} # v6.0.1\n  b:\n    steps:\n      - uses: {ref}\n"
        [violation] = _action_pin_violations(workflow)
        assert "missing a version comment" in violation

    @pytest.mark.parametrize("workflow", WORKFLOW_FILES, ids=lambda path: path.name)
    def test_every_workflow_job_declares_a_timeout(self, workflow: Path) -> None:
        """The gate workflows had none (#1679): a hung `pull_request_target` job runs for six hours."""
        jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
        assert [name for name, job in jobs.items() if "timeout-minutes" not in job] == []

    def test_gitleaks_tarball_is_checksum_verified(self, ci_text: str) -> None:
        """TLS authenticates the connection to GitHub, not that the release
        asset is the one gitleaks actually published; the checksum check must
        fail the job on a mismatch, not just warn."""
        block = _job_block(ci_text, "checks")
        script = _step_script(block, "Install gitleaks")
        assert "GITLEAKS_SHA256" in block
        assert re.search(r"GITLEAKS_SHA256:\s*\"[0-9a-f]{64}\"", block)
        assert "sha256sum -c -" in script
        assert "set -euo pipefail" in script, "a checksum mismatch must fail the step, not warn"


# ---------------------------------------------------------------------------
# SonarCloud workflow wiring
# ---------------------------------------------------------------------------


class TestSonarCloudWorkflowGate:
    def test_triggers_on_ci_workflow_completion(self, sonar_text: str) -> None:
        """Must trigger on CI's own completion, matching ci.yml's `name:`.

        workflow_run matches by the workflow's declared name, not its
        filename, so this has to line up with ci.yml's `name: CI` exactly.
        """
        assert 'workflows: ["CI"]' in sonar_text
        assert "types: [completed]" in sonar_text
        assert "pull_request_target:" not in sonar_text
        assert "\n  push:" not in sonar_text

    def test_resolves_pr_from_head_commit_not_workflow_run_pull_requests(self, sonar_text: str) -> None:
        """workflow_run.pull_requests is empty for fork PRs (GitHub limitation).

        The PR must be resolved via the commits/{sha}/pulls lookup instead,
        which works for same-repo and fork PRs alike.
        """
        assert "commits/${HEAD_SHA}/pulls" in sonar_text
        assert "github.event.workflow_run.pull_requests" not in sonar_text
        assert "HEAD_SHA: ${{ github.event.workflow_run.head_sha }}" in sonar_text

    def test_reports_via_checks_api_against_correct_head_sha(self, sonar_text: str) -> None:
        """The automatic job-status check would land on the wrong commit.

        Because this runs as a different workflow than the PR's own checks,
        the required "SonarCloud Analysis" check must be created and
        completed explicitly via the Checks API, targeting
        workflow_run.head_sha, not left to GitHub's automatic job check.
        """
        assert "checks: write" in sonar_text
        assert 'repos/${REPO}/check-runs" -X POST' in sonar_text
        assert 'name="SonarCloud Analysis"' in sonar_text
        assert 'head_sha="${HEAD_SHA}"' in sonar_text
        assert "check-runs/${CHECK_ID}" in sonar_text

    def test_pending_check_is_the_very_first_step(self, sonar_text: str) -> None:
        """Every outcome must complete the check; none may leave it unreported.

        "Before any conditional step" is not enough. The terminal reporter is
        gated on this step's output, so a step that ran AHEAD of it and failed
        would abort the job with no check created at all, which blocks the PR
        on "Expected: waiting for status" exactly as surely as a check left
        pending. It therefore has to be the first step, not merely an early
        one: the PR-resolution step it used to sit behind calls `gh api` and
        can fail.
        """
        steps = re.findall(r"^      - (?:name|uses): (.+)$", sonar_text, re.MULTILINE)
        assert steps[0] == "Create pending check run", f"first step is {steps[0]!r}"

    def test_cancellation_is_not_reported_as_a_gate_failure(self, sonar_text: str) -> None:
        """A superseded run never consulted the quality gate.

        Without its own branch, `job.status == 'cancelled'` falls through every
        condition to the final else and writes "the quality gate did not pass"
        for a commit that was never scanned.
        """
        block = _between(sonar_text, '"$JOB_STATUS" = "cancelled"', 'elif [ "$ARTIFACT_OUTCOME"')
        assert "conclusion=cancelled" in block

    def test_job_name_does_not_shadow_the_required_check_name(self, sonar_text: str) -> None:
        """GitHub auto-creates a check run named after the job.

        On a push to main that automatic check lands on the same commit as the
        explicit one. Sharing the name would put two same-named checks on one
        commit, and because the scan runs under continue-on-error the
        automatic one reports success even when the quality gate failed.
        """
        job_name = re.search(r"^    name: (.+)$", sonar_text, re.MULTILINE)
        assert job_name is not None
        assert job_name.group(1).strip() != "SonarCloud Analysis"

    def test_scanner_host_is_pinned_not_read_from_the_workspace(self, sonar_text: str) -> None:
        """The workspace is fork content on a fork PR.

        The scanner reads `sonar-project.properties` out of it, so a
        `sonar.host.url` planted there would redirect the authenticated
        analysis upload and hand SONAR_TOKEN to that host. The action puts an
        explicit SONAR_HOST_URL on the scanner command line, which wins.
        """
        assert "SONAR_HOST_URL: https://sonarcloud.io" in sonar_text

    def test_scm_revision_is_pinned_to_the_analyzed_commit(self, sonar_text: str) -> None:
        """GITHUB_SHA is the DEFAULT BRANCH tip under workflow_run.

        The scanner's GitHub Actions auto-detection would derive
        sonar.scm.revision from it and attribute the analysis to the wrong
        commit, so it is passed explicitly.
        """
        assert "-Dsonar.scm.revision=${{ github.event.workflow_run.head_sha }}" in sonar_text

    def test_push_triggered_scans_are_never_cancelled(self, sonar_text: str) -> None:
        """Two merges to main can have their CI runs finish out of order.

        Cancelling the newer commit's scan because the older one's workflow_run
        arrived late would leave main analyzed at the older tree and report a
        non-success check for a commit that was never scanned. The pre-
        workflow_run version exempted push for this reason; the exemption now
        reads the ORIGINAL event off the workflow_run payload, since
        github.event_name is always "workflow_run" here.
        """
        assert "cancel-in-progress: ${{ github.event.workflow_run.event != 'push' }}" in sonar_text
        # cancel-in-progress alone still lets a newer pending run replace a pending one in the same group, so a
        # push's group is its own commit (#1679).
        group = re.search(r"^  group: (.+)$", sonar_text, re.MULTILINE)
        assert group is not None
        assert "github.event.workflow_run.event == 'push' && github.event.workflow_run.head_sha" in group.group(1)

    def test_concurrency_group_is_keyed_on_the_head_repository_too(self, sonar_text: str) -> None:
        """head_branch is a bare branch name with no owner in it.

        A fork PR from `someone/sova:main` would otherwise share a group with
        this repo's own `main` push, and since every non-push run sets
        cancel-in-progress, that fork's scan would cancel the push's. A
        cancelled run reports the required check as `cancelled`, or leaves it
        uncreated if it is cancelled before the first step runs.
        """
        group = re.search(r"^  group: (.+)$", sonar_text, re.MULTILINE)
        assert group is not None
        assert "github.event.workflow_run.head_repository.full_name" in group.group(1)
        assert "github.event.workflow_run.head_branch" in group.group(1)

    def test_pr_lookup_is_scoped_to_pull_request_runs(self, sonar_text: str) -> None:
        """commits/{sha}/pulls returns the MERGED PR for a default-branch commit.

        Run unconditionally, every post-merge push to main resolved the PR
        that had just been merged and was then analyzed with
        -Dsonar.pullrequest.* parameters, decorating a closed PR instead of
        updating main's own branch analysis.
        """
        block = _between(sonar_text, "- name: Resolve PR for this run's head commit", "- uses: actions/checkout@")
        assert (
            "if: github.event.workflow_run.conclusion == 'success' "
            "&& github.event.workflow_run.event == 'pull_request'" in block
        )

    @pytest.mark.parametrize(
        ("label", "pulls", "head_sha", "expected"),
        [
            (
                "merged PR for a default-branch commit is ignored",
                [{"number": 1, "state": "closed", "head": {"sha": "abc", "ref": "feat/x"}, "base": {"ref": "main"}}],
                "abc",
                _NO_PR,
            ),
            (
                "open PR whose head is this commit",
                [{"number": 2, "state": "open", "head": {"sha": "abc", "ref": "feat/y"}, "base": {"ref": "main"}}],
                "abc",
                {"number": "2", "head": "feat/y", "base": "main"},
            ),
            (
                "a closed PR never outranks the open one",
                [
                    {"number": 3, "state": "closed", "head": {"sha": "abc", "ref": "old"}, "base": {"ref": "main"}},
                    {"number": 4, "state": "open", "head": {"sha": "abc", "ref": "new"}, "base": {"ref": "main"}},
                ],
                "abc",
                {"number": "4", "head": "new", "base": "main"},
            ),
            (
                "force-push between CI and the scan still resolves the PR",
                [{"number": 5, "state": "open", "head": {"sha": "zzz", "ref": "feat/z"}, "base": {"ref": "main"}}],
                "abc",
                {"number": "5", "head": "feat/z", "base": "main"},
            ),
            ("no associated PR at all", [], "abc", _NO_PR),
        ],
    )
    def test_pr_lookup_selects_the_open_pr(
        self,
        sonar_text: str,
        label: str,
        pulls: list[dict[str, object]],
        head_sha: str,
        expected: dict[str, str],
        tmp_path: Path,
    ) -> None:
        """Executed, not just pattern-matched: a jq typo here is silent otherwise."""
        script = _step_script(sonar_text, "Resolve PR for this run's head commit")
        outputs = _resolve_pr(script, pulls, head_sha, tmp_path)
        assert outputs.pop("__rc") == "0", label
        assert outputs == expected, label

    def test_pr_lookup_failure_is_an_error_not_an_empty_result(self, sonar_text: str, tmp_path: Path) -> None:
        """A GitHub outage must not read as "this PR has no PR".

        The old `|| echo '[]'` turned a transient API failure into empty
        outputs, which fall through to -Dsonar.branch.name and register the PR
        branch as a long-lived branch in SonarCloud.
        """
        script = _step_script(sonar_text, "Resolve PR for this run's head commit")
        assert "|| echo '[]'" not in script
        outputs = _resolve_pr(script, None, "abc", tmp_path)
        assert outputs["__rc"] != "0"

    def _create_pending_check(self, sonar_text: str, tmp_path: Path, fail_count: int) -> dict[str, str]:
        """Execute "Create pending check run" against a stub `gh` that fails
        `fail_count` times (of its 3 attempts) before succeeding, or always
        fails when `fail_count >= 3`.
        """
        script = _step_script(sonar_text, "Create pending check run")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        counter_file = tmp_path / "gh_attempts"
        counter_file.write_text("0")
        gh = bin_dir / "gh"
        gh.write_text(
            "#!/usr/bin/env bash\n"
            f'count="$(cat "{counter_file}")"\n'
            "count=$((count + 1))\n"
            f'echo "$count" > "{counter_file}"\n'
            f'if [ "$count" -le {fail_count} ]; then\n'
            "  echo boom >&2\n"
            "  exit 1\n"
            "fi\n"
            "echo 999\n"
        )
        gh.chmod(0o755)
        # A no-op `sleep` so the step's retry backoff does not slow the suite.
        sleep_stub = bin_dir / "sleep"
        sleep_stub.write_text("#!/usr/bin/env bash\nexit 0\n")
        sleep_stub.chmod(0o755)
        out_file = tmp_path / "github_output"
        out_file.write_text("")
        result = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "REPO": "xsovad06/sova",
                "HEAD_SHA": "deadbeef",
                "DETAILS_URL": "https://example.invalid",
                "EXTERNAL_ID": "1",
                "GITHUB_OUTPUT": str(out_file),
            },
        )
        parsed = _parse_output(out_file.read_text())
        parsed["__rc"] = str(result.returncode)
        return parsed

    def test_pending_check_run_retries_then_succeeds(self, sonar_text: str, tmp_path: Path) -> None:
        """A transient failure on attempt 1 must not strand the required check."""
        outputs = self._create_pending_check(sonar_text, tmp_path, fail_count=1)
        assert outputs["__rc"] == "0"
        assert outputs.get("id") == "999"

    def test_pending_check_run_exhausts_retries_and_fails(self, sonar_text: str, tmp_path: Path) -> None:
        """3 straight failures must hard-fail the job, not strand it silently.

        A failure here must not leave `steps.check.outputs.id` set to an empty
        string that downstream `if:` guards treat as truthy.
        """
        outputs = self._create_pending_check(sonar_text, tmp_path, fail_count=3)
        assert outputs["__rc"] != "0"
        assert "id" not in outputs

    def _run_with_logging_gh(
        self,
        script: str,
        tmp_path: Path,
        env: dict[str, str],
        *,
        fail_statuses: bool = False,
    ) -> tuple[int, list[str]]:
        """Run a step script against a stub `gh` that records every call.

        With `fail_statuses`, every commit-status POST fails while check-run
        calls still succeed, which is the case where the two could disagree.
        """
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        log = tmp_path / "gh_calls"
        log.write_text("")
        gh = bin_dir / "gh"
        gh.write_text(
            "#!/usr/bin/env bash\n"
            f'echo "$*" >> "{log}"\n'
            f'if [ "{int(fail_statuses)}" = "1" ] && [[ "$*" == *"/statuses/"* ]]; then exit 1; fi\n'
            "echo 999\n"
        )
        gh.chmod(0o755)
        sleep_stub = bin_dir / "sleep"
        sleep_stub.write_text("#!/usr/bin/env bash\nexit 0\n")
        sleep_stub.chmod(0o755)
        out_file = tmp_path / "github_output"
        out_file.write_text("")
        result = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "REPO": "xsovad06/sova",
                "HEAD_SHA": "deadbeef",
                "DETAILS_URL": "https://example.invalid",
                "EXTERNAL_ID": "1",
                "GITHUB_OUTPUT": str(out_file),
                **env,
            },
        )
        return result.returncode, log.read_text().splitlines()

    _REPORTER_ENV = {
        "CHECK_ID": "999",
        "JOB_STATUS": "success",
        "CI_CONCLUSION": "success",
        "ARTIFACT_OUTCOME": "success",
        "COVERAGE_PRESENT": "true",
        "BASELINE_SHA": "",
        "BASELINE_VERDICT": "",
        "TOKEN_AVAILABLE": "true",
        "PR_GUARD_RESOLVABLE": "true",
        "SCAN_OUTCOME": "success",
    }

    def test_job_may_write_commit_statuses(self, sonar_text: str) -> None:
        assert "statuses: write" in sonar_text

    def test_pending_step_posts_a_pending_status_without_failing_on_it(self, sonar_text: str, tmp_path: Path) -> None:
        """A re-scan must not coast on an older green status, and the pending
        status is best effort: the check run alone still gates if it fails.
        """
        script = _step_script(sonar_text, "Create pending check run")
        rc, calls = self._run_with_logging_gh(script, tmp_path, {})
        assert rc == 0
        status_calls = [c for c in calls if "/statuses/deadbeef" in c]
        assert len(status_calls) == 1
        assert "state=pending" in status_calls[0]
        assert "context=SonarCloud Analysis" in status_calls[0]

        rc, _ = self._run_with_logging_gh(script, tmp_path, {}, fail_statuses=True)
        assert rc == 0

    @pytest.mark.parametrize(
        ("label", "overrides", "conclusion", "state"),
        [
            ("quality gate passed", {}, "success", "success"),
            ("quality gate failed", {"SCAN_OUTCOME": "failure"}, "failure", "failure"),
            ("no SONAR_TOKEN stays non-blocking", {"TOKEN_AVAILABLE": "false"}, "neutral", "success"),
            ("superseded run still blocks", {"JOB_STATUS": "cancelled"}, "cancelled", "error"),
            ("CI failed", {"CI_CONCLUSION": "failure"}, "failure", "failure"),
        ],
    )
    def test_reporter_mirrors_the_verdict_as_a_commit_status(
        self, sonar_text: str, tmp_path: Path, label: str, overrides: dict[str, str], conclusion: str, state: str
    ) -> None:
        """A check run created with GITHUB_TOKEN lands in the oldest Actions
        check suite, which a later run of that workflow on the same commit
        (a PR body edit, a reopen) supersedes, hiding the check from the
        ruleset. The commit status carries the same verdict with no suite.
        """
        script = _step_script(sonar_text, "Report check result")
        rc, calls = self._run_with_logging_gh(script, tmp_path, {**self._REPORTER_ENV, **overrides})
        assert rc == 0, label
        status_calls = [c for c in calls if "/statuses/deadbeef" in c]
        assert len(status_calls) == 1, label
        assert f"state={state}" in status_calls[0], label
        assert "context=SonarCloud Analysis" in status_calls[0], label
        patch_calls = [c for c in calls if "check-runs/999 -X PATCH" in c]
        assert len(patch_calls) == 1, label
        assert f"conclusion={conclusion}" in patch_calls[0], label

    def test_status_failure_still_completes_the_check_then_fails_the_job(self, sonar_text: str, tmp_path: Path) -> None:
        """The check run must never be left in_progress because the status
        post failed, and the job must still surface that failure.
        """
        script = _step_script(sonar_text, "Report check result")
        rc, calls = self._run_with_logging_gh(script, tmp_path, dict(self._REPORTER_ENV), fail_statuses=True)
        assert rc != 0
        assert len([c for c in calls if "/statuses/deadbeef" in c]) == 3
        assert len([c for c in calls if "check-runs/999 -X PATCH" in c]) == 1

    def test_status_is_posted_when_the_pending_check_was_never_created(self, sonar_text: str, tmp_path: Path) -> None:
        script = _step_script(sonar_text, "Report check result")
        rc, calls = self._run_with_logging_gh(script, tmp_path, {**self._REPORTER_ENV, "CHECK_ID": ""})
        assert rc == 0
        assert len([c for c in calls if "/statuses/deadbeef" in c]) == 1
        assert len([c for c in calls if "check-runs -X POST" in c]) == 1

    def test_one_terminal_step_reports_every_outcome(self, sonar_text: str) -> None:
        """A single always() reporter, not one step per outcome.

        It has to cover an unexpected failure too (an unguarded checkout
        failure would otherwise leave the required check in_progress forever
        and strand the PR), which per-outcome steps cannot.
        """
        block = sonar_text[sonar_text.index("- name: Report check result") :]
        assert "if: always()" in block
        assert sonar_text.count('check-runs/${CHECK_ID}" -X PATCH') == 1
        assert 'if [ -n "$CHECK_ID" ]; then' in block, "must fall back to POST when the pending check was never created"
        guards = (
            "$CI_CONCLUSION",
            "$JOB_STATUS",
            "$ARTIFACT_OUTCOME",
            "$COVERAGE_PRESENT",
            "$TOKEN_AVAILABLE",
            "$SCAN_OUTCOME",
        )
        for guard in guards:
            assert guard in block, f"the reporter ignores {guard}"

    def test_non_success_ci_run_reports_failure_not_silent_success(self, sonar_text: str) -> None:
        """Cancelled must be treated like failure: never a silent success."""
        block = _between(sonar_text, '"$CI_CONCLUSION" != "success"', 'elif [ "$JOB_STATUS"')
        assert "conclusion=failure" in block

    def test_undownloadable_artifact_is_reported_as_failure_not_success(self, sonar_text: str) -> None:
        """An unfetchable artifact is a scan that did not happen.

        ci.yml publishes coverage-xml on EVERY run of python-test, carrying a
        no-coverage.marker on the docs-only path, so a failed download can no
        longer be the intended docs-only case: it is an expired, deleted or
        unreachable artifact. Reporting it green passed the required check
        with SonarCloud never having run.
        """
        block = _between(sonar_text, '"$ARTIFACT_OUTCOME" != "success"', 'elif [ "$COVERAGE_PRESENT"')
        assert "conclusion=failure" in block
        assert "conclusion=success" not in block

    def test_no_coverage_marker_is_reported_as_success(self, sonar_text: str) -> None:
        """A docs-only CI run deliberately produced no coverage, which is fine."""
        block = _between(sonar_text, '"$COVERAGE_PRESENT" != "true"', 'elif [ "$TOKEN_AVAILABLE"')
        assert "conclusion=success" in block
        assert 'title="No coverage to scan"' in block

    def test_coverage_presence_is_read_from_the_files_not_the_download_outcome(self, sonar_text: str) -> None:
        """The download's own outcome cannot tell the two apart.

        "CI had nothing to measure" and "the artifact could not be fetched"
        are both a non-success outcome, so the distinction has to come from
        which file actually arrived.
        """
        block = _between(sonar_text, "Classify the downloaded artifact", "Check SONAR_TOKEN is available")
        assert 'if [ -f "${RUNNER_TEMP}/sova-coverage/coverage.xml" ]; then' in block
        assert 'echo "present=true" >> "$GITHUB_OUTPUT"' in block
        assert 'echo "present=false" >> "$GITHUB_OUTPUT"' in block

    def test_scan_runs_only_when_a_real_coverage_file_arrived(self, sonar_text: str) -> None:
        """The marker path must not reach the scanner with no coverage to read."""
        block = _between(sonar_text, "Check SONAR_TOKEN is available", "- name: SonarCloud Scan")
        assert "if: steps.coverage.outputs.present == 'true'" in block

    def test_artifact_download_defers_its_verdict_to_the_reporter(self, sonar_text: str) -> None:
        """continue-on-error so the terminal reporter, not an aborted job, decides."""
        block = _between(sonar_text, "Download coverage report", "Classify the downloaded artifact")
        assert "continue-on-error: true" in block
        assert "run-id: ${{ github.event.workflow_run.id }}" in block
        assert "name: coverage-xml" in block

    def test_has_exactly_one_checkout(self, sonar_text: str) -> None:
        """The checkout lookups match "actions/checkout@" without a version, so a
        Dependabot bump cannot break them; that is only unambiguous with one checkout."""
        assert sonar_text.count("actions/checkout@") == 1

    def test_checkout_uses_workflow_run_head_sha(self, sonar_text: str) -> None:
        """The scan must analyze the triggering run's actual head commit."""
        block = _between(sonar_text, "actions/checkout@", "Fetch trusted sonar-project.properties")
        assert "ref: ${{ github.event.workflow_run.head_sha }}" in block

    def test_checkout_is_gated_on_coverage_present_and_preserves_the_artifact(self, sonar_text: str) -> None:
        """The clone must be skipped on the docs-only path, and never delete the downloaded artifact."""
        block = _between(sonar_text, "actions/checkout@", "Fetch trusted sonar-project.properties")
        assert "if: steps.coverage.outputs.present == 'true'" in block
        # The artifact is downloaded outside $GITHUB_WORKSPACE (runner.temp), so
        # this checkout's default clean behavior cannot delete it.
        assert "path: ${{ runner.temp }}/sova-coverage" in sonar_text
        # The checkout must come after the download+classify steps, not before,
        # so the cheap classification can skip the clone entirely.
        assert sonar_text.index("Download coverage report") < sonar_text.index("actions/checkout@")
        assert sonar_text.index("Classify the downloaded artifact") < sonar_text.index("actions/checkout@")

    def test_fork_properties_are_fetched_from_base_branch(self, sonar_text: str) -> None:
        """A fork PR's own sonar-project.properties must not be trusted wholesale."""
        block = sonar_text[sonar_text.index("- name: Fetch trusted sonar-project.properties for fork PRs") :]
        assert "github.event.workflow_run.head_repository.full_name != github.repository" in block
        assert "contents/sonar-project.properties" in block

    def test_scan_falls_back_to_branch_params_with_no_pr(self, sonar_text: str) -> None:
        """A push to main has no PR context, only a branch."""
        assert "sonar.branch.name={0}" in sonar_text
        assert "github.event.workflow_run.head_branch" in sonar_text

    def test_docs_only_skip_is_justified_by_a_green_sonarcloud_run(self, sonar_text: str) -> None:
        """A SonarCloud skip must be justified by a green SonarCloud run, not a green CI run.

        ci.yml's own baseline for the docs-only skip is the last successful
        run of CI itself, which succeeds independently of the SonarCloud
        quality gate. Without mirroring the baseline commit's own
        "SonarCloud Analysis" check, a docs-only amend on top of a commit
        whose quality gate failed would flip the required check green with
        the scanner never consulted again.
        """
        assert "Resolve baseline verdict for docs-only skip" in sonar_text
        assert '[.check_runs[] | select(.name == "SonarCloud Analysis")]' in sonar_text
        block = _between(sonar_text, '"$COVERAGE_PRESENT" != "true"', 'elif [ "$TOKEN_AVAILABLE"')
        assert '"$BASELINE_VERDICT" in' in block
        assert "none | success | neutral)" in block
        assert "unknown | cancelled)" in block

    @pytest.mark.parametrize(
        ("label", "runs_json", "check_runs_json", "expected_verdict", "expect_runs_get"),
        [
            (
                "baseline is the previous green run, check success",
                {"workflow_runs": [{"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}}]},
                {"check_runs": [{"name": "SonarCloud Analysis", "status": "completed", "conclusion": "success"}]},
                "success",
                True,
            ),
            (
                "baseline list contains only the current head sha",
                {"workflow_runs": [{"head_sha": "deadbeef", "head_repository": {"full_name": "xsovad06/sova"}}]},
                "FAIL",
                "none",
                True,
            ),
            (
                "a candidate from a different fork sharing this branch name is excluded",
                {
                    "workflow_runs": [
                        {"head_sha": "forksha", "head_repository": {"full_name": "someone/sova"}},
                        {"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}},
                    ]
                },
                {"check_runs": [{"name": "SonarCloud Analysis", "status": "completed", "conclusion": "success"}]},
                "success",
                True,
            ),
            (
                "baseline commit has no SonarCloud check at all",
                {"workflow_runs": [{"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}}]},
                {"check_runs": []},
                "unknown",
                True,
            ),
            (
                "baseline SonarCloud check is still in progress",
                {"workflow_runs": [{"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}}]},
                {"check_runs": [{"name": "SonarCloud Analysis", "status": "in_progress", "conclusion": None}]},
                "unknown",
                True,
            ),
            (
                "baseline SonarCloud check was cancelled: never consulted the gate, not a pass",
                {"workflow_runs": [{"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}}]},
                {"check_runs": [{"name": "SonarCloud Analysis", "status": "completed", "conclusion": "cancelled"}]},
                "unknown",
                True,
            ),
            (
                "the CI runs lookup fails outright",
                "FAIL",
                "FAIL",
                "unknown",
                True,
            ),
            (
                "the baseline check-runs lookup fails outright",
                {"workflow_runs": [{"head_sha": "baselinesha", "head_repository": {"full_name": "xsovad06/sova"}}]},
                "FAIL",
                "unknown",
                True,
            ),
        ],
    )
    def test_baseline_verdict_resolution(
        self,
        sonar_text: str,
        label: str,
        runs_json: object,
        check_runs_json: object,
        expected_verdict: str,
        expect_runs_get: bool,
        tmp_path: Path,
    ) -> None:
        """Executed, not just pattern-matched (see the module docstring's rationale).

        This is the step that decides whether a documentation-only push can
        bypass a quality gate. Pinning only the substrings in the surrounding
        text let both a `--jq --arg` syntax error and a GET-switched-to-POST
        defect reach review with every test green (PR #1218 review).
        """
        script = _step_script(sonar_text, "Resolve baseline verdict for docs-only skip")
        outputs = _resolve_baseline_verdict(script, tmp_path, runs_json=runs_json, check_runs_json=check_runs_json)
        assert outputs.get("verdict") == expected_verdict, label
        if expect_runs_get:
            assert "--method GET" in outputs["__argv"], label

    @pytest.mark.parametrize(
        ("label", "overrides", "expected"),
        [
            ("non-success CI run", {"CI_CONCLUSION": "failure"}, "failure"),
            ("CI run cancelled", {"CI_CONCLUSION": "cancelled"}, "failure"),
            ("a step above failed", {"JOB_STATUS": "failure"}, "failure"),
            ("this job was cancelled", {"JOB_STATUS": "cancelled"}, "cancelled"),
            ("coverage artifact undownloadable", {"ARTIFACT_OUTCOME": "failure"}, "failure"),
            (
                "docs-only skip, baseline SonarCloud run was green",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "success"},
                "success",
            ),
            (
                "docs-only skip, no earlier scanned commit",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "none"},
                "success",
            ),
            (
                "docs-only skip, baseline check was neutral (its own SONAR_TOKEN missing)",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "neutral"},
                "success",
            ),
            (
                "docs-only skip, baseline run was cancelled: never consulted the gate, must fail closed",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "cancelled"},
                "failure",
            ),
            (
                "docs-only skip, baseline SonarCloud run failed",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "failure"},
                "failure",
            ),
            (
                "docs-only skip, baseline verdict could not be established",
                {"COVERAGE_PRESENT": "false", "BASELINE_VERDICT": "unknown"},
                "failure",
            ),
            ("SONAR_TOKEN missing", {"TOKEN_AVAILABLE": "false"}, "neutral"),
            ("PR could not be resolved", {"PR_GUARD_RESOLVABLE": "false"}, "failure"),
            ("scan reported success", {"SCAN_OUTCOME": "success"}, "success"),
            ("scan reported failure", {"SCAN_OUTCOME": "failure"}, "failure"),
            (
                "pending check was never created: falls back to POSTing a completed one",
                {"CHECK_ID": "", "SCAN_OUTCOME": "failure"},
                "failure",
            ),
        ],
    )
    def test_reporter_outcome_matrix(
        self,
        sonar_text: str,
        label: str,
        overrides: dict[str, str],
        expected: str,
        tmp_path: Path,
    ) -> None:
        """Executed against the real branch ordering, not pattern-matched.

        A substring assertion over a slice of the text (the prior approach)
        cannot detect a reordered or inverted branch: moving the
        COVERAGE_PRESENT branch above ARTIFACT_OUTCOME, for instance, still
        contains every substring those tests look for. Running the step for
        real against each point in the outcome matrix pins the ordering
        behaviourally.
        """
        script = _step_script(sonar_text, "Report check result")
        conclusion = _report_check_result(script, overrides, tmp_path)
        assert conclusion == expected, label

    def test_no_install_or_test_steps_remain(self, sonar_text: str) -> None:
        """This job must only consume CI's artifact, never re-run the suite."""
        assert "pytest" not in sonar_text
        assert "pip install" not in sonar_text
        assert "setup-python" not in sonar_text


# ---------------------------------------------------------------------------
# integrate-pr: never push on its own account
# ---------------------------------------------------------------------------


INTEGRATE_FIXTURES = ["integrate_sova_text", "integrate_dist_text"]


class TestIntegratePRDoesNotPush:
    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_states_the_no_push_default(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        assert "**This command does not push by default.**" in text

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_rebase_is_conditional_not_unconditional(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A clean, up-to-date PR must never be rebased.

        `sova pr mergeability` decides (tests/test_sova_pr_phases.py): only CONFLICTING, or a branch behind
        under a strict status-check policy it reads itself (#1188 turned this repository's policy off),
        routes through the Update subroutine. The prompt must not assume the policy.
        """
        text = request.getfixturevalue(fixture)
        assert "sova pr mergeability <PR_NUMBER>" in text
        assert "strict_required_status_checks_policy: true" not in text
        assert "Do NOT rebase, do NOT push" in text

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_behind_state_is_a_push_justification(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A clean-but-stale branch must be updated, not left to fail at merge.

        Under the strict policy, GitHub refuses to merge a BEHIND branch no
        matter how green its existing checks are, so this is a real,
        unavoidable cost distinct from routine hygiene.
        """
        text = request.getfixturevalue(fixture)
        assert "#### Update subroutine" in text
        assert "Handles both a real conflict" in text
        assert "clean-but-stale" in text

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_documentation_check_runs_before_phase2_push_not_after(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        """The documentation check must run BEFORE Phase 2's own push, not after it.

        The first version of this fix put the fold-in in Phase 3, timed as
        "before the Phase 2 push", but Phase 3 textually and procedurally
        runs AFTER Phase 2, so that push has already gone out by the time
        Phase 3 could act. Amending afterward only rewrote the local commit
        and never reached the remote PR head that Phase 5 actually merges.
        The fix moves the check into the Update subroutine's own step 7,
        immediately before ITS push, so folding in is actually free rather
        than impossible.
        """
        text = request.getfixturevalue(fixture)
        step7 = text[text.index("7. **Before pushing") : text.index("### Phase 3:")]
        assert "fold in any stale documentation for free" in step7
        assert "run the Phase 3 check" in step7 or "Phase 3 documentation" in step7 or "Phase 3 check" in step7
        assert "for p in AGENTS.md README.md docs/ .claude/rules/; do" in step7
        assert ".claude/agent-memory/" not in step7
        assert 'git check-ignore -q "$p"' in step7
        assert "git commit --amend --no-edit" in step7
        assert 'git push --force-with-lease && echo 1 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed"' in step7

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_phase3_is_a_no_op_when_phase2_already_pushed(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """Phase 3 must skip entirely once Phase 2's push has already happened.

        Running the check a second time here would find nothing new (Phase 2's
        step 7 already folded it in) and risks a confusing, unjustified second
        amend after the push has already gone out.
        """
        text = request.getfixturevalue(fixture)
        phase3 = text[text.index("### Phase 3:") : text.index("### Phase 4:")]
        assert "Skip this phase entirely if Phase 2 already pushed" in phase3
        assert 'PUSHED=$(cat "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed" 2>/dev/null || echo 0)' in phase3
        assert "pending-docs.md" in phase3

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_pending_docs_queue_resolves_primary_checkout_explicitly(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        """The queue write must not assume CWD is the primary checkout.

        Worktree isolation means CWD is usually a per-issue worktree, not the
        primary checkout, and .claude/agent-control/ is not mirrored into
        worktrees, so a bare relative path silently writes to (or reads from)
        the wrong directory's queue file.
        """
        text = request.getfixturevalue(fixture)
        assert "git rev-parse --git-common-dir" in text
        assert 'PRIMARY_ROOT="${COMMON_DIR%/.git}"' in text
        assert "PRIMARY_ROOT/.claude/agent-control/pending-docs.md" in text

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_pushed_flag_persisted_to_state_file(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """The push flag must be a file, not a shell variable.

        Phases 2 through 4 run as separate command invocations, and shell
        variables do not persist across them.
        """
        text = request.getfixturevalue(fixture)
        assert 'echo 0 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed"' in text
        assert 'echo 1 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed"' in text
        assert "PUSHED=1" not in text

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_state_file_path_is_absolute_everywhere(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """No phase may read or write the state file with a bare relative path.

        The Update subroutine can leave the agent's CWD in a per-issue
        worktree, and .claude/agent-control/ is not mirrored into worktrees,
        so any relative reference to integrate-pushed reads or writes a
        different file than the one the other phases use.
        """
        text = request.getfixturevalue(fixture)
        assert "> .claude/agent-control/integrate-pushed" not in text
        assert "cat .claude/agent-control/integrate-pushed" not in text
        assert text.count('PRIMARY_ROOT/.claude/agent-control/integrate-pushed"') >= 4

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_update_subroutine_returns_to_primary_checkout(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """Later phases must not inherit the Update subroutine's worktree cwd.

        Phase 6 checks out the base branch, which is normally already checked
        out in the primary checkout; running that command from a worktree the
        Update subroutine cd'd into fails and stops cleanup before it starts.
        """
        text = request.getfixturevalue(fixture)
        step8 = text[text.index("8. **Return to the primary checkout") : text.index("### Phase 3:")]
        assert 'cd "$PRIMARY_ROOT"' in step8

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_phase6_returns_to_primary_before_the_audit_and_cleanup(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        """Phase 6 must not assume Phase 2 left it in the primary checkout."""
        text = request.getfixturevalue(fixture)
        phase6 = text[text.index("### Phase 6:") : text.index("### Phase 7:")]
        common_dir_idx = phase6.index("git rev-parse --git-common-dir")
        assert common_dir_idx < phase6.index("sova pr revert-audit <PR_NUMBER>") < phase6.index("sova pr post-merge")

    @pytest.mark.parametrize("fixture", INTEGRATE_FIXTURES)
    def test_rule_forbids_gratuitous_push(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        assert "Never push unless GitHub refuses to merge the PR as it stands." in text

    def test_variants_stay_in_sync(self, integrate_sova_text: str, integrate_dist_text: str) -> None:
        """Both copies must be byte-identical, matching the address-pr precedent.

        A substring-only check previously let real drift through: the SOVA
        variant (the one that actually drives this repo's own pipeline) and
        the distributable variant disagreed on CI-failure wording, JSON field
        quoting, and the distributable variant was missing an entire
        post-merge cleanup block (remote branch delete fallback, sova cleanup
        --all). None of that is content that should differ between the two
        copies. CodeRabbit reviews only commands/, so drift in the .claude/
        variant goes undetected by human review too.
        """
        assert integrate_sova_text == integrate_dist_text


# ---------------------------------------------------------------------------
# address-pr: capture documentation before the squash
# ---------------------------------------------------------------------------


ADDRESS_FIXTURES = ["address_sova_text", "address_dist_text"]


class TestAddressPRCapturesEarly:
    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_capture_step_precedes_the_squash(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """Knowledge written after the push cannot ride it.

        The old ordering wrote the cookbook in the last step, long after the
        push, leaving the edits dirty in the worktree for /integrate-pr to
        sweep up into an amend that cost a full CI cycle.
        """
        text = request.getfixturevalue(fixture)
        capture = text.index("**Apply documentation updates before the squash**")
        squash = text.index("**Squash fixes into original commits**")
        push = text.index("**Push the fixes**")
        assert capture < squash < push

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_capture_step_drains_the_pending_queue(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        assert ".claude/agent-control/pending-docs.md" in text

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_no_trailing_memory_step(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """The old step 16 must be gone, not duplicated."""
        text = request.getfixturevalue(fixture)
        assert "**Update memory**" not in text

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_steps_are_numbered_contiguously(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        numbers = [int(m) for m in re.findall(r"^(\d+)\. ", text, re.MULTILINE)]
        assert numbers == list(range(1, len(numbers) + 1)), numbers

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_step_cross_references_point_within_range(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A 'continue to Ne' cross-reference must name a step that exists.

        Two stale references ("continue to 3e" and "Step 10 rebases
        afterwards") shipped in the PR that added the own-PR guard, both
        pointing one step short after a renumber, and both slipped past
        `test_steps_are_numbered_contiguously`, which only checks the
        numbering sequence itself, never what prose says about it.
        """
        text = request.getfixturevalue(fixture)
        max_step = len(re.findall(r"^(\d+)\. ", text, re.MULTILINE))
        # [Ss]tep N catches both "Step N" and the dominant lowercase "step N" form;
        # the second alternative catches the bare "continue/skip to Ne" form without
        # also matching unrelated prose like "up to 3 rebase steps" or "defaults to 2".
        pattern = re.compile(r"\b[Ss]tep (\d+)[a-z]?\b|\b(?:continue|skip) to (\d+)[a-z]\b")
        for m in pattern.finditer(text):
            num = int(m.group(1) or m.group(2))
            assert 1 <= num <= max_step, f"reference to step {num} out of range (1-{max_step}): {m.group(0)!r}"
        # Pin the two concrete regressions that shipped past the old range-only check.
        assert "continue to 3e" not in text
        assert "Step 10 rebases" not in text

    def test_variants_stay_in_sync(self, address_sova_text: str, address_dist_text: str, tmp_path: Path) -> None:
        """The rendered .claude/commands/ copy must match canonical once rendering is applied.

        Byte-for-byte equality broke once address-pr.md started using the
        provider-neutral {{ arguments }} placeholder and `name` workflow
        cross-reference syntax (see sova.commands.templates): the installed
        copy fills those in, canonical does not. Rendering canonical through
        the real install_commands() path restores the actual invariant (no
        drift beyond what rendering is expected to change).
        """
        install_commands(get_canonical_dir(), tmp_path, self_config())
        rendered_dist = (tmp_path / "address-pr.md").read_text()
        assert address_sova_text == rendered_dist


# ---------------------------------------------------------------------------
# address-pr: own-PR and push-access guard (issue #1216)
# ---------------------------------------------------------------------------


class TestAddressPROwnPRGuard:
    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_precedes_the_working_directory_check(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """The guard must stop before any worktree or commit work happens."""
        text = request.getfixturevalue(fixture)
        guard = text.index("Verify this is your PR and that you can push to it")
        workdir_check = text.index("Verify you are in the correct working directory")
        assert guard < workdir_check

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_compares_authenticated_login_to_pr_author(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        text = request.getfixturevalue(fixture)
        assert "gh api user --jq .login" in text
        assert "author.login" in text
        assert "not your PR" in text

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_reads_the_four_api_inputs(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        for field in ("state", "isCrossRepository", "headRepository,", "maintainerCanModify"):
            assert field in guard_block, field

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_stops_on_non_open_state(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert "must be `OPEN`" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_checks_push_access_on_the_correct_repo(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """Same-repo PRs check the base repo; fork PRs check the head repo."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert ".permissions.push" in guard_block
        assert "Same-repo PR" in guard_block
        assert "Fork PR" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_stops_on_identity_mismatch(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A LOGIN that disagrees with the PR author must stop before step 4, regardless of push access."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert 'STOP and report "not your PR' in guard_block
        assert "regardless of push access" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_skips_identity_check_when_login_unresolved(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        """An unresolved LOGIN (e.g. a GitHub App token) skips only the identity check, not the rest of the guard."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert "If `LOGIN` is empty" in guard_block
        assert "skip this check" in guard_block
        assert "still enforce the state and push-access checks below" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_stops_on_unavailable_head_repository(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A deleted fork (null headRepository) must stop before step 4, regardless of the other checks."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert "STOP and report that the head repository is unavailable" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_stops_on_denied_push_access(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """A false `permissions.push` result must stop before step 4."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert "STOP and report that you lack push access" in guard_block

    @pytest.mark.parametrize("fixture", ADDRESS_FIXTURES)
    def test_guard_stops_on_non_open_state_reports_it(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """The state check must both gate on OPEN and explicitly report the actual state on failure."""
        text = request.getfixturevalue(fixture)
        guard_block = text[text.index("Verify this is your PR") : text.index("Verify you are in the correct")]
        assert "STOP and report the state" in guard_block


# ---------------------------------------------------------------------------
# address-pr / integrate-pr: CI failure evidence hook (issue #1216)
# ---------------------------------------------------------------------------

# /integrate-pr reads the evidence through `sova pr wait-ci --failure-logs` (tests/test_sova_pr_git_phases.py).
CI_HOOK_FIXTURES = ADDRESS_FIXTURES


class TestCIFailureEvidenceHook:
    @pytest.mark.parametrize("fixture", CI_HOOK_FIXTURES)
    def test_project_hook_is_tried_before_falling_back(self, fixture: str, request: pytest.FixtureRequest) -> None:
        """GitHub Actions is not the only CI backend a project may run.

        The project's own `.claude/scripts/ci-failures.sh` hook (mirroring
        `prepush-check.sh`) is tried first. The GitHub Actions log read via
        `gh run view --log-failed` is not removed: it stays as the second
        tier, since GitHub Actions is still the common case and a project
        with no hook must not lose it. `gh pr checks` name+link is the final,
        last-resort tier.
        """
        text = request.getfixturevalue(fixture)
        hook_check = text.index(".claude/scripts/ci-failures.sh")
        # The failing-checks fetch (name+link) is shared by both the Actions-log
        # tier and the final name-and-link-only tier, so it appears once, before
        # the `gh run view` read that consumes its output.
        fetch = text.index("gh pr checks <PR_NUMBER> --json name,bucket,link")
        actions_log = text.index('gh run view "$RUN_ID" --log-failed')
        assert hook_check < fetch < actions_log

    @pytest.mark.parametrize("fixture", CI_HOOK_FIXTURES)
    def test_fallback_reports_failing_checks_only(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        assert 'select(.bucket == "fail" or .bucket == "cancel")' in text


# ---------------------------------------------------------------------------
# ingest-review: learn without a SOVA reviewer run (issue #1216)
# ---------------------------------------------------------------------------

INGEST_FIXTURES = ["ingest_sova_text", "ingest_dist_text"]


class TestIngestReviewFallsThroughOnNoFindings:
    @pytest.mark.parametrize("fixture", INGEST_FIXTURES)
    def test_no_findings_does_not_stop_immediately(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        step3 = text[text.index("If the output is `NO_FINDINGS`") :]
        step3 = step3[: step3.index("\n\n")]
        assert "do not stop here" in step3
        assert "Continue to step 4" in step3

    @pytest.mark.parametrize("fixture", INGEST_FIXTURES)
    def test_only_stops_when_external_comments_also_find_nothing(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        text = request.getfixturevalue(fixture)
        assert "no SOVA reviewer TaskRun and no external review comments" in text

    @pytest.mark.parametrize("fixture", INGEST_FIXTURES)
    def test_finding_parse_step_is_skippable(self, fixture: str, request: pytest.FixtureRequest) -> None:
        text = request.getfixturevalue(fixture)
        assert "skip this step if step 2 returned `NO_FINDINGS`" in text


# ---------------------------------------------------------------------------
# main-red-alert: one tracking issue per red main (issue #1188)
# ---------------------------------------------------------------------------

ALERT_SCRIPT = REPO_ROOT / ".github" / "scripts" / "main-red-alert.sh"
THIS_SHA = "a" * 40
EARLIER_SHA = "b" * 40
OTHER_SHA = "c" * 40
ALERT_RUN_URL = "https://example.test/o/r/actions/runs/1/attempts/2"
FLAKY_ID = "tests/test_a.py::TestA::test_x[1]"

# A `gh` that keeps issues in a JSON file, so a second lookup sees what an earlier call wrote. It logs every call and
# applies --jq with the real jq, which exercises the script's filters.
FAKE_GH = """\
import json, os, pathlib, subprocess, sys

args = sys.argv[1:]
state_file = pathlib.Path(os.environ["FAKE_GH_STATE"])
state = json.loads(state_file.read_text(encoding="utf-8"))
state["calls"].append(args)


def values(flag):
    return [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == flag]


def finish(payload=None):
    state_file.write_text(json.dumps(state), encoding="utf-8")
    if payload is not None:
        jq = values("--jq")
        if jq:
            sys.exit(subprocess.run(["jq", "-r", jq[0]], input=json.dumps(payload), text=True).returncode)
        print(json.dumps(payload))
    sys.exit(0)


command = " ".join(args[:2]) if args[0] != "api" else "api " + [a for a in args[1:] if a.startswith("repos/")][0]
if any(command.startswith(prefix) for prefix in state["fail"]):
    state_file.write_text(json.dumps(state), encoding="utf-8")
    sys.exit("gh: simulated failure")
issue = next((i for i in state["issues"] if str(i["number"]) == args[2]), None) if args[0] == "issue" else None
if command == "issue list":
    # The search index lags: only a label listing sees an issue created a moment ago.
    assert "--search" not in args and values("--state") == ["open"] and values("--limit") == ["200"], args
    labels = set(values("--label"))
    finish([i for i in state["issues"] if i["state"] == "OPEN" and labels <= {n["name"] for n in i["labels"]}])
if command == "issue view":
    finish(issue)
if command == "issue create":
    labels = [{"name": name} for name in values("--label")]
    new = {"title": values("--title")[0], "body": values("--body")[0], "labels": labels}
    state["issues"].append({"number": 100 + len(state["issues"]), "state": "OPEN", "comments": [], **new})
elif command == "issue comment":
    issue["comments"].append({"author": {"login": "github-actions"}, "body": values("--body")[0]})
    if state["closed_meanwhile"]:
        issue["state"] = "CLOSED"
elif command == "issue close":
    issue["comments"].extend({"author": {"login": "github-actions"}, "body": body} for body in values("--comment"))
    issue["state"] = "CLOSED"
elif command == "issue reopen":
    issue["state"] = "OPEN"
elif command == "issue edit":
    kept = [n for n in issue["labels"] if n["name"] not in values("--remove-label")]
    issue["labels"] = kept + [{"name": name} for name in values("--add-label")]
elif command.startswith("api repos/o/r/compare/"):
    status = state["compare"]
    if isinstance(status, dict):
        status = status[command.split("compare/")[1].split("...")[0]]
    finish({"status": status})
elif command.startswith("api repos/o/r/actions/runs/1/artifacts"):
    finish({"artifacts": [{"name": name} for name in ["coverage-xml", *state["artifacts"]]]})
elif command == "run download":
    target = pathlib.Path(values("--dir")[0])
    target.mkdir(parents=True, exist_ok=True)
    ids = state["artifacts"][values("--name")[0]]
    (target / "flaky-tests.txt").write_text("".join(f"{i}\\n" for i in ids), encoding="utf-8")
else:
    sys.exit(f"unexpected gh call: {args}")
finish()
"""


def _comment(body: str, login: str = "github-actions") -> dict:
    return {"author": {"login": login}, "body": body}


def _issue(number: int, title: str, *, body: str = "", comments: tuple[str, ...] = (), labels: tuple[str, ...]) -> dict:
    return {
        "number": number,
        "title": title,
        "body": body,
        "state": "OPEN",
        "labels": [{"name": name} for name in labels],
        "comments": [_comment(comment) for comment in comments],
    }


def _alert_issue(*commits: str, title: str = RED_MAIN_ISSUE_TITLE) -> dict:
    """An alert issue whose body, then comments, record *commits* in the script's own format."""
    records = [f"CI failed.\n\n- Commit: https://example.test/o/r/commit/{sha}\n- Run: x" for sha in commits]
    body, *comments = records or [""]
    return _issue(7, title, body=body, comments=tuple(comments), labels=(RED_MAIN_ISSUE_LABEL, "type: bug"))


@dataclass
class AlertRun:
    returncode: int
    output: str
    issues: list[dict]
    calls: list[list[str]]

    @property
    def writes(self) -> list[str]:
        """The commands that changed something, in order: `issue comment 7`, `issue create`, ..."""
        reads = (["issue", "list"], ["issue", "view"], ["run", "download"])
        changing = [call for call in self.calls if call[0] != "api" and call[:2] not in reads]
        return [" ".join(call[: 2 if call[1] == "create" else 3]) for call in changing]


@pytest.fixture
def run_alert(tmp_path: Path) -> Callable[..., AlertRun]:
    """Run main-red-alert.sh against the fake gh; a later call in one test sees the issues the earlier one left."""
    state_file = tmp_path / "gh-state.json"
    fake = tmp_path / "fake_gh.py"
    fake.write_text(FAKE_GH, encoding="utf-8")
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8")
    gh.chmod(0o755)

    def run(
        mode: str, *, results: tuple[str, ...] = ("success", "success"), run_id: str = "1", **state: object
    ) -> AlertRun:
        known = {"issues": [], "compare": "ahead", "artifacts": {}, "fail": [], "closed_meanwhile": False}
        if state_file.exists():
            known = json.loads(state_file.read_text(encoding="utf-8"))
        state_file.write_text(json.dumps({**known, **state, "calls": []}), encoding="utf-8")
        env = {
            **os.environ,
            "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
            "FAKE_GH_STATE": str(state_file),
            "NEEDS_JSON": json.dumps(
                {job: {"result": result} for job, result in zip(("checks", "python-test"), results, strict=True)}
            ),
            "RUN_ID": run_id,
            "RUN_URL": ALERT_RUN_URL,
            "COMMIT_SHA": THIS_SHA,
            "GH_REPO": "o/r",
            "GITHUB_SERVER_URL": "https://example.test",
        }
        result = subprocess.run(["bash", str(ALERT_SCRIPT), mode], env=env, capture_output=True, text=True, check=False)
        after = json.loads(state_file.read_text(encoding="utf-8"))
        return AlertRun(result.returncode, result.stdout + result.stderr, after["issues"], after["calls"])

    return run


class TestReRunOnMain:
    def test_only_a_push_to_main_re_runs(self, ci_text: str) -> None:
        """A pull request must run plain `make test-ci`: nothing there may record a flake, so a pass would hide it."""
        step = _step(ci_text, "python-test", "Run tests")
        on_main = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
        runner = f"${{{{ {on_main} && '.github/scripts/rerun-failed-tests.sh' || 'make test-ci' }}}}"
        assert step["run"] == f"{runner} ${{{{ !matrix.coverage && 'TEST_CI_COVERAGE=' || '' }}}}"
        assert "continue-on-error" not in step

    def test_the_flaky_list_is_published_under_the_name_the_alert_job_reads(self, ci_text: str) -> None:
        steps = _steps(ci_text, "python-test")
        names = [step.get("name") for step in steps]
        upload = steps[names.index("Upload the flaky test list")]
        assert names.index("Upload the flaky test list") == names.index("Run tests") + 1
        assert upload["if"] == "steps.tests.outputs.flaky == 'true'"
        attempt_name = "flaky-tests-py${{ matrix.python-version }}-attempt${{ github.run_attempt }}"
        assert upload["with"]["name"] == attempt_name
        # A failed upload must not turn a passing suite red and hold merges.
        assert upload["continue-on-error"] is True
        assert upload["with"]["path"] == "${{ runner.temp }}/flaky-tests.txt"
        # A missing list fails the upload step, which shows as an error on the run.
        assert upload["with"]["if-no-files-found"] == "error"


class TestMainRedAlert:
    @pytest.fixture
    def jobs(self, ci_text: str) -> dict:
        return yaml.safe_load(ci_text)["jobs"]

    def test_waits_for_every_other_job(self, jobs: dict) -> None:
        assert set(jobs["main-red-alert"]["needs"]) == set(jobs) - {"main-red-alert"}

    def test_runs_on_every_push_to_main_and_nothing_else(self, jobs: dict) -> None:
        # Without always(), the implicit success() gate skips the job whenever a need failed.
        expected = "always() && github.event_name == 'push' && github.ref == 'refs/heads/main'"
        assert jobs["main-red-alert"]["if"] == expected

    def test_alerts_are_serialised_and_none_is_dropped(self, jobs: dict) -> None:
        # Without `queue: max` a green run waiting for the group replaces a red one, and that break goes unreported.
        expected = {"group": "main-red-alert", "cancel-in-progress": False, "queue": "max"}
        assert jobs["main-red-alert"]["concurrency"] == expected

    def test_no_other_job_declares_write_permission_in_yaml(self, ci_text: str, jobs: dict) -> None:
        # Checks the YAML only: jobs without a permissions block inherit the repository's
        # default token permission, which this file cannot see (docs/workflow-history.md).
        expected = {"contents": "read", "actions": "read", "issues": "write"}
        assert jobs["main-red-alert"]["permissions"] == expected
        assert "permissions" not in yaml.safe_load(ci_text)
        others = [name for name in jobs if name != "main-red-alert"]
        assert all("write" not in str(jobs[name].get("permissions", "")) for name in others)

    def test_an_issue_failure_does_not_fail_the_run(self, jobs: dict) -> None:
        # sonarcloud.yml scans only a commit whose CI run passed.
        assert jobs["main-red-alert"]["continue-on-error"] is True

    def test_run_url_names_the_attempt(self, jobs: dict) -> None:
        assert jobs["main-red-alert"]["env"]["RUN_URL"].endswith("/attempts/${{ github.run_attempt }}")

    def test_flakes_are_recorded_even_when_reporting_the_state_failed(self, jobs: dict) -> None:
        checkout, report, record = jobs["main-red-alert"]["steps"]
        assert checkout["with"]["persist-credentials"] is False
        assert report["run"] == ".github/scripts/main-red-alert.sh report"
        assert record["run"] == ".github/scripts/main-red-alert.sh record"
        assert record["if"] == "${{ !cancelled() }}"

    @_NEEDS_JQ
    @pytest.mark.parametrize(
        ("issues", "closed_meanwhile", "expected_writes"),
        [
            ([_alert_issue(OTHER_SHA, EARLIER_SHA)], False, ["issue comment 7"]),
            # A maintainer closed it after the lookup: the comment alone would hold nothing.
            ([_alert_issue(EARLIER_SHA)], True, ["issue comment 7", "issue reopen 7"]),
            ([_alert_issue(EARLIER_SHA, title=RED_MAIN_ISSUE_TITLE + " (copy)")], False, ["issue create"]),
            ([], False, ["issue create"]),
        ],
        ids=["comments-on-open-issue", "reopens-an-issue-closed-meanwhile", "ignores-near-title", "creates-when-none"],
    )
    def test_a_failure_opens_or_updates_exactly_one_issue(
        self,
        run_alert: Callable[..., AlertRun],
        issues: list[dict],
        closed_meanwhile: bool,
        expected_writes: list[str],
    ) -> None:
        run = run_alert("report", results=("failure", "cancelled"), issues=issues, closed_meanwhile=closed_meanwhile)
        assert run.returncode == 0, run.output
        assert run.writes == expected_writes
        created = expected_writes == ["issue create"]
        alert = run.issues[-1]
        text = alert["body"] if created else alert["comments"][-1]["body"]
        assert alert["state"] == "OPEN"
        assert f"https://example.test/o/r/commit/{THIS_SHA}" in text
        assert ALERT_RUN_URL in text
        assert "- checks (failure)\n- python-test (cancelled)" in text
        # Only a comment reports the range, from the last commit recorded: a new issue has no earlier alert.
        compare = f"Changes since the last alert: https://example.test/o/r/compare/{EARLIER_SHA}...{THIS_SHA}"
        assert (compare in text) != created
        if created:
            # red_main_issue() finds the alert by this title and label; human-only keeps the pipeline off it.
            assert alert["title"] == RED_MAIN_ISSUE_TITLE
            assert [n["name"] for n in alert["labels"]] == ["type: bug", RED_MAIN_ISSUE_LABEL, "agent:human-only"]

    @_NEEDS_JQ
    def test_only_the_job_that_failed_is_named(self, run_alert: Callable[..., AlertRun]) -> None:
        run = run_alert("report", results=("success", "failure"))
        assert "- python-test (failure)" in run.issues[0]["body"]
        assert "checks" not in run.issues[0]["body"]

    @_NEEDS_JQ
    @pytest.mark.parametrize(
        ("compare", "wording"), [("ahead", "a later commit"), ("identical", "a re-run of the same commit")]
    )
    def test_a_green_push_closes_the_alert(
        self, run_alert: Callable[..., AlertRun], compare: str, wording: str
    ) -> None:
        # The person's comment links another commit, which is not a record of a failure.
        alert = _alert_issue(OTHER_SHA, EARLIER_SHA)
        alert["comments"].append(_comment(f"Fix: https://example.test/o/r/commit/{'d' * 40}"))
        # Nor is a record line that someone else wrote.
        alert["comments"].append(_comment(f"- Commit: https://example.test/o/r/commit/{'e' * 40}", "someone"))
        run = run_alert("report", issues=[alert], compare=compare)
        assert run.returncode == 0, run.output
        assert run.writes == ["issue close 7"]
        compared = sorted(arg for call in run.calls if call[0] == "api" for arg in call if "/compare/" in arg)
        assert compared == [f"repos/o/r/compare/{sha}...{THIS_SHA}" for sha in (EARLIER_SHA, OTHER_SHA)]
        comment = run.issues[0]["comments"][-1]["body"]
        assert run.issues[0]["state"] == "CLOSED"
        assert wording in comment
        assert f"https://example.test/o/r/commit/{THIS_SHA}" in comment
        assert ALERT_RUN_URL in comment

    @_NEEDS_JQ
    @pytest.mark.parametrize(
        "state",
        [
            {"compare": "behind"},
            {"compare": "diverged"},
            {"fail": ["api repos/o/r/compare/"]},
            {"issues": [_alert_issue()]},
        ],
        ids=["behind", "diverged", "unreadable", "no-recorded-commit"],
    )
    def test_a_green_push_that_proves_nothing_leaves_the_alert_open(
        self, run_alert: Callable[..., AlertRun], state: dict
    ) -> None:
        run = run_alert("report", **{"issues": [_alert_issue(EARLIER_SHA)], **state})
        assert run.returncode == 0, run.output
        assert run.writes == []
        assert "::warning" in run.output

    @_NEEDS_JQ
    def test_an_older_failure_reported_last_does_not_hide_a_newer_one(self, run_alert: Callable[..., AlertRun]) -> None:
        # OTHER_SHA failed after this commit but was recorded first: this green run does not cover it.
        compare = {OTHER_SHA: "behind", EARLIER_SHA: "ahead"}
        run = run_alert("report", issues=[_alert_issue(OTHER_SHA, EARLIER_SHA)], compare=compare)
        assert run.returncode == 0, run.output
        assert run.writes == []
        assert "::warning" in run.output

    @_NEEDS_JQ
    @pytest.mark.parametrize("results", [("success", "success"), ("success", "skipped")])
    def test_nothing_is_written_when_there_is_nothing_to_report(
        self, run_alert: Callable[..., AlertRun], results: tuple[str, ...]
    ) -> None:
        # A skipped job proves nothing about main, so it neither alerts nor closes an open alert.
        issues = [] if "skipped" not in results else [_alert_issue(EARLIER_SHA)]
        run = run_alert("report", results=results, issues=issues)
        assert run.returncode == 0, run.output
        assert run.writes == []

    @_NEEDS_JQ
    @pytest.mark.parametrize("results", [("success", "failure"), ("success", "success")], ids=["red", "green"])
    @pytest.mark.parametrize("failing", ["issue list", "issue view"])
    def test_a_failed_issue_lookup_fails_the_job(
        self, run_alert: Callable[..., AlertRun], results: tuple[str, ...], failing: str
    ) -> None:
        run = run_alert("report", results=results, issues=[_alert_issue(EARLIER_SHA)], fail=[failing])
        assert run.returncode != 0
        assert "simulated failure" in run.output
        assert run.writes == []

    @_NEEDS_JQ
    def test_a_first_flake_opens_an_issue_for_its_test_file(self, run_alert: Callable[..., AlertRun]) -> None:
        run = run_alert("record", artifacts={"flaky-tests-py3.14": [FLAKY_ID]})
        assert run.returncode == 0, run.output
        assert run.writes == ["issue create"]
        issue = run.issues[0]
        assert "<!-- flaky-test-file: tests/test_a.py -->" in issue["body"]
        assert [n["name"] for n in issue["labels"]] == ["type: bug", "priority: medium", "flaky-test"]
        for expected in (FLAKY_ID, "3.14", f"https://example.test/o/r/commit/{THIS_SHA}", ALERT_RUN_URL):
            assert expected in issue["body"]

    @_NEEDS_JQ
    def test_flakes_in_one_file_share_its_issue(self, run_alert: Callable[..., AlertRun]) -> None:
        other = _issue(5, "other", body="<!-- flaky-test-file: tests/test_ab.py -->", labels=("flaky-test",))
        run = run_alert(
            "record",
            issues=[other],
            artifacts={
                "flaky-tests-py3.12": [FLAKY_ID, "tests/test_a.py::test_y"],
                "flaky-tests-py3.14": ["tests/test_b.py::test_z"],
            },
        )
        assert run.returncode == 0, run.output
        assert run.writes == ["issue create", "issue comment 101", "issue create"]
        assert "tests/test_a.py::test_y" in run.issues[1]["comments"][0]["body"]
        assert run.issues[0]["comments"] == []

    @_NEEDS_JQ
    @pytest.mark.parametrize(
        ("before", "after"),
        [
            ("priority: medium", "priority: high"),
            ("priority: critical", "priority: critical"),
            ("priority: high", "priority: high"),
        ],
    )
    def test_the_third_occurrence_raises_the_priority(
        self, run_alert: Callable[..., AlertRun], before: str, after: str
    ) -> None:
        def priorities(run: AlertRun) -> list[str]:
            return [n["name"] for n in run.issues[0]["labels"] if n["name"].startswith("priority: ")]

        # Written by a person: its history is prose, so only the recorded occurrences count.
        body = "<!-- flaky-test-file: tests/test_a.py -->\nSeen three times."
        issue = _issue(5, "flaky", body=body, labels=("flaky-test", "type: bug", before))
        artifacts = {"flaky-tests-py3.12": [FLAKY_ID]}
        run_alert("record", issues=[issue], artifacts=artifacts)
        # The fake serves run 1 only, so later runs differ by Python version here.
        second = run_alert("record", artifacts={"flaky-tests-py3.13": [FLAKY_ID]})
        assert priorities(second) == [before]
        third = run_alert("record", artifacts={"flaky-tests-py3.14": [FLAKY_ID]})
        assert third.returncode == 0, third.output
        assert priorities(third) == [after]
        assert len(third.issues[0]["comments"]) == 3

    @_NEEDS_JQ
    def test_each_attempt_is_recorded_once_and_others_markers_do_not_count(
        self, run_alert: Callable[..., AlertRun]
    ) -> None:
        body = "<!-- flaky-test-file: tests/test_a.py -->"
        issue = _issue(5, "flaky", body=body, labels=("flaky-test", "priority: medium"))
        issue["comments"] = [_comment(f"<!-- flaky-occurrence: {i} -->", "someone") for i in range(3)]
        artifacts = {f"flaky-tests-py3.12-attempt{n}": [FLAKY_ID] for n in (1, 2)}
        run = run_alert("record", issues=[issue], artifacts=artifacts)
        assert run.returncode == 0, run.output
        assert run.writes == ["issue comment 5"]
        assert "- Python: 3.12\n" in run.issues[0]["comments"][-1]["body"]

    @_NEEDS_JQ
    def test_re_running_the_job_records_nothing_twice(self, run_alert: Callable[..., AlertRun]) -> None:
        ids = [FLAKY_ID, "tests/test_a.py::test_y"]
        run_alert("record", artifacts={"flaky-tests-py3.12": ids})
        again = run_alert("record")
        assert again.returncode == 0, again.output
        assert again.writes == []

    @_NEEDS_JQ
    @pytest.mark.parametrize(
        ("fail", "ok"),
        [
            ([], True),
            (["api repos/o/r/actions/runs/1/artifacts"], False),
            (["run download"], False),
            (["issue list"], False),
            (["issue view"], False),
            (["issue comment"], False),
        ],
        ids=["no-artifact", "listing-fails", "download-fails", "lookup-fails", "view-fails", "comment-fails"],
    )
    def test_a_flake_is_never_dropped_silently(
        self, run_alert: Callable[..., AlertRun], fail: list[str], ok: bool
    ) -> None:
        issue = _issue(5, "flaky", body="<!-- flaky-test-file: tests/test_a.py -->", labels=("flaky-test",))
        artifacts = {} if ok else {"flaky-tests-py3.12": [FLAKY_ID]}
        run = run_alert("record", issues=[issue], artifacts=artifacts, fail=fail)
        assert (run.returncode == 0) is ok, run.output
        assert ("simulated failure" in run.output) is not ok
        assert run.issues[0]["comments"] == []

    @pytest.mark.parametrize("args", [[], ["reprot"]])
    def test_an_unknown_mode_is_a_usage_error(self, args: list[str]) -> None:
        result = subprocess.run(["bash", str(ALERT_SCRIPT), *args], capture_output=True, text=True, check=False)
        assert result.returncode == 2
