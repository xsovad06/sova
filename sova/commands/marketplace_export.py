"""Export a subset of SOVA's canonical commands to the plugins/sova/ marketplace package (`make marketplace`).

The Claude AI Helpers Marketplace (https://github.com/openshift-eng/ai-helpers) expects its own sections and frontmatter
fields, so the package is derived from the canonical commands instead of being edited by hand
(docs/architecture/command-marketplace-plugin.md).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from sova.commands.catalog import get_canonical_dir, parse_frontmatter
from sova.commands.templates import dedash_prose, workflow_reference_re

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_COMMANDS_DIR = get_canonical_dir()
_PLUGIN_DIR = _REPO_ROOT / "plugins" / "sova"
_PLUGIN_COMMANDS_DIR = _PLUGIN_DIR / "commands"
_PLUGIN_JSON_PATH = _PLUGIN_DIR / ".claude-plugin" / "plugin.json"
_MARKETPLACE_JSON_PATH = _REPO_ROOT / ".claude-plugin" / "marketplace.json"
_CHANGELOG_PATH = _REPO_ROOT / "CHANGELOG.md"
# A released section of CHANGELOG.md, as scripts/changelog.py writes it: "## 0.1.0 (2026-11-27)".
_RELEASE_HEADING_RE = re.compile(r"^## (\d+\.\d+\.\d+) \(", re.MULTILINE)

PLUGIN_NAME = "sova"
PLUGIN_DESCRIPTION = (
    "Autonomous AI-assisted development workflow commands: TDD development, "
    "spec-first planning, pre-push review, PR creation, and systematic debugging"
)
PLUGIN_AUTHOR = "SOVA"

# The 6 commands selected for standalone marketplace publication (issue #324): the
# self-contained workflow commands that need no SOVA infrastructure (DB, handoff
# system, adapters) and therefore work in any Claude Code project.
SELECTED_COMMANDS = ["develop", "spec", "review", "pr", "debug", "test"]

# Illustrative example invocations. These cannot be derived from a command's frontmatter
# or body (they require picking a realistic argument), so they are the one piece of
# per-command metadata authored by hand rather than mechanically extracted from the source.
_EXAMPLES = {
    "develop": "/sova:develop Add rate limiting to the login endpoint",
    "spec": "/sova:spec Add rate limiting to the login endpoint",
    "review": "/sova:review",
    "pr": "/sova:pr",
    "debug": "/sova:debug Login returns 500 when the email has a plus sign",
    "test": "/sova:test",
}

# `sova pr` (issue #1337) runs the mechanical phases of the canonical `/pr`, and a project that installed only this
# plugin has no `sova` CLI, so each call is replaced with generic shell that prints the same verdict lines.
_GENERIC_BASE = """\
BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) \
BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; \
*) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
[ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
"""
# Prose only, as the canonical text check sees it: fenced blocks and code spans are removed before matching.
_GENERIC_PROSE = """\
prose() { awk '/^[[:space:]]*(```|~~~)/{f=!f; next} !f' | sed -E 's/``([^`]|`[^`])*``//g; s/`[^`]*`//g'; }
"""
_GENERIC_CHECK_TEXT = (
    _GENERIC_BASE
    + _GENERIC_PROSE
    + """\
ATTRIBUTION='^co-authored-by:|generated with claude|noreply@anthropic\\.com|^claude <'
git log "origin/$BASE"..HEAD --format='%an <%ae>%n%cn <%ce>%n%B' | grep -iE "$ATTRIBUTION"
grep -iE "$ATTRIBUTION" "$BODY_FILE"
git log "origin/$BASE"..HEAD --format='%ae%n%ce' | sort -u | grep -vxF "$(git config user.email)"
git log "origin/$BASE"..HEAD --format='%s%n%b' | prose | grep -nF ' -- '
prose < "$BODY_FILE" | grep -nF ' -- '
prose < "$BODY_FILE" | grep -noiE \\
  '\\b(close[sd]?|fix(e[sd])?|resolve[sd]?)[[:space:]]*:?[[:space:]]+#[0-9]+' | grep -vE "#$ISSUE\\$"
"""
)
_GENERIC_WAIT_CI = """\
PR_NUM=$(gh pr view --json number --jq .number) || { echo "Unable to resolve the PR number" >&2; exit 1; }
PR_BASE=$(gh pr view "$PR_NUM" --json baseRefName --jq .baseRefName) \\
  || { echo "Unable to resolve the PR base" >&2; exit 1; }
# Required check names from the base branch's rulesets: when any exist, only they decide and each must register.
REQ=$(gh api "repos/{owner}/{repo}/rules/branches/$PR_BASE" --jq '[.[] | select(.type == "required_status_checks")
  | .parameters.required_status_checks[]?.context] | unique' 2>/dev/null)
case "$REQ" in "["*) ;; *) REQ="[]" ;; esac
NO_CI=0
for i in $(seq 1 16); do
  # Resolved every poll: a push during the wait moves the head, and the runs lookup and verdicts must name this one.
  SHA=$(gh pr view "$PR_NUM" --json headRefOid --jq .headRefOid) \\
    || { echo "Unable to resolve the PR head" >&2; exit 1; }
  OUT=$(gh pr checks "$PR_NUM" --json name,bucket,link 2>&1)
  case "$OUT" in *"no checks reported"*) OUT="[]" ;; esac
  STATS=$(jq -r --argjson req "$REQ" 'if type != "array" then error("not a check list") else
    (if ($req | length) > 0 then map(select(.name as $n | $req | index($n))) else . end) as $d
    | [($d | length), ($d | map(select(.bucket == "pending")) | length),
       ($d | map(select(.bucket == "cancel")) | length),
       ($d | map(select(.bucket != "pass" and .bucket != "skipping" and .bucket != "pending"
                         and .bucket != "cancel")) | length),
       (($req - map(.name)) | length), length] | @tsv end' <<<"$OUT" 2>/dev/null) \\
    || { echo "Unable to read the PR's checks: $OUT" >&2; exit 1; }
  IFS=$'\\t' read -r TOTAL PENDING CANCELED FAILED MISSING ALL <<<"$STATS"
  jq -r '.[] | "\\(.bucket)\\t\\(.name)\\t\\(.link)"' <<<"$OUT"
  [ "$MISSING" -gt 0 ] && echo "missing: $MISSING required check(s) not registered"
  if [ "$TOTAL" -gt 0 ] && [ "$PENDING" -eq 0 ]; then
    if [ "$FAILED" -gt 0 ]; then echo "CI FAILED: $FAILED of $TOTAL did not pass"; exit 0
    elif [ "$CANCELED" -gt 0 ]; then echo "CI CANCELED: $CANCELED of $TOTAL canceled"; exit 0
    elif [ "$MISSING" -eq 0 ]; then echo "CI PASSED: all $TOTAL passed or were skipped (head $SHA)"; exit 0; fi
  fi
  # No check at all: five polls in a row with no workflow run either means CI never triggered for this head.
  if [ "$ALL" -eq 0 ]; then
    RUNS=$(gh api "repos/{owner}/{repo}/actions/runs?head_sha=$SHA&per_page=1" --jq .total_count 2>&1) \\
      || { echo "Unable to list the workflow runs for head $SHA: $RUNS" >&2; exit 1; }
    case "$RUNS" in
      0) NO_CI=$((NO_CI + 1)) ;;
      ''|*[!0-9]*) echo "Unable to read the workflow run count: $RUNS" >&2; exit 1 ;;
      *) NO_CI=0 ;;
    esac
    if [ "$NO_CI" -ge 5 ]; then echo "NO CI TRIGGERED: no check and no workflow run for head $SHA"; exit 0; fi
  else NO_CI=0; fi
  [ "$i" -lt 16 ] && sleep 30
done
if [ "$ALL" -eq 0 ]; then echo "NO CHECKS: none reported on the PR head"
else echo "CI PENDING: $PENDING of $TOTAL still pending"; fi
"""

_Replacement = str | Callable[[re.Match[str]], str]


def _call_line(command: str) -> re.Pattern[str]:
    """A shell line that is exactly *command*, at any indentation (captured as ``indent``)."""
    return re.compile(rf"(?m)^(?P<indent>[ \t]*){re.escape(command)}\n")


def _indented(block: str) -> Callable[[re.Match[str]], str]:
    """Replace the matched line with *block*, each line at the matched line's indentation."""
    return lambda match: "".join(f"{match.group('indent')}{line}\n" for line in block.splitlines())


# Applied to every canonical command body: SOVA template variables and SOVA-specific file references mean nothing to a
# standalone marketplace user, so they become generic wording.
_SUBSTITUTIONS: list[tuple[re.Pattern[str], _Replacement]] = [
    # The `sova pr` calls of /pr (issue #1337), each with the prose that names what only the subcommand does.
    (_call_line('sova pr check-text --body-file "$BODY_FILE" --issue "$ISSUE"'), _indented(_GENERIC_CHECK_TEXT)),
    (_call_line("BASE=$(sova pr base) || exit 1"), _indented(_GENERIC_BASE)),
    (_call_line("sova pr wait-ci --push-checks"), _indented(_GENERIC_WAIT_CI)),
    # `sova pr title-scope` (issue #1650) fits a title to SOVA's own silent-revert guard, which a project that
    # installed only this plugin does not run, so the exported /pr keeps the title as written.
    (
        re.compile(
            r" On a squash or merge the silent-revert guard judges[^\n]*\n[ \t]*```bash\n"
            r"[ \t]*sova pr title-scope [^\n]*\n[ \t]*```\n"
        ),
        "\n",
    ),
    (
        re.compile(r"It waits on the PR head's checks and returns within 540 seconds\.[^\n]*never a CI result\."),
        "It polls the PR head's checks every 30 seconds, at most 16 times (about 8 minutes). Every check must end as "
        "`pass` or `skipping`, and an empty check list is never a pass. A line starting `Unable to` is a failed "
        "lookup, never a CI result.",
    ),
    (
        re.compile(r"read the failure logs with `sova pr wait-ci --failure-logs` \([^)]*\)"),
        "read the failure logs (the project's `.claude/scripts/ci-failures.sh <PR>` hook when executable, else "
        "`gh run view <run_id> --log-failed` for each failing check whose `link` is a GitHub Actions run)",
    ),
    (
        re.compile(r"- \*\*`ERROR:`\*\*: a `gh` or network failure"),
        "- **A line starting `Unable to`**: a `gh` or network failure",
    ),
    # The full-check reuse cache (sova.core.check_cache) needs the `sova` CLI, which a plugin user does not have, so the
    # block collapses to a plain "run the check command" (docs/architecture/check-reuse-marker.md). Must precede the
    # {{ check_cmd }} entry below, which would put prose into these patterns' own shell strings.
    (
        re.compile(
            r"(?P<indent>[ \t]*)if sova checks should-skip \{\{\s*(?P<cmd>(?:fast_)?check_cmd)_q\s*\}\}; then\n"
            r"[ \t]*echo \"[^\"\n]*\"\n"
            r"[ \t]*else\n"
            r"[ \t]*\{\{\s*(?P=cmd)\s*\}\} && \{ sova checks record \{\{\s*(?P=cmd)_q\s*\}\} --passed "
            r"\|\| true; \}\n"
            r"[ \t]*fi\n"
        ),
        "\\g<indent>{{ check_cmd }}\n",
    ),
    (
        re.compile(
            r", skipping only when an identical check already passed earlier in this autonomous pipeline "
            r"cycle for this exact worktree state \(a no-op outside the autonomous pipeline: "
            r"`sova checks should-skip` only ever reports a skip there\)"
        ),
        "",
    ),
    # A standalone plugin user has no fast_check_cmd setting and no pipeline
    # gate running the full check later, so the fast-check wording reverts to
    # running the full check (both placeholders render as the same prose).
    (re.compile(r"the project's fast check\b"), "the full CI-equivalent checks"),
    (
        re.compile(
            r"If `\{\{\s*fast_check_cmd\s*\}\}` differs from `\{\{\s*check_cmd\s*\}\}`, "
            r"run only `\{\{\s*fast_check_cmd\s*\}\}`; the autonomous pipeline runs "
            r"`\{\{\s*check_cmd\s*\}\}` once in its own gate\. "
            r"If they match, run it and, when it is not the target CI runs"
        ),
        "That command is only as complete as the project configured it: if it is not the same target CI runs",
    ),
    # The fix-loop sentence that follows that block explains why a pass is
    # recorded only from inside the chain; with the chain itself collapsed
    # away above, the explanation has nothing left to refer to.
    (
        re.compile(r"fix and re-run the whole block above \(up to 3 attempts\)\.[^\n]*\n"),
        "fix and re-run (up to 3 attempts).\n",
    ),
    # The provider-neutral form of Claude's own $ARGUMENTS token, which a plugin user's slash commands need literally.
    (re.compile(r"\{\{\s*arguments\s*\}\}"), "$ARGUMENTS"),
    (
        re.compile(r"\{\{\s*(?:fast_)?check_cmd\s*\}\}"),
        "the project's CI-equivalent check command (see its Makefile, package.json scripts, or CI config)",
    ),
    (
        re.compile(r"\{\{\s*lint_cmd\s*\}\}"),
        "the project's lint command (see its Makefile, package.json scripts, or CI config)",
    ),
    (
        re.compile(r"\{\{\s*test_cmd\s*\}\}"),
        "the project's test command (see its Makefile, package.json scripts, or CI config)",
    ),
    # Commands outside SELECTED_COMMANDS do not ship with the plugin, so each reference to one becomes a description of
    # the action. `/verify-local` needs no entry: the canonical text already guards it. References to bundled commands
    # are `/name` by now (_IN_PLUGIN_WORKFLOW_RE), so only the others still have the neutral "`name` workflow" form.
    (
        re.compile(r"Run the `find-task` workflow to pick the next issue"),
        "Select the next issue from the project's task source",
    ),
    (
        re.compile(r"Run `/develop` or the `develop-full` workflow with the issue number to implement"),
        "Run `/develop` with the issue number to implement; for the full cycle, continue with "
        "`/test`, `/review`, and `/pr`",
    ),
    (
        re.compile(r"Use the `develop-full` workflow instead for end-to-end \(develop \+ test \+ review \+ PR\)"),
        "For end-to-end work, run `/develop`, `/test`, `/review`, and `/pr` in sequence",
    ),
    (
        re.compile(r"Use the `develop-full` workflow for the complete develop-test-review-pr cycle"),
        "For the complete develop-test-review-pr cycle, run `/develop`, `/test`, `/review`, and `/pr` in sequence",
    ),
    (
        re.compile(r"say in the report that a person can run `/extract-knowledge`\."),
        "say in the report what a person should record in the project's knowledge documents.",
    ),
    (
        re.compile(r"the `develop-full` workflow \(Phase 2\) or manual pre-push check"),
        "`/develop`, or a manual pre-push check",
    ),
    (
        re.compile(r"Use the `review-pr` workflow instead"),
        "Use the review steps above to inspect the PR diff and changed files instead",
    ),
    (
        re.compile(r"Run the `review-pr` workflow against this PR to review the actual diff that will be merged:"),
        "Review the actual diff that will be merged, as a senior engineer would:",
    ),
    (
        re.compile(r"Execute the `review-pr` workflow's analysis in full \(fetch diff, read files, deep analysis\)"),
        "Fetch the diff, read every changed file, and analyse it deeply",
    ),
    (re.compile(r"Run the `address-pr` workflow to fix the findings:"), "Fix the findings:"),
    (re.compile(r"Status: ready for /integrate-pr"), "Status: ready to merge"),
    (
        re.compile(r"Run `/review` or the `review-full` workflow to catch issues before pushing"),
        "Run `/review` to catch issues before pushing",
    ),
    (
        re.compile(
            r"the `develop-full` workflow -> the `review-full` workflow -> `/pr` -> the `integrate-pr` workflow"
        ),
        "`/develop` -> `/review` -> `/pr`",
    ),
    (
        re.compile(r"Run the `integrate-pr` workflow for merge, cleanup, and knowledge extraction"),
        "merge the PR, delete the branch, and capture anything learned",
    ),
    (
        re.compile(r"Run the `rearrange-commits` workflow"),
        "Reorganize the branch's commits into clean, logical units",
    ),
    # A plugin user has neither the `sova` CLI nor the package, so SOVA's config lookups become generic instructions.
    (
        re.compile(
            r"Determine the task source by running `sova config` and reading the `task_source` row "
            r"\(configuration lives in `\.claude/sova\.db`, not in a file\)\."
        ),
        "Determine the task source (GitHub, Jira, or other) from the project's own config or conventions.",
    ),
    (
        re.compile(
            r"```bash\n"
            r"    sova config get external_reviews\.coderabbit\.trigger_review\n"
            r"    ```\n"
            r"    If it prints `True` and the PR"
        ),
        "If the project uses an automated reviewer such as CodeRabbit and the PR",
    ),
]


def read_release_version() -> str:
    """The newest released version in CHANGELOG.md.

    pyproject.toml carries none: setuptools-scm derives it from git tags, which a shallow checkout lacks. Raises
    ValueError when there is no released section instead of inventing a version.
    """
    text = _CHANGELOG_PATH.read_text(encoding="utf-8")
    match = _RELEASE_HEADING_RE.search(text)
    if match is None:
        raise ValueError(f"{_CHANGELOG_PATH} has no released version: run `make changelog RELEASE=X.Y.Z`")
    return match.group(1)


# A "`name` workflow" reference to one of this plugin's own commands becomes a real `/name`. Applied before
# _SUBSTITUTIONS, which rewrites references to commands the plugin does not bundle. A leading "the " is swallowed, so
# the result is not "the `/test`".
_IN_PLUGIN_WORKFLOW_RE = [
    (re.compile(rf"(?:the\s+)?{workflow_reference_re(name).pattern}"), f"`/{name}`") for name in SELECTED_COMMANDS
]


def _apply_substitutions(body: str) -> str:
    for pattern, replacement in _IN_PLUGIN_WORKFLOW_RE:
        body = pattern.sub(replacement, body)
    for pattern, replacement in _SUBSTITUTIONS:
        body = pattern.sub(replacement, body)
    return body


def _argument_hint(inputs: list[str]) -> str:
    return "<" + "|".join(inputs) + ">" if inputs else ""


def _as_str_list(value: object) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def render_command(name: str) -> str:
    """Mechanically transform a canonical sova/commands/data/commands/{name}.md into marketplace format."""
    source = _COMMANDS_DIR / f"{name}.md"
    parsed = parse_frontmatter(source.read_text(encoding="utf-8"))
    if parsed is None:
        raise ValueError(f"{source} has no valid frontmatter")
    fields, body = parsed

    description = dedash_prose(_apply_substitutions(str(fields.get("description", ""))))
    category = str(fields.get("category", "core"))
    inputs = _as_str_list(fields.get("inputs"))
    outputs = _as_str_list(fields.get("outputs"))
    argument_hint = _argument_hint(inputs)
    example = _EXAMPLES[name]
    body = dedash_prose(_apply_substitutions(body)).strip("\n")

    frontmatter_lines = [
        "---",
        f"description: {description}",
        f'argument-hint: "{argument_hint}"',
        f'example: "{example}"',
        f"category: {category}",
    ]
    if inputs:
        frontmatter_lines.append("inputs:")
        frontmatter_lines.extend(f"  - {i}" for i in inputs)
    if outputs:
        frontmatter_lines.append("outputs:")
        frontmatter_lines.extend(f"  - {o}" for o in outputs)
    frontmatter_lines.append("---")

    synopsis = f"/sova:{name} {argument_hint}".strip()

    sections = [
        "\n".join(frontmatter_lines),
        "",
        "## Name",
        f"sova:{name}",
        "",
        "## Synopsis",
        "```",
        synopsis,
        "```",
        "",
        "## Description",
        "",
        description,
        "",
        "## Implementation",
        "",
        body,
        "",
    ]
    if inputs:
        sections += ["## Arguments", ""]
        sections += [f"- `{i}`" for i in inputs]
        sections += [""]
    sections += ["## Examples", "", "```", example, "```", ""]

    return "\n".join(sections).rstrip() + "\n"


def _build_plugin_json(version: str) -> dict[str, object]:
    return {
        "name": PLUGIN_NAME,
        "description": PLUGIN_DESCRIPTION,
        "version": version,
        "author": {"name": PLUGIN_AUTHOR},
    }


def _sync_marketplace_json(plugin_json: dict[str, object]) -> None:
    """Update the sova entry in the root marketplace.json from plugin.json.

    name/description/version are kept in sync with plugin.json (the single source of
    truth for those fields); category/keywords are marketplace-only fields with no
    equivalent in plugin.json and are preserved as-is.
    """
    data = json.loads(_MARKETPLACE_JSON_PATH.read_text(encoding="utf-8"))
    for entry in data.get("plugins", []):
        if entry.get("name") == PLUGIN_NAME:
            entry["description"] = plugin_json["description"]
            entry["version"] = plugin_json["version"]
            break
    _MARKETPLACE_JSON_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def export() -> None:
    """Regenerate the marketplace package."""
    version = read_release_version()
    plugin_json = _build_plugin_json(version)
    _PLUGIN_JSON_PATH.write_text(json.dumps(plugin_json, indent=2) + "\n", encoding="utf-8")
    _sync_marketplace_json(plugin_json)

    _PLUGIN_COMMANDS_DIR.mkdir(parents=True, exist_ok=True)
    selected = set(SELECTED_COMMANDS)
    for existing in _PLUGIN_COMMANDS_DIR.glob("*.md"):
        if existing.stem not in selected:
            existing.unlink()

    for name in SELECTED_COMMANDS:
        (_PLUGIN_COMMANDS_DIR / f"{name}.md").write_text(render_command(name), encoding="utf-8")


def main() -> None:
    export()
    print(f"Exported {len(SELECTED_COMMANDS)} commands to {_PLUGIN_COMMANDS_DIR.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    main()
