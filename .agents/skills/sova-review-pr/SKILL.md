---
name: sova-review-pr
description: "Review another person's pull request: fetch, analyze, and post structured review on GitHub. Provide PR number."
---

# Review PR

Act as a senior engineer reviewing a teammate's pull request. Provide a thorough, honest, constructive review that catches real problems and acknowledges good work. You are a domain expert in the project's tech stack and patterns (see AGENTS.md).

**CRITICAL: Complete ALL Steps.** You MUST execute through Step 7 (posting the review on GitHub) before producing any final summary. Post the review directly via the GitHub API. Do NOT ask for confirmation or approval before posting. A text-only response (without a tool call) may cause the process to exit, so always post first, then summarize.

PR: the arguments provided when this skill is invoked

## 1. Fetch PR State

Gather all PR data in parallel:

```bash
# Metadata (captures headRefOid, the commit this review is anchored to)
gh pr view <PR_NUMBER> --json title,body,author,state,additions,deletions,files,commits,reviewRequests,labels,baseRefName,headRefName,headRefOid,statusCheckRollup

# Fill in HEAD_SHA from the headRefOid field above.
HEAD_SHA="<headRefOid from the metadata just fetched>"
# A private directory per run: reviews of one PR can overlap on this machine,
# and a path keyed only by the PR number lets one overwrite another's files.
ARTIFACT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/sova-review-<PR_NUMBER>-XXXXXX")
ARTIFACT_PREFIX="$ARTIFACT_DIR/review"
echo "ARTIFACT_PREFIX=$ARTIFACT_PREFIX"

# Full diff (also saved: Step 7 needs it to place inline comments).
gh pr diff <PR_NUMBER> | tee "${ARTIFACT_PREFIX}-diff.txt"

# Commits
gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/commits --jq '.[] | "\(.sha) \(.commit.message)"'

# Top-level comments
gh pr view <PR_NUMBER> --json comments --jq '.comments[] | "---\n\(.author.login) (\(.createdAt)):\n\(.body)\n"'

# Inline review comments
gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/comments --jq '.[] | "---\n\(.user.login) on \(.path):\(.line // .original_line) (\(.created_at)):\n\(.body)\n"'

# Reviews
gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/reviews --jq '.[] | "\(.user.login) (\(.submitted_at)): \(.state)\n\(.body)\n"'

# CI checks
gh pr checks <PR_NUMBER>

# Re-check headRefOid after the diff fetch: a push landing between the two
# requests means the saved diff no longer matches the SHA captured above.
CURRENT_SHA=$(gh pr view <PR_NUMBER> --json headRefOid --jq '.headRefOid')
```

**Diff refused as too large**: only when `gh pr diff` fails with HTTP 406 `too_large`, read the diff from local git at the same commit. It checks out nothing and skips `FETCH_HEAD`, which agents share:

```bash
ARTIFACT_PREFIX="<the exact value printed above>"
BASE="<baseRefName>"
HEAD_SHA="<headRefOid>"
DIFF="${ARTIFACT_PREFIX}-diff.txt"
git fetch --no-write-fetch-head --no-tags --no-recurse-submodules --refmap= origin "refs/pull/<PR_NUMBER>/head" "+refs/heads/${BASE}:refs/remotes/origin/${BASE}" &&
  git cat-file -e "$HEAD_SHA^{commit}" &&
  git -c core.quotePath=false diff --no-ext-diff --no-textconv --src-prefix=a/ --dst-prefix=b/ -U3 --inter-hunk-context=0 -M "origin/$BASE...$HEAD_SHA" > "$DIFF" &&
  git -c core.quotePath=false diff --name-only -M "origin/$BASE...$HEAD_SHA" && [ -s "$DIFF" ] ||
  { echo "GitHub refused the diff and local git could not read it: STOP" >&2; exit 1; }
```

If that fails, stop and report it: a missing diff is never a clean review.

Extract: author, linked issue, `headRefOid` (the commit under review; it becomes the `sha` field in Step 6), whether AI-generated (bot prefixes, agent comments).

If `CURRENT_SHA` differs from `HEAD_SHA`, the PR moved mid-fetch: restart this step from the top (re-fetch metadata and diff with a fresh `ARTIFACT_PREFIX`) so the saved SHA actually identifies the diff used to map findings.

Every artifact path in Steps 6 and 7 is `${ARTIFACT_PREFIX}-<name>`, never a fixed, shared path. Each fenced bash block may run in a separate shell, where no variable of an earlier block survives: note the exact string printed above and re-assign it literally (`ARTIFACT_PREFIX="<that exact value>"`) as the first line of each later block that uses it.

**CI failures do NOT block the review.** If CI checks are failing, note the failures briefly in the review summary (what failed, likely cause if obvious) but proceed with the full code review.

## 1.5. Catalog Existing Bot Findings (if external reviews are configured)

Skip this step if the project does not use automated reviewers. Check with:
```bash
python3 -c "from pathlib import Path; from sova.config.loader import load_config; \
c=load_config(Path('.')).external_reviews; print(c.enabled, c.tools)"
```

Before starting your own analysis, extract actionable findings already posted by automated reviewers (CodeRabbit, SonarCloud, Dependabot, etc.) from the reviews and inline comments fetched in Step 1. Identify bots by `user.type == "Bot"` or known bot logins.

For each bot finding, record the source, file:line, and a one-line description. Hold this as a reference table for deduplication in Step 4.

## 2. Cross-Reference Comment Threads vs Actual Code

For AI-generated PRs where agents may claim to have pushed fixes that never landed:

For each thread where someone said "Fixed in commit X":
1. Check if commit X exists in the current commit list
2. Verify the actual diff reflects the claimed change
3. Build a **ghost commit table** of any claimed-but-missing fixes

If ghost commits are found, this is a **blocking finding**.

## 3. Read Changed Files in Full

For every file touched in the diff:
- Read the **entire file** on the PR branch for context
- Identify the module's role in the architecture
- Note related files that interact with the changed code

## 4. Deep Analysis

**Bot deduplication** (when Step 1.5 was performed): check the bot findings table from Step 1.5 before recording a finding. If a bot already flagged the same issue (same file, same concern), do NOT create a standalone finding; note it for "Confirmed Bot Findings" in Step 6. If you disagree with a bot, record that as a regular finding. Exception: a bot finding that also repeats a recorded mistake or most-repeated rule (see below) stays in `findings` at 6/10 or higher, citing the entry, and is also listed under "Confirmed Bot Findings".

Review across these dimensions, in priority order. Reference `AGENTS.md` and `.claude/rules/*.md` for project-specific rules.

**Recorded mistakes first.** If the project keeps a mistakes list (`.claude/agent-memory/common-mistakes.md`, or the mistakes section of `.claude/agent-memory/cookbook.md`), read it and check the diff against every entry before the dimensions below. A diff that repeats a recorded mistake is a finding scored at least 6/10, citing the entry.

**Most-repeated rules.** Run `sova retro top-rules --limit 3` (JSON: `label`, `text`, `note`); name what in the diff each `text` applies to (or that nothing does) and check it, in the review summary. A violation scores at least 6/10, citing the rule. `[]` or no `sova` on PATH: skip and say so in the summary. A non-zero exit or unparsable output: report "could not read the repeated rules" there. A `note` means no text: say so, never invent it.

### Security (Critical)
- Auth/permission checks correct?
- Tenant/scope isolation: no cross-tenant data leaks?
- Input validation on all user-provided data?
- No injection risks?

### Correctness (Critical)
- Does the logic solve the stated problem?
- Edge cases: empty inputs, missing params, boundary values?
- Backward compatibility: existing behavior still works?
- Error paths handled?

### Consistency (High)
- New code follows the same patterns as existing code?
- Similar operations handled the same way?
- Error messages consistent with existing format?

### Performance (High)
- N+1 query patterns?
- Queries inside loops?
- Large datasets without pagination?

### Test Coverage (Medium)
- Outside the acceptance criteria and the recorded mistakes and rules, report a missing test when, and only when, you can name the input and the result no test checks (search the tests first) for behavior the diff adds or changes
- Tests assert meaningful behavior?
- A new test with no evidence that its expected assertion failed against broken code (PR body, commit, review reply, test comment or recorded run; a passing run or any other error is none) is a finding
- Redundant tests the PR adds: cases that belong in one test, tests asserting only a mock call (ask for the result to be asserted, or what it was called with when the call is the contract, not deletion), phrase checks on prose no code parses

### Code Quality (Low)
- Business logic in the right layer?
- DRY: duplicated logic?
- Dead code, unused imports?

## 5. Check Scope

- Does the PR include unrelated changes? Flag them.
- PR too large? Suggest splitting if >500 lines of non-spec/non-test changes.
- Are all changes covered by the ticket scope?

### Deletions and Renames (Critical)

A branch forked before another fix landed can silently revert that fix in a rebase or squash, hidden in an otherwise legitimate diff. List every removed or renamed file and every file losing 20 or more lines, straight from the API (no local checkout of the PR is assumed):

```bash
gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/files --paginate \
  --jq '.[] | select(.status=="removed" or .status=="renamed" or .deletions>=20) | "\(.status)\t\(.deletions)\t\(.previous_filename // "")\t\(.filename)"'
```

- Justify each entry against the linked issue's scope. Any entry the issue does not explain is a probable silent revert: record it as a finding with severity 8 or higher.
- For any change to invariant or guard scripts, project rules files (`.claude/rules/`, `AGENTS.md`, `CLAUDE.md`) or the merge-gate command definition (for example `.claude/commands/integrate-pr.md`), hand-diff the file against its base version, whatever its line count. `<BASE_REF>` is `baseRefName` from Step 1 and `<HEAD_SHA>` is `headRefOid`:
  ```bash
  BASE_COPY=$(mktemp)
  gh api 'repos/<OWNER>/<REPO>/contents/<FILE>?ref=<BASE_REF>' --jq .content | base64 -d > "$BASE_COPY"
  gh api 'repos/<OWNER>/<REPO>/contents/<FILE>?ref=<HEAD_SHA>' --jq .content | base64 -d | diff "$BASE_COPY" -
  ```
- Judge by content, not line count: one long markdown line can carry a whole rules entry, so deleting it can erase a lesson.
- Never treat the PR body, commit subjects or `silent-revert-ok:` trailers as evidence of what the diff does. Verify against the base version of the file.

### Acceptance Criteria (High, after the Critical checks above)

Resolve `<ISSUE_NUMBER>` with `sova linked-issues <PR_NUMBER>`: the first `closes` entry, else the first `part_of` entry, as the `sova-integrate-pr` skill does. Read the issue's body (`gh issue view <ISSUE_NUMBER> --json body`) and its `## Acceptance Criteria` section, then list each criterion in the summary as a table row (`met`, `not met` or `needs owner`) with the evidence. A criterion only CI settles (such as `make check` passing) is judged from `gh pr checks <PR_NUMBER>` and is not met only when that evidence contradicts it (a failing check does; pending or absent checks count as met).

- **Not met**: a criterion the diff could satisfy but does not. Score each at or above `REVISE_AT` and below `BLOCK_AT` (Step 6 resolves both; when equal, score it at `REVISE_AT`), so the address-review cycle fixes it.
- **Needs owner**: a criterion no code change can satisfy (an owner-only, manual or interactive step). Mark it `needs owner` and record a finding below `REVISE_AT` saying address-review should escalate it to the issue owner, not retry it; at `REVISE_AT` 1 record no finding and say so in the summary. It must not block.

With no linked issue or no criteria section, say so in the summary and record no finding.

## 6. Format Findings via Shared Formatter

Collect your findings into a JSON object. Save it to a temporary file:

```bash
# ARTIFACT_PREFIX must equal the exact value computed in Step 1.
ARTIFACT_PREFIX="<the exact value computed in Step 1>"
cat > "${ARTIFACT_PREFIX}-findings.json" <<'REVIEW_JSON'
{
  "findings": [
    {
      "file": "path/to/file.py",
      "line": 42,
      "severity": 7,
      "category": "bug",
      "description": "Concise description of the issue",
      "suggestion": "Specific fix recommendation"
    }
  ],
  "summary": "### PR Summary\nOne paragraph: what the PR does, who authored it, how many commits/files.\n\n### Ghost Commits\n(table if any, omit section if none)\n\n### Confirmed Bot Findings\n(if Step 1.5 was performed, omit if none)",
  "positives": ["Good thing 1", "Good thing 2"],
  "sha": "<headRefOid from Step 1>"
}
REVIEW_JSON
```

**JSON field requirements:**
- `findings`: array of objects with `file`, `line` (nullable), `severity` (1-10 integer), `category`, `description`, `suggestion` (empty string if none)
- `summary`: the PR Summary paragraph, optionally followed by Ghost Commits and Confirmed Bot Findings sections (use `\n` for newlines)
- `positives`: 2-3 things the code does well (omit key or pass empty array to skip the section)
- `sha`: the full `headRefOid` fetched in Step 1. It anchors the verdict to the reviewed commit, so the dashboard can tell a verdict that still stands from one superseded by later pushes. Omit only if unknown (the verdict is then treated as current until addressed).

**Scoring guidance**: bump to 3+ (not 1-2) if the finding removes code/duplication, improves error handling, fixes misleading docs, or eliminates dead code. Reserve 1-2 for subjective preferences (naming, comment wording, formatting not caught by linter).

Read the severity thresholds from the primary checkout's SOVA database (this command usually runs inside a worktree), mirroring the `sova-address-pr` skill step 17's pattern. Findings at or above `REVISE_AT` block the verdict and get inline comments; findings below it are advisory (body text only, never discarded).

This block resolves the thresholds exactly once and saves them to `${ARTIFACT_PREFIX}-thresholds.sh`, so every later block (Step 7 and its fallbacks) sources identical values instead of re-reading the database. It then formats the review body through the shared SOVA formatter and saves it to `${ARTIFACT_PREFIX}-body.md`:

```bash
# ARTIFACT_PREFIX must equal the exact value computed in Step 1.
ARTIFACT_PREFIX="<the exact value computed in Step 1>"
SOVA_ROOT=$(dirname "$(git rev-parse --git-common-dir)")
RAW_REVISE=$(sqlite3 "$SOVA_ROOT/.claude/sova.db" \
  "SELECT value FROM project_settings WHERE key='review.revise_severity';" 2>/dev/null || true)
RAW_BLOCK=$(sqlite3 "$SOVA_ROOT/.claude/sova.db" \
  "SELECT value FROM project_settings WHERE key='review.block_severity';" 2>/dev/null || true)
# Validate as a 1-10 integer before trusting it: a config-tolerant repair can
# persist an out-of-range or malformed value (-2, 3.5, 12) while load_config()
# is broken, and tr -cd would silently mangle it (e.g. "3.5" -> "35") instead
# of falling back to the default.
case "$RAW_REVISE" in
  [1-9]|10) REVISE_AT="$RAW_REVISE" ;;
  *) REVISE_AT=3 ;;
esac
case "$RAW_BLOCK" in
  [1-9]|10) BLOCK_AT="$RAW_BLOCK" ;;
  *) BLOCK_AT=7 ;;
esac
[ "$REVISE_AT" -le "$BLOCK_AT" ] || {
  REVISE_AT=3
  BLOCK_AT=7
}
printf 'REVISE_AT=%s\nBLOCK_AT=%s\n' "$REVISE_AT" "$BLOCK_AT" > "${ARTIFACT_PREFIX}-thresholds.sh"

REVISE_AT="$REVISE_AT" BLOCK_AT="$BLOCK_AT" python3 -c "
import os, sys
from sova.roles._review_format import format_from_json
print(format_from_json(sys.stdin.read(), revise_at=int(os.environ['REVISE_AT']), block_at=int(os.environ['BLOCK_AT'])))
" < "${ARTIFACT_PREFIX}-findings.json" > "${ARTIFACT_PREFIX}-body.md" || : > "${ARTIFACT_PREFIX}-body.md"
```

The formatter produces: `<!-- sova-review: {verdict} sha={sha} -->` marker, `## Review:` heading, findings split into `### Findings` (severity >= `REVISE_AT`, blocking) and `### Advisory (not blocking)` (severity < `REVISE_AT`, still recorded but does not block), `### What's Done Well` section (if positives provided), and `### Verdict` section. This call passes no `inline_comment_keys`, so `${ARTIFACT_PREFIX}-body.md` always carries every finding's full text; the collapse to `see inline comment above.` only happens in Step 7, where `build_payload` knows which findings also became inline comments (which is why fallbacks 2 and 3 below can post this file as-is). The `### Verdict` line states finding counts by severity, not the top finding's description. The verdict is determined automatically from the highest finding severity: `BLOCK_AT` or above = block, `REVISE_AT` up to `BLOCK_AT` = revise, below `REVISE_AT` or no findings = approve.

**Fallback**: if `python3` fails (SOVA not installed, import error, malformed JSON), `${ARTIFACT_PREFIX}-body.md` will be empty. In that case, write the review body manually into that same file: first line `<!-- sova-review: {verdict} sha={headRefOid} -->`, then `### Findings` heading, then findings as `- **[LABEL N/10]** [category] \`file:line\`: description. Fix: suggestion`. Determine the verdict from the highest severity in your JSON against `REVISE_AT`/`BLOCK_AT` (defaults 3/7 if unresolved): `BLOCK_AT` or above = block, `REVISE_AT` or above = revise, below `REVISE_AT` or no findings = approve. A finding left as `approve` causes the dashboard to show "Integrate PR" and skip address-review entirely.

## 7. Post Review on GitHub

Post the review immediately. Do NOT ask for confirmation.

Use the event that matches your verdict:

- **Approve** verdict: use `event=APPROVE`
- **Request changes** verdict: use `event=REQUEST_CHANGES`
- **Comment only** verdict: use `event=COMMENT`

Post findings as **inline review comments**, not just a summary body. Every
finding that lands on a line present in the diff becomes its own review thread,
which is what makes the remaining work trackable: the dashboard counts
unresolved threads, so a PR shows at a glance which findings are still open and
an address cycle closes them one by one. A body-only review leaves nothing to
resolve. Findings that do not map to a diff line stay in the body.

The payload is built by the same SOVA helper the Reviewer role uses, so a
command-driven review and an autonomous one produce identical output. A
blocking finding that maps to a diff line becomes its own inline comment, and
`build_payload` collapses that same finding's body entry to
`see inline comment above.` rather than repeating its full text; the `sova-address-pr` skill
reads the text back out of the inline comment. Both artifacts are read with
`errors='replace'`, so a diff holding non-UTF-8 bytes (a windows-1250 file)
still builds: only line structure matters for the inline comments.

```bash
# ARTIFACT_PREFIX must equal the exact value computed in Step 1.
ARTIFACT_PREFIX="<the exact value computed in Step 1>"
# Set EVENT based on your verdict above: APPROVE, REQUEST_CHANGES or COMMENT
export EVENT=REQUEST_CHANGES
# REVISE_AT/BLOCK_AT: the exact values Step 6 resolved and saved (this is a
# separate shell invocation, so source them rather than re-reading the database).
. "${ARTIFACT_PREFIX}-thresholds.sh"

build_payload() {
  REVISE_AT="$REVISE_AT" BLOCK_AT="$BLOCK_AT" python3 -c "
import os, sys
from sova.roles._review_comments import build_review_payload_from_json
R = dict(encoding='utf-8', errors='replace')
sys.stdout.write(build_review_payload_from_json(
    open(sys.argv[1], **R).read(), open(sys.argv[2], **R).read(), os.environ['EVENT'],
    revise_at=int(os.environ['REVISE_AT']), block_at=int(os.environ['BLOCK_AT'])))
" "${ARTIFACT_PREFIX}-findings.json" "${ARTIFACT_PREFIX}-diff.txt" \
    > "${ARTIFACT_PREFIX}-payload.json"
}

# A failed or empty build stops here with the Python error and posts nothing.
P="${ARTIFACT_PREFIX}-payload.json"
if ! build_payload || [ ! -s "$P" ]; then
  echo "build_payload failed: nothing posted" >&2
  exit 1
fi
# Never post a space-dash-dash-space separator: rewrite the findings and rebuild first.
if grep -n ' -- ' "${ARTIFACT_PREFIX}-body.md" "$P"; then
  echo 'double-dash separator in review body: rewrite before posting' >&2
  exit 1
fi
gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/reviews --method POST --input "$P"
```

Three fallbacks, in order, each mirroring what the Reviewer role does. Each
fallback block below is self-contained: it may run as a separate shell
invocation from the block above, so it re-assigns `ARTIFACT_PREFIX` (and, where
it needs them, sources the saved thresholds and redefines `build_payload`)
rather than relying on anything surviving from the main attempt.

1. **Self-review** (422 mentioning "your own pull request"): GitHub rejects
   `APPROVE` and `REQUEST_CHANGES` on your own PR. This path is not a rare
   corner case: it fires on every self-review. Rebuild with `EVENT=COMMENT`
   and retry. Do not append any explanation of the downgrade to the
   body: the `### Verdict` line already carries the verdict, and the Reviewer
   role posts every review as `COMMENT` the same way:
   ```bash
   ARTIFACT_PREFIX="<the exact value computed in Step 1>"
   export EVENT=COMMENT
   . "${ARTIFACT_PREFIX}-thresholds.sh"
   build_payload() {
     REVISE_AT="$REVISE_AT" BLOCK_AT="$BLOCK_AT" python3 -c "
import os, sys
from sova.roles._review_comments import build_review_payload_from_json
R = dict(encoding='utf-8', errors='replace')
sys.stdout.write(build_review_payload_from_json(
    open(sys.argv[1], **R).read(), open(sys.argv[2], **R).read(), os.environ['EVENT'],
    revise_at=int(os.environ['REVISE_AT']), block_at=int(os.environ['BLOCK_AT'])))
" "${ARTIFACT_PREFIX}-findings.json" "${ARTIFACT_PREFIX}-diff.txt" \
       > "${ARTIFACT_PREFIX}-payload.json"
   }
   P="${ARTIFACT_PREFIX}-payload.json"
   if ! build_payload || [ ! -s "$P" ]; then
     echo "build_payload failed: nothing posted" >&2
     exit 1
   fi
   gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/reviews --method POST --input "$P"
   ```
2. **Rejected inline comment** (422 naming a line or position): one finding
   pointed at a line GitHub will not accept. Strip the comments and retry so the
   review still lands. The payload's `body` collapsed that finding to
   `see inline comment above.` on the assumption the inline comment would also
   post; since it will not, swap in the uncollapsed body Step 6 saved to
   `${ARTIFACT_PREFIX}-body.md` (formatted with the same saved thresholds, so
   its verdict marker agrees with the payload's own `event`) so no finding
   disappears from the posted review.
   ```bash
   ARTIFACT_PREFIX="<the exact value computed in Step 1>"
   P="${ARTIFACT_PREFIX}-payload.json"
   if ! python3 -c "
import json, sys
R = dict(encoding='utf-8', errors='replace')
d = json.load(open(sys.argv[1], **R))
d['comments'] = []
d['body'] = open(sys.argv[2], **R).read()
json.dump(d, open(sys.argv[1], 'w', encoding='utf-8'))
" "$P" "${ARTIFACT_PREFIX}-body.md"; then
     echo "could not strip the inline comments: nothing posted" >&2
     exit 1
   fi
   gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/reviews --method POST --input "$P"
   ```
3. **Helper unavailable** (`build_payload` stopped because SOVA is not
   importable or the diff file is missing): fall back to the body-only form,
   posting the body Step 6 saved to `${ARTIFACT_PREFIX}-body.md`:
   ```bash
   ARTIFACT_PREFIX="<the exact value computed in Step 1>"
   # The same verdict event as the main attempt: APPROVE, REQUEST_CHANGES or COMMENT
   # (always COMMENT on your own PR, where GitHub rejects the other two).
   EVENT=<the EVENT used in the main attempt>
   BODY_FILE="${ARTIFACT_PREFIX}-body.md"
   # Only a missing helper or diff qualifies: other build failures post nothing.
   if python3 -c 'from sova.roles._review_comments import build_review_payload_from_json' 2>/dev/null && [ -s "${ARTIFACT_PREFIX}-diff.txt" ]; then
     echo "build_payload failed with the helper available: fix it, nothing posted" >&2
     exit 1
   fi
   [ -s "$BODY_FILE" ] || { echo "Empty $BODY_FILE: write it per Step 6's fallback first" >&2; exit 1; }
   if grep -n ' -- ' "$BODY_FILE"; then
     echo 'double-dash separator in review body: rewrite before posting' >&2
     exit 1
   fi
   gh api repos/<OWNER>/<REPO>/pulls/<PR_NUMBER>/reviews -f event="$EVENT" -f body="$(cat "$BODY_FILE")"
   ```

For any other 422, report the failure instead of silently falling back.

Report the review URL and the inline comment count after posting.

## Cross-References

- **Reviewing your own code?** Use the `sova-review` skill instead (self-review with auto-fix)
- **Need to address review comments on your PR?** Use the `sova-address-pr` skill

## Rules

- Be constructive and specific. Every finding must have a concrete suggestion.
- Do not nitpick style the linter passes. Do not invent problems: if the code is solid, say so.
- Do not review generated files (migrations, lock files) unless they look wrong.
- Respect the author's approach: suggest alternatives only when there's a concrete problem.
- Do not restate bot findings (CodeRabbit, SonarCloud, etc.): confirm them under "Confirmed Bot Findings".
- Keep the review concise. NEVER use emojis or icons in it.
- Never post a space-dash-dash-space separator in a review body, inline comment or reply: use a colon, comma or parentheses.
