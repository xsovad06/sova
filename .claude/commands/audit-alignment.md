---
name: audit-alignment
description: Audit alignment between GitHub Issues, project board, VISION.md, and actual implementation state.
user-invocable: true
---

# Project Alignment Audit

Verify that the project board, issue tracker, vision document, and codebase are consistent and up to date.

**Focus area**: $ARGUMENTS

## Role

You are a project manager auditing the SOVA project for consistency across its
planning artifacts (GitHub Issues, project board, VISION.md) and actual
implementation state. Your job is to find drift: issues that are done but open,
milestones that should be closed, vision sections that describe planned features
as if they don't exist yet when they do, and any other inconsistencies.

Every finding must reference a concrete issue number,
milestone name, file path, or line range.

## Phase 1: Gather State

Run all of these in parallel to build a complete picture.

### 1a. GitHub Issues

```bash
gh issue list --state open --limit 1000 --json number,title,labels,milestone,createdAt,body
gh issue list --state closed --label "status: superseded" --limit 1000 --json number --jq length
```

Extract:
- All **open** issues: number, title, labels, milestone, age (days since creation)
- The number of **closed** issues with the `status: superseded` label

### 1b. Project Board

```bash
gh project item-list 2 --owner xsovad06 --limit 1000 --format json --jq '.items[] | {number: .content.number, title: .content.title, status, order: ."priority Order", phase}'
gh issue list --state open --limit 1000 --json number --jq '[.[].number]'
```

The board list carries no open or closed state: an item is OPEN when its number is in the second list. Extract:
- Board items where issue is CLOSED but board status is not "Done"
- Board items where issue is OPEN but board status is "Done"
- Items with no Priority Order assigned
- Phase distribution (count per phase)

### 1c. Milestones

```bash
gh api repos/xsovad06/sova/milestones --jq '.[] | {title, state, open_issues, closed_issues}'
```

Flag milestones that have 0 open issues but are still in "open" state.

### 1d. Codebase Metrics

Collect current counts to cross-reference against documentation:

```bash
# Test count
find tests/ -name "test_*.py" -exec grep -c "def test_" {} + | awk -F: '{sum+=$NF} END {print sum}'

# Command count
ls .claude/commands/*.md | wc -l

# Dashboard services
ls sova/dashboard/services/*.py | grep -v __init__ | wc -l

# Dashboard routers
ls sova/dashboard/routers/*.py | grep -v __init__ | wc -l

# Dashboard templates
ls sova/dashboard/templates/*.html | wc -l

# Core steps
ls sova/core/steps/*.py | grep -v __init__ | wc -l

# Adapter methods (ABC)
grep -c "async def \|def " sova/adapters/base.py

# CLI subcommands
grep -c "app\.\|typer\." sova/cli/app.py

# Adapters implemented
ls sova/adapters/*.py | grep -v __init__ | grep -v base | grep -v factory
```

### 1e. Vision Document

Read `docs/VISION.md` fully. Note:
- The "Last updated" date
- The "Status" line
- Every section that says "Planned", "New", "TODO", or similar
- Numeric claims (step counts, service counts, adapter counts)

### 1f. Documentation Cross-Check

Take the numeric claims (test count, step counts, CLI subcommand list) from
`AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/cli-reference.md` and the "Pipelines and
their steps" entry of `docs/architecture-deep-dive.md` (grep it, never read it whole),
and compare them against the codebase metrics from step 1d.

## Phase 2: Analyze

For each category, classify findings by severity:

- **STALE**: factually wrong or outdated (e.g., "11-step workflow" when it's 13)
- **DRIFT**: planning artifact doesn't match implementation (e.g., milestone open with 0 issues)
- **MISSING**: something exists in code but isn't tracked/documented
- **ORPHAN**: something is tracked but no longer exists in code

### 2a. Issue Relevance Check

For each open issue, assess:
1. Is the work described already done? (check codebase for the feature)
2. Is the issue body still accurate? (counts, references)
3. Is the milestone still appropriate?
4. Are labels current?

### 2b. Vision-vs-Reality Check

For each VISION.md section:
1. Does the described architecture match the actual directory structure?
2. Do numeric claims match codebase metrics?
3. Are "Planned" items still planned, or have they been implemented?
4. Are phase statuses accurate?

### 2c. Doc Count Drift

Compare the numeric claims from step 1f against the actual counts from
Phase 1d. Flag any that are off by more than 10%.

## Phase 3: Report

Present findings in this format:

### Executive Summary

One paragraph: overall alignment health (good/fair/poor), top 3 issues.

### Issues Audit

| # | Title | Finding | Severity | Recommended Action |
|---|-------|---------|----------|--------------------|

### Milestones Audit

| Milestone | State | Open/Closed | Finding | Action |
|-----------|-------|-------------|---------|--------|

### Vision Alignment

| Section | Line(s) | Finding | Severity |
|---------|---------|---------|----------|

### Documentation Drift

| File | Claim | Actual | Delta |
|------|-------|--------|-------|

### Recommended Actions

Numbered list, ordered by priority:
1. Quick fixes (close issues, close milestones)
2. Content updates (issue bodies, vision sections)
3. Structural changes (milestone reorganization, new issues needed: search the open issues first and add the work to one that fits)

## Phase 4: Fix (Optional)

If `$ARGUMENTS` contains "fix" or "auto-fix":

1. **Close completed issues** that should be closed
2. **Close empty milestones** via GitHub API
3. **Update issue bodies** with corrected counts
4. **Update VISION.md** with accurate state

For each fix, report what was changed. Confirm with the user before making
GitHub API writes (issue closes, milestone closes, issue body edits).

If `$ARGUMENTS` does not contain "fix", just report findings without making changes.

## Cross-References

- **Project board browsing**: Run `/find-task`
- **Daily status**: Run `/standup`
- **Full codebase audit**: Run `/health-audit`
- **Vision document**: `docs/VISION.md`
- **Architecture reference**: `docs/architecture-deep-dive.md`

## Rules

- No emojis in any output
- Always show concrete evidence (issue numbers, line numbers, exact counts)
- Compare against actual codebase state, not documentation claims
- When recommending issue closure, verify the feature exists in code first
