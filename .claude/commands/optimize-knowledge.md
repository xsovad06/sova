---
name: optimize-knowledge
description: Analyze all knowledge, memories, and skills for quality gaps, staleness, and optimization opportunities.
user-invocable: true
category: learning
inputs:
  - focus
outputs:
  - optimization_report
---

# Optimize Knowledge System

Audit the entire Claude Code knowledge system for this project. Find gaps between what's known and what's enforced, prune stale entries, and embed lessons into skills.

Focus: $ARGUMENTS

## Instructions

### Phase 1: Discover and Read

Auto-discover all knowledge layers.

**Layer 1: User-level rules** (Claude Code, loaded in every project; skip if absent):
```bash
find -L ~/.claude/rules -name "*.md" 2>/dev/null
```

**Layer 2: Project rules** (stable patterns):
```bash
find -L AGENTS.md .claude/rules -name "*.md" 2>/dev/null
```

**Layer 3: Agent memory** (accumulated learnings):
```bash
find -L .claude/agent-memory -name "*.md" 2>/dev/null
```

**Layer 4: Auto-memory** (user preferences, feedback, project state; skip if absent):
```bash
# This project's directory only: named after the primary checkout's path, with "-" for every character that is not a letter or digit
GIT_DIR_PATH=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)
PRIMARY_ROOT=$([ -n "$GIT_DIR_PATH" ] && dirname "$GIT_DIR_PATH" || pwd)
find -L "$HOME/.claude/projects/$(printf '%s' "$PRIMARY_ROOT" | sed 's/[^A-Za-z0-9]/-/g')/memory" -name "*.md" 2>/dev/null
```

**Layer 5: Skills/commands**:
```bash
ls .claude/commands/*.md 2>/dev/null
ls ~/.claude/commands/*.md 2>/dev/null
```

**Layer 6: Project instructions**:
```bash
ls CLAUDE.md .claude/CLAUDE.md 2>/dev/null
```

Read every discovered file that is not in your context yet. Skip binary files and files over 500 lines (summarize those instead).

### Phase 2: Cross-Reference Analysis

#### 2a. Knowledge vs Skills (gap detection)

For each feedback memory and cookbook/learnings entry:
- **Is it enforced in any skill?** A "never do X" that no skill checks for is a gap waiting to bite.
- **Could it prevent a class of bugs?** If yes, it belongs as a pre-flight check in the relevant skill.

For each skill:
- **Does it miss patterns from the knowledge system?** Cookbook says "check X before Y" but the skill doesn't.
- **Does it reference outdated things?** Old branch names, deprecated tools, removed workflows.
- **Does it have error recovery gaps?** What happens when a step fails?

**Feedback memories governing agent work** (code, tests, commits, pull requests, issues): SOVA agents start with auto-memory off, so report each one missing from the rules files of a runtime the project uses, with a proposed Tier 1 destination. Compare by meaning, not wording. A path-scoped rule counts only when its scope covers the files the memory concerns. Count Codex as used only when the project has `.agents/skills/`, a `.codex/` directory or a configured Codex runtime; otherwise a rule in any file Claude Code loads counts as present. Claude Code loads `CLAUDE.md` with its imports, `.claude/rules/` and `~/.claude/rules/` (and `AGENTS.md` only when `CLAUDE.md` imports it or does not exist); Codex loads only `AGENTS.md`. Propose `AGENTS.md` for a rule that must reach Codex, even when a Claude Code file already has it, and `AGENTS.md` or `.claude/rules/` otherwise. If a memory also holds collaboration style, only the agent-governing part moves.

#### 2b. Staleness check

For each knowledge entry:
- **Is it still true?** Verify claims about file paths, function names, branch names against current code.
- **Is it too specific?** One-time fixes that will never recur don't belong in long-term memory.
- **Is it duplicated?** Same lesson in multiple layers, so consolidate to the most appropriate layer.

#### 2c. Layer health

Check each layer for:
- **Size**: agent-memory files should be under 200 lines each. Project memories should be concise.
- **Empty stubs**: files with just a header and no content, so delete them.
- **Orphaned references**: MEMORY.md links to files that don't exist.

### Phase 3: Report

Organize findings into three sections:

#### A. Skill Improvements

For each finding:
- Which skill to modify
- What to add/change (be specific and include the text)
- Which knowledge source backs this up
- Expected impact (prevents bug class / improves consistency / removes friction)

Prioritize by impact: bug prevention > consistency > ergonomics.

#### B. Knowledge Cleanup

- **Merge**: files covering the same topic across layers
- **Promote**: cookbook entries confirmed 2+ times that should move to rules, and the feedback memories found in 2a
- **Prune**: stale, too-specific, or duplicated entries
- **Delete**: empty stubs and orphaned files

#### C. Missing Knowledge

- Patterns implicitly followed but not documented
- Error classes that recur but aren't captured
- Skill interactions worth documenting (e.g., "always run X before Y")

### Phase 4: Implement (with approval)

Present the full report. Wait for user to approve specific items. Then:

1. Update skill files with approved improvements
2. Clean up knowledge files (merge, deduplicate, prune)
3. Promote confirmed patterns to the right layer
4. Remove stale entries
5. Delete empty stubs
6. Verify all files are within size guidelines

## Scope Control

If `$ARGUMENTS` specifies a focus area (e.g., "skills only", "cleanup only", "specific domain"), limit the audit to that area. Otherwise, do the full audit.

## Rules

- Do NOT delete knowledge without verifying it's obsolete: check current code
- Do NOT bloat skills with boilerplate: keep additions concise and actionable
- Prioritize by real impact, not completeness
- The goal is better Claude output, not more documentation
- Present findings before making changes: never auto-implement
- Change a command or skill that `.sova-manifest.json` marks as managed at its source, never the rendered copy: the next sync reverts an edit there
- Write `.claude/agent-memory/` only in the primary checkout: a worktree's copy is deleted with the worktree
- No emojis in any output
