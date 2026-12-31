# SOVA: Vision Document

> **Status**: Released, in active development
> **Author**: Damian Sova
> **Last updated**: 2026-12-30

## What This Becomes

The original agent and Project-instructions repositories merged into a single **SOVA** (Software Orchestration Via Agents), a standalone application that any software project can install to gain autonomous AI-assisted development capabilities out of the box.

It is not just a script collection. It is a **product** with a CLI, web dashboard, scheduler daemon, and setup wizard.

## Core Idea

A unified repository that ships:

1. **Autonomous Agent** (the orchestrator): picks tasks, develops via TDD, self-reviews, creates PRs, monitors CI, addresses review feedback, learns from mistakes. Role-based pipeline: Triage -> Researcher -> Developer -> Reviewer, with autonomous Developer-Reviewer chaining.
2. **Standardized Skills/Commands**: General-purpose commands (develop, test, review, pr, ship, etc.) that work on any project without customization.
3. **Project Integration Kit**: generates project-specific instructions, guardrails, and configuration through a guided setup process.
4. **Dashboard App**: FastAPI web UI for monitoring, agent control, lifecycle tracking, and configuration.
5. **Scheduler Daemon**: watch loop with priority-based task scanning, parallel agent execution, and combined server mode.

## Architecture

```
sova/
  sova/                            # Python package
    cli/                           # Typer CLI
    core/                          # Workflow engine, step implementations, state machine
    roles/                         # Agent roles (triage, researcher, developer, reviewer, planner)
    adapters/                      # Task source plugins (GitHub and JIRA implemented; Linear planned)
    dashboard/                     # FastAPI web UI (routers, services, templates)
    scheduler/                     # Watch loop, server daemon
    llm/                           # Claude CLI async wrapper, cost tracking
    mcp/                           # MCP server for tool integration
    git/                           # Branch, PR, rebase (with LLM conflict resolution), worktree
    ipc/                           # Agent process control, handoff protocol, notifications
    knowledge/                     # Local suitability assessments, tech-stack detection, review retrospectives
    commands/                      # Command distribution (catalog, templates, manifest)
      data/commands/               # Standardized commands (markdown with frontmatter)
      data/guidelines/             # Distributable guideline templates
      data/skills/                 # Distributable skill templates
    config/                        # Pydantic Settings v2 + DB-backed config + project registry
    db/                            # SQLAlchemy 2.0 async ORM, Alembic migrations
    utils/                         # Logging, shell, formatting
  invariants/                      # Pluggable pre-push constraint checks (bash)
  knowledge/
    KNOWLEDGE.md                   # 3-tier knowledge management system
  templates/
    CLAUDE.md                      # Starter config for Claude Code
    AGENTS.md                      # Cross-AI-tool guidance
  docs/
    VISION.md                      # This file
    design-system.md               # Dashboard design system reference
    handoff-protocol.md            # Agent handoff protocol
    archive/                       # Historical docs kept for reference
  tests/                           # pytest suite
  deploy/                          # systemd + launchd service files
```

## The Two Modes

### Mode 1: Zero-Config (General Instructions)

Install the kit into any project and the agent works immediately using default, general-purpose instructions:

```bash
sova install /path/to/project
sova run 42                      # Work on issue #42
```

The default commands are written generically enough (referencing CLAUDE.md/AGENTS.md for project specifics) that the agent can develop, test, and review code on any Python, JS, Go, or similar project.

### Mode 2: Full Integration (Project-Specific)

Run the setup wizard (CLI or Dashboard UI) to generate tailored configuration:

```bash
sova setup /path/to/project      # Interactive setup wizard
# -- or --
sova dashboard                   # Open web UI, go to Add Project
```

The setup wizard:
1. Scans the project (tech stack, testing framework, CI, git conventions)
2. Runs `/agent-readiness` to assess and generate domain guidelines
3. Asks the user preference questions (see below)
4. Generates project-specific config, invariants, and knowledge files
5. Optionally commits the configuration to git

## Setup Wizard: User Preferences

The wizard (CLI or UI) walks the user through these decisions:

### Repository & Workflow
- **Task source**: GitHub Issues, JIRA, Odoo Tasks, Linear, or manual?
- **Base branch**: main, dev, master, or custom?
- **Branch naming**: feat/fix/refactor prefix? Include issue number?
- **Commit format**: conventional commits? Scope required? Max length?

### Agent Behavior
- **Push permission**: Always ask before pushing? Or auto-push after checks pass?
- **PR creation**: Auto-create? Or just push and notify?
- **Review rounds**: How many self-review/address cycles? (default: 2)
- **Budget**: Max USD per task? (default: $10)
- **Model**: opus, sonnet, or auto-select based on task complexity?

### Code Quality
- **AI co-author in commits**: Include "Co-Authored-By: Claude" or strip it?
- **Invariants**: Which pre-push checks? (type hints, no emojis, custom?)
- **Test requirement**: Must all tests pass before push? Coverage threshold?
- **Lint requirement**: Auto-fix or just report?

### Knowledge Management
- **Knowledge tier setup**: Initialize the standardized 3-tier system (see KNOWLEDGE.md)
- **Rules files**: Which `.claude/rules/*.md` to seed? (architecture, patterns, testing, ui, models)
- **Agent memory**: Initialize `.claude/agent-memory/` with template files?
- **Shared knowledge**: Enable cross-project knowledge at `~/.claude/shared-knowledge/`?

### PR Standards
- **PR template**: What sections? (Summary, Test Plan, Screenshots, Breaking Changes?)
- **PR title format**: Conventional? Include issue number?
- **Auto-link issues**: "Closes #N" in body?

### Notifications
- **Desktop notifications**: On completion, failure, review needed?
- **Slack integration**: Post to channel on PR creation?

## Agent Pipeline

### Planner
One model call that orders every open issue: a track SOVA takes, a track for the operator, and a waiting list. SOVA gathers the facts (lanes, dependencies, file overlaps, running agents, open PRs, the queue), corrects the answer against them, and shows the stored plan on the Work page. With a goal, it also proposes new issues for what no open issue covers. From the plan the operator can replace the queue with SOVA's track, copy a starting prompt for each issue of their own track, and create the proposed issues. The planner starts and queues nothing by itself, and no button of the plan starts an agent (Plan again opens the planner's launch dialog).

### Developer Pipeline
Sync -> Assess -> CreateWorktree -> CaptureBaseline -> Develop -> CheckNewCode -> CheckNewCodeRules -> Commit -> Validate -> Review -> AddressReview -> Revalidate -> Push -> CreatePR -> PostReviewSummary -> WaitForExternalReviews -> AddressExternalFindings -> MonitorCI -> AddressSonarCloudFindings -> ConfidenceScore -> HandoffToReviewer

### Address-Review Pipeline
EnsureWorktree -> Rebase -> AddressReview -> RearrangeCommits -> Validate -> Push -> ResolveReviewThreads -> RefreshPrBody -> MonitorCI -> AddressSonarCloudFindings -> ResolveExternalReviews -> HandoffToReviewer

### Role Chaining
Developer -> Reviewer -> Developer runs autonomously via `HandoffAction.auto_execute`. The Developer writes a handoff to the Reviewer (auto-spawn), the Reviewer writes back to the Developer if findings exist (auto-spawn) or to the user if clean (manual "Integrate PR" button). Issues stay `IN_REVIEW` until the human merges.

## Dashboard App

FastAPI web UI with Catppuccin dark theme, Tailwind CSS, and SVG icon system.

### Pages
- **Fleet Manager**: cross-project command center at `/` for multi-project installations
- **Home**: phone landing page
- **Work**: board that puts every issue in one stage, with agent control and run history
- **Run Detail**: per-run step pipeline, logs, cost breakdown
- **Lifecycle**: issue lifecycle rail (development -> post_pr -> review -> address_review -> integrate -> post_merge)
- **Supervisor** and **Oversight**: task progression and the oversight agent
- **Costs**: per-task and per-model cost tracking
- **Queue**: batch operations (triage/harden multiple issues), progress bar
- **Settings**: runtime configuration management
- **Add Project**: project onboarding wizard with directory browser
- **Style Guide**: design system reference with live component examples

`sova/dashboard/navigation.py` defines the pages listed in the navigation.

### API
Routers under `/api` and backend services cover run management, cost aggregation, agent lifecycle, handoff processing, batch operations, and more. See [ARCHITECTURE.md](ARCHITECTURE.md#project-structure) for the per-module list.

## Task Source Abstraction

The agent uses a pluggable adapter pattern for task sources:

```bash
sova config set task_source.type github   # github | jira (linear and manual are planned)
```

### TaskAdapter ABC
`TaskAdapter` in `sova/adapters/base.py` defines the async interface every task source implements: reading tasks and PR reviews, state transitions, assignment and labels, comments and issue creation. See [Adapter ABC Contract](api-contracts-guidelines.md#adapter-abc-contract).

**Implemented**: GitHub (full, including Projects V2 board integration), JIRA Cloud (httpx-based, async, with lifecycle enrichment).
**Planned**: Linear, Odoo (via MCP).

## Stack Detection

`detect_persona()` detects the project's tech stack from marker files (`manage.py`, at the top or one directory down, plus Django in a dependency file, `fastapi` in one, an Odoo `__manifest__.py`, `package.json` (an `@patternfly/*` dependency takes priority over plain Node), `go.mod`, `Cargo.toml`, `pyproject.toml`, `Pipfile`, `Gemfile`). The setup wizard and the Settings page show the result, and, unless the `project_type` setting names a type or `none`, it selects the technology guidance file SOVA installs (issue #1740; see [Architecture Deep Dive](architecture-deep-dive.md), "Technology guidance is one file").

## Command System

**Status: DONE**

The command library is unified and portable across projects:
- Standardized commands in `sova/commands/data/commands/` (general-purpose, work for both interactive Claude Code and the autonomous agent)
- Agent-specific wrappers (develop-full) compose the general commands, not duplicate them
- Commands reference CLAUDE.md/AGENTS.md for project conventions, portable across projects
- Each project tracks all commands in git (not gitignored) so the agent always has them in worktrees and fresh clones
- Command distribution system (`sova commands install/update/diff`) handles reconciliation with SHA-256 manifest tracking

## Installation

```bash
pip install -e .

# Now available system-wide:
sova install /path/to/project
sova run 42
sova dashboard
sova server start
sova status
```

## Multi-Project Workflow

SOVA manages agents across multiple projects from a single dashboard instance.

### Developer Experience

```
sova dashboard                   # One instance, one port (8111)
# Open browser tabs:
#   localhost:8111/               -> project list (command center)
#   localhost:8111/p/my-backend/        -> agent for My Backend
#   localhost:8111/p/my-frontend/       -> agent for My Frontend
#   localhost:8111/setup          -> onboard new projects
```

Each browser tab is a fully independent workspace: its own agent status, costs, logs, control panel. Tabs don't interfere with each other because config resolution is per-request (Python contextvars), not global state.

### Architecture

- **Project registry**: `~/.config/sova/projects.json`: maps slugs to project paths
- **URL routing**: `/p/{slug}/` prefixes all project-scoped pages and APIs
- **Per-request config**: middleware reads slug from URL, sets `contextvars.ContextVar` with the project's `.claude/` data directory; all service calls resolve paths dynamically
- **Registration**: automatic on `sova install` or the dashboard's Add Project page; manual via `POST /api/projects/register`

### Evolving Areas

1. **Fleet Manager as command center**: cross-project summary: running agents, pending checkpoints, total daily cost, recent activity across all projects. The Fleet Manager shows a global summary and per-project cards; expanding to a full overview.
2. **Process isolation**: each project has independent process state via the per-project `_projects` registry in `sova/runs/pool.py`. Further isolation (separate process groups, resource limits) is possible.
3. **Cross-project cost dashboard**: aggregate view: "How much have I spent today across all projects?" with breakdown by project.
4. **Quick actions from the Fleet Manager**: start/stop agents, see checkpoint alerts, jump to the Work page from the project list.

## Completed Milestones

| Phase | What | Key Deliverables |
|-------|------|-----------------|
| Phase 0 | Foundation | pyproject.toml, config, DB, utils, CLI skeleton |
| Phase 1 | Adapters + LLM + Git | GitHub adapter, Claude CLI wrapper, git operations |
| Phase 2 | Core Workflow + Roles | WorkflowEngine, state machine, agent roles, IPC, knowledge |
| Phase 3 | CLI + Triage | CLI subcommands, triage workflow |
| Phase 4 | Dashboard | FastAPI app factory, services, routers, templates |
| Phase 5 | Scheduler + Server | WatchLoop, ParallelExecutor, SOVAServer, systemd/launchd |
| Phase 6 | Cutover | Removed ~5,500 lines bash, migration commands |
| Post-phase | Hardening | Handoff actions, multi-project, batch ops, design system, lifecycle |

## Release Roadmap (P3: v0.1 Public Release)

Released as v0.1.0 on 2026-08-20.

| # | Task | Status |
|---|------|--------|
| #19 | Choose license | Done (Apache 2.0) |
| #23 | CI pipeline | Done |
| #16 | Polish README | Done |
| #18 | Deploy to 2+ external projects | Done |
| #20 | Tag v0.1.0 release | Done (2026-08-20) |
| #22 | Make repository public | Done |
| ~~#21~~ | ~~Write launch blog post~~ | Not planned |

## Model Selection & Provider Abstraction (Q4 2026)

Fixed the model selection crash (unavailable version warning), consolidated fallback logic and enabled multi-provider support (OpenAI, Ollama, Vertex AI). The core fix: typed errors, a client-owned fallback with a shared deadline and task-type routing with pinning. See [docs/model-selection-architecture.md](model-selection-architecture.md) and [docs/model-selection-risk-assessment.md](model-selection-risk-assessment.md) for the complete analysis and migration path.

## Future Roadmap (P4+)

| # | Feature | Description |
|---|---------|-------------|
| ~~#33~~ | ~~VM deployment + always-on mode~~ | ~~systemd service hardening, notification abstraction, hybrid laptop+VM~~ (done: #705) |
| ~~#32~~ | ~~Team knowledge sharing~~ | ~~sync generalizable learnings across SOVA installations~~ (done) |
| ~~#51~~ | ~~Visual role builder~~ | ~~dashboard page for composing custom agent roles as workflow DAGs~~ (done, removed unused in #1815) |
| ~~#24~~ | ~~Evaluate monetization~~ | ~~Q1 2027 decision: open-core vs hosted vs consulting~~ (not planned: kept as an internal tool) |
| ~~--~~ | ~~JIRA adapter~~ | ~~JIRA Cloud task source with lifecycle enrichment~~ (done: #220) |
| n/a | Additional adapters | Linear, Odoo task source adapters |
| ~~--~~ | ~~Intelligent model routing~~ | ~~dynamically select Opus/Sonnet/Haiku based on task complexity~~ (done: #155-157) |
| ~~#277~~ | ~~Pipeline determinism~~ | ~~replace LLM calls with deterministic code in PR body, memory extraction, triage, review ingestion~~ (done) |
| ~~#254-259~~ | ~~Resource monitoring~~ | ~~per-agent CPU/memory tracking, live dashboard widget, cross-project aggregation, capacity advisor~~ (done: #254-259) |
| ~~#355~~ | ~~Resource exhaustion guard (Phase 0)~~ | ~~Fix available memory metric: show allocatable memory, not compressed~~ (done: #355) |
| ~~#356-357~~ | ~~Resource exhaustion guard~~ | ~~Pre-spawn gate + dashboard warning banner (#356, Phase 1), supervisor memory pressure gate (#357, Phase 2)~~ (done: #356, #357) |
| ~~#366~~ | ~~Dashboard output polling~~ | ~~Replace 1s HTTP short-poll with SSE + adaptive backoff~~ (done: #366) |
| ~~#367~~ | ~~Dashboard agent widget UX~~ | ~~widget persistence and live cost fixes~~ (done: #451) |
| ~~#368~~ | ~~Dashboard markdown rendering~~ | ~~render markdown in agent output and log views~~ (done: #452) |
| ~~#410~~ | ~~SyncStep + RebaseStep hardening~~ | ~~Stash before checkout, handle divergent branches, catch worktree lock errors~~ (done: #410) |
| ~~#411~~ | ~~MonitorCI reliability~~ | ~~Increase CI timeout, lint instructions, commit guards~~ (done: #411) |
| ~~#412~~ | ~~Address-PR validation + bypass~~ | ~~Worktree-aware git check, SHA comparison~~ (done: #412) |
| ~~#413~~ | ~~Issue quality gate~~ | ~~Triage-time quality scoring, enrichment, template enforcement~~ (done: #413) |

## Design Principles

1. **Works out of the box**: general commands must be good enough without customization
2. **Progressive enhancement**: setup wizard adds project-specific quality, but is optional
3. **Single source of truth**: one repo, one install, updates propagate to all projects
4. **Config over code**: project differences live in config files, not in forked scripts
5. **Learn and improve**: agent memory, review ingestion, and knowledge extraction create a flywheel
6. **User in control**: every destructive or visible action respects user preferences (push, PR, commit format)
7. **Ephemeral agents**: spawn, work, write handoff, die. No persistent sessions. Dashboard provides the interactive bridge.
