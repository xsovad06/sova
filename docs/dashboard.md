# Dashboard

The web dashboard is SOVA's primary interface for monitoring and controlling agents.

```bash
sova dashboard --project /path/to/project    # http://localhost:8111
```

| Page | Purpose |
|------|---------|
| **Home** | Project list (command center) for multi-project installations |
| **Work** | What runs, what needs you and what to start next: a header (agents and their limit, run success and merged PRs over 7 days, spend, CodeRabbit, supervisor switch), a board (Up next, Queued, Running, In review, Needs you, Done today) with an issue drawer and Mine/All owner filter, the dependency chains, open PRs and run history (by issue, with its state and result, or every run). `/agents` redirects here |
| **Supervisor** | What the supervisor may start by itself and which guards hold it back, the dependency graph of the open issues, the actions waiting for your approval, rate limits and its activity log |
| **Run Detail** | Per-run step pipeline, logs, and cost breakdown |
| **Lifecycle** | Issue lifecycle rail (development through post-merge) |
| **Costs** | Per-task and per-model cost tracking and aggregation |
| **Queue** | Batch triage/harden operations with progress tracking |
| **Settings** | Runtime configuration management |
| **Setup** | Project onboarding wizard with directory browser |
| **Style Guide** | Design system reference with live component examples |

[![The Work page of a demo project: agents, success rate, merged pull requests and spend at the top, and below them the board with the columns Up next, Queued, Running, Needs you with In review under it, and Done today](../assets/screenshots/work.webp)](../assets/screenshots/work.webp)

On the Work board, **Up next** ranks issues ready for an agent. **Queued** is the saved order the supervisor starts when it is on and a slot is free. **Running** includes active runs, rebases, and issues marked in progress. **In review** contains open PRs still in draft, CI, review, or changes requested, plus issues marked in review by the tracker; it does not imply unresolved review findings. The PR's thread count shows resolved/total, so the difference is unresolved. **Needs you** contains merge decisions, approvals, failed runs, and PRs whose last address cycle left findings only you can decide: the card counts them, its details list each question with a link to the review thread, **Ask SOVA** opens a conversation about them in the activity panel, and Address PR asks for confirmation first while a finding has no answer. You decide each finding in the details: **Accept as is** records your text as the reason and closes the review thread, if there is one (it starts no run, unless it settles the last undecided finding while earlier answers wait for one, and is refused when someone replied on the thread after SOVA asked); **Answer and rerun** posts your text and starts one Address PR run that carries it out. While another finding is undecided an **Answer** button also appears, which only posts, so the last decision can start the run. If the run does not start or stops early, your answer stays on the card, and pressing the button again starts it without posting twice. Such a PR leaves this state when its threads are resolved, its findings are accepted, a new finding is raised or a new commit is pushed. Below them it lists the issues not cleared for an agent: **Interactive** (open) for `agent:interactive-recommended`, **Human only** (collapsed) for `agent:human-only`, and **Not sorted** (collapsed, left out when empty) for epics and issues with no suitability label, where an unlabeled issue offers Triage. An interactive or unlabeled issue that depends on an open one stays in its group and says what its work waits for. An issue with a running agent, an open PR or a failed run is in the column for that instead. An interactive issue with no PR has no button that starts an agent or gives a verdict, in any column: see [Open Decisions](#open-decisions). Once it has a PR, its card offers Review, Address PR, Rebase and Integrate like any other. A click on a card opens the issue's panel, which also changes its priority, assignee and labels on the tracker; SOVA work, Interactive and Human only are one choice, so adding one of those labels removes the other two. The Supervisor page's issue drawer names the same lane (SOVA work, Interactive or Human only); an epic has none, and neither does an issue on hold (`agent:on-hold`) or an unlabeled one unless it is human-only. On a phone, In review and Interactive each have a stage screen of their own. Mine matches an issue assignee to the configured identity for that issue's tracker, or a PR author or assignee to the GitHub user. The header figures remain project wide.

[![The Supervisor page of a demo project: switches for the steps it may start and for its guards, and the dependency graph with two milestones, where blocked issues are dimmed and point back to the issue they wait for](../assets/screenshots/supervisor.webp)](../assets/screenshots/supervisor.webp)

## Open Decisions

An interactive issue holds a question only you can answer, so its card starts a conversation instead of an agent run. The conversation is over once it has opened a PR: from then on the card has the PR's own buttons, and the label can stay.

1. Run `/decisions` in a session in the project when you want the open questions prepared. It reads the interactive and ready issues and the reviews waiting for a person, and writes one prompt file per open question into `.claude/agent-control/decisions/` in the primary checkout (untracked). A later run updates the files of questions still open, including which cards they name, and deletes the settled ones. It changes nothing on the tracker, and its report names the issues it thinks are in the wrong lane.
2. Every card the file names (an issue, a PR, or several) shows the question, the date it was checked and **Copy starting prompt**. On a card that is not interactive the button is added after the ones already there. An interactive card with no PR and no file says that no prompt is prepared and links to its issue.
3. Paste the copied line into a new session in the project (for a dashboard run from a linked worktree, in the primary checkout, which the button's message then names). The session checks that the question is still open, talks it through with one recommendation, files the result after you agree, records the decision and deletes the prompt file.

The board reads the files on every rebuild, so a new or deleted one shows on the next refresh. A file with broken frontmatter, or a name that is not lowercase words or digits joined by single hyphens (at most 120 characters), is logged and skipped.

## Remote Access over Tailscale

The dashboard stays bound to loopback. To reach it from your own phone or laptop, publish it to your tailnet with Tailscale Serve (never Funnel, which would make it public) and tell SOVA which origin and which Tailscale login to accept:

```bash
tailscale serve --bg --https=443 http://127.0.0.1:8111
sova config set dashboard.proxy_origins https://mac.example.ts.net
sova config set dashboard.proxy_allowed_logins you@example.com
```

Replace `mac.example.ts.net` with this machine's tailnet name (`tailscale status --json` prints it as `Self.DNSName`, without the trailing dot) and `you@example.com` with your Tailscale login (`LoginName` of your entry under `User` in the same output; `tailscale status` truncates it). Keep the lines free of trailing `#` comments when you paste them into zsh: an interactive zsh does not treat `#` as a comment by default, so the text becomes arguments.

Both settings apply to the whole server and are read once at startup, so restart the server afterwards (`sova server restart`, after checking that no agent is running). They are read from the project the server serves. On the multi-project hub (`sova server start --multi`) that is the directory the server was started in, so run the `sova config set` lines there, or set `SOVA_DASHBOARD_PROXY_ORIGINS` and `SOVA_DASHBOARD_PROXY_ALLOWED_LOGINS` (JSON arrays) in the server environment; a value saved in any other project has no effect.

Enable HTTPS certificates in the Tailscale admin console first, and consider restricting the access policy to your own devices (`autogroup:self`). A request through the proxy origin without an allowed login, and any Funnel request, gets 403. If the first HTTPS request fails with a TLS error, `tailscale cert mac.example.ts.net` prints the underlying certificate error. The security model is in [Security Guidelines: Dashboard Security Model](security-guidelines.md#dashboard-security-model).

On a phone, open `/phone` (`/p/<slug>/phone` on the hub) instead of the Work page: one narrow column with what waits on you (handoffs and the supervisor's pending plan), the running agents with Stop, and a field to start an issue. It uses the same endpoints as the Work page, so it needs no extra setup. The tab bar leads from there to the Work board, which shows one stage at a time.

<p align="center">
  <img src="../assets/screenshots/phone-home.webp" width="300" alt="The Home tab on a phone: agents, spend and the supervisor switch, a spec and a supervisor start waiting for approval, and the running agents, each with a stop button">
  <img src="../assets/screenshots/phone-work.webp" width="300" alt="The Work tab on a phone: the header figures, one chip per board stage with its count, and the first card of the stage Up next">
</p>
