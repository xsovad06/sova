# Notifications

SOVA supports multiple notification backends for agent handoffs and system events:

```toml
[notification]
# Desktop notifications (macOS via terminal-notifier or JXA, Linux via notify-send)
desktop = false

# Slack webhook
slack_webhook_url = ""

# Email via SMTP
email_enabled = true
email_to = "dev@example.com"
email_from = "sova@example.com"
email_smtp_host = "smtp.example.com"
email_smtp_port = 587
email_smtp_starttls = true
# Credentials via env: SOVA_NOTIFICATION_EMAIL_SMTP_USER, SOVA_NOTIFICATION_EMAIL_SMTP_PASSWORD

# Generic webhook (HTTP POST). A secret like slack_webhook_url: masked in the settings UI and kept out of repr(),
# since a webhook URL's path is often its credential
webhook_url = "https://hooks.example.com/sova"
webhook_headers = '{"Authorization": "Bearer token123"}'  # JSON object with custom headers
# The webhook payload also carries kind, issue (a string, or null), pr_number, run_id and url (null without link_base_url)

# Self-hosted ntfy server (skipped when ntfy_url or ntfy_topic is empty)
ntfy_url = "https://ntfy.example.com"
ntfy_topic = "sova"
ntfy_events = ["needs_human", "failed"]   # kinds sent to ntfy: needs_human, failed, finished, info
link_base_url = "https://sova.example.com"  # notification link: /work/<id>, else /work
# Bearer token: sova config set notification.ntfy_token <token> (stored in the OS keyring when available);
# the SOVA_NOTIFICATION_NTFY_TOKEN environment variable overrides the stored token
# SOVA_NOTIFICATION_NTFY_EVENTS takes comma-separated text or a JSON array
```

Every notification has a kind (`needs_human`, `failed`, `finished` or `info`). Only ntfy filters by kind
(`ntfy_events`); the other backends receive every event. Entries in `ntfy_events` are trimmed and lowercased,
and an unknown or malformed entry is ignored with a warning rather than failing config load. A run that is
waiting on you sends one `needs_human` notification, from the workflow engine, carrying the step's own notice
(`StepResult.notification_message`; for a spec, "Spec for #42 ready for review (open questions)"), else the step's
summary. Nothing else announces that pause on any backend: the step's own handoff notice stays silent for it, and the
dashboard's exit-time summary is skipped for a run awaiting approval whose notice the engine delivered (the engine
stores `PAUSE_ANNOUNCED_KEY` in `assessment_json` once the sends completed; a worker that died before then leaves no
marker, and the summary announces the pause as `needs_human`), a step failure the engine already reported, a
finish the engine already reported and a run a person approved before its process exited (whatever the role, read
from the marker the engine's `_finalize` stores on the run once its FINISHED notice is sent, `FINISH_ANNOUNCED_KEY`
in `assessment_json`, or the approval's `APPROVAL_CLAIMED_KEY`, which the spec page's Approve and Skip write too); a skipped summary whose process exited non-zero is
logged as `agent.abnormal_exit_after_announced_outcome`. An exit-time summary that remains is `info` when it adds
nothing to act on (a stop, a `paused` or `rejected` run), so the default filter yields exactly one push and opting
into `finished` does not double it. An ntfy push is titled with the event
("Developer failed #12") so a lock screen reads at a glance; its body holds the project and the detail.

Point ntfy at a self-hosted server. Topics on the hosted ntfy.sh are public (anyone who guesses the topic name
can read it) and are not end-to-end encrypted, so issue titles, step errors and dashboard links would leave
your network.

All backends are fire-and-forget. Errors are logged but never block agent execution. The one wait is at the
engine's pause and finish: `drain_notifications()` lets the queued sends complete (25 s at most) before the process
exits, since `asyncio.run()` cancels a send still pending, and the finish and pause markers are written only when they did, so an
undelivered finish or pause is announced by the dashboard's exit summary instead.

An ntfy push is the one send that is retried: a network error, a timeout, a 429 or a 5xx answer is tried again
after 1 s and then 2 s (three attempts, each bounded end to end to 5 s, so the whole sequence plus a 1 s allowance for the state-file write and a 5 s one for the desktop banner fits the 25 s drain; each is cut off at its own bound, and the file lock gives up after 0.8 s so a stuck lock frees its thread, the outcome then staying in the process's memory);
any other answer (a wrong token or topic) is final at once and logs `notify.ntfy_failed` with its status, never the
token. Only the final outcome counts: every process that pushes for a project (the server and each agent's own
`sova run`) records when a push last got through and how many failed in a row since in one shared file,
`.claude/agent-control/ntfy-push.json` (mode 0600, under a file lock; counters and timestamps only, no URL, topic or
token), so the count is per project and survives a restart. A directory without `.claude/` keeps it in that
process's memory instead. `/api/health` reports it under `push` (`{"projects": {name: {configured,
last_success_at, last_failure_at, consecutive_failures}}}`, keyed by slug on the hub and by directory name on a
single-project server; `configured` is null when the project's config does not load), never as a reason for
`degraded`, and the phone Home page shows a warning line while pushes fail (`GET /api/health/push`; a failed read
keeps a warning already shown). A file that cannot be written leaves the outcome in memory, and the health report folds it in. A push that still fails logs `notify.ntfy_undelivered`; where the desktop backend is
on (`desktop = true`), which already showed the event itself, the first failure of a run of failures (across all
of the project's processes) also shows one desktop banner saying the phone is not getting alerts. A failed step's
push is drained before the run returns, like the pause and finish notices, since the failure is already marked
announced and the dashboard does not send its own.
