# Spec: Three Ticket Lanes, and Decisions as Conversations

**Status**: approved 2026-12-27
**Created**: 2026-12-27
**Base commit**: e7dd056a

## Problem

Every open ticket needs one of three things: an agent, a conversation, or a person alone. SOVA already stores which one (`agent:ready`, `agent:interactive-recommended`, `agent:human-only`), but the Work board does not act on it:

- Interactive and human-only tickets share one collapsed group, "Your own work", so an open decision looks the same as a chore.
- An interactive card copies `claude "/develop-full N"`. That starts building, before anyone has settled the question that made the ticket interactive.
- Nothing names the question. The owner has to open the ticket and find it.
- Decisions that come from a review have no place at all. PR #1793 showed "Ready to merge" while its last review asked a person to choose between two readings of the issue.

## The Three Lanes

| Lane | A ticket belongs here when | Who finishes it | What its card offers |
|------|----------------------------|-----------------|----------------------|
| **SOVA work** | It can be built and checked in this repository, and no question is open | An agent | Today's buttons |
| **Interactive** | It holds a question only the owner can answer, or work that needs the owner's judgement throughout | The owner and Claude, in one session | One button: Copy starting prompt |
| **Human only** | Nobody can build it: an outside event, an account, a physical step | The owner | A link to the ticket |

Rules:

1. **The lane comes from the existing labels.** No new label, setting or table. It is `assess_suitability(..., consider_dependencies=False)`: `autonomous` is SOVA work, `interactive` is Interactive, `human` is Human only.
2. **Waiting on another ticket is a note, not a lane.** A blocked interactive ticket stays visible in Interactive with "work waits on #N", because its question can be settled before the blocker closes.
3. **Epics and tickets on hold have no lane**, and a ticket with no suitability label shows Triage until it has one. Rule 1 reads `agent:on-hold` as blocked, so a ticket on hold stays out of the columns, as today, until the label is removed.
4. **An interactive ticket with no open question and no shared work is misfiled.** The scan below says so and proposes the right lane.

On the board, "Your own work" becomes two groups in the Needs you column: **Interactive**, open, and **Human only**, collapsed. Epics and unlabeled tickets, which share that group today, keep a collapsed group "Not sorted" that is left out when empty. A ticket with a running agent, an open pull request or a failed run stays in the column for that, whatever its lane.

## The Interactive Lane Has No Verdict Buttons

A decision is a conversation, not a yes or no. An interactive card has no Approve, Reject, Accept, Start or Research. It shows the question in one sentence and **Copy starting prompt**.

Buttons on SOVA work stay as they are, "Approve and start" on a spec and Integrate on a pull request included.

An interactive ticket whose session has opened a pull request keeps its lane and gets that pull request's buttons (Review, Address PR, Rebase, Integrate): the conversation is over, and the rest is the same work as on any pull request (#1842).

## What Counts as an Open Decision

| Source | Example | Found by |
|--------|---------|----------|
| An interactive ticket whose text leaves a choice to the owner | #1787: "The operator picks one" | Label, then reading the ticket |
| A review finding left for the owner | A `needs_input` row in an address summary (#1717 makes these readable) | Marker |
| An advisory finding on an approved PR that offers two ways out | PR #1793, `workflow_paths.py:35` | Reading the reviewer's handoff |
| A ready ticket that contradicts a later decision of the owner | #1718, which was ready and builds two decision buttons | Reading the ticket |

Code lists the candidates; a model only judges whether a candidate holds a real question. That judging is a new command, `/decisions`, which the owner runs when they want it. It is not scheduled. It writes one prompt file per open decision, removes the file of a decision that is settled, and changes nothing on GitHub.

## How a Session Starts From a Finding

1. **Scan.** `/decisions` reads the interactive and the ready tickets, and the handoffs that wait on a person.
2. **Prompt file.** Each open decision becomes `.claude/agent-control/decisions/<numbers>-<slug>.md` in the primary checkout. `<numbers>` are the issue and pull request numbers the decision is about, joined by hyphens, so the name holds only lowercase letters, digits and hyphens. That folder is untracked runtime state in every project, so a prompt never lands in a commit.
3. **Copy.** The card the file names gets the question and the button. On a pull request's card the button is added beside the ones already there. It copies one line: `Read .claude/agent-control/decisions/<file> and start from there.`
4. **Open.** The owner pastes it into a new Claude session in the project. The same line works in VS Code, in a terminal and from the phone through Remote Control.
5. **Check first.** The session confirms the finding is still open: same PR head, thread unresolved, ticket unchanged. If it is not, it says so and stops.
6. **Talk.** It states the question in plain words, gives the options with one recommendation, and waits. It edits no code.
7. **File.** Once the owner decides, the session shows drafts (new issues, or a change to an existing one, whichever is fewer) and files them on the owner's yes.
8. **Close the loop.** It records the decision where the question was asked (thread, issue or PR), sets the ticket's lane to match, and deletes the prompt file.

### Prompt file format

```markdown
---
ref: "pr:1793"
question: "One sentence, shown on the card."
checked: 2026-12-27, PR head bb83e953
---
Where the question came from, with links.
What is true now, with file and line, so the session does not have to find it again.
The options, each with what it costs, and one recommendation.
What is already decided and must not be reopened.
What to file or record at the end.
The session rules: steps 5 to 8 above, written out, because the copied line carries nothing else.
```

`ref` names an issue, a pull request (`pr:1793`), or several separated by commas when one question covers them.

The session re-checks the facts itself, so the board needs no staleness rule. It shows the `checked` date.

## Where the 17 Open Tickets Go

These were open when the spec was drafted. #1795 to #1799 were filed after that and are all SOVA work.

| Lane | Tickets |
|------|---------|
| SOVA work | #1676 (moved), #1737, #1771, #1772, #1777, #1789, #1792 |
| Interactive | #1386, #1717 (moved), #1718 (moved), #1740, #1743, #1787 |
| Human only | #1587, #1728, #1729 (moved) |
| None, on hold | #1739 (moved) |

Moves made on 2026-12-27:

- **#1676 to SOVA work.** Its open question was scope, and the 2026-12-24 comment settled it.
- **#1717 and #1718 to Interactive** until the owner decides how a waiting finding is answered. The supervisor does not start interactive tickets, so their places in its queue are inert until then.
- **#1729 to Human only.** There is nothing to build: it waits for a docs-only pull request to run CI, then someone records the minutes.
- **#1739 on hold.** Its own text says it is parked, but `agent:ready` put it in Up next.

#1743 is interactive with no open question: it is shared work that waits for a quiet repository. #1587 can start now, since both of its dependencies are closed.

## Delivery

1. **Lanes on the board** (#1798): the two groups, and blocked interactive tickets shown in theirs. Removing agent starts from interactive and blocked tickets is a separate bug (#1795).
2. **Prompts** (#1799, after #1798): `/decisions`, the question on the card and the copy button. It replaces `_session_command()`.
3. **Findings as a source**: read the waiting findings from #1717. This replaces the drawer buttons in #1718 and depends on the decision there.

Slice 3 is a change to #1717 and #1718, not a new issue.

## Acceptance Criteria

- [ ] Every open, non-epic ticket with a suitability label and no hold has exactly one lane, the same on the Work board and in the Supervisor drawer
- [ ] A blocked interactive ticket shows in the Interactive group and names its blocker
- [ ] An interactive card without a pull request has no control that starts an agent or records a verdict
- [ ] The copied line starts a session that checks the question is still open, states it, and edits or files nothing before the owner answers
- [ ] An interactive ticket with no pull request and no prompt file says so on its card and still offers its ticket link
- [ ] A session started from a settled finding says it is settled and changes nothing
- [ ] `/decisions` writes only to the decisions folder

## Out of Scope

- Starting the session from the dashboard: copying one line is enough to learn whether this works
- A chat inside the dashboard for decisions: the feed's conversations are hardly used
- Scheduled scans, notifications about decisions, and other projects' boards
- Any change to how SOVA work is approved, reviewed or merged
