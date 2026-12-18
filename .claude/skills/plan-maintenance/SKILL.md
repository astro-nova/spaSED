---
name: plan-maintenance
description: How to update spaSED's work-order documents. Use when editing todo/new_plan.md, recording a result, decision, review or code change in todo/history.md, updating the cell index scripts/cells/README.md, or moving superseded plan material to todo/archive/, including after a run's results come in or the user makes a decision about the queue.
---

# Plan maintenance

The user set these rules (2026-10-15; plan size amended 2026-11-23). The documents split the work:
the plan says what to do next, the history records what happened and why, and the cell index says
how to run things. Keeping each in its place is what keeps the plan short enough to read at the
start of every session.

| Content | Home |
|---|---|
| Goal, essential rules, current findings and uncertainties, one active decision, the next 1–3 tests with success/stop criteria | `todo/new_plan.md` |
| Results, numbers, corrections, failed attempts, reasoning, decisions with their reasons | `todo/history.md` |
| Cell and script names, dependencies, inputs/outputs, run instructions, run status | `scripts/cells/README.md` |
| Substantial superseded material: old plan versions, finished designs, reviews | `todo/archive/` |

## Before editing

Check for results newer than the plan: the end of `todo/history.md`, uncommitted changes under
`todo/` and `tests/` (`git status`, `git diff`), and anything the user reported in this conversation.
Edit on top of that state, not on your recollection of the plan.

## The plan

Keep `todo/new_plan.md` a concise current work order of 100–250 lines, the Lessons recorded
section included (the user raised the limit by 100 lines for it on 2026-11-23). Its existing sections (Goal, Essential rules, Where things stand, Lessons
recorded, Open uncertainties, Active decision, Next steps, Adoption gates, To do, Parked, Records)
stay; keep exactly one active decision.

Replace outdated content rather than appending: rewrite a superseded finding to the current state
and put the old version and its reasoning in the history. Update the `Updated **date**` line and
the summary paragraph at the top. When a change would push the plan over its length, move detail
and reasoning to the history rather than dropping findings or uncertainties.

Label every result and step with the plan's legend: **[observed]** measured · **[reported]** user
report, not yet recorded · **[hypothesis]** untested · **[proposed]** not authorized ·
**[authorized]** cleared to run. Report mock recovery and sampler reliability separately; if a
queued test cannot distinguish the outcomes it claims to, say so beside it and keep the cause
unresolved (see `todo/sampler_gates.md`).

Before a substantial rewrite, save the current plan as
`todo/archive/new_plan_snapshot_<YYYY-MM-DD>.md` and link it under Records.

## The history

The history is a chronological evidence record, not a queue. Add new material at the end; record a
correction as a new dated entry, since earlier entries stand as dated history that later ones may
supersede. Recent entries open with a bold title giving the date and source, followed by tagged
bullets, for example:

```
**Mock galaxy v2, arms A and B (2026-12-18; user-provided, `tests/mock_galaxy/compare_arms.py` on the server)**
- [observed] ...what was measured, with the numbers...
- [reading] ...what it means, kept apart from the measurement...
- [decision, user + reviewer 2026-12-18] ...what was decided and why...
- [code 2026-12-18] ...which files changed and what they do...
```

Other tags in use: `[user ...]`, `[review ...]`, `[hypothesis]`, `[proposed]`, `[note]`.

## The cell index

Add each new cell or script to its section in `scripts/cells/README.md` with inputs, outputs,
dependencies, how to run it and its status; move finished or dropped ones to the matching
completed or dropped section. A cell's presence or runtime estimate is not a request to run it.

## After editing

Check that there is one consistent queue: the active decision, next steps, To do and Parked agree
with each other and with the latest decision in the history, and nothing stays queued that a newer
entry stopped or parked. Check the plan's length with `wc -l todo/new_plan.md`, and that its links
to the history, cell index, designs and archive still resolve.
