---
name: plan-maintenance
description: How to update spaSED's work-order documents. Use when editing todo/new_plan.md, recording a result, decision, review or code change in todo/history.md, updating the cell index scripts/cells/README.md, or moving superseded plan material to todo/archive/, including after a run's results come in or the user makes a decision about the queue.
---

# Plan maintenance

The user set these rules (2026-10-15; plan shortened 2026-12-22). The documents split the work:
the plan says what to do next, the history records what happened and why, and the cell index says
how to run things. Keeping each in its place is what keeps the plan short enough to read at the
start of every session.

| Content | Home |
|---|---|
| Goal, the problem, one active question, the test ladder with its pass rules, what comes later | `todo/new_plan.md` |
| Results, numbers, corrections, failed attempts, reasoning, decisions with their reasons | `todo/history.md` |
| Cell and script names, dependencies, inputs/outputs, run instructions, run status | `scripts/cells/README.md` |
| Substantial superseded material: old plan versions, finished designs, reviews | `todo/archive/` |

## Before editing

Check for results newer than the plan: the latest history entries (`python scripts/history.py
--since <the plan's Updated date> --list`), uncommitted changes under
`todo/` and `tests/` (`git status`, `git diff`), and anything the user reported in this conversation.
Edit on top of that state, not on your recollection of the plan.

## The plan

Keep `todo/new_plan.md` to one page: at most ~100 lines (cut from 100-250 in the 2026-12-22 cleanup). Its sections are
Goal, The problem, Active question, Test ladder, If ... not enough, Later, Records. Keep exactly one active question.

- **Replace, don't append.** Rewrite a superseded finding to the current state; its numbers and reasoning go to the
  history. The plan holds only the findings needed to understand the active question.
- **New ideas and side findings go under Later**, one line each. They do not become the active question until the
  current one is answered or stopped.
- **Label** results and steps: **[observed]** measured, **[hypothesis]** untested, **[proposed]** not authorized,
  **[authorized]** cleared to run. Only the user authorizes.
- **Keep mock recovery apart from sampler reliability** (`todo/sampler_gates.md`).
- **Plain words.** Explain a term or run name the first time it appears, or leave it out.
- Update the `Updated **date**` line.

Before a substantial rewrite, save the current plan as `todo/archive/new_plan_snapshot_<YYYY-MM-DD>.md` (its relative
links need one more `../`) and link it under Records. When a design note changes status, update `todo/README.md`.

## The history

The history is a chronological evidence record, not a queue. Write each entry with the `history`
skill (`.claude/skills/history/SKILL.md`): its heading and keys format, appending at the end,
corrections as new entries, and `python scripts/history.py --check` afterwards.

## The cell index

Add each new cell or script to its section in `scripts/cells/README.md` with inputs, outputs,
dependencies, how to run it and its status; move finished or dropped ones to the matching
completed or dropped section. A cell's presence or runtime estimate is not a request to run it.

## After editing

Check that there is one consistent queue: the active question, the test ladder and Later agree
with each other and with the latest decision in the history, and nothing stays queued that a newer
entry stopped or parked. Check the plan's length with `wc -l todo/new_plan.md`, and that its links
to the history, cell index, designs and archive still resolve.
