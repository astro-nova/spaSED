---
name: history
description: Search and add to spaSED's evidence record, todo/history.md, with scripts/history.py. Use when checking what was tried, measured, reviewed or decided before (before proposing a test, method or fix, interpreting a run, or answering "did we try X"), and when recording a result, decision, review, design, code change or correction.
---

# The history: search and record

`todo/history.md` is the chronological evidence record: every result, number, correction and
failed attempt, and the reasons for decisions. It is far too long to read whole (≈8,000 lines,
≈150k tokens). Search it with `scripts/history.py` (standard library only; runs anywhere), then read
only the entries you need. The current status of anything lives in `todo/new_plan.md`, not here.

## Searching

Narrow with keys first, list, then read single entries:

```bash
python scripts/history.py --source tng --approach nrpt --kind decision --list
python scripts/history.py --approach weighting --since 2026-11 --list
python scripts/history.py --text G2a --list            # experiment IDs live in titles and bodies
python scripts/history.py --at LINE                    # the whole entry containing that line
python scripts/history.py --approach metric --last 3   # the three most recent matches, full text
python scripts/history.py --tags                       # the vocabulary and how often each value is used
```

Different keys combine with AND, comma-separated values with OR, and repeated `--text` terms with
AND (case-insensitive, title and body). `--since`/`--until` take `YYYY`, `YYYY-MM` or `YYYY-MM-DD`
and skip undated entries (the condensed October summaries). Full text is printed only while it fits
in `--max-lines` (default 400); beyond that the script lists matches (line range, date, title, keys,
first `--text` hit) so you can narrow or read one with `--at`.

The keys were assigned by judgement, mostly during the 2026-12-18 migration. Before concluding that
something was never tried, also search its distinctive words with `--text`: an entry about it may
carry a neighbouring approach tag.

## Recording an entry

Add new entries at the end of the file, in date order. Never rewrite an earlier entry: record a
correction as a new entry with `kind=correction` that names the entry it corrects (date and title).

```markdown
### 2026-12-18 · Mock galaxy v2, arms A and B
keys: source=mock-galaxy · approach=nrpt,diagnostics · kind=result,decision

**Mock galaxy v2, arms A and B (2026-12-18; user-provided, `tests/mock_galaxy/compare_arms.py` on the server)**
- [observed] ...what was measured, with the numbers...
- [reading] ...what it means, kept apart from the measurement...
- [decision, user + reviewer 2026-12-18] ...what was decided and why...
- [code 2026-12-18] ...which files changed and what they do...
```

- **Heading:** `### <date> · <title>`. The date is `YYYY-MM-DD`, a range `YYYY-MM-DD..YYYY-MM-DD`
  when the entry spans days, or `undated`. Keep experiment and run identifiers (SB, G2a, [N2],
  arm A) in the title.
- **Keys:** one line directly under the heading. `kind` is required; `source` (the image or images the
  work is on) and `approach` are left out when they do not apply. Tag an image only when the entry is
  about work on it, not when it is mentioned in passing or for comparison. Allowed values are
  whatever `--tags` prints. `VOCABULARY` in `scripts/history.py` is their single definition.
- **One entry per experiment or thread.** Start a new entry when the run, design or image changes,
  rather than appending unrelated bullets to the last one.
- **Body:** tagged bullets as in the example. Other tags in use: `[user ...]`, `[review ...]`,
  `[hypothesis]`, `[proposed]`, `[note]`, `[correction]`.

When the entry changes the current state (a new result, a decision about the queue, a correction to
something the plan states), update `todo/new_plan.md` in the same turn with the `plan-maintenance`
skill (`.claude/skills/plan-maintenance/SKILL.md`).

After adding or editing, run `python scripts/history.py --check`. It must report 0 problems (an
order warning is acceptable only for the legacy thematic sections). If no approach value fits and
the approach will recur, add a value to `VOCABULARY` and tell the user. Don't stretch an existing
value or add one per experiment: identifiers belong in titles.
