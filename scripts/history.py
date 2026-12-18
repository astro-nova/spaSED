#!/usr/bin/env python3
"""Search and check todo/history.md, the project's chronological evidence record.

Every entry opens with a heading and a keys line:

    ### 2026-12-18 · Mock galaxy v2, arms A and B
    keys: source=mock-galaxy · approach=nrpt,metric · kind=result,decision,code

The heading starts with the entry's date (YYYY-MM-DD), a date range
(YYYY-MM-DD..YYYY-MM-DD) or ``undated``, then `` · `` and a title. Keep experiment
identifiers (SB, G2a, HW1, ...) in the title, where --text finds them. ``kind`` is
required; ``source`` and ``approach`` are left out when they do not apply. Several
values are separated by commas. The allowed values are VOCABULARY below: this
script is the only place they are defined.

An entry runs to the next ``### `` or ``## `` heading. ``## `` headings group entries
into sections; text under one before its first entry is not searchable, and
--check reports it.

Examples:
    python scripts/history.py --source tng --approach nrpt --kind decision
    python scripts/history.py --approach weighting --list
    python scripts/history.py --approach metric --last 3
    python scripts/history.py --text G2a
    python scripts/history.py --at 6966          # the entry holding line 6966
    python scripts/history.py --tags
    python scripts/history.py --check

Different keys combine with AND, comma-separated values of one key with OR, and
several --text terms with AND (case-insensitive, title and body). Output is
bounded: full entries are printed only while they fit in --max-lines; otherwise
the matches are listed (date, title, keys, line numbers) so they can be narrowed
or read one at a time with --at. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

VOCABULARY = {
    "source": ["agn", "tng", "mock-qso", "mock-galaxy", "toy"],
    "approach": [
        # local sampling
        "local-nuts", "hmc", "slice", "preconditioning", "metric", "shear",
        # global sampling
        "replica-exchange", "nrpt", "nrst", "smc", "umbrella", "nested-sampling",
        # other proposals
        "transport", "compensated-moves", "ncmc",
        # posterior analysis
        "region-discovery", "weighting", "diagnostics", "calibration",
        # model and workflow
        "emulator", "initialization", "priors", "pipeline", "photometry",
        "forward-model",
    ],
    "kind": ["result", "review", "decision", "design", "code", "correction", "summary"],
}
REQUIRED_KEYS = ("kind",)

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "todo" / "history.md"
# Tooling default, not a method setting: ~10k tokens, enough for a few long entries.
DEFAULT_MAX_LINES = 400
SNIPPET_CHARS = 160

HEADING_RE = re.compile(r"^### (.*)$")
SECTION_RE = re.compile(r"^## ")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
DATE_RE = r"\d{4}-\d{2}-\d{2}"
TITLE_RE = re.compile(rf"^(?P<date>{DATE_RE}(?:\.\.{DATE_RE})?|undated) · (?P<title>\S.*)$")


@dataclass
class Entry:
    line: int                     # 1-based line of the ### heading
    end: int                      # last line (inclusive)
    heading: str
    keys_line: str | None
    start_date: str | None = None
    end_date: str | None = None
    title: str = ""
    keys: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    lines: list = field(default_factory=list)

    @property
    def date_label(self):
        if self.start_date is None:
            return "undated"
        if self.end_date and self.end_date != self.start_date:
            return f"{self.start_date}..{self.end_date}"
        return self.start_date

    def keys_text(self):
        return " · ".join(f"{k}={','.join(v)}" for k, v in self.keys.items())


def _valid_date(text):
    try:
        date.fromisoformat(text)
        return True
    except ValueError:
        return False


def parse_keys(text):
    """Parse 'keys: a=x,y · b=z' into {'a': ['x', 'y'], 'b': ['z']} and a problem list."""
    keys, problems = {}, []
    body = text[len("keys:"):].strip()
    if not body:
        return keys, ["empty keys line"]
    for part in body.split("·"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            problems.append(f"key without '=': {part!r}")
            continue
        name, values = (s.strip() for s in part.split("=", 1))
        if name in keys:
            problems.append(f"key {name!r} given twice")
        vals = [v.strip() for v in values.split(",") if v.strip()]
        if not vals:
            problems.append(f"key {name!r} has no value")
        keys[name] = vals
    return keys, problems


def parse(path):
    """Return (entries, orphans, all_lines). Orphans are non-blank lines inside a
    ## section that belong to no entry."""
    lines = path.read_text(encoding="utf-8").splitlines()
    starts, sections = [], []
    in_fence = False
    for i, text in enumerate(lines):
        if FENCE_RE.match(text):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if HEADING_RE.match(text):
            starts.append(i)
        elif SECTION_RE.match(text):
            sections.append(i)
    boundaries = sorted(starts + sections) + [len(lines)]

    entries = []
    for i in starts:
        nxt = next(b for b in boundaries if b > i)
        heading = HEADING_RE.match(lines[i]).group(1).strip()
        keys_line = lines[i + 1] if i + 1 < len(lines) and lines[i + 1].startswith("keys:") else None
        e = Entry(line=i + 1, end=nxt, heading=heading, keys_line=keys_line,
                  lines=lines[i:nxt])
        m = TITLE_RE.match(heading)
        if m:
            e.title = m.group("title")
            d = m.group("date")
            if d != "undated":
                a, _, b = d.partition("..")
                e.start_date, e.end_date = a, (b or a)
                for x in (a, b) if b else (a,):
                    if not _valid_date(x):
                        e.problems.append(f"invalid date {x!r}")
                if b and _valid_date(a) and _valid_date(b) and b < a:
                    e.problems.append(f"date range ends before it starts: {d}")
        else:
            e.title = heading
            e.problems.append("heading is not '<YYYY-MM-DD | YYYY-MM-DD..YYYY-MM-DD | undated> · <title>'")
        if keys_line is None:
            e.problems.append("no 'keys:' line directly under the heading")
        else:
            e.keys, kp = parse_keys(keys_line)
            e.problems.extend(kp)
            for name, vals in e.keys.items():
                if name not in VOCABULARY:
                    e.problems.append(f"unknown key {name!r}")
                    continue
                for v in vals:
                    if v not in VOCABULARY[name]:
                        e.problems.append(f"{name}={v!r} is not in the vocabulary")
            for name in REQUIRED_KEYS:
                if name not in e.keys:
                    e.problems.append(f"missing required key {name!r}")
        entries.append(e)

    # Non-blank lines under a ## section that precede the section's first entry.
    orphans = []
    entry_lines = {n for e in entries for n in range(e.line - 1, e.end)}
    first_section = sections[0] if sections else len(lines)
    for i in range(first_section, len(lines)):
        t = lines[i].strip()
        if not t or i in entry_lines or i in sections or t == "---":
            continue
        orphans.append(i + 1)
    return entries, orphans, lines


def _date_bound(text, upper):
    """'2026', '2026-11' or '2026-11-05' -> an inclusive ISO date bound."""
    parts = text.split("-")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise argparse.ArgumentTypeError(f"not a date: {text!r} (use YYYY, YYYY-MM or YYYY-MM-DD)")
    if len(parts) == 3:
        if not _valid_date(text):
            raise argparse.ArgumentTypeError(f"not a date: {text!r}")
        return text
    if len(parts) == 2:
        return f"{text}-31" if upper else f"{text}-01"
    return f"{text}-12-31" if upper else f"{text}-01-01"


def _split_values(name, text):
    vals = [v.strip() for v in text.split(",") if v.strip()]
    bad = [v for v in vals if v not in VOCABULARY[name]]
    if bad:
        raise SystemExit(f"--{name}: unknown value(s) {', '.join(bad)}; "
                         f"allowed: {', '.join(VOCABULARY[name])} (see --tags)")
    return set(vals)


def matches(e, args, filters):
    for name, wanted in filters.items():
        if not wanted & set(e.keys.get(name, [])):
            return False
    if args.since or args.until:
        if e.start_date is None:
            return False
        if args.since and e.end_date < args.since:
            return False
        if args.until and e.start_date > args.until:
            return False
    if args.text:
        hay = "\n".join(e.lines).lower()
        if not all(t.lower() in hay for t in args.text):
            return False
    return True


def first_hit(e, terms):
    """First matching line in the body (the title is already listed), else in the heading."""
    order = list(range(2, len(e.lines))) + [0]
    for offset in order:
        text = e.lines[offset]
        if any(t.lower() in text.lower() for t in terms):
            snippet = text.strip()
            if len(snippet) > SNIPPET_CHARS:
                snippet = snippet[:SNIPPET_CHARS - 1] + "…"
            return e.line + offset, snippet
    return None


def print_list(entries, terms, out):
    for e in entries:
        out.write(f"L{e.line}-{e.end}  {e.date_label}  {e.title}\n")
        out.write(f"    {e.keys_text() or '(no keys)'}\n")
        if terms:
            hit = first_hit(e, terms)
            if hit:
                out.write(f"    L{hit[0]}: {hit[1]}\n")


def cmd_tags(entries, out):
    for name, allowed in VOCABULARY.items():
        counts = Counter(v for e in entries for v in e.keys.get(name, []))
        missing = sum(1 for e in entries if name not in e.keys)
        out.write(f"{name}:" + (f"  ({missing} entries without it)" if missing else "") + "\n")
        for v in allowed:
            out.write(f"  {v:<20} {counts.get(v, 0)}\n")
        for v in sorted(set(counts) - set(allowed)):
            out.write(f"  {v:<20} {counts[v]}  NOT IN VOCABULARY\n")
    dated = [e for e in entries if e.start_date]
    out.write(f"entries: {len(entries)} ({len(entries) - len(dated)} undated)")
    if dated:
        out.write(f", dates {min(e.start_date for e in dated)} .. {max(e.end_date for e in dated)}")
    out.write("\n")


def cmd_check(entries, orphans, out):
    n_problems = 0
    for e in entries:
        for p in e.problems:
            out.write(f"L{e.line}: {p}\n")
            n_problems += 1
    for ln in orphans:
        out.write(f"L{ln}: text under a '## ' section but in no entry\n")
        n_problems += 1
    # Order is checked only among dated entries that follow each other; legacy
    # summaries are thematic, so a step back in time is a warning, not an error.
    warnings = 0
    prev = None
    for e in entries:
        if e.start_date is None:
            continue
        if prev and e.start_date < prev.start_date:
            out.write(f"L{e.line}: warning: dated {e.start_date}, before the previous "
                      f"dated entry (L{prev.line}, {prev.start_date})\n")
            warnings += 1
        prev = e
    out.write(f"{len(entries)} entries, {n_problems} problem(s), {warnings} order warning(s)\n")
    return 1 if n_problems else 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Allowed values: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in VOCABULARY.items()))
    p.add_argument("--file", type=Path, default=DEFAULT_FILE, help="history file (default: todo/history.md)")
    p.add_argument("--source", help="comma-separated images (OR)")
    p.add_argument("--approach", help="comma-separated approaches (OR)")
    p.add_argument("--kind", help="comma-separated kinds (OR)")
    p.add_argument("--since", type=lambda s: _date_bound(s, False), help="YYYY, YYYY-MM or YYYY-MM-DD (inclusive)")
    p.add_argument("--until", type=lambda s: _date_bound(s, True), help="YYYY, YYYY-MM or YYYY-MM-DD (inclusive)")
    p.add_argument("--text", action="append", default=[], help="case-insensitive text; repeat for AND")
    p.add_argument("--last", type=int, metavar="N", help="keep only the last N matches (the most recent)")
    p.add_argument("--list", action="store_true", help="list matches: lines, date, title, keys (and first --text hit)")
    p.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES,
                   help=f"print full entries only up to this many lines in total, else list (default {DEFAULT_MAX_LINES})")
    p.add_argument("--at", type=int, metavar="LINE", help="print the entry that contains this line")
    p.add_argument("--tags", action="store_true", help="the vocabulary with how often each value is used")
    p.add_argument("--check", action="store_true", help="validate headings, dates, keys and coverage")
    args = p.parse_args(argv)
    out = sys.stdout

    entries, orphans, _ = parse(args.file)

    if args.check:
        return cmd_check(entries, orphans, out)
    if args.tags:
        cmd_tags(entries, out)
        return 0
    if args.at is not None:
        hit = [e for e in entries if e.line <= args.at <= e.end]
        if not hit:
            out.write(f"line {args.at} is in no entry\n")
            return 1
        out.write("\n".join(hit[0].lines) + "\n")
        return 0

    filters = {name: _split_values(name, getattr(args, name))
               for name in ("source", "approach", "kind") if getattr(args, name)}
    found = [e for e in entries if matches(e, args, filters)]
    if args.last is not None:
        found = found[-args.last:] if args.last > 0 else []
    if not found:
        out.write("no matching entries\n")
        return 1

    total = sum(len(e.lines) for e in found)
    if args.list or total > args.max_lines:
        if not args.list:
            out.write(f"{len(found)} matching entries, {total} lines (> --max-lines {args.max_lines}); "
                      f"listing them. Narrow the search, use --last N, or read one with --at LINE.\n")
        print_list(found, args.text, out)
    else:
        out.write("\n\n".join("\n".join(e.lines).rstrip() for e in found) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
