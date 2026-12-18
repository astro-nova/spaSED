"""scripts/history.py: parsing, search semantics, bounded output and --check. Standard library only."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("history_tool", ROOT / "scripts" / "history.py")
history = importlib.util.module_from_spec(_spec)
sys.modules["history_tool"] = history  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(history)

SAMPLE = """\
# History

Preamble text needs no entry.

## 1. Summary

### undated · 3.1 Geometry within a region (TNG galaxy)
keys: source=tng · approach=preconditioning,local-nuts · kind=summary

Coarse correction lowered the condition number.

## 2026-10-16: the pipeline

### 2026-10-16 · Library cleanup
keys: approach=pipeline · kind=code,decision

- [code] cleanup.
```
### not a heading inside a fence
```

### 2026-11-20..2026-11-22 · TNG NRPT first calls, OOM and patch probe T2
keys: source=tng · approach=nrpt,metric · kind=result

- [observed] OOM evaluating V; patch probe T2 ran. Freeze checked.

### 2026-12-18 · Mock galaxy v2, arms A and B
keys: source=mock-galaxy · approach=nrpt · kind=result,decision

- [observed] arms diverged after warmup round 2; freeze.
- [decision] stop explaining this galaxy.
"""


@pytest.fixture
def hist(tmp_path):
    p = tmp_path / "history.md"
    p.write_text(SAMPLE, encoding="utf-8")
    return p


def run(capsys, hist, *args):
    code = history.main(["--file", str(hist), *args])
    return code, capsys.readouterr().out


def test_parse_entries_dates_keys_and_fences(hist):
    entries, orphans, _ = history.parse(hist)
    assert [e.title for e in entries] == [
        "3.1 Geometry within a region (TNG galaxy)", "Library cleanup",
        "TNG NRPT first calls, OOM and patch probe T2", "Mock galaxy v2, arms A and B"]
    assert entries[0].start_date is None
    assert (entries[2].start_date, entries[2].end_date) == ("2026-11-20", "2026-11-22")
    assert entries[1].keys == {"approach": ["pipeline"], "kind": ["code", "decision"]}
    assert any("not a heading inside a fence" in t for t in entries[1].lines)
    assert orphans == [] and all(not e.problems for e in entries)


def test_and_across_keys_or_within(capsys, hist):
    _, out = run(capsys, hist, "--list", "--source", "tng,mock-galaxy", "--approach", "nrpt")
    assert "TNG NRPT first calls" in out and "Mock galaxy v2" in out and "Geometry" not in out
    _, out = run(capsys, hist, "--list", "--source", "tng", "--kind", "decision")
    assert out.strip() == "no matching entries"


def test_dates_text_and_last(capsys, hist):
    _, out = run(capsys, hist, "--list", "--since", "2026-11", "--until", "2026-11-21")
    assert "TNG NRPT first calls" in out and "Mock galaxy" not in out and "Geometry" not in out
    _, out = run(capsys, hist, "--list", "--text", "FREEZE", "--text", "oom")
    assert "TNG NRPT first calls" in out and "Mock galaxy" not in out
    assert "L25: - [observed] OOM" in out  # first body line hit by either term, with its line number
    _, out = run(capsys, hist, "--list", "--text", "freeze", "--last", "1")
    assert "Mock galaxy" in out and "TNG NRPT" not in out


def test_full_text_is_bounded(capsys, hist):
    _, out = run(capsys, hist, "--source", "mock-galaxy")
    assert "- [decision] stop explaining this galaxy." in out
    _, out = run(capsys, hist, "--approach", "nrpt", "--max-lines", "3")
    assert "listing them" in out and "stop explaining" not in out


def test_at_and_unknown_value(capsys, hist):
    _, out = run(capsys, hist, "--at", "29")
    assert out.startswith("### 2026-12-18 · Mock galaxy v2")
    with pytest.raises(SystemExit):
        history.main(["--file", str(hist), "--approach", "NRPT"])


def test_check_reports_problems(capsys, tmp_path):
    p = tmp_path / "bad.md"
    p.write_text(SAMPLE.replace("approach=pipeline · kind=code,decision", "approach=pipelines")
                 + "\n## 9. More\n\nloose text\n\n### 2026-13-40 · Bad date\nkeys: kind=result\n"
                 + "\n### Missing format\n", encoding="utf-8")
    code, out = run(capsys, p, "--check")
    assert code == 1
    assert "approach='pipelines' is not in the vocabulary" in out
    assert "missing required key 'kind'" in out
    assert "text under a '## ' section but in no entry" in out
    assert "invalid date '2026-13-40'" in out
    assert "no 'keys:' line" in out and "heading is not" in out
    code, out = run(capsys, tmp_path / "bad.md", "--tags")
    assert "pipelines" in out and "NOT IN VOCABULARY" in out
