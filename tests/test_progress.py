"""Progress bars never wrap: a line wider than the window prints a new line at every refresh (user, 2026-12-22)."""
import io
import re

import pytest

from spased.utils import progress


@pytest.mark.parametrize("total", [None, 5000])
@pytest.mark.parametrize("columns", [40, 80, 200])
def test_every_refresh_fits_the_window(monkeypatch, columns, total):
    monkeypatch.setattr(progress, "_columns", lambda: columns)
    out = io.StringIO()
    bar = progress._OneLine(total=total, desc="a long description of what is running " * 2, file=out, mininterval=0, unit=" calls")
    for i in range(50):
        bar.set_postfix_str(f"something {i} more to say about this run, at length", refresh=False)
        bar.update(100)
    bar.close()
    lines = [x for x in re.split(r"[\r\n]", out.getvalue()) if x.strip()]
    assert len(lines) > 10 and max(map(len, lines)) < columns
    assert out.getvalue().count("\n") == 1                         # only the one that ends the bar
