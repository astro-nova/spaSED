"""Progress bars that stay on one line.

``tqdm`` shortens a bar to the window only when its total is known and its text is short; a longer line wraps, and every
refresh then prints a new line. Import ``tqdm`` from here instead of from ``tqdm.auto``: the same bar, cut to one column
less than the window (some terminals wrap a line that fills them exactly). Notebook bars are unchanged.
"""

import shutil
import sys

from tqdm.auto import tqdm as _tqdm
from tqdm.utils import disp_trim

__all__ = ["tqdm"]

_IN_NOTEBOOK = "notebook" in _tqdm.__mro__[0].__module__ or any("notebook" in c.__module__ for c in _tqdm.__mro__)


def _columns():
    """The window's width; 80 when the output is not a terminal (a pipe into ``tee``, a log file)."""
    try:
        import os
        return os.get_terminal_size(sys.stderr.fileno()).columns or 80
    except (OSError, ValueError, AttributeError):
        return shutil.get_terminal_size((80, 24)).columns


class _OneLine(_tqdm):
    @staticmethod
    def format_meter(*args, ncols=None, **kwargs):
        width = max(_columns() - 1, 20)
        return disp_trim(_tqdm.format_meter(*args, ncols=width, **kwargs), width)


tqdm = _tqdm if _IN_NOTEBOOK else _OneLine
