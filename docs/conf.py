# Configuration file for the spaSED documentation portal.
# Built with Sphinx + sphinx_rtd_theme.
#
# The API summary is written with explicit ``py:`` directives rather than
# autodoc, so building the documentation does not need JAX, blackjax or the
# emulator to be importable.

import os
import sys

# Expose the package in case autodoc is used somewhere in the future.
sys.path.insert(0, os.path.abspath(".."))

project = "spaSED"
author = "spaSED developers"
copyright = "2026, spaSED developers"
release = "0.1"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosummary",
]

autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Theme: "book" (sphinx-book-theme, light sidebar), "book_plum" (the same with a
# dark plum sidebar) or "rtd" (sphinx_rtd_theme), chosen with SPASED_DOCS_THEME
# while we compare them. The palette is in _static/css/.
DOCS_THEME = os.environ.get("SPASED_DOCS_THEME", "book")

html_static_path = ["_static"]
html_title = "spaSED"
html_short_title = "spaSED"

if DOCS_THEME in ("book", "book_plum"):
    html_theme = "sphinx_book_theme"
    html_css_files = ["css/spased_book.css"]
    if DOCS_THEME == "book_plum":
        html_css_files.append("css/spased_book_plum_sidebar.css")
    html_context = {"default_mode": "light"}
    html_theme_options = {
        "pygments_light_style": "lovelace",
        "pygments_dark_style": "github-dark",
        "show_toc_level": 2,
        "navigation_with_keys": False,
        "home_page_in_toc": False,
        "show_navbar_depth": 1,
        "max_navbar_depth": 5,
        "collapse_navbar": False,
    }
else:
    html_theme = "sphinx_rtd_theme"
    html_css_files = ["css/spased_rtd.css"]
    pygments_style = "lovelace"
    html_theme_options = {
        "collapse_navigation": False,
        "navigation_depth": 6,
        "prev_next_buttons_location": "both",
        "titles_only": True,
    }

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "sedpy": ("https://sedpy.readthedocs.io/en/latest/", None),
    "prospector": ("https://prospect.readthedocs.io/en/latest/", None),
}

# Paper links: every page can cite `Calzetti et al. (2000)`_ (see reference_links.py).
sys.path.insert(0, os.path.abspath("."))
from reference_links import rst_targets  # noqa: E402

rst_epilog = "\n" + rst_targets() + "\n"

# Math
mathjax3_config = {
    "tex": {"macros": {"bm": ["{\\boldsymbol{#1}}", 1]}},
}

# Default role for inline single-backtick spans.
default_role = "py:obj"
