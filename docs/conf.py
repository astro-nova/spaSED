# Configuration file for the Prospector 2D documentation portal.
# Built with Sphinx + sphinx_rtd_theme.
#
# The API summary is written with explicit ``py:`` directives rather than
# autodoc, so building the documentation does not need JAX, blackjax or the
# emulator to be importable.

import os
import sys

# Expose the package in case autodoc is used somewhere in the future.
sys.path.insert(0, os.path.abspath(os.path.join("..", "prospector2D")))

project = "Prospector 2D"
author = "Prospector 2D developers"
copyright = "2026, Prospector 2D developers"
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

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = "Prospector 2D"
html_short_title = "Prospector 2D"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
    "prev_next_buttons_location": "both",
    "titles_only": False,
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "sedpy": ("https://sedpy.readthedocs.io/en/latest/", None),
    "prospector": ("https://prospect.readthedocs.io/en/latest/", None),
}

# Math
mathjax3_config = {
    "tex": {"macros": {"bm": ["{\\boldsymbol{#1}}", 1]}},
}

# Default role for inline single-backtick spans.
default_role = "py:obj"
