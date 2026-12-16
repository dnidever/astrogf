"""Sphinx configuration for the astrogf documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "astrogf"
author = "David Nidever"
copyright = "2026, David Nidever"
try:
    from astrogf import __version__ as release
except Exception:                                   # noqa: BLE001
    release = "0.1.0"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# synspec (the synple-derived package) is not on PyPI and needs a compiled binary: mock it for autodoc
autodoc_mock_imports = ["synspec"]
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": False}
autosummary_generate = False

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_custom_sections = ["Usage", "Outputs"]

templates_path = []
exclude_patterns = ["_build"]
nitpicky = False

try:
    import sphinx_rtd_theme  # noqa: F401
    html_theme = "sphinx_rtd_theme"
except ImportError:
    html_theme = "alabaster"
html_title = "astrogf " + release
