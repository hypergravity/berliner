"""Sphinx configuration for berliner documentation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

project = "berliner"
author = "Bo Zhang"
copyright = "2026, Bo Zhang"
release = "0.1.0"
version = "0.1"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Internationalization: English is the source language; translations live in
# docs/locales/<lang>/LC_MESSAGES/*.po and are managed with sphinx-intl.
language = "en"
locale_dirs = ["locales/"]
gettext_compact = False

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

html_theme = "furo"
html_title = "berliner"
html_static_path = []
html_show_sourcelink = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autosummary_generate = True
add_module_names = False
nitpicky = False

# Keep documentation builds deterministic in local and CI environments.
suppress_warnings = ["myst.xref_missing"]
