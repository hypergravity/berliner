"""Sphinx configuration for berliner documentation."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Notebook kernels launched by myst-nb must also see the src-layout package
# when the documentation is built directly from a checkout.
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = (
    str(SRC)
    if not _existing_pythonpath
    else str(SRC) + os.pathsep + _existing_pythonpath
)

_version_match = re.search(
    r'^__version__\s*=\s*"([^"]+)"',
    (SRC / "berliner" / "__init__.py").read_text(encoding="utf-8"),
    re.MULTILINE,
)
release = _version_match.group(1) if _version_match else "0.0.0"
version = release

project = "berliner"
author = "Bo Zhang"
copyright = "2026, Bo Zhang"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
]

source_suffix = {
    ".md": "myst-nb",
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

# Tutorials are executable MyST Markdown notebooks. Outputs are cached inside
# the build directory and are not committed to the repository.
nb_execution_mode = "cache"
nb_execution_in_temp = False
nb_execution_timeout = 120

html_theme = "sphinx_rtd_theme"
html_title = "berliner"
html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": False,
    "sticky_navigation": True,
    "prev_next_buttons_location": "bottom",
    "style_external_links": True,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autosummary_generate = True
add_module_names = False
nitpicky = False

# Keep documentation builds deterministic in local and CI environments.
suppress_warnings = ["myst.xref_missing"]
