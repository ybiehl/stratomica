# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from datetime import date

# autodoc imports the packages. Normally they come from the installed
# ``stratomica`` distribution (``pip install .`` from the repository root).
# As a fallback for a bare checkout, the repository's ``src`` folder is put
# on the path.
_REPO_SOURCE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if os.path.isdir(_REPO_SOURCE):
    sys.path.append(_REPO_SOURCE)

# -- Project information -----------------------------------------------------

project = "Stratomica"
author = "Yannick Biehl, Alejandro Cisterna-Garcia, Albert Belenguer Llorens"
copyright = f"{date.today().year}, {author}"

# Single source of truth for the version: read it from the installed metadata,
# falling back to the pyproject value when the package is not installed.
try:
    from importlib.metadata import version as _pkg_version

    release = _pkg_version("stratomica")
except Exception:
    release = "0.1.0"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "myst_parser",
    "sphinx_copybutton",
]

# Markdown (.md, via MyST) and reStructuredText (.rst) are both accepted.
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

templates_path = ["_templates"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md"]

# -- napoleon (docstring style) ----------------------------------------------
# Both Google- and NumPy-style docstrings are accepted.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True

# -- autodoc / autosummary ---------------------------------------------------
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}

# The library is installed in the build environment (see requirements.txt),
# so torch and numba are importable. Uncomment to build without them:
# autodoc_mock_imports = ["torch", "numba"]

# -- intersphinx -------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

# -- HTML output -------------------------------------------------------------
# furo: light/dark aware, with brand colors set via CSS variables.
html_theme = "furo"
html_static_path = ["_static"]
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#1874CD",
        "color-brand-content": "#1258A0",
    },
    "dark_css_variables": {
        "color-brand-primary": "#5AA9E6",
        "color-brand-content": "#8CC5F0",
    },
}

# Copy buttons on code blocks; strip prompts so pasted commands run as-is.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
