import __future__
import sys
from pathlib import Path
from types import ModuleType

# The compiled module takes its signatures and docstrings from this file.
stub = Path(__file__).resolve().parent.parent / "python/admiral-stubs/__init__.pyi"
module = sys.modules["admiral"] = ModuleType("admiral")
flags = __future__.annotations.compiler_flag
exec(compile(stub.read_text(), stub, "exec", flags), module.__dict__)

project = "Admiral"
copyright = "2026, The Simons Foundation, Inc. and Marco Barbone"
author = "Marco Barbone"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
]
myst_enable_extensions = ["deflist", "dollarmath"]
myst_heading_anchors = 3
autodoc_typehints = "none"
default_role = "autolink"

exclude_patterns = ["_build"]

highlight_language = "bash"

html_theme = "furo"
html_theme_options = {
    "source_repository": "https://github.com/DiamonDinoia/admiral/",
    "source_branch": "master",
    "source_directory": "docs/",
}
