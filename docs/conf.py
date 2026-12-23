"""Configuration of the documentation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "crates/wgridrs-python/python"))

project = "wgrid-rs"
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
exclude_patterns = [".venv"]
html_theme = "furo"
html_title = "wgrid-rs"
html_show_copyright = False

myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3

# With this, building the documentation does not need Rust.
autodoc_mock_imports = ["wgridrs._core"]
autodoc_member_order = "bysource"
autodoc_typehints = "none"
default_role = "py:obj"
