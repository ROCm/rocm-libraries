# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sphinx configuration of the generated Kintsugi reference.

``generate.py`` writes the pages under ``generated/`` in the source directory when a build
starts, so no generated page is committed. ``../api-reference.md`` has the build command.
"""

import importlib.util
import sys
from pathlib import Path


def _load(path):
    """Load a module from its file, without adding its directory to the import path."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate = _load(Path(__file__).resolve().with_name("generate.py"))
# The directories the two packages are imported from, as scripts/test-env.sh lists them.
sys.path[:0] = [str(generate.HIPBLASLT / "utilities"), str(generate.HIPBLASLT / "tensilelite")]

project = "Kintsugi reference"
author = "Advanced Micro Devices, Inc."
copyright = "Advanced Micro Devices, Inc., or its affiliates"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary"]
exclude_patterns = ["_build"]
# Sphinx reads both paths relative to this directory and copies the files into _static.
html_logo = "../media/logo/kintsugi-logo.svg"
html_favicon = "../media/logo/favicon.ico"
# Help texts and docstrings name options such as --json, which must keep both hyphens.
smartquotes = False

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
    "no-value": True,
}
autodoc_mock_imports = generate.mocked_imports()
# The module pages are written by generate.py, not from autosummary's templates.
autosummary_generate = False


def write_pages(app):
    """Write the generated pages into the source directory before Sphinx reads it.

    The modules are imported under the mocks that autodoc uses, so the planner's modules
    and its parser are read without the generator. A module that still cannot be imported
    stops the build, because its page would be empty.
    """
    from sphinx.ext.autodoc.mock import mock

    with mock(app.config.autodoc_mock_imports):
        generate.write(Path(app.srcdir) / "generated")


def setup(app):
    app.connect("builder-inited", write_pages)
