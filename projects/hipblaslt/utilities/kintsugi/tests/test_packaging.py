# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compare ``pyproject.toml`` with the package tree, its imports and the CMake install rules.

Nothing is built here. The tests read the configured packages, data patterns, script and
requirements.
"""

import ast
import re
import sys
from pathlib import Path

from .. import cli
from .test_launcher import PACKAGE, install

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, where pytest itself depends on tomli
    import tomli as tomllib

PROJECT = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
SETUPTOOLS = PROJECT["tool"]["setuptools"]
# Found in this checkout, never on a package index.
CHECKOUT = {"kintsugi", "tensilelite", "rocisa"}
IMPORT_NAMES = {"pyyaml": "yaml"}
REQUIREMENT = re.compile(r"([A-Za-z0-9_.-]+)(?:\[([^\]]*)\])?")
# Standard from Python 3.11. Before that, this file alone imports it, guarded, and uses tomli.
BACKPORTED = {"tomllib"} - set(sys.stdlib_module_names)
# What docs/api-reference.md tells a reader to install for the build of the reference.
DOCUMENTATION = {"sphinx"}


def cmake_installed(prefix):
    """The files ``cmake --install`` copies from this directory, staged under ``prefix``."""
    install(prefix)
    root = prefix / "share" / "hipblaslt" / "kintsugi"
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def source(package):
    """The directory ``package-dir`` maps a listed package to."""
    top, *rest = package.split(".")
    return PACKAGE.joinpath(SETUPTOOLS["package-dir"][top], *rest)


def test_packages_and_data_patterns_select_what_cmake_installs(tmp_path):
    """Every listed package is a package directory, and together with the data patterns
    they name the files the CMake rule installs, at the same paths below ``kintsugi``."""
    packages = SETUPTOOLS["packages"]
    assert set(SETUPTOOLS["package-data"]) <= set(packages)
    selected = set()
    for package in packages:
        directory = source(package)
        assert (directory / "__init__.py").is_file(), package
        for pattern in ["*.py", *SETUPTOOLS["package-data"].get(package, [])]:
            selected.update(
                path.relative_to(source("kintsugi")).as_posix() for path in directory.glob(pattern)
            )
    assert selected == cmake_installed(tmp_path)


def test_the_script_is_the_launcher():
    assert PROJECT["project"]["scripts"] == {"hipblaslt-kintsugi": "kintsugi.cli:main"}
    assert callable(cli.main) and (PACKAGE / "hipblaslt-kintsugi").is_file()


def requirements(*extras):
    """The import names an install with the named extras provides.

    An extra that names this distribution with extras of its own includes those.
    """
    project = PROJECT["project"]
    listed = list(project["dependencies"])
    for extra in extras:
        listed += project["optional-dependencies"][extra]
    names = set()
    for requirement in listed:
        name, included = REQUIREMENT.match(requirement).groups()
        if name == project["name"]:
            names |= requirements(*re.findall(r"[^,\s]+", included or ""))
        else:
            names.add(IMPORT_NAMES.get(name.lower(), name.lower()))
    return names


def imported(paths):
    """Top-level modules the files import that are neither standard nor from this checkout."""
    found = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found.update(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                found.add(node.module.partition(".")[0])
    return found - CHECKOUT - set(sys.stdlib_module_names)


def test_every_import_is_a_stated_requirement():
    """NumPy and SciPy stay inside the zero-shot package, so the base install needs neither;
    the ``test`` extra, with ``browser`` for the page tests, covers what the tests import.
    The documentation tree is not part of the distribution. Its Python needs Sphinx alone."""
    zeroshot = PACKAGE / "advisor" / "zeroshot"
    tests = PACKAGE / "tests"
    docs = PACKAGE / "docs"
    here = Path(__file__).resolve()
    modules = [
        path
        for path in PACKAGE.rglob("*.py")
        if tests not in path.parents and docs not in path.parents
    ]
    base = [path for path in modules if zeroshot not in path.parents]
    assert imported(base) <= requirements()
    assert imported(modules) <= requirements("zeroshot")
    others = [path for path in tests.rglob("*.py") if path != here]
    assert imported(others) <= requirements("test", "browser")
    assert imported([here]) - BACKPORTED <= requirements("test")
    assert imported(docs.rglob("*.py")) <= DOCUMENTATION
