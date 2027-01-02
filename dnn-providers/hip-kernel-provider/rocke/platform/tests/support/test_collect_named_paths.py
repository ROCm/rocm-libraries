# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocke.tests.collect_named_paths collects only the test files the command
line names, or that sit below a directory it names: the run collects the same
tests, and pytest makes no module collector for any other test file of their
package. A --pyargs run, which names modules, is left to pytest.

Each case runs pytest over a small package it writes, whose conftest logs the
module collectors pytest makes (``pytest_pycollect_makemodule``).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from rocke.tests import ci_shard
from rocke.tests.collect_named_paths import PLUGIN_NAME
from rocke.tests.subprocess_launcher import rocke_subprocess_env

_CHILD_TIMEOUT_SECONDS = 60
_CONFTEST = """
    from pathlib import Path

    import pytest

    @pytest.hookimpl(wrapper=True)
    def pytest_pycollect_makemodule(module_path, parent):
        with (Path(__file__).parent / "modules.txt").open("a") as log:
            log.write(f"{module_path.name}\\n")
        return (yield)
"""


def _write_package(root: Path) -> Path:
    """A package of four test files, one of them in a sub-package, each with
    two tests, and the conftest that logs module collectors."""
    package = root / "package"
    (package / "sub").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "sub" / "__init__.py").write_text("")
    (package / "conftest.py").write_text(textwrap.dedent(_CONFTEST))
    for path in ("test_a.py", "test_b.py", "test_c.py", "sub/test_d.py"):
        (package / path).write_text(
            "def test_x():\n    pass\n\ndef test_y():\n    pass\n"
        )
    return package


def _collect(root: Path, *arguments: str, plugin: bool) -> tuple[list[str], list[str]]:
    """The node ids a --collect-only run over ``arguments`` reports, and the
    test files pytest made a module collector for."""
    log = root / "package" / "modules.txt"
    log.unlink(missing_ok=True)
    environment = rocke_subprocess_env()
    for name in ci_shard.CHILD_ENV_EXCLUDED:
        environment.pop(name, None)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"]
    if plugin:
        command += ["-p", PLUGIN_NAME]
    result = subprocess.run(
        [*command, "--collect-only", *arguments],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=_CHILD_TIMEOUT_SECONDS,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    collected = sorted(line for line in result.stdout.splitlines() if "::" in line)
    modules = sorted(set(log.read_text().split())) if log.exists() else []
    return collected, modules


def test_only_the_named_files_get_module_collectors(tmp_path):
    _write_package(tmp_path)
    arguments = ("package/test_a.py", "package/test_c.py::test_y")
    without, every_module = _collect(tmp_path, *arguments, plugin=False)
    named, modules = _collect(tmp_path, *arguments, plugin=True)
    assert (
        named
        == without
        == [
            "package/test_a.py::test_x",
            "package/test_a.py::test_y",
            "package/test_c.py::test_y",
        ]
    )
    # pytest alone made a collector for the files nobody named, too.
    assert "test_b.py" in every_module
    assert modules == ["test_a.py", "test_c.py"]


def test_a_named_directory_keeps_every_file_below_it(tmp_path):
    _write_package(tmp_path)
    arguments = ("package/test_b.py", "package/sub")
    without, _ = _collect(tmp_path, *arguments, plugin=False)
    named, modules = _collect(tmp_path, *arguments, plugin=True)
    assert (
        named
        == without
        == [
            "package/sub/test_d.py::test_x",
            "package/sub/test_d.py::test_y",
            "package/test_b.py::test_x",
            "package/test_b.py::test_y",
        ]
    )
    assert modules == ["test_b.py", "test_d.py"]


def test_a_run_that_names_no_path_keeps_what_pytest_collects_by_default(tmp_path):
    _write_package(tmp_path)
    without, _ = _collect(tmp_path, plugin=False)
    named, modules = _collect(tmp_path, plugin=True)
    assert named == without and len(named) == 8
    assert modules == ["test_a.py", "test_b.py", "test_c.py", "test_d.py"]
    # From pytest's testpaths when the run starts at the root directory.
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = package/sub\n")
    without, _ = _collect(tmp_path, plugin=False)
    named, modules = _collect(tmp_path, plugin=True)
    assert (
        named
        == without
        == [
            "package/sub/test_d.py::test_x",
            "package/sub/test_d.py::test_y",
        ]
    )
    assert modules == ["test_d.py"]


def test_a_pyargs_run_collects_what_pytest_collects(tmp_path):
    """Read as a path, the dotted name of a sub-package names no file or
    directory, so every test file below it would be ignored."""
    _write_package(tmp_path)
    arguments = ("--pyargs", "package.sub")
    without, _ = _collect(tmp_path, *arguments, plugin=False)
    named, _ = _collect(tmp_path, *arguments, plugin=True)
    assert (
        named
        == without
        == ["package/sub/test_d.py::test_x", "package/sub/test_d.py::test_y"]
    )
