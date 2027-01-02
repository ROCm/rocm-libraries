# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Fixtures of the planner and parameter-space tests, and what each test needs to run.

This file imports nothing of the generator, so the directory collects without rocisa. A test
module that imports the generator is then one skipped test, and a fixture that needs it skips
its test. ``prerequisites`` derives the ``generator`` and ``shipped_logic`` markers from those
skips.
"""

from copy import deepcopy
from pathlib import Path

import pytest

from .. import automatic
from . import prerequisites

HERE = Path(__file__).parent
# Test modules that import generator code at module level. Each is one skipped test without
# rocisa, and its tests carry ``generator``. A module that is not named here runs without it.
GENERATOR = {
    "test_generator",
    "test_legality",
    "test_planner",
    "test_public_names",
    "test_space_activate",
    "test_space_catalog",
    "test_space_cli",
    "test_space_config",
    "test_space_evidence",
    "test_space_gates",
    "test_space_oracle",
    "test_space_query",
    "test_structure",
}
# Cases that need less than the other cases of their test.
SPARED = {
    "test_space_query.py::test_the_indexed_support_equals_the_reference_scan[fixture]": {
        "shipped_logic"
    },
}


def requires_generator():
    """Skip the test or module that asks, unless a built rocisa is installed."""
    if not prerequisites.generator_available():
        pytest.skip("requires the TensileLite rocisa module")


class GeneratorModule(prerequisites.Module):
    """A test module that imports the generator."""

    def before_import(self):
        requires_generator()


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.parent != HERE:
        return None
    kind = GeneratorModule if module_path.stem in GENERATOR else prerequisites.Module
    return kind.from_parent(parent, path=module_path)


def pytest_configure(config):
    prerequisites.register(config)


def pytest_collection_modifyitems(items):
    prerequisites.mark(items, HERE, SPARED)
    for item in items:
        if isinstance(item.getparent(pytest.Module), GeneratorModule):
            item.add_marker("generator")


def pytest_collection_finish(session):
    prerequisites.require_groups(session.items)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport():
    outcome = yield
    prerequisites.require(outcome.get_result())


# What the resolver converts the CU count HIP reports with.
CU_CONVERSION = ("get_simds_per_cu", "OCCUPANCY_SIMDS")


@pytest.fixture
def origami_package():
    """Origami's Python package, whose grid selection resolves an automatic split."""
    package = automatic._origami()
    if package is None:
        pytest.skip("requires the origami Python package (rocm-origami)")
    if not all(hasattr(package.hardware_t, name) for name in CU_CONVERSION):
        pytest.skip("requires the origami Python package (rocm-origami) with simds_per_cu")
    return package


@pytest.fixture(scope="session")
def logic_file():
    return Path(__file__).with_name("fixtures") / "gfx942.yaml"


@pytest.fixture
def logic_data(logic_file, monkeypatch):
    """Allow one test to vary the input; LibraryIO normalizes each copy in place."""
    requires_generator()
    from ... import LibraryIO

    data = LibraryIO.read(str(logic_file), customizedLoader=True)
    monkeypatch.setattr(LibraryIO, "read", lambda *args, **kwargs: deepcopy(data))
    return data


@pytest.fixture
def auto_logic(logic_data):
    logic_data["LibraryType"] = "GridBased"
    for solution in logic_data["Solutions"]:
        solution.update(GlobalSplitU=-1, GlobalSplitUAlgorithm="MultipleBufferSingleKernel")
    logic_data["ExactLogic"] = [
        [[32, 8388608, 1, 10], [0, 1.0]],
        [[10, 32, 1, 8388608], [1, 1.0]],
        [[8388608, 10, 1, 32], [0, 1.0]],
    ]
    return logic_data


@pytest.fixture(scope="session")
def incumbents(logic_file):
    requires_generator()
    from .. import load_logic

    return load_logic(logic_file).solutions


@pytest.fixture(scope="session")
def grid(tmp_path_factory):
    """The largest shipped logic file, activated once in a fresh process and measured."""
    requires_generator()
    from .space_cases import GRID, measured_witnesses, shipped

    output = tmp_path_factory.mktemp("grid") / "space.json"
    return measured_witnesses(shipped(GRID), output)
