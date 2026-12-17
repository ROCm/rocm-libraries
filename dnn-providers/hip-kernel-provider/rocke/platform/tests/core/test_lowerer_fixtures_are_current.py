# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The expected-value files the C++ core tests include are Python's output.

``lds_pool_expected.inc`` and ``workgroup_size_expected.inc`` are written by
``gen_lowerer_fixtures.py`` from the Python lowerer. This test regenerates them
and fails when a checked-in file differs, so a change to Python's lowering shows
up as a stale fixture (refresh with the script and review the diff) rather than
as a C++ test that keeps checking yesterday's text.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent


def _generator():
    spec = importlib.util.spec_from_file_location(
        "gen_lowerer_fixtures", _HERE / "gen_lowerer_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.files()


_FILES = _generator()


@pytest.mark.parametrize("path", sorted(_FILES), ids=lambda p: p.name)
def test_fixture_is_what_python_produces(path):
    assert (
        path.read_text(encoding="utf-8") == _FILES[path]
    ), f"{path.name} is stale: run gen_lowerer_fixtures.py and review the diff"
