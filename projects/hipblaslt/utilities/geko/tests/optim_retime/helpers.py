# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared fixture data and helpers for the re-timing tests."""

from __future__ import annotations

from pathlib import Path

import geko.library as library

FIXTURE = Path(__file__).parents[1] / "test_data" / "retime_subtile_winner_1001.yaml"
DEFAULT_PAIR = ("DataParallel", 1)


def load_fixture() -> library.Library:
    """The real GA output the tests start from: one generated subtile winner for one size."""
    return library.load_library(FIXTURE)


def read_key(solution: dict, lib: library.Library, key: str):
    """A solution value, falling back to the library default the way TensileLite writes logic."""
    return solution.get(key, lib.default_solution[key])
