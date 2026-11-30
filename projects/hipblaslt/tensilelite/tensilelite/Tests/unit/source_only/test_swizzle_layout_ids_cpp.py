# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The Python swizzle layout IDs and the near-die kernel argument match the C++ headers.

Reads the TensileLite headers from the source tree, which the installed test
artifact does not stage.
"""

import re
from pathlib import Path

import pytest

from tensilelite.SolutionStructs.Problem import SWIZZLE_LAYOUT_IDS

pytestmark = pytest.mark.unit

_INCLUDE = Path(__file__).resolve().parents[4] / "include" / "Tensile"


def test_swizzle_layout_ids_match_cpp():
    header = (_INCLUDE / "SwizzleLayout.hpp").read_text(encoding="utf-8")
    entries = re.findall(r"^\s*(\w+)\s*=\s*(\d+),", header, re.M)
    assert {name: int(value) for name, value in entries} == SWIZZLE_LAYOUT_IDS


def test_aid_placement_bit_is_a_custom_arg_semantic():
    header = (_INCLUDE / "CustomArgSemantic.hpp").read_text(encoding="utf-8")
    assert "X_MACRO(AIDPlacementBit)" in header
