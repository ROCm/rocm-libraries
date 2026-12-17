# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The translator prelude and the library twins' shared headers stay identical."""

from __future__ import annotations

import pytest
from trtest import ROCKE, TR

COMMON = ROCKE / "library" / "cpp" / "instances" / "common"
PRELUDE = TR / "tr" / "prelude"


@pytest.mark.parametrize("header", ["rocke_py.hpp", "rocke_py_adapters.hpp"])
def test_prelude_equals_library_copy(header):
    """The library header names itself the single home of these helpers and says
    the prelude carries a byte-identical copy, updated together with it."""
    assert (PRELUDE / header).read_bytes() == (
        COMMON / header
    ).read_bytes(), (
        f"{header}: update tr/prelude and library/cpp/instances/common together"
    )
