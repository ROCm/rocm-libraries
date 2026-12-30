# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Subtile kernels keep two LDS buffers whatever DtlPlusLdsBuf asks for (gfx950 MXFP8 TN).

The subtile schedule toggles between two LDS buffers for PGR 0, 1 and 2, so DtlPlusLdsBuf (a spare buffer)
must not apply.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import solve as _solve

pytestmark = pytest.mark.unit

_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]


def _subtile(gfx950_iim, assembler, pgr, dtl):
    return _solve(gfx950_iim, assembler, _MT32X32, 256, pgr, PrefetchLocalRead=1,
                  WorkGroup=[16, 4, 1], LocalReadVectorWidth=16, DtlPlusLdsBuf=dtl)


@pytest.mark.parametrize("dtl", [-1, 0, 1])
@pytest.mark.parametrize("pgr", [1, 2])
def test_the_lds_buffer_count_is_two(gfx950_iim, assembler, pgr, dtl):
    sol = _subtile(gfx950_iim, assembler, pgr, dtl)
    assert sol["Valid"]
    assert sol["DtlPlusLdsBuf"] == 0
    assert sol["NumLdsBlk"] == 2


def test_a_forced_spare_buffer_changes_neither_the_kernel_nor_the_lds_size(gfx950_iim, assembler):
    plain = _subtile(gfx950_iim, assembler, 2, 0)
    forced = _subtile(gfx950_iim, assembler, 2, 1)
    assert str(forced) == str(plain)
    assert forced["LdsNumBytes"] == plain["LdsNumBytes"]
