# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Subtile kernels keep one LDS buffer count for the schedule and the buffer rotation (gfx950 MXFP8 TN).

The subtile schedule rotates through max(PGR, 2) LDS buffers, so DtlPlusLdsBuf (a spare buffer) must not apply.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, solve as _solve

pytestmark = pytest.mark.unit

_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_ROTATION_MARKER = "sgprLdsWritePhaseA"


def _subtile(gfx950_iim, assembler, pgr, dtl):
    return _solve(gfx950_iim, assembler, _MT32X32, 256, PrefetchLocalRead=1, PrefetchGlobalRead=pgr,
                  WorkGroup=[16, 4, 1], LocalReadVectorWidth=16, DtlPlusLdsBuf=dtl)


@pytest.mark.parametrize("dtl", [-1, 0, 1])
@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_the_lds_buffer_count_is_the_scheduler_count(gfx950_iim, assembler, pgr, dtl):
    sol = _subtile(gfx950_iim, assembler, pgr, dtl)
    assert sol["Valid"]
    assert sol["DtlPlusLdsBuf"] == 0
    assert sol["NumLdsBlk"] == max(pgr, 2)


def test_a_forced_spare_buffer_changes_neither_the_kernel_nor_the_rotation(gfx950_iim, assembler):
    plain = _subtile(gfx950_iim, assembler, 2, 0)
    forced = _subtile(gfx950_iim, assembler, 2, 1)
    assert str(forced) == str(plain)
    assert forced["LdsNumBytes"] == plain["LdsNumBytes"]
    assert _ROTATION_MARKER not in emit_solution(assembler, forced)
