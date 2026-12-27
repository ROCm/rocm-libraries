# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP6 subtile kernels reject LocalSplitU > 1.

Each LocalSplitU group's K offset and LDS write base assume the 1-byte load
footprint and the whole wave id, which fp6 does not satisfy, so a split kernel
would compute wrong results.
"""

import pytest

from subtile_fp6_test_helpers import solve

pytestmark = pytest.mark.unit

_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]


@pytest.mark.parametrize("problem", [
    {},                                                                   # E2M3
    {"DataType": "B6", "MacDataTypeA": "F6", "MacDataTypeB": "B6"},       # E2M3 A x E3M2 B
])
@pytest.mark.parametrize("depth_u", [256, 512])
def test_local_split_u_rejected(gp_gfx950, gfx950_iim, assembler, capsys, problem, depth_u):
    single = solve(gfx950_iim, assembler, _MT64x64, depth_u, problem)
    assert single.get("Valid")
    split = solve(gfx950_iim, assembler, _MT64x64, depth_u, problem, WorkGroup=[16, 16, 2])
    assert split["LocalSplitU"] == 2
    assert not split.get("Valid")
