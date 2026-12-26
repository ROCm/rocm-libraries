# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP6 subtile kernels reject an operand whose global read has no
row partition.

The fp6 GR row partition lays out one, two or four waves per partition
(loadRatioGR 0.5, 1 or 2); a solution needing more fails code generation.
"""

import pytest

from subtile_fp6_test_helpers import solve

pytestmark = pytest.mark.unit

_STA = {"SwizzleTensorA": True}


def test_load_ratio_without_row_partition_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    # MT256x64 in 8x1 waves: canonical B's 4 tiles over 8 waves take a load
    # ratio of 4.
    sol = solve(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 4, 8, 1], 256, _STA)
    assert not sol.get("Valid")
    assert "fp6 tensor B: loadRatioGR=4.0 has no GR row partition" in capsys.readouterr().out


def test_load_ratio_with_row_partition_accepted(gp_gfx950, gfx950_iim, assembler):
    # MT128x64 in 4x1 waves: a load ratio of 2.
    assert solve(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 4, 4, 1], 256, _STA).get("Valid")
