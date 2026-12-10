# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Validation of mxfp8 subtile solutions (gfx950)."""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import make_params as _make_params

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# One scale load per wave and epoch: the validator sizes it with the scale
# period the kernel really has (DepthU, or 256 K only on the dual-period path).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mi,depth_u,valid", [
    ([16, 16, 128, 1, 1, 3, 1, 1, 1], 1024, False),   # 2 groups x 1024 bytes > 1024 loaded
    ([16, 16, 128, 1, 1, 1, 3, 1, 1], 1024, False),
    ([16, 16, 128, 1, 1, 5, 1, 1, 1], 512, False),    # 3 groups x 512 bytes
    ([16, 16, 128, 1, 1, 1, 5, 1, 1], 512, False),
    ([16, 16, 128, 1, 1, 6, 1, 1, 1], 512, False),    # the same for an even tile
    ([16, 16, 128, 1, 1, 2, 2, 1, 1], 1024, True),    # one group
    ([16, 16, 128, 1, 1, 9, 1, 1, 1], 128, False),    # 5 x 256
])
def test_scale_load_capacity_uses_the_real_scale_period(gp_gfx950, gfx950_iim, assembler, capsys, mi, depth_u, valid):
    params = _make_params(gfx950_iim, mi, depth_u)
    from tensilelite.SolutionStructs.Solution import Solution
    sol = Solution(params, True, True, False, assembler, gfx950_iim)
    out = capsys.readouterr().out
    assert bool(sol["Valid"]) == valid, out[-400:]
    if not valid:
        assert re.search(r"Unable to load MXS[AB] scales using one load per wave", out)
