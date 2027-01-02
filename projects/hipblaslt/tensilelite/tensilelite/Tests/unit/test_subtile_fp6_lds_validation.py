# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Validation sizes gfx950 MXFP6 subtile LDS by the subtile layout.

The non-subtile estimate fits these PGR0 tiles in LDS; the kernel writer's
layout does not, so validation has to reject them rather than leave them to
fail code generation.
"""

import pytest

from subtile_fp6_test_helpers import solve

pytestmark = pytest.mark.unit

_SWIZZLED_AB = {"SwizzleTensorA": True, "SwizzleTensorB": True}


@pytest.mark.parametrize("mi,depth_u,problem", [
    ([16, 16, 128, 1, 1, 4, 4, 2, 2], 512, {}),            # MT128x128, 2x2 waves
    ([16, 16, 128, 1, 1, 2, 8, 4, 1], 512, {}),            # MT128x128, 4x1 waves
    ([16, 16, 128, 1, 1, 6, 4, 2, 2], 512, {}),            # MT192x128
    ([16, 16, 128, 1, 1, 6, 6, 2, 2], 512, {}),            # MT192x192
    ([16, 16, 128, 1, 1, 6, 2, 1, 4], 512, {}),            # MT96x128, 1x4 waves
    ([16, 16, 128, 1, 1, 8, 8, 2, 2], 256, _SWIZZLED_AB),  # MT256x256 pre-shuffled
], ids=["MT128x128_2x2", "MT128x128_4x1", "MT192x128", "MT192x192", "MT96x128_1x4", "MT256x256_preshuffled"])
@pytest.mark.parametrize("plr", [0, 1])
def test_tiles_over_lds_are_rejected(gfx950_iim, assembler, mi, depth_u, problem, plr):
    sol = solve(gfx950_iim, assembler, mi, depth_u, problem, PrefetchGlobalRead=0, PrefetchLocalRead=plr)
    assert not sol.get("Valid")


def test_tile_within_lds_is_valid(gfx950_iim, assembler):
    sol = solve(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, PrefetchGlobalRead=0)
    assert sol.get("Valid")
