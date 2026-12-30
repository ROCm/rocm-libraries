# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PrefetchAcrossPersistent is rejected for every UseSubtileImpl kernel (gfx950).

A work-group that runs a second tile miscompares with an odd DepthU count or a K tail. The root cause is not
pinned down; the next-tile prefetch has no checkpoint/restore of the tail loop's state.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_MT32X32 = [16, 16, 128, 1, 1, 2, 2, 1, 1]
_REASON = "UseSubtileImpl=1 PrefetchAcrossPersistent is not supported"
_NO_MX = {"MXBlockA": 0, "MXBlockB": 0}
_MX_1D = {"MXBlockA": 32, "MXBlockB": 32}
_MX_2D = {"MXBlockA": [32, 32], "MXBlockB": 32}


def _solve(gfx950_iim, assembler, scale, pap):
    params = make_params(gfx950_iim, _MT32X32, 512, 2, PrefetchAcrossPersistent=pap,
                         TileProcessingStrategy="StreamK", GlobalSplitU=0, StreamK=3)
    params["ProblemType"] = dict(params["ProblemType"], **scale)
    return Solution(params, False, True, False, assembler, gfx950_iim)


@pytest.mark.parametrize("scale", [_NO_MX, _MX_1D, _MX_2D], ids=["no_mx", "mx_1d", "mx_2d_a"])
def test_subtile_pap_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys, scale):
    sol = _solve(gfx950_iim, assembler, scale, 1)
    assert not sol["Valid"]
    assert _REASON in capsys.readouterr().out


@pytest.mark.parametrize("scale", [_NO_MX, _MX_1D, _MX_2D], ids=["no_mx", "mx_1d", "mx_2d_a"])
def test_subtile_without_pap_is_valid(gp_gfx950, gfx950_iim, assembler, capsys, scale):
    sol = _solve(gfx950_iim, assembler, scale, 0)
    assert sol["Valid"], capsys.readouterr().out
