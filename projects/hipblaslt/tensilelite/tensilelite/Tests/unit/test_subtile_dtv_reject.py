# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA/B is rejected on the subtile path, which always stages A and B through LDS.

The request used to be accepted and silently ignored, and the LDS accounting sized the operand at 0 bytes.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params
from test_subtile_dtl_normalised import _bf16
from test_swizzle_dtv_gfx942 import _derive as _deriveGfx942, _gp_gfx942  # noqa: F401
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_MXFP8_MI = [16, 16, 128, 1, 1, 2, 2, 2, 2]
_REASON = "not implemented on the subtile path"


def _swizzledMxfp8(gfx950_iim, assembler, capsys, **over):
    params = make_params(gfx950_iim, _MXFP8_MI, 256, PrefetchLocalRead=1, GlobalReadVectorWidthA=16,
                         LocalReadVectorWidth=32, **over)
    params["ProblemType"]["SwizzleTensorA"] = True
    capsys.readouterr()
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


@pytest.mark.parametrize("tc", ["A", "B"])
def test_mxfp8_subtile_rejects_direct_to_vgpr(gfx950_iim, assembler, capsys, tc):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, **{"DirectToVgpr" + tc: True})
    assert sol["Valid"] is False
    assert "DirectToVgpr%s is %s" % (tc, _REASON) in out


@pytest.mark.parametrize("dtl", [0, 1])
def test_swizzled_mxfp8_direct_to_vgpr_a_is_rejected_for_every_direct_to_lds_request(
        gfx950_iim, assembler, capsys, dtl):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToVgprA=True, DirectToLds=dtl)
    assert sol["Valid"] is False
    assert _REASON in out


def test_swizzled_mxfp8_without_direct_to_vgpr_is_valid(gfx950_iim, assembler, capsys):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToVgprA=False)
    assert sol["Valid"], out
    assert _REASON not in out


@pytest.mark.parametrize("tc", ["A", "B"])
def test_bf16_subtile_rejects_direct_to_vgpr(gfx950_iim, assembler, capsys, tc):
    sol = _bf16(gfx950_iim, assembler, 1, True, **{"DirectToVgpr" + tc: True})
    assert sol["Valid"] is False
    assert _REASON in capsys.readouterr().out


def test_bf16_subtile_without_direct_to_vgpr_is_valid(gfx950_iim, assembler):
    assert _bf16(gfx950_iim, assembler, 1, True)["Valid"]


def test_non_subtile_direct_to_vgpr_is_unchanged(_gp_gfx942, gfx942_iim, assembler, capsys):
    sol = _deriveGfx942(gfx942_iim, assembler)
    out = capsys.readouterr().out
    assert sol["DirectToVgprA"]
    assert sol["Valid"], out
    assert _REASON not in out
