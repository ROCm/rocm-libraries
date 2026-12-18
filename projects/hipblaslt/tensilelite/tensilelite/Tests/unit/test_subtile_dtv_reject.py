# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which DirectToVgpr requests the subtile path accepts: only DirectToVgprA of pre-shuffled MXFP8 (see test_subtile_dtva_gate).

DirectToVgprB and every other operand are refused rather than accepted and ignored.
"""

import pytest

from subtile_mxfp8_odd_test_helpers import make_params
from test_subtile_dtl_normalised import _bf16
from test_subtile_dtva_gate import _DTVB, _MXFP8, dtvaParams
from test_swizzle_dtv_gfx942 import _derive as _deriveGfx942, _gp_gfx942  # noqa: F401
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_ANY_SUBTILE_REASON = "UseSubtileImpl=1 DirectToVgpr"


def _swizzledMxfp8(gfx950_iim, assembler, capsys, **over):
    capsys.readouterr()
    sol = Solution(dtvaParams(gfx950_iim, **over), False, True, False, assembler, gfx950_iim)
    return sol, capsys.readouterr().out


def test_mxfp8_subtile_rejects_direct_to_vgpr_b(gfx950_iim, assembler, capsys):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToVgprA=False, DirectToVgprB=True)
    assert sol["Valid"] is False
    assert _DTVB in out


def test_mxfp8_subtile_rejects_direct_to_vgpr_a_and_b(gfx950_iim, assembler, capsys):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToVgprB=True)
    assert sol["Valid"] is False
    assert _DTVB in out


@pytest.mark.parametrize("dtl", [0, 1])
def test_swizzled_mxfp8_direct_to_vgpr_a_is_accepted_for_every_direct_to_lds_request(
        gfx950_iim, assembler, capsys, dtl):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToLds=dtl)
    assert sol["Valid"], out
    assert sol["DirectToVgprA"] is True
    assert not sol["DirectToLdsA"]
    assert sol["DirectToLdsB"] and sol["DirectToLdsMXSA"] and sol["DirectToLdsMXSB"]


def test_swizzled_mxfp8_without_direct_to_vgpr_is_valid(gfx950_iim, assembler, capsys):
    sol, out = _swizzledMxfp8(gfx950_iim, assembler, capsys, DirectToVgprA=False)
    assert sol["Valid"], out
    assert _ANY_SUBTILE_REASON not in out


def test_unswizzled_mxfp8_direct_to_vgpr_a_is_rejected(gfx950_iim, assembler, capsys):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 2, 2, 2, 1], 256, PrefetchGlobalRead=1,
                         PrefetchLocalRead=1, AssertSummationElementMultiple=256, DirectToVgprA=True)
    capsys.readouterr()
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol["Valid"] is False
    assert "DirectToVgprA requires SwizzleTensorA" in capsys.readouterr().out


def test_bf16_subtile_direct_to_vgpr_a_is_rejected_as_non_mxfp8(gfx950_iim, assembler, capsys):
    sol = _bf16(gfx950_iim, assembler, 1, True, DirectToVgprA=True)
    assert sol["Valid"] is False
    assert _MXFP8 in capsys.readouterr().out


def test_bf16_subtile_rejects_direct_to_vgpr_b(gfx950_iim, assembler, capsys):
    sol = _bf16(gfx950_iim, assembler, 1, True, DirectToVgprB=True)
    assert sol["Valid"] is False
    assert _DTVB in capsys.readouterr().out


def test_bf16_subtile_without_direct_to_vgpr_is_valid(gfx950_iim, assembler):
    assert _bf16(gfx950_iim, assembler, 1, True)["Valid"]


def test_non_subtile_direct_to_vgpr_is_unchanged(_gp_gfx942, gfx942_iim, assembler, capsys):
    sol = _deriveGfx942(gfx942_iim, assembler)
    out = capsys.readouterr().out
    assert sol["DirectToVgprA"]
    assert sol["Valid"], out
    assert _ANY_SUBTILE_REASON not in out
