# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re

import pytest

from test_segment_a_rotate_odd_emit import _emit_asm
from test_segment_rotate_auto import _gp_gfx1250, _params

pytestmark = pytest.mark.unit

MX = {"MXBlockA": 32, "MXBlockB": 32, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"}


def _mx_params(iim, mi, vwa, vwb, rotate_a, rotate_b, du):
    p = _params(iim, mi, vwa, vwb, rotate_a, rotate_b, DepthU=du)
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    p["ProblemType"] = {**p["ProblemType"], **MX}
    p.update(matrixInstructionToMIParameters(
        mi, p["ISA"], p["WavefrontSize"], p["ProblemType"], p["WorkGroup"], iim))
    return p


@pytest.fixture(scope="module")
def asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(mi, vwa, vwb, ra, rb, du):
        key = (tuple(mi), vwa, vwb, ra, rb, du)
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler, _mx_params(gfx1250_iim, mi, vwa, vwb, ra, rb, du))
        return cache[key]

    return get


def _mxs_loads(asm, tc):
    pat = r"ds_load_\w+ v\[vgprValu%s\S*?\], v\[vgprLocalReadAddr%s\+(\d)[^\]]*\](?: offset:(\d+))?" % (tc, tc)
    return [(int(r), int(o or 0)) for r, o in re.findall(pat, asm)]


def _first_iter_regs(asm, tc, n):
    return [r for r, _ in _mxs_loads(asm, tc)[:n]]


def _sgpr_def(asm, name):
    return re.search(r"^\.set sgpr%s," % name, asm, re.M) is not None


@pytest.mark.parametrize("wt0, vwa, h", [(12, 4, 1), (10, 2, 2)])
def test_odd_na_mxsa_follows_a(asm_cache, wt0, vwa, h):
    asm = asm_cache([16, 16, 128, 1, 1, wt0, 2, 1, 4], vwa, 1, 1, 1, 256)
    n = 2 * h + 1
    assert _first_iter_regs(asm, "MXSA", n) == [0] * h + [2] + [1] * h
    assert _sgpr_def(asm, "MXSARotateLRDelta") and _sgpr_def(asm, "MXSARotateMidDelta")
    assert re.search(r"s_sub_u32 s\[sgprMXSARotateMidDelta\], 0, s\d+ +// MXSA-rotate: middle group delta", asm)
    assert re.search(r"v_add_nc_u32 v\[vgprLocalReadAddrMXSA\+2\]", asm)
    assert not any(r == 2 for r, _ in _mxs_loads(asm, "MXSB"))


@pytest.mark.parametrize("rotate_a, wt1, h", [(1, 5, 2), (1, 3, 1), (0, 3, 1)])
def test_odd_nv_mxsb_follows_b(asm_cache, rotate_a, wt1, h):
    wt0 = 8 if rotate_a else 4
    asm = asm_cache([16, 16, 128, 1, 1, wt0, wt1, 1, 4], 4, 1, rotate_a, 1, 256)
    assert _first_iter_regs(asm, "MXSB", 2 * h + 1) == [0] * h + [2] + [1] * h
    assert _sgpr_def(asm, "MXSBRotateLRDelta") and _sgpr_def(asm, "MXSBRotateMidDelta")
    assert re.search(r"s_sub_u32 s\[sgprMXSBRotateMidDelta\], 0, s\d+ +// MXSB-rotate: middle group delta", asm)
    assert not _sgpr_def(asm, "MXSARotateMidDelta")
