# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re

import pytest

from test_segment_a_rotate_odd_emit import _emit_asm
from test_segment_rotate_auto import _gp_gfx1250, _params

pytestmark = pytest.mark.unit

MI_8X2 = [16, 16, 32, 1, 1, 8, 2, 1, 4]
MI_6X2 = [16, 16, 32, 1, 1, 6, 2, 1, 4]
MI_4X5 = [16, 16, 32, 1, 1, 4, 5, 2, 2]


def _grad_params(iim, mi, vwa, vwb, rotate_a, rotate_b, src):
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    params = _params(iim, mi, vwa, vwb, rotate_a, rotate_b, DepthU=256 if mi == MI_4X5 else 128)
    pt = dict(params["ProblemType"], DataType="b", DestDataType="b",
              Gradient=True, UseBias=1, BiasSrc=src)
    params["ProblemType"] = pt
    params.update(matrixInstructionToMIParameters(
        mi, params["ISA"], params["WavefrontSize"], pt, params["WorkGroup"], iim))
    return params


@pytest.fixture(scope="module")
def asm_cache(_gp_gfx1250, gfx1250_iim, assembler):
    cache = {}

    def get(*key):
        if key not in cache:
            cache[key] = _emit_asm(gfx1250_iim, assembler, _grad_params(gfx1250_iim, *key))
        return cache[key]

    return get


def _bias_swaps(asm, tc):
    return {(int(i), int(j)) for i, j in
            re.findall(r"^v_swap_b32 .*// %s-rotate: bias sum (\d+) <-> (\d+)" % tc, asm, re.M)}


@pytest.mark.parametrize("mi, vwa, vwb, rotate_a, rotate_b, src, tc, swaps", [
    (MI_8X2, 4, 2, 1, 0, "A", "A", {(0, 4), (1, 5), (2, 6), (3, 7)}),
    (MI_6X2, 2, 2, 1, 0, "A", "A", {(0, 4), (1, 5)}),
    (MI_8X2, 4, 1, 1, 1, "B", "B", {(0, 1)}),
    (MI_4X5, 4, 1, 0, 1, "B", "B", {(0, 3), (1, 4)}),
])
def test_rotated_bias_source_sums_are_unswapped(asm_cache, mi, vwa, vwb, rotate_a, rotate_b, src, tc, swaps):
    asm = asm_cache(tuple(mi), vwa, vwb, rotate_a, rotate_b, src)
    assert _bias_swaps(asm, tc) == swaps
    unswap = asm.index("%s-rotate: bias sum " % tc)
    assert unswap < asm.index("local store bias")


def test_unrotated_bias_source_keeps_sums(asm_cache):
    asm = asm_cache(tuple(MI_8X2), 4, 2, 1, 0, "B")
    assert "rotate: bias sum " not in asm
