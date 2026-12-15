# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The validator's LdsNumBytes must cover what the subtile layout allocates, so the MaxLDS check cannot undercount."""

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params, solve
from test_subtile_dtl_normalised import _bf16
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_MXFP8_MI = [16, 16, 128, 1, 1, 4, 4, 2, 2]
_SWIZZLE_OVER = dict(PrefetchLocalRead=1, GlobalReadVectorWidthA=16, LocalReadVectorWidth=32)


def _mxfp8(gfx950_iim, assembler, mi, depthU, **over):
    return solve(gfx950_iim, assembler, mi, depthU, **over)


def _swizzledMxfp8(gfx950_iim, assembler):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256, **_SWIZZLE_OVER)
    params["ProblemType"]["SwizzleTensorA"] = True
    return Solution(params, False, True, False, assembler, gfx950_iim)


_BUILDERS = {
    "mxfp8-du128": lambda iim, asm: _mxfp8(iim, asm, _MXFP8_MI, 128),
    "mxfp8-du256-plr1": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256,
                                                PrefetchLocalRead=1),
    "mxfp8-wavetile": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 4, 2, 2], 128),
    "mxfp8-swizzled-a": _swizzledMxfp8,
    "bf16": lambda iim, asm: _bf16(iim, asm, 1, True),
}


def _operandBytes(layout, tc):
    """Bytes the layout reserves for operand tc: up to the next region, or the end of the allocation."""
    start = layout.offsets[tc]
    ends = [offset for offset in layout.offsets.values() if offset > start] + [layout.totalSize]
    return min(ends) - start


def _validatorAndLayout(monkeypatch, assembler, sol):
    """(validator A and B bytes, layout) of the kernel, the validator values read before the layout overwrites them."""
    import tensilelite.Components.Subtile.SubtileLdsLayout as layoutModule
    import tensilelite.KernelWriter as writerModule
    seen = []
    real = layoutModule.applyLdsLayout

    def apply(writer, kernel):
        validator = {tc: int(kernel["LdsNumElementsAligned" + tc]) for tc in "AB"}
        seen.append((validator, real(writer, kernel)))
        return seen[-1][1]

    for module in (layoutModule, writerModule):
        if getattr(module, "applyLdsLayout", None) is real:
            monkeypatch.setattr(module, "applyLdsLayout", apply)
    emit_solution(assembler, sol)
    return seen[-1]


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_validator_lds_covers_the_subtile_operand_regions(gp_gfx950, gfx950_iim, assembler, monkeypatch, name):
    """The MaxLDS check must not size an operand the subtile layout allocates (as DirectToVgpr does) at 0 bytes."""
    sol = _BUILDERS[name](gfx950_iim, assembler)
    assert sol["Valid"]
    validator, layout = _validatorAndLayout(monkeypatch, assembler, sol)
    for tc in "AB":
        assert validator[tc] > 0
        assert validator[tc] >= _operandBytes(layout, tc), "operand %s would be undercounted by the MaxLDS check" % tc
