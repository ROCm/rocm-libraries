# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The validator's LdsNumBytes must cover what the subtile layout allocates, so the MaxLDS check cannot undercount."""

import importlib

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params, solve
from test_subtile_dtl_normalised import _bf16
from test_subtile_dtva_gate import dtvaParams
from test_subtile_localsplitu import _MI_TINY, _make_params as _lsuParams
from tensilelite.Components.Subtile.SubtileLdsLayout import (
    buildTileInfo, computeLdsLayout, layoutOperands, subtileLdsNumBytes)
from tensilelite.SolutionStructs.Solution import Solution

# The package re-exports the class under the module's name, so go through sys.modules.
_solutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")

pytestmark = pytest.mark.unit

_MXFP8_MI = [16, 16, 128, 1, 1, 4, 4, 2, 2]
_SWIZZLE_OVER = dict(PrefetchLocalRead=1, GlobalReadVectorWidthA=16, LocalReadVectorWidth=32)


def _mxfp8(gfx950_iim, assembler, mi, depthU, **over):
    return solve(gfx950_iim, assembler, mi, depthU, **over)


def _swizzledMxfp8(gfx950_iim, assembler):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256, **_SWIZZLE_OVER)
    params["ProblemType"]["SwizzleTensorA"] = True
    return Solution(params, False, True, False, assembler, gfx950_iim)


_MI_MT64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]


def _pgr3(gfx950_iim, assembler):
    return _mxfp8(gfx950_iim, assembler, _MI_MT64, 256, PrefetchGlobalRead=3, PrefetchLocalRead=1)


def _localSplitU2(gfx950_iim, assembler):
    params = _lsuParams(gfx950_iim, 512, 2, mi=_MI_TINY)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _scale2D(gfx950_iim, assembler):
    params = make_params(gfx950_iim, _MI_MT64, 256, PrefetchLocalRead=1)
    params["ProblemType"]["MXBlockFreeA"] = 32
    return Solution(params, False, True, False, assembler, gfx950_iim)


_BUILDERS = {
    "mxfp8-du128": lambda iim, asm: _mxfp8(iim, asm, _MXFP8_MI, 128),
    "mxfp8-du256-plr1": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256,
                                                PrefetchLocalRead=1),
    "mxfp8-wavetile": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 4, 2, 2], 128),
    "mxfp8-swizzled-a": _swizzledMxfp8,
    "mxfp8-pgr3": _pgr3,
    "mxfp8-localsplitu2": _localSplitU2,
    "mxfp8-2d-a-scale": _scale2D,
    "bf16": lambda iim, asm: _bf16(iim, asm, 1, True),
}


def _operandBytes(layout, tc):
    """Bytes the layout reserves for operand tc: up to the next region, or the end of the allocation."""
    start = layout.offsets[tc]
    ends = [offset for offset in layout.offsets.values() if offset > start] + [layout.totalSize]
    return min(ends) - start


def _validatorAndLayout(monkeypatch, assembler, sol):
    """(validator A and B bytes, layout, final LdsNumBytes) of the kernel, read around the layout overwrite."""
    import tensilelite.Components.Subtile.SubtileLdsLayout as layoutModule
    import tensilelite.KernelWriter as writerModule
    seen = []
    real = layoutModule.applyLdsLayout

    def apply(writer, kernel):
        validator = {tc: int(kernel["LdsNumElementsAligned" + tc]) for tc in "AB"}
        layout = real(writer, kernel)
        seen.append((validator, layout, int(kernel["LdsNumBytes"])))
        return layout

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
    validator, layout, _ = _validatorAndLayout(monkeypatch, assembler, sol)
    for tc in "AB":
        assert validator[tc] > 0
        assert validator[tc] >= _operandBytes(layout, tc), "operand %s would be undercounted by the MaxLDS check" % tc


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_validator_lds_num_bytes_equals_the_emitted_allocation(gp_gfx950, gfx950_iim, assembler, monkeypatch, name):
    """The LdsNumBytes the MaxLDS check sees is what the layout allocates, scale regions included."""
    sol = _BUILDERS[name](gfx950_iim, assembler)
    assert sol["Valid"]
    before = int(sol["LdsNumBytes"])
    _, _, after = _validatorAndLayout(monkeypatch, assembler, sol)
    assert before == after
    assert before == subtileLdsNumBytes(sol, gfx950_iim[tuple(sol["ISA"])].archCaps)


def _overflowing(gfx950_iim, assembler):
    """MXFP8 MT64x128 DepthU 256 PGR 3: its scale regions are far larger than the legacy arithmetic assumes."""
    return solve(gfx950_iim, assembler, [16, 16, 128, 1, 1, 2, 4, 2, 2], 256,
                 PrefetchGlobalRead=3, PrefetchLocalRead=1)


def test_validator_rejects_a_subtile_layout_that_overflows_lds(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys):
    """A kernel the per-operand arithmetic fits, but whose layout does not, fails the MaxLDS check up front."""
    # Dropping the layout from the validator restores the legacy count.
    monkeypatch.setattr(_solutionModule, "subtileLdsNumBytes", lambda kernel, archCaps: 0)
    legacy = _overflowing(gfx950_iim, assembler)
    monkeypatch.undo()
    maxLds = int(legacy["MaxLDS"])
    assert legacy["Valid"]
    assert int(legacy["LdsNumBytes"]) <= maxLds
    assert subtileLdsNumBytes(legacy, gfx950_iim[tuple(legacy["ISA"])].archCaps) > maxLds

    capsys.readouterr()
    sol = _overflowing(gfx950_iim, assembler)
    assert not sol["Valid"]
    assert "Kernel Uses %u > %u bytes of LDS" % (
        subtileLdsNumBytes(legacy, gfx950_iim[tuple(legacy["ISA"])].archCaps), maxLds) in capsys.readouterr().out


def _dtvaSolution(gfx950_iim, assembler, scale2D, dtva):
    params = dtvaParams(gfx950_iim, scale2D, DirectToVgprA=dtva)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _layoutOf(sol, gfx950_iim):
    archCaps = gfx950_iim[tuple(sol["ISA"])].archCaps
    tileInfos = {tc: buildTileInfo(sol, tc) for tc in layoutOperands(sol)}
    return computeLdsLayout(tileInfos, sol, archCaps)


@pytest.mark.parametrize("scale2D", [False, True], ids=["scale-1001", "scale-1020"])
def test_direct_to_vgpr_a_has_no_lds_region_and_the_rest_is_unchanged(gp_gfx950, gfx950_iim, assembler, scale2D):
    """A is 0 bytes with DirectToVgprA; the validator total is the twin's minus A's bytes, B and scales untouched."""
    twin = _dtvaSolution(gfx950_iim, assembler, scale2D, False)
    sol = _dtvaSolution(gfx950_iim, assembler, scale2D, True)
    assert twin["Valid"] and sol["Valid"]
    twinLayout = _layoutOf(twin, gfx950_iim)
    layout = _layoutOf(sol, gfx950_iim)

    twinABytes = twinLayout.offsets["B"] - twinLayout.offsets["A"]
    assert twinABytes > 0
    assert layout.offsets["B"] == layout.offsets["A"]
    assert layout.totalSize == twinLayout.totalSize - twinABytes
    assert {tc: layout.offsets[tc] - twinLayout.offsets[tc] for tc in ("B", "MXSA", "MXSB")} == \
        {tc: -twinABytes for tc in ("B", "MXSA", "MXSB")}

    assert int(sol["LdsNumElementsAlignedA"]) == 0
    assert int(sol["LdsNumElementsAlignedB"]) == int(twin["LdsNumElementsAlignedB"]) > 0
    assert int(sol["LdsNumBytes"]) == int(twin["LdsNumBytes"]) - twinABytes * int(sol["NumLdsBlk"])
    assert int(sol["LdsNumBytes"]) == subtileLdsNumBytes(sol, gfx950_iim[tuple(sol["ISA"])].archCaps)
