# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The validator's LdsNumBytes must cover what the subtile layout allocates, so the MaxLDS check cannot undercount."""

import importlib

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params, solve
from test_subtile_dtva_gate import dtvaParams
from test_subtile_localsplitu import _MI_TINY, _make_params as _lsuParams
from tensilelite.Components.Subtile.SubtileLdsLayout import (
    buildTileInfo, computeLdsLayout, layoutOperands, subtileLdsNumBytes)
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

# The package re-exports the class under the module's name, so go through sys.modules.
_solutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")

pytestmark = pytest.mark.unit

_MXFP8_MI = [16, 16, 128, 1, 1, 4, 4, 2, 2]
_BF16_MI = [16, 16, 32, 1, 1, 2, 2, 2, 2]
_SWIZZLE_OVER = dict(PrefetchLocalRead=1, GlobalReadVectorWidthA=16, LocalReadVectorWidth=32)


def _mxfp8(gfx950_iim, assembler, mi, depthU, pgr=2, **over):
    return solve(gfx950_iim, assembler, mi, depthU, pgr, **over)


def _swizzledMxfp8(gfx950_iim, assembler):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256, 2, **_SWIZZLE_OVER)
    params["ProblemType"]["SwizzleTensorA"] = True
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _localSplitU2(gfx950_iim, assembler):
    params = _lsuParams(gfx950_iim, 512, 2, mi=_MI_TINY)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _scale2D(gfx950_iim, assembler):
    params = make_params(gfx950_iim, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256, 2, PrefetchLocalRead=1)
    params["ProblemType"]["MXBlockFreeA"] = 32
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _bf16(gfx950_iim, assembler):
    """An unscaled kernel: the layout has no scale regions."""
    params = make_params(gfx950_iim, _BF16_MI, 64, 2)
    problemType = {k: v for k, v in params["ProblemType"].items() if not k.startswith("MXBlock")}
    problemType.update(DataType="b", DestDataType="b", ComputeDataType="s")
    params["ProblemType"] = problemType
    params.update(matrixInstructionToMIParameters(
        _BF16_MI, params["ISA"], params["WavefrontSize"], problemType, params["WorkGroup"], gfx950_iim))
    return Solution(params, False, True, False, assembler, gfx950_iim)


_BUILDERS = {
    "mxfp8-du128": lambda iim, asm: _mxfp8(iim, asm, _MXFP8_MI, 128),
    "mxfp8-du256-plr1": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 2, 2, 2], 256,
                                                PrefetchLocalRead=1),
    "mxfp8-wavetile": lambda iim, asm: _mxfp8(iim, asm, [16, 16, 128, 1, 1, 2, 4, 2, 2], 128),
    "mxfp8-swizzled-a": _swizzledMxfp8,
    "mxfp8-localsplitu2": _localSplitU2,
    "mxfp8-2d-a-scale": _scale2D,
    "bf16": _bf16,
}


def _allocatedBytes(monkeypatch, assembler, sol):
    """The LdsNumBytes the writer settles on once the layout has overwritten the validator's."""
    import tensilelite.Components.Subtile.SubtileLdsLayout as layoutModule
    import tensilelite.KernelWriter as writerModule
    seen = []
    real = layoutModule.applyLdsLayout

    def apply(writer, kernel):
        layout = real(writer, kernel)
        seen.append(int(kernel["LdsNumBytes"]))
        return layout

    for module in (layoutModule, writerModule):
        if getattr(module, "applyLdsLayout", None) is real:
            monkeypatch.setattr(module, "applyLdsLayout", apply)
    emit_solution(assembler, sol)
    return seen[-1]


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_validator_lds_num_bytes_equals_the_emitted_allocation(gp_gfx950, gfx950_iim, assembler, monkeypatch, name):
    """The LdsNumBytes the MaxLDS check sees is what the layout allocates, scale regions included."""
    sol = _BUILDERS[name](gfx950_iim, assembler)
    assert sol["Valid"]
    before = int(sol["LdsNumBytes"])
    assert before == _allocatedBytes(monkeypatch, assembler, sol)
    assert before == subtileLdsNumBytes(sol, gfx950_iim[tuple(sol["ISA"])].archCaps)


def _overflowing(gfx950_iim, assembler):
    """MXFP8 MT80x512 DepthU 256: the legacy arithmetic fits MaxLDS by 2 KiB, the layout overshoots it."""
    return _mxfp8(gfx950_iim, assembler, [16, 16, 128, 1, 1, 5, 8, 1, 4], 256, 1)


def test_validator_rejects_a_subtile_layout_that_overflows_lds(gp_gfx950, gfx950_iim, assembler, monkeypatch, capsys):
    """A kernel the per-operand arithmetic fits, but whose layout does not, fails the MaxLDS check up front."""
    # Dropping the layout from the validator restores the legacy count.
    monkeypatch.setattr(_solutionModule, "subtileLdsNumBytes", lambda kernel, archCaps: 0)
    legacy = _overflowing(gfx950_iim, assembler)
    monkeypatch.undo()
    maxLds = int(legacy["MaxLDS"])
    layoutBytes = subtileLdsNumBytes(legacy, gfx950_iim[tuple(legacy["ISA"])].archCaps)
    assert legacy["Valid"]
    assert int(legacy["LdsNumBytes"]) <= maxLds
    assert layoutBytes > maxLds

    capsys.readouterr()
    sol = _overflowing(gfx950_iim, assembler)
    assert not sol["Valid"]
    assert "Kernel Uses %u > %u bytes of LDS" % (layoutBytes, maxLds) in capsys.readouterr().out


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
