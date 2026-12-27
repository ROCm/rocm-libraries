# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Odd MIWaveTile of an MX subtile kernel stays rejected on gfx1250.

The odd-tile scale schemes ("perm", "modtile") resolve the start parity of the
gfx950 host-pre-swizzled scale layout.  gfx1250 reads its scales through TDM in
another layout and has no such code, so Solution validation has to reject an odd
count there; a solution that validates would stop the build in the kernel writer
(OddScaleSchemeError).
"""

import pytest

from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


def _params(gfx1250_iim, waveTile):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 128, 1, 1, waveTile[0], waveTile[1], 1, 1]
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 256,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 0, "InnerUnroll": 1,
        "TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid",
        "TransposeLDS": -1, "LDSTrInst": False, "TDMInst": 3, "UseSubtileImpl": True,
        "SourceSwap": False, "ExpandPointerSwap": False, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False, "WorkGroupMapping": 1,
    }
    params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], gfx1250_iim))
    return params


def test_even_miwavetile_mx_subtile_validates_on_gfx1250(gp_gfx1250, gfx1250_iim, assembler):
    """The control: the template is a valid gfx1250 mxfp8 subtile solution with an even count."""
    sol = Solution(_params(gfx1250_iim, (2, 2)), False, True, False, assembler, gfx1250_iim)
    assert sol["Valid"] and sol["UseSubtileImpl"] and sol["MXScaleFormat"] != "HostPreSwizzle"


@pytest.mark.parametrize("waveTile", [(3, 2), (2, 3), (3, 3), (1, 2), (1, 1)])
def test_odd_miwavetile_mx_subtile_is_rejected_on_gfx1250(gp_gfx1250, gfx1250_iim, assembler, capsys, waveTile):
    sol = Solution(_params(gfx1250_iim, waveTile), True, True, False, assembler, gfx1250_iim)
    assert sol["Valid"] is False
    out = capsys.readouterr().out
    assert "odd MIWaveTile=[%d, %d] MX scale" % waveTile in out
    assert "are implemented for the gfx950 host-pre-swizzled MX scales only" in out
